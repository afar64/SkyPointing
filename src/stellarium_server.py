"""Loopback Stellarium Telescope Protocol v1 server, J2000, one client.

Contract: Stellarium v26.3/guide/Images/Stellarium_telescope_protocol.txt.
The network thread never touches Tk or the PTZ. The UI consumes expiring
requests and publishes calibrated encoder positions. No custom wire ACKs.
"""
import math
import queue
import select
import socket
import struct
import threading
import time

GOTO=struct.Struct('<HHqIi')
POSITION=struct.Struct('<HHqIii')


class GotoDecoder:
    def __init__(self):self.buffer=bytearray()

    def feed(self,data):
        self.buffer.extend(data)
        if len(self.buffer)>8192:raise ValueError('Stellarium 输入过大')
        result=[]
        while len(self.buffer)>=4:
            length,kind=struct.unpack_from('<HH',self.buffer)
            if length!=20 or kind!=0:raise ValueError('不是支持的 Stellarium GOTO 消息')
            if len(self.buffer)<length:break
            _,_,_,ra,dec=GOTO.unpack(self.buffer[:length]);del self.buffer[:length]
            if not -0x40000000<=dec<=0x40000000:raise ValueError('Stellarium 赤纬超出范围')
            result.append((ra*360./2**32,dec*360./2**32))
        return result


def encode_position(ra_deg,dec_deg,utc_microseconds=None):
    if not all(math.isfinite(v) for v in (ra_deg,dec_deg)) or not 0<=ra_deg<360 or not -90<=dec_deg<=90:
        raise ValueError('望远镜坐标无效')
    stamp=int(time.time()*1e6) if utc_microseconds is None else int(utc_microseconds)
    return POSITION.pack(24,0,stamp,round(ra_deg/360*2**32)&0xffffffff,round(dec_deg/360*2**32),0)


class StellariumServer:
    def __init__(self,*,host='127.0.0.1',port=10001):
        if host!='127.0.0.1' or type(port) is not int or not 0<=port<=65535:
            raise ValueError('Stellarium 接口仅支持本机127.0.0.1和有效端口')
        self.host=host;self.port=port
        self._lock=threading.RLock();self._stop=threading.Event()
        self._listener=self._thread=self._client=None
        self._requests=queue.Queue(maxsize=8)
        self._position=None;self._published=0.;self._session=0;self._generation=0
        self._allow=self._track=False;self._disconnect=False
        self._received=self._rejected=0;self._message='未启动'

    def start(self):
        if self._thread is not None:raise RuntimeError('联动接口已经启动')
        listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        try:
            listener.bind((self.host,self.port));listener.listen(2);listener.setblocking(False)
        except Exception:listener.close();raise
        self._listener=listener;self.port=listener.getsockname()[1]
        self._stop.clear();self._message='等待 Stellarium 连接'
        self._thread=threading.Thread(target=self._run,daemon=True,name='stellarium-telescope')
        self._thread.start()

    def configure(self,*,allow_motion,track=False):
        with self._lock:
            self._allow=bool(allow_motion);self._track=bool(track);self._generation+=1
            self._clear_requests()

    def _clear_requests(self):
        while True:
            try:self._requests.get_nowait()
            except queue.Empty:return

    def publish(self,position):
        packet=None if position is None else encode_position(position['ra_deg'],position['dec_deg'])
        with self._lock:self._position=packet;self._published=time.monotonic()

    def take_command(self):
        with self._lock:
            while True:
                try:item=self._requests.get_nowait()
                except queue.Empty:return None
                if (self._allow and self._client is not None and item['session']==self._session
                        and item['generation']==self._generation and time.monotonic()<=item['expires']):
                    return item
                self._rejected+=1

    def consume_disconnect(self):
        with self._lock:
            result=self._disconnect;self._disconnect=False;return result

    def status(self):
        with self._lock:
            return dict(port=self.port,host=self.host,connected=self._client is not None,
                allow_motion=self._allow,received=self._received,rejected=self._rejected,
                pending=self._requests.qsize(),message=self._message,
                running=self._thread is not None and self._thread.is_alive())

    def _close_client(self,reason):
        with self._lock:
            client=self._client;self._client=None
            if client is not None:
                self._allow=False;self._generation+=1;self._disconnect=True
                self._clear_requests();self._message=reason
                try:client.close()
                except OSError:pass

    def _queue_goto(self,ra,dec):
        with self._lock:
            self._received+=1
            if not self._allow:
                self._rejected+=1;self._message='只读模式：已拒绝外部转向';return
            item=dict(ra_deg=ra,dec_deg=dec,track=self._track,session=self._session,
                      generation=self._generation,expires=time.monotonic()+2.)
            try:self._requests.put_nowait(item)
            except queue.Full:
                self._rejected+=1;self._message='目标过多，已拒绝新指令'

    def _run(self):
        decoder=GotoDecoder();last_send=0.;output=bytearray()
        try:
            while not self._stop.is_set():
                with self._lock:
                    client=self._client;position=self._position
                    fresh=time.monotonic()-self._published<=1.5
                if client is not None and (position is None or not fresh):
                    self._close_client('无新鲜标定角度，已断开客户端');output.clear();continue
                if client is not None and not output and time.monotonic()-last_send>=.25:
                    output.extend(position);last_send=time.monotonic()
                readable,writable,_=select.select([self._listener]+([client] if client else []),
                    [client] if client is not None and output else [],[],.05)
                if self._listener in readable:
                    incoming,_=self._listener.accept();incoming.setblocking(False)
                    with self._lock:
                        if self._client is not None or self._position is None:
                            incoming.close()
                        else:
                            self._client=incoming;self._session+=1
                            self._message='Stellarium 已连接';decoder=GotoDecoder();last_send=0.
                if client is not None and client in readable:
                    try:
                        data=client.recv(4096)
                        if not data:raise ConnectionError('Stellarium 已断开')
                        for ra,dec in decoder.feed(data):self._queue_goto(ra,dec)
                    except (OSError,ValueError) as exc:
                        self._close_client(str(exc));output.clear()
                if client is not None and client in writable and self._client is client:
                    try:
                        sent=client.send(output);del output[:sent]
                    except BlockingIOError:pass
                    except OSError as exc:self._close_client(str(exc));output.clear()
        except OSError as exc:
            if not self._stop.is_set():self._message='Stellarium 接口错误：'+str(exc)
        finally:
            self._close_client('联动接口已停止')

    def stop(self):
        self.configure(allow_motion=False);self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.)
            if self._thread.is_alive():raise RuntimeError('Stellarium 接口线程未退出')
        if self._listener is not None:self._listener.close()
        self._listener=self._thread=None
