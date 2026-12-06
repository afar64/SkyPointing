"""ASCOM Alpaca Telescope V3 over loopback; the Tk thread owns all motion.

Device API, Management API and IPv4 discovery follow ASCOM API Reference V12.
Unsupported optical/equatorial hardware features report NotImplemented.
"""
from concurrent.futures import Future,TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import math
import queue
import re
import socket
import threading
import time
from urllib.parse import parse_qs,urlsplit


class AlpacaError(Exception):
    def __init__(self,number,message):super().__init__(message);self.number=number


def number(value,lower,upper):
    try:n=float(value)
    except (ValueError,TypeError):raise AlpacaError(0x401,'参数须为有限数值')
    if not math.isfinite(n) or not lower<=n<=upper:raise AlpacaError(0x401,'参数超出范围')
    return n


def boolean(value):
    if isinstance(value,str):value=value.lower()
    if value not in ('true','false'):raise AlpacaError(0x401,'布尔参数须为true或false')
    return value=='true'


class AlpacaServer:
    CAPS={'canfindhome':False,'canpark':False,'canpulseguide':False,
          'cansetdeclinationrate':False,'cansetguiderates':False,'cansetpark':False,
          'cansetpierside':False,'cansetrightascensionrate':False,'cansettracking':True,
          'canslew':True,'canslewasync':True,'canslewaltaz':False,'canslewaltazasync':False,
          'cansync':False,'cansyncaltaz':False,'canunpark':False}
    INFO=dict(name='RTL SDR AltAz Mount',description='Calibrated Pelco-D AltAz mount via SDR App',
        driverinfo='Local Alpaca adapter; existing encoder closed loop and travel limits',
        driverversion='0.1.0',interfaceversion=3,supportedactions=[],
        alignmentmode=0,equatorialsystem=2,doesrefraction=False,trackingrates=[0])
    UNSUPPORTED={'action','commandblind','commandbool','commandstring','findhome','park','unpark',
        'pulseguide','moveaxis','setpark','sync to coordinates','synctocoordinates','synctotarget',
        'synctoaltaz','slewtoaltaz','slewtoaltazasync',
        'destinationsideofpier','aperturearea','aperturediameter','focallength'}

    def __init__(self,*,host='127.0.0.1',port=11111,discovery_port=32227,command_timeout=2.):
        if host!='127.0.0.1':raise ValueError('Alpaca接口仅开放本机127.0.0.1')
        self.host=host;self.port=port;self.discovery_port=discovery_port;self.command_timeout=command_timeout
        self._lock=threading.RLock();self._stop=threading.Event()
        self._http=self._http_thread=self._udp=self._udp_thread=None
        self._snapshot=None;self._published=0.;self._owner=None;self._allow=False;self._generation=0
        self._target_ra=self._target_dec=None;self._tx=0;self._received=0;self._rejected=0
        self._commands=queue.Queue(maxsize=8);self._pending=[];self._message='未启动'
        self.request_log=[];self.mutation_log=[]

    def publish(self,snapshot):
        with self._lock:self._snapshot=None if snapshot is None else dict(snapshot);self._published=time.monotonic()

    def configure(self,*,allow_motion):
        with self._lock:
            self._allow=bool(allow_motion);self._generation+=1
            for command in self._pending:
                if not command['future'].done():command['future'].set_exception(AlpacaError(0x40b,'外部控制权限已撤销'))
            self._pending=[]
            while True:
                try:self._commands.get_nowait()
                except queue.Empty:break

    def _state(self):
        with self._lock:
            state=self._snapshot
            if state is None or not state.get('connected') or time.monotonic()-self._published>1.5:
                raise AlpacaError(0x407,'云台未连接、未标定或角度反馈过期')
            return dict(state)

    def command_valid(self,command):
        with self._lock:
            return (not command['future'].done() and command['generation']==self._generation
                and self._owner==command['client'] and time.monotonic()<=command['expires']
                and (self._allow or command['member']=='abortslew'))

    def take_command(self):
        with self._lock:
            while True:
                try:command=self._commands.get_nowait()
                except queue.Empty:return None
                if self.command_valid(command):return command
                self._rejected+=1

    def complete(self,command,*,value=None,error=None):
        with self._lock:
            future=command['future']
            if not future.done():
                if error is None:future.set_result(value)
                else:future.set_exception(error if isinstance(error,AlpacaError) else AlpacaError(0x500,str(error)))
            self._pending=[c for c in self._pending if c is not command]

    def _command(self,client,member,parameters):
        with self._lock:
            if self._owner!=client:raise AlpacaError(0x40b,'另一个客户端拥有云台连接')
            if not self._allow and member!='abortslew':raise AlpacaError(0x40b,'App尚未允许外部控制')
            future=Future();command=dict(member=member,parameters=parameters,client=client,future=future,
                generation=self._generation,expires=time.monotonic()+self.command_timeout)
            try:self._commands.put_nowait(command)
            except queue.Full:raise AlpacaError(0x40b,'外部指令队列已满')
            self._pending.append(command)
        try:return future.result(timeout=self.command_timeout)
        except FutureTimeout:
            future.cancel();raise AlpacaError(0x500,'App未及时接受指令，指令已取消，不会稍后补执行')
        finally:
            with self._lock:self._pending=[c for c in self._pending if c is not command]

    def dispatch(self,verb,path,params):
        parts=urlsplit(path);path=parts.path.lower().rstrip('/')
        tx=0;client=0
        try:
            if any(not re.fullmatch(r'\d+',str(params.get(key,'0'))) for key in ('clientid','clienttransactionid')):
                raise AlpacaError(0x401,'事务ID与ClientID必须是非负整数')
            client=int(number(params.get('clientid','0'),0,2147483647))
            tx=int(number(params.get('clienttransactionid','0'),0,4294967295))
            value=self._dispatch(verb,path,params,client)
            result=dict(ClientTransactionID=tx,ErrorNumber=0,ErrorMessage='')
            if value is not None:result['Value']=value
        except AlpacaError as exc:
            with self._lock:self._rejected+=1;self._message=str(exc)
            result=dict(ClientTransactionID=tx,ErrorNumber=exc.number,ErrorMessage=str(exc))
        except (ValueError,TypeError) as exc:
            result=dict(ClientTransactionID=tx,ErrorNumber=0x401,ErrorMessage=str(exc))
        with self._lock:
            self._tx=(self._tx+1)&0xffffffff;result['ServerTransactionID']=self._tx;self._received+=1
            self.request_log.append(dict(verb=verb,path=path,client=client,error=result['ErrorNumber']))
            self.request_log=self.request_log[-512:]
            if verb=='PUT':
                self.mutation_log.append(dict(utc=time.time(),verb=verb,path=path,client=client,
                    parameters={k:v for k,v in params.items() if k not in ('clientid','clienttransactionid')},
                    error=result['ErrorNumber']))
                self.mutation_log=self.mutation_log[-128:]
        return result

    def _dispatch(self,verb,path,p,client):
        if verb=='GET':
            if path=='/management/apiversions':return [1]
            if path=='/management/v1/description':return dict(ServerName='SDR App Mount',Manufacturer='Local project',
                ManufacturerVersion='0.1.0',Location='Local Windows App')
            if path=='/management/v1/configureddevices':return [dict(DeviceName=self.INFO['name'],DeviceType='Telescope',
                DeviceNumber=0,UniqueID='f4c0e14a-5d65-4be9-9818-f278e0553d96')]
        match=re.fullmatch('/api/v1/telescope/0/([a-z]+)',path)
        if not match:raise AlpacaError(0x400,'不支持的设备API路径')
        member=match[1]
        if verb=='GET' and member in self.INFO:return self.INFO[member]
        if verb=='GET' and member in self.CAPS:return self.CAPS[member]
        if member=='connected':
            if verb=='GET':
                try:self._state();return self._owner is not None
                except AlpacaError:return False
            state=boolean(p.get('connected'))
            if state:
                self._state()
                with self._lock:
                    if self._owner not in (None,client):raise AlpacaError(0x40b,'云台已经由其他客户端连接')
                    self._owner=client
            else:
                if self._owner==client:
                    if self._allow:self._command(client,'abortslew',{})
                    with self._lock:self._owner=None;self._target_ra=self._target_dec=None
            return None
        if member in self.UNSUPPORTED:raise AlpacaError(0x400,'此AltAz云台未实现该功能')
        state=self._state()
        if self._owner is None:raise AlpacaError(0x407,'请先连接Alpaca Telescope')
        if verb=='GET':
            if member=='rightascension':return state['ra_deg']/15.
            if member=='declination':return state['dec_deg']
            if member in ('altitude','azimuth','sitelatitude','sitelongitude','siteelevation','siderealtime','utcdate','tracking','slewing'):
                return state[member]
            if member in ('athome','atpark','ispulseguiding'):return False
            if member=='sideofpier':return -1
            if member in ('declinationrate','rightascensionrate','trackingrate','slewsettletime'):return 0
            if member=='axisrates' or member=='canmoveaxis':
                axis=number(p.get('axis'),0,2)
                if axis not in (0,1,2):raise AlpacaError(0x401,'Axis必须是0、1或2')
                return [] if member=='axisrates' else False
            if member in ('targetrightascension','targetdeclination'):
                value=self._target_ra if member=='targetrightascension' else self._target_dec
                if value is None:raise AlpacaError(0x402,'目标坐标尚未设置')
                return value
            raise AlpacaError(0x400,'属性未实现')
        if self._owner!=client:raise AlpacaError(0x40b,'另一个客户端拥有云台连接')
        if member in ('targetrightascension','targetdeclination'):
            value=number(p.get(member),0,24) if member=='targetrightascension' else number(p.get(member),-90,90)
            with self._lock:
                if member=='targetrightascension':self._target_ra=value
                else:self._target_dec=value
            return None
        if member=='trackingrate':
            if number(p.get('trackingrate'),0,3)!=0:raise AlpacaError(0x401,'当前驱动只支持恒星速率')
            return None
        if member=='tracking':return self._command(client,member,dict(tracking=boolean(p.get('tracking'))))
        if member=='abortslew':return self._command(client,member,{})
        if member in ('slewtocoordinatesasync','slewtotargetasync','slewtocoordinates','slewtotarget'):
            if not state['tracking']:raise AlpacaError(0x40b,'赤道坐标转向前必须先开启Tracking')
            if member in ('slewtocoordinatesasync','slewtocoordinates'):
                ra=number(p.get('rightascension'),0,24);dec=number(p.get('declination'),-90,90)
            else:
                ra,dec=self._target_ra,self._target_dec
                if ra is None or dec is None:raise AlpacaError(0x402,'目标坐标尚未设置')
            result=self._command(client,'slewtocoordinatesasync',dict(rightascension=ra,declination=dec))
            with self._lock:self._target_ra=ra;self._target_dec=dec
            if member in ('slewtocoordinates','slewtotarget'):
                # V3 synchronous semantics, needed by legacy clients and NINA's
                # CanSlew-gated stop button. Wait off Tk while feedback updates.
                deadline=time.monotonic()+185.
                while not self._stop.wait(.05):
                    current=self._state()
                    if not current['slewing']:
                        if current.get('last_slew_arrived') is False:
                            raise AlpacaError(0x500,current.get('last_slew_message','转向未到达'))
                        return result
                    if time.monotonic()>deadline:raise AlpacaError(0x500,'同步转向超时')
                raise AlpacaError(0x407,'Alpaca接口已关闭')
            return result
        raise AlpacaError(0x400,'此属性只读或此方法未实现')

    def status(self):
        with self._lock:return dict(port=self.port,host=self.host,connected=self._owner is not None,
            allow_motion=self._allow,pending=self._commands.qsize(),received=self._received,
            rejected=self._rejected,message=self._message,running=self._http_thread is not None and self._http_thread.is_alive())

    def start(self):
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):self.process('GET')
            def do_PUT(self):self.process('PUT')
            def process(self,verb):
                self.connection.settimeout(2)
                try:
                    if verb=='PUT':
                        n=int(self.headers.get('Content-Length','0'))
                        if not 0<=n<=4096:self.send_error(413);return
                        raw=self.rfile.read(n).decode('ascii')
                    else:raw=urlsplit(self.path).query
                    values=parse_qs(raw,keep_blank_values=True,max_num_fields=24)
                    if any(len(v)!=1 for v in values.values()):raise ValueError('重复参数')
                    params={k.lower():v[0] for k,v in values.items()}
                    if len(params)!=len(values):raise ValueError('重复参数名称')
                    data=owner.dispatch(verb,self.path,params)
                except (ValueError,UnicodeError):self.send_error(400);return
                encoded=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8')
                self.send_header('Content-Length',str(len(encoded)));self.end_headers();self.wfile.write(encoded)
        self._http=ThreadingHTTPServer((self.host,self.port),Handler);self._http.daemon_threads=True
        self.port=self._http.server_address[1]
        try:
            self._udp=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            self._udp.bind((self.host,self.discovery_port));self.discovery_port=self._udp.getsockname()[1]
            self._udp.settimeout(.2)
        except Exception:self._http.server_close();self._http=None;raise
        self._stop.clear()
        self._http_thread=threading.Thread(target=lambda:self._http.serve_forever(poll_interval=.05),daemon=True,name='alpaca-http')
        self._http_thread.start();self._message='Alpaca就绪，等待N.I.N.A.连接'
        self._udp_thread=threading.Thread(target=self._discover,daemon=True,name='alpaca-discovery');self._udp_thread.start()

    def _discover(self):
        while not self._stop.is_set():
            try:
                data,peer=self._udp.recvfrom(256)
                if data==b'alpacadiscovery1':self._udp.sendto(json.dumps({'AlpacaPort':self.port}).encode(),peer)
            except socket.timeout:continue
            except OSError:return

    def stop(self):
        self.configure(allow_motion=False);self._stop.set()
        if self._http is not None:self._http.shutdown();self._http.server_close()
        if self._udp is not None:self._udp.close()
        for thread in (self._http_thread,self._udp_thread):
            if thread is not None:thread.join(timeout=2)
        self._http=self._http_thread=self._udp=self._udp_thread=None
