"""Local INDI telescope for the App's Alpaca endpoint."""
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
import math
import secrets
import socket
import logging
from threading import Event, Thread
import time
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

APP_NAME = 'RTL SDR AltAz Mount'
LOOPBACK = '127.0.0.1'
COORD = 'EQUATORIAL_EOD_COORD'
logger = logging.getLogger(__name__)


class CommandError(Exception):
    pass


class Alpaca:
    def __init__(self, port, expected):
        self.port = port
        self.expected = expected
        self.client_id = secrets.randbelow(2**30) + 1
        self.tx = 0
        self.owned = False

    def request(self, member, fields=None, *, management=False):
        self.tx += 1
        params = dict(ClientID=self.client_id, ClientTransactionID=self.tx)
        path = member if management else '/api/v1/telescope/0/' + member
        conn = HTTPConnection(LOOPBACK, self.port, timeout=2.5)
        try:
            if fields is not None:
                params.update(fields)
                conn.request('PUT', path, urlencode(params), {'Content-Type':'application/x-www-form-urlencoded'})
            else:
                conn.request('GET', path + '?' + urlencode(params))
            res = conn.getresponse()
            if res.status != 200:
                raise CommandError(f'Alpaca HTTP {res.status}')
            payload = json.loads(res.read(65536))
            if not isinstance(payload, dict) or payload.get('ClientTransactionID') != self.tx:
                raise CommandError('Invalid Alpaca response transaction')
            if payload.get('ErrorNumber') != 0:
                raise CommandError(str(payload.get('ErrorMessage') or 'Alpaca rejected the request'))
            return payload.get('Value')
        except (OSError, HTTPException, ValueError) as exc:
            raise CommandError(f'Alpaca endpoint unavailable: {exc}') from exc
        finally:
            conn.close()

    def connect(self):
        devices = self.request('/management/v1/configureddevices', management=True)
        if not isinstance(devices, list) or not any(isinstance(x,dict) and x.get('DeviceType') == 'Telescope'
                and x.get('DeviceNumber') == 0 and x.get('DeviceName') == self.expected for x in devices):
            raise CommandError('Configured telescope does not match the selected simulation or App')
        if self.request('equatorialsystem') != 2 or self.request('alignmentmode') != 0:
            raise CommandError('The selected App must expose a J2000 AltAz telescope')
        self.request('connected', {'Connected':'true'})
        self.owned = True

    def abort(self):
        if self.owned:
            self.request('abortslew', {})

    def close(self):
        if not self.owned:
            return
        try:
            self.request('connected', {'Connected':'false'})
        finally:
            self.owned = False


def number(value, lo, hi):
    try:
        n = float(value)
    except (ValueError, TypeError) as exc:
        raise CommandError('Expected a finite number') from exc
    if not math.isfinite(n) or not lo <= n <= hi:
        raise CommandError('Number outside allowed range')
    return n


def separation(ra_h, dec, target):
    a, b = (math.radians(d) for d in (dec, target[1]))
    c = math.radians(15*(ra_h-target[0]))
    dot = math.sin(a)*math.sin(b)+math.cos(a)*math.cos(b)*math.cos(c)
    return math.degrees(math.acos(max(-1., min(1., dot))))


class IndiStream:
    """INDI is a stream of sibling XML elements without a document root."""
    def __init__(self):
        self.parser = ET.XMLPullParser(('start','end'))
        self.parser.feed(b'<stream>')
        self.root = next(self.parser.read_events())[1]
        self.depth = 0
        self.unfinished = 0

    def feed(self, data):
        self.unfinished += len(data)
        if self.unfinished > 65536:
            raise ET.ParseError('INDI element too large')
        self.parser.feed(data)
        # libindi can send the final "/>" separately and then wait for us.
        # Expat may otherwise defer reparsing that small chunk indefinitely.
        flush = getattr(self.parser, 'flush', None)
        if flush is not None:
            flush()
        for event, node in self.parser.read_events():
            if event == 'start':
                self.depth += 1
                if self.depth > 2:
                    raise ET.ParseError('Unexpected INDI nesting')
            else:
                self.depth -= 1
                if self.depth == 0:
                    self.root.remove(node)
                    self.unfinished = 0
                    yield node


class Session:
    def __init__(self, peer, backend, allow_motion, to_date, to_j2000, trace=False):
        self.peer, self.backend, self.allow_motion = peer, backend, allow_motion
        self.to_date, self.to_j2000 = to_date, to_j2000
        self.label = backend.expected
        self.motion_mode = 'TRACK'
        self.target = None
        self.coords = None
        self.trace = trace
        self.settled = 0
        self.state = 'Idle'
        self.sent = time.monotonic()

    def send(self, tag, name=None, **attrs):
        if name is not None:
            attrs['name'] = name
        return ET.Element(tag, device=self.label, **attrs)

    def emit(self, element):
        if self.trace and element.tag.startswith('def'):
            print(f"INDI send {element.tag}: {element.get('name')}", flush=True)
        self.peer.sendall(ET.tostring(element, encoding='utf-8') + b'\n')

    def switches(self, name, values, *, definition=False, state='Ok', note=None):
        attr = dict(state=state)
        if definition:
            attr.update(label={'CONNECTION':'Connection','ON_COORD_SET':'On coordinate set',
                               'TELESCOPE_ABORT_MOTION':'Abort motion','TELESCOPE_TRACK_STATE':'Tracking'}[name],
                        group='Main Control', perm='rw', rule='AtMostOne' if name=='TELESCOPE_ABORT_MOTION' else 'OneOfMany', timeout='5')
        if note:
            attr['message'] = note
        parent = self.send(('def' if definition else 'set')+'SwitchVector', name, **attr)
        for key,value in values.items():
            p = dict(name=key, label=key.replace('_',' ').title()) if definition else dict(name=key)
            ET.SubElement(parent, 'defSwitch' if definition else 'oneSwitch', **p).text = 'On' if value else 'Off'
        self.emit(parent)

    def coordinates(self, *, definition=False, note=None):
        attr = dict(state=self.state)
        if definition:
            attr.update(label='Pointing (epoch of date)', group='Main Control', perm='rw', timeout='5')
        if note:
            attr['message'] = note
        xml = self.send(('def' if definition else 'set')+'NumberVector', COORD, **attr)
        # INDI definitions require numeric placeholders; publish a position only
        # after the mount supplies current encoder-derived coordinates.
        ra, dec = self.coords if self.coords is not None else (0., 0.)
        for key,value,lo,hi in (('RA',ra,0,24),('DEC',dec,-90,90)):
            opts = dict(name=key)
            if definition:
                opts.update(label=key, format='%10.6m', min=str(lo), max=str(hi), step='0')
            ET.SubElement(xml,'defNumber' if definition else 'oneNumber',**opts).text=f'{value:.11f}'
        self.emit(xml)

    def definition(self, want):
        if not want or want == 'DRIVER_INFO':
            xml=self.send('defTextVector','DRIVER_INFO',label='Driver information',group='Options',state='Idle',perm='ro',timeout='0')
            for key,value in {'DRIVER_NAME':self.label,'DRIVER_EXEC':'sdr_alpaca_bridge',
                              'DRIVER_VERSION':'1.0','DRIVER_INTERFACE':'1'}.items():
                ET.SubElement(xml,'defText',name=key,label=key.replace('_',' ').title()).text=value
            self.emit(xml)
        if not want or want == 'CONNECTION':
            self.connection(definition=True)
        if self.backend.owned:
            self.motion_properties(want)

    def motion_properties(self, want=None):
        if not want or want == COORD:
            self.coordinates(definition=True)
        if not want or want == 'ON_COORD_SET':
            self.mode_property(definition=True)
        if not want or want == 'TELESCOPE_ABORT_MOTION':
            self.switches('TELESCOPE_ABORT_MOTION',{'ABORT':False},definition=True)
        if not want or want == 'TELESCOPE_TRACK_STATE':
            self.switches('TELESCOPE_TRACK_STATE',{'TRACK_ON':False,'TRACK_OFF':True},definition=True)

    def mode_property(self, *, definition=False):
        self.switches('ON_COORD_SET',{k:k==self.motion_mode for k in ('TRACK','SLEW')},definition=definition)

    def connection(self, *, definition=False, note=None):
        self.switches('CONNECTION',{'CONNECT':self.backend.owned,'DISCONNECT':not self.backend.owned},
                      definition=definition,state='Alert' if note else 'Ok',note=note)

    def mount_time(self):
        raw = self.backend.request('utcdate')
        try:
            at = datetime.fromisoformat(raw)
            if at.tzinfo is None:
                raise ValueError('Missing timezone')
            return at.astimezone(timezone.utc)
        except (TypeError,ValueError) as exc:
            raise CommandError('App did not return a valid UTC timestamp') from exc

    def refresh(self):
        at=self.mount_time()
        ra=number(self.backend.request('rightascension'),0,24)%24
        dec=number(self.backend.request('declination'),-90,90)
        self.coords=self.to_date(ra*15.,dec,at)
        self.coords=(self.coords[0]/15.,self.coords[1])
        moving=self.backend.request('slewing')
        tracking=self.backend.request('tracking')
        if type(moving) is not bool or type(tracking) is not bool:
            raise CommandError('Invalid App motion status')
        note=None
        if self.target is not None:
            self.settled=0 if moving else self.settled+1
            if self.settled>=2:
                if separation(ra,dec,self.target) <= 1.5:
                    self.state='Ok'
                    if self.motion_mode=='SLEW' and tracking:
                        self.backend.request('tracking',{'Tracking':'false'})
                        tracking=False
                else:
                    self.state='Alert'
                    note='Mount stopped outside the pointing tolerance'
                    self.backend.abort()
                    tracking=False
                self.target=None
        elif moving:
            self.state='Busy'
        elif self.state=='Busy':
            self.state='Ok'
        self.coordinates(note=note)
        self.switches('TELESCOPE_TRACK_STATE',{'TRACK_ON':tracking,'TRACK_OFF':not tracking})
        self.sent=time.monotonic()

    def motion(self, ra, dec):
        if not self.allow_motion:
            raise CommandError('This bridge was started in read-only mode')
        if self.target is not None or self.backend.request('slewing'):
            raise CommandError('Mount is moving; abort before sending another target')
        jra, jdec = self.to_j2000(ra*15,dec,self.mount_time())
        was_tracking=self.backend.request('tracking')
        if not was_tracking:
            self.backend.request('tracking',{'Tracking':'true'})
        try:
            self.backend.request('slewtocoordinatesasync',{'RightAscension':jra/15,'Declination':jdec})
        except CommandError:
            if not was_tracking:
                self.backend.abort()
            raise
        self.target=(jra/15,jdec)
        self.settled=0
        self.state='Busy'
        self.coordinates()
        logger.debug('INDI go-to accepted: EOD=%.7fh %+.7fdeg; J2000=%.7fh %+.7fdeg', ra, dec, jra/15, jdec)

    def handle(self, item):
        if item.get('device','') not in ('',self.label):
            return
        name=item.get('name')
        if item.tag=='getProperties':
            self.definition(name)
            return
        if item.tag not in ('newNumberVector','newSwitchVector') or item.get('device')!=self.label:
            return
        values={v.get('name'):(v.text or '').strip() for v in item}
        try:
            if len(values)!=len(item):
                raise CommandError('Duplicate INDI property member')
            on=[k for k,v in values.items() if v=='On']
            if item.tag=='newSwitchVector' and name=='CONNECTION':
                if on==['CONNECT'] and not self.backend.owned:
                    self.backend.connect()
                    try:
                        self.connection()
                        self.motion_properties()
                        self.refresh()
                    except CommandError:
                        self.backend.close()
                        raise
                elif on==['DISCONNECT']:
                    if self.backend.owned and self.allow_motion:
                        self.backend.abort()
                    self.backend.close()
                    self.target=None
                    self.state='Idle'
                    self.connection()
                    for prop in (COORD,'ON_COORD_SET','TELESCOPE_ABORT_MOTION','TELESCOPE_TRACK_STATE'):
                        self.emit(self.send('delProperty',prop))
                else:
                    self.connection()
                return
            if not self.backend.owned:
                raise CommandError('Connect the telescope first')
            if item.tag=='newNumberVector' and name==COORD and set(values)=={'RA','DEC'}:
                self.motion(number(values['RA'],0,24)%24,number(values['DEC'],-90,90))
            elif item.tag=='newSwitchVector' and name=='ON_COORD_SET' and on in (['TRACK'],['SLEW']):
                if self.target is not None and self.motion_mode != on[0]:
                    raise CommandError('Cannot change the go-to mode during a move')
                self.motion_mode=on[0]
                self.mode_property()
            elif item.tag=='newSwitchVector' and name=='TELESCOPE_ABORT_MOTION' and on==['ABORT']:
                self.backend.abort()
                self.target=None
                self.state='Idle'
                self.switches(name,{'ABORT':False})
                self.refresh()
            elif item.tag=='newSwitchVector' and name=='TELESCOPE_TRACK_STATE' and on in (['TRACK_ON'],['TRACK_OFF']):
                if on==['TRACK_ON'] and not self.allow_motion:
                    raise CommandError('Bridge is read-only')
                self.backend.request('tracking',{'Tracking':'true' if on==['TRACK_ON'] else 'false'})
                if on==['TRACK_OFF']:
                    self.target=None
                self.refresh()
            else:
                raise CommandError('This telescope does not expose that operation')
        except CommandError as err:
            message=str(err)
            logger.debug('INDI rejected %s: %s', name, message)
            if name=='CONNECTION':
                self.connection(note=message)
            elif name==COORD:
                self.state='Alert'
                if self.coords is not None:
                    self.coordinates(note=message)
                else:
                    self.emit(self.send('message',message=message))
            else:
                self.emit(self.send('message',message=message))

    def run(self):
        stream=IndiStream()
        self.peer.settimeout(.14)
        while True:
            try:
                data=self.peer.recv(4096)
                if not data:
                    return
                if self.trace:
                    print('INDI receive:', repr(data[:1000]), flush=True)
                for item in stream.feed(data):
                    self.handle(item)
            except socket.timeout:
                pass
            if self.backend.owned and time.monotonic()-self.sent >= .42:
                try:
                    self.refresh()
                except CommandError as exc:
                    self.state='Alert'
                    self.emit(self.send('message',message=str(exc)))
                    return

    def release(self):
        if self.allow_motion:
            try:
                self.backend.abort()
            except CommandError as exc:
                logger.warning('Stop on client disconnect: %s', exc)
        try:
            self.backend.close()
        except CommandError as exc:
            logger.warning('Release App connection: %s', exc)


class LocalIndiBridge:
    def __init__(self, alpaca_port):
        self.alpaca_port = alpaca_port
        self.stop = Event()
        self.peer = None
        self.listener = socket.socket()
        try:
            if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.listener.bind((LOOPBACK, 0))
            self.port = self.listener.getsockname()[1]
            self.listener.listen(1)
            self.listener.settimeout(.2)
            self.thread = Thread(target=self._run, daemon=True, name='kstars-indi')
            self.thread.start()
        except BaseException:
            self.listener.close()
            raise

    def _run(self):
        from telescope_coordinates import date_to_j2000, j2000_to_date
        while not self.stop.is_set():
            try:
                peer, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with peer:
                self.peer = peer
                if self.stop.is_set():
                    return
                session = Session(peer, Alpaca(self.alpaca_port, APP_NAME), True, j2000_to_date, date_to_j2000)
                try:
                    session.run()
                except (OSError, ET.ParseError) as exc:
                    logger.debug('INDI client closed: %s', exc)
                finally:
                    self.peer = None
                    session.release()

    def close(self):
        self.stop.set()
        self.listener.close()
        peer = self.peer
        if peer is not None:
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
