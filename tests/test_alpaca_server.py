"""Alpaca management, truthful state and asynchronous UI dispatch over real HTTP."""
import json
import threading
import time
import urllib.parse
import urllib.request
from types import SimpleNamespace
import pytest
from alpaca_server import AlpacaServer,AlpacaError


def request(server,member='',*,method='GET',client=17,**fields):
    path=member if member.startswith('/') else '/api/v1/telescope/0/'+member
    data=urllib.parse.urlencode(dict(ClientID=client,ClientTransactionID=51,**fields))
    req=urllib.request.Request(f'http://127.0.0.1:{server.port}'+path+('?' + data if method=='GET' else ''),
        data=data.encode() if method=='PUT' else None,method=method,
        headers={'Content-Type':'application/x-www-form-urlencoded'})
    with urllib.request.urlopen(req,timeout=3) as response:return json.load(response)


def snapshot():
    return dict(connected=True,ra_deg=180.,dec_deg=-10.,azimuth=180.,altitude=45.,
        sitelatitude=25.3183,sitelongitude=110.4089,siteelevation=0.,
        siderealtime=12.,utcdate='2026-11-17T04:00:00Z',tracking=False,slewing=False)


@pytest.fixture
def server():
    s=AlpacaServer(port=0,discovery_port=0,command_timeout=.15);s.start();s.publish(snapshot())
    yield s
    s.stop()


def test_management_and_enum_metadata_are_real_alpaca_contract(server):
    assert request(server,'/management/apiversions')['Value']==[1]
    devices=request(server,'/management/v1/configureddevices')['Value']
    assert devices[0]['DeviceType']=='Telescope' and devices[0]['DeviceNumber']==0
    assert request(server,'alignmentmode')['Value']==0  # real AltAz, never GermanPolar
    assert request(server,'equatorialsystem')['Value']==2  # J2000, RA in hours
    assert request(server,'interfaceversion')['Value']==3
    result=request(server,'name')
    assert result['ClientTransactionID']==51 and result['ServerTransactionID']>0
    assert result['ErrorNumber']==0 and result['ErrorMessage']==''


def test_connect_readonly_and_feedback_coordinates(server):
    assert request(server,'connected',method='PUT',Connected='True')['ErrorNumber']==0
    assert request(server,'rightascension')['Value']==12.
    assert request(server,'declination')['Value']==-10.
    result=request(server,'tracking',method='PUT',Tracking='true')
    assert result['ErrorNumber']==0x40b
    assert server.take_command() is None
    server.publish(None)
    assert request(server,'rightascension')['ErrorNumber']==0x407


def dispatch(server,member,**fields):
    result=[]
    worker=threading.Thread(target=lambda:result.append(request(server,member,method='PUT',**fields)))
    worker.start();deadline=time.monotonic()+1
    command=None
    while time.monotonic()<deadline and command is None:command=server.take_command();time.sleep(.005)
    assert command is not None
    return worker,result,command


def test_slew_dispatch_returns_after_ui_acceptance_not_target_arrival(server):
    request(server,'connected',method='PUT',Connected='true')
    server.configure(allow_motion=True)
    s=snapshot();s['tracking']=True;server.publish(s)
    thread,result,command=dispatch(server,'slewtocoordinatesasync',RightAscension=6.,Declination=-20.)
    assert command['member']=='slewtocoordinatesasync' and command['parameters']['rightascension']==6.
    server.complete(command,value=None);thread.join(2)
    assert result[0]['ErrorNumber']==0
    assert request(server,'rightascension')['Value']==12.  # current feedback, not requested 6h
    assert request(server,'slewing')['Value'] is False  # sourced from UI snapshot


def test_timeout_cancels_motion_before_ui_can_execute_it(server):
    request(server,'connected',method='PUT',Connected='true');server.configure(allow_motion=True)
    result=request(server,'tracking',method='PUT',Tracking='true')
    assert result['ErrorNumber']!=0
    assert server.take_command() is None


def test_targets_and_error_values_cannot_bypass_client_ownership(server):
    request(server,'connected',method='PUT',Connected='true')
    assert request(server,'connected',method='PUT',client=18,Connected='true')['ErrorNumber']==0x40b
    assert request(server,'targetrightascension',method='PUT',TargetRightAscension=25.)['ErrorNumber']==0x401
    assert request(server,'targetdeclination')['ErrorNumber']==0x402
    assert request(server,'targetrightascension',method='PUT',TargetRightAscension=7.)['ErrorNumber']==0
    assert request(server,'targetrightascension')['Value']==7.
    assert request(server,'sideofpier')['Value']==-1
    assert request(server,'canpark')['Value'] is False
    assert request(server,'park',method='PUT')['ErrorNumber']==0x400


def test_standard_discovery_responds_with_http_port(server):
    import socket
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.settimeout(2);s.sendto(b'alpacadiscovery1',('127.0.0.1',server.discovery_port))
        assert json.loads(s.recv(256))=={'AlpacaPort':server.port}


def test_nina_loopback_broadcast_discovery_replies_from_loopback(server):
    import socket
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_BROADCAST,1);s.settimeout(.4)
        s.sendto(b'alpacadiscovery1',('127.255.255.255',server.discovery_port))
        reply,peer=s.recvfrom(256)
        assert json.loads(reply)=={'AlpacaPort':server.port} and peer[0].startswith('127.')


def test_revocation_discards_an_enqueued_command(server):
    request(server,'connected',method='PUT',Connected='true');server.configure(allow_motion=True)
    thread,result,command=dispatch(server,'tracking',Tracking='true')
    server.configure(allow_motion=False)
    assert not server.command_valid(command)
    thread.join(2);assert result[0]['ErrorNumber']!=0


def test_advertised_v3_synchronous_slew_waits_for_real_completion(server):
    request(server,'connected',method='PUT',Connected='true');server.configure(allow_motion=True)
    state=snapshot();state.update(tracking=True,slewing=True);server.publish(state)
    thread,result,command=dispatch(server,'slewtocoordinates',RightAscension=6.,Declination=-20.)
    server.complete(command)
    time.sleep(.08);assert thread.is_alive()  # Acceptance alone is not synchronous completion.
    state.update(slewing=False,last_slew_arrived=True);server.publish(state)
    thread.join(2);assert result[0]['ErrorNumber']==0
    assert request(server,'canslew')['Value'] is True
