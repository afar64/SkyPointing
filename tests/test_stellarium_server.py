"""Real localhost wire tests against the official Telescope TCP binary contract."""
import socket
import struct
import time
import pytest
from stellarium_server import StellariumServer,GotoDecoder,encode_position

GOTO=struct.Struct('<HHqIi')


def wire(ra=180.,dec=-45.):
    return GOTO.pack(20,0,0,round(ra/360*2**32)&0xffffffff,round(dec/360*2**32))


def eventually(fn):
    deadline=time.monotonic()+2
    while time.monotonic()<deadline:
        value=fn()
        if value:return value
        time.sleep(.01)
    raise AssertionError('server condition not reached')


def test_fragmented_and_coalesced_packets_decode_precise_signed_angles():
    d=GotoDecoder()
    assert d.feed(wire()[:7])==[]
    result=d.feed(wire()[7:]+wire(359.999,90))
    assert len(result)==2
    assert result[0]==(180.,-45.)
    assert result[1][0]==pytest.approx(359.999,abs=1e-7) and result[1][1]==90


@pytest.mark.parametrize('packet', [struct.pack('<HH',65535,0),GOTO.pack(20,0,0,0,0x40000001),
                                  GOTO.pack(20,1,0,0,0),struct.pack('<HH',0,0)])
def test_malformed_wire_cannot_become_motion(packet):
    with pytest.raises(ValueError):GotoDecoder().feed(packet)


def test_position_frame_is_exact_official_layout():
    p=encode_position(180.,-90.,123456789)
    assert len(p)==24
    assert struct.unpack('<HHqIii',p)==(24,0,123456789,0x80000000,-0x40000000,0)


def test_server_is_readonly_until_enabled_and_drops_queued_commands_on_revoke():
    server=StellariumServer(port=0);server.start()
    try:
        server.publish(dict(ra_deg=180.,dec_deg=-45.))
        with socket.create_connection(('127.0.0.1',server.port),timeout=2) as client:
            client.settimeout(2)
            packet=client.recv(24)
            assert struct.unpack('<HHqIii',packet)[3:5]==(0x80000000,-0x20000000)
            client.sendall(wire());eventually(lambda:server.status()['rejected']>0)
            assert server.take_command() is None
            server.configure(allow_motion=True,track=True)
            client.sendall(wire(120,30));eventually(lambda:server.status()['pending']>0)
            server.configure(allow_motion=False,track=False)
            assert server.take_command() is None
            server.configure(allow_motion=True,track=False)
            client.sendall(wire(200,45))
            command=eventually(server.take_command)
            assert command['ra_deg']==pytest.approx(200,abs=1e-7) and not command['track']
    finally:server.stop()


def test_disconnect_invalidates_pending_goto_and_latches_motion_off():
    s=StellariumServer(port=0);s.start();s.publish(dict(ra_deg=0.,dec_deg=0.))
    try:
        client=socket.create_connection(('127.0.0.1',s.port),timeout=2)
        eventually(lambda:s.status()['connected'])
        s.configure(allow_motion=True,track=False);client.sendall(wire())
        eventually(lambda:s.status()['pending'])
        client.close();eventually(lambda:not s.status()['connected'])
        assert s.take_command() is None and not s.status()['allow_motion']
        assert s.consume_disconnect()
    finally:s.stop()


def test_invalid_position_closes_client_instead_of_broadcasting_stale_success():
    s=StellariumServer(port=0);s.start();s.publish(dict(ra_deg=0.,dec_deg=0.))
    try:
        client=socket.create_connection(('127.0.0.1',s.port),timeout=2);client.settimeout(2)
        assert len(client.recv(24))==24
        s.publish(None)
        assert client.recv(24)==b''
        client.close()
    finally:s.stop()


def test_shutdown_releases_port_and_does_not_accept_remote_interfaces():
    with pytest.raises(ValueError):StellariumServer(host='0.0.0.0')
    s=StellariumServer(port=0);s.start();port=s.port;s.stop()
    with socket.socket() as check:check.bind(('127.0.0.1',port))
