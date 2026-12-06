"""Loopback protocol validation; wrong points and malformed spectra never enter maps."""
import json,socket,threading
import numpy as np
import pytest
from unittest import mock
from sdrsharp_scan import SharpScanClient,point_power


def reply(point_id='p1',config_id='c1'):
    return dict(ok=True,protocol=1,instance_id='test',point_id=point_id,config_id=config_id,state='complete',
        config=dict(nfft=64,sample_rate_hz=6400.,center_frequency_hz=10000.,power_unit='dBFS/Hz'),
        mean_power_linear=list(map(float,range(1,65))),frame_count=2,effective_seconds=.02,dropped_samples=0)


def test_complete_point_uses_linear_power_band_and_effective_samples():
    r=point_power(reply(),'p1','c1',.0068,.0131)
    assert r['mean_psd_linear']==pytest.approx(32.5) and r['effective_seconds']==.02


@pytest.mark.parametrize('field,value',[('point_id','old'),('config_id','old'),('state','collecting'),
    ('protocol',2),('effective_seconds',100),('dropped_samples',4),('mean_power_linear',[float('nan')]*8)])
def test_invalid_measurements_are_rejected(field,value):
    data=reply();data[field]=value
    with pytest.raises(ValueError):point_power(data,'p1','c1',.0068,.0131)


def test_client_sends_one_json_request_and_preserves_response():
    server=socket.socket();server.bind(('127.0.0.1',0));server.listen();port=server.getsockname()[1]
    requests=[]
    def serve():
        with server:
            with server.accept()[0] as connection:
                file=connection.makefile('rb');requests.append(json.loads(file.readline()))
                connection.sendall((json.dumps(reply())+'\n').encode())
    worker=threading.Thread(target=serve);worker.start()
    client=SharpScanClient(port)
    try:
        result=client.submit('poll',point_id='p1').result(timeout=2)
        assert result['point_id']=='p1' and requests[0]['protocol']==1
    finally:client.close();worker.join(timeout=2)


def test_live_guard_rejects_stopped_source_even_after_cached_ready():
    from concurrent.futures import Future
    from types import SimpleNamespace
    from sdrsharp_scan_panel import SDRSharpScanMixin
    future=Future();future.set_result(dict(ready=False,config_id='c1'))
    host=SimpleNamespace(_sharp_client=SimpleNamespace(submit=lambda command:future))
    scan=dict(phase='move',epoch='c1')
    assert not SDRSharpScanMixin._sharp_guard_move(host,scan)
    with pytest.raises(ValueError):SDRSharpScanMixin._sharp_guard_move(host,scan)


def test_status_watchdog_rejects_lost_source_during_motion():
    from concurrent.futures import Future
    from types import SimpleNamespace
    from sdrsharp_scan_panel import SDRSharpScanMixin
    future=Future();future.set_result(dict(ready=False,config_id='c1'))
    host=SimpleNamespace(_sharp_client=SimpleNamespace(submit=lambda command:future))
    scan=dict(phase='goto',epoch='c1')
    SDRSharpScanMixin._sharp_motion_watchdog(host,scan,10.)
    with pytest.raises(ValueError):SDRSharpScanMixin._sharp_motion_watchdog(host,scan,10.1)


def test_external_backend_refuses_a_second_receiver():
    from types import SimpleNamespace
    from sdrsharp_scan_panel import SDRSharpScanMixin
    host=SimpleNamespace(sharp_gain_confirmed=SimpleNamespace(get=lambda:True),spectrum=SimpleNamespace(running=True))
    with pytest.raises(ValueError,match='独占'):SDRSharpScanMixin._sharp_ready_configuration(host,{})


def test_response_trickle_has_a_total_deadline():
    import time
    server=socket.socket();server.bind(('127.0.0.1',0));server.listen();port=server.getsockname()[1]
    def serve():
        with server:
            with server.accept()[0] as connection:
                for _ in range(15):
                    try:connection.sendall(b' ')
                    except OSError:break
                    time.sleep(.05)
    worker=threading.Thread(target=serve);worker.start();client=SharpScanClient(port,timeout=.15)
    start=time.monotonic()
    try:
        with pytest.raises((OSError,ValueError)):client.request('status')
        assert time.monotonic()-start<.4
    finally:client.close();worker.join(timeout=2)


def test_close_allows_final_cancel_already_started_to_be_sent():
    server=socket.socket();server.bind(('127.0.0.1',0));server.listen();port=server.getsockname()[1]
    entered=threading.Event();release=threading.Event();received=[]
    def serve():
        with server:
            with server.accept()[0] as connection:
                received.append(connection.makefile('rb').readline())
                try:connection.sendall(b'{"ok":true,"protocol":1,"state":"cancelled"}\n')
                except OSError:pass
    worker=threading.Thread(target=serve);worker.start()
    actual_create=socket.create_connection
    class PausedSend:
        def __init__(self,*args,**kwargs):self.connection=actual_create(*args,**kwargs)
        def __enter__(self):return self
        def __exit__(self,*args):self.connection.close()
        def __getattr__(self,name):return getattr(self.connection,name)
        def sendall(self,data):entered.set();release.wait(timeout=1);return self.connection.sendall(data)
    client=SharpScanClient(port)
    try:
        with mock.patch('sdrsharp_scan.socket.create_connection',side_effect=PausedSend):
            future=client.submit('cancel',point_id='final')
            assert entered.wait(timeout=1)
            client.close();release.set()
            result=future.result(timeout=2)
        assert result['state']=='cancelled' and json.loads(received[0])['command']=='cancel'
    finally:release.set();client.close();worker.join(timeout=2)
