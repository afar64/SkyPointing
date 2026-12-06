"""Windows ENOBUFS must not permanently terminate an established IQ receiver."""
import queue
import socket
import threading
import time

import pytest

from ad9361_receiver import Ad9361Receiver, His2Assembler
from test_ad9361_his2 import packets


class SocketBufferFull(OSError):
    winerror = 10055


@pytest.mark.parametrize('operation', ['hello', 'receive'])
def test_windows_10055_recovers_and_counts_only_complete_real_blocks(operation):
    output=queue.Queue()
    receiver=Ad9361Receiver(output,protocol='HIS2')
    receiver.nonce=123;receiver.endpoint=('192.168.1.10',1234)
    receiver.assembler=His2Assembler(receiver.nonce)
    wire=iter(packets(0,receiver.nonce))

    class RecoveringSocket:
        failed=False
        def sendto(self,*args):
            if operation=='hello' and not self.failed:
                self.failed=True
                raise SocketBufferFull('system buffer temporarily unavailable')
        def recvfrom(self,*args):
            if operation=='receive' and not self.failed:
                self.failed=True
                raise SocketBufferFull('system buffer temporarily unavailable')
            try:return next(wire),receiver.endpoint
            except StopIteration:
                receiver._stop.set()
                raise socket.timeout()

    receiver._socket=RecoveringSocket()
    worker=threading.Thread(target=receiver._receive)
    worker.start();worker.join(timeout=3)
    assert not worker.is_alive()
    assert not receiver.last_error,receiver.last_error
    assert output.qsize()==1
    assert receiver.samples_received==8192
    assert receiver.telemetry()['transient_socket_errors']==1
    assert receiver.telemetry()['last_transient_socket_operation']==operation


def test_permanent_socket_errors_still_stop_visibly():
    receiver=Ad9361Receiver(queue.Queue(),protocol='HIS2')
    receiver.nonce=123;receiver.endpoint=('192.168.1.10',1234)
    class BrokenSocket:
        def sendto(self,*args):raise OSError(10038,'invalid socket')
    receiver._socket=BrokenSocket()
    receiver._receive()
    assert '10038' in receiver.last_error
    assert receiver.samples_received==0


def test_stop_interrupts_resource_backoff_without_inventing_exposure():
    receiver=Ad9361Receiver(queue.Queue())
    retrying=threading.Event()
    class FullSocket:
        def recvfrom(self,*args):
            retrying.set()
            raise SocketBufferFull('system buffer temporarily unavailable')
        def close(self):pass
    receiver._socket=FullSocket()
    receiver._thread=threading.Thread(target=receiver._receive)
    receiver._thread.start()
    try:
        assert retrying.wait(1)
        started=time.monotonic()
        receiver.stop()
        assert time.monotonic()-started<1
        assert receiver.samples_received==0
        assert receiver.transient_socket_errors>=1
        assert not receiver.initialized
    finally:
        if receiver._thread is not None:receiver.stop()
