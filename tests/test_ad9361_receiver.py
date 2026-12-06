"""HIS1 firmware packet contract; no hardware or external network required."""
import queue
import socket
import struct
import time

import numpy as np
import pytest

from ad9361_receiver import BLOCK_SAMPLES, PER_PACKET, His1Assembler, Ad9361Receiver


def packets(block_id, i=None, q=None):
    i = np.arange(BLOCK_SAMPLES, dtype=np.int16) % 2048 if i is None else i
    q = -i if q is None else q
    pairs = np.column_stack((q, i)).astype('<i2')
    return [struct.pack('<4sIHH', b'HIS1', block_id, start//PER_PACKET,
                        min(PER_PACKET, BLOCK_SAMPLES-start)) + pairs[start:start+PER_PACKET].tobytes()
            for start in range(0, BLOCK_SAMPLES, PER_PACKET)]


def emit(assembler, block_id, **kwargs):
    result = None
    for p in packets(block_id, **kwargs):
        result = assembler.feed(p, now=0.) or result
    return result


def test_out_of_order_packets_decode_i_high_q_low_and_scale_12_bit():
    a = His1Assembler()
    p = packets(5)
    assert a.feed(p[-1], now=0.) is None
    assert a.feed(p[-1], now=0.) is None
    result = None
    for item in p[:-1][::-1]:
        result = a.feed(item, now=0.) or result
    i, q = result
    expected = (np.arange(BLOCK_SAMPLES) % 2048)*16
    np.testing.assert_array_equal(i, expected)
    np.testing.assert_array_equal(q, -expected)
    assert result.discontinuity and a.complete_blocks == 1 and a.duplicate_packets == 1


def test_short_wrong_count_and_out_of_range_packets_never_fill_a_block():
    a = His1Assembler()
    good = packets(1)[0]
    bad = [b'HIS1', good[:-4], good+b'\0', good[:8]+struct.pack('<HH', 99, PER_PACKET)+good[12:],
           good[:10]+struct.pack('<H', PER_PACKET-1)+good[12:]]
    for p in bad: assert a.feed(p, now=0.) is None
    assert a.invalid_packets == len(bad) and a.complete_blocks == 0


def test_incomplete_blocks_are_bounded_and_expire_without_zero_fill():
    a = His1Assembler(max_blocks=2, timeout=.2)
    for n in range(3): assert a.feed(packets(n)[0], now=0.) is None
    assert a.pending_blocks == 2 and a.incomplete_blocks == 1
    a.expire(now=1.)
    assert a.pending_blocks == 0 and a.incomplete_blocks == 3 and a.complete_blocks == 0


def test_duplicates_old_blocks_and_wrap_never_reenter_the_average():
    a = His1Assembler()
    assert emit(a, 0xffffffff) is not None
    assert emit(a, 0) is not None
    assert emit(a, 0) is None
    assert emit(a, 0xffffffff) is None
    assert emit(a, 2) is not None
    assert emit(a, 1) is None
    assert a.complete_blocks == 3 and a.missing_blocks == 1


def test_invalid_adc_codes_are_rejected_instead_of_wrapped():
    a = His1Assembler()
    i = np.full(BLOCK_SAMPLES, 3000, dtype=np.int16)
    assert emit(a, 0, i=i) is None
    assert a.invalid_sample_blocks == 1


def test_conflicting_retransmission_discards_the_entire_capture():
    a=His1Assembler()
    old=packets(7,i=np.full(BLOCK_SAMPLES,100,dtype=np.int16))
    new=packets(7,i=np.full(BLOCK_SAMPLES,700,dtype=np.int16))
    assert a.feed(old[0],now=0.) is None
    for p in new:assert a.feed(p,now=.01) is None
    assert a.complete_blocks==0 and a.conflicting_blocks==1


@pytest.mark.parametrize('expired',[True,False])
def test_retired_block_cannot_be_resurrected_by_late_packets(expired):
    a=His1Assembler(max_blocks=2,timeout=.2)
    p=packets(0);a.feed(p[0],now=0.)
    if expired:a.expire(now=.3)
    else:
        a.feed(packets(1)[0],now=0.);a.feed(packets(2)[0],now=0.)
    for item in p[1:]+p[:1]:assert a.feed(item,now=.31) is None
    assert a.complete_blocks==0


def test_sequence_window_stays_bounded_and_rejects_ancient_retired_id():
    a=His1Assembler(max_blocks=2)
    for n in range(600):a.feed(packets(n)[0],now=0.)
    for p in packets(0):assert a.feed(p,now=.01) is None
    assert a.pending_blocks<=2 and a.retired_blocks<=256


def test_udp_receiver_releases_port_and_preserves_only_real_exposure():
    output = queue.Queue(maxsize=2)
    r = Ad9361Receiver(output, bind_host='127.0.0.1', port=0)
    r.start(freq_hz=1420655751., fs_hz=40e6, bw_hz=5e6, gain_reduction=60,
            agc=False, agc_setpoint=-60, lna_state=0, rtl_agc=False, ppm=0)
    port = r.port
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for p in packets(0): sender.sendto(p, ('127.0.0.1', port))
        block = output.get(timeout=2)
        assert len(block[0]) == BLOCK_SAMPLES and r.initialized
        assert r.telemetry()['effective_seconds'] == pytest.approx(BLOCK_SAMPLES/40e6)
        with pytest.raises(RuntimeError): r.set_frequency(1420e6)
    finally: r.stop()
    assert not r.initialized
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(('127.0.0.1', port))
