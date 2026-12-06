"""Filtered HIS2 retains fractional sample precision and rejects mixed profiles."""
import struct
import numpy as np
from ad9361_receiver import His2Assembler, HIS2_HEADER, HIS2_PER_PACKET

def packets(block_id=1,nonce=123,flags=2,bits=16):
    # On-wire Q,I. Include fractional LSBs and both int16 limits.
    words=np.column_stack((np.arange(8192)*7-32768,np.arange(8192)*5-12001)).astype('<i2')
    for start in range(0,8192,HIS2_PER_PACKET):
        n=min(HIS2_PER_PACKET,8192-start)
        yield HIS2_HEADER.pack(b'HIS2',2,72,flags,7,block_id,start,n,8192,
            3000000,1420655750,1420405751,123456,60000,bits,start//HIS2_PER_PACKET,2000000,nonce)+words[start:start+n].tobytes()

def test_filtered_his2_does_not_shift_int16_or_discard_fractional_bits():
    a=His2Assembler(123);block=None
    for p in reversed(list(packets())):block=a.feed(p,now=1.) or block
    assert block is not None
    np.testing.assert_array_equal(block[0],np.arange(8192)*5-12001)
    np.testing.assert_array_equal(block[1],np.arange(8192)*7-32768)
    assert block.radio_metadata['adc_bits']==12
    assert block.radio_metadata['iq_word_bits']==16
    assert block.radio_metadata['continuous_capture_declared']
    # FFT boundaries remain conservative, including after dropped network data.
    assert block.discontinuity

def test_filtered_profile_change_is_rejected_before_mixing_integration():
    a=His2Assembler(123)
    for p in packets():a.feed(p,now=1.)
    changed=list(packets(block_id=2))
    for p in changed:
        p=p[:28]+struct.pack('<I',2500000)+p[32:]
        assert a.feed(p,now=1.1) is None
    assert a.configuration_changes==len(changed) and a.complete_blocks==1

def test_filtered_unrecognized_flag_bit_combinations_are_rejected():
    for flags,bits in ((3,16),(2,12),(6,16),(2,14)):
        a=His2Assembler(123)
        assert a.feed(next(packets(flags=flags,bits=bits))) is None
        assert a.invalid_packets==1

def test_filtered_packet_loss_cannot_create_a_short_or_stitched_block():
    a=His2Assembler(123,timeout=.1)
    for p in list(packets())[1:]:assert a.feed(p,now=0.) is None
    a.expire(now=.2)
    for p in packets():assert a.feed(p,now=.21) is None
    block=None
    for p in packets(block_id=3):block=a.feed(p,now=.22) or block
    assert block is not None and block.block_id==3
    assert a.complete_blocks==1 and a.incomplete_blocks==1
