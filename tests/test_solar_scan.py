"""Solar geometry and sparse-source point power, independent of hardware."""
import numpy as np
import pytest
from solar_scan import offset_azel, relative_offset, scan_grid, PointPower, half_power_width


def test_large_horizontal_offsets_are_great_circle_not_plain_azimuth():
    az,el=offset_azel(180,60,30,0)
    x,y=relative_offset(180,60,az,el)
    assert x==pytest.approx(30) and y==pytest.approx(0,abs=1e-10)
    assert az!=pytest.approx(210) and el<60


def test_raster_is_serpentine_and_cross_has_unique_center():
    p=scan_grid('raster',12,6,5,3)
    assert len(p)==15 and [x['x_deg'] for x in p[:5]]==[-12,-6,0,6,12]
    assert [x['x_deg'] for x in p[5:10]]==[12,6,0,-6,-12]
    cross=scan_grid('cross',12,6,5,3)
    assert len(cross)==7 and sum(x['x_deg']==0 and x['y_deg']==0 for x in cross)==1


@pytest.mark.parametrize('args', [('raster',float('nan'),6,5,3),('raster',12,6,1001,3),('bad',12,6,5,3)])
def test_bad_plan_is_rejected(args):
    with pytest.raises(ValueError):scan_grid(*args)


def test_partial_point_exposure_is_saved_without_waiting_for_half_second_bucket():
    p=PointPower(1419,1420)
    f=np.linspace(1419,1420,8)
    p.add(f,np.zeros(8),.01,{'x_deg':1.,'y_deg':2.})
    p.add(f,np.full(8,10*np.log10(9)),.03,{'x_deg':2.,'y_deg':3.})
    r=p.result()
    assert r['effective_seconds']==pytest.approx(.04)
    assert r['mean_psd_linear']==pytest.approx(7)
    assert r['mean_actual_x_deg']==pytest.approx(1.75)
    assert r['frame_count']==2


def test_missing_or_nonfinite_band_samples_do_not_turn_into_real_pixels():
    p=PointPower(10,11)
    assert not p.add(np.arange(8.),np.zeros(8),.1,{})
    assert p.result()['mean_psd_linear'] is None
    with pytest.raises(ValueError):PointPower(11,10)


def test_width_needs_both_half_power_crossings_and_background():
    x=np.linspace(-30,30,61);y=3+10*np.exp(-4*np.log(2)*(x/12)**2)
    r=half_power_width(x,y)
    assert r['fwhm_deg']==pytest.approx(12,abs=.05)
    assert half_power_width(np.arange(5),np.arange(5)) is None


def test_fft_receipt_bounds_span_all_iq_chunks_not_just_processing_time():
    import queue,threading
    from dsp import IQChunkReader
    from rtl_sdr_receiver import IQSampleBlock
    source=queue.Queue()
    for start in (1.,2.):
        b=IQSampleBlock(np.ones(4,dtype=np.int16),np.zeros(4,dtype=np.int16),int(start*4))
        b.received_begin=start;b.received_end=start+.1;source.put(b)
    reader=IQChunkReader(source,threading.Event(),None)
    assert reader.read_into(np.empty(8,dtype=np.complex64),8)
    assert reader.frame_received_begin==1. and reader.frame_received_end==2.1
