"""Mount adapter checks are read-only; the motion callback must never touch Tk."""
from datetime import datetime,timezone
import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock
import astro_math as am
from observation_queue_panel import AppObservationAdapter,target_azel
from observation_scheduler import ObservationJob


def test_slew_callback_uses_snapshots_instead_of_tk_from_worker():
    main=threading.get_ident();calls=[];errors=[]
    def lat():
        assert threading.get_ident()==main
        return 25.
    def lon():
        assert threading.get_ident()==main
        return 110.
    cfg=dict(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,az_sign=1,el_sign=1,
        pan_drive_sign=1,tilt_drive_sign=1,tilt_min=.3,tilt_max=73.5)
    def worker(*args):
        try:calls.append(args[-1](time.time()))
        except Exception as exc:errors.append(exc)
    h=SimpleNamespace(_site_lat=lat,_site_lon=lon,_cfg=cfg,_pan_limits={'low':.5,'high':303.3},
        ptz=SimpleNamespace(latest={'pan':180.,'tilt':45.,'t':time.time()}),_goto_busy=lambda:False,_goto_worker=worker)
    jd=am.julian_day(datetime.now(timezone.utc));ra,dec=am.alt_az_to_ra_dec(180.,45.,25.,am.lst_deg(jd,110.))
    adapter=AppObservationAdapter(h)
    try:
        adapter.slew(ObservationJob('fake',ra,dec))
        h._goto_thread.join(2)
        assert not h._goto_thread.is_alive() and not errors
        assert len(calls)==1
    finally:adapter.close()


def test_sun_target_is_recomputed_at_each_callback_time():
    job=ObservationJob('sun',0,0,kind='sun',min_altitude=0)
    at=datetime(2026,11,17,4,tzinfo=timezone.utc).timestamp()
    first=target_azel(job,at,25.3183,110.4089)
    later=target_azel(job,at+600,25.3183,110.4089)
    assert first!=later and first[1]>0
