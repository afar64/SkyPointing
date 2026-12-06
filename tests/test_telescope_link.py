"""Stellarium control path and coordinates without connecting physical hardware."""
from datetime import datetime, timezone
from types import SimpleNamespace
import time
from unittest import mock

import numpy as np
import pytest

from telescope_coordinates import j2000_to_date, date_to_j2000
from telescope_link import TelescopeAppAdapter

AT=datetime(2026,11,17,4,tzinfo=timezone.utc)


def host():
    h=SimpleNamespace(ptz=SimpleNamespace(connected=True,latest=dict(pan=180.,tilt=45.,t=AT.timestamp())),
        _cfg={'pan_c':180.,'tilt_c':45.,'az_c':180.,'el_c':45.,'az_sign':1,'el_sign':1,
              'pan_drive_sign':1,'tilt_drive_sign':1,'tilt_min':0.,'tilt_max':73.5},
        _pan_limits={'low':.5,'high':303.3},_survey=None,_jog_mask=0,_jog_thread=None,
        _selected=None,_goto_state=None,_goto_thread=None,
        _goto_busy=lambda:False,_calibrated=lambda:True,
        _site_lat=lambda:25.3183,_site_lon=lambda:110.4089,
        _az_el_from_pan_tilt=lambda p,t:(180.,45.),
        chart=SimpleNamespace(set_selection=mock.Mock()),
        track_var=SimpleNamespace(get=lambda:False,set=mock.Mock()),
        _on_sky_select=mock.Mock(),_goto_selected=mock.Mock(return_value=True),
        _tracking_changed=mock.Mock(),_stop_all=mock.Mock(),_log=mock.Mock())
    h._on_sky_select.side_effect=lambda selection:setattr(h,'_selected',selection)
    return h


def test_epoch_precession_matches_independent_astropy_fk5():
    from astropy.coordinates import SkyCoord,FK5
    from astropy.time import Time
    import astropy.units as u
    # Mean FK5 precession differs slightly between IAU1976 and the newer model.
    ra,dec=j2000_to_date(83.00167,-.2991,AT)
    expected=SkyCoord(83.00167*u.deg,-.2991*u.deg,frame=FK5(equinox=Time('J2000'))).transform_to(FK5(equinox=Time(AT)))
    assert abs(ra-expected.ra.deg)<.001 and abs(dec-expected.dec.deg)<.001
    assert abs(ra-83.00167)>.1  # Ignoring epoch is a real systematic pointing error.
    np.testing.assert_allclose(date_to_j2000(ra,dec,AT),(83.00167,-.2991),atol=1e-10)


def test_position_is_encoder_feedback_converted_to_j2000_not_requested_target():
    h=host();a=TelescopeAppAdapter(h,utc=lambda:AT)
    state=a.position()
    assert state is not None and state['frame']=='J2000'
    assert 0<=state['ra_deg']<360 and -90<=state['dec_deg']<=90
    h.ptz.latest['t']-=2
    assert a.position() is None
    h.ptz.latest['t']=AT.timestamp()+5
    assert a.position() is None


def test_external_goto_uses_normal_calibrated_closed_loop_and_tracks_only_when_requested():
    h=host();a=TelescopeAppAdapter(h,utc=lambda:AT)
    pos=a.position()
    a.goto(pos['ra_deg'],pos['dec_deg'],track=False)
    h._goto_selected.assert_called_once_with(quiet=True)
    selection=h._on_sky_select.call_args.args[0]
    assert selection['coordinate_epoch']=='J2000'
    assert selection['external_j2000']==[pos['ra_deg'],pos['dec_deg']]
    h.track_var.set.assert_not_called()


@pytest.mark.parametrize('change', ['disconnected','uncalibrated','stale','busy','scan','jog','tracking','unreachable'])
def test_remote_motion_cannot_bypass_existing_mount_guards(change):
    h=host();a=TelescopeAppAdapter(h,utc=lambda:AT);pos=a.position()
    if change=='disconnected':h.ptz.connected=False
    elif change=='uncalibrated':h._calibrated=lambda:False
    elif change=='stale':h.ptz.latest['t']-=5
    elif change=='busy':h._goto_busy=lambda:True
    elif change=='scan':h._survey={'type':'observation_queue'}
    elif change=='jog':h._jog_mask=1
    elif change=='tracking':h.track_var.get=lambda:True
    elif change=='unreachable':h._cfg['tilt_max']=10
    with pytest.raises((ValueError,RuntimeError)):
        a.goto(pos['ra_deg'],pos['dec_deg'])
    h._goto_selected.assert_not_called()


def test_disarming_stops_only_the_link_owned_motion():
    h=host();a=TelescopeAppAdapter(h,utc=lambda:AT)
    a.abort_owned();h._stop_all.assert_not_called()
    pos=a.position();a.goto(pos['ra_deg'],pos['dec_deg'],track=True)
    h.track_var.set.assert_called_once_with(True)
    a.abort_owned();h._stop_all.assert_called_once()


def test_link_target_epoch_recomputed_at_observation_time():
    import star_ptz_window as spw
    h=host();a=TelescopeAppAdapter(h,utc=lambda:AT);pos=a.position()
    a.goto(pos['ra_deg'],pos['dec_deg'])
    with mock.patch.object(spw,'_utc_now',return_value=AT):
        az,el=spw.StarPtzWindow._target_azel(h,h._selected)
    np.testing.assert_allclose((az,el),(180.,45.),atol=1e-10)
