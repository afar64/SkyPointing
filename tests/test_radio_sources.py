from datetime import datetime, timezone

import pytest

from radio_source_panel import RadioSource, radio_source_positions


def test_altitude_transit_and_motion_rank_different_sources_across_zero():
    at = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    targets = (RadioSource('before transit', 1, 0), RadioSource('highest', 350, 30),
               RadioSource('below horizon', 0, -80))
    lst, altitude = radio_source_positions(at, 30, 78.53938163, sources=targets)
    assert lst == pytest.approx(359)
    assert altitude[0].source.name == 'highest'
    _, transits = radio_source_positions(at, 30, 78.53938163, sources=targets, sort='transit')
    assert transits[0].hour_angle_deg == pytest.approx(-2, abs=0.001)
    assert transits[0].hours_to_transit * 60 == pytest.approx(7.978, abs=0.01)
    _, motion = radio_source_positions(at, 30, 78.53938163, sources=targets, sort='slew',
                                       route=lambda az, el: (2, 1) if az < 180 else (90, 3))
    assert [row.source.name for row in motion] == ['before transit', 'highest', 'below horizon']

def test_reject_naive_time():
    with pytest.raises(ValueError):
        radio_source_positions(datetime(2026, 1, 1), 30, 120)


def test_invalid_sort_rejected():
    with pytest.raises(ValueError):
        radio_source_positions(datetime(2026, 1, 1, tzinfo=timezone.utc), 30, 120, sort='bad')


def test_external_control_keeps_target():
    from types import SimpleNamespace
    from star_ptz_window import StarPtzWindow
    ui = SimpleNamespace(_mount_external_active=True, _log=lambda msg: None)
    assert StarPtzWindow._select_radio_source(ui, None) is False


def test_expired_feedback_offers_no_slew():
    from types import SimpleNamespace
    from star_ptz_window import StarPtzWindow
    ui = SimpleNamespace(ptz=SimpleNamespace(connected=True, latest=dict(t=1., pan=0., tilt=0.)), _calibrated=lambda:True)
    assert StarPtzWindow._radio_source_route(ui) is None


def test_select_only_updates_chart():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from star_ptz_window import StarPtzWindow
    ui = SimpleNamespace(chart=Mock(), _survey=None, _goto_busy=lambda:False,
                         track_var=SimpleNamespace(get=lambda:False), _on_chart_pick=Mock())
    assert StarPtzWindow._select_radio_source(ui, RadioSource('test', 21., 36.))
    sel=ui._on_chart_pick.call_args.args[0]
    assert sel['coordinate_epoch']=='J2000' and sel['external_j2000']==(21.,36.)
    ui.chart.set_selection.assert_called_once_with(sel)
    ui.chart.center_on_radec.assert_called_once_with(sel['ra'],sel['dec'])
