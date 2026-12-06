"""All-frame manual averaging must remain distinct from timed and sliding modes."""
from collections import deque
from types import SimpleNamespace
import threading
from unittest import mock

import numpy as np
import pytest

from integration import BackgroundReference, NoncoherentIntegrator
from integration_panel import IntegrationPanelMixin
from rsp1_native_integration import NativeNoncoherentIntegrator

METHOD='累计平均／手动停止'


@pytest.mark.parametrize('factory',[NoncoherentIntegrator,NativeNoncoherentIntegrator])
def test_all_frames_remain_in_manual_average_past_24_hours_until_stopped(factory):
    average=factory(.1,manual_stop=True)
    try:
        for power in (1.,9.,2.):
            assert average.add(np.full(512,10*np.log10(power)),40000.)
        assert average.elapsed_seconds==120000. and not average.finished
        np.testing.assert_allclose(average.average_linear(),4.,rtol=1e-12)
        assert average.toggle_pause()
        assert not average.add(np.full(512,50.),1.)
        assert average.toggle_pause()
        average.stop()
        assert average.finished and not average.paused and not average.active
        assert not average.add(np.full(512,50.),1.)
        assert not average.toggle_pause()
        np.testing.assert_allclose(average.average_linear(),4.,rtol=1e-12)
        assert average.frame_count==3
        average.reset()
        assert average.manual_stop and average.frame_count==0 and not average.finished
        assert average.add(np.zeros(512),100000.) and not average.finished
    finally:
        if hasattr(average,'close'):average.close()


def test_stop_before_first_frame_blocks_late_input():
    average=NoncoherentIntegrator(manual_stop=True)
    average.stop()
    assert not average.add(np.zeros(512),.1)
    assert average.average_linear() is None
    average.reset()
    assert average.add(np.zeros(512),.1)


def test_timed_average_still_finishes_at_its_target():
    average=NoncoherentIntegrator(.2)
    average.add(np.zeros(512),.2)
    assert average.finished and not average.manual_stop


@pytest.mark.parametrize('native',[False,True])
def test_manual_backend_does_not_parse_unused_dynamic_or_duration_values(native):
    value=lambda v:SimpleNamespace(get=lambda:v)
    host=SimpleNamespace(receiver=None,source_mode_var=value('RSP1 (SDRplay)' if native else '本地USB'),
        integration_method_var=value(METHOD),integration=NoncoherentIntegrator(),
        if_intermediate_var=value('invalid'),if_dynamic_var=value('invalid'),sample_rate_hz=1.5e6)
    IntegrationPanelMixin._configure_integration_backend(host)
    try:
        assert host.integration.manual_stop
        assert isinstance(host.integration,NativeNoncoherentIntegrator)==native
    finally:
        if hasattr(host.integration,'close'):host.integration.close()


def test_manual_stop_is_independent_of_beam_and_radiometer_consumers():
    average=NoncoherentIntegrator(manual_stop=True)
    average.add(np.zeros(8),.1);average.stop()
    f=np.linspace(1.,2.,8);observer=mock.Mock();recorder=mock.Mock()
    host=SimpleNamespace(analysis_lock=threading.Lock(),integration_pending=deque([(f,np.zeros(8),8,8)]*3),
        integration_window=None,background=BackgroundReference(),beam_observer=observer,
        radiometer=SimpleNamespace(recording=True,add=recorder),integration=average,
        integration_pending_seen=0,sample_rate_hz=800.,running=True,_update_background_status=mock.Mock(),
        integration_status_var=SimpleNamespace(set=mock.Mock()),_integration_plot_visible=lambda:False)
    IntegrationPanelMixin._update_integration(host)
    assert observer.call_count==3 and recorder.call_count==3
    assert average.frame_count==1
