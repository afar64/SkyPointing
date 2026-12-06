"""Real Tk integration controls and exports, without connecting a receiver."""
import json
import os
import tkinter as tk
from unittest import mock

import numpy as np
import pytest

from app_settings import SOURCE_MODE_LOCAL,SOURCE_MODE_RSP1,SOURCE_MODE_AD9361,load_source_settings
from integration import MANUAL_AVERAGE_METHOD,IFAverageIntegrator
from rsp1_native_integration import NativeNoncoherentIntegrator
from spectrum_window import SpectrumWindow


@pytest.fixture(scope='module')
def root():
    import theme
    theme.configure_matplotlib()
    window=tk.Tk();window.withdraw();theme.apply(window)
    yield window
    window.destroy()


@pytest.mark.parametrize('source',[SOURCE_MODE_LOCAL,SOURCE_MODE_RSP1,SOURCE_MODE_AD9361])
def test_manual_controls_stop_export_and_mode_switching(root,tmp_path,source):
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        window=SpectrumWindow(root,settings=dict(mode=source,integration_method=MANUAL_AVERAGE_METHOD,agc=False))
        window.withdraw()
        try:
            window.analysis_nfft=512;window.nfft_var.set(512)
            assert window.integration_method_var.get()==MANUAL_AVERAGE_METHOD
            window.open_integration_window();window.integration_window.withdraw()
            assert MANUAL_AVERAGE_METHOD in window.integration_method_combo['values']
            assert window.integration.manual_stop
            assert isinstance(window.integration,NativeNoncoherentIntegrator)==(source==SOURCE_MODE_RSP1)
            assert str(window.integration_duration_entry['state'])=='disabled'
            assert str(window.if_dynamic_entry['state'])=='disabled'
            assert str(window.integration_stop_button['state'])=='normal'
            window.integration_duration_var.set('invalid unused')
            window.if_intermediate_var.set('invalid unused');window.if_dynamic_var.set('invalid unused')
            window.start_integration()
            assert window.integration.manual_stop and not window.integration.finished
            f=np.linspace(1419.,1421.,512)
            for power in (1.,9.,2.):
                window.integration_pending.append((f,np.full(512,10*np.log10(power)),512,512))
            for _ in range(3):
                window._update_integration()
            assert window.integration.frame_count==3
            assert '累计' in window.integration_status_var.get()
            assert ' / ' not in window.integration_status_var.get()
            window.toggle_integration_pause();assert window.integration.paused
            window.integration_pending.append((f,np.full(512,50.),512,512));window._update_integration()
            assert window.integration.frame_count==3
            window.toggle_integration_pause();assert not window.integration.paused
            window.integration_stop_button.invoke()
            assert window.integration.finished
            assert str(window.integration_pause_button['state'])=='disabled'
            assert str(window.integration_stop_button['state'])=='disabled'
            window.integration_pending.append((f,np.full(512,50.),512,512));window._update_integration()
            assert '已停止' in window.integration_status_var.get()
            payload=window._integration_export_payload()
            assert payload['frame_count']==3 and payload['duration_seconds'] is None
            assert payload['finished'] and payload['averaging']['stopping']=='manual'
            assert payload['averaging']['mode']=='cumulative_average'
            np.testing.assert_allclose(payload['average_power_linear'],4.,rtol=2e-7)
            json.dumps(payload,allow_nan=False)
            assert load_source_settings()[0]['integration_method']==MANUAL_AVERAGE_METHOD
            power_config=window._background_config()
            # Reset starts afresh; timed and sliding modes retain their rules.
            window.start_integration();assert window.integration.frame_count==0 and not window.integration.finished
            window.integration_method_var.set('IF Average')
            window.if_intermediate_var.set('2');window.if_dynamic_var.set('2');window.start_integration()
            assert isinstance(window.integration,IFAverageIntegrator) and not window.integration.manual_stop
            assert str(window.integration_stop_button['state'])=='disabled'
            for power in (1.,3.,5.,7.,9.,11.):
                window.integration_pending.append((f,np.full(512,10*np.log10(power)),512,512))
            for _ in range(6):
                window._update_integration()
            np.testing.assert_allclose(window.integration.average_linear(),((np.sqrt(6)+np.sqrt(10))/2)**2,rtol=1e-6)
            window.integration_method_var.set('定时累计');window.integration_duration_var.set('0.001')
            window.start_integration()
            assert not window.integration.manual_stop and str(window.integration_duration_entry['state'])=='normal'
            assert window._background_config()==power_config
            window.integration.add(np.zeros(512),.1);assert window.integration.finished
        finally:
            if hasattr(window.integration,'close'):window.integration.close()
            window._on_close()
