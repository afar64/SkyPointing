"""Real App controls, science FFT and lossless API float recording; no hardware."""
import json
import os
import time
import tkinter as tk
from unittest import mock
import numpy as np
import theme
import spectrum_window as sw
from app_settings import SOURCE_MODE_RSA,SOURCE_MODE_LOCAL
from rsa_receiver import RsaReceiver
from test_rsa_receiver import FakeDevice


def test_rsa_source_uses_api_readback_relative_units_and_float_recording(tmp_path):
    class Device(FakeDevice):
        def read(self,stop):
            if stop.wait(.03):return None
            self.index+=1
            angle=2*np.pi*37*np.arange(8192)/8192
            return (1e-7*np.exp(1j*angle)).astype(np.complex64),self.index*100000,0
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}),mock.patch.object(sw,'RsaReceiver',
            side_effect=lambda q,**kw:RsaReceiver(q,device_factory=Device)):
        theme.configure_matplotlib();root=tk.Tk();root.withdraw();theme.apply(root)
        w=sw.SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_RSA,agc=False));w.withdraw()
        try:
            assert SOURCE_MODE_RSA in w.source_mode_combo.cget('values')
            assert '参考电平' in w.gain_field_label.cget('text')
            assert str(w.rtl_agc_check.cget('state'))=='disabled'
            assert str(w.agc_check.cget('state'))=='disabled'
            w.open_integration_window();w.integration_window.withdraw()
            w.toggle_save();w._start_receiver_now()
            assert w.running and w.sample_rate_hz==3500000 and w.center_hz==1420000000
            deadline=time.monotonic()+5
            while w.analysis_frames<4 and time.monotonic()<deadline:root.update();time.sleep(.01)
            assert w.analysis_frames>=4,w.analysis_error
            config=w._background_config()
            assert config['power_unit']=='relative_API_IQ_unit_squared_per_Hz'
            assert config['reference_level_dbm']==0 and config['gain_reduction_db'] is None
            assert w.integration.power_unit=='relative_API_IQ_unit_squared_per_Hz'
            w._stop_analysis_worker();w._stop_save()
            raw=np.fromfile(w.save_path,dtype='<f4')
            assert np.any((abs(raw)>0)&(abs(raw)<1e-6))
            meta=json.loads(w.save_meta_path.read_text())
            assert meta['bytes_expected']==w.save_path.stat().st_size
            assert meta['format']=='interleaved float32 little-endian IQ'
            index=w.save_path.with_suffix('.records.jsonl')
            rows=[json.loads(line) for line in index.read_text().splitlines()]
            assert sum(row['sample_count'] for row in rows)==w.save_samples
            assert all(row['independent_record'] for row in rows)
            assert w.analysis_samples==w.analysis_frames*8192
            w.stop_receiver()
            w.toggle_save();path=w.save_path
            w.source_mode_var.set(SOURCE_MODE_LOCAL);w._on_source_mode_selected()
            assert w.save_file is None and path.is_file()
        finally:
            w._on_close();root.destroy()
