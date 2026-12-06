"""Asynchronous IF Average measurement backend for the existing solar PTZ scan."""
from datetime import datetime,timezone
from pathlib import Path
import json,math,time
import tkinter as tk
from tkinter import ttk,messagebox
import numpy as np
from app_settings import application_directory
from sdrsharp_scan import SharpScanClient,point_power


class SDRSharpScanMixin:
    def _sharp_build_controls(self,box,wrap):
        saved=self._cfg.get('solar_scan_settings',{})
        self.sharp_backend_var=tk.StringVar(value=saved.get('backend','App 接收源'))
        self.sharp_port_var=tk.StringVar(value=str(saved.get('sharp_port','12349')))
        self.sharp_gain_confirmed=tk.BooleanVar(value=False)
        ttk.Label(box,text='测量后端').grid(row=19,column=0,sticky='w')
        ttk.Combobox(box,textvariable=self.sharp_backend_var,values=('App 接收源','SDR# IF Average'),
                     state='readonly',width=16).grid(row=19,column=1,sticky='ew')
        ttk.Label(box,text='SDR#本机端口').grid(row=20,column=0,sticky='w')
        ttk.Entry(box,textvariable=self.sharp_port_var,width=10).grid(row=20,column=1,sticky='ew')
        ttk.Checkbutton(box,text='已确认SDR#硬件固定增益、关闭AGC',variable=self.sharp_gain_confirmed).grid(row=21,column=0,columnspan=2,sticky='w')
        ttk.Button(box,text='检查 / 连接 SDR#',command=self._sharp_connect).grid(row=22,column=0,columnspan=2,sticky='ew')
        self.sharp_info_var=tk.StringVar(value='外部模式只控制云台，不在App打开RSP1/RTL。')
        ttk.Label(box,textvariable=self.sharp_info_var,wraplength=wrap).grid(row=23,column=0,columnspan=2,sticky='w')
        self._sharp_client=None;self._sharp_status=None;self._sharp_status_at=0.

    def _sharp_connect(self):
        if self._survey is not None:
            self.sharp_info_var.set('请先停止扫描，再连接或更换端口。');return
        try:
            if self._sharp_client is not None:self._sharp_client.close()
            self._sharp_client=SharpScanClient(self.sharp_port_var.get());self._sharp_status=None
            future=self._sharp_client.submit('status')
        except (ValueError,RuntimeError) as exc:
            self.sharp_info_var.set(str(exc));return
        def receive():
            if not self.winfo_exists():return
            if not future.done():self.after(80,receive);return
            try:
                data=future.result();self._sharp_status=data;self._sharp_status_at=time.monotonic()
                config=data['config']
                self.sharp_info_var.set(f"SDR# {'就绪' if data['ready'] else '未就绪：需Play并打开IF Average Window'}；"
                    f"{config['center_frequency_hz']/1e6:.6f}MHz / {config['sample_rate_hz']/1e6:g}MS/s / FFT {config['nfft']}")
            except Exception as exc:self.sharp_info_var.set('连接失败：'+str(exc))
        receive()

    def _sharp_ready_configuration(self,spec):
        if not self.sharp_gain_confirmed.get():raise ValueError('请确认SDR#源已固定增益并关闭硬件AGC')
        if self.spectrum is not None and self.spectrum.running:
            raise ValueError('外部SDR#模式请先停止App自身接收，让SDR#独占接收机')
        status=self._sharp_status
        if self._sharp_client is None or status is None:
            raise ValueError('请先点击“检查 / 连接 SDR#”取得配置；每次移动前还会重新检查输入')
        if not status.get('ready'):raise ValueError('SDR#未就绪：先Play、打开IF Average Window并启用积分')
        config=dict(status['config']);center=config['center_frequency_hz'];rate=config['sample_rate_hz']
        if not (center-rate/2)/1e6<=spec['band_low']<spec['band_high']<=(center+rate/2)/1e6:
            raise ValueError('功率频带必须位于SDR#当前采样频段内')
        return config,status['config_id']

    def _sharp_guard_move(self,s):
        if s['phase']=='move':
            s['sharp_guard_future']=self._sharp_client.submit('status');s['phase']='sharp_guard';return False
        future=s['sharp_guard_future']
        if not future.done():return False
        status=future.result()
        if not status.get('ready') or status.get('config_id')!=s['epoch']:
            raise ValueError('SDR#输入停止或配置改变，已取消转向')
        s['phase']='move_ready';return True

    def _sharp_motion_watchdog(self,s,now):
        if s['phase'] not in ('goto','settle'):return
        future=s.get('sharp_watchdog')
        if future is None:
            if now-s.get('sharp_watchdog_at',0)>=.5:
                s['sharp_watchdog']=self._sharp_client.submit('status');s['sharp_watchdog_at']=now
            return
        if not future.done():
            if now-s['sharp_watchdog_at']>2:raise TimeoutError('云台转向时SDR#状态检查超时')
            return
        status=future.result();s['sharp_watchdog']=None
        if not status.get('ready') or status.get('config_id')!=s['epoch']:
            raise ValueError('云台转向期间SDR#输入停止或配置改变')

    def _sharp_begin_point(self,s,now):
        point_id='s'+s['session_id']+'_p'+str(s['index'])
        s.update(phase='sharp_begin',sharp_point_id=point_id,sharp_feedback=[],sharp_started=now,
            sharp_future=self._sharp_client.submit('begin',point_id=point_id,
                duration_seconds=s['spec']['dwell'],expected_config_id=s['epoch']),sharp_last_poll=now)

    def _sharp_measure_tick(self,s,now,x,y,drift):
        if drift>1.5:self._beam_stop('external_pointing_drift_exceeded');return
        if now-s['sharp_started']>s['spec']['dwell']+5:
            self._beam_stop('SDRSharp_measurement_timeout');return
        latest=self.ptz.latest
        s['sharp_feedback'].append(dict(x_deg=x,y_deg=y,pan_deg=latest['pan'],tilt_deg=latest['tilt'],
            feedback_utc_unix=latest['t'],utc=datetime.now(timezone.utc).isoformat()))
        future=s.get('sharp_future')
        if future is None:
            if now-s['sharp_last_poll']>=.25:
                s['sharp_future']=self._sharp_client.submit('poll',point_id=s['sharp_point_id']);s['sharp_last_poll']=now
            return
        if not future.done():return
        data=future.result();s['sharp_future']=None
        if data.get('point_id')!=s['sharp_point_id'] or data.get('config_id')!=s['epoch']:
            raise ValueError('SDR#返回的测点编号或配置不符，未入图')
        if data.get('state') in ('failed','cancelled'):raise ValueError('SDR#测点失败：'+str(data.get('reason')))
        if data.get('state')=='collecting':
            s['phase']='sharp_collect'
            self.beam_status_var.set(f"SDR#联动 {s['index']+1}/{len(s['points'])} · {data.get('frame_count',0)} FFT · 有效 {data.get('effective_seconds',0):.3f}s")
            return
        r=point_power(data,s['sharp_point_id'],s['epoch'],s['spec']['band_low'],s['spec']['band_high'])
        metadata=s['sharp_feedback'];r.update(s['point'])
        r.update(valid=True,reason='',mean_actual_x_deg=float(np.mean([p['x_deg'] for p in metadata])),
            mean_actual_y_deg=float(np.mean([p['y_deg'] for p in metadata])),
            actual_offset_weighting='host_feedback_samples_during_external_point_not_ADC_synchronized',
            first_sample_metadata=metadata[0],last_sample_metadata=metadata[-1],
            wall_started_utc=data.get('started_utc'),wall_dwell_seconds=s['spec']['dwell'],rejected_frames=0)
        folder=application_directory()/'exports'/('solar_beam_'+s['session_id']+'_spectra');folder.mkdir(parents=True,exist_ok=True)
        file=folder/(s['sharp_point_id']+'.json');file.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        r['spectrum_file']=str(file);s['sharp_last_result']={k:v for k,v in data.items() if k not in ('mean_power_linear','if_average_power_linear')}
        s['results'].append(r);s['index']+=1;s['phase']='move'
        self._beam_last=self._beam_payload(s,'running');self._beam_write(self._beam_last);self._beam_render()

    def _sharp_cancel(self,s):
        if s.get('sharp_point_id') and self._sharp_client is not None:
            try:self._sharp_client.submit('cancel',point_id=s['sharp_point_id'])
            except RuntimeError:pass
