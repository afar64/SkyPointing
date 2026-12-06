"""Sun-following step raster/cross scans, coupled to the existing PTZ interlocks."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import csv,hashlib,json,math,threading,time
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import astro_math as am
import theme
from app_settings import application_directory
from solar_scan import scan_grid,offset_azel,relative_offset,PointPower,half_power_width
from solar_pointing import compare as compare_pointing, estimate as estimate_pointing
from sdrsharp_scan_panel import SDRSharpScanMixin


def _estimated_step_seconds(spec):
    return spec['dwell'] + spec['settle'] + 15


class SolarScanMixin(SDRSharpScanMixin):
    def _build_beam_controls(self,panel,gap,wrap):
        box=ttk.LabelFrame(panel,text='太阳波束 / 射电功率图',padding=theme.px(6))
        box.pack(fill=tk.X,pady=gap)
        saved=self._cfg.get('solar_scan_settings',{})
        self.beam_vars={}
        low,high='1421','1422'
        if self.spectrum is not None:
            try:
                from app_settings import mhz_text_to_hz
                center=mhz_text_to_hz(self.spectrum.freq_var.get())/1e6
                width=min(mhz_text_to_hz(self.spectrum.fs_var.get()),mhz_text_to_hz(self.spectrum.bw_var.get()))/1e6
                if np.isfinite([center,width]).all() and width>0:
                    low,high=f'{center+.1*width:.6f}',f'{center+.3*width:.6f}'
            except (ValueError,TypeError,AttributeError):pass
        fields=[('mode','栅格成像','模式'),('half_x','12','水平半宽 °'),('half_y','6','俯仰半宽 °'),
                ('nx','9','水平点数'),('ny','5','俯仰点数'),('dwell','10','每点驻留 s'),
                ('settle','3','停稳等待 s'),('band_low',low,'功率带起 MHz'),('band_high',high,'功率带止 MHz')]
        for index,(key,default,label) in enumerate(fields):
            var=tk.StringVar(value=str(saved.get(key,default)));self.beam_vars[key]=var
            ttk.Label(box,text=label).grid(row=index,column=0,sticky='w')
            widget=(ttk.Combobox(box,textvariable=var,values=('栅格成像','十字波束'),state='readonly',width=12)
                    if key=='mode' else ttk.Entry(box,textvariable=var,width=12))
            widget.grid(row=index,column=1,sticky='ew',pady=theme.px(1))
        for row,text,command in [(9,'预检范围（不转动）',self._beam_preview),
                                  (10,'开始太阳扫描',self._beam_start),
                                  (11,'停止扫描并保存',lambda:self._beam_stop('stopped')),
                                  (12,'打开功率图 / 导出',self._beam_open_viewer)]:
            ttk.Button(box,text=text,command=command).grid(row=row,column=0,columnspan=2,sticky='ew',pady=theme.px(2))
        self.beam_status_var=tk.StringVar(value='先连接接收机与云台；太阳中心实时更新。图像由天线波束平滑，非太阳细节成像。')
        ttk.Label(box,textvariable=self.beam_status_var,style='Muted.TLabel',wraplength=wrap).grid(row=13,column=0,columnspan=2,sticky='w')
        now = datetime.now()
        next_noon = now.replace(hour=12, minute=0, second=0, microsecond=0)
        if next_noon <= now:
            next_noon += timedelta(days=1)
        self.beam_date_var=tk.StringVar(value=f'{next_noon:%Y-%m-%d}')
        self.beam_time_var=tk.StringVar(value=f'{next_noon:%H:%M}')
        ttk.Label(box,text='日期 YYYY-MM-DD').grid(row=14,column=0,sticky='w')
        ttk.Entry(box,textvariable=self.beam_date_var,width=12).grid(row=14,column=1,sticky='ew')
        ttk.Label(box,text='本地时刻 HH:MM').grid(row=15,column=0,sticky='w')
        ttk.Entry(box,textvariable=self.beam_time_var,width=12).grid(row=15,column=1,sticky='ew')
        ttk.Button(box,text='保存一次太阳扫描日程',command=self._beam_schedule).grid(row=16,column=0,columnspan=2,sticky='ew')
        ttk.Button(box,text='取消太阳扫描日程',command=self._beam_unschedule).grid(row=17,column=0,columnspan=2,sticky='ew')
        self.beam_job_var=tk.StringVar(value='');ttk.Label(box,textvariable=self.beam_job_var,wraplength=wrap,style='Muted.TLabel').grid(row=18,column=0,columnspan=2)
        self._beam_job_label()
        self._sharp_build_controls(box,wrap)
        self.beam_reverse_var=tk.BooleanVar(value=False)
        ttk.Checkbutton(box,text='反向复扫',variable=self.beam_reverse_var).grid(row=24,column=0,columnspan=2,sticky='w')
        ttk.Button(box,text='按填写时间生成十字参数',command=self._beam_pointing_preset).grid(
            row=25,column=0,columnspan=2,sticky='ew',pady=theme.px(2))

    def _beam_pointing_preset(self):
        if self._survey is not None:
            return
        try:
            when = self._beam_plan_time()
            spec, repeat_at = self._beam_calibration_spec(when.timestamp())
        except (ValueError, TypeError) as exc:
            self.beam_status_var.set(str(exc))
            messagebox.showerror('太阳十字校准', str(exc), parent=self)
            return
        self.beam_vars['mode'].set('十字波束')
        self.beam_reverse_var.set(False)
        for key in ('half_x', 'half_y', 'nx', 'ny'):
            self.beam_vars[key].set(f'{spec[key]:g}')
        repeat = datetime.fromtimestamp(repeat_at).astimezone()
        self.beam_status_var.set(
            f'水平 ±{spec["half_x"]:g}°、俯仰 ±{spec["half_y"]:g}°；每轮 25 点。'
            f'正扫 {when:%m-%d %H:%M}、反扫预计 {repeat:%H:%M}，均通过预检。')

    def _beam_calibration_spec(self, at):
        spec = self._beam_spec(mode='十字波束', half_x=10, half_y=10, nx=13, ny=13)
        spec['reverse'] = False
        repeat_at = at + (spec['nx'] + spec['ny'] - 1) * _estimated_step_seconds(spec)

        def check(candidate):
            for stamp, reverse in ((at, False), (repeat_at, True)):
                self._beam_preflight(dict(candidate, reverse=reverse), stamp,
                                     from_current_position=False, encoder_margin=1.)

        try:
            check(spec)
        except ValueError as exc:
            raise ValueError(f'该时段无法预检正反各一轮 ±10° 十字扫描：{exc}') from exc
        for axis in ('half_x', 'half_y'):
            for width in range(22, 10, -1):
                candidate = dict(spec, **{axis: width})
                try:
                    check(candidate)
                except ValueError:
                    continue
                spec = candidate
                break
        return spec, repeat_at

    def _beam_spec(self, **overrides):
        values={k:v.get() for k,v in self.beam_vars.items()}
        values.update(overrides)
        spec=dict(mode='cross' if values['mode']=='十字波束' else 'raster',
            half_x=float(values['half_x']),half_y=float(values['half_y']),nx=int(values['nx']),ny=int(values['ny']),
            dwell=float(values['dwell']),settle=float(values['settle']),
            band_low=float(values['band_low']),band_high=float(values['band_high']))
        spec['reverse']=bool(self.beam_reverse_var.get()) if hasattr(self,'beam_reverse_var') else False
        spec['backend']='sdrsharp' if self.sharp_backend_var.get()=='SDR# IF Average' else 'app'
        if (spec['backend']=='app' and self.spectrum is not None
                and self.spectrum.source_mode_var.get()=='AD9361 UDP'):
            spec['source_mode']='AD9361 UDP'
        scan_grid(spec['mode'],spec['half_x'],spec['half_y'],spec['nx'],spec['ny'])
        PointPower(spec['band_low'],spec['band_high'])
        if not (np.isfinite([spec['dwell'],spec['settle']]).all() and 1<=spec['dwell']<=120 and 1<=spec['settle']<=30):
            raise ValueError('驻留须1～120秒，停稳等待须1～30秒')
        return spec

    def _solar_position(self,utc_timestamp):
        jd=am.julian_day(datetime.fromtimestamp(utc_timestamp,timezone.utc));ra,dec=am.sun_ra_dec(jd)
        return am.ra_dec_to_alt_az(ra,dec,self._site_lat(),am.lst_deg(jd,self._site_lon()))

    def _beam_target(self,point,utc_timestamp):
        az,el=self._solar_position(utc_timestamp)
        if el<=0:raise ValueError('太阳在地平线下')
        return offset_azel(az,el,point['x_deg'],point['y_deg'])

    def _beam_preflight(self,spec,at=None,*,from_current_position=True,encoder_margin=0.):
        from star_ptz_window import configured_tilt_limits,reachable_pan_tilt,pointing_snapshot
        PointPower(spec['band_low'],spec['band_high'])
        if not (np.isfinite([spec['dwell'],spec['settle']]).all() and
                1<=spec['dwell']<=120 and 1<=spec['settle']<=30):
            raise ValueError('驻留须1～120秒，停稳等待须1～30秒')
        points=scan_grid(spec['mode'],spec['half_x'],spec['half_y'],spec['nx'],spec['ny'])
        if spec.get('reverse'):points.reverse()
        at=time.time() if at is None else at
        estimate=_estimated_step_seconds(spec)
        if len(points)*estimate>4*3600:raise ValueError('本次计划超过4小时，请减少点数或驻留时间')
        branch=getattr(self.ptz,'latest',None) if from_current_position else None
        cal=pointing_snapshot(self._cfg)
        tilt_limits=configured_tilt_limits(cal)
        pan_lo,pan_hi=self._pan_limits.get('low'),self._pan_limits.get('high')
        for index,point in enumerate(points):
            try:
                for stamp in (at+index*estimate, at+(index+1)*estimate):
                    az,el=self._beam_target(point,stamp)
                    target=reachable_pan_tilt(cal,az,el,branch,self._pan_limits)
                    if target is None:raise ValueError('请先完成天空标定')
                    pan,tilt=target
                    if encoder_margin and tilt_limits is not None:
                        tilt_lo,tilt_hi=tilt_limits
                        if (not tilt_lo+encoder_margin <= tilt <= tilt_hi-encoder_margin
                                or (pan_lo is not None and pan_hi is not None
                                    and min((pan-pan_lo)%360.,(pan_hi-pan)%360.) < encoder_margin)):
                            raise ValueError(f'目标距编码器限位不足 {encoder_margin:g}°')
                    branch={'pan':pan,'tilt':tilt}
            except ValueError as exc:
                raise ValueError(f"第{index+1}点偏置({point['x_deg']:g},{point['y_deg']:g})°不可达：{exc}") from exc
        return points

    def _beam_preview(self):
        try:
            spec=self._beam_spec();points=self._beam_preflight(spec)
            self.beam_status_var.set(f'预检{len(points)}点可达；按保存模型估算，执行时仍逐点检查。')
        except (ValueError,TypeError) as exc:messagebox.showerror('太阳扫描预检',str(exc),parent=self)

    def _beam_start(self,spec=None):
        from star_ptz_window import pointing_snapshot
        if self._survey is not None or self.track_var.get() or not self._goto_ready():return False
        try:spec=spec or self._beam_spec()
        except (ValueError,TypeError) as exc:
            messagebox.showerror('太阳扫描',str(exc),parent=self);return False
        external=spec.get('backend','app')=='sdrsharp'
        source=self.spectrum
        if (spec.get('source_mode')=='AD9361 UDP' and (external or source is None
                or source.source_mode_var.get()!='AD9361 UDP')):
            messagebox.showerror('太阳扫描','此日程绑定AD9361，请切回AD9361接收源后重新启用。',parent=self);return False
        if not external and (source is None or not source.running or source.receiver is None or not source.receiver.initialized):
            messagebox.showerror('太阳扫描','请先启动实际接收源。',parent=self);return False
        latest=getattr(self.ptz,'latest',None)
        if latest is None or abs(time.time()-latest.get('t',0))>1.5:
            messagebox.showerror('太阳扫描','云台反馈缺失或过期，请先恢复新鲜读数。',parent=self);return False
        received=getattr(source,'last_scientific_receipt',None)
        if not external and (received is None or getattr(source,'last_scientific_epoch',None)!=source.analysis_epoch
                or not 0<=time.monotonic()-received<=2.):
            messagebox.showerror('太阳扫描','接收源尚无最近2秒内的有效FFT；仅监听UDP不能开始扫描。',parent=self);return False
        try:
            points=self._beam_preflight(spec)
            if external:config,epoch=self._sharp_ready_configuration(spec)
            else:
                config=source._background_config();epoch=source.analysis_epoch
                if config.get('agc') or config.get('rtl_agc'):raise ValueError('请关闭AGC，固定射频增益后开始扫描')
                lo=(source.center_hz-source.sample_rate_hz/2)/1e6;hi=(source.center_hz+source.sample_rate_hz/2)/1e6
                if not lo<=spec['band_low']<spec['band_high']<=hi:raise ValueError('功率频带必须位于当前采样频段内')
                if config.get('capture_mode')=='discontinuous_blocks':
                    if config.get('rfi_excision'):raise ValueError('AD9361 波束扫描请先关闭RFI剔除，保留原始功率')
                    half=float(config['bandwidth_hz'])/2e6;center=source.center_hz/1e6
                    if not center-half<=spec['band_low']<spec['band_high']<=center+half:
                        raise ValueError('功率频带须位于声明的AD9361接收带宽内')
                    bins=(source.center_hz+np.fft.fftshift(np.fft.fftfreq(source.analysis_nfft,1/source.sample_rate_hz)))/1e6
                    if np.count_nonzero((bins>=spec['band_low'])&(bins<=spec['band_high']))<2:
                        raise ValueError('功率频带至少需要两个FFT频点，请加宽频带')
                if source.background.capturing:raise ValueError('请先结束背景采集')
        except (ValueError,TypeError,KeyError) as exc:
            messagebox.showerror('无法开始太阳扫描',str(exc),parent=self);return False
        self._beam_open_viewer()
        if hasattr(self,'_beam_pointing_text'):self._beam_pointing_text.set('')
        self._cfg['solar_scan_settings']={k:v.get() for k,v in self.beam_vars.items()}
        self._cfg['solar_scan_settings'].update(backend=self.sharp_backend_var.get(),sharp_port=self.sharp_port_var.get());self._save_cfg()
        self._survey=dict(type='solar',spec=dict(spec),points=points,results=[],index=0,phase='move',
            config=config,calibration=pointing_snapshot(self._cfg),epoch=epoch,external=external,
            anchor_mono=time.monotonic(),anchor_utc=time.time(),started_utc=datetime.now(timezone.utc).isoformat(),
            rejected=0,session_id=str(time.time_ns()),point=None,power=None)
        self._survey['site']=(self._site_lat(),self._site_lon())
        if not external:source.beam_observer=self._beam_frame
        self.beam_status_var.set('太阳扫描已开始；转向期间不采点。')
        return True

    def _beam_launch(self,point):
        from star_ptz_window import pointing_snapshot,reachable_pan_tilt
        # The callback recomputes the Sun throughout the existing closed loop.
        lat,lon=self._site_lat(),self._site_lon()
        def target(utc):
            jd=am.julian_day(datetime.fromtimestamp(utc,timezone.utc));ra,dec=am.sun_ra_dec(jd)
            az,el=am.ra_dec_to_alt_az(ra,dec,lat,am.lst_deg(jd,lon))
            if el<=0:raise ValueError('太阳在地平线下')
            return offset_azel(az,el,point['x_deg'],point['y_deg'])
        az,el=target(time.time())
        reachable_pan_tilt(pointing_snapshot(self._cfg),az,el,self.ptz.latest,self._pan_limits)
        self._goto_stop=threading.Event();self._goto_state=None;self._goto_was_busy=True;self._pending_cal=None
        self._goto_thread=threading.Thread(target=self._goto_worker,args=(self.ptz,'太阳偏置',0.,0.,
            self._site_lat(),self._site_lon(),pointing_snapshot(self._cfg),self._goto_stop,self._pan_limits,target),daemon=True)
        self._goto_thread.start()

    def _beam_tick(self):
        from star_ptz_window import pointing_snapshot
        s=self._survey
        if s is None or s.get('type')!='solar':return
        source=self.spectrum;latest=getattr(self.ptz,'latest',None)
        if ((not s.get('external') and (source is None or not source.running or source.analysis_epoch!=s['epoch']
                or source._background_config()!=s['config'])) or s['site']!=(self._site_lat(),self._site_lon())
                or pointing_snapshot(self._cfg)!=s['calibration']):
            self._beam_stop('receiver_or_configuration_changed');return
        if s.get('external') and source is not None and source.running:
            self._beam_stop('App_receiver_started_during_SDRSharp_scan');return
        if self.ptz is None or not self.ptz.connected or latest is None or time.time()-latest.get('t',0)>1.5:
            self._beam_stop('pointing_feedback_lost');return
        now=time.monotonic()
        if not s.get('external'):
            if getattr(source,'analysis_error',''):
                self._beam_stop('receiver_analysis_failed');return
            if s['config'].get('capture_mode')=='discontinuous_blocks':
                received=getattr(source,'last_scientific_receipt',None)
                if (received is None or getattr(source,'last_scientific_epoch',None)!=s['epoch']
                        or not 0<=now-received<=2.):
                    self._beam_stop('receiver_data_stale');return
        try:
            if s.get('external'):self._sharp_motion_watchdog(s,now)
            if s['phase'] in ('move','sharp_guard','move_ready'):
                if s['index']>=len(s['points']):self._beam_stop('complete');return
                s['point']=s['points'][s['index']]
                if s.get('external') and s['phase']!='move_ready' and not self._sharp_guard_move(s):return
                self._beam_launch(s['point']);s['phase']='goto';return
            if s['phase']=='goto':
                if self._goto_busy():return
                if not self._goto_state or not self._goto_state['arrived']:
                    self._beam_stop('goto_failed');return
                s['phase']='settle';s['settle_start']=now;return
            az,el=self._az_el_from_pan_tilt(latest['pan'],latest['tilt'])
            sun=self._solar_position(time.time());x,y=relative_offset(*sun,az,el)
            drift=math.hypot(x-s['point']['x_deg'],y-s['point']['y_deg'])
            if s['phase'].startswith('sharp_'):
                self._sharp_measure_tick(s,now,x,y,drift);return
            if s['phase']=='settle':
                if drift>1.5:
                    self._beam_launch(s['point']);s['phase']='goto';return
                if now-s['settle_start']<s['spec']['settle']:return
                if s.get('external'):
                    self._sharp_begin_point(s,now);return
                s.update(phase='dwell',gate_begin=now,gate_end=now+s['spec']['dwell'],
                    power=PointPower(s['spec']['band_low'],s['spec']['band_high'],
                        retain_spectrum=s['config'].get('capture_mode')=='discontinuous_blocks'),
                    point_rejected=s['rejected'],point_source_begin=source._source_diagnostics_snapshot())
                # Receipt timestamps, not deque consumption time, gate samples.
                return
            if s['phase']=='dwell':
                if drift>1.5:
                    self._beam_stop('pointing_drift_exceeded');return
                self.beam_status_var.set(f"太阳扫描 {s['index']+1}/{len(s['points'])} · 驻留 {max(0,s['gate_end']-now):.1f}s · 有效 {s['power'].seconds:.4f}s")
                if now<s['gate_end']:return
                s['phase']='drain';return
            if s['phase']=='drain' and now>=s['gate_end']+.85:
                r={**s['point'],**s['power'].result(),
                    'wall_started_utc':datetime.fromtimestamp(s['anchor_utc']+s['gate_begin']-s['anchor_mono'],timezone.utc).isoformat(),
                    'wall_dwell_seconds':s['spec']['dwell'],'rejected_frames':s['rejected']-s['point_rejected']}
                r['valid']=r['frame_count']>0;r['reason']='' if r['valid'] else 'no_fresh_samples'
                if s['config'].get('capture_mode')=='discontinuous_blocks':
                    r.update(self._beam_save_spectrum(s))
                    end=source._source_diagnostics_snapshot()
                    counters=('received_packets','complete_blocks','incomplete_blocks','missing_blocks',
                              'invalid_packets','invalid_sample_blocks','conflicting_blocks',
                              'duplicate_packets','late_packets','gui_dropped_blocks')
                    begin=s.get('point_source_begin') or {}
                    r.update(source_diagnostics_begin=begin,source_diagnostics_end=end,
                        source_counter_delta={k:end[k]-begin[k] for k in counters if k in begin and k in end},
                        effective_duty_cycle=r['effective_seconds']/s['spec']['dwell'],
                        sample_continuity_verified=False)
                s['results'].append(r);s['index']+=1;s['phase']='move';s['power']=None
                self._beam_last=self._beam_payload(s,'running');self._beam_write(self._beam_last);self._beam_render()
                if len(s['results'])>=3 and all(not p['valid'] for p in s['results'][-3:]):self._beam_stop('no_fresh_samples')
        except Exception as exc:
            self._log(f'太阳扫描停止：{exc}');self._beam_stop('error: '+str(exc))

    def _beam_frame(self,frame,seconds):
        s=self._survey
        if s is None or s.get('type')!='solar' or s['phase'] not in ('dwell','drain'):return
        begin,end=getattr(frame,'received_begin',None),getattr(frame,'received_end',None)
        now=time.monotonic();latest=getattr(self.ptz,'latest',None)
        if (begin is None or end is None or getattr(frame,'epoch',None)!=s['epoch']
                or begin<s['gate_begin'] or end>s['gate_end'] or end<begin or end>now or now-begin>.75
                or latest is None or abs(time.time()-latest.get('t',0))>1.5):
            s['rejected']+=1;return
        utc=s['anchor_utc']+end-s['anchor_mono']
        if abs(utc-latest['t'])>.75:s['rejected']+=1;return
        mapping=self._az_el_from_pan_tilt(latest['pan'],latest['tilt'])
        if mapping is None:s['rejected']+=1;return
        sun=self._solar_position(utc);x,y=relative_offset(*sun,*mapping)
        if math.hypot(x-s['point']['x_deg'],y-s['point']['y_deg'])>1.5:
            s['rejected']+=1;return
        metadata=dict(utc=datetime.fromtimestamp(utc,timezone.utc).isoformat(),
            feedback_utc_unix=latest['t'],pan_deg=latest['pan'],tilt_deg=latest['tilt'],
            az_deg=mapping[0],el_deg=mapping[1],sun_az_deg=sun[0],sun_el_deg=sun[1],x_deg=x,y_deg=y)
        if not s['power'].add(frame[0],frame[1],seconds,metadata):s['rejected']+=1

    def _beam_save_spectrum(self,s):
        """One fixed-size average per completed point; never retain FFT history."""
        spectrum=s['power'].spectrum()
        if spectrum is None:return {}
        folder=application_directory()/'exports'/('solar_beam_'+s['session_id']+'_spectra')
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(f"point_{s['index']:04d}.npz");temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as output:np.savez_compressed(output,**spectrum)
        temporary.replace(path)
        return dict(point_spectrum_file=str(path.relative_to(folder.parent)),
                    point_spectrum_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def _beam_payload(self,s,status):
        return dict(format_version=1,type='solar_beam_scan',status=status,started_utc=s['started_utc'],
            session_id=s['session_id'],spec=s['spec'],results=list(s['results']),
            data_origin='SDRSharp_IFAverage_callback_measurement' if s.get('external') else 'receiver_PSD_with_host_arrival_timing',
            incomplete_point=({**s['point'],**s['power'].result(),'valid':False,'reason':'interrupted_before_point_completion'}
                              if status!='complete' and s.get('power') is not None else None),
            receiver_config=s['config'],pointing_model=s['calibration'],
            site=dict(lat=s['site'][0],lon=s['site'][1]),rejected_frames=s['rejected'],
            timing_reference='host_SDRSharp_callback_not_ADC_timestamp' if s.get('external') else 'host_iq_arrival_not_hardware_capture',max_frame_age_seconds=.75,
            power_definition='exposure_weighted_mean_linear_PSD_in_fixed_band',power_unit='dBFS/Hz',
            image_definition='beam_convolved_solar_centered_total_power; no solar surface resolution claim',
            source_diagnostics=s.get('sharp_last_result') if s.get('external') else self.spectrum._source_diagnostics_snapshot())

    def _beam_stop(self,status='stopped'):
        with getattr(self,'_motion_lock',threading.RLock()):
            s=self._survey
            if s is None or s.get('type')!='solar':return
            self._survey=None
            if self.spectrum is not None:self.spectrum.beam_observer=None
            self._goto_stop.set()
            if getattr(self,'track_var',None) is not None:self.track_var.set(False)
            if self.ptz is not None:
                try:self.ptz.stop()
                except Exception:pass
        if s.get('external'):self._sharp_cancel(s)
        self._beam_last=self._beam_payload(s,status)
        self._beam_write(self._beam_last);self._beam_render()
        self.beam_status_var.set(f"太阳扫描{status}；已保存{len(self._beam_last['results'])}点。")

    def _beam_write(self,payload):
        out=application_directory()/'exports';out.mkdir(exist_ok=True,parents=True)
        path=out/('solar_beam_'+payload['session_id']+'.json');temp=path.with_suffix('.tmp')
        try:
            temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
            self._beam_export_path=path
        except (OSError,ValueError) as exc:self.beam_status_var.set(f'太阳扫描保存失败：{exc}')

    def _beam_open_viewer(self):
        if getattr(self,'_beam_window',None) is not None and self._beam_window.winfo_exists():
            self._beam_window.deiconify();self._beam_window.lift();return
        window=tk.Toplevel(self);window.title('太阳波束 / 射电总功率图');window.geometry(f'{theme.px(900)}x{theme.px(640)}');theme.style_window(window)
        self._beam_window=window
        bar=ttk.Frame(window);bar.pack(fill='x')
        ttk.Button(bar,text='打开扫描JSON',command=self._beam_load).pack(side='left')
        ttk.Button(bar,text='导出CSV + PNG',command=self._beam_export).pack(side='left')
        ttk.Button(bar,text='计算指向偏差',command=self._beam_pointing).pack(side='left')
        ttk.Button(bar,text='比较独立复扫',command=lambda:self._beam_pointing(repeat=True)).pack(side='left')
        self._beam_pointing_text=tk.StringVar(master=window,value='')
        ttk.Label(window,textvariable=self._beam_pointing_text,justify='left',wraplength=theme.px(820),
                  padding=(theme.px(10),theme.px(6))).pack(fill='x')
        self._beam_figure=Figure(figsize=(8,5),dpi=100);self._beam_ax=self._beam_figure.add_subplot(111)
        self._beam_canvas=FigureCanvasTkAgg(self._beam_figure,master=window);self._beam_canvas.get_tk_widget().pack(fill='both',expand=True)
        self._beam_figure.tight_layout();self._beam_render()

    def _beam_render(self):
        if getattr(self,'_beam_window',None) is None or not self._beam_window.winfo_exists():return
        if getattr(self,'_beam_colorbar',None) is not None:
            self._beam_colorbar.remove();self._beam_colorbar=None
        ax=self._beam_ax;ax.clear();payload=getattr(self,'_beam_last',None)
        self._beam_figure.suptitle('SIMULATED controller fixture — not an observation'
            if payload and str(payload.get('data_origin','')).startswith('SIMULATED') else 'Solar-centered antenna beam response')
        ax.set_xlabel('Solar horizontal offset (deg)');ax.set_ylabel('Solar elevation offset (deg)')
        if payload:
            points=[p for p in payload['results'] if p.get('valid') and p.get('mean_psd_linear') is not None]
            spec=payload['spec']
            if spec['mode']=='raster':
                image=np.full((spec['ny'],spec['nx']),np.nan)
                for p in points:image[p['iy'],p['ix']]=p['mean_psd_db']
                xs=np.linspace(-spec['half_x'],spec['half_x'],spec['nx']);ys=np.linspace(-spec['half_y'],spec['half_y'],spec['ny'])
                mesh=ax.pcolormesh(xs,ys,np.ma.masked_invalid(image),shading='nearest',cmap='magma')
                self._beam_colorbar=self._beam_figure.colorbar(mesh,ax=ax,label='Mean PSD (dBFS/Hz)')
                ax.set_title(f"Measured grid PSD (dBFS/Hz); {len(points)} valid; blank = unmeasured")
                if points:ax.scatter([p['mean_actual_x_deg'] for p in points],[p['mean_actual_y_deg'] for p in points],s=5,color='cyan')
            else:
                widths=[]
                for axis,label in [('x','horizontal'),('y','elevation')]:
                    selected=[p for p in points if abs(p['y_deg' if axis=='x' else 'x_deg'])<1e-9]
                    selected.sort(key=lambda p:p[axis+'_deg'])
                    x=[p['mean_actual_'+axis+'_deg'] for p in selected];y=[p['mean_psd_linear'] for p in selected]
                    ax.plot(x,y,'o-',label=label)
                    width=half_power_width(x,y) if len(selected)==spec['nx' if axis=='x' else 'ny'] else None
                    if width:widths.append(label+f" width~{width['fwhm_deg']:.2f} deg")
                ax.set_xlabel('Actual solar offset (deg)');ax.set_ylabel('Mean PSD (linear FS²/Hz)');ax.legend()
                ax.set_title('; '.join(widths) or 'Cross scan: linear power; width needs both wings')
        self._beam_figure.tight_layout();self._beam_canvas.draw_idle()

    def _beam_load(self):
        path=filedialog.askopenfilename(parent=self._beam_window,filetypes=[('太阳扫描 JSON','*.json')],
                                       initialdir=str(application_directory()/'exports'))
        if not path:return
        try:
            payload=json.loads(Path(path).read_text(encoding='utf-8'))
            if payload.get('type')!='solar_beam_scan' or len(payload['results'])>1024:raise ValueError('不是太阳扫描文件')
            self._beam_last=payload;self._beam_pointing_text.set('');self._beam_render()
        except (OSError,ValueError,KeyError,TypeError) as exc:messagebox.showerror('打开扫描失败',str(exc),parent=self)

    def _beam_pointing(self, repeat=False):
        parent=self._beam_window
        payload=getattr(self,'_beam_last',None) or {}
        try:
            a=estimate_pointing(payload)
            simulated=str(payload.get('data_origin','')).upper().startswith('SIMULATED')
            text=('【模拟数据】' if simulated else '')+(
                f"扫描 {payload['session_id']} · 峰位置：水平 {a.horizontal.center:+.2f}°，"
                f'俯仰切面 {a.elevation.center:+.2f}°\n'
                f'太阳附近复核用：向 Az {a.delta_az:+.2f}°、El {a.delta_el:+.2f}° 微调；'
                f'波束宽度约 {a.horizontal.width:.1f}° × {a.elevation.width:.1f}°。')
            if repeat:
                path=filedialog.askopenfilename(parent=parent,filetypes=[('太阳扫描 JSON','*.json')],
                                               initialdir=str(application_directory()/'exports'))
                if not path:return
                other=json.loads(Path(path).read_text(encoding='utf-8'))
                ok,dx,dy,tx,ty=compare_pointing(payload,other,a,estimate_pointing(other))
                text+=f'\n两轮拟合{"一致" if ok else "不一致"}：差 {dx:.2f}° / {dy:.2f}°（阈值 {tx:.2f}° / {ty:.2f}°）。'
            text+='\n仅估计扫描所在天区的偏差；旧标定未更改。'
            self._beam_pointing_text.set(text)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self._beam_pointing_text.set(f'无法给出校准建议：{exc}')

    def _beam_export(self):
        payload=getattr(self,'_beam_last',None)
        if not payload:return
        self._beam_render()
        out=application_directory()/'exports';out.mkdir(exist_ok=True)
        stem=out/('solar_beam_'+payload['session_id'])
        columns=['ix','iy','x_deg','y_deg','mean_actual_x_deg','mean_actual_y_deg','valid','mean_psd_linear','mean_psd_db','effective_seconds','frame_count','wall_started_utc','wall_dwell_seconds','rejected_frames',
                 'effective_duty_cycle','sample_continuity_verified','point_spectrum_file','point_spectrum_sha256']
        try:
            self._beam_write(payload)
            with stem.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(payload['results'])
            self._beam_figure.savefig(stem.with_suffix('.png'),dpi=150)
            self.beam_status_var.set(f'已导出 {stem.name}.json / .csv / .png')
        except OSError as exc:messagebox.showerror('导出失败',str(exc),parent=self)

    def _beam_plan_time(self):
        date=self.beam_date_var.get().strip();clock=self.beam_time_var.get().strip()
        try:
            when=datetime.strptime(date+' '+clock,'%Y-%m-%d %H:%M').astimezone()
        except ValueError as exc:
            raise ValueError('请输入本地日期 YYYY-MM-DD 和 24 小时时刻 HH:MM') from exc
        if when.timestamp()<=time.time():raise ValueError('请选择未来的本地日期和时刻')
        return when

    def _beam_schedule(self):
        try:
            spec=self._beam_spec();when=self._beam_plan_time()
            self._beam_preflight(spec,when.timestamp(),from_current_position=False)
        except (ValueError,TypeError) as exc:messagebox.showerror('太阳扫描日程',str(exc),parent=self);return
        previous=self._cfg.get('solar_scan_job')
        self._cfg['solar_scan_job']=dict(when=when.isoformat(),spec=spec,status='armed')
        if not self._save_cfg():
            if previous is None:self._cfg.pop('solar_scan_job',None)
            else:self._cfg['solar_scan_job']=previous
            self._beam_job_label();self.beam_status_var.set('日程保存失败，未启用新日程。');return
        self._beam_job_label()

    def _beam_unschedule(self):
        self._cfg.pop('solar_scan_job',None);saved=self._save_cfg();self._beam_job_label()
        if not saved:self.beam_status_var.set('日程只在本次会话取消；磁盘保存失败，重开App前请处理。')

    def _beam_job_label(self):
        job=self._cfg.get('solar_scan_job')
        self.beam_job_var.set(f"一次日程：{job.get('when','?')} · {job.get('status','invalid')}（App需保持打开）" if isinstance(job,dict) else '无太阳扫描日程；保存后才启用')

    def _beam_schedule_check(self):
        job=self._cfg.get('solar_scan_job')
        if not isinstance(job,dict) or job.get('status')!='armed':return
        try:due=datetime.fromisoformat(job['when']).timestamp()
        except (ValueError,KeyError,TypeError):return
        age=time.time()-due
        if age<0:return
        job['status']='missed' if age>60 else 'attempted'
        if not self._save_cfg():
            job['status']='persistence_failed';self._beam_job_label();return
        self._beam_job_label()
        if age<=60:
            job['status']='started' if self._beam_start(job['spec']) else 'preconditions_failed'
            self._save_cfg();self._beam_job_label()
