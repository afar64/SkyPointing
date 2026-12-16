"""Chinese observation queue UI and adapters for the existing PTZ and real DLL."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk,messagebox
import numpy as np

import astro_math as am
import pointing_model as pm
import theme
from app_settings import application_directory
from observation_scheduler import ObservationJob,ObservationQueue,ContextChanged

LOCAL_ZONE=timezone(timedelta(hours=8))
STATE_LABELS=dict(idle='未开始',waiting='等待时刻',checking='检查输入',slewing='转向中',settling='停稳检查',
    beginning='开始采集',capturing='积分中',saving='保存中',retry_wait='等待重试',paused='已暂停',stopped='已停止',
    complete='完成',pending='待执行',running='执行中',skipped='已跳过')


def target_azel(job,at,lat,lon):
    jd=am.julian_day(datetime.fromtimestamp(at,timezone.utc))
    ra,dec=am.sun_ra_dec(jd) if job.kind=='sun' else (job.ra_deg,job.dec_deg)
    az,el=am.ra_dec_to_alt_az(ra,dec,lat,am.lst_deg(jd,lon))
    if el<job.min_altitude or el<=0:raise ContextChanged(f'{job.name}仰角{el:.1f}°，低于任务下限')
    return az,el


class AppObservationAdapter:
    def __init__(self,host):
        self.host=host;self.bridge=None;self.epoch=None
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='observation-plugin')
        self.begin_metadata=None
        self.scripted=False

    def bind(self):
        source=self.host.spectrum
        if source is None or not source.running:raise ValueError('请先启动App接收源')
        bridge=getattr(source,'ifaverage_plugin',None)
        if bridge is None or not bridge.alive or bridge.ready is None or bridge.failed:
            raise ValueError('请先打开真实 IF Average 插件并确认有频谱')
        self.bridge=bridge;self.epoch=source.analysis_epoch
        self.prior_snapshot_path=application_directory()/'exports'/('ifaverage_before_queue_'+str(time.time_ns())+'.json')
        self.prior_snapshot_saved=False

    def context(self):
        from star_ptz_window import pointing_snapshot
        source=self.host.spectrum
        if source is None:raise ContextChanged('接收窗口已经关闭')
        profile=dict(source._background_config())
        if isinstance(profile.get('radio_metadata'),dict):
            profile['radio_metadata']=dict(profile['radio_metadata']);profile['radio_metadata'].pop('session',None)
        return json.loads(json.dumps(dict(site=[self.host._site_lat(),self.host._site_lon()],
            calibration=pointing_snapshot(self.host._cfg),limits=self.host._pan_limits,receiver=profile),allow_nan=False))

    def geometry(self,job,at):
        from star_ptz_window import pointing_snapshot,reachable_pan_tilt
        h=self.host;az,el=target_azel(job,at,h._site_lat(),h._site_lon())
        if self.scripted:
            from survey_script import encoder_pose_allowed, night_at, safe_limits
            bounds=safe_limits(h._cfg,h._pan_limits)
            reading=getattr(h.ptz,'latest',None)
            if reading is None or not encoder_pose_allowed(reading.get('pan'),reading.get('tilt'),bounds):
                raise ContextChanged('云台编码器反馈缺失、无效或超出已配置行程')
            if not night_at(at,h._site_lat(),h._site_lon()) or el>86.:
                raise ContextChanged('当前目标已超出脚本巡天的时刻或仰角范围')
        try:reachable_pan_tilt(pointing_snapshot(h._cfg),az,el,getattr(h.ptz,'latest',None),h._pan_limits)
        except ValueError as exc:raise ContextChanged(str(exc)) from exc
        return az,el

    def check(self,job):
        h=self.host;source=h.spectrum
        if h.ptz is None or not h.ptz.connected:raise TimeoutError('云台未连接')
        latest=h.ptz.latest
        issue = pm.feedback_issue(latest, time.time())
        if issue:raise TimeoutError(f'云台{issue}，已停止运动')
        if source is None or not source.running or source.receiver is None or not source.receiver.initialized:
            raise TimeoutError('接收源已停止，等待恢复')
        if source.analysis_epoch!=self.epoch:raise ContextChanged('接收源已重开或配置已切换，请检查后手动继续')
        received=getattr(source,'last_scientific_receipt',None)
        if received is None or not 0<=time.monotonic()-received<=2:raise TimeoutError('接收源超过2秒没有新鲜FFT')
        if source.background.capturing:raise ContextChanged('背景正在采集；请结束后继续观测队列')
        profile=source._background_config()
        if profile.get('agc') or profile.get('rtl_agc'):raise ContextChanged('观测队列需要固定硬件增益并关闭AGC')
        if self.bridge is None or self.bridge is not source.ifaverage_plugin or not self.bridge.alive or self.bridge.failed:
            raise ContextChanged('真实 IF Average 宿主已更换或关闭')
        self.geometry(job,time.time())

    def slew(self,job,*,pulse_speed_floor=None,coarse_slew=False):
        from star_ptz_window import pointing_snapshot
        h=self.host
        if h._goto_busy():raise TimeoutError('上一转向线程尚未退出')
        self.current_job=job
        # Recompute a moving target throughout the existing closed loop.
        lat,lon=h._site_lat(),h._site_lon()
        def target(at):
            if self.scripted:
                from survey_script import night_at
                if not night_at(at,lat,lon):raise ContextChanged('当前时刻已超出脚本巡天范围')
            return target_azel(job,at,lat,lon)
        self.geometry(job,time.time()+job.duration+job.settle+185.)
        if hasattr(h, 'chart') and hasattr(h, '_on_sky_select'):
            ra, dec = (am.sun_ra_dec(am.julian_day(datetime.now(timezone.utc)))
                       if job.kind=='sun' else (job.ra_deg,job.dec_deg))
            selected = dict(kind='sun' if job.kind=='sun' else 'star',name=job.name,ra=ra,dec=dec,mag=None)
            h.chart.set_selection(selected)
            h._on_sky_select(selected)
        h._goto_stop=threading.Event();h._goto_state=None;h._pending_cal=None;h._goto_was_busy=True
        cal = pointing_snapshot(h._cfg)
        kwargs = {'strict_bounds': True} if self.scripted else {}
        if coarse_slew:
            kwargs['coarse_slew'] = True
        if pulse_speed_floor is not None:
            cal['pan_min_speed'], cal['tilt_min_speed'] = pulse_speed_floor
            kwargs['script_speed_cap'] = max(8, *pulse_speed_floor)
        h._goto_thread=threading.Thread(target=h._goto_worker,args=(h.ptz,job.name,job.ra_deg,job.dec_deg,
            lat,lon,cal,h._goto_stop,h._pan_limits,target),
            kwargs=kwargs,
            daemon=True,name='queued-target-goto')
        h._goto_thread.start()

    def motion(self):return None if self.host._goto_busy() else self.host._goto_state

    def halt(self):
        self.host._goto_stop.set()
        if self.host.ptz is not None and self.host.ptz.connected:self.host.ptz.stop()

    def pointing(self,job):
        latest=self.host.ptz.latest
        issue = pm.feedback_issue(latest, time.time())
        if issue:raise TimeoutError(f'云台{issue}')
        mapping=self.host._az_el_from_pan_tilt(latest['pan'],latest['tilt'])
        if mapping is None:raise ContextChanged('云台尚未标定')
        return pm.separation(*mapping,*self.geometry(job,time.time())),latest['t']

    def metadata(self):
        h=self.host;s=h.spectrum
        return dict(utc=datetime.now(timezone.utc).isoformat(),encoder=dict(h.ptz.latest),
            source_diagnostics=s._source_diagnostics_snapshot(),bridge_dropped_blocks=self.bridge.dropped_blocks,
            timing_reference='host_IQ_receipt_and_unsynchronized_encoder_feedback')

    def submit(self,command,**fields):
        if command=='begin':self.begin_metadata=self.metadata()
        bridge=self.bridge
        def request():
            try:
                if command=='begin' and not self.prior_snapshot_saved:
                    # Preserve an existing manual cumulative result before the
                    # first point resets it. The original DLL writes this file.
                    status=bridge.request('status')
                    if status.get('unlimited_average') and status.get('unlimited_frame_count',0)>0:
                        self.prior_snapshot_path.parent.mkdir(parents=True,exist_ok=True)
                        bridge.request('average',action='save',path=str(self.prior_snapshot_path))
                    self.prior_snapshot_saved=True
                return bridge.request_scan(command,**fields)
            except ValueError as exc:
                if command=='cancel' and 'point_id_mismatch' in str(exc):return {'ok':True,'not_started':True}
                raise
        return self.executor.submit(request)

    def save_result(self,run,row,data):
        n=int(data['config']['nfft']);rate=float(data['config']['sample_rate_hz'])
        values=np.asarray(data['mean_power_linear'],dtype=float)
        if (values.shape!=(n,) or not np.isfinite(values).all() or np.any(values<0) or rate<=0
                or not math.isclose(data['effective_seconds'],data['frame_count']*n/rate,rel_tol=1e-8)):
            raise ValueError('真实插件返回的频谱或有效曝光无效')
        relative=Path('exports')/('observation_queue_'+run)/(row['id']+'_a'+str(row['attempts'])+'.json')
        root=application_directory();path=root/relative
        payload=dict(type='queued_IFAverage_observation',schema_version=1,job=row['spec'],plugin_point=data,
            before_begin=self.begin_metadata,after_complete=self.metadata(),configuration=self.context(),
            measurement_backend='actual_SDRSharp.Average_DLL',
            tracking_policy='repoint_between_complete_attempts_if_error_exceeds_1.5deg; no_commanded_motion_during_accepted_point',
            wall_window_seconds=row['spec']['duration'],effective_seconds=data['effective_seconds'])
        def save():
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
            temporary.replace(path)
            return dict(file=relative.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frame_count=data['frame_count'],effective_seconds=data['effective_seconds'])
        return self.executor.submit(save)

    def validate_result(self,result):
        root=application_directory().resolve();path=(root/result['file']).resolve()
        if not path.is_relative_to(root/'exports') or path.suffix!='.json' or path.stat().st_size>8*1024*1024:
            raise ValueError('结果路径超出本App的exports范围或文件过大')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=result['sha256']:raise ValueError('已完成任务的结果文件缺失或SHA256不符')

    def close(self):self.executor.shutdown(wait=False,cancel_futures=False)


class ObservationQueueMixin:
    def _build_observation_controls(self,panel,gap,wrap):
        box=ttk.LabelFrame(panel,text='多目标观测调度',padding=theme.px(6));box.pack(fill=tk.X,pady=gap)
        ttk.Button(box,text='打开观测任务队列',command=self._open_observation_queue).pack(fill='x')
        self.observation_summary=tk.StringVar(value='预检与多目标积分')
        ttk.Label(box,textvariable=self.observation_summary,wraplength=wrap,style='Muted.TLabel').pack(fill='x')
        self._observation_window=None;self._observation_engine=None;self._observation_adapter=None
        self._observation_load_error=None

    def _queue_model(self):
        if self._observation_engine is None:
            self._observation_adapter=AppObservationAdapter(self)
            q=ObservationQueue(application_directory()/'observation_queue.json',self._observation_adapter)
            if q.path.exists():
                try:q.load()
                except Exception as exc:self._observation_load_error=str(exc)
            self._observation_engine=q
        return self._observation_engine

    def _open_observation_queue(self):
        if self._observation_window is not None and self._observation_window.winfo_exists():
            self._observation_window.deiconify();self._observation_window.lift();return
        q=self._queue_model();w=tk.Toplevel(self);self._observation_window=w
        self._queue_rows = {}
        self._plan_key = None
        self._preview_rows = {}
        self._queue_buttons = {}
        w.title('观测队列 · 射电天文自动观测与频谱分析软件 V1.0')
        w.geometry(f'{min(theme.px(1120), w.winfo_screenwidth()-24)}x{min(theme.px(660), w.winfo_screenheight()-90)}')
        w.minsize(theme.px(910),theme.px(500))
        theme.style_window(w)
        w.protocol('WM_DELETE_WINDOW', w.withdraw)
        style = ttk.Style(w)
        style.configure("Queue.Treeview", rowheight=theme.px(36), background=theme.INK,
                        fieldbackground=theme.INK, foreground=theme.TEXT, borderwidth=0, font=(theme.UI_FONT, 10))
        style.map("Queue.Treeview", background=[("selected", theme.ACCENT_DIM)],
                  foreground=[("selected", "#ffffff")])
        style.configure("Queue.Treeview.Heading", padding=(3, theme.px(7)), foreground=theme.MUTED,
                        background=theme.PANEL_ALT, lightcolor=theme.PANEL_ALT, darkcolor=theme.PANEL_ALT,
                        bordercolor=theme.PANEL_ALT, relief="flat", font=(theme.UI_FONT, 9, "bold"))
        style.map("Queue.Treeview.Heading", background=[("active", theme.HOVER)])
        style.configure("Queue.Horizontal.TProgressbar", background=theme.ACCENT,
                        troughcolor=theme.BORDER, borderwidth=0, thickness=theme.px(3),
                        lightcolor=theme.ACCENT, darkcolor=theme.ACCENT)
        header = ttk.Frame(w, style="Deck.TFrame", padding=(theme.px(16), theme.px(12), theme.px(16), 0))
        header.pack(fill="x")
        self.queue_metrics = []
        for col, (label, weight) in enumerate([("观测目标", 4), ("队列进度", 3), ("模型角距", 2),
                                               ("停稳反馈", 2), ("有效曝光", 2)]):
            header.columnconfigure(col, weight=weight, uniform="stats")
            cell = ttk.Frame(header, style="Deck.TFrame")
            cell.grid(row=0, column=col, sticky="nsew")
            if col:
                tk.Frame(cell, width=1, bg=theme.BORDER).pack(side="left", fill="y", padx=(0, theme.px(13)))
            ttk.Label(cell, text=label, style="Deck.TLabel").pack(anchor="w")
            var = tk.StringVar(w)
            self.queue_metrics.append(var)
            ttk.Label(cell, textvariable=var, style="Deck.TLabel", anchor="w", width=1,
                      font=(theme.UI_FONT, 12, "bold"), foreground=theme.ACCENT if not col else theme.TEXT
                      ).pack(fill="x", pady=(theme.px(3), 0))
        self.queue_progress = ttk.Progressbar(header, style="Queue.Horizontal.TProgressbar")
        self.queue_progress.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(theme.px(10), 0))
        self._phase_labels = []
        self._last_phase = None
        phases = ttk.Frame(w, style="Deck.TFrame", padding=(theme.px(16), theme.px(9)))
        phases.pack(fill="x")
        for i, name in enumerate(("检查输入", "云台转向", "停稳检查", "频谱积分", "保存结果")):
            phases.columnconfigure(i, weight=1, uniform="phases")
            label = ttk.Label(phases, text=f"{i+1:02d}    {name}", style="Deck.TLabel",
                              anchor="center", padding=(0, theme.px(4)))
            label.grid(row=0, column=i, sticky="ew", padx=(0, theme.px(3)))
            self._phase_labels.append(label)
        form = ttk.Frame(w, padding=(theme.px(12), theme.px(9), theme.px(12), theme.px(3)))
        form.pack(fill="x")
        self.queue_fields={}
        for column,(key,label,value,width) in enumerate([
            ('duration','采集窗  /  s','60',9),('settle','停稳时间  /  s','3',7),
            ('min_altitude','最低仰角  /  °','5',8),('retries','失败重试  /  次','2',7),
            ('when','开始时刻（北京时间，可留空）','',23)]):
            form.columnconfigure(column, weight=2 if column == 4 else 1, uniform="fields")
            cell = ttk.Frame(form)
            cell.grid(row=0, column=column, padx=theme.px(4), sticky="ew")
            ttk.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w", pady=(0, theme.px(3)))
            var = self.queue_fields[key] = tk.StringVar(w, value=value)
            ttk.Entry(cell, textvariable=var, width=width, font=(theme.MONO_FONT, 10)).pack(fill="x")
        self.queue_target_var = tk.StringVar(w)
        ttk.Label(form, textvariable=self.queue_target_var, style="Section.TLabel", width=1).grid(
            row=1, column=0, columnspan=4, sticky="ew", pady=(theme.px(7),theme.px(4)), padx=theme.px(4))
        ttk.Label(form, text="YYYY-MM-DD HH:MM", style="Muted.TLabel", font=(theme.MONO_FONT, 9)).grid(
            row=1, column=4, sticky="w", padx=theme.px(4))
        tools=ttk.Frame(w,padding=(theme.px(12),0))
        tools.pack(fill='x')
        for label,command in [('添加星图目标',self._queue_add_selected),('添加太阳',lambda:self._queue_add_selected(True)),
                ('预检（不转动）',self._queue_preview),('新建计划',self._queue_new),('删除选中',self._queue_delete),
                ('下移',lambda:self._queue_move(1)),('上移',lambda:self._queue_move(-1))]:
            style_name = "Accent.TButton" if label == "预检（不转动）" else "Tool.TButton"
            btn = ttk.Button(tools, text=label, command=command, style=style_name)
            btn.pack(side="right" if label in ("新建计划", "删除选中", "上移", "下移") else "left",
                     padx=theme.px(3))
            self._queue_buttons[label] = btn
        self.queue_preview_var = tk.StringVar()
        ttk.Label(w,textvariable=self.queue_preview_var,padding=(theme.px(16),theme.px(7)),
                  style='Muted.TLabel').pack(fill='x')
        controls=ttk.Frame(w,padding=(theme.px(12),theme.px(8)))
        controls.pack(side='bottom',fill='x')
        for label,command in [('开始 / 继续',self._queue_start),('暂停',lambda:self._queue_pause()),
                              ('跳过当前',self._queue_skip),('停止队列',self._queue_stop)]:
            style_name = {'开始 / 继续':'Accent.TButton','停止队列':'Danger.TButton'}.get(label,'TButton')
            btn = ttk.Button(controls,text=label,command=command,style=style_name)
            btn.pack(side='left',padx=theme.px(3))
            self._queue_buttons[label] = btn
        ttk.Label(controls,text='关闭窗口后队列继续运行，重启后需手动继续',style='Muted.TLabel').pack(side='right')
        self.queue_status_var=tk.StringVar()
        ttk.Label(w,textvariable=self.queue_status_var,padding=(theme.px(16),theme.px(6)),
                  wraplength=theme.px(860),style='Section.TLabel').pack(side='bottom',fill='x')
        frame=ttk.Frame(w,padding=(theme.px(16),0))
        frame.pack(fill='both',expand=True)
        columns=[('num','序号',46),('target','观测目标',145),('start','最早开始 · 北京时间',152),
                 ('duration','采集窗 s',76),('pose','预检 Az / El (°)',138),('state','执行状态',96),
                 ('attempts','尝试',56),('exposure','有效曝光 s',96)]
        tree=self.queue_tree=ttk.Treeview(frame,columns=[k for k,_,_ in columns],show='headings',
                                        style='Queue.Treeview',selectmode='browse',height=7)
        for key,label,width in columns:
            anchor='w' if key=='target' else 'center'
            tree.heading(key,text=label,anchor=anchor)
            tree.column(key,width=theme.px(width),stretch=key=='target',anchor=anchor)
        for tag,fg,bg in [('current',theme.ACCENT,theme.ACTIVE),('complete',theme.GOOD,theme.INK),
                          ('skipped',theme.MUTED,theme.PANEL),('warning',theme.WARN,theme.PANEL),
                          ('pending',theme.TEXT,theme.INK),('stripe',theme.TEXT,theme.PANEL)]:
            tree.tag_configure(tag,foreground=fg,background=bg)
        tree.bind('<<TreeviewSelect>>',lambda e:self._queue_button_states(self._queue_model()))
        scroll=ttk.Scrollbar(frame,orient='vertical',command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        tree.pack(fill='both',expand=True)
        self._queue_render()

    def _render_phase(self, q):
        # Reflect only confirmed progress within the current attempt.
        active = {"checking": 0, "slewing": 1, "settling": 2, "beginning": 3, "capturing": 3,
                  "saving": 4}.get(q.state)
        saved = bool(q.jobs) and q.state == "complete" and all(r["status"] == "complete" for r in q.jobs)
        key = (active, saved)
        if key == self._last_phase:
            return
        self._last_phase = key
        for index, label in enumerate(self._phase_labels):
            done = saved or (active is not None and index < active)
            label.configure(background=theme.ACTIVE if index == active else theme.PANEL,
                            foreground=theme.ACCENT if index == active else theme.GOOD if done else theme.MUTED)

    def _queue_button_states(self,q):
        selection = self.queue_tree.selection()
        pos = next((i for i,r in enumerate(q.jobs) if selection and r['id']==selection[0]), -1)
        manual = not q.active and not q.adapter.scripted
        editable = manual and pos >= q.index
        pending = q.index < len(q.jobs)
        enabled = {'上移':editable and pos>q.index, '下移':editable and pos+1<len(q.jobs),
                   '删除选中':editable, '新建计划':not q.active, '添加太阳':manual,
                   '添加星图目标':manual and self._selected is not None, '预检（不转动）':pending and not q.active,
                   '开始 / 继续':pending and not q.active, '跳过当前':pending,
                   '暂停':q.active, '停止队列':q.active}
        for label,btn in self._queue_buttons.items():
            if btn.instate(['disabled']) == enabled[label]:
                btn.state(['!disabled'] if enabled[label] else ['disabled'])

    def _queue_move(self,step):
        try:
            selected = self.queue_tree.selection()
            if selected:
                self._queue_model().move(selected[0],step)
                self._queue_render()
                self.queue_tree.see(selected[0])
        except Exception as exc:
            self._queue_ui_error(exc)

    def _queue_ui_error(self,exc):messagebox.showerror('观测队列',str(exc),parent=self._observation_window or self)

    def _queue_add_selected(self,sun=False):
        try:
            if self._observation_load_error:raise ValueError('原计划读取失败，请先新建计划：'+self._observation_load_error)
            q=self._queue_model()
            if q.adapter.scripted:raise ValueError('脚本巡天计划单独保存；新建手动计划后可添加目标')
            selected=dict(kind='sun',name='太阳',ra=0.,dec=0.) if sun else self._selected
            if selected is None:raise ValueError('请先在星图选择目标')
            if selected.get('kind') in ('moon','planet','satellite'):raise ValueError('本版队列仅支持固定赤经赤纬目标及太阳')
            fields={k:v.get().strip() for k,v in self.queue_fields.items()}
            when=datetime.strptime(fields['when'],'%Y-%m-%d %H:%M').replace(tzinfo=LOCAL_ZONE).timestamp() if fields['when'] else 0.
            if when and when<time.time()-60:raise ValueError('开始时刻已经过去，请更正北京时间')
            job=ObservationJob(selected['name'],float(selected['ra'])%360,float(selected['dec']),
                kind='sun' if selected.get('kind')=='sun' else 'fixed',duration=float(fields['duration']),
                settle=float(fields['settle']),min_altitude=float(fields['min_altitude']),not_before=when,retries=int(fields['retries']))
            q.add(job);self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_new(self):
        try:
            q=self._queue_model()
            if q.active:raise ValueError('请先停止当前队列')
            if q.adapter.scripted:
                if q.cancel_future is not None and not q.cancel_future.done():
                    raise ValueError('上一测点尚未取消，请稍候')
                q.adapter.close()
                self._observation_engine=None
                self._observation_load_error=None
                q=self._queue_model()
            if q.path.exists():
                backup=q.path.with_name('observation_queue.bak-'+str(time.time_ns())+'.json')
                backup.write_bytes(q.path.read_bytes())
            self._observation_engine=ObservationQueue(q.path,self._observation_adapter)
            self._observation_load_error=None;self._observation_engine.persist();self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_delete(self):
        try:
            q=self._queue_model()
            if q.active:raise ValueError('请先暂停再编辑')
            selected=self.queue_tree.selection()
            if not selected:return
            index=next(i for i,r in enumerate(q.jobs) if r['id']==selected[0])
            if index<q.index:raise ValueError('已完成任务保留用于结果溯源；可新建计划')
            if q.adapter.scripted:raise ValueError('脚本计划不可编辑')
            removed=q.jobs.pop(index)
            try:
                q.persist()
            except Exception:
                q.jobs.insert(index,removed)
                raise
            self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_preview(self):
        try:
            q = self._queue_model()
            if q.active or q.index >= len(q.jobs):
                raise ValueError('请先暂停并确认有待执行目标')
            at = time.time()
            estimates = {}
            for row in q.jobs[q.index:]:
                job = ObservationJob(**row['spec'])
                at = max(at, job.not_before)
                end = at + 185 + job.duration + job.settle
                try:
                    az,el = q.adapter.geometry(job,at)
                    q.adapter.geometry(job,end)
                    estimates[row['id']] = f'{az:.1f} / {el:.1f}'
                except ValueError:
                    estimates[row['id']] = '不可达'
                at = end
            self._preview_rows = estimates
            valid = len(estimates) - list(estimates.values()).count('不可达')
            stamp = datetime.now(LOCAL_ZONE).strftime('%H:%M:%S')
            self.queue_preview_var.set(f'预检于 {stamp}    {valid} / {len(estimates)} 项可达    '
                                       '方位与仰角为估算值，执行时重新检查反馈和限位')
            self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_start(self):
        try:
            q=self._queue_model()
            if self._observation_load_error:raise ValueError(self._observation_load_error)
            if q.active:return
            self._queue_start_checked(q)
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_start_checked(self,q):
        if self._survey is not None or self.track_var.get() or not self._goto_ready(quiet=True):
            raise ValueError('需云台已连接、完成标定且空闲；请先停止跟踪、微调或其他扫描')
        q.adapter.bind()
        q.start()
        self._survey={'type':'observation_queue'}
        self._queue_render()

    def _script_queue_start(self,options,*,at=None):
        from survey_script import survey_plan
        if self._survey is not None or self.track_var.get() or not self._goto_ready(quiet=True):
            raise ValueError('云台未连接、未标定或已有控制任务')
        previous=self._queue_model()
        if previous.active:raise ValueError('正在运行的观测队列不能被替换')
        if previous.cancel_future is not None:
            if not previous.cancel_future.done():raise ValueError('上一测点尚未取消，请稍候')
            previous.cancel_future.result()
        reading=self.ptz.latest
        if pm.feedback_issue(reading, time.time()):
            raise TimeoutError('没有新鲜的云台编码器反馈')
        rows=survey_plan(self._cfg,self._pan_limits,time.time() if at is None else at,reading=reading,**options)
        adapter=AppObservationAdapter(self)
        adapter.scripted=True
        q=ObservationQueue(application_directory()/'observation_queue.json',adapter)
        q.path=q.path.with_name(f'observation_script_{q.run_id}.json')
        previous_error=self._observation_load_error
        try:
            for row in rows:q.add(ObservationJob(**row['job']))
            self._observation_engine=q
            self._observation_adapter=adapter
            self._observation_load_error=None
            self._queue_start_checked(q)
        except Exception:
            if q.active:self._queue_stop()
            self._observation_engine=previous
            self._observation_adapter=previous.adapter
            self._observation_load_error=previous_error
            adapter.close()
            raise
        previous.adapter.close()
        return dict(run_id=q.run_id,plan=str(q.path),targets=rows,state=q.state)

    def _queue_pause(self,reason='用户暂停'):
        q=getattr(self,'_observation_engine',None)
        if q is None:return
        try:q.pause(reason)
        except Exception as exc:q.state='paused';q.reason='暂停失败：'+str(exc)
        self._queue_release_reservation();self._queue_render()

    def _queue_stop(self):
        q=getattr(self,'_observation_engine',None)
        if q is None:return
        try:q.stop()
        except Exception as exc:q.state='stopped';q.reason='停止失败：'+str(exc)
        self._queue_release_reservation();self._queue_render()

    def _queue_skip(self):
        try:self._queue_model().skip();self._queue_release_reservation();self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_release_reservation(self):
        if getattr(self,'_survey',None) is not None and self._survey.get('type')=='observation_queue':self._survey=None

    def _queue_tick(self):
        q=getattr(self,'_observation_engine',None)
        if q is None:return
        q.tick()
        if not q.active:self._queue_release_reservation()
        self._queue_render()

    def _queue_render(self):
        q=getattr(self,'_observation_engine',None)
        if q is None:return
        pending = q.index < len(q.jobs)
        spec = q.jobs[q.index]['spec'] if pending else None
        name = spec['name'] if pending else '—'
        phase = STATE_LABELS.get(q.state,q.state)
        summary = f'{phase}  ·  已处理 {q.index} / {len(q.jobs)}'
        if pending:
            summary += f'  ·  {name}'
        if q.reason:
            summary += '  ·  ' + q.reason
        if self.observation_summary.get()!=summary:
            self.observation_summary.set(summary)
        if self._observation_window is None or not self._observation_window.winfo_exists():
            return
        def show(var,value):
            if var.get()!=value:
                var.set(value)
        selection = self._selected
        show(self.queue_target_var, "星图目标    " + (selection["name"][:32] if selection else "尚未选择"))
        self._render_phase(q)
        show(self.queue_status_var, (self._observation_load_error+'  ·  ' if self._observation_load_error else '')+summary)
        plan = (q.run_id,tuple(r['id'] for r in q.jobs))
        if self._plan_key != plan:
            self._plan_key = plan
            self._preview_rows = {}
            self.queue_preview_var.set('预检会估算各目标开始和结束时的可达性，调整顺序后请重新预检')
        measuring = q.state in ('settling','beginning','capturing','saving')
        delta = f'{q.error_deg:.2f}°' if measuring and q.error_deg is not None else '—'
        settled = '—'
        if q.state=='settling':
            elapsed = q.mono()-q.stable_since if q.stable_since is not None else 0.
            settled = f'{q.stable_count} 次  {elapsed:.1f} s'
        elif measuring:
            settled = '已停稳'
        exposure = q.effective_seconds if measuring else None
        total = sum((r.get('result') or {}).get('effective_seconds',0.) for r in q.jobs)
        metrics = [name if len(name)<=16 else name[:15]+'…',f'{q.index} / {len(q.jobs)}  ·  {phase}',
                   delta,settled, f'{exposure:.3f} s' if exposure is not None else '—']
        if not pending and q.jobs:
            metrics[0] = f"已保存 {sum(r['status']=='complete' for r in q.jobs)} 项"
            metrics[-1] = f'共 {total:.3f} s'
        for var,value in zip(self.queue_metrics,metrics):
            show(var,value)
        self.queue_progress.configure(maximum=max(1,len(q.jobs)),value=q.index)
        self._queue_button_states(q)
        tree = self.queue_tree
        old = self._queue_rows
        for item in old.keys()-set(plan[1]):
            tree.delete(item)
            del old[item]
        for i,r in enumerate(q.jobs):
            item = r['id']
            state = q.state if q.active and i==q.index else r['status']
            preview = self._preview_rows.get(item,'—')
            effective = exposure if i==q.index else (r.get('result') or {}).get('effective_seconds')
            key = (i,state,preview,r['attempts'],effective)
            if old.get(item)==key:
                continue
            s = r['spec']
            when = datetime.fromtimestamp(s['not_before'],LOCAL_ZONE).strftime('%m-%d %H:%M') if s['not_before'] else '按顺序'
            values = (i+1,s['name'],when,f"{s['duration']:g}",preview,STATE_LABELS.get(state,state),
                      r['attempts'],f'{effective:.3f}' if effective is not None else '—')
            if state in ('complete','skipped'):
                tag = state
            elif state=='retry_wait' or (state=='pending' and preview=='不可达'):
                tag = 'warning'
            elif i==q.index:
                tag = 'current'
            else:
                tag = 'stripe' if i%2 else 'pending'
            if item in old:
                tree.item(item,values=values,tags=(tag,))
                if old[item][0]!=i:
                    tree.move(item,'',i)
            else:
                tree.insert('',i,iid=item,values=values,tags=(tag,))
            old[item] = key
        # Follow a new live point once, then let users inspect other rows.
        live = q.jobs[q.index]["id"] if pending and q.active else None
        if live and live != getattr(self, "_visible_queue_job", None):
            tree.see(live)
        self._visible_queue_job = live

    def _queue_close(self):
        self._queue_stop()
        adapter=getattr(self,'_observation_adapter',None)
        if adapter is not None:adapter.close()
