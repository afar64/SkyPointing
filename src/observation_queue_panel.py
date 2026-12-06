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
        if latest is None or not 0<=time.time()-latest.get('t',0)<=1.5:raise TimeoutError('云台角度反馈过期，已停止运动')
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
        if self.scripted:
            h._on_sky_select(dict(kind='star',name=job.name,ra=job.ra_deg,dec=job.dec_deg,mag=None))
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
        self.observation_summary=tk.StringVar(value='选目标 → 停稳 → 真实 IF Average → 保存 → 下一目标')
        ttk.Label(box,textvariable=self.observation_summary,wraplength=wrap,style='Muted.TLabel').pack(fill='x')
        self._observation_window=None;self._observation_engine=None;self._observation_adapter=None
        self._observation_load_error=None;self._observation_last_signature=None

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
        self._observation_last_signature=None
        w.title('多目标观测队列 · 真实 IF Average');w.geometry(f'{theme.px(1080)}x{theme.px(600)}')
        w.minsize(theme.px(900),theme.px(480));theme.style_window(w)
        w.protocol('WM_DELETE_WINDOW',w.withdraw)
        form=ttk.Frame(w,padding=theme.px(8));form.pack(fill='x')
        self.queue_fields={}
        for column,(key,label,value,width) in enumerate([
            ('duration','采集窗 s (1–120)','60',9),('settle','停稳 s','3',7),('min_altitude','最低仰角 °','5',8),
            ('retries','失败重试','2',7),('when','开始时刻（北京时间，可留空）','',23)]):
            cell=ttk.Frame(form);cell.grid(row=0,column=column,padx=theme.px(4),sticky='w')
            ttk.Label(cell,text=label).pack(anchor='w');var=tk.StringVar(value=value);self.queue_fields[key]=var
            ttk.Entry(cell,textvariable=var,width=width).pack(fill='x')
        ttk.Label(form,text='日期格式 YYYY-MM-DD HH:MM；每项重置插件平均。关闭任务窗仍运行，App重开后保持暂停。').grid(row=1,column=0,columnspan=5,sticky='w',pady=theme.px(4))
        self.queue_target_var=tk.StringVar(value='在星图选择目标，然后添加；太阳使用实时坐标。')
        ttk.Label(form,textvariable=self.queue_target_var).grid(row=2,column=0,columnspan=5,sticky='w')
        tools=ttk.Frame(w,padding=(theme.px(8),0));tools.pack(fill='x')
        for label,command in [('添加星图目标',self._queue_add_selected),('添加太阳',lambda:self._queue_add_selected(True)),
            ('预检（不转动）',self._queue_preview),('删除选中',self._queue_delete),('新建空计划',self._queue_new)]:
            ttk.Button(tools,text=label,command=command).pack(side='left',padx=theme.px(3))
        frame=ttk.Frame(w,padding=theme.px(8));frame.pack(fill='both',expand=True)
        self.queue_tree=ttk.Treeview(frame,columns=('target','start','duration','state','attempts','exposure'),show='headings',height=12)
        for key,label,width in [('target','目标',200),('start','最早开始（北京时间）',175),('duration','采集窗 s',90),
            ('state','任务状态',100),('attempts','尝试次数',80),('exposure','有效曝光 s',110)]:
            self.queue_tree.heading(key,text=label);self.queue_tree.column(key,width=theme.px(width),stretch=key=='target')
        scroll=ttk.Scrollbar(frame,orient='vertical',command=self.queue_tree.yview)
        self.queue_tree.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');self.queue_tree.pack(fill='both',expand=True)
        controls=ttk.Frame(w,padding=theme.px(8));controls.pack(fill='x')
        for label,command in [('开始 / 继续',self._queue_start),('暂停',lambda:self._queue_pause()),('跳过当前',self._queue_skip),
            ('停止队列',self._queue_stop)]:
            ttk.Button(controls,text=label,command=command,style='Danger.TButton' if label=='停止队列' else 'TButton').pack(side='left',padx=theme.px(3))
        self.queue_status_var=tk.StringVar();ttk.Label(w,textvariable=self.queue_status_var,padding=theme.px(8),wraplength=theme.px(1000)).pack(fill='x')
        self._queue_render()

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
            q.jobs.pop(index);q.persist();self._queue_render()
        except Exception as exc:self._queue_ui_error(exc)

    def _queue_preview(self):
        try:
            q=self._queue_model();lines=[]
            if not q.jobs:raise ValueError('请先添加目标')
            at=time.time()
            for row in q.jobs[q.index:]:
                job=ObservationJob(**row['spec']);at=max(at,job.not_before)
                az,el=self._observation_adapter.geometry(job,at)
                self._observation_adapter.geometry(job,at+185+job.duration+job.settle)
                lines.append(f'{job.name}：Az {az:.1f}° El {el:.1f}° 可达（估算）')
                at+=185+job.duration+job.settle
            self.queue_status_var.set('；'.join(lines)+'。执行时逐次检查输入、反馈和限位。')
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
        if reading is None or not 0<=time.time()-reading.get('t',0)<=1.5:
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
        summary=f"{STATE_LABELS.get(q.state,q.state)} · {min(q.index+1,len(q.jobs))}/{len(q.jobs)} · {q.reason}"
        self.observation_summary.set(summary)
        if self._observation_window is None or not self._observation_window.winfo_exists():return
        selection=self._selected
        self.queue_target_var.set('当前星图目标：'+(selection['name'] if selection else '未选择'))
        self.queue_status_var.set((self._observation_load_error+'；' if self._observation_load_error else '')+summary)
        rows=[]
        for r in q.jobs:
            job=ObservationJob(**r['spec']);result=r.get('result') or {}
            when=datetime.fromtimestamp(job.not_before,LOCAL_ZONE).strftime('%Y-%m-%d %H:%M') if job.not_before else '按队列顺序立即'
            rows.append((r['id'],(job.name,when,f'{job.duration:g}',STATE_LABELS.get(r['status'],r['status']),
                r['attempts'],f"{result.get('effective_seconds',0):.3f}" if result else '--')))
        signature=json.dumps(rows,ensure_ascii=False)
        if signature==self._observation_last_signature:return
        existing=set(self.queue_tree.get_children());ids={r[0] for r in rows}
        for item in existing-ids:self.queue_tree.delete(item)
        for index,(item,values) in enumerate(rows):
            if item in existing:self.queue_tree.item(item,values=values)
            else:self.queue_tree.insert('',tk.END,iid=item,values=values)
            self.queue_tree.move(item,'',index)
        self._observation_last_signature=signature

    def _queue_close(self):
        self._queue_stop()
        adapter=getattr(self,'_observation_adapter',None)
        if adapter is not None:adapter.close()
