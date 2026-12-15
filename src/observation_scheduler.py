"""A bounded observation queue; all device actions belong to its injected adapter."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
import uuid


class ContextChanged(ValueError):
    """A calibration/source change requires deliberate user intervention."""


@dataclass(frozen=True)
class ObservationJob:
    name: str
    ra_deg: float
    dec_deg: float
    kind: str = 'fixed'
    duration: float = 60.
    settle: float = 3.
    min_altitude: float = 5.
    not_before: float = 0.
    retries: int = 2

    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip() or len(self.name)>120:
            raise ValueError('目标名称须为1～120字符')
        values=(self.ra_deg,self.dec_deg,self.duration,self.settle,self.min_altitude,self.not_before)
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in values):
            raise ValueError('任务参数必须为有限数值')
        if self.kind not in ('fixed','sun') or not 0<=self.ra_deg<360 or not -90<=self.dec_deg<=90:
            raise ValueError('目标坐标无效；目前支持固定赤经赤纬或实时太阳')
        if not 1<=self.duration<=120 or not 1<=self.settle<=30 or not 0<=self.min_altitude<=85:
            raise ValueError('每次采集窗须1～120秒，停稳1～30秒，最低仰角0～85度')
        if self.not_before<0 or self.not_before>4102444800 or type(self.retries) is not int or not 0<=self.retries<=3:
            raise ValueError('任务时刻或重试次数无效')


class ObservationQueue:
    """Tick on the UI thread; adapter RPC and result writes return bounded Futures.

    A pause/restart always retries the incomplete capture under a new point ID.
    Accepted jobs are never counted until their immutable result is saved.
    """
    ACTIVE={'waiting','checking','slewing','settling','beginning','capturing','saving','retry_wait'}

    def __init__(self,path,adapter,*,mono=time.monotonic,utc=time.time):
        self.path=Path(path);self.adapter=adapter;self.mono=mono;self.utc=utc
        self.run_id=uuid.uuid4().hex;self.jobs=[];self.index=0;self.state='idle';self.reason=''
        self.context=None;self.radio_config=None;self.history=[]
        self.future=self.watch=None;self.cancel_future=None;self.point_id=None
        self.config_id=None;self.last_watch=self.last_poll=0.;self.stage_started=0.
        self._reset_progress()

    def _reset_progress(self):
        self.stable_since = self.last_feedback = self.error_deg = None
        self.effective_seconds = None
        self.stable_count = 0

    def _read_pointing(self, job):
        error, stamp = self.adapter.pointing(job)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in (error, stamp)) or error < 0 or stamp <= 0:
            raise TimeoutError('指向角距或反馈时间无效')
        if self.last_feedback is not None and stamp < self.last_feedback:
            raise TimeoutError('编码器时间倒退')
        self.error_deg = error
        if error > 1.5:
            raise TimeoutError('指向偏离目标超过 1.5°')
        if stamp == self.last_feedback:
            return False
        self.last_feedback = stamp
        return True

    @property
    def active(self):return self.state in self.ACTIVE

    @property
    def job(self):return ObservationJob(**self.jobs[self.index]['spec'])

    def add(self,job):
        if self.active:raise ValueError('请先暂停队列再编辑')
        if len(self.jobs)>=256:raise ValueError('每个计划最多256项')
        self.jobs.append(dict(id=uuid.uuid4().hex,spec=asdict(job),status='pending',attempts=0,retry_used=0,result=None))
        previous = self.state
        if self.state=='complete':self.state='paused'
        try:
            self.persist()
        except Exception:
            self.jobs.pop()
            self.state = previous
            raise

    def move(self, job_id, step):
        """Reorder adjacent unfinished manual targets, keeping the saved prefix intact."""
        if self.active or getattr(self.adapter, 'scripted', False):
            raise ValueError('运行中或脚本计划不能调序')
        if step not in (-1, 1):
            raise ValueError('每次只可移动一项')
        i = next((k for k, row in enumerate(self.jobs) if row['id'] == job_id), -1)
        j = i + step
        if not self.index <= i < len(self.jobs) or not self.index <= j < len(self.jobs):
            raise ValueError('仅可调整待执行任务之间的顺序')
        rows = self.jobs
        if rows[i]['status'] != 'pending' or rows[j]['status'] != 'pending':
            raise ValueError('只能移动待执行任务')
        rows[i], rows[j] = rows[j], rows[i]
        try:
            self.persist()
        except Exception:
            rows[i], rows[j] = rows[j], rows[i]
            raise

    def payload(self):
        return dict(schema_version=1,type='observation_queue',run_id=self.run_id,state=self.state,reason=self.reason,
            index=self.index,jobs=self.jobs,context=self.context,radio_config=self.radio_config,history=self.history,
            restored_motion_policy='paused_until_explicit_start; incomplete_capture_restarts_with_new_id')

    def persist(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.path.with_name(self.path.name+'.'+uuid.uuid4().hex+'.tmp')
        temporary.write_text(json.dumps(self.payload(),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        # On Windows a brief sharing conflict can block an atomic rename.
        # Only retry the same snapshot; never remove the previous queue.
        for delay in (0.005, 0.010, 0.020, 0.040):
            try:
                temporary.replace(self.path)
                return
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33):
                    raise
                time.sleep(delay)
        temporary.replace(self.path)

    def load(self):
        if self.path.stat().st_size>2*1024*1024:raise ValueError('观测计划文件过大')
        data=json.loads(self.path.read_text(encoding='utf-8'))
        if data.get('schema_version')!=1 or data.get('type')!='observation_queue':raise ValueError('不是有效观测队列')
        rows=data.get('jobs');run=data.get('run_id','')
        if not isinstance(rows,list) or len(rows)>256 or not re.fullmatch('[a-f0-9]{32}',run):raise ValueError('队列格式无效')
        clean=[]
        for row in rows:
            job=ObservationJob(**row['spec'])
            if not re.fullmatch('[a-f0-9]{32}',row['id']):raise ValueError('任务编号无效')
            status=row.get('status')
            if status=='complete':
                self.adapter.validate_result(row['result'])
            clean.append(dict(id=row['id'],spec=asdict(job),status=status if status in ('complete','skipped') else 'pending',
                attempts=max(0,min(100000,int(row.get('attempts',0)))),retry_used=0,result=row.get('result') if status=='complete' else None))
        if len({row['id'] for row in clean}) != len(clean):raise ValueError('计划中存在重复任务编号')
        self.jobs=clean;self.run_id=run
        self.index=next((i for i,j in enumerate(clean) if j['status'] not in ('complete','skipped')),len(clean))
        self.context=data.get('context');self.radio_config=data.get('radio_config')
        self.state='paused' if self.index<len(clean) else 'complete'
        self.reason='已恢复计划；未完成测点需重新停稳和采集，点击开始后才会转动'
        self.history=list(data.get('history',[]))[-512:]

    def _set(self,state,reason=''):
        self.state=state;self.reason=reason
        self.history.append(dict(utc=datetime.fromtimestamp(self.utc(),timezone.utc).isoformat(),state=state,index=self.index,reason=reason))
        self.history=self.history[-512:]
        try:
            self.persist()
        except Exception as exc:
            # A storage fault is not a pointing failure. Never retry a different job.
            if self.active and (self.point_id or state in ('slewing', 'settling')):
                try:
                    self._halt()
                except Exception as halt_exc:
                    self.reason = f'保存队列失败：{exc}，停止失败：{halt_exc}'
                    self.state = 'paused'
                    raise
            if self.index < len(self.jobs) and self.jobs[self.index]['status'] == 'running':
                self.jobs[self.index]['status'] = 'pending'
            self.state = 'paused'
            self.reason = f'保存队列失败：{exc}，请检查存储并核对已保存的结果'
            raise

    def start(self):
        if self.active:return
        if self.cancel_future is not None:
            if not self.cancel_future.done():raise ValueError('上一次采集取消尚未完成，请稍候')
            self.cancel_future.result();self.cancel_future=None
        if self.index>=len(self.jobs):raise ValueError('没有待执行任务')
        current=self.adapter.context()
        if self.context is not None and self.context!=current:
            raise ContextChanged('站点、标定或接收配置与已保存计划不符；请恢复原配置或新建计划')
        self.context=current
        if self.job.not_before<=self.utc():self.adapter.check(self.job)
        self.jobs[self.index]['retry_used']=0
        self.future=self.watch=None;self.point_id=None;self.config_id=None
        self._reset_progress()
        self._set('waiting','等待任务时刻')

    def _halt(self):
        try:self.adapter.halt()
        finally:
            if self.point_id is not None:
                self.cancel_future=self.adapter.submit('cancel',point_id=self.point_id)
            self.future=self.watch=None;self.point_id=None

    def pause(self,reason='用户暂停',state='paused'):
        if not self.active:return
        try:self._halt()
        finally:
            self.jobs[self.index]['status']='pending';self._set(state,reason)

    def stop(self):self.pause('已停止；未完成测点未计入结果','stopped')

    def skip(self):
        if self.index>=len(self.jobs):return
        if self.active:self.pause('跳过当前任务')
        self.jobs[self.index]['status']='skipped';self.index+=1
        self._set('paused' if self.index<len(self.jobs) else 'complete','已跳过；点击开始继续')

    def _retry(self,reason):
        self._halt();row=self.jobs[self.index]
        if row['retry_used']>=self.job.retries:
            row['status']='pending';self._set('paused','重试耗尽：'+reason);return
        row['retry_used']+=1;row['status']='pending';self.retry_at=self.mono()+3.
        self._set('retry_wait',reason+'；将重新指向并完整采集')

    def _check_status(self,data):
        if not data.get('ready') or not data.get('fresh'):raise TimeoutError('真实IF Average没有新鲜IQ')
        if self.radio_config is None:self.radio_config=data['config']
        if self.radio_config!=data['config']:raise ContextChanged('IF Average设置发生改变；已暂停以免混合频谱')
        if self.config_id is None:self.config_id=data['config_id']
        if self.config_id!=data['config_id']:raise ContextChanged('IF Average进程或配置已更换')

    def tick(self):
        if not self.active:return
        try:self._tick()
        except ContextChanged as exc:
            try:
                self.pause(str(exc))
            except Exception as fault:
                self.state = 'paused'
                self.reason = f'{exc}，暂停失败：{fault}'
        except Exception as exc:
            if not self.active:return
            try:self._retry(str(exc))
            except Exception:
                if self.active:
                    self.state='paused';self.reason='保存或取消失败：'+str(exc)

    def _tick(self):
        now=self.mono();row=self.jobs[self.index];job=self.job
        if self.adapter.context()!=self.context:raise ContextChanged('站点、标定或接收配置已改变')
        if self.state=='waiting':
            if self.utc()<job.not_before:return
            self.adapter.check(job);self.future=self.adapter.submit('status');self.stage_started=now
            self._set('checking');return
        if self.state=='retry_wait':
            if now<self.retry_at:return
            if self.cancel_future is not None:
                if not self.cancel_future.done():return
                self.cancel_future.result();self.cancel_future=None
            self.future=self.adapter.submit('status');self.stage_started=now;self._set('checking');return
        if self.state=='checking':
            if not self.future.done():
                if now-self.stage_started>4:raise TimeoutError('插件状态检查超时')
                return
            self._check_status(self.future.result());self.future=None
            self.adapter.check(job);row['attempts']+=1
            self._reset_progress()
            self.adapter.slew(job);row['status']='running';self.stage_started=now
            self.last_watch=now;self._set('slewing');return
        if self.state in ('slewing','settling'):
            self.adapter.check(job)
            if self.watch is None and now-self.last_watch>=.5:
                self.watch=self.adapter.submit('status');self.last_watch=now
            if self.watch is not None:
                if self.watch.done():self._check_status(self.watch.result());self.watch=None
                elif now-self.last_watch>4:raise TimeoutError('转向时插件状态检查超时')
        if self.state=='slewing':
            if now-self.stage_started>185:raise TimeoutError('云台转向超时')
            motion=self.adapter.motion()
            if motion is None:return
            if not motion['arrived']:raise TimeoutError('转向未到位：'+motion.get('message',''))
            self.stage_started = now
            self._set('settling');return
        if self.state=='settling':
            # Allow five extra seconds for the first sample and polling jitter.
            if now - self.stage_started > job.settle + 5.:
                raise TimeoutError('等待独立停稳反馈超时')
            if not self._read_pointing(job):
                return
            if self.stable_since is None:
                self.stable_since = now
            self.stable_count += 1
            if now-self.stable_since<job.settle or self.stable_count<3:return
            self.point_id='q'+self.run_id+'_j'+row['id']+'_a'+str(row['attempts'])
            self.future=self.adapter.submit('begin',point_id=self.point_id,duration_seconds=job.duration,expected_config_id=self.config_id)
            self.stage_started=now;self._set('beginning');return
        if self.state in ('beginning','capturing'):
            self.adapter.check(job)
            self._read_pointing(job)
            if now-self.stage_started>job.duration+6:raise TimeoutError('IF Average采集超时')
            if self.future is None:
                if now-self.last_poll>=.5:self.future=self.adapter.submit('poll',point_id=self.point_id);self.last_poll=now
                return
            if not self.future.done():return
            data=self.future.result();self.future=None
            if data.get('config_id')!=self.config_id or data.get('point_id')!=self.point_id:
                raise ContextChanged('插件返回了其他测点或配置')
            if data['state'] in ('failed','cancelled'):raise TimeoutError('采集失败：'+data.get('reason',''))
            self.effective_seconds = data.get('effective_seconds')
            if data['state']=='collecting':
                if self.state!='capturing':self._set('capturing')
                self.reason=f"{data['frame_count']} FFT · 有效 {data['effective_seconds']:.3f}s"
                return
            if data['state']!='complete' or data.get('dropped_samples')!=0 or data.get('frame_count',0)<=0:
                raise ValueError('插件测点未完整完成或发生插件丢样')
            self.adapter.halt();self.future=self.adapter.save_result(self.run_id,row,data)
            self._set('saving');return
        if self.state=='saving':
            if not self.future.done():return
            result=self.future.result();self.adapter.validate_result(result)
            row['result']=result;row['status']='complete';self.index+=1
            self.future=None;self.point_id=None
            self._reset_progress()
            self._set('waiting' if self.index<len(self.jobs) else 'complete','上一任务已保存')
