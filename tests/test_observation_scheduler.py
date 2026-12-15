"""Queue decisions use deterministic time and simulated devices, never a PTZ."""
from concurrent.futures import Future
import json
import pytest
from observation_scheduler import ObservationJob,ObservationQueue,ContextChanged


def completed(value):
    future=Future();future.set_result(value);return future


class Adapter:
    def __init__(self):
        self.calls=[];self.ready=True;self.ctx={'site':[25,110]};self.config={'nfft':8192}
        self.pid=None;self.end=False;self.stamp=0;self.drift=0;self.cancel=completed({'ok':True})
    def context(self):return dict(self.ctx)
    def check(self,job):pass
    def slew(self,job):self.calls.append(('slew',job.name))
    def motion(self):return {'arrived':True}
    def halt(self):self.calls.append(('halt',))
    def pointing(self,job):self.stamp+=1;return self.drift,self.stamp
    def submit(self,command,**fields):
        self.calls.append((command,fields))
        if command=='status':return completed(dict(ready=self.ready,fresh=self.ready,config=self.config,config_id='config1'))
        if command=='cancel':return self.cancel
        if command=='begin':self.pid=fields['point_id']
        return completed(dict(state='complete' if self.end else 'collecting',point_id=self.pid,config_id='config1',
            frame_count=4,effective_seconds=.01,dropped_samples=0))
    def save_result(self,run,row,data):self.calls.append(('save',row['id']));return completed({'saved':True})
    def validate_result(self,result):assert result=={'saved':True}


@pytest.fixture
def queue(tmp_path):
    clock=[100.];adapter=Adapter()
    q=ObservationQueue(tmp_path/'queue.json',adapter,mono=lambda:clock[0],utc=lambda:1000+clock[0])
    q.add(ObservationJob('target',10,20,duration=1,settle=1))
    return q,adapter,clock


def advance(q,clock,steps=1):
    for _ in range(steps):clock[0]+=.5;q.tick()


def test_two_jobs_wait_settle_capture_save_and_resume(queue):
    q,a,c=queue;q.add(ObservationJob('second',15,22,duration=1,settle=1,not_before=1200))
    q.start();advance(q,c,7)
    assert q.state=='capturing'
    a.end=True;advance(q,c,4)
    assert q.index==1 and q.jobs[0]['status']=='complete'
    assert len([x for x in a.calls if x[0]=='slew'])==1
    q.pause();q2=ObservationQueue(q.path,a,mono=lambda:c[0],utc=lambda:1000+c[0]);q2.load()
    assert q2.state=='paused' and q2.index==1
    before=len(a.calls);q2.tick();assert len(a.calls)==before
    c[0]=201;q2.start();advance(q2,c,10)
    assert q2.state=='complete' and q2.jobs[1]['status']=='complete'


def test_no_motion_without_fresh_plugin_input(queue):
    q,a,c=queue;a.ready=False;q.start();advance(q,c,4)
    assert not any(x[0]=='slew' for x in a.calls)
    assert q.state=='retry_wait'


def test_stop_during_begin_never_accepts_late_result(queue):
    q,a,c=queue;q.start();advance(q,c,6)
    assert q.point_id is not None
    q.stop();a.end=True;advance(q,c,20)
    assert q.state=='stopped' and q.index==0
    assert not any(x[0]=='save' for x in a.calls)
    assert any(x[0]=='cancel' for x in a.calls)


def test_config_change_halts_and_preserves_pending(queue):
    q,a,c=queue;q.start();advance(q,c,3)
    a.ctx={'site':[0,0]};advance(q,c)
    assert q.state=='paused' and q.jobs[0]['status']=='pending'
    with pytest.raises(ContextChanged):q.start()


def test_retries_never_mix_partial_attempts(queue):
    q,a,c=queue;q.start();advance(q,c,7);first=q.point_id
    a.drift=2;advance(q,c)
    assert q.state=='retry_wait' and q.jobs[0]['retry_used']==1
    a.drift=0;advance(q,c,12)
    assert q.point_id!=first and q.jobs[0]['attempts']==2
    assert not any(x[0]=='save' for x in a.calls)


def test_restore_invalid_completed_result_is_rejected(queue):
    q,a,c=queue
    d=q.payload();d['jobs'][0].update(status='complete',result={'saved':False})
    q.path.write_text(json.dumps(d),encoding='utf-8')
    with pytest.raises(AssertionError):q.load()


def test_start_waits_for_pending_cancel_before_new_commands(queue):
    q,a,c=queue;q.start();advance(q,c,7)
    a.cancel=Future();q.pause();before=len(a.calls)
    with pytest.raises(ValueError,match='取消尚未完成'):q.start()
    advance(q,c,10);assert len(a.calls)==before
    a.cancel.set_result({'ok':True});q.start();assert q.active


def test_stale_feedback_cannot_satisfy_three_independent_settle_readings(queue):
    q,a,c=queue;a.pointing=lambda job:(0.,1)
    q.start();advance(q,c,12)
    assert q.state=='settling' and not any(x[0]=='begin' for x in a.calls)


def test_source_configuration_change_during_slew_blocks_capture(queue):
    q,a,c=queue;q.start();advance(q,c,3)
    a.config={'nfft':4096};advance(q,c,2)
    assert q.state=='paused'
    assert not any(x[0]=='begin' for x in a.calls)


def test_retry_exhaustion_stays_paused_instead_of_skipping(queue):
    q,a,c=queue;a.ready=False;q.start();advance(q,c,40)
    assert q.state=='paused' and '重试耗尽' in q.reason and q.index==0
    assert not any(x[0]=='slew' for x in a.calls)


@pytest.mark.parametrize('changes',[dict(duration=0),dict(duration=121),dict(ra_deg=float('nan')),dict(retries=True),dict(kind='moon')])
def test_invalid_jobs_never_enter_queue(changes):
    spec=dict(name='x',ra_deg=10,dec_deg=20);spec.update(changes)
    with pytest.raises(ValueError):ObservationJob(**spec)


def test_queue_replace_recovers_from_transient_windows_denial(queue, monkeypatch):
    q, _, _ = queue
    original = type(q.path).replace
    calls = []
    def transient(path, target):
        calls.append(path)
        if len(calls) <= 2:
            error = PermissionError('temporarily busy')
            error.winerror = 5
            raise error
        return original(path, target)
    monkeypatch.setattr(type(q.path), 'replace', transient)
    q.reason = 'updated'
    q.persist()
    assert 3 <= len(calls) <= 5 and len(set(calls)) == 1
    assert json.loads(q.path.read_text(encoding='utf-8'))['reason'] == 'updated'


def test_queue_replace_propagates_persistent_access_error(queue, monkeypatch):
    q, _, _ = queue
    saved = q.path.read_bytes()
    calls = []
    def denied(path, target):
        calls.append(path)
        error = PermissionError('busy')
        error.winerror = 32
        raise error
    monkeypatch.setattr(type(q.path), 'replace', denied)
    with pytest.raises(PermissionError, match='busy'):
        q.add(ObservationJob('another', 20, 30))
    assert len(calls) == 5
    assert len(q.jobs) == 1 and q.path.read_bytes() == saved


def test_queue_replace_does_not_retry_unrelated_errors(queue, monkeypatch):
    q, _, _ = queue
    saved = q.path.read_bytes()
    attempts = []
    def denied(path, target):
        attempts.append(path)
        raise PermissionError('other error')
    monkeypatch.setattr(type(q.path), 'replace', denied)
    with pytest.raises(PermissionError, match='other error'):
        q.persist()
    assert len(attempts) == 1 and q.path.read_bytes() == saved
