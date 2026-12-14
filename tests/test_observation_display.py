"""Pointing, scheduling and display regression cases, with no devices attached."""
import math
import queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib.figure import Figure
import star_ptz_window as sky
from observation_scheduler import ObservationJob, ObservationQueue
from plot_tklive import LiveLine
from test_observation_scheduler import Adapter, advance


def scheduled(tmp_path, second=False):
    c = [100.]
    a = Adapter()
    q = ObservationQueue(tmp_path/'q.json', a, mono=lambda:c[0], utc=lambda:1000+c[0])
    q.add(ObservationJob('A', 10., 20., duration=1, settle=1))
    if second:
        q.add(ObservationJob('B', 20., 30., duration=1, settle=1))
    q.start()
    advance(q, c, 3)
    assert q.state == 'settling'
    return q, a, c


@pytest.mark.parametrize('bad', [math.nan, math.inf, -1.])
def test_invalid_separation_never_starts_capture(tmp_path, bad):
    q, a, c = scheduled(tmp_path)
    a.pointing = lambda job: (bad, c[0])
    advance(q, c, 3)
    assert q.point_id is None
    assert not any(op[0]=='begin' for op in a.calls)


def test_regressing_timestamps_never_complete_settling(tmp_path):
    q, a, c = scheduled(tmp_path)
    stamps = iter([10., 11., 10.])
    a.pointing = lambda job: (.1, next(stamps))
    advance(q, c, 3)
    assert not any(op[0]=='begin' for op in a.calls)


def test_frozen_feedback_has_bounded_wait(tmp_path):
    q, a, c = scheduled(tmp_path)
    a.pointing = lambda job: (.1, 100.)
    advance(q, c, 18)
    assert q.state in ('retry_wait','paused')
    assert not any(op[0]=='begin' for op in a.calls)


def test_duplicate_final_reading_cannot_end_settle(tmp_path):
    q, a, c = scheduled(tmp_path)
    stamps = iter([1., 2., 3., 3., 4.])
    a.pointing = lambda job: (.1, next(stamps))
    for t in (102,102.1,102.2,103.1):
        c[0]=t
        q.tick()
    assert q.state == 'settling'
    c[0]=103.2
    q.tick()
    assert q.state == 'beginning'


def test_disk_failure_after_result_does_not_retry_next_target(tmp_path, monkeypatch):
    q, a, c = scheduled(tmp_path, second=True)
    a.end = True
    advance(q, c, 4)
    assert q.state == 'saving'
    monkeypatch.setattr(q, 'persist', Mock(side_effect=OSError('disk full')))
    advance(q, c)
    assert q.state == 'paused' and q.index == 1
    assert q.jobs[0]['status'] == 'complete' and q.jobs[0]['result']
    assert 'disk full' in q.reason
    advance(q, c, 12)
    assert q.jobs[1]['retry_used'] == q.jobs[1]['attempts'] == 0
    assert ('slew', 'B') not in a.calls
    assert [op[0] for op in a.calls].count('save') == 1


def test_pending_jobs_can_reorder_without_changing_identity(tmp_path):
    q, a, c = scheduled(tmp_path)
    with pytest.raises(ValueError):
        q.move(q.jobs[0]['id'], 1)
    q.stop()
    q.add(ObservationJob('B',20,30))
    q.add(ObservationJob('C',30,40))
    q.skip()
    ids=[r['id'] for r in q.jobs]
    with pytest.raises(ValueError):
        q.move(ids[1], -1)
    q.move(ids[2], -1)
    restored=ObservationQueue(q.path, a)
    restored.load()
    assert [r['id'] for r in restored.jobs] == [ids[0],ids[2],ids[1]]
    assert restored.index == 1 and restored.state == 'paused'


def test_display_breaks_at_gaps_and_handles_descending_grid():
    ax = Figure(figsize=(5,3)).add_subplot()
    ax.set(xlim=(0,7),ylim=(0,10))
    items={}
    canvas=Mock()
    def create(*args,**kw):
        items[len(items)] = [None,kw['state']]
        return len(items)-1
    canvas.create_line.side_effect=create
    canvas.itemconfigure.side_effect=lambda j,state:items[j].__setitem__(1,state)
    canvas.coords.side_effect=lambda j,pts:items[j].__setitem__(0,pts)
    layer=SimpleNamespace(widget=canvas,add=lambda x:None,to_tk=lambda x,y:(x,y))
    line=LiveLine(layer,ax,color='#008080')
    def shown():
        return [xy for xy,vis in items.values() if vis=='normal']
    line.set_data([0,1,2,3,4,5,6],[0,1,2,np.nan,4,5,6])
    assert [len(x) for x in shown()] == [6,6]
    line.set_data([6,5,4,3,2,1,0],[6,5,4,np.inf,2,1,0])
    assert [len(x) for x in shown()] == [6,6]
    ax.set_xlim(4.5,5.5)
    line.redraw()
    assert len(shown()) == 1 and len(shown()[0]) == 6
    line.set_data([0,1],[np.nan,2])
    assert shown()==[]


def test_expired_feedback_clears_antenna_even_without_new_packet(monkeypatch):
    now=[120.]
    monkeypatch.setattr(sky.time,'time',lambda:now[0])
    h=SimpleNamespace(ptz=SimpleNamespace(connected=True, latest=dict(t=120.,pan=90.,tilt=35.)),
        _last_ptz=None,raw_var=Mock(),point_var=Mock(),chart=Mock(),
        _az_el_from_pan_tilt=lambda *x:(90.,35.),_site_lat=lambda:23.,_site_lon=lambda:110.)
    sky.StarPtzWindow._update_pointing(h)
    h.chart.set_antenna.assert_called_with((90.,35.))
    now[0]+=2
    sky.StarPtzWindow._update_pointing(h)
    h.chart.set_antenna.assert_called_with(None)
    h.ptz.latest=None
    sky.StarPtzWindow._update_pointing(h)
    assert '过期' not in h.raw_var.set.call_args.args[0]


def test_worker_rejects_impossible_time(tmp_path, monkeypatch):
    import threading
    monkeypatch.setattr('app_settings.application_directory', lambda:tmp_path)
    monkeypatch.setattr(sky,'GOTO_TIMEOUT_S',.1)
    monkeypatch.setattr(sky,'GOTO_STEP_S',.002)
    monkeypatch.setattr(sky.am,'ra_dec_to_alt_az',lambda *a:(110.,30.))
    class Fake:
        pan_speed=tilt_speed=10
        move=Mock()
        stop=Mock()
        @property
        def latest(self):
            return dict(pan=100.,tilt=30.,t=sky.time.time()+90.)
    h=SimpleNamespace(_events=queue.Queue())
    dev=Fake()
    sky.StarPtzWindow._goto_worker(h,dev,'sim',0,0,25,110,dict(pan_c=0,tilt_c=0,az_c=0,el_c=0),threading.Event())
    assert not h._goto_state['arrived']
    dev.move.assert_not_called()



def test_invalid_channels_are_excluded_from_readouts():
    from spectrum_window import SpectrumWindow as Window
    x = np.array([100.25,100.125,100.,99.875,99.75])
    y = np.array([np.nan,-42.,0.,-55.,np.inf])
    assert Window._nearest_index(x,99.88) == 3
    assert Window._display_metrics(x,y,100e6,1e3) == ('100.125000 MHz  -42.0 dB', '-49.8 dB')
    assert Window._display_metrics(x,np.full(5,np.nan),100e6,1e3) == ('—', '—')


@pytest.mark.parametrize('field,bad', [('t',True),('t',100.01),('t',None),('tilt',360),('pan',-1),('pan',math.nan)])
def test_encoder_validation(field,bad):
    from pointing_model import feedback_issue
    sample = dict(pan=359.99,tilt=60.,t=100.)
    assert feedback_issue(sample,100.) is None
    sample[field] = bad
    assert feedback_issue(sample,100.)


def test_failed_move_preserves_order(tmp_path, monkeypatch):
    q,a,c = scheduled(tmp_path,second=True)
    q.stop()
    ids = [r['id'] for r in q.jobs]
    monkeypatch.setattr(q,'persist',Mock(side_effect=OSError('disk full')))
    with pytest.raises(OSError):
        q.move(ids[0],1)
    assert ids == [r['id'] for r in q.jobs]


def test_queue_preview_is_persistent_and_render_is_incremental(tmp_path, monkeypatch):
    import tkinter as tk
    import theme
    monkeypatch.setenv('RTL_SDR_DATA_DIR',str(tmp_path))
    root = tk.Tk()
    root.withdraw()
    theme.apply(root)
    win = sky.StarPtzWindow(root)
    win.withdraw()
    try:
        win._open_observation_queue()
        q = win._queue_model()
        for name in ('A','B','C'):
            q.add(ObservationJob(name,10,20))
        win._queue_render()
        q.adapter.geometry = Mock(return_value=(110.,30.))
        win._queue_preview()
        previous = win.queue_preview_var.get()
        assert '3 / 3' in previous
        tree = win.queue_tree
        monkeypatch.setattr(tree,'item',Mock(wraps=tree.item))
        win._queue_render()
        tree.item.assert_not_called()
        assert win.queue_preview_var.get() == previous
        selected = q.jobs[1]['id']
        tree.selection_set(selected)
        win._queue_move(-1)
        assert tree.get_children()[0]==selected
        assert '重新预检' in win.queue_preview_var.get()
        assert not win._preview_rows
    finally:
        win._on_close()
        root.destroy()


def test_reversed_waterfall_matches_frequency_axis():
    from plot_waterfall import WaterfallArtist
    def image(data,extent):
        ax = Figure().add_subplot()
        art = WaterfallArtist(ax,data,cmap='inferno',clim=(0,8),extent=extent)
        return art.screen_image(4,2,(0,4),(0,2))
    a = np.arange(8,dtype='float32').reshape(2,4)
    forward = image(a,(0,4,0,2))
    assert forward[...,3].all()
    np.testing.assert_array_equal(forward,image(a[:,::-1],(4,0,0,2)))
