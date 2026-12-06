import json
import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from integration_panel import IntegrationPanelMixin
from spectrum_window import SpectrumWindow
from spectral_archive import SpectralArchive


def _frame(freq, db, seconds=.1, *, mask=None, begin=None, end=None, frame_id=None):
    return dict(
        frequency_mhz=np.asarray(freq, dtype=np.float64),
        power_db=np.asarray(db, dtype=np.float32),
        frame_seconds=seconds,
        rfi_valid_mask=None if mask is None else np.asarray(mask, dtype=bool),
        receive_begin_monotonic=begin,
        receive_end_monotonic=end,
        discontinuity=False,
        split_on_discontinuity=True,
        analysis_frame_id=frame_id,
        context={'analysis_epoch': 1, 'receiver_config': {'center_frequency_hz': 1420e6}},
        label='Target ON',
    )


def test_archive_writes_raw_linear_means_and_rfi_exposure_separately(tmp_path):
    archive = SpectralArchive(tmp_path, 1.0, {'receiver_config': {'source_mode': 'RTL'}})
    freq = np.array([1420.0, 1420.1, 1420.2])
    for _ in range(5):
        assert archive.add_frame(**_frame(freq, [0, 20, 0], mask=[True, False, True]))
        assert archive.add_frame(**_frame(freq, [10, 30, 10], mask=[True, True, True]))
    archive.stop(wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'stopped'
    assert len(manifest['segments']) == 1
    segment_path = archive.session_path / manifest['segments'][0]['file']
    with np.load(segment_path, allow_pickle=False) as stored:
        assert float(stored['mean_power_linear'][0]) == pytest.approx(5.5)
        assert float(stored['mean_power_linear'][1]) == pytest.approx(550.0)
        assert stored['rfi_flagged_frame_count'].tolist() == [0, 5, 0]
        np.testing.assert_allclose(stored['rfi_flagged_exposure_seconds'], [0, .5, 0])
        np.testing.assert_allclose(stored['finite_raw_exposure_seconds'], [1, 1, 1])
        np.testing.assert_allclose(stored['unflagged_power_sum_linear_seconds'], [5.5, 500, 5.5])
        np.testing.assert_allclose(stored['unflagged_exposure_seconds'], [1, .5, 1])
        meta = json.loads(str(stored['metadata_json']))
    assert meta['complete'] is True
    assert meta['spectrum_statistic'] == 'exposure_weighted_mean_of_raw_linear_periodograms'


def test_label_or_frequency_change_closes_a_segment_with_partial_reason(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    first = _frame([10, 11], [0, 0])
    assert archive.add_frame(**first)
    second = _frame([10, 11], [0, 0])
    second['label'] = 'Reference OFF'
    assert archive.add_frame(**second)
    third = _frame([20, 21], [0, 0])
    third['label'] = 'Reference OFF'
    assert archive.add_frame(**third)
    archive.stop(wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert [item['boundary_reason'] for item in manifest['segments']] == [
        'label_changed', 'configuration_changed', 'manual_stop']
    assert [item['label'] for item in manifest['segments']] == [
        'Target ON', 'Reference OFF', 'Reference OFF']
    assert all(not item['complete'] for item in manifest['segments'])


def test_pointing_drift_is_measured_from_segment_start_and_loss_of_fix_splits(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    for az in (359.8, 359.97, .15, None):
        frame = _frame([1, 2], [0, 0])
        frame['context']['pointing'] = None if az is None else {'az_deg': az, 'el_deg': 0}
        assert archive.add_frame(**frame)
    archive.stop('receiver_stopped', wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert [(s['boundary_reason'], s['frame_count']) for s in manifest['segments']] == [
        ('pointing_changed', 2), ('pointing_changed', 1), ('receiver_stopped', 1)]


def test_manifest_failure_keeps_first_npz_and_reaches_terminal_state(tmp_path, monkeypatch):
    archive = SpectralArchive(tmp_path, 1, {})
    write = archive._write_manifest
    failed = threading.Event()
    submitted = threading.Event()

    def fail_first_segment_commit():
        if archive._manifest['segments'] and not failed.is_set():
            assert submitted.wait(3)
            failed.set()
            raise OSError('injected segment manifest write failure')
        write()

    monkeypatch.setattr(archive, '_write_manifest', fail_first_segment_commit)
    try:
        assert archive.add_frame(**_frame([1, 2], [0, 0], 1, frame_id=1))
        assert archive.add_frame(**_frame([1, 2], [10, 10], 1, frame_id=2))
    finally:
        submitted.set()
        archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == archive.status['state'] == 'incomplete'
    assert 'injected segment manifest' in manifest['error']
    assert [s['file'] for s in manifest['segments']] == ['segment_000001.npz']
    with np.load(archive.session_path / manifest['segments'][0]['file'], allow_pickle=False) as stored:
        np.testing.assert_allclose(stored['mean_power_linear'], [1, 1])


def test_transient_manifest_sharing_failure_retries_before_publication(tmp_path, monkeypatch):
    import spectral_archive

    archive = SpectralArchive(tmp_path, 1, {})
    original = spectral_archive.os.replace
    blocked = []

    def replace(source, dest):
        if dest == archive.manifest_path and len(blocked) < 2:
            assert archive.manifest_snapshot()['segments'] == []
            blocked.append(dest)
            error = PermissionError('simulated Windows file temporarily held open')
            error.winerror = 5
            raise error
        original(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(spectral_archive.os, 'replace', replace)
        assert archive.add_frame(**_frame([1, 2], [0, 0], 1, frame_id=1))
        archive.stop(wait=True)

    assert len(blocked) == 2
    assert archive.status['state'] == 'stopped'
    assert len(archive.manifest_snapshot()['segments']) == 1
    assert archive.manifest_snapshot() == json.loads(archive.manifest_path.read_text(encoding='utf-8'))


def test_final_manifest_failure_reaches_terminal_state(tmp_path, monkeypatch):
    archive = SpectralArchive(tmp_path, 10, {})
    write = archive._write_manifest

    def fail_final_write():
        if archive._manifest['finished_utc']:
            raise OSError('injected final manifest write failure')
        write()

    monkeypatch.setattr(archive, '_write_manifest', fail_final_write)
    assert archive.add_frame(**_frame([1, 2], [0, 0]))
    archive.stop(wait=True)
    assert archive.status['state'] == 'incomplete'
    assert 'injected final manifest' in archive.status['error']
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] != 'stopped'


def test_queue_overflow_marks_session_incomplete(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {}, queue_frames=1)
    entered, release = threading.Event(), threading.Event()
    consume = archive._consume

    def slow_consume(item):
        entered.set()
        release.wait(2)
        consume(item)

    archive._consume = slow_consume
    freq = [1.0, 2.0]
    assert archive.add_frame(**_frame(freq, [0, 0]))
    assert entered.wait(1)
    assert archive.add_frame(**_frame(freq, [0, 0]))
    assert not archive.add_frame(**_frame(freq, [0, 0]))
    release.set()
    archive.stop(wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'incomplete'
    assert 'queue full' in manifest['error']


def test_explicit_integrity_warning_is_preserved_in_manifest(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    assert archive.add_frame(**_frame([1, 2], [0, 0]))
    archive.mark_incomplete('2 receiver blocks remained queued at stop')
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'incomplete'
    assert manifest['error'] == '2 receiver blocks remained queued at stop'
    assert manifest['segments'][0]['boundary_reason'] == 'incomplete_session'


def test_missing_app_fft_frames_marks_session_incomplete_and_splits_data(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {'analysis_frame_serial': 10})
    assert archive.add_frame(**_frame([1, 2], [0, 0], frame_id=11))
    assert archive.add_frame(**_frame([1, 2], [0, 0], frame_id=13))
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'incomplete'
    assert 'missing 1 analysis FFT frame' in manifest['error']
    assert [item['boundary_reason'] for item in manifest['segments']] == [
        'missing_analysis_frames', 'incomplete_session']
    assert manifest['segments'][0]['missing_analysis_frame_count'] == 1


def test_continuous_stream_gap_splits_segments_but_burst_blocks_are_marked(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    assert archive.add_frame(**_frame([10, 11], [0, 0]))
    gap = _frame([10, 11], [0, 0])
    gap.update(discontinuity=True, receive_begin_monotonic=10.0, receive_end_monotonic=10.1)
    assert archive.add_frame(**gap)
    burst = _frame([10, 11], [0, 0])
    burst.update(discontinuity=True, split_on_discontinuity=False)
    assert archive.add_frame(**burst)
    archive.stop(wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert [item['boundary_reason'] for item in manifest['segments']] == [
        'input_discontinuity', 'manual_stop']
    with np.load(archive.session_path / manifest['segments'][1]['file'], allow_pickle=False) as stored:
        meta = json.loads(str(stored['metadata_json']))
    assert meta['discontinuity_frame_count'] == 2


def test_pointing_separation_uses_spherical_distance_near_zenith(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    first = _frame([10, 11], [0, 0])
    first['context']['pointing'] = {'az_deg': 0, 'el_deg': 89.9}
    assert archive.add_frame(**first)
    second = _frame([10, 11], [0, 0])
    second['context']['pointing'] = {'az_deg': 180, 'el_deg': 89.9}
    assert archive.add_frame(**second)
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert len(manifest['segments']) == 1


def test_pointing_move_splits_spectra_from_different_sky_directions(tmp_path):
    archive = SpectralArchive(tmp_path, 10, {})
    first = _frame([10, 11], [0, 0])
    first['context']['pointing'] = {'az_deg': 359.9, 'el_deg': 35.0, 'target': 'A'}
    assert archive.add_frame(**first)
    second = _frame([10, 11], [0, 0])
    second['context']['pointing'] = {'az_deg': 0.3, 'el_deg': 35.0, 'target': 'A'}
    assert archive.add_frame(**second)
    archive.stop(wait=True)

    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert [item['boundary_reason'] for item in manifest['segments']] == [
        'pointing_changed', 'manual_stop']


class ArchiveHost(IntegrationPanelMixin):
    """Test the real publication and archive actions without creating Tk widgets."""

    def __init__(self):
        self.spectral_archive = None
        self.receiver = SimpleNamespace(initialized=True)
        self.analysis_error = ''
        self.running = True
        self.analysis_epoch = 1
        self.analysis_lock = threading.Lock()
        self.integration_pending = deque()
        self.analysis_frames = self.analysis_samples = 0
        self.spectral_archive_interval_var = SimpleNamespace(get=lambda: '10')
        self.label = 'Target ON'
        self.spectral_archive_label_var = SimpleNamespace(get=lambda: self.label)
        self.gain = 40
        self.diagnostics = {'invalid_sample_blocks': 0, 'reset_events': 0}
        self.frequency = np.array([1420.0, 1420.1])

    def _background_config(self):
        return {'gain_reduction_db': self.gain}

    def _pointing_snapshot(self):
        return None

    def _source_diagnostics_snapshot(self):
        return self.diagnostics.copy()

    def capture(self):
        return self._spectral_archive_capture(self.analysis_epoch, 2, 20, 1420e6, (True, 20, 12))

    def publish(self, capture, *, raw=None, burst=False, frequency=None):
        with self.analysis_lock:
            SpectrumWindow._publish_scientific_fft(
                self, self.frequency if frequency is None else frequency, np.array([0., 0.]),
                2, 20, None, None, self.analysis_epoch,
                raw, np.array([True, False]) if raw is not None else None, burst, capture, burst=burst)


def test_published_spectra_keep_start_label_and_configuration_boundaries(tmp_path, monkeypatch):
    import integration_panel

    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    host = ArchiveHost()
    old_capture = host.capture()

    def write_initial_manifest_with_live_fft(*args, **kwargs):
        host.publish(old_capture)
        return SpectralArchive(*args, **kwargs)

    monkeypatch.setattr(integration_panel, 'SpectralArchive', write_initial_manifest_with_live_fft)
    host.toggle_spectral_archive()
    capture = host.capture()
    host.label = 'Reference OFF'
    host._spectral_archive_label_changed()
    host.publish(capture, raw=np.array([0., 20.]))
    host.publish(host.capture())
    host.gain = 20
    host.analysis_epoch += 1
    host._refresh_spectral_archive_context(configuration=True)
    host.publish(host.capture())
    capture = host.capture()
    host.toggle_spectral_archive()
    host.publish(capture)  # FFT completed after stop.

    archive = host.spectral_archive
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'stopped'
    segments = manifest['segments']
    assert [(s['label'], s['boundary_reason'], s['first_analysis_frame_id']) for s in segments] == [
        ('Target ON', 'label_changed', 2),
        ('Reference OFF', 'configuration_changed', 3),
        ('Reference OFF', 'manual_stop', 4),
    ]
    assert sum(s['frame_count'] for s in segments) == 3
    with np.load(archive.session_path / segments[0]['file'], allow_pickle=False) as stored:
        np.testing.assert_allclose(stored['mean_power_linear'], [1, 100])
        np.testing.assert_allclose(stored['unflagged_exposure_seconds'], [.1, 0])
    with np.load(archive.session_path / segments[2]['file'], allow_pickle=False) as stored:
        context = json.loads(str(stored['metadata_json']))['first_context']
    assert context['analysis_epoch'] == 2
    assert context['receiver_config']['gain_reduction_db'] == 20


def test_source_stop_drains_burst_spectra_after_receiver_is_released(tmp_path, monkeypatch):
    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    host = ArchiveHost()
    host.toggle_spectral_archive()
    archive = host.spectral_archive
    consume = archive._consume
    release = threading.Event()

    def held_writer(item):
        assert release.wait(5)
        consume(item)

    monkeypatch.setattr(archive, '_consume', held_writer)
    try:
        for _ in range(30):
            host.publish(host.capture(), burst=True)
        host._request_spectral_archive_stop('receiver_stopped')
        host.receiver = None
        host.integration_pending.clear()
    finally:
        release.set()
        archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'stopped'
    assert [(s['frame_count'], s['boundary_reason']) for s in manifest['segments']] == [(30, 'receiver_stopped')]


@pytest.mark.parametrize('counter', ['reset_events', 'invalid_sample_blocks'])
def test_source_loss_counter_makes_archive_incomplete(tmp_path, monkeypatch, counter):
    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    host = ArchiveHost()
    host.toggle_spectral_archive()
    host.publish(host.capture())
    host.diagnostics[counter] += 1
    host._request_spectral_archive_stop('receiver_stopped')
    archive = host.spectral_archive
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'incomplete'
    assert f'{counter} increased by 1' in manifest['error']


def test_invalid_final_fft_prevents_clean_stop(tmp_path, monkeypatch):
    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    host = ArchiveHost()
    host.toggle_spectral_archive()
    host.publish(host.capture())
    host.publish(host.capture(), frequency=np.array([1420.0, np.nan]))
    host._request_spectral_archive_stop('receiver_stopped')
    archive = host.spectral_archive
    archive.stop(wait=True)
    manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
    assert manifest['state'] == 'incomplete'
    assert manifest['segments'][0]['frame_count'] == 1


def test_gui_archive_starts_with_live_fft_and_survives_accumulator_reset(tmp_path, monkeypatch):
    import time
    import tkinter as tk

    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    root = tk.Tk()
    root.withdraw()
    win = SpectrumWindow(root)
    win.withdraw()
    receiver = SimpleNamespace(initialized=True, last_error='', burst_iq=False, stop=lambda: None)
    try:
        win.analysis_nfft = 512
        win.receiver = receiver
        win.running = True
        win.open_integration_window()
        win.integration_window.withdraw()
        win.toggle_spectral_archive()
        win._start_analysis_worker()
        iq = np.full(512, 128, dtype=np.int16)

        def wait_for_frames(total):
            deadline = time.monotonic() + 3
            while win.analysis_frames < total and time.monotonic() < deadline:
                time.sleep(.005)
            assert win.analysis_frames == total

        win.iq_queue.put((iq, iq))
        wait_for_frames(1)
        win._update_loop()
        assert win.integration.frame_count == 1
        assert not win.integration_update_error
        win.iq_queue.put((iq, iq))
        wait_for_frames(2)
        win.start_integration()  # Clears only the display consumer's backlog.
        win.iq_queue.put((iq, iq))
        wait_for_frames(3)
        win.toggle_spectral_archive()
        archive = win.spectral_archive
        archive.stop(wait=True)
        manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
        assert manifest['state'] == 'stopped'
        assert [s['frame_count'] for s in manifest['segments']] == [3]

        win.toggle_spectral_archive()
        broken = win.spectral_archive
        win.iq_queue.put((iq, iq))
        wait_for_frames(4)
        receiver.initialized = False
        receiver.last_error = 'simulated receiver disconnected'
        win._update_loop()
        broken.stop(wait=True)
        manifest = json.loads(broken.manifest_path.read_text(encoding='utf-8'))
        assert not win.running
        assert manifest['state'] == 'incomplete'
        assert manifest['stop_reason'] == 'receiver_error'
        assert receiver.last_error in manifest['error']
    finally:
        win._on_close()
        root.destroy()
