"""Exercise the external JSON contract and the App's real analysis pipeline."""

from http.client import HTTPConnection
from itertools import count
import json
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

import ai_diagnostics
import ifaverage_plugin
from app_settings import SOURCE_MODE_AD9361
from rtl_realtime_gui import MultiSourceApp
from signal_diagnostics import STALL_SECONDS, pipeline_issues
from test_ad9361_receiver import packets


def read(url, method="GET", headers=None):
    address = urlsplit(url)
    client = HTTPConnection(address.hostname, address.port, timeout=1.5)
    try:
        client.request(method, address.path, headers=headers or {})
        with client.getresponse() as response:
            return response.status, json.loads(response.read())
    finally:
        client.close()


def test_local_read_only_service_stays_available_with_a_stale_ui_snapshot(tmp_path, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 10.0)
    monkeypatch.setattr(ai_diagnostics, "time", clock)
    service = ai_diagnostics.AiDiagnostics(tmp_path)
    try:
        assert read(service.status_url)[1]["snapshot"] is None
        service.publish({"channels": [{"slot": 0, "state": "receiving"}]})
        locator = json.loads(service.locator.read_text(encoding="utf-8"))
        code, status = read(locator["status_url"])
        assert code == 200 and status["schema_version"] == 1
        assert locator["session_id"] == status["session_id"] and not status["stale"]

        for n in range(ai_diagnostics.EVENT_LIMIT + 2):
            service.record("test", "sample", str(n))
        code, event_feed = read(locator["events_url"])
        assert code == 200 and len(event_feed["events"]) == ai_diagnostics.EVENT_LIMIT
        assert event_feed["events"][0]["message"] == "2"
        assert read(service.status_url, "POST")[0] == 405
        assert read(service.status_url, headers={"Host": "invalid.example"})[0] == 403
        assert read(service.status_url, headers={"Origin": "http://invalid.example"})[0] == 403

        clock.monotonic = lambda: 15.0
        _, delayed = read(service.status_url)
        assert delayed["stale"] and delayed["age_seconds"] == 5.0
        assert delayed["sequence"] == status["sequence"] and delayed["snapshot"] == status["snapshot"]
    finally:
        service.close()
    assert not service.locator.exists()
    with pytest.raises(OSError):
        read(service.status_url)


def test_history_is_bounded_and_retains_previous_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_diagnostics, 'HISTORY_LIMIT', 3)
    with monkeypatch.context() as context:
        context.setattr(ai_diagnostics, 'POLL_MS', 30000)
        first = ai_diagnostics.AiDiagnostics(tmp_path)
        try:
            session = first.status()['session_id']
            for number in range(5):
                first.record('test', 'transition', str(number))
        finally:
            first.close()
    second = ai_diagnostics.AiDiagnostics(tmp_path)
    try:
        code, history = read(second.history_url)
        assert code == 200 and len(history['events']) == history['limit'] == 3
        assert history['session_id'] != session
        assert [e['message'] for e in history['events'][:2]] == ['3', '4']
        assert all(e['session_id'] == session for e in history['events'])
        assert read(second.events_url)[1]['events'] == []
        assert read(second.history_url, 'POST')[0] == 405
    finally:
        second.close()


@pytest.mark.parametrize('integrating', [True, False])
def test_fresh_ack_can_coexist_with_stalled_plugin_processing(monkeypatch, integrating):
    bridge = ifaverage_plugin.IFAveragePlugin(executable='unused')
    elapsed = [0.0]
    bridge._thread = SimpleNamespace(is_alive=lambda: elapsed[0] <= STALL_SECONDS)
    bridge._stop = SimpleNamespace(is_set=lambda: False, wait=lambda delay: elapsed.__setitem__(0, elapsed[0] + delay))
    bridge.ready = {'port': 1}
    bridge._ready_at = 100.0
    monkeypatch.setattr(ifaverage_plugin, 'time', SimpleNamespace(monotonic=lambda: 100.0 + elapsed[0]))

    def status_only(command):
        assert command == 'status'
        return dict(ok=True, processed_ffts=2, processed_samples=16384, integrating=integrating)

    monkeypatch.setattr(bridge, 'request', status_only)
    bridge._poll_host()
    bridge._thread = SimpleNamespace(is_alive=lambda: True)
    now = 100.0 + elapsed[0]
    bridge.last_ack_monotonic = now - 0.1
    observed = bridge.diagnostics_progress(now)
    assert observed['ack_age_seconds'] == 0.1
    assert observed['host']['processed_ffts'] == 2 and not observed['host']['stale']
    progress = dict(running=True, epoch_age_seconds=60, capture=None, iq={'age_seconds': 0.1},
                    fft={'sequence': 10, 'age_seconds': 0.1}, render={'visible': False}, ifaverage=observed)
    assert pipeline_issues(progress) == (['ifaverage_processing_not_advancing'] if integrating else [])


def test_observatory_reports_waiting_receiving_integration_and_signal_loss(tmp_path, monkeypatch):
    monkeypatch.setenv("RTL_SDR_DATA_DIR", str(tmp_path))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    root = MultiSourceApp(observatory=True)
    service = root.diagnostics
    next_block = count(50)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def wait_for_state(state):
        deadline = time.monotonic() + 6.0
        while True:
            root.update()
            status = read(service.status_url)[1]
            assert status["capture_error"] is None
            channel = status["snapshot"]["channels"][0]
            if channel["state"] == state:
                assert not status["stale"]
                return channel
            if time.monotonic() >= deadline:
                pytest.fail(f"Expected {state}, saw {channel}")
            time.sleep(0.025)

    def stream_until(condition, *, complete=True, update_ui=True, interval=0.07):
        deadline = time.monotonic() + 8
        status = None
        while time.monotonic() < deadline:
            for packet in packets(next(next_block))[:None if complete else 1]:
                sender.sendto(packet, ('127.0.0.1', port))
            if update_ui:
                root.update()
            status = read(service.status_url)[1]
            channels = status['pipeline']['channels']
            if channels and condition(status, channels[0]):
                return status, channels[0]
            time.sleep(interval)
        pytest.fail(f'No expected diagnosis: {status}')

    try:
        wait_for_state("window_closed")
        sky = root.observatory
        assert not read(service.status_url)[1]["snapshot"]["pointing"]["connected"]
        sky._log("test pointing event")
        root.slots[0] = {"mode": SOURCE_MODE_AD9361, "ad9361_protocol": "HIS1",
                         "ad9361_bind_host": "127.0.0.1", "ad9361_port": str(port),
                         "integration_method": "IF Average", "if_intermediate_frames": "2",
                         "if_dynamic_groups": "2"}
        sky.spectrum_btn.invoke()
        source = root.windows[0]
        wait_for_state("stopped")
        source.start_receiver()
        waiting = wait_for_state("waiting_for_fft")
        assert waiting["capture"]["protocol"] == "HIS1"
        assert waiting["last_fft_input_age_seconds"] is None
        assert waiting["integration"]["state"] == "not_started"
        source.open_integration_window()
        source.integration_window.withdraw()

        for block_id in range(1, 7):
            for packet in packets(block_id):
                sender.sendto(packet, ("127.0.0.1", port))
            time.sleep(.01)
        live = wait_for_state("receiving")
        assert live["fft_frames"] > 0 and live["integration"]["frames"] > 0
        assert live["integration"]["state"] == "accumulating"
        assert live["integration"]["exposure_seconds"] > 0
        average = live['integration']
        assert average['engine'] == 'app' and average['mode'] == 'sliding'
        assert average['wall_seconds'] > average['cumulative_effective_seconds']
        assert average['cumulative_effective_seconds'] == average['exposure_seconds']
        assert average['window_frames'] == 4 and 0 < average['window_seconds'] < average['exposure_seconds']

        missing = wait_for_state("no_recent_fft")
        assert missing["running"] and missing["integration"]["frames"] == live["integration"]["frames"]
        assert missing["last_fft_input_age_seconds"] >= 2.0
        assert missing["integration"]["state"] == "waiting_for_data"
        _, assembling = stream_until(lambda _s, c: 'udp_iq_assembly_stalled' in c['issues'], complete=False)
        assert assembling['capture']['received_packets'] > 0 and assembling['iq']['complete_blocks'] == 6

        _, recovered = stream_until(lambda _s, c: c['render']['visible'] and c['iq']['complete_blocks'] > 6
                                    and c['render']['fft_sequence'] > 0 and not c['issues'])
        def frozen_ui_with_live_fft(status, channel):
            return (status['stale'] and not status['pipeline']['stale']
                    and 'spectrum_render_not_advancing' in channel['issues']
                    and any(event['code'] == 'ui_snapshot_stale'
                            for event in read(service.history_url)[1]['events']))

        frozen, processing = stream_until(frozen_ui_with_live_fft, update_ui=False)
        assert frozen['capture_error'] is None
        assert processing['fft']['sequence'] > recovered['fft']['sequence']
        assert 'fft_not_advancing' not in processing['issues']
        assert processing['render']['fft_sequence'] < processing['fft']['sequence']
        _, blocked = stream_until(lambda _s, c: 'integration_queue_backpressure' in c['issues'],
                                  update_ui=False, interval=.012)
        assert blocked['integration_queue']['pending_frames'] == blocked['integration_queue']['capacity_frames'] == 128
        assert blocked['iq']['age_seconds'] < STALL_SECONDS and 'fft_not_advancing' not in blocked['issues']
        _, drained = stream_until(lambda _s, c: c['integration_queue']['consumed_frames']
                                  > blocked['integration_queue']['consumed_frames']
                                  and 'integration_queue_backpressure' not in c['issues'])
        assert drained['fft']['sequence'] > blocked['fft']['sequence']
        fault_session = frozen['session_id']
        source._on_close()
        wait_for_state("window_closed")
        events = read(service.events_url)[1]["events"]
        assert any(event["code"] == "no_recent_fft" and event["slot"] == 0 for event in events)
        assert any(event["message"] == "test pointing event" for event in events)
    finally:
        sender.close()
        root._close_observatory()
        root.update()
    assert not service.locator.exists()

    restarted = ai_diagnostics.AiDiagnostics(tmp_path)
    try:
        archive = read(restarted.history_url)[1]['events']
        issues = {e['code']: e for e in archive if e['session_id'] == fault_session}
        assert issues['udp_iq_assembly_stalled']['evidence']['capture']['received_packets'] > 0
        assert issues['spectrum_render_not_advancing']['evidence']['fft']['sequence'] > 0
        assert issues['integration_queue_backpressure']['evidence']['integration_queue']['producer_wait_seconds'] >= STALL_SECONDS
        assert 'ui_snapshot_stale' in issues
    finally:
        restarted.close()
