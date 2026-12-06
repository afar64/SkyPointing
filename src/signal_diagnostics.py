"""Small progress markers for the App's IQ and display pipeline."""

import queue
import time


STALL_SECONDS = 3.0
INTEGRATION_QUEUE_LIMIT = 128


def integration_queue_full(window, epoch):
    with window.analysis_lock:
        full = len(window.integration_pending) >= INTEGRATION_QUEUE_LIMIT
        previous_epoch, since = getattr(window, '_diagnostic_integration_wait', (None, None))
        if full and (previous_epoch != epoch or since is None):
            window._diagnostic_integration_wait = (epoch, time.monotonic())
        elif not full and (previous_epoch != epoch or since is not None):
            window._diagnostic_integration_wait = (epoch, None)
    return full


class ProgressQueue(queue.Queue):
    """Count complete IQ blocks where they enter the App queue."""

    def __init__(self, maxsize):
        super().__init__(maxsize=maxsize)
        self.progress = (0, None)

    def _put(self, item):
        super()._put(item)
        self.progress = (self.progress[0] + 1, time.monotonic())


def age_seconds(now, marker):
    return None if marker is None else round(max(0.0, now - marker), 3)


def pipeline_issues(channel):
    """Report observations without guessing which device or thread failed."""
    plugin = channel['ifaverage']
    host = plugin['host'] if plugin else None
    issues = []
    if (channel.get('integration_checkpoint') or {}).get('error'):
        issues.append('app_integration_checkpoint_failed')
    if host and (host.get('checkpoint') or {}).get('error'):
        issues.append('ifaverage_checkpoint_failed')
    if not channel["running"]:
        return issues

    run_age = channel["epoch_age_seconds"]
    capture = channel["capture"]
    iq = channel["iq"]
    fft = channel["fft"]
    render = channel["render"]

    def late(age):
        return (run_age if age is None else age) >= STALL_SECONDS

    iq_recent = iq["age_seconds"] is not None and not late(iq["age_seconds"])
    fft_recent = fft["age_seconds"] is not None and not late(fft["age_seconds"])
    wait_age = (channel.get('integration_queue') or {}).get('producer_wait_seconds')
    backpressure = wait_age is not None and late(wait_age) and late(fft['age_seconds'])
    if backpressure:
        issues.append('integration_queue_backpressure')
    elif capture and capture["kind"] == "udp" and late(iq["age_seconds"]):
        udp_age = capture["age_seconds"]
        if udp_age is not None and not late(udp_age):
            issues.append("udp_iq_assembly_stalled")
        elif late(udp_age):
            issues.append("udp_no_recent_accepted_packets")
    elif late(iq["age_seconds"]):
        issues.append("no_recent_complete_iq")
    if not backpressure and iq_recent and late(fft["age_seconds"]):
        issues.append("fft_not_advancing")
    if (render["visible"] and fft["sequence"] > render["fft_sequence"]
            and late(render["age_seconds"]) and (fft_recent or iq_recent)):
        issues.append("spectrum_render_not_advancing")

    if plugin and plugin["ready"]:
        if plugin["poll_error"] or (host and host["stale"]):
            issues.append("ifaverage_status_unavailable")
        if iq_recent and plugin["ready_age_seconds"] >= STALL_SECONDS:
            submit_age = plugin.get('submit_age_seconds')
            bridge_fed = (not backpressure and 'submit_age_seconds' not in plugin
                          or submit_age is not None and not late(submit_age)
                          or plugin.get('queued_blocks', 0) > 0)
            if late(plugin["ack_age_seconds"]):
                if bridge_fed:
                    issues.append("ifaverage_bridge_not_advancing")
            elif host and not host["stale"] and not plugin["poll_error"]:
                if host["processing_error"]:
                    issues.append("ifaverage_processing_error")
                elif host["processing_expected"] and host["fft_progress_age_seconds"] >= STALL_SECONDS:
                    issues.append("ifaverage_processing_not_advancing")
    return issues
