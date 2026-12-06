"""Bounded background writer for cumulative spectra (one file per run)."""

import json
import os
import queue
import threading
import time
from datetime import datetime, timezone

import numpy as np


CHECKPOINT_INTERVAL_SECONDS = 60.0


class CheckpointWriter:
    def __init__(self, directory):
        self.directory = directory
        self._pending = queue.Queue(maxsize=4)
        self._closing = threading.Event()
        self._worker = None
        self.status = {'path': None, 'saved_utc': None, 'frame_count': None, 'error': None}

    def submit(self, run_id, snapshot):
        try:
            self._pending.put_nowait((self.directory / f'app_{run_id}.json', snapshot))
        except queue.Full:
            self.fail('Checkpoint writer queue is full')
            return False
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, name='app-integration-checkpoints', daemon=True)
            self._worker.start()
        return True

    def fail(self, error):
        self.status = {**self.status, 'error': str(error)[:512]}

    def _run(self):
        while not self._closing.is_set() or not self._pending.empty():
            try:
                path, snapshot = self._pending.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.tmp')
                snapshot['saved_utc'] = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                with temporary.open('w', encoding='utf-8') as stream:
                    json.dump(snapshot, stream, allow_nan=False, separators=(',', ':'),
                              default=_encode_array)
                    stream.flush()
                    os.fsync(stream.fileno())
                _replace_checkpoint(temporary, path)
                self.status = {'path': str(path), 'saved_utc': snapshot['saved_utc'],
                               'frame_count': snapshot['frame_count'], 'error': None}
            except (OSError, ValueError, TypeError) as exc:
                self.fail(f'{type(exc).__name__}: {exc}')

    def close(self):
        self._closing.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)


def _replace_checkpoint(temporary, path):
    # Windows can briefly deny replacement while a reader has the old file open.
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if attempt == 4 or getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(.08)


def _encode_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Invalid checkpoint value: {type(value).__name__}')
