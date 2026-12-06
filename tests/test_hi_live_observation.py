import json

import numpy as np
import pytest

from hi_line_selftest import make_archive
from hi_line_validation import find_cycles, live_preview, validate


def test_live_preview_changes_from_single_off_to_time_interpolated_off(tmp_path):
    path = make_archive(tmp_path, seed=20, include_motion=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    segments = manifest["segments"]
    last_target = max(i for i, segment in enumerate(segments) if segment["label"] == "Target ON")
    path.write_text(json.dumps(dict(manifest, state="recording", segments=segments[:last_target + 1])), encoding="utf-8")
    interim = live_preview(path)
    assert interim.simulated
    assert interim.effective_seconds == (20., 40., 0.)
    assert interim.off_difference is None
    assert interim.target_difference is not None
    with pytest.raises(ValueError, match="正常收尾"):
        find_cycles(path)

    path.write_text(json.dumps(manifest), encoding="utf-8")
    final = live_preview(path)
    reference = validate(find_cycles(path)[0]).main
    assert final.effective_seconds == (20., 40., 20.)
    assert np.nanmedian(interim.target_difference - final.target_difference) > .001
    np.testing.assert_allclose(final.target_difference, reference.target_ratio - 1, equal_nan=True)
    np.testing.assert_allclose(final.off_difference, reference.off_ratio - 1, equal_nan=True)


def test_retune_evidence_requires_different_if_coordinates(tmp_path):
    main = find_cycles(make_archive(tmp_path, seed=31))[0]
    repeat = find_cycles(make_archive(tmp_path, seed=32, seconds_offset=250))[0]
    same = validate(main, repeat_cycle=repeat)
    assert same.repeat_agrees and same.retune_status == "same_tuning"
    changed = find_cycles(make_archive(tmp_path, seed=33, seconds_offset=500, tuning_mhz=1420.75))[0]
    different = validate(main, repeat_cycle=changed)
    assert different.repeat_agrees and different.retune_status == "agrees"
    assert different.payload()["retune"]["delta_hz"] == 700000.
