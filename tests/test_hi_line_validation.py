import json

import numpy as np
import pytest

from hi_line_selftest import make_archive
from hi_line_validation import Settings, evaluate, find_cycles, validate


def test_archive_to_wide_line_and_retune_with_independent_blank(tmp_path):
    main = make_archive(tmp_path, seed=1, include_motion=True)
    repeat = make_archive(tmp_path, seed=2, tuning_mhz=1420.75, seconds_offset=140)
    blank = make_archive(tmp_path, seed=3, line_peak=0, seconds_offset=280)
    report = validate(find_cycles(main)[0], repeat_cycle=find_cycles(repeat)[0], controls=[blank, main])
    assert report.main.exposure_seconds == (20., 40., 20.)
    assert report.main.cleaned and report.main.coverage >= .9
    assert report.main.candidate.frequency_mhz == pytest.approx(1420.485752, abs=.006)
    assert report.main.candidate.width_khz == 60
    assert report.main.candidate.amplitude == pytest.approx(.05, abs=.004)
    assert report.split_agrees and report.repeat_agrees
    assert report.blank_exceedances == 0
    assert report.empirical_tail == .5  # one blank cannot establish a 5% false alarm tail
    assert len(report.incomplete_controls) == 1
    for row in report.injections:
        assert row['trials'] >= 2
    sample = next(row for row in report.injections if row['input_peak_db'] == .15 and row['width_khz'] == 60)
    assert sample['recovered'] >= 2
    assert sample['median_amplitude_fraction'] == pytest.approx(1, abs=.10)
    assert json.loads(json.dumps(report.payload(), allow_nan=False))['format_version'] == 1


def test_reference_structure_blocks_candidate_acceptance(tmp_path):
    main = make_archive(tmp_path, seed=5, reference_line=.04, line_peak=.07)
    report = validate(find_cycles(main)[0])
    assert report.main.candidate is not None
    assert report.main.off_candidate is not None
    assert '检查背景' in report.verdict


def test_reject_after_tuner_change_or_when_used_twice(tmp_path):
    path = make_archive(tmp_path, seed=6, inconsistent=True)
    with pytest.raises(ValueError, match='设置变化'):
        evaluate(find_cycles(path)[0], Settings())
    cycle = find_cycles(make_archive(tmp_path, seed=7))[0]
    with pytest.raises(ValueError, match='重复使用'):
        validate(cycle, repeat_cycle=cycle)


def test_low_exposure_in_line_channels_stays_unavailable(tmp_path):
    path = make_archive(tmp_path, seed=8, dropout=True)
    cycle = find_cycles(path)[0]
    result = evaluate(cycle, Settings())
    assert result.coverage < .8
    assert np.isnan(result.corrected[np.abs(result.frequency_mhz-1420.405752)<.25]).all()
    assert evaluate(cycle, Settings(use_clean_power=False)).coverage >= .9


def test_running_and_partial_archives_cannot_suggest_a_detection(tmp_path):
    path = make_archive(tmp_path, seed=9)
    contents = json.loads(path.read_text(encoding='utf-8'))
    for state in ('recording', 'incomplete'):
        new = tmp_path / f'{state}.json'
        new.write_text(json.dumps(dict(contents, state=state)), encoding='utf-8')
        with pytest.raises(ValueError, match='正常收尾'):
            find_cycles(new)


def test_single_channel_interference_is_not_reported_as_a_broad_line(tmp_path):
    path = make_archive(tmp_path, seed=10, line_peak=.8, narrow_peak=True)
    report = validate(find_cycles(path)[0])
    assert report.main.candidate.peak_bin_fraction > .6
    assert '窄带干扰' in report.verdict
