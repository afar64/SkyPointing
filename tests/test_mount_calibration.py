import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_diagnostics import AiDiagnostics
from observatory_control import dispatch
from star_ptz_window import StarPtzWindow, calibration_reference, sanitize_cfg
from survey_script import SurveyInbox


@pytest.fixture
def sky(tmp_path, monkeypatch):
    monkeypatch.setattr('astro_math.ra_dec_to_alt_az', lambda *args: (75.5, 53.1))
    cfg = dict(lat=25.3183, lon=110.4089, pan_c=149.14, tilt_c=45.25,
               az_c=350.785, el_c=69.609, az_sign=1, el_sign=1,
               hardware_limits_only=True, calibration_samples=[], pointing_model=None)
    path = tmp_path / 'star_ptz.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    window = SimpleNamespace(_cfg=cfg, _cfg_path=path, _goto_busy=lambda: False,
                             _survey=None, track_var=Mock(), _log=Mock(),
                             _refresh_calibration_summary=Mock(),
                             ptz=SimpleNamespace(connected=True,
                                 latest=dict(pan=182.91, tilt=25.72, t=time.time()),
                                 move=Mock(), stop=Mock()))
    window.track_var.get.return_value = False
    window._save_cfg = lambda: StarPtzWindow._save_cfg(window)
    window._apply_calibration = lambda *args, **kw: StarPtzWindow._apply_calibration(window, *args, **kw)
    return window


def invoke(sky, **params):
    return dispatch(None, sky, 'mount_calibrate_star', params)


def preview(sky):
    return invoke(sky, target='Elnath')


def confirm(sky, candidate):
    return invoke(sky, target='Elnath', confirmation_id=candidate['confirmation_id'],
                  optical_alignment_confirmed=True)


def test_preview_and_confirm_update_live_and_saved_anchor_without_moving(sky):
    old = sky._cfg_path.read_bytes()
    candidate = preview(sky)
    assert candidate['state'] == 'preview'
    assert sky._cfg_path.read_bytes() == old
    with pytest.raises(ValueError):
        invoke(sky, target='Elnath', confirmation_id=candidate['confirmation_id'])
    saved = confirm(sky, candidate)
    assert saved['state'] == 'saved'
    assert Path(saved['backup_path']).read_bytes() == old
    persisted = json.loads(sky._cfg_path.read_text(encoding='utf-8'))
    assert persisted == sky._cfg
    assert (persisted['pan_c'], persisted['tilt_c'], persisted['az_c'], persisted['el_c']) == (182.91, 25.72, 75.5, 53.1)
    reference = calibration_reference(sanitize_cfg(persisted, {}))
    assert reference['target'] == saved['target'] and reference['utc'] == saved['utc']
    assert calibration_reference(sanitize_cfg({**persisted, 'az_c': 76.0}, {})) is None
    assert persisted['hardware_limits_only'] is True
    sky.ptz.move.assert_not_called()
    sky.ptz.stop.assert_not_called()
    with pytest.raises(ValueError, match='预览'):
        confirm(sky, candidate)


@pytest.mark.parametrize('changed', ['pose', 'tracking', 'stale', 'session', 'site', 'expired'])
def test_confirm_rejects_changed_or_unreliable_context(sky, changed):
    before = sky._cfg_path.read_bytes()
    candidate = preview(sky)
    if changed == 'pose':
        sky.ptz.latest['pan'] += .4
    elif changed == 'tracking':
        sky.track_var.get.return_value = True
    elif changed == 'stale':
        sky.ptz.latest['t'] -= 5
    elif changed == 'session':
        sky.ptz = SimpleNamespace(connected=True, latest=dict(sky.ptz.latest))
    elif changed == 'site':
        sky._cfg['lon'] += .1
    else:
        sky._mcp_calibration_preview['deadline'] = time.monotonic() - 1.
    with pytest.raises((RuntimeError, ValueError)):
        confirm(sky, candidate)
    assert sky._cfg_path.read_bytes() == before


def test_failed_save_keeps_original_live_anchor(sky):
    old = dict(sky._cfg)
    before = sky._cfg_path.read_bytes()
    candidate = preview(sky)
    sky._save_cfg = lambda: False
    with pytest.raises(OSError, match='保存'):
        confirm(sky, candidate)
    assert sky._cfg == old and sky._cfg_path.read_bytes() == before


def test_stdio_calibration_updates_app_through_its_command_inbox(sky, tmp_path):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    diagnostics = AiDiagnostics(tmp_path)
    inbox = SurveyInbox(tmp_path, diagnostics.status(), lambda action, params: dispatch(None, sky, action, params))
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'observatory_mcp.py'
    args = [str(script), '--data', str(tmp_path)]

    async def pump():
        while True:
            sky.ptz.latest['t'] = time.time()
            diagnostics.publish({'survey_control': inbox.path.name})
            inbox.poll()
            await asyncio.sleep(.04)

    async def exercise():
        default = StdioServerParameters(command=sys.executable, args=args)
        async with stdio_client(default) as streams, ClientSession(*streams) as client:
            await client.initialize()
            assert 'mount_calibrate_star' not in {tool.name for tool in (await client.list_tools()).tools}

        server = StdioServerParameters(command=sys.executable, args=[*args, '--allow-calibration'])
        task = asyncio.create_task(pump())
        try:
            async with stdio_client(server) as streams, ClientSession(*streams) as client:
                await client.initialize()
                tools = {tool.name for tool in (await client.list_tools()).tools}
                assert 'mount_calibrate_star' in tools and 'mount_slew' not in tools
                result = await client.call_tool('mount_calibrate_star', {'target': '五车五'}, read_timeout_seconds=10)
                assert not result.is_error, result.content
                assert result.structured_content['state'] == 'preview'
                saved = await client.call_tool('mount_calibrate_star', {
                    'target': 'Elnath', 'confirmation_id': result.structured_content['confirmation_id'],
                    'optical_alignment_confirmed': True,
                }, read_timeout_seconds=10)
                assert not saved.is_error, saved.content
                assert saved.structured_content['state'] == 'saved'
                assert json.loads(sky._cfg_path.read_text(encoding='utf-8'))['pan_c'] == 182.91
                sky.ptz.move.assert_not_called()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        inbox.close()
        diagnostics.close()
