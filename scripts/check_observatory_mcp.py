"""Run a frozen-App MCP smoke test with synthetic RTL-TCP IQ; never open a mount."""
from argparse import ArgumentParser
import asyncio
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def exercise(app, data, listener):
    port = listener.getsockname()[1]
    stop = threading.Event()
    tuner_commands = []

    def produce_iq():
        rng = np.random.default_rng(125)
        phase = 2 * np.pi * 37 * np.arange(65536) / 4096
        samples = 128 + 32 * np.column_stack((np.cos(phase), np.sin(phase))) + rng.normal(0, 3, (65536, 2))
        payload = samples.astype('uint8').tobytes()
        listener.settimeout(20)
        try:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(2)
                conn.sendall(struct.pack('>4sII', b'RTL0', 5, 29))
                commands = bytearray()
                while len(commands) < 40:
                    piece = conn.recv(40 - len(commands))
                    if not piece:
                        return
                    commands.extend(piece)
                tuner_commands.extend(struct.iter_unpack('>BI', commands))
                while not stop.is_set():
                    conn.sendall(payload)
                    time.sleep(.012)
        except OSError:
            return

    rtl_source = dict(mode='远程 RTL-TCP', remote_host='127.0.0.1', remote_port=str(port),
                      center_hz=1420e6, fs_mhz='2.4', bw_mhz='1.536', gain_db='32', agc=False, rtl_agc=False)
    data.mkdir(parents=True)
    (data / 'source_settings.json').write_text(json.dumps({'slots': [rtl_source, {}]}), encoding='utf-8')
    threading.Thread(target=produce_iq, daemon=True).start()
    process = subprocess.Popen([str(app), '--mcp-control'], cwd=data,
                               env={**os.environ, 'RTL_SDR_DATA_DIR': str(data)},
                               creationflags=subprocess.CREATE_NO_WINDOW)
    script = Path(__file__).with_name('observatory_mcp.py').resolve()
    server = StdioServerParameters(command=sys.executable, args=[str(script), '--data', str(data)])
    try:
        with (data / 'mcp_stderr.log').open('w', encoding='utf-8') as log:
            async with stdio_client(server, errlog=log) as (reader, writer), ClientSession(reader, writer) as client:
                hello = await client.initialize()
                names = {tool.name for tool in (await client.list_tools()).tools}
                assert {'app_status', 'receiver_configure', 'ifaverage_action', 'survey_preview'} <= names
                assert not {'mount_slew', 'survey_start', 'mount_stop'} & names

                async def call(name, *, expect_error=False, **kwargs):
                    response = await client.call_tool(name, kwargs, read_timeout_seconds=13)
                    assert response.is_error == expect_error, (name, response.content)
                    return response.structured_content if not expect_error else response.content

                async def until(name, check, **kwargs):
                    for _ in range(25):
                        response = await client.call_tool(name, kwargs, read_timeout_seconds=13)
                        if not response.is_error and check(response.structured_content):
                            return response.structured_content
                        await asyncio.sleep(.3)
                    raise AssertionError((name, response.content))

                await until('app_status', lambda state: state['control_enabled'])
                await call('receiver_open')
                await call('receiver_configure', expect_error=True, center_hz=-1)
                center = 1420655750
                state = await call('receiver_configure', source='rtl_tcp', center_hz=center,
                                   sample_rate_hz=2.4e6, gain_db=32, agc=False, rtl_agc=False)
                assert state['requested']['center_hz'] == center
                assert (await call('receiver_get'))['requested'] == state['requested']
                await call('receiver_run', running=True)
                status = await until('app_status', lambda s: s['snapshot']['channels'][0]['state'] == 'receiving')
                tuning = status['snapshot']['channels'][0]['applied_tuning']
                assert tuning['center_hz'] == center and (1, center) in tuner_commands, tuner_commands
                await call('receiver_configure', expect_error=True, center_hz=center + 1000)
                await call('ifaverage_open')
                await until('ifaverage_status', lambda s: s['plugin']['processed_ffts'] > 2)
                plugin = (await call('ifaverage_configure', fft_size=4096, intermediate=1,
                                     dynamic_groups=8, dc_removal=True))['plugin']
                assert (plugin['frame_size'], plugin['intermediate'], plugin['dynamic_groups'], plugin['dc_removal']) == (4096, 1, 8, True), plugin
                assert (await call('ifaverage_action', action='unlimited'))['plugin']['unlimited_average']
                await call('ifaverage_action', action='background')
                await until('ifaverage_status', lambda s: s['plugin']['background_recorded'])
                assert not (await call('ifaverage_action', action='pause'))['plugin']['integrating']
                plugin = (await call('ifaverage_action', action='reset'))['plugin']
                assert plugin['background_recorded'] and plugin['unlimited_frame_count'] == 0, plugin
                await call('ifaverage_action', action='resume')
                await until('ifaverage_status', lambda s: s['plugin']['unlimited_frame_count'] > 2)
                plugin = (await call('ifaverage_action', action='stop'))['plugin']
                assert plugin['unlimited_stopped'] and plugin['unlimited_effective_seconds'] > 0
                saved = Path((await call('ifaverage_action', action='save'))['file']).resolve()
                assert saved.is_relative_to(data / 'exports')
                spectrum = json.loads(saved.read_text(encoding='utf-8'))
                assert spectrum, saved
                assert (await call('receiver_run', running=False))['state'] == 'stopped'
                return dict(ok=True, protocol=hello.protocol_version, tools=sorted(names),
                            synthetic_iq=True, tuner_command_verified=True, applied_tuning=tuning,
                            plugin_background_verified=True, exported_spectrum=str(saved),
                            unlimited_frames=plugin['unlimited_frame_count'],
                            effective_seconds=plugin['unlimited_effective_seconds'])
    finally:
        stop.set()
        # Only the isolated test App and its children belong to this process.
        if process.poll() is None:
            subprocess.run(['taskkill.exe', '/PID', str(process.pid), '/T', '/F'],
                           capture_output=True, timeout=10, check=False)
            process.wait(timeout=10)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('data', type=Path, help='New disposable test directory')
    args = parser.parse_args()
    data = args.data.resolve()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        result = asyncio.run(exercise(args.exe.resolve(strict=True), data, listener))
    (data / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))
