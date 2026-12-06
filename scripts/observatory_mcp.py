"""Local stdio MCP server for a running SkyPointing App."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import sys
from threading import Lock
from typing import Annotated, Any, Literal

from anyio import to_thread
from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from survey_script import live_instance, rpc
from ifaverage_postprocess import Loads, Observation, process as process_spectrum

Slot = Annotated[int, Field(ge=0, le=1, description='App channel: 0 or 1')]
Hz = Annotated[float, Field(ge=10_000, le=61_440_000, allow_inf_nan=False)]
Center = Annotated[float, Field(ge=1_000_000, le=6_000_000_000, allow_inf_nan=False)]
Gain = Annotated[int, Field(ge=-130, le=120)]
Target = Annotated[str, Field(min_length=1, max_length=100)]
Count = Annotated[int, Field(ge=1, le=8)]
Seconds = Annotated[float, Field(ge=1, le=120, allow_inf_nan=False)]
PulseSpeed = Annotated[int, Field(ge=1, le=16)]
PulseMilliseconds = Annotated[int, Field(ge=100, le=350)]
Mode = Literal['bright', 'constellation', 'hi']
Source = Literal['rtl_usb', 'rtl_tcp', 'rsp1', 'ad9361', 'rsa306b']
FFTSize = Literal[64, 128, 256, 512, 1024, 2048, 4096, 8192]
Intermediate = Literal[1, 10, 100, 1000, 10000]
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
Result = dict[str, Any]


def make_server(data: Path, pid: int | None, *, allow_motion: bool = False,
                allow_calibration: bool = False) -> MCPServer:
    postprocess_lock = Lock()
    server = MCPServer('sky-pointing', instructions=(
        'Read app_status first. Receiver changes are saved and require an idle channel. '
        'Check applied_tuning and incoming FFTs after starting. IF Average is the real plugin; '
        'use matched receiver settings and an intentionally selected reference for background. '
        'Preview any motion, and use motion tools only with operator authorization. '
        'Save mount calibration only after the operator confirms optical centering at the previewed pose. '
        'ifaverage_process works offline on saved linear PSD and writes a separate report. '
        'A successful start is a request, not evidence of received IQ or optical alignment.'
    ))

    def call(action, **options):
        _, inbox = live_instance(data, pid, require_control=True)
        result = rpc(inbox, action, **{k: v for k, v in options.items() if v is not None})
        if not result.get('ok'):
            raise RuntimeError(result.get('error', 'App rejected the command'))
        return result

    async def command(name, **options):
        return await to_thread.run_sync(partial(call, name, **options))

    @server.tool(annotations=READ)
    async def app_status() -> Result:
        """Read live App, receiver, IF Average bridge and mount feedback. No hardware commands."""
        status, inbox = await to_thread.run_sync(partial(live_instance, data, pid))
        return {**status, 'control_enabled': inbox is not None, 'motion_tools_enabled': allow_motion,
                'calibration_tool_enabled': allow_calibration}

    @server.tool(annotations=WRITE)
    async def receiver_open(slot: Slot = 0) -> Result:
        """Open an App receiver channel and return its configured settings. Does not start receiving."""
        return await command('open_channel', slot=slot)

    @server.tool(annotations=READ)
    async def receiver_get(slot: Slot = 0) -> Result:
        """Read receiver settings and applied tuning separately. Channel must be open."""
        return await command('receiver_settings', slot=slot)

    @server.tool(annotations=WRITE)
    async def receiver_configure(slot: Slot = 0, source: Source | None = None,
                                 center_hz: Center | None = None, sample_rate_hz: Hz | None = None,
                                 bandwidth_hz: Hz | None = None, gain_db: Gain | None = None,
                                 agc: bool | None = None, rtl_agc: bool | None = None) -> Result:
        """Change saved settings on an idle channel. Frequencies are Hz. Gain is backend-specific (RSP1 reduction, RSA reference dBm). Hardware limits and actual values are checked after start; existing endpoints are managed in the App."""
        if all(x is None for x in (source, center_hz, sample_rate_hz, bandwidth_hz, gain_db, agc, rtl_agc)):
            raise ValueError('Supply at least one receiver setting, or use receiver_get')
        return await command('receiver_settings', slot=slot, source=source, center_hz=center_hz,
                             sample_rate_hz=sample_rate_hz, bandwidth_hz=bandwidth_hz, gain_db=gain_db,
                             agc=agc, rtl_agc=rtl_agc)

    @server.tool(annotations=WRITE)
    async def receiver_run(running: bool, slot: Slot = 0) -> Result:
        """Start or stop the selected receiver. Check app_status for actual data after start."""
        return await command('receiver', slot=slot, running=running)

    @server.tool(annotations=WRITE)
    async def ifaverage_open(slot: Slot = 0) -> Result:
        """Launch the existing IF Average plugin. Wait for readiness before configuring it."""
        return await command('ifaverage', slot=slot, command='open')

    @server.tool(annotations=READ)
    async def ifaverage_status(slot: Slot = 0) -> Result:
        """Read actual plugin settings, background flags, input gaps, and effective integration seconds."""
        return await command('ifaverage', slot=slot, command='status')

    @server.tool(annotations=WRITE)
    async def ifaverage_configure(slot: Slot = 0, fft_size: FFTSize | None = None,
                                  intermediate: Intermediate | None = None,
                                  dynamic_groups: Annotated[int, Field(ge=1, le=10000)] | None = None,
                                  dc_removal: bool | None = None) -> Result:
        """Configure the real plugin. A parameter change may reset integration; read applied dynamic_groups (sliding history is memory capped)."""
        return await command('ifaverage', slot=slot, command='configure', fft_size=fft_size,
                             intermediate=intermediate, dynamic_groups=dynamic_groups, dc_removal=dc_removal)

    @server.tool(annotations=WRITE)
    async def ifaverage_action(action: Literal['unlimited', 'sliding', 'pause', 'resume', 'stop',
                                               'reset', 'save', 'background'], slot: Slot = 0) -> Result:
        """Control plugin averaging. Unlimited mode integrates until stopped; save returns a JSON spectrum path. Background starts capture on the current reference; verify background_recorded later. Reset discards the current average."""
        return await command('ifaverage', slot=slot, command='average', operation=action)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
    async def ifaverage_process(spectrum_path: str, observation: Observation | None = None,
                                loads: Loads | None = None, off_path: str | None = None,
                                lab_path: str | None = None, hi4pi_directory: str | None = None,
                                frequency_correction_hz: float = 0., calibration_note: str | None = None) -> Result:
        """Offline IF Average analysis: linear PSD, hot/cold calibration, optional target minus OFF,
        radio LSRK, and nearest-direction LAB/HI4PI comparison. LSRK requires actual ICRS pointing,
        a timezone-qualified observation midpoint and station coordinates. Frequency correction means
        true minus recorded Hz. Relative paths are based on --data; outputs are new files under exports."""
        def run():
            with postprocess_lock:
                return process_spectrum(data, spectrum_path, observation=observation, loads=loads,
                                        off_path=off_path, lab_path=lab_path, hi4pi_directory=hi4pi_directory,
                                        frequency_correction_hz=frequency_correction_hz, calibration_note=calibration_note)
        return await to_thread.run_sync(run)

    @server.tool(annotations=READ)
    async def survey_preview(mode: Mode = 'bright', target: Target | None = None,
                             count: Count = 1, duration_seconds: Seconds = 10) -> Result:
        """Compute safe targets using the calibrated App sky chart and current time. Does not connect or move the mount."""
        return await command('preview', mode=mode, target=target, count=count, duration=duration_seconds)

    @server.tool(annotations=READ)
    async def survey_status() -> Result:
        """Read automatic observation progress, result paths, or failure reason."""
        return await command('status')

    if allow_calibration:
        @server.tool(annotations=WRITE)
        async def mount_calibrate_star(
            target: Target,
            confirmation_id: Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')] | None = None,
            optical_alignment_confirmed: bool = False,
        ) -> Result:
            """Preview a single-point star calibration without moving. After the operator confirms the star is centered in the finder, repeat with the returned confirmation_id and optical_alignment_confirmed=true within 60 seconds. The App backs up its profile before saving."""
            return await command('mount_calibrate_star', target=target, confirmation_id=confirmation_id,
                                 optical_alignment_confirmed=optical_alignment_confirmed)

    if allow_motion:
        @server.tool(annotations=WRITE)
        async def mount_slew_encoder(pan_deg: Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False)],
                                     tilt_deg: Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False)],
                                     preview: bool = True, precise: bool = False) -> Result:
            """Preview or slew to raw encoder angles. Precise mode requires 0.25° per axis. Match app_status goto_result against the returned command_id."""
            return await command('mount_slew_encoder', pan_deg=pan_deg, tilt_deg=tilt_deg,
                                 preview=preview, precise=precise)

        @server.tool(annotations=WRITE)
        async def mount_connect() -> Result:
            """Open the App's configured local mount port. Does not slew or start a receiver."""
            return await command('mount_connect')

        @server.tool(annotations=WRITE)
        async def mount_pulse(axis: Literal['pan', 'tilt'], direction: Literal['increase', 'decrease'],
                              speed: PulseSpeed, duration_ms: PulseMilliseconds = 250) -> Result:
            """Move one encoder axis briefly; the App stops locally and returns stable before/after feedback. Requires operator observation."""
            return await command('mount_pulse', axis=axis, direction=direction, speed=speed, duration_ms=duration_ms)

        @server.tool(annotations=WRITE)
        async def mount_slew(target: Target, mode: Literal['bright', 'constellation'] = 'bright',
                             pulse_speed_floor: tuple[PulseSpeed, PulseSpeed] | None = None) -> Result:
            """Slew to a catalog star or constellation center. Requires an idle calibrated mount and recent feedback. app_status reports encoder arrival within 2 degrees per axis, without optical validation."""
            return await command('mount_slew', mode=mode, target=target, pulse_speed_floor=pulse_speed_floor)

        @server.tool(annotations=WRITE)
        async def survey_prepare(slot: Slot = 0) -> Result:
            """Prepare an active receiver, IF Average, and the configured local mount connection for a survey. Does not slew."""
            return await command('prepare', slot=slot)

        @server.tool(annotations=WRITE)
        async def survey_start(mode: Mode = 'hi', target: Target | None = None,
                               count: Count = 1, duration_seconds: Seconds = 10) -> Result:
            """Physically run a bounded survey: slew, settle, acquire through IF Average, and save each spectrum. Requires survey_prepare and operator authorization."""
            return await command('start', mode=mode, target=target, count=count, duration=duration_seconds)

        @server.tool(annotations=WRITE)
        async def mount_stop() -> Result:
            """Request immediate priority stop and cancel queued commands. Check feedback for motion state."""
            return await command('mount_stop')

    return server


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='App data directory')
    parser.add_argument('--pid', type=int, help='Select a specific App process')
    parser.add_argument('--allow-motion', action='store_true', help='Expose physical mount and survey commands')
    parser.add_argument('--allow-calibration', action='store_true', help='Expose the single-star mount calibration command')
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error('--data must be an existing App data directory')
    make_server(args.data.resolve(), args.pid, allow_motion=args.allow_motion,
                allow_calibration=args.allow_calibration).run('stdio')


if __name__ == '__main__':
    main()
