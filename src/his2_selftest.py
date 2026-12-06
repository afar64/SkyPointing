"""HIS2 handshake -> App DSP -> actual IF Average DLL; explicit real-board opt-in."""
import json,os,socket,struct,threading,time,traceback
from pathlib import Path
from collections import deque


def require(condition,message):
    if not condition:raise AssertionError(message)


def run(result_path):
    destination=Path(result_path);runtime=destination.parent/('his2_validation_'+str(time.time_ns()))
    runtime.mkdir(parents=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    real_board=os.environ.get('RTL_SDR_HIS2_REAL_BOARD')
    expected_rate=float(os.environ.get('RTL_SDR_HIS2_EXPECTED_RATE','2500000'))
    filtered=os.environ.get('RTL_SDR_HIS2_FILTERED')=='1'
    unlimited=os.environ.get('RTL_SDR_IFAVERAGE_UNLIMITED')=='1'
    switch_test=os.environ.get('RTL_SDR_IFAVERAGE_SWITCH_TEST')=='1'
    report=dict(ok=False,synthetic=not bool(real_board),device_test='real_board' if real_board else 'not_run',
        network_settings_changed=False,firmware_written=False,ptz_moved=False,plugin_unlimited_requested=unlimited)
    root=window=bridge=server=None;stop=threading.Event();thread=None
    try:
        import tkinter as tk
        import numpy as np
        import theme
        theme.configure_matplotlib()
        from app_settings import SOURCE_MODE_AD9361
        from ad9361_receiver import HIS2_HEADER,HIS2_PER_PACKET
        from ifaverage_plugin import IFAveragePlugin
        from spectrum_window import SpectrumWindow
        endpoint=(real_board,1234) if real_board else None
        if not real_board:
            server=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);server.bind(('127.0.0.1',0));server.settimeout(.05)
            endpoint=server.getsockname()
            def simulate():
                peer=None;nonce=0;block_id=0;angle=2*np.pi*37*np.arange(8192)/8192
                amplitude=4801 if filtered else 300
                words=np.column_stack((np.rint(amplitude*np.sin(angle)),np.rint(amplitude*np.cos(angle)))).astype('<i2')
                while not stop.is_set():
                    try:
                        hello,peer=server.recvfrom(1024);nonce=int.from_bytes(hello[4:8],'little')
                    except socket.timeout:pass
                    except OSError:return
                    if peer is None:continue
                    for start in range(0,8192,HIS2_PER_PACKET):
                        count=min(HIS2_PER_PACKET,8192-start)
                        packet=HIS2_HEADER.pack(b'HIS2',2,72,2 if filtered else 3,19,block_id,start,count,8192,
                            int(expected_rate),1420655750,1420405751,block_id*1000,60000,16 if filtered else 12,start//HIS2_PER_PACKET,2000000,nonce)
                        try:server.sendto(packet+words[start:start+count].tobytes(),peer)
                        except OSError:return
                    block_id+=1
            thread=threading.Thread(target=simulate,daemon=True);thread.start()
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('0.0.0.0',0));port=probe.getsockname()[1]
        root=tk.Tk();root.withdraw();theme.apply(root)
        window=SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_AD9361,ad9361_protocol='HIS2',
            ad9361_board_host=endpoint[0],ad9361_board_port=endpoint[1],ad9361_port=port,
            fs_mhz='40',bw_mhz='5',center_hz=1400e6,gain_db='20',agc=False,
            integration_method='累计平均／手动停止'))
        window.withdraw();window.open_integration_window();window.integration_window.withdraw()
        settings=runtime/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
        (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 10\nAverage 32\n',encoding='utf-8')
        bridge=IFAveragePlugin(hidden=True);window.ifaverage_plugin=bridge;bridge.start()
        deadline=time.monotonic()+15.
        while bridge.ready is None and bridge.alive and time.monotonic()<deadline:root.update();time.sleep(.01)
        require(bridge.ready is not None,bridge.status_text)
        if unlimited:bridge.request('average',action='unlimited')
        window.start_receiver();require(window.running,'App UDP listener failed')
        started=time.monotonic();switches=[];restored=False
        duration=max(7.,min(600.,float(os.environ.get('RTL_SDR_IFAVERAGE_TEST_SECONDS','50' if switch_test else '7'))))
        next_health=0.
        while time.monotonic()-started<duration:
            root.update();time.sleep(.005)
            require(not window.analysis_error,window.analysis_error)
            require(not bridge.failed,bridge.status_text)
            if switch_test and time.monotonic()-started>=next_health:
                health=bridge.request('status');source_health=window.receiver.telemetry()
                (runtime/'live_health.json').write_text(json.dumps(dict(wall_seconds=time.monotonic()-started,
                    plugin=health,source=source_health),ensure_ascii=False,indent=2),encoding='utf-8')
                next_health=time.monotonic()-started+10.
            if switch_test and len(switches)<60 and time.monotonic()-started>1.+len(switches)*.5:
                index=len(switches)
                bridge.request('average',action='unlimited' if index%2 else 'sliding')
                state=bridge.request('configure',fft_size=(2048,4096,8192)[index%3],
                    dynamic_groups=8119,intermediate=1,dc_removal=bool(index%2))
                require(not state['processing_error'],state['processing_error'])
                require(state['unlimited_average'] or state['dynamic_groups']*state['frame_size']*8<=128*1024*1024,
                    'UI history budget violated')
                switches.append(dict(index=index,fft_size=state['frame_size'],unlimited=state['unlimited_average'],
                    dc_removal=state['dc_removal'],processed_ffts=state['processed_ffts']))
                if index in (10,30,50):
                    window.stop_receiver();window.start_receiver()
                    require(window.running,'App source restart failed')
            if switch_test and len(switches)==60 and not restored:
                bridge.request('configure',fft_size=8192,dc_removal=True)
                bridge.request('average',action='unlimited' if unlimited else 'sliding')
                bridge.request('average',action='reset');restored=True
        if switch_test:
            require(len(switches)==60 and restored,'Switch test incomplete')
            report['switch_stress']=dict(ui_configuration_rounds=60,app_receiver_restarts=3,
                requested_wall_seconds=duration,switches=switches)
        # Freeze the input before draining the independent plugin queue.
        window.receiver.stop()
        window._stop_analysis_worker()
        deadline=time.monotonic()+1.
        while (bridge.sent_blocks+bridge.dropped_blocks<bridge._submit_progress[0]
               and time.monotonic()<deadline):time.sleep(.01)
        # Drain scientific frames before freezing the receiver configuration.
        for _ in range(20):
            window._update_integration()
            if not window.integration_pending:break
        snapshot=bridge.request('status',spectrum=True)
        if unlimited:
            stopped=bridge.request('average',action='stop')
            snapshot=bridge.request('status',spectrum=True)
            require(stopped['unlimited_stopped'],'real DLL unlimited stop not latched')
            require(stopped['unlimited_frame_count']>10,'real DLL unlimited count missing')
            require(abs(stopped['unlimited_effective_seconds']-stopped['unlimited_frame_count']*8192/expected_rate)<1e-9,
                'real DLL unlimited effective exposure')
            path=runtime/'real_plugin_unlimited.json';bridge.request('average',action='save',path=str(path))
            time.sleep(.2);frozen=bridge.request('status',spectrum=True)
            require(frozen['amplitude']==snapshot['amplitude'],'manual stop did not freeze actual DLL spectrum')
            require(frozen['unlimited_frame_count']==snapshot['unlimited_frame_count'],'stopped count changed')
            report['unlimited_manual_stop_verified']=True
            report['unlimited_export']=str(path)
        source=window.receiver.telemetry()
        require(source['complete_blocks']>10,'HIS2 complete data missing')
        require(snapshot['processed_ffts']>10,'real plugin did not process data')
        require(window.sample_rate_hz==expected_rate,'actual rate was not applied')
        require(window.center_hz==1420655750.,'actual LO was not applied')
        require(snapshot['sample_rate_hz']==expected_rate,'actual rate not forwarded to original plugin')
        require(snapshot['center_hz']==1420655750.,'actual LO not forwarded to original plugin')
        require(window.integration.frame_count>0,'App integration empty')
        require(abs(window.integration.elapsed_seconds-window.integration.frame_count*8192/expected_rate)<1e-9,'effective time used wrong Fs')
        amplitude=np.asarray(snapshot['amplitude'])
        require(np.isfinite(amplitude).all() and amplitude.max()>0,'real plugin spectrum empty')
        if not real_board:require(int(amplitude.argmax())==4096+37,'incorrect plugin frequency bin')
        export=window._integration_export_payload();export['synthetic']=not bool(real_board)
        (runtime/'integration.json').write_text(json.dumps(export,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        np.savez_compressed(runtime/'plugin_spectrum.npz',amplitude=amplitude,
            frequency_hz=window.center_hz+np.fft.fftshift(np.fft.fftfreq(8192,1/window.sample_rate_hz)),synthetic=not bool(real_board))
        report.update(source=source,app_fft_frames=window.analysis_frames,integration_frames=window.integration.frame_count,
            integration_effective_seconds=window.integration.elapsed_seconds,
            plugin={k:v for k,v in snapshot.items() if k!='amplitude'},bridge_dropped_blocks=bridge.dropped_blocks,
            bridge_acked_blocks=bridge.sent_blocks,bridge_submitted_blocks=bridge._submit_progress[0],
            plugin_sha256=bridge.ready['sha256'],frequency_axis_spacing_hz=expected_rate/8192.,ok=True)
        window.stop_receiver()
    except Exception:report['error']=traceback.format_exc()
    finally:
        if window is not None:window._on_close()
        if root is not None:root.destroy()
        stop.set()
        if server is not None:server.close()
        if thread is not None:thread.join(timeout=1.)
        report['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['ok'] else 1
