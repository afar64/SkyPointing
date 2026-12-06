"""Alpaca through real Tk controls and original PTZ closed loop, simulated axes.

No serial/ADB objects are created. Interactive mode permits an unmodified NINA
to control these explicitly simulated axes while request/feedback evidence is
written locally. It must never be described as a physical pointing test.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import threading
import time
import traceback
import urllib.parse
import urllib.request


class SimulatedPTZ:
    def __init__(self):
        self.connected=True;self.pan_speed=self.tilt_speed=32
        self._pan=180.;self._tilt=45.;self._at=time.monotonic();self._mask=0
        self._lock=threading.RLock();self.freeze=False;self.moves=0;self.stops=0
    @property
    def latest(self):
        import ptz_driver as p
        with self._lock:
            now=time.monotonic();dt=min(.2,now-self._at);self._at=now
            self._pan+=((bool(self._mask&p.CMD_RIGHT))-(bool(self._mask&p.CMD_LEFT)))*dt*2
            self._tilt+=((bool(self._mask&p.CMD_UP))-(bool(self._mask&p.CMD_DOWN)))*dt*2
            return dict(pan=self._pan,tilt=self._tilt,t=time.time()-(5 if self.freeze else 0))
    def move(self,mask):
        with self._lock:self.latest;self._mask=mask;self.moves+=1
    def stop(self):
        with self._lock:self.latest;self._mask=0;self.stops+=1
    def close(self):self.stop();self.connected=False


def run(result_path):
    out=Path(result_path);out.parent.mkdir(parents=True,exist_ok=True)
    runtime=out.parent/('alpaca_runtime_'+str(time.time_ns()));runtime.mkdir()
    os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    interactive=os.environ.get('RTL_SDR_ALPACA_INTERACTIVE')=='1'
    if interactive:
        import faulthandler
        trace_file=(out.parent/'interactive_thread_trace.log').open('w',encoding='utf-8')
        faulthandler.dump_traceback_later(8,repeat=True,file=trace_file)
    report=dict(ok=False,synthetic=True,physical_ptz_moved=False,serial_objects_created=0,interactive=interactive)
    root=sky=None;pool=ThreadPoolExecutor(max_workers=2)
    try:
        import tkinter as tk
        import theme,astro_math as am
        from star_ptz_window import StarPtzWindow
        from telescope_coordinates import date_to_j2000
        theme.configure_matplotlib();root=tk.Tk();root.withdraw();theme.apply(root)
        sky=StarPtzWindow(root);sky.withdraw()
        sky.title('SIMULATED ONLY / NINA Alpaca 验证 / 不连接真实云台')
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,az_sign=1,el_sign=1,
            pan_drive_sign=1,tilt_drive_sign=1,tilt_min=.3,tilt_max=73.5,pan_block_low=.5,pan_block_high=303.3)
        sky._pan_limits={'low':.5,'high':303.3};sky.ptz=SimulatedPTZ()
        sky.mount_port_var.set('11111' if interactive else '11112');sky._mount_toggle()
        if sky._mount_server is None:raise RuntimeError('Alpaca server did not start')
        server=sky._mount_server
        sky.mount_allow_var.set(True);sky._mount_allow_changed()
        if not server.status()['allow_motion']:
            raise RuntimeError('App controls did not grant external motion: '+str(sky._mount_adapter.snapshot())+
                ' local='+str((sky._goto_busy(),sky._survey,sky._jog_mask,sky.track_var.get()))+
                ' logs='+sky.log_var.get())
        def pump():root.update();sky._mount_tick();time.sleep(.01)
        def request(member,method='GET',**fields):
            values=urllib.parse.urlencode(dict(ClientID=715,ClientTransactionID=1,**fields))
            req=urllib.request.Request(f'http://127.0.0.1:{server.port}/api/v1/telescope/0/'+member+
                ('?'+values if method=='GET' else ''),data=values.encode() if method=='PUT' else None,
                headers={'Content-Type':'application/x-www-form-urlencoded'},method=method)
            with urllib.request.urlopen(req,timeout=4) as response:return json.load(response)
        def call(member,method='GET',**fields):
            future=pool.submit(request,member,method,**fields)
            deadline=time.monotonic()+5
            while not future.done() and time.monotonic()<deadline:pump()
            result=future.result(timeout=1)
            if result['ErrorNumber']:raise RuntimeError(str(result))
            return result.get('Value')
        if interactive:
            # Keep the full sky renderer hidden during client protocol stress.
            # Its real controls/refresh/closed loop remain active on the Tk thread.
            status_window=tk.Toplevel(root);status_window.title('SIMULATED Alpaca / 无真实云台')
            status_label=tk.Label(status_window,text='模拟云台：N.I.N.A. → App → 原闭环\n未创建串口，未连接真实设备',padx=20,pady=15)
            status_label.pack()
            status_window.protocol('WM_DELETE_WINDOW',root.quit)
            limit=float(os.environ.get('RTL_SDR_ALPACA_TEST_SECONDS','1200'))
            start=time.monotonic();last_save=0
            def interactive_tick():
                nonlocal last_save
                if time.monotonic()-start>=limit or (out.parent/'finish_nina_test.flag').exists():
                    root.quit();return
                sky._mount_tick()
                if time.monotonic()-last_save>1:
                    last_save=time.monotonic()
                    live=dict(synthetic=True,physical_ptz_moved=False,serial_objects_created=0,
                        mount=sky._mount_adapter.snapshot(),server=server.status(),requests=server.request_log,
                        simulated_moves=sky.ptz.moves,closed_loop_result=sky._goto_state,
                        config_path=str(runtime/'star_ptz.json'))
                    (out.parent/'nina_live_evidence.json').write_text(json.dumps(live,ensure_ascii=False,indent=2),encoding='utf-8')
                    status_label.configure(text=f"SIMULATED ONLY / 无真实设备\n请求{server.status()['received']}，模拟驱动{sky.ptz.moves}次\n{server.status()['message']}")
                root.after(50,interactive_tick)
            root.after(20,interactive_tick)
            root.mainloop()
            report.update(ok=True,client_requests=server.request_log,simulated_moves=sky.ptz.moves,
                closed_loop_result=sky._goto_state,actual_pointing=sky._mount_adapter.snapshot())
        else:
            # This entry point also runs under the frozen executable's -O.
            def require(condition, message):
                if not condition:raise RuntimeError(message)
            call('connected','PUT',Connected='True')
            require(call('alignmentmode')==0 and call('equatorialsystem')==2, 'Wrong Alpaca coordinate frame')
            call('tracking','PUT',Tracking='True')
            at=datetime.now(timezone.utc);jd=am.julian_day(at)
            ra,dec=am.alt_az_to_ra_dec(183.,46.,sky._site_lat(),am.lst_deg(jd,sky._site_lon()))
            ra,dec=date_to_j2000(ra,dec,at)
            call('slewtocoordinatesasync','PUT',RightAscension=ra/15.,Declination=dec)
            require(sky._goto_busy(), 'No active closed-loop slew')
            deadline=time.monotonic()+12
            while sky._goto_busy() and time.monotonic()<deadline:pump()
            require(not sky._goto_busy() and sky._goto_state and sky._goto_state['arrived'], str(sky._goto_state))
            require(sky.ptz.moves>0 and abs(sky.ptz.latest['pan']-183.)<1.1, 'Wrong simulated position')
            require(call('rightascension')!=ra/15., 'Expected actual feedback instead of echoed target')
            call('abortslew','PUT')
            require(not sky.track_var.get() and server.status()['allow_motion'], 'External abort did not stop tracking')
            sky._stop_all()
            require(not server.status()['allow_motion'], 'Local Stop did not revoke external control')
            sky.mount_allow_var.set(True);sky._mount_allow_changed()
            sky.ptz.freeze=True;pump()
            require(not server.status()['allow_motion'] and not sky.track_var.get(), 'Stale feedback did not revoke control')
            report.update(ok=True,simulated_moves=sky.ptz.moves,closed_loop_result=sky._goto_state,
                endpoint_count=len(server.request_log),async_slew_and_abort_verified=True,
                local_stop_revokes_control=True,stale_feedback_revokes_control=True,
                existing_closed_loop_used=True)
    except Exception:report['error']=traceback.format_exc()
    finally:
        if interactive:
            faulthandler.cancel_dump_traceback_later();trace_file.close()
        if sky is not None:
            try:sky._on_close()
            except Exception:pass
        if root is not None:
            try:root.destroy()
            except Exception:pass
        pool.shutdown(wait=True)
        report['runtime_directory']=str(runtime)
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['ok'] else 1
