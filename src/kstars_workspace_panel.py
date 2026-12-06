"""Non-blocking KStars controls in the existing pointing window."""
import math
from queue import Empty, Queue
from threading import Lock, Thread
import tkinter as tk
from tkinter import ttk

import theme
from app_settings import application_directory
from kstars_workspace import KStarsWorkspace, bundle_root


class KStarsWorkspaceMixin:
    def _build_kstars_toolbar(self, parent):
        self._kstars = KStarsWorkspace(bundle_root(), application_directory())
        if not self._kstars.available:
            return
        self._kstars_closed = False
        self._kstars_busy = False
        self._kstars_queue = Queue()
        self._kstars_lock = Lock()
        bar = ttk.Frame(parent, style='Bar.TFrame', padding=(theme.px(8),theme.px(5)))
        bar.pack(side='top', fill='x')
        self._kstars_open_btn = ttk.Button(bar,text='KStars 全天星图',command=self._kstars_open,style='Accent.TButton')
        self._kstars_open_btn.pack(side='left')
        self._kstars_link_btn = ttk.Button(bar,text='联动云台',command=self._kstars_link)
        self._kstars_link_btn.pack(side='left',padx=(theme.px(5),0))
        ttk.Checkbutton(bar,text='允许天文软件转向',variable=self.mount_allow_var,
                        command=self._mount_allow_changed).pack(side='left',padx=theme.px(7))
        self._kstars_status = tk.StringVar(master=self,value='星图未打开')
        ttk.Label(bar,textvariable=self._kstars_status,style='Muted.TLabel').pack(side='left',fill='x')
        self.after(200,self._kstars_poll)

    def _kstars_site(self):
        try:
            lat,lon,alt=(float(v.get()) for v in (self.lat_var,self.lon_var,self.alt_var))
        except ValueError:
            raise ValueError('请核对站点经纬度和海拔') from None
        if not all(math.isfinite(v) for v in (lat,lon,alt)) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError('请核对站点经纬度和海拔')
        return lat,lon,alt

    def _kstars_open(self):
        try:
            site=self._kstars_site()
        except ValueError as exc:
            self._kstars_status.set(str(exc));return
        self._kstars_task('正在打开星图…','全天星图就绪',self._kstars.open,site)

    def _kstars_link(self):
        if self._kstars_busy:
            return
        if self._kstars.bridge is not None:
            self.mount_allow_var.set(False);self._mount_allow_changed()
            self._kstars_task('正在断开云台…','全天星图 · 云台已断开',self._kstars.disconnect)
            return
        try:
            site=self._kstars_site()
            self._mount_adapter._reading()
            if self._goto_busy() or self._survey is not None or self._jog_mask or self.track_var.get():
                raise RuntimeError('云台正在运动或扫描，暂停后再联动')
            if self._mount_server is None:
                self._mount_toggle()
            if self._mount_server is None:
                return
            self.mount_allow_var.set(False);self._mount_allow_changed()
        except (RuntimeError,ValueError) as exc:
            self._kstars_status.set(str(exc));return
        self._kstars_task('正在读取云台位置…','云台已联动',self._kstars.connect,self._mount_server.port,site)

    def _kstars_task(self, pending, success, action, *args):
        if self._kstars_busy or self._kstars_closed:
            return
        self._kstars_busy=True
        self._kstars_status.set(pending)
        self._kstars_open_btn.state(['disabled']);self._kstars_link_btn.state(['disabled'])
        def work():
            with self._kstars_lock:
                if self._kstars_closed:
                    return
                try:
                    action(*args)
                    self._kstars_queue.put((True,success))
                except Exception as exc:
                    self._kstars_queue.put((False,str(exc)))
        Thread(target=work,name='kstars-workspace').start()

    def _kstars_poll(self):
        if self._kstars_closed:
            return
        try:
            ok,text=self._kstars_queue.get_nowait()
        except Empty:
            pass
        else:
            self._kstars_busy=False
            self._kstars_open_btn.state(['!disabled']);self._kstars_link_btn.state(['!disabled'])
            self._kstars_status.set(text if len(text)<=36 else text[:35]+'…')
            if not ok:
                self._log(text)
        bridge=self._kstars.bridge
        if not self._kstars_busy:
            if bridge is not None and (not self._kstars.running or bridge.peer is None or self._mount_server is None):
                self.mount_allow_var.set(False);self._mount_allow_changed()
                self._kstars_task('正在释放云台…','KStars 云台已断开',self._kstars.disconnect)
            elif bridge is not None:
                state = '允许转向' if self.mount_allow_var.get() else '只读位置'
                self._kstars_status.set(f'云台已联动 · {state}')
            self._kstars_link_btn.configure(text='断开星图云台' if bridge else '联动云台')
        self.after(250,self._kstars_poll)

    def _close_kstars(self):
        if not hasattr(self,'_kstars_lock'):
            return
        self._kstars_closed=True
        def close():
            with self._kstars_lock:
                self._kstars.close()
        Thread(target=close,name='close-kstars-workspace').start()
