"""Chinese Alpaca link controls. All callbacks and mount dispatch stay on Tk."""
import tkinter as tk
from tkinter import ttk,messagebox
from alpaca_server import AlpacaServer,AlpacaError
from telescope_link import TelescopeAppAdapter
import theme


class TelescopeLinkMixin:
    def _build_telescope_controls(self,panel,gap,wrap):
        self._mount_server=None;self._mount_adapter=TelescopeAppAdapter(self)
        self._mount_dispatching=False;self._mount_external_active=False
        box=ttk.LabelFrame(panel,text='天文软件控制 / ASCOM Alpaca',padding=theme.px(6));box.pack(fill=tk.X,pady=gap)
        row=ttk.Frame(box);row.pack(fill=tk.X)
        self.mount_port_var=tk.StringVar(value='11111')
        ttk.Label(row,text='本机端口').pack(side=tk.LEFT)
        ttk.Entry(row,textvariable=self.mount_port_var,width=7).pack(side=tk.LEFT,padx=theme.px(4))
        self.mount_toggle_btn=ttk.Button(row,text='启动接口',command=self._mount_toggle);self.mount_toggle_btn.pack(side=tk.RIGHT)
        self.mount_allow_var=tk.BooleanVar(value=False)
        ttk.Checkbutton(box,text='允许天文软件控制云台',variable=self.mount_allow_var,
            command=self._mount_allow_changed).pack(anchor='w',pady=theme.px(3))
        self.mount_status_var=tk.StringVar(value='未启动；N.I.N.A. 通过 Alpaca 接管指向，App继续接收积分')
        ttk.Label(box,textvariable=self.mount_status_var,style='Muted.TLabel',wraplength=wrap).pack(anchor='w')
        ttk.Label(box,text='N.I.N.A.：刷新望远镜列表，选择ASCOM Alpaca下的 RTL SDR AltAz Mount。\n'
            '设备为AltAz；跟踪沿用当前云台闭环与1°重指向阈值。',
            style='Muted.TLabel',wraplength=wrap).pack(anchor='w',pady=theme.px(3))

    def _mount_toggle(self):
        if self._mount_server is not None:
            self._mount_close();return
        try:
            port=int(self.mount_port_var.get())
            if not 1024<=port<=65535:raise ValueError('请选择1024～65535端口')
            server=AlpacaServer(port=port)
            server.publish(self._mount_adapter.snapshot());server.start()
            self._mount_server=server
            self.mount_allow_var.set(False);self._mount_external_active=False
            self.mount_toggle_btn.configure(text='停止接口')
            self._log(f'Alpaca Telescope 已启动：127.0.0.1:{port}，设备0，J2000')
        except (ValueError,OSError) as exc:
            messagebox.showerror('天文软件联动',str(exc),parent=self)

    def _mount_allow_changed(self):
        server=self._mount_server
        enabled=self.mount_allow_var.get()
        if enabled:
            try:
                if server is None:raise RuntimeError('请先启动Alpaca接口')
                self._mount_adapter._reading()
                if self._goto_busy() or self._survey is not None or self._jog_mask or self.track_var.get():
                    raise RuntimeError('请先停止App转向、跟踪、微调与扫描，再交给天文软件')
            except RuntimeError as exc:
                self.mount_allow_var.set(False);self._log(str(exc));return
        self._mount_external_active=bool(enabled)
        if server is not None:server.configure(allow_motion=enabled)
        if not enabled:self._mount_adapter.abort_owned()
        self._log('云台控制已交给天文软件' if enabled else '已撤销外部控制，未执行目标不会补发')

    def _mount_emergency_revoke(self):
        self._mount_external_active=False
        if getattr(self,'mount_allow_var',None) is not None:self.mount_allow_var.set(False)
        server=getattr(self,'_mount_server',None)
        if server is not None:server.configure(allow_motion=False)

    def _mount_close(self):
        self._mount_emergency_revoke()
        adapter=getattr(self,'_mount_adapter',None)
        if adapter is not None:adapter.abort_owned()
        server=getattr(self,'_mount_server',None)
        if server is not None:server.stop()
        self._mount_server=None
        button=getattr(self,'mount_toggle_btn',None)
        if button is not None and button.winfo_exists():button.configure(text='启动接口')
        if getattr(self,'mount_status_var',None) is not None:self.mount_status_var.set('Alpaca接口已停止')

    def _mount_tick(self):
        server=getattr(self,'_mount_server',None)
        if server is None:return
        adapter=self._mount_adapter
        state=adapter.snapshot();server.publish(state)
        if not state['connected'] and self._mount_external_active:
            self._mount_emergency_revoke();adapter.abort_owned()
            self._log('云台反馈失效，外部控制已撤销；恢复后需手动重新允许')
        for _ in range(4):
            command=server.take_command()
            if command is None:break
            if not server.command_valid(command):continue
            try:
                self._mount_dispatching=True
                member=command['member'];params=command['parameters']
                if member=='tracking':adapter.set_tracking(params['tracking'])
                elif member=='slewtocoordinatesasync':
                    adapter.goto((params['rightascension']*15.)%360.,params['declination'],track=True)
                elif member=='abortslew':adapter.abort_owned()
                else:raise AlpacaError(0x400,'未实现的云台动作')
                server.publish(adapter.snapshot());server.complete(command)
            except Exception as exc:
                server.complete(command,error=exc);self._log('外部指令被拒绝：'+str(exc))
            finally:self._mount_dispatching=False
        status=server.status()
        self.mount_status_var.set(f"127.0.0.1:{server.port} · {'客户端已连接' if status['connected'] else '等待连接'} · "
            f"{'允许控制' if status['allow_motion'] else '只读'}\n{status['message']}")

    def _mount_tracking_tick(self):
        if not getattr(self,'_mount_external_active',False):self._track_tick();return
        adapter=self._mount_adapter
        if self._selected is not adapter.owned_selection:return
        try:
            self._mount_dispatching=True;self._track_tick()
        finally:self._mount_dispatching=False
