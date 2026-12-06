"""Run the native KStars viewer and its telescope link on the local machine."""
import ctypes
from ctypes import wintypes
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess as sp
import sys
from threading import Thread
import time

from kstars_indi import APP_NAME, LocalIndiBridge


def bundle_root():
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class KStarsWorkspace:
    def __init__(self, root, data_dir):
        self.bin = Path(root) / 'KStars' / 'bin'
        self.survey = Path(root) / 'DSS2_Color'
        self.data_dir = Path(data_dir)
        self.bus = self.viewer = self.bridge = self.env = None

    @property
    def running(self):
        return self.viewer is not None and self.viewer.poll() is None

    @property
    def available(self):
        return all(p.is_file() for p in (self.bin/'kstars.exe', self.bin/'dbus-send.exe',
                                        self.bin/'dbus-daemon.exe', self.survey/'Norder3'/'Allsky.jpg'))

    def _spawn(self, args, **kwargs):
        # Do not inject PyInstaller's private DLLs into the separate Qt runtime.
        set_dir = getattr(ctypes.windll.kernel32, 'SetDllDirectoryW')
        set_dir.argtypes = [wintypes.LPCWSTR]
        saved = getattr(sys, '_MEIPASS', None)
        if saved:
            set_dir(None)
        try:
            return sp.Popen(args, cwd=self.bin, **kwargs)
        finally:
            if saved:
                set_dir(saved)

    def _dbus(self, method, *args, indi=False, require_true=False, timeout=4):
        obj = '/KStars/INDI' if indi else '/KStars'
        interface = 'org.kde.kstars.INDI' if indi else 'org.kde.kstars'
        with self._spawn([str(self.bin/'dbus-send.exe'), '--session', '--print-reply',
                          f'--reply-timeout={int(timeout * 1000)}', '--dest=org.kde.kstars',
                          obj, f'{interface}.{method}', *args], env=self.env, stdout=sp.PIPE,
                         stderr=sp.PIPE, creationflags=sp.CREATE_NO_WINDOW) as proc:
            try:
                out, err = proc.communicate(timeout=timeout+.8)
            except sp.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f'KStars 未响应：{method}') from None
        reply = '\n'.join(out.decode('utf-8', 'replace').splitlines()[1:]).strip()
        if proc.returncode or (require_true and reply != 'boolean true'):
            detail = err.decode('utf-8', 'replace').strip() or reply
            raise RuntimeError(f'KStars {method} 失败：{detail}')
        return reply

    def _wait(self, probe, predicate, message, seconds=8):
        deadline = time.monotonic() + seconds
        last_error = None
        while time.monotonic() < deadline:
            if not self.running:
                raise RuntimeError(f'KStars 提前退出（退出码 {self.viewer.poll()}）')
            try:
                result = probe()
                if predicate(result):
                    return result
            except RuntimeError as exc:
                last_error = exc
            time.sleep(.17)
        raise RuntimeError(f'{message}：{last_error}' if last_error else message)

    def _backup_profile(self):
        # On Windows KStars uses the user's normal KDE profile. Run only one
        # viewer and keep a dated copy before the first bundled configuration.
        profile = Path(os.environ['LOCALAPPDATA'])/'kstarsrc'
        if profile.is_file():
            dest = self.data_dir/'kstars-profile-backup'
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(profile, dest/f'kstarsrc.{time.time_ns()}.bak')

    def _start_bus(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ('QT_PLUGIN_PATH', 'QML_IMPORT_PATH', 'QML2_IMPORT_PATH', 'DBUS_SESSION_BUS_PID')}
        # This Windows client does not complete nonce-tcp handshakes. The
        # bundled session policy requires authentication on plain TCP.
        self.bus = self._spawn([str(self.bin/'dbus-daemon.exe'), '--session', '--nofork',
                                '--address=tcp:host=127.0.0.1,port=0', '--print-address=1'],
                               env=env, stdout=sp.PIPE, stderr=sp.DEVNULL, creationflags=sp.CREATE_NO_WINDOW)
        q = Queue(maxsize=1)
        Thread(target=lambda: q.put(self.bus.stdout.readline()), daemon=True).start()
        try:
            address = q.get(timeout=5).decode('ascii').strip()
        except (Empty, UnicodeError):
            raise RuntimeError('无法启动 KStars 本机消息总线') from None
        if not address.startswith('tcp:host=127.0.0.1,'):
            raise RuntimeError('KStars 本机消息总线没有返回有效地址')
        self.env = {**env, 'DBUS_SESSION_BUS_ADDRESS': address}

    def _start_viewer(self):
        self.viewer = self._spawn([str(self.bin/'kstars.exe')], env=self.env,
                                  stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        # KStars registers its root object before constructing the SkyMap.
        # The INDI facade and main window both have to be ready first.
        self._wait(lambda:self._dbus('getDevices', indi=True, timeout=1.5), bool,
                   'KStars 接口尚未就绪', seconds=27)
        self._wait(self._viewer_window, bool, 'KStars 窗口尚未就绪', seconds=23)

    def _set(self, name, value):
        self._dbus('setOption', f'string:{name}', f'variant:{value}')

    def _action(self, name):
        self._dbus('activateAction', f'string:{name}', require_true=True)

    def open(self, site):
        if not self.available:
            raise RuntimeError('缺少 KStars / DSS2_Color 资源，请从完整观测台目录启动')
        if self.running:
            self.raise_window()
            return
        self.close()
        tasklist = Path(os.environ['SystemRoot'])/'System32'/'tasklist.exe'
        with self._spawn([str(tasklist), '/FI', 'IMAGENAME eq kstars.exe', '/FO', 'CSV', '/NH'],
                         stdout=sp.PIPE, stderr=sp.DEVNULL, creationflags=sp.CREATE_NO_WINDOW) as proc:
            matches, _ = proc.communicate(timeout=5)
        if proc.returncode != 0 or b'"kstars.exe"' in matches.lower():
            raise RuntimeError('检测到已有 KStars 窗口，请先关闭它，再从观测台打开')
        try:
            self._backup_profile()
            self._start_bus()
            self._start_viewer()
            survey = self.survey.resolve().as_posix()
            if (not re.search(r'\bboolean\s+true\b', self._dbus('getOption', 'string:HIPSUseOfflineSource'))
                    or f'"{survey}"' not in self._dbus('getOption', 'string:HIPSOfflinePath')):
                self._set('HIPSUseOfflineSource', 'boolean:true')
                self._set('HIPSOfflinePath', f'string:{survey}')
                self._set('ShowHIPS', 'boolean:true')
                self._set('HIPSSource', 'string:DSS Colored')
                self._set('RunStartupWizard', 'boolean:false')
                self._dbus('writeConfig')
                self._action('quit')
                self.viewer.wait(timeout=6)
                self._start_viewer()
            self.set_site(site)
            self._dbus('setTimeToNow')
            self._set('UseAltAz', 'boolean:true')
            self._set('UseAnimatedSlewing', 'boolean:false')
            self._action('hips:DSS Colored')
            self._dbus('loadColorScheme', 'string:moonless-night.colors')
            self._set('HIPSOpacity', 'double:1')
            self._set('HIPSBiLinearInterpolation', 'boolean:true')
            for name, state in dict(show_horizontal_grid=True, show_equatorial_grid=False,
                                    show_cnames=True, show_clines=True, show_cbounds=False,
                                    show_deepsky=False, show_planets=True, show_horizon=True).items():
                self._dbus('setToggleableActionState', f'string:{name}', f'boolean:{str(state).lower()}', require_true=True)
            for k, v in dict(HorizontalGridColor='#8299AC', HorzColor='#C6DBE6', CompassColor='#F0AE78',
                             CNameColor='#C2DED1', CLineColor='#527189', SNameColor='#9FBAC9',
                             TargetColor='#FF785B').items():
                self._dbus('setColor', f'string:{k}', f'string:{v}')
            self.raise_window()
            self.allsky()
        except (OSError, RuntimeError, sp.SubprocessError):
            self.close()
            raise

    def set_site(self, site):
        lat, lon, alt = site
        tz = datetime.now().astimezone().utcoffset().total_seconds()/3600
        self._dbus('setGPSLocation', *(f'double:{v}' for v in (lon,lat,alt,tz)), require_true=True)

    def allsky(self):
        size = self._dbus('getSkyMapDimensions')
        match = re.search(r'"(\d+)x(\d+)"', size)
        if not match:
            raise RuntimeError('KStars 未返回星图画布尺寸')
        draw = min(map(int, match.groups()))
        equidistant = (draw - 86) / 3.141593 >= 250
        zoom = int((draw - 86) / 3.141593 if equidistant else max(250, (draw - 72) / 2))
        self._action('project_azequidistant' if equidistant else 'project_orthographic')
        self._action('zenith')
        self._dbus('setSkyMapRotation', 'double:348')
        self._dbus('zoom', f'double:{zoom}')

    def _viewer_window(self):
        if not self.running:
            return None
        user = ctypes.windll.user32
        user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        found = []
        @callback
        def visit(hwnd, _):
            pid = wintypes.DWORD()
            user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == self.viewer.pid and user.IsWindowVisible(hwnd):
                title = ctypes.create_unicode_buffer(256)
                bounds = wintypes.RECT()
                user.GetWindowTextW(hwnd, title, len(title))
                user.GetWindowRect(hwnd, ctypes.byref(bounds))
                if title.value.endswith('KStars') and bounds.right-bounds.left >= 480 and bounds.bottom-bounds.top >= 320:
                    found.append(hwnd)
                    return False
            return True
        user.EnumWindows(visit, 0)
        return found[0] if found else None

    def raise_window(self):
        hwnd = self._viewer_window()
        if hwnd:
            user = ctypes.windll.user32
            user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            user.SetForegroundWindow.argtypes = [wintypes.HWND]
            user.ShowWindow(hwnd, 3)
            user.SetForegroundWindow(hwnd)

    def connect(self, alpaca_port, site):
        self.open(site)
        if self.bridge is not None:
            return
        devices = self._dbus('getDevices', indi=True)
        if 'string "' in devices:
            raise RuntimeError('KStars 已连接其他 INDI 设备，请先在 KStars 断开')
        bridge = LocalIndiBridge(alpaca_port)
        registered = False
        try:
            self.set_site(site)
            self._dbus('setTimeToNow')
            self._dbus('connect', 'string:127.0.0.1', f'int32:{bridge.port}', indi=True, require_true=True)
            registered = True
            self._wait(lambda:self._dbus('getDevices', indi=True), lambda x:APP_NAME in x,
                       'KStars 没有找到 App 云台')
            self._dbus('setSwitch', f'string:{APP_NAME}', 'string:CONNECTION', 'string:CONNECT',
                       'string:On', indi=True, require_true=True)
            self._dbus('sendProperty', f'string:{APP_NAME}', 'string:CONNECTION', indi=True, require_true=True)
            self._wait(lambda:self._dbus('getProperties', f'string:{APP_NAME}', indi=True),
                       lambda x:'EQUATORIAL_EOD_COORD' in x, 'KStars 无法读取云台指向；请核对连接和标定')
            self.bridge = bridge
        except (OSError, RuntimeError, sp.SubprocessError):
            bridge.close()
            if registered:
                self._release_client(bridge.port)
            raise

    def _release_client(self, port):
        if self.running:
            try:
                self._dbus('disconnect', 'string:127.0.0.1', f'int32:{port}', indi=True, timeout=1)
            except (RuntimeError, OSError):
                pass

    def disconnect(self):
        bridge, self.bridge = self.bridge, None
        if bridge is not None:
            bridge.close()
            self._release_client(bridge.port)

    def close(self):
        self.disconnect()
        if self.running:
            try:
                self._dbus('activateAction', 'string:quit', timeout=1)
                self.viewer.wait(timeout=2)
            except (RuntimeError, sp.SubprocessError):
                self.viewer.terminate()
                self.viewer.wait(timeout=2)
        self.viewer = None
        if self.bus is not None:
            if self.bus.poll() is None:
                self.bus.terminate()
                self.bus.wait(timeout=2)
            self.bus.stdout.close()
        self.bus = self.env = None
