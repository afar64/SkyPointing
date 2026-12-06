"""Single-file RTL-SDR application entry point and WinUSB driver check.

``ensure_driver()`` checks the RTL2832U WinUSB binding; the spectrum window
calls it when a local USB source is started.  If the device is present but
is not using WinUSB, the bundled libwdi helper is started with the VID/PID
restricted to RTL-SDR devices.  Driver installation is elevated by Windows
UAC; the launcher never changes an unrelated device.
"""

from __future__ import annotations

import json
import ctypes as ct
import os
import platform
import sys
import subprocess
import tempfile
import time
from pathlib import Path
from tkinter import Tk, messagebox
from ctypes import wintypes

from app_settings import application_directory, resource_path


RTL_IDS = ("VID_0BDA&PID_2832", "VID_0BDA&PID_2838")


_resource_path = resource_path
_application_dir = application_directory


def _message(kind: str, title: str, text: str, parent=None) -> bool:
    owner = parent
    if owner is None:
        owner = Tk()
        owner.withdraw()
        owner.attributes("-topmost", True)
    try:
        if kind == "yesno":
            return bool(messagebox.askyesno(title, text, parent=owner))
        if kind == "warning":
            messagebox.showwarning(title, text, parent=owner)
        else:
            messagebox.showerror(title, text, parent=owner)
        return False
    finally:
        if parent is None:
            owner.destroy()


def query_rtl_devices() -> list[dict[str, str]]:
    """Return present RTL devices and their PnP service/INF properties."""
    ps = r"""
$items = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
  Where-Object { $_.InstanceId -match 'VID_0BDA&PID_2832|VID_0BDA&PID_2838' }
$out = foreach ($item in $items) {
  $service = ''
  $inf = ''
  try { $service = [string](Get-PnpDeviceProperty -InstanceId $item.InstanceId -KeyName 'DEVPKEY_Device_Service' -ErrorAction Stop).Data } catch {}
  try { $inf = [string](Get-PnpDeviceProperty -InstanceId $item.InstanceId -KeyName 'DEVPKEY_Device_DriverInfPath' -ErrorAction Stop).Data } catch {}
  [pscustomobject]@{
    InstanceId = [string]$item.InstanceId
    Status = [string]$item.Status
    FriendlyName = [string]$item.FriendlyName
    Service = $service
    Inf = $inf
  }
}
if ($out) { $out | ConvertTo-Json -Compress -Depth 3 }
"""
    command = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        ps,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            # PnP property queries can take several seconds on Windows when
            # the WinUSB device is being re-enumerated.  Avoid treating a
            # slow query as a missing RTL-SDR.
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        # A slow property lookup must not turn a present device into a
        # misleading "not detected" error.  Retry with only the fast PnP
        # fields; driver readiness will be checked by the normal install path.
        basic_ps = r"""
$items = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
  Where-Object { $_.InstanceId -match 'VID_0BDA&PID_2832|VID_0BDA&PID_2838' }
if ($items) {
  $items | Select-Object InstanceId,Status,FriendlyName |
    ConvertTo-Json -Compress -Depth 2
}
"""
        try:
            result = subprocess.run(
                [*command[:-1], basic_ps],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return []
    except OSError:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        return [data]
    return [item for item in data if isinstance(item, dict)]


def _driver_ready(devices: list[dict[str, str]]) -> bool:
    for device in devices:
        service = str(device.get("Service", "")).strip().lower()
        inf = str(device.get("Inf", "")).strip().lower()
        if service == "winusb" or "winusb.inf" in inf:
            return True
    return False


def _matching_pid(devices: list[dict[str, str]]) -> str:
    for device in devices:
        instance = str(device.get("InstanceId", "")).upper()
        if "PID_2838" in instance:
            return "2838"
    return "2832"


class _ShellExecuteInfo(ct.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", wintypes.INT),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ct.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIcon", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def _run_elevated(command: list[str], cwd: Path) -> tuple[int | None, str]:
    """Run a command through the Windows UAC ``runas`` verb and wait for it."""
    if platform.system() != "Windows":
        return None, "仅 Windows 支持 UAC 驱动安装。"
    shell32 = ct.WinDLL("shell32", use_last_error=True)
    kernel32 = ct.WinDLL("kernel32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ct.POINTER(_ShellExecuteInfo)]
    shell32.ShellExecuteExW.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ct.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    info = _ShellExecuteInfo()
    info.cbSize = ct.sizeof(info)
    info.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = command[0]
    info.lpParameters = subprocess.list2cmdline(command[1:])
    info.lpDirectory = str(cwd)
    info.nShow = 0  # SW_HIDE; the UAC consent dialog is still visible
    if not shell32.ShellExecuteExW(ct.byref(info)):
        error = ct.get_last_error()
        if error == 1223:  # ERROR_CANCELLED
            return None, "用户取消了管理员权限确认。"
        return None, f"请求管理员权限失败（Windows 错误 {error}）。"

    result = wintypes.DWORD(1)
    wait_result = kernel32.WaitForSingleObject(info.hProcess, 90_000)
    if wait_result != 0:
        kernel32.CloseHandle(info.hProcess)
        return None, "驱动安装超时。"
    if not kernel32.GetExitCodeProcess(info.hProcess, ct.byref(result)):
        kernel32.CloseHandle(info.hProcess)
        return None, "无法读取驱动安装器返回码。"
    kernel32.CloseHandle(info.hProcess)
    return int(result.value), ""


def _install_driver(pid: str) -> tuple[bool, str]:
    helper = _resource_path("rtl_driver_install.exe")
    inf = _resource_path("rtl_winusb.inf")
    if not helper.is_file() or not inf.is_file():
        return False, "内置 WinUSB 安装组件不完整。"

    # Keep generated driver files in a stable ASCII-friendly temporary path.
    # The helper itself requests elevation when it needs to modify PnP state.
    destination = Path(tempfile.gettempdir()) / "RTL-SDR-WinUSB"
    command = [
        str(helper),
        "-v",
        "0x0BDA",
        "-p",
        f"0x{pid}",
        "-n",
        "RTL2832U",
        "-t",
        "0",
        "-f",
        "rtl_winusb.inf",
        "-e",
        str(inf),
        "-d",
        str(destination),
        "-s",
    ]
    try:
        return_code, detail = _run_elevated(command, _application_dir())
    except (OSError, ct.Error) as exc:
        return False, f"启动驱动安装器失败：{exc}"
    if return_code is None:
        return False, detail
    if return_code != 0:
        return False, f"WinUSB 安装失败（返回码 {return_code}）。"
    return True, "WinUSB 驱动安装完成。"


def _open_zadig_fallback() -> None:
    zadig = _resource_path("zadig-2.9.exe")
    if zadig.is_file():
        subprocess.Popen(
            [str(zadig)],
            cwd=str(_application_dir()),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


_query_rtl_devices = query_rtl_devices


def driver_status(devices: list[dict[str, str]]) -> str | None:
    """Return ``None`` when no RTL2832U is present, ``"ready"`` when it has
    WinUSB, otherwise the PID that needs the WinUSB install."""
    if not devices:
        return None
    if _driver_ready(devices):
        return "ready"
    return _matching_pid(devices)


def warn_no_device(parent=None) -> None:
    _message(
        "warning",
        "未检测到本地 RTL-SDR",
        "未检测到本机 VID_0BDA 的 RTL2832U 设备。\n\n"
        "请插入 RTL-SDR 后重试；没有本地设备时，可在左侧“信号源”中"
        "选择“远程 RTL-TCP”查看板端频谱。",
        parent,
    )


def confirm_install(pid: str, parent=None) -> bool:
    return _message(
        "yesno",
        "需要安装 WinUSB 驱动",
        f"检测到 RTL2832U（PID {pid}），但当前驱动不是 WinUSB。\n\n"
        "程序将只为这个 RTL-SDR 设备安装 WinUSB，Windows 会弹出一次管理员权限确认。\n"
        "是否继续？",
        parent,
    )


def install_and_wait(pid: str) -> tuple[str, str]:
    """Blocking: run the elevated installer, then wait for re-enumeration.

    No dialogs, so it can run on a worker thread.  Returns ``("ok", "")``,
    ``("failed", detail)`` or ``("unconfirmed", "")``.
    """
    ok, detail = _install_driver(pid)
    if not ok:
        return "failed", detail
    # Windows may need a short interval to re-enumerate the device.
    for _ in range(8):
        time.sleep(0.5)
        if _driver_ready(_query_rtl_devices()):
            return "ok", ""
    return "unconfirmed", ""


def report_install_result(outcome: str, detail: str, parent=None) -> bool:
    """Show the dialog for an install_and_wait() outcome; True when usable."""
    if outcome == "ok":
        return True
    if outcome == "failed":
        use_zadig = _message(
            "yesno",
            "自动安装失败",
            f"{detail}\n\n是否打开 Zadig 进行手动安装？\n"
            "在 Zadig 中选择 RTL2832U，目标驱动选择 WinUSB。",
            parent,
        )
        if use_zadig:
            _open_zadig_fallback()
        return False
    _message(
        "warning",
        "驱动状态未确认",
        "安装器已返回成功，但 Windows 尚未报告 WinUSB。\n"
        "请拔插一次 RTL-SDR 后重试。",
        parent,
    )
    return False


def ensure_driver(devices: list[dict[str, str]] | None = None, parent=None) -> bool:
    """Synchronous version of the check: True when a local RTL2832U is
    present with WinUSB, offering the bundled installer otherwise.  The GUI
    runs the same steps with the blocking parts on a worker thread."""
    if devices is None:
        devices = query_rtl_devices()
    status = driver_status(devices)
    if status is None:
        warn_no_device(parent)
        return False
    if status == "ready":
        return True
    if not confirm_install(status, parent):
        return False
    return report_install_result(*install_and_wait(status), parent=parent)


def main() -> int:
    rsp1_soak_out = os.environ.get('RTL_SDR_RSP1_SOAK_RESULT')
    if rsp1_soak_out:
        import rsp1_soak_selftest
        return rsp1_soak_selftest.run(rsp1_soak_out)
    observatory_test_out=os.environ.get('RTL_SDR_KSTARS_SELFTEST')
    if observatory_test_out:
        import kstars_workspace_selftest
        return kstars_workspace_selftest.run(observatory_test_out)
    rsa_test_out=os.environ.get('RTL_SDR_RSA_SELFTEST')
    if rsa_test_out:
        import rsa_selftest
        return rsa_selftest.run(rsa_test_out)
    telescope_test_out=os.environ.get('RTL_SDR_TELESCOPE_SELFTEST')
    if telescope_test_out:
        import telescope_link_selftest
        return telescope_link_selftest.run(telescope_test_out)
    queue_test_out=os.environ.get('RTL_SDR_OBSERVATION_SELFTEST')
    if queue_test_out:
        import observation_queue_selftest
        return observation_queue_selftest.run(queue_test_out)
    his2_test_out = os.environ.get('RTL_SDR_HIS2_SELFTEST')
    if his2_test_out:
        import his2_selftest
        return his2_selftest.run(his2_test_out)
    plugin_test_out = os.environ.get('RTL_SDR_PLUGIN_SELFTEST')
    if plugin_test_out:
        import ifaverage_plugin_selftest
        return ifaverage_plugin_selftest.run(plugin_test_out)
    cumulative_test_out = os.environ.get('RTL_SDR_CUMULATIVE_SELFTEST')
    if cumulative_test_out:
        import cumulative_selftest
        return cumulative_selftest.run(cumulative_test_out)
    ad_solar_test_out = os.environ.get('RTL_SDR_AD9361_SOLAR_SELFTEST')
    if ad_solar_test_out:
        import ad9361_solar_selftest
        return ad9361_solar_selftest.run(ad_solar_test_out)
    sharp_test_out = os.environ.get('RTL_SDR_SHARP_SELFTEST')
    if sharp_test_out:
        import sdrsharp_link_selftest
        return sdrsharp_link_selftest.run(sharp_test_out)
    solar_test_out = os.environ.get('RTL_SDR_SOLAR_SELFTEST')
    if solar_test_out:
        import solar_scan_selftest
        return solar_scan_selftest.run(solar_test_out)
    ad9361_test_out = os.environ.get('RTL_SDR_AD9361_SELFTEST')
    if ad9361_test_out:
        import ad9361_selftest
        return ad9361_selftest.run(ad9361_test_out)
    native_test_out = os.environ.get('RTL_SDR_NATIVE_SELFTEST')
    if native_test_out:
        import rsp1_native_selftest
        return rsp1_native_selftest.run(native_test_out)
    selftest_out = os.environ.get("RTL_SDR_SELFTEST")
    if selftest_out:
        import selftest

        return selftest.run(selftest_out)
    if platform.system() != "Windows":
        _message("error", "平台不支持", "该版本仅支持 Windows。")
        return 2
    # The USB/WinUSB check runs when a window starts its local source, not
    # here: it costs several seconds and remote RTL-TCP needs no dongle.
    from rtl_realtime_gui import main as gui_main

    if '--ad9361-ptz' in sys.argv[1:]:return int(gui_main(ad9361_ptz=True))
    if '--observatory' in sys.argv[1:] or (getattr(sys,'frozen',False) and Path(sys.executable).stem.casefold()=='skypointing'):
        return int(gui_main(observatory=True))
    return int(gui_main())


if __name__ == "__main__":
    raise SystemExit(main())
