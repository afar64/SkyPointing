# SkyPointing 射电观测台

Windows 射电观测 App，支持 RTL-SDR、RSP1、AD9361 和 Tektronix RSA306B 的频谱接收、非相干积分与背景扣除。全天星图可用于云台指向、观测队列和太阳波束扫描。支持 IF Average 原插件桥接、LSRK 速度换算、LAB/HI4PI 对比及本机 MCP 接口。

从源码打开全天星图：完成下方依赖安装后运行 `& $python src\rtl_sdr_launcher.py --observatory`。运行后可通过「频谱与积分」打开接收窗口。

使用说明见 [docs/usage.md](docs/usage.md)，
术语见 [CONTEXT.md](CONTEXT.md)，设计决定见 [docs/adr/](docs/adr/)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/rtl_sdr_launcher.py` | 程序入口；本地 USB 源启动时才检查 WinUSB 驱动 |
| `src/rtl_realtime_gui.py` | `MultiSourceApp` 与 `main()`，并重新导出旧名字（`Rsp1Gui` 等） |
| `src/spectrum_window.py` | 单个信号源窗口：接收、FFT 工作线程、频谱/瀑布/IQ 绘图 |
| `src/integration_panel.py`, `src/integration.py` | 非相干积分窗口与算法（积分、背景参考、arPLS/稳健多项式基线） |
| `src/dsp.py` | FFT 窗函数、功率谱、IQ 读取与校正 |
| `src/theme.py` | 深色主题、HiDPI 处理 |
| `src/plot_tklive.py` | 频谱曲线、光标、瀑布直接画成 Tk 画布元素（4K 下不再整块拷贝像素，约 20 帧/秒） |
| `src/plot_blit.py`, `src/plot_waterfall.py`, `src/plot_limits.py` | IQ 图局部重绘、瀑布着色、坐标轴缩放/稳定自动量程 |
| `src/rtl_sdr_receiver.py` | rtl_tcp 本地进程 / 远程 RTL-TCP 接收 |
| `src/star_ptz_window.py`, `ptz_driver.py` | 星图 / 云台指向窗口（标定、闭环转向）与 RS485 云台驱动 |
| `src/sky_chart.py`, `sky_projection.py`, `sky_scene.py`, `sky_data.py`, `star_data.py`, `astro_math.py` | 可拖动的交互星空（球极投影、星座连线与中文名、银河、地平线） |
| `src/selftest.py` | 无硬件自检（源码和打包后的 exe 都能跑） |
| `vendor/` | 本机放置接收机和插件运行依赖的目录 |
| `scripts/` | 打包、性能测量、截图脚本 |
| `tests/` | 单元测试 |

## 开发与测试（在项目根目录）

```powershell
$env:UV_PROJECT_ENVIRONMENT = (Join-Path (Get-Location) '.venv\app314')
uv sync --locked --no-python-downloads --python 3.14 --group dev --extra science --extra observatory
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts\python.exe'
& $python -m pytest -q --deselect=tests/test_sky_chart.py::ComPTZLiveTest::test_com3_poll_fills_latest
& $python src\rtl_sdr_launcher.py
```

`pyproject.toml` 声明 App 基础依赖、`science`、`observatory` 与 `dev` 集合；`uv.lock` 固定解析结果。不使用全局 Python 的包。上面的测试命令明确排除会访问实体 COM3 的用例。[Observatory MCP](docs/observatory_mcp.md) 使用独立的 Python 3.12 环境。

从源码启动和模拟测试所需的 Python 环境见上文。连接具体硬件及运行完整集成测试前，需另行准备这些依赖：

- **IF Average**：从仓库根目录运行 `scripts/build_ifaverage_host.ps1`，指定已有的 SDR# 参考 DLL 目录（`-PluginDirectory`，使用本机安装的 SDR# 及 IF Average 文件）和新的输出目录（`-OutputDirectory`）。`global.json` 选择 .NET SDK 10.0.303 及同一 feature band 内更新的补丁；宿主运行仍需要 .NET 9 Windows Desktop Runtime。将 `RTL_SDR_IFAVERAGE_HOST_DIR` 指向新输出，可跑检查点和分段平均用例。
- **RSP1 原生接收**：`scripts/build_rsp1_native.ps1` 可指定外部 CMake 工程和构建树。无硬件 C++ 测试需要 `RSP1_CAPTURE_TEST_EXE` 和 `RSP1_FAKE_TEST_DLL`，请显式提供工件路径；SDRplay 服务是实机运行依赖，不是 Python 包。
- **RTL-SDR 本地 USB**：安装设备对应的 WinUSB 驱动，将匹配的 `rtl_tcp.exe` 和其依赖 DLL 放入 `vendor/`。使用远程 RTL-TCP 时直接设置服务器地址。
- **RSA 与 SDR# 联动**：当前部分测试还从 `work/rsa_plugin_20261117`、`work/sdrsharp_ptz_20261116` 读取本机构建工件。新 checkout 不包含这些输入。

`scripts/RTL_SDR_Spectrum.spec` 是 App 打包配置，需要 `vendor/` 中的原生文件及 IF Average 宿主。测试与依赖门禁通过后，原有 `scripts/build_rtl_exe.ps1` 负责打包、自检和生成 `release/` 下的 EXE 与 ZIP。SkyPointing 扩展构建另需 KStars/DBus 文件、DSS 数据和 Python 3.12，见 `scripts/build_sky_pointing.ps1`。

性能与调试（用上文的 `$python`，不需要硬件）：

```powershell
& $python scripts\sim_live.py 2 12        # 本地假 RTL-TCP 服务器 2.4 MS/s，两个窗口跑 12 秒
& $python scripts\profile_frame.py        # 4K 下一帧各阶段耗时
& $python scripts\bench_gui.py            # 导入、FFT、绘图基准
& $python scripts\time_startup.py release\RTL_SDR_Spectrum.exe   # 双击到出窗口的时间
& $python scripts\sky_demo.py bench build\sky.png     # 星空单独打开：模拟拖动计时 + 截图
& $python scripts\star_window_demo.py check build\star.png   # 星图窗口 + 模拟云台：标定、闭环转向、截图
```

## 发布内容与第三方许可

本仓库提供 App、IF Average 宿主和修改过的插件源码、构建脚本及测试。完整的 Windows 可执行包需要自行准备接收机 SDK、SDR# 运行库、KStars、DSS 底图等依赖。RSP1 原生采集工程、LAB/HI4PI 数据和设备校准在部署时单独配置。

第三方项目、授权范围和插件修改说明见 [docs/third-party.md](docs/third-party.md)。
