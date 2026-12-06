# SkyPointing 本机 MCP

App 保留窗口和设备所有权。MCP 客户端启动 `scripts/observatory_mcp.py`，通过 stdio 通信，并在 `--data` 指定的目录查找在线 App；无需打开网络 MCP 端口。下例将 `--data` 设为源码根目录，使用 EXE 时改为 EXE 所在目录；若设置了 `RTL_SDR_DATA_DIR`，以其为准。多个在线实例可用 `--pid <PID>` 区分。

## Codex 状态查询

在源码根目录使用已安装的 Python 3.12 和项目锁文件创建独立环境：

```powershell
$env:UV_PROJECT_ENVIRONMENT = (Join-Path (Get-Location) '.venv\mcp312')
uv sync --locked --no-python-downloads --python 3.12 --no-dev --extra observatory
```

Codex 配置示例（将 `<repo>` 换为本机源码根目录的绝对路径，Windows 可用正斜杠）：

```toml
[mcp_servers.sky_pointing]
command = '<repo>/.venv/mcp312/Scripts/python.exe'
args = ['-B', '<repo>/scripts/observatory_mcp.py', '--data', '<repo>']
enabled_tools = ['app_status', 'receiver_get', 'ifaverage_status', 'survey_status']
```

注册不会启动 App、接收机或云台。`app_status` 只需有在线 App；其他三个查询需要 App 启用 `--mcp-control`，且读取通道或插件前需已打开对应窗口。`enabled_tools` 只限制 Codex 显示的工具，不是 App 的访问控制；开启 `--mcp-control` 后，同一用户账户的其他程序也可以使用命令目录。仅在受信任的本机环境开启。

## 完整接口（仅手动授权）

以下接收、积分与设备控制命令不在上述 Codex 查询配置中。只在明确需要时，才在受信任的 MCP 客户端开放对应工具；控制命令需要新版 App 启用 `--mcp-control`。

一条接收流程：

1. `app_status`：读通道状态、最新 FFT、插件和云台反馈。
2. `receiver_open` → `receiver_configure` → `receiver_get`：选择 `rtl_usb`、`rtl_tcp`、`rsp1`、`ad9361` 或 `rsa306b`。配置接口改的是停机时的请求值；频率、采样率、带宽用 Hz。增益含义随设备而变（RSP1 为 gain reduction，RSA 为参考电平）。网络端点、串口和校准仍用 App 中已有设置。
3. `receiver_run(running=true)` 后查看 `app_status`，确认实际收数及 `applied_tuning`。启动成功只表示接收流程开始；某些硬件需要继续等回读。首次 RTL USB 驱动检查需在 App 窗口完成。
4. `ifaverage_open` → `ifaverage_status` → `ifaverage_configure`。要做不限时累计，先选择 `unlimited`，再采背景；切换模式会清除已有背景。先指到参考天区并确认 IQ，发 `ifaverage_action(action="background")`，读 `background_recorded` 确认完成。随后 `pause`，转到目标、停稳后 `reset` 清除过渡期间的累计，再 `resume`。最后 `stop`、`save`，App 会返回谱文件路径。有效曝光读插件的 `unlimited_effective_seconds`；滑动平均仍受历史内存限制。

`survey_preview` 只计算当前时刻的候选目标和姿态，`survey_status` 只读队列。只有在 MCP 参数加上 `--allow-motion` 时才会出现 `mount_slew`、`mount_stop`、`survey_prepare`、`survey_start`。运动继续使用 App 的校准、编码器反馈和限位；自动队列按现有夜间及行程规则运行。实机首测应在设备旁观察，编码器到位不能证明光学指向已对准。

普通单次转向使用每轴 2° 容差。自动采集调用 `mount_slew_encoder(precise=true)`，需每轴在 0.25° 内并有连续新编码器读数确认稳定。执行命令返回 `command_id`，采集等待 `app_status.goto_result.command_id` 对应的到位结果。停止写入无法确认时，App 锁定后续运动，需现场确认设备停稳后重启 App。

单星标定：以 `--mcp-control` 打开新版 App，MCP 服务另加 `--allow-calibration`。该选项独立于 `--allow-motion`。连上云台后，让云台停稳，并在寻星镜中确认实际对中的恒星。

1. 调用 `mount_calibrate_star(target="五车五")`，预览当前编码器角度、该读数时刻的星位和 `confirmation_id`，不会写文件或转动。
2. 确认预览对应已对中的星后，在 60 秒内用同一星名、返回的 `confirmation_id` 及 `optical_alignment_confirmed=true` 重调。如果云台姿态已变、在移动或反馈过期，重新对中后再预览。新预览会替换旧预览。
3. 返回 `state: saved` 时，新单点零点已立即生效并写入 `star_ptz.json`；`backup_path` 指向原配置备份。原多点样本仍保留，现用模型切换为单点。标定本身不发送任何转动指令。

`--allow-motion` 也开放 `mount_connect`（连接 App 已配置的本地串口，不开启接收）及 `mount_pulse`：在已标定、空闲的本地 COM 云台上，按单轴、编码器增减方向、1～16 档和 100～350 ms 发送限时微动。起点与两轴行程边界至少相隔 4°；App 发停止后等待反馈稳定，再返回前后角度和位移。评估双向试测结果后，可给单次 `mount_slew` 传 `pulse_speed_floor`（如 `[水平档位, 俯仰档位]`），它只改变该次转向的速度，不写配置也不改变限位。

若本机 `star_ptz.json` 的 `hardware_limits_only` 为 `true`，由云台硬件限制行程。星图、微调、扫描和 MCP 不再按旧的编码器角度拒绝目标，短脉冲也不要求保留 4°。水平闭环不跨编码器零点绕行。App 仍检查角度反馈、超时和停稳；预检成功不证明目标物理可达。`app_status` 返回 `travel_limit_mode: hardware`，此时 `encoder_limits_deg` 为空。

命令失败时客户端会收到 MCP 工具错误。遇到超时先查状态；超时不能证明 App 未执行，尤其不要重复发起转向或采集。

`ifaverage_process` 是离线后处理工具。重连已有 MCP 客户端即可加载更新，无需重打包 EXE 或启动接收机。输入是 IF Average 的 `save` 导出或累计检查点，必须包含未扣背景的 `mean_psd_linear`。它为每次处理生成独立的 `exports/hi_postprocess/<ID>/spectrum.csv`、`comparison.png` 和 `report.json`。绝对路径可指向本机已有文件，相对路径以 `--data` 为准。MCP 使用现有 Python 环境的 NumPy、Matplotlib、Astropy；读 HI4PI 时还需要 `astropy-healpix`。

- 只传 `spectrum_path`：输出原始线性 PSD 和台站射电速度轴。原始排除通道保留为 `nan`，不补谱。
- 加 `observation`：提供实际指向的 `ra_deg`、`dec_deg`（ICRS），`midpoint_utc`（含时区的 ISO 8601 时间）、站址 `lat_deg`、东正 `lon_deg` 和 `height_m`，输出射电 LSRK 速度。不要把保存时间、目标名或云台零点当作实测指向和观测中点。长时间漂移扫描应分段处理。
- 加 `lab_path` 或 `hi4pi_directory`：以 LSRK 速度叠加参考，支持同时比较。指定 LAB 的 `lab250h.fit.gz` 路径或 HI4PI 数据目录。参考取最近天区，没有对天线波束卷积；参考峰值只供找谱，不是自动检出结果或强度定标。
- 加 `loads`：提供 `hot_path`、`cold_path`、`hot_k`、`cold_k`，用有效负载温度与各通道的线性功率求增益和天线温度，另出接收机噪声温度。三次采集须使用同一前端、信号输入端、频率网格、FFT、增益和带宽，关闭 AGC。工具会检查已有接收配置，但无法识别现场换线或天线是否填满负载。地面与冷天区的有效温度不要直接当作 300 K 与 0 K。
- 加 `off_path`：同配置的参考天区谱或完成的 IF Average 背景检查点，计算 `(ON-OFF)/OFF`；同时提供冷热负载时也给出 `ON-OFF` 天线温差。已有本振校准通过 `frequency_correction_hz` 和 `calibration_note` 应用，数值定义是“真实频率减去记录频率”，不会按参考巡天自动拟合频移。

AD9361 HIS2 的 `OFF → ON → OFF` 数据用 `scripts/process_his2_cycle.py` 处理。采集使用 App 当前标定，将其与坐标一起保存。同一赤经赤纬参考按采集中点的重建天球位置验收，两次参考落点应相隔不超过 0.75°。固定姿态参考仍要求每轴相差不超过 0.25°。处理先在台站频率轴上扣参考，再把差谱转到射电 LSRK，输出原始台站频率、台站速度、LSRK 速度、参考残差和速度图。固定水平姿态的 ON 分段使用各自的采集中点和对应指向。两个独立本振的循环可用 `--window-lsrk-kms LOW HIGH` 在共同速度轴复核和合并，仍需提供 `--tolerance` 和 `--reference-limit`。例如 M31 模板的速度窗为 `--window-lsrk-kms -550 -150`。合并通过只说明两档在该窗内一致，不自动认定氢线检出。
