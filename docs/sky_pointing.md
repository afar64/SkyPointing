# 射电观测台

在本目录双击 `SkyPointing.exe`。主窗口直接显示当前观测站的圆形全天星图：圆心为天顶，外圈为地平线，方位以北为 0°、向东增加。底图来自真实光学巡天 `DSS2_J2000.jpg`，无须联网。`DSS2_J2000.jpg`、`KStars` 和 `DSS2_Color` 请与 EXE 放在一起。启动时不连接串口、不启动接收、不发转向命令。

1. 点击星座名选择其星图中心，点击亮星或其他位置选择对应方向。滚轮拉近，双击居中，拖动转动视野；点「全天」复位。右侧「指向」显示目标和天线读数，连接并确认标定后，用「转向此目标」转向。「标定」里可以修改观测站、保存单点零偏、拟合多点模型和记录独立验证点。新增校准样本会自动停用旧多点模型，必须重新拟合，避免新测量被旧模型忽略。
2. 「频谱与积分」打开接收窗口，手动选择并启动接收源。频谱中的「星图 / 云台」返回工作台，关闭频谱也会保留星图。如果扫描正在使用该接收窗口，关闭窗口会中止扫描。退出工作台会同时关闭接收窗口。
3. 「扫描」包含巡天、太阳功率图和观测队列。在「太阳波束 / 射电功率图」填写计划观测的本地日期和时间，点「按填写时间生成十字参数」。App 按现有标定和编码器限位检查正反两轮，每轴 13 个点，自动选择半宽。这一步只填写参数。开扫前固定增益、避开干扰，再用「预检范围（不转动）」检查实际开扫时刻。第二轮勾「反向复扫」，并再次预检。
4. 「计算指向偏差」从真实采样角度和固定频带的线性功率找主峰。两侧数据不足时不采用校准结果。用「比较独立复扫」选择另一轮完整扫描的 JSON；旧标定不会被拟合覆盖。

普通「转向此目标」在两轴编码器误差各不超过 2° 且停稳后结束。开启目标跟踪或自动扫描时仍用严格的到位条件。编码器到位不代表寻星镜已对准。

校准状态分为「单点已标定」「多点候选」「多点待复核」和「多点已验证」。多点拟合 RMS 只表示参加拟合的校准点内部一致性，不代表真实指向精度。当前审查门槛为至少 8 个分散的校准点、至少 4 个未参与拟合的独立验证点，方位覆盖约 120° 以上、俯仰跨度约 30° 以上，且独立验证 RMS 不超过 2°、最大误差不超过 5°。不满足时 App 仍可使用模型进行转向，但会明确标记为未验证或待复核。
5. 「KStars 全天星图」打开原版 KStars，使用 App 的观测位置和当前时间。如另一份 KStars 正在运行，先关闭那份。首次打开前会在 App 数据目录内备份现有 `kstarsrc`。点「联动云台」只读取位置；确认可以转向后勾「允许天文软件转向」，然后在 KStars 中右键目标，选择 `RTL SDR AltAz Mount → Goto`。

默认在 EXE 同目录写入 `star_ptz.json`、`source_settings.json` 和 `exports`。若设了 `RTL_SDR_DATA_DIR` 则以该目录为准。`star_ptz.json` 内的限位是原始编码器角度；更换设备或装配后先核对。

## AI 诊断接口

在主窗口点「复制诊断地址」。同一台电脑上的 AI、PowerShell 或浏览器可以读取该地址的 JSON。地址每次启动会变化；AI 也可从 App 数据目录的 `ai_diagnostics_*.json` 读取 `status_url`、`events_url` 和 `history_url`。同时运行多份 App 时，用 `session_id` 核对实例。正常退出会清理定位文件；异常退出留下的旧地址可能已不可访问。

```powershell
$statusUrl = (Get-Clipboard).Trim()
Invoke-RestMethod -Uri $statusUrl -TimeoutSec 3 | ConvertTo-Json -Depth 10
Invoke-RestMethod -Uri ($statusUrl -replace '/status$', '/history') -TimeoutSec 3 | ConvertTo-Json -Depth 10
```

- `GET /v1/status`：`snapshot.channels` 保留原有状态和从 0 开始的通道号。`pipeline.channels` 每秒从后台读取 `capture`（AD9361 UDP 或 RSA IQ 记录）、`iq`（完整块入队）、`fft`（FFT 输出）、`render`（实际绘制完成）和 `ifaverage`（桥接回执及独立宿主处理计数）。`age_seconds` 指距离该环节最近一次进展，`null` 表示没有观测到。`iq.complete_blocks` 从本次调谐或采集边界开始计，`fft.sequence` 与 `render.fft_sequence` 用于匹配绘制的是第几帧。连续约 3 秒不前进时，视上游和运行状态给出 `issues`。例如 `udp_iq_assembly_stalled` 表示有近期可接受的 UDP 包但没有新的完整 IQ 块；`ifaverage_processing_not_advancing` 表示桥仍有近期回执、插件未暂停且处理计数停止增长；`spectrum_render_not_advancing` 表示可见的频谱有更新的 FFT 未画出。隐藏或最小化时不会因此报停刷。
- `snapshot.channels[].integration` 是 App 自带积分。`wall_seconds` 是从积分开始到当前或停止的时钟时间，包含等待和暂停；`cumulative_effective_seconds` 与旧字段 `exposure_seconds` 相同，只计入接受的有效 FFT 样本；`window_seconds`、`window_frames` 只算当前平均谱，滑动平均不计未凑满的组和已淘汰的组。`pipeline.channels[].ifaverage.host` 是原版插件，由独立只读请求获取，分滑动和手动停止。当前宿主能给出手动停止模式的有效时间，未报告的滑动窗口曝光返回 `null`，请勿用处理总数代替。`snapshot.pointing` 保留指向、标定和扫描状态。
- `GET /v1/events`：本次会话最近 100 条有编号的状态变化、指向日志和界面异常。
- `GET /v1/history`：当前数据目录的 `ai_diagnostics_history.sqlite3` 中最近 1000 条诊断事件，重启后通过新地址读取。每条带 `session_id`，链路异常事件还包含当时的计数和时间。事件由后台批量保存，`status.history.write_error` 和 `dropped_events` 可用于判断记录是否完整。普通日志不含 IQ 或频谱数组。
- 顶层 `stale: true` 表示界面快照还未发布，或已有 4 秒没更新；`capture_error` 区分快照采集异常。后台 `pipeline.stale` 单独计时。如果只有界面快照过期，仍可用新鲜的链路数据判断采集和 FFT 是否继续。进程已经退出时，重新启动后从 `/v1/history` 查看最后写入的证据。

接口版本为 `schema_version: 1`，仅监听 `127.0.0.1`。同机工具可以读取状态；接口不含原始 IQ、控制接收或驱动云台的命令。

## 积分卡顿与自动保存

- `pipeline.channels[].integration_queue` 记录待处理 FFT、实际已取走的帧数和生产端持续等待秒数。`integration_queue_backpressure` 表示 FFT 正在等积分消费；此时插件可能跟着收不到新 IQ。若插件桥已经收到新的提交但迟迟没有回执，才报 `ifaverage_bridge_not_advancing`。对照 `iq`、`fft`、`ifaverage` 和历史事件查看，别只根据窗口里的 `NO IQ FOR` 判断设备断开。
- RSP1 的 App 接收端把连续的小 IQ 块合并后交给 FFT 和插件，有断点或重置时分开；因此新版的丢块计数不能和旧版逐块直接比较。用有效曝光除以实际运行时间比较吞吐。
- App 的「定时累计」「累计平均／手动停止」和原插件的「无限累计」会在 `exports\integration_checkpoints\channel_0`（相应通道号）保存线性功率谱。首批有效帧后写入，有新帧时每 60 秒更新；正常停止或退出、重置前尽可能保存尾段。原插件的滑动模式仍按原方式运行。
- 每次累计保留自己的 JSON。同一文件从本次积分起点累计，下一次写入替换同一路径，不能把多个时间点的副本相加。通过 `run_id`、频率轴、`effective_seconds`、接收配置和背景字段复核；显示归一化不会改写保存的原始功率。强制退出后可分析最后成功写入的文件，重新打开会开始新积分，不会自动续积。`integration_checkpoint`（App）和 `ifaverage.host.checkpoint`（插件）会报告最近保存的路径及写入错误。
- 积分窗的分段存档状态位于 `integration.spectral_archive`。`recording` 时记录器在写入原始线性 PSD；`stopping` 时正排空已经进入积分队列的 FFT；`incomplete` 表示队列溢出或写盘错误，不能作为完整观测。段文件写入 `exports/spectral_sessions/<session_id>/`，每段独立保存，ON/OFF 标签、接收配置或指向改变会产生新的边界。

本地包包含 KDE 原版 KStars 3.8.5（Windows x64），许可随 `KStars/LICENSE` 和 `KStars/licenses/` 提供。上游源代码为 <https://invent.kde.org/education/kstars/-/tree/v3.8.5>，原始安装包见 <https://kstars.kde.org/download/windows/>。底图为 CDS/P/DSS2/color（STScI DSS，ESA ESASky 镜像），是历史光学巡天拼图。内置星图使用 Norder3 的离线概览，显示分辨率受原图限制；星图叠加按观测站和当前时刻计算。原始来源信息在 `DSS2_Color/properties`。太阳估计参考 ALMITA 的质量门槛和 Solaris Pointing 的时间、位置与功率匹配思路；没有复制其硬件驱动。
