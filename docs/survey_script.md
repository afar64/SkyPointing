# 脚本自动巡天

用 App 的真实 IF Average 插件：星表或银经选点、闭环转向、停稳、积分、保存各点线性功率谱及有效曝光。`bright` 选亮星，`constellation` 选星座中心，`hi` 从银河平面按 10° 银经间隔选天区。亮星指向和 HI 测试是不同任务；自动转向不会修改校准，也不证明光学对准。

为观测实例指定独立的数据目录，按现场安装设置观测站、云台校准和行程参数。用 `SkyPointing.exe --survey-control` 或 `python src/survey_script.py` 管理任务。用源码启动控制界面可运行 `python src/rtl_sdr_launcher.py --survey-control --observatory`。打开接收通道、固定增益并开始收数。`prepare` 打开星图、连接已设置的本地串口并启动原插件；`start` 会验证反馈和数据后再交给队列。

在仓库根目录的 PowerShell 中运行，`$dir` 指向这次构建目录：

```powershell
py -3.12 -B src/survey_script.py --data $dir preview --at 2026-11-20T18:20
py -3.12 -B src/survey_script.py --data $dir preview --at 2026-11-20T18:20 --mode constellation --target 天琴座
py -3.12 -B src/survey_script.py --data $dir prepare --slot 0
py -3.12 -B src/survey_script.py --data $dir start --mode hi --count 2 --duration 10
py -3.12 -B src/survey_script.py --data $dir status
py -3.12 -B src/survey_script.py --data $dir stop
```

`preview` 不连接 App、不转动。`start` 按执行时刻重选，再核对两轴限位；当前仅允许太阳高度低于或等于 −6° 时运行。开始一个测点需要新鲜反馈、接收和原插件状态。队列不向旧手动计划写入，结果在构建目录的 `observation_script_*.json` 和 `exports/observation_queue_*/`，队列里的 `effective_seconds` 才是实际累计曝光。当前脚本选点只做单天区功率谱，不做自动 ON/OFF、温度定标或光学确认。
