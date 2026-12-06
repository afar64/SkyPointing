# 银道 21 cm 巡天

启动 SkyPointing 的 MCP 控制，连接云台并停下 App 的接收通道。脚本通过同一接收会话采集每个测点，输出原始线性功率谱、三个子积分、实际积分时间和编码器回读。默认每点 74 秒。IF Average 使用 2048 点 FFT、每组 100 次 FFT、1053 组滑动平均，开启去直流。

## 采集

从软件目录运行。`$appData` 和 `$appPid` 指向当前 SkyPointing 会话，`$ifAverageHost` 指向已支持分段积分的 IF Average 宿主目录，`$runDir` 是待创建的观测目录。

```powershell
python -B scripts/survey_hi_strip.py --data $appData --pid $appPid --host $ifAverageHost --output $runDir --longitudes 100 90 80 --latitude 0 --duration 74
```

现场监看模式下，终端在每点给出 `waiting_for_point` 和对应的 `release_file`。核对这次的转向预估后，用另一个终端创建该路径的空文件，例如 `New-Item -ItemType File -Path $releaseFile`。脚本在转向前重新检查实际角度和可达范围。到位停稳后才开始积分，测点数据随完成随保存。加 `--unattended` 时自动逐点运行，采用 App 的太阳仰角不高于 −6° 的限制。

## 后端处理

`$labCube` 指向 LAB 巡天的 FITS 数据立方。

```powershell
python -B scripts/process_hi_strip.py $runDir --lab $labCube
```

`processed` 中包括各点的 IF Average TXT、LSRK 谱表、窄带干扰标记和保窄峰 RTS 与 20° 波束 LAB 对照图。谱图使用线外基线与相对功率。`summary.json` 记录处理参数、谱形相关和峰位。
