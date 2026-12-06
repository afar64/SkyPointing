# 首轮 HI 观测记录(每段一条,复制本模板填写)

> 说明:每一段观测 = 一次连续的同指向录制。四个文件用 capture_id 关联。
> 建议文件命名:把各文件名中的时间戳抄进本表,或统一改名为 capture_id 前缀。

```text
capture_id:            # 例 target_A_01 / off_ref_01 / load_50R_01
输入状态:              # 银道面目标 / OFF天区 / 50Ω负载 / 其他
目标名称与坐标:        # 星图选中的目标名 + RA/Dec(或银经 l/b)
开始UTC:               # YYYY-MM-DD HH:MM(按下"开始"的时刻)
结束UTC:               # YYYY-MM-DD HH:MM(按下"停止"的时刻)
实际指向:              # 实时指向面板最后的 Az/El 读数(与目标可能差 1~2°)
IQ文件:                # rtl_capture\rtl_live_..._iq_i16le.bin
IQ元数据:              # 同目录同名 .json
积分JSON:              # exports\integration_...json
背景JSON:              # 无 / backgrounds\background_...json
背景比例%:             # 100(与积分JSON内 background_ratio 一致)
LO中心频率:            # MHz(与积分JSON center_frequency_hz 一致)
采样率:                # MS/s
增益/AGC:              # 固定增益 dB;Tuner AGC 关;RTL AGC 关
PPM:                   # 校准值(测PPM 得到的数)
RFI切除:              # 关闭(首轮) / 开启(门限 x dB)
天气与环境:            # 有无强干扰源、雷雨、附近开关电器等
异常或操作:            # 中途动过增益/改过频率/斩波中断等任何异常
```

## 首轮 HI 验证清单(最小组合)

1. 关闭 RFI 切除 + 两个 AGC 关 + 固定增益 + PPM 已校准
2. 采背景:天线指向**无银河的空白天区**,采集 ≥2 分钟,保存背景 JSON
3. ON 段:天线指向银河目标 → 录制 IQ + 积分(时长按目标定,建议 ≥5 分钟)→ 段结束立即"导出"
4. OFF 段:同参数转向旁边空白天区 → 同样录制 + 导出
5. (可选)50Ω 负载段:断开天线接负载录一段,作为接收机本底
6. 每段填一条上面的记录;四个文件放同一文件夹归档

## 校验点(首轮要回答的问题)

- ON 与 OFF 的校准后谱差值在 1420.4 MHz 附近是否出现 >1° 波束宽度的凸起?
- 该凸起的位置与 `pointing.expected_line_mhz` 差多少 kHz?(银河旋转量级 ±百 kHz)
- 50Ω 段与 OFF 段的差异(接收机自身贡献)
- 辐射计 ON/OFF 差值方向是否与谱线凸起一致?(注意:差值是线性功率比的 dB,
  不是天线温度)
