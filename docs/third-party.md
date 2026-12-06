# 第三方项目与许可

- **SDR AVE / IF Average** — Daniel M. Kamiński，[上游源码](https://github.com/DanielKami/SDR_AVE_new/tree/ad8c5e735baec75e06c6c6bb466242218698ebc5)。`src/ifaverage_plugin_source/` 中的修改版及用于直接加载它的 `src/ifaverage_host/` 依据 [AGPL 3.0](../src/ifaverage_plugin_source/LICENSE.txt) 提供，保留上游版权声明。本站发布的修改版加入原始 IQ 桥接、扫描控制、无限累计和线性功率检查点，并改进静默恢复和队列处理。公开快照日期为 2026-12-06；主要插件扩展开发于 2026 年 11 月。构建与运行所需的 SDR# SDK/DLL 请从 SDR# 获取。
- **d3-celestial** — Olaf Frohn，[上游](https://github.com/ofrohn/d3-celestial)，[BSD 3-Clause](licenses/d3-celestial.txt)。`src/star_data.py` 使用其亮星星表和星座连线数据。
- **Starplot** — Steve Berardi，[上游](https://github.com/steveberardi/starplot)，[MIT](licenses/starplot.txt)。`src/sky_data.py` 使用其星座数据生成的标签中心和名称。
- **本地运行依赖** — RTL-SDR、SDR#、SDRplay API、Tektronix RSA API、KStars、DSS 底图及巡天 FITS 数据各自遵循其上游条款。参考 [构建和使用说明](../README.md) 准备相应文件。

App 其他模块未声明统一的项目许可证。
