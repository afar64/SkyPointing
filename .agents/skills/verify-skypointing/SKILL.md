---
name: verify-skypointing
description: SkyPointing 主仓库和工作树离线验收。适用于修改观测队列、指向模型、频谱显示、射电源、HI 积分与基线后验证，或明确要求冒烟。仅讨论或审查时不自动执行。
---

# SkyPointing 验收

先查 AGENTS.md、README、CONTEXT、pytest.ini 和现有改动。确认测试仍为无硬件测试。脚本从自身位置定位工作区，使用该项目锁定的 Python 3.14 环境，不加载旧 RTL 工程。只采用已审查的测试，不启用串口、接收机、云台、外部服务或真实观测。缺环境先核对 README，勿自动安装工具。

在项目根用 PowerShell 执行。普通改动只运行相关分组，跨模块或交付前运行 all。

~~~powershell
& .\.venv\app314\Scripts\python.exe -B .\.agents\skills\verify-skypointing\scripts\verify.py all
~~~

- baseline、coverage、line 分别核对积分与基线、频段覆盖、合成谱线和独立空白。hi 为三组合计 12 项。
- sky 包含队列、指向、显示和瀑布图。all 合并 hi 与 sky。在包含射电源功能的工作树还运行 radio，源文件或测试单边缺失视为失败。
- 证据默认写入当前 work 独立目录。记录测试报告、分支起点、工作区改动、失败或跳过。不得静默减少基准测试数。Windows 以外环境未验证。单元测试不能代替窗口操作、实测检出、低误警率、绝对定标和硬件验证。
- 这是公开仓库，工单默认在 .scratch。GitHub 模板只供已授权同步，禁止把私有代码、观测原始数据、路径、凭据或未脱敏日志直接外发。工作树不会自动继承未提交文件。

## 防漏检与版本恢复
- 所有组运行前静态扫描 tests 中的测试模块和函数。scope.json 只记录已核对的模块和离线范围外的函数。出现增删先审查差异，区分硬件、联网和离线测试，不自动扩容或重建基线。批准调整后同步更新 cases.json、scope.json 和 guard.py 的组数量，并用失败用例验证。
- 仅对所选的已审核模块进行 pytest 收集，校验参数实例和类名。不要对未知模块直接执行 pytest。新增装饰器、夹具、副作用或断言削弱仍需审查。all 表示已批准的离线集合，不代表全仓测试。
- 用同一入口将 all 换成 audit 检查版本状态。退出码 2 或 checkpoint_ready=false 时不能声称 HEAD 已保存当前成果。all --require-clean 用于干净检出。普通本地回归允许未提交文件，但须单独报告版本缺口。Git 状态只代表本地快照，不证明远端已同步。准备提交前按路径人工复核，未经授权不提交、推送或发布。
- 需要验证能否从版本历史恢复时，在已审查可信的本地分支上，用同一解释器运行 scripts/rehearse.py --out-parent 项目外已有临时目录（脚本相对本技能目录）。它创建独立本地副本，只验证 HEAD，离线使用 uv 缓存；不复制未提交修改，不访问远端。检查 restore.json 的 original_dirty 和 reproduced 两项，未提交内容不在恢复范围。\n