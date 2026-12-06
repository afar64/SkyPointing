# Issue tracker：本地 Markdown

本仓库使用 `.scratch/` 下的 Markdown 文件管理规格和工单。发布、读取、评论和更新状态都在本地完成。

## 规格和工单

- 每项功能单独使用 `.scratch/<feature>/`。
- 规格放在 `.scratch/<feature>/spec.md`。
- 每张实施工单单独存为 `.scratch/<feature>/issues/<NN>-<slug>.md`，从 `01` 开始编号。
- 在工单顶部附近用 `Status:` 记录处理状态。使用 [triage 状态表](triage-labels.md) 中的值。
- 把评论和讨论记录追加到该工单的 `## Comments` 下。
- 技能要求发布到 issue tracker 时，在对应功能目录创建文件；要求读取工单时，打开用户指定的路径或编号对应的文件。

## Wayfinder

- 地图放在 `.scratch/<feature>/map.md`，记录 Notes、Decisions-so-far 和 Fog。
- 子工单沿用 `issues/<NN>-<slug>.md`，用 `Type:` 记录 `research`、`prototype`、`grilling` 或 `task`。
- `Blocked by: NN, NN` 记录依赖；列出的工单均为 `resolved` 时才算解除阻塞。
- 按编号选择首张未领取、未阻塞的开放工单。开始前设为 `Status: claimed`。
- 完成后将结果追加到 `## Answer`，设为 `Status: resolved`，并把决策摘要和链接追加到地图的 Decisions-so-far。`claimed` 和 `resolved` 是 Wayfinder 子工单的工作流状态。
