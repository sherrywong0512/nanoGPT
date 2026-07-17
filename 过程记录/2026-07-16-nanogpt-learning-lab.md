# nanoGPT Learning Lab 实施记录

## 用户请求

用户确认按路线 C 改造已 fork 的 `sherrywong0512/nanoGPT`：教学理解、一键实验、可复现评测与结果看板。

## 假设与范围

- 首个版本面向 AI/coding 初学者，不宣称复现现代大模型训练。
- 优先验证 CPU；当前 PyTorch 运行时检测到 MPS 不可用。
- 不修改上游 `model.py`、`train.py`、`sample.py`。
- 首个对照只改变 `block_size`，Agent 能力不进入当前 MVP。

## 行动

- 从用户 fork 创建独立 clone 和 `codex/nanogpt-learning-lab` worktree。
- 用标准库 `unittest` 按 CLI 公共边界执行 RED-GREEN 切片。
- 实现 `run`、`compare`、`dashboard`，并保留结构化证据。
- 创建两个小型 CPU 配置，测试强制它们只有 `block_size` 不同。
- 在 Python 3.12 虚拟环境安装 PyTorch 2.13.0 等最小依赖。
- 运行两组真实 30-step CPU 实验，生成 comparison 和 dashboard。
- 整合既有交互课程与逐行阅读资料，补充来源与边界声明。
- 增加隐私回归测试，将仓库内命令、manifest 和持久化日志改为可移植相对路径。
- 修复路径规范化跟随 `.venv` 符号链接、导致子进程绕开虚拟环境的问题。

## 验证与决策

- 最终 verified baseline：final validation loss `3.4315`，median iteration `2.880 ms`。
- 最终 verified context-128：final validation loss `3.3997`，median iteration `4.900 ms`。
- 第一版平均耗时受评测/checkpoint 长尾污染；增加 median 指标并重新运行两组实验。
- 解析器最初漏掉 `mfu` 为负数的 5 个 warm-up 迭代；增加回归测试并修复后，最终摘要包含 31 个 iteration 和 4 个 eval 事件。
- 最终候选文件扫描未发现本机绝对路径前缀；checkpoint 仍只保留在本地并由 Git 忽略。
- 双轴审查发现并修复：不可复现的 commit provenance、课程首屏边界缺失、prepare 前置失败残留、失败 run 阻断 dashboard、manifest/summary/metrics 未交叉验证、数据身份未记录。
- runner 现在记录完整 `git_dirty`、排除生成物后的 `source_git_dirty`，以及三份 Shakespeare 数据文件的大小与 SHA-256；规范实验已在代码提交后的干净源码状态重新生成。
- 最终两组实验均指向 source commit `0a19ae0`，且 `source_git_dirty=false`；旧的不可复现实验目录已移除。
- Standards 与 Spec 两轴复核均确认原 findings 全部关闭，无 unresolved finding。
- 系统 Python 与项目 `.venv` 各运行 14 项测试均通过；`pip check` 无依赖破损，课程与 dashboard 均重新生成。
- 不宣布 128 是普遍胜者：实验只有一个固定 seed、30 steps，且更长 block size 同时增加 positional-embedding 参数。

## 开放项

- `gh` 当前未安装，尚未推送分支或创建 Draft PR；需要先完成 GitHub CLI 安装/认证。
