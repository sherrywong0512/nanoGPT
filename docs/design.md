# nanoGPT Learning Lab 设计

## 问题

一个 AI 和 coding 初学者需要理解 GPT 是如何从数据、模型、训练走到生成的，并用面试官可验证的证据说明：自己不只读过代码，还能运行、改变变量、观察结果和承认限制。

## 范围

### MVP 包含

1. 保留上游 nanoGPT 核心代码的可识别性。
2. 用一条 CLI 命令运行一个小型 Shakespeare 字符级实验。
3. 将命令、Git commit/dirty 状态、Python/平台信息、数据哈希、配置、stdout、训练指标和退出状态保存到独立 run 目录。
4. 比较两个 run 的验证 loss 和迭代速度，并显示配置差异。
5. 从结构化 run 生成静态 HTML 看板。
6. 提供初学者课程入口、项目说明、实验协议和失败记录。

### MVP 不包含

- 大规模 GPT-2 复现、云 GPU 编排或分布式训练。
- 多 Agent、RAG、长期记忆或自动修改代码。
- 为了“现代化”而重写 nanoGPT 训练循环。
- 不可重现的手工美化指标。

## 用户公共边界

```bash
python -m learning_lab run --name baseline --config config/learning_lab/cpu_baseline.py
python -m learning_lab compare experiments/runs/baseline experiments/runs/context-128
python -m learning_lab dashboard experiments/runs --output docs/dashboard/index.html
```

测试只通过这些 CLI 行为及其产物验证，不绑定内部函数实现。

## Run 产物协议

```text
experiments/runs/<name>/
├── manifest.json       # 命令、环境、Git 状态、数据哈希、时间、退出码
├── config.py          # 本次运行的配置快照
├── stdout.log         # 原始输出
├── metrics.jsonl      # 从 stdout 提取的指标事件
├── summary.json       # 最终可比较摘要
└── checkpoint/        # nanoGPT 输出，不提交 Git
```

Run 名称只允许小写字母、数字和单个连字符分隔；已存在的 run 不被覆盖。启动前参数错误不创建 run；训练或 prepare 启动后的失败则保留 manifest、stdout、metrics 和 summary，不伪装成没有发生。

`compare` 与 dashboard 会从 `metrics.jsonl` 重算摘要，并核对 manifest/summary 的名称、状态和退出码。失败或不完整 run 保留在磁盘上供排错，dashboard 会列出并排除它们。`git_dirty` 记录完整工作树，`source_git_dirty` 排除 run 与 dashboard 生成物后判断源码/配置是否变化。

## 第一个对照实验

| Run | 唯一主变量 | 其他核心配置 |
| --- | --- | --- |
| `baseline` | `block_size=64` | 小型 CPU 模型、固定 seed、固定迭代数 |
| `context-128` | `block_size=128` | 与 baseline 一致 |

假设：更长上下文可能改变 validation loss，但每次迭代会更慢。第一版不预设哪个“一定更好”，只报告本次小实验的结果。

## 验收门槛

- 一个没有 PyTorch 的环境运行 CLI 时必须给出可执行错误，不吞异常。
- 成功与失败 run 都有完整原始证据。
- `compare` 只接受完整 run，缺文件时失败并说明原因。
- dashboard 不包含 run 文件中没有的数字。
- manifest 记录 Shakespeare 数据文件的 SHA-256 与大小；规范实验的 `source_git_dirty` 必须为 `false`，完整 `git_dirty` 仍如实保留。
- 单元/集成测试使用标准库 `unittest`，不为测试引入新框架。
- 至少一次真实 CPU 或 MPS 实验在本机成功并生成看板；否则 README 必须标记未验证。
