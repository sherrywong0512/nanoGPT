# nanoGPT Learning Lab 实施计划

## 最小垂直切片

1. **Run 证据链**
   - 先写 CLI 集成测试，确认一个假 trainer 的 stdout 能变成 run 产物。
   - 实现最小 `run`。
   - 验证失败 trainer 仍保留证据。
2. **Compare 证据链**
   - 先写两个 fixture run 的 CLI 对比测试。
   - 实现配置差异、最终 val loss 和迭代时间对比。
3. **Dashboard 证据链**
   - 先写生成 HTML 的 CLI 测试。
   - 实现无外部 JavaScript 依赖的静态看板。
4. **真实 nanoGPT 基线**
   - 增加两个只差 `block_size` 的小型配置。
   - 创建项目虚拟环境，安装必需依赖。
   - 运行基线、对照和 dashboard。
5. **教学与作品集交付**
   - 整合既有交互课程，明确标注来源和与当前 fork 的边界。
   - 重写 README 首屏，保留上游归属和废弃声明。
   - 写实验报告、局限、学习日志和面试讲稿。

## 最终检查

```bash
python -m unittest discover -s tests -v
python -m learning_lab --help
python -m learning_lab compare experiments/runs/baseline experiments/runs/context-128
python -m learning_lab dashboard experiments/runs --output docs/dashboard/index.html
```

真实训练命令使用项目 `.venv` 中的 Python，在安装 PyTorch 后执行。

