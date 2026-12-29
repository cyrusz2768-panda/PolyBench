# P4 · 四语评分器离线验证

**结论**　采用 m4.2 候选规则后，Qwen 基础集可解析回答从 272/480 增至 335/480，SmolLM2 从 45/471 降至 33/471。两版共同可判的样本上，内容对错没有翻转。当前证据只能支持规则覆盖变化。人工对照尚未完成，保留 m4.1 为默认版本。

[新旧对照与分母](comparison.md) · [失败原因](error_taxonomy.md) · [复核规范](review_protocol.md) · [分层统计](metrics.csv) · [评分实现](../../polybench/rescore.py)

## 实验边界

- 基线 `0d89c76`，Python 3.9.6。修改前 83 项测试通过，M6、P2 逐字复算一致，P3 通过。候选实现 `bfef8e0`。原有 83 项全部保留，新增 15 项，合计 98 项通过。
- 两个 Ollama 模型各三轮，使用 M6 原题库 m2.1 和同一批回答。1,104 条计划，1,095 条收到回答，9 条 HTTP 500，零重试。无新推理。每次只读重算检查计划顺序、题目摘要、完整输入、模型及其摘要、参数、HTTP 状态、长度标志与旧版归档逐条判分。原库执行前后 SHA-256 相同。
- 独立复核 P2 时仅从整段逻辑回答去掉一个句号，重新匹配标签并重组四语题。Qwen 基础集中英文各恢复 30 条，法语 6 条。每轮 2/40 → 12/40 组可判，1/2 → 1/12 一致。最终候选另收紧 JSON 解析，结果见对照。未将 m2.2 的日语修订套用于 M6。
- 历史基准见 [M6](../m6/tables.md) 与 [P2](../p2/tables.md)。M8 仍使用原有 m2.1 模拟快照和 m4.1。复验覆盖 Streamlit 只读入口、归档日语案例、热力图下钻和下载、模拟包复算，以及隔离 Docker 只读容器的 368 条模拟记录和健康检查。未改动线上配置或重新部署。
- 112 条本地样本待人审。规则会遗漏可理解的回答，尤其是切换句、带说明的 JSON 和复杂计算。新增可判的样本也可能答错。结果不能说明模型能力、评分器与人类的一致性或语言公平性已有提升。

## 复算

在仓库根目录执行。公开包只含顺序号、版本、判定标志、题内等价类与诊断信号。等价类只在同一模型、同一题号、同一版本内比较，不能跨版比较数字编号。仅公开材料可复算分母和差异，无法重新提取原文答案。

```bash
python3 -m results.m6.summary | diff - results/m6/tables.md
python3 -m results.p2.analysis | diff - results/p2/tables.md
python3 -m results.p3.validate
python3 -m polybench.release replay demo.json
python3 -m results.p4.compare | diff - results/p4/metrics.csv
python3 -m unittest discover -v
```

持有本地 M6 原库时，以下命令从原文重新判分。两次 diff 预期均为空。私有表单的生成命令见[复核规范](review_protocol.md)。

```bash
python3 -m results.p4.compare --db .polybench/m6-local.sqlite3 --sanitized | diff - results/p4/paired.jsonl
python3 -m results.p4.compare --db .polybench/m6-local.sqlite3 | diff - results/p4/metrics.csv
```

**验收状态**　软件与离线复算通过，规则可接受性待人工决定。若调整候选规则，保留本次配对文件和版本记录，另存新版本再比较。通过人工验证前不切换默认值。
