# M3 模型调用与请求追踪

[项目简介](README.md) · [验收清单](ROADMAP.md) · [题库与评分规范](SCORING.md)

从仓库根目录运行，使用 Python 3.9+ 标准库。无参数的 `python3 -m polybench` 仍执行离线校验。下列命令把运行记录保存在本地 `.polybench/runs.sqlite3`，也可以在每条命令末尾加同一个 `--db 路径`。

## 先离线验证恢复

```bash
python3 -m polybench run demo --stop-after 63
python3 -m polybench status demo
python3 -m polybench resume demo
python3 -m polybench resume demo
python3 -m polybench export demo > .polybench/demo.jsonl
python3 -m polybench export demo --attempts > .polybench/demo-attempts.jsonl
python3 -m unittest discover -v
```

第一次应看到 `63/160`，两次续跑都应显示 `160/160` 和 `尝试 160`。默认模拟器 `mock-v1` 固定返回 `-4%`，仅用于验证流程。两份 JSONL 各有 160 行。发生重试时，第二份还会保留中间尝试。

每个数据库内运行编号唯一，重跑实验请换新编号。`run` 会先[校验题库及复核记录](polybench/baseline.py)，一次写入完整计划，随后按轮次、题库顺序和语言顺序执行。每次独立请求只包含题干、换行和作答要求。标准答案、合规示例、解题依据与判分规则留在本地。

## 选择模型与样本

单题默认覆盖四语。下面只运行中文，做三个独立轮次，共 3 条计划请求。

```bash
python3 -m polybench run single --question math-001 --language zh --rounds 3
```

### 本地 Ollama

在本机启动 Ollama，使用默认地址 `127.0.0.1:11434`。先拉取指定标签，再调用本地模型。两个试跑命令各发起四次推理。

```bash
ollama pull smollm2:135m-instruct-q4_K_M
ollama pull qwen2.5:0.5b-instruct-q4_K_M

python3 -m polybench run small --provider ollama --model smollm2:135m-instruct-q4_K_M \
  --question math-001 --max-tokens 64 --timeout 90 --max-calls 4
python3 -m polybench run qwen --provider ollama --model qwen2.5:0.5b-instruct-q4_K_M \
  --question math-001 --max-tokens 64 --timeout 90 --max-calls 4
```

[适配器](polybench/providers.py) 从 [Ollama 模型列表](https://docs.ollama.com/api/tags) 读取完整摘要，要求指定版本标签，拒绝 `:latest`。运行期间请保持标签对应的权重不变。续跑时若摘要与原计划不一致，程序停止并提示恢复原版本。每次[对话请求](https://docs.ollama.com/api/chat)关闭流式输出，记录实际模型名、结束原因和输入输出 Token。

### OpenAI

此模式会向外部服务发送题目，可能产生费用。仅在服务端环境注入 `OPENAI_API_KEY`，不支持通过命令行传入密钥。将 `MODEL_VERSION` 设为账号可用、支持 [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create) 的具体模型快照名，需支持 `temperature` 与 `max_completion_tokens`。以下示例最多调用一次。

```bash
python3 -m polybench run remote --provider openai --model "$MODEL_VERSION" \
  --question math-001 --language zh --max-calls 1
```

请求只发往 `https://api.openai.com/v1/chat/completions`，不跟随重定向。M3 使用模拟 HTTP 响应验证这一适配器，真实连通性验收使用本地模型。

## 调用限制与失败处理

| 选项 | 默认值 | 规则 |
| --- | --- | --- |
| `--rounds` | 1 | 每轮重新提问。省略题号和语言时每轮 160 条 |
| `--temperature`、`--max-tokens` | 0、128 | 温度 0–2，单次生成上限 1–32768 Token |
| `--timeout` | 30 | 网络连接和读写操作的超时秒数，大于 0 且不超过 600 |
| `--max-retries` | 2 | 每条请求最多额外尝试 0–10 次，仍受批次总量限制 |
| `--rpm` | 真实 60，模拟 0 | 单次运行内按 60/RPM 秒间隔发起请求，重试和续跑沿用。仅模拟允许 0 表示不限速 |
| `--max-input-chars` | 4096 | 按字符计入题干、换行和指令，任一超限即拒绝整批 |
| `--max-calls` | 真实 4，模拟 200 | 该编号累计的模型尝试上限，含失败、中断及重试。计划数超限会在调用前拒绝 |
| `--stop-after` | 不暂停 | 仅本次进程执行指定次数的尝试后退出，可用于 `run` 或 `resume` |

例如，四语试跑的上限为 4 时，每条分配一次，无法重试。上限为 6 时，整批额外共享两次重试。基础集一轮设置 180 时，会先为 160 条都保留首次尝试机会，最多额外重试 20 次。不同编号独立计数，费用预算还需结合实际用量和服务价格核定。

- 超时、HTTP 429、服务端 5xx 和网络异常可重试。重试按 1、2、4 秒递增至最多 30 秒，与限速间隔取较大值，从上次发起时间算起。其他 HTTP 错误、无效响应直接记为最终失败。
- 发送前持久化 `in_flight`，结束后写入耗时和结果。若进程崩溃，`resume` 将未完成的尝试标为 `interrupted`，额度允许时再试。远端可能已处理过这次请求，无法保证只计费一次。
- `resume` 直接读取原输入和配置，仅处理尚无最终记录的请求。已结束的失败也会跳过。一个库同时只允许一个运行器写入，`status` 和 `export` 可并行只读访问。运行中请保留同目录的锁文件。
- `run` 和 `resume` 在已有最终失败时返回退出码 1，配置或读写错误返回 2，键盘中断返回 130。正常完成或按计划暂停返回 0。

## 读取 SQLite

| 表或视图 | 主要字段与用途 |
| --- | --- |
| `runs` | `run_id`、创建时间、题库版本、服务、请求模型、模型摘要、生成参数及各项限制 |
| `requests` | `request_id`、题号与题目摘要、任务、模式、输入和目标语言、轮次、输入全文。保留未执行项，用于核对计划覆盖率 |
| `attempts` | 每次尝试的序号、起始时间（Unix 秒）、耗时（毫秒）、状态、HTTP 状态码、服务返回模型名、输出、结束原因和 Token 用量。缺失用量存为 NULL |
| `trace` | 三表关联，每次尝试一行，含失败和中断。导出时加 `--attempts` |
| `final_results` | 只保留 `is_final = 1`。唯一索引保证每条计划至多一个最终结果，供后续判分和默认导出使用 |

下面的查询按计划核对结束数与收到回答数，避免把重试算成独立轮次。

```sql
SELECT r.run_id, COUNT(*) AS planned, COUNT(f.request_id) AS finished,
       COUNT(CASE WHEN f.status = 'ok' THEN 1 END) AS received
FROM requests AS r LEFT JOIN final_results AS f USING (request_id)
GROUP BY r.run_id;
```

`status = 'ok'` 表示收到了文本。还需查看 `finish_reason`，例如 `length` 表示触及长度限制。内容正确性和约束合规性由评分器另行判断。最终失败的输出为 NULL。

**本地记录保护**　控制台只打印进度与状态统计，错误响应体、异常原文和认证头不入库。输入疑似含密钥时取消整批，输出、返回模型名和结束原因在落库前屏蔽当前密钥及常见 Bearer、sk- 凭据，导出时再次检查。自动脱敏无法识别任意个人信息。请将数据库、原始日志和导出留在已忽略的 `.polybench/` 内，分享前单独复核。
