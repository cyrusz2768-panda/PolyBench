# 模型调用、请求追踪与离线判分

[项目简介](README.md) · [分支与审查流程](ROADMAP.md#分支与审查流程) · [验收清单](ROADMAP.md) · [题库与评分规范](SCORING.md)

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

## 对照实验与离线报告

只需添加 `--mode`。默认 `base` 保留原来的 160 条计划。下表列出一个模型每轮、不筛题时的[完整设计](polybench/experiments.py)。

| 模式 | 计划 | 保持不变的条件 |
| --- | ---: | --- |
| `base` | 160 | 每题四语各一条，输入与目标语言相同 |
| `switch` | 16 | `math-001` 每种题干语言配 1 条同语对照和 3 条跨语实验。只替换指令中的目标语言名称，都要求用一个完整句子说明方向和百分比 |
| `mixed` | 8 | 四类任务各取第 1 题，逐句对齐中文对照与四语混合题。事实、顺序、求解目标和中文输出要求相同。数学题两侧都给出原价 100 元 |
| `all` | 184 | 三种模式共用同一运行的模型、题库、参数和限制，分别判分 |

`--question` 筛选题号。`--language` 筛选基础或对照题干的语言，保留整组配对。混合题的对照为中文，指定其他语言时不选混合题。选择结果为空或计划超出 `--max-calls` 时，整批在连接前退出。

```bash
python3 -m polybench run paired --mode all --rounds 2 --max-calls 368
python3 -m polybench report paired
python3 -m polybench report paired --json > .polybench/paired.json
python3 -m polybench run switch-zh --mode switch --language zh
python3 -m polybench run mixed-logic --mode mixed --question logic-001
python3 -m polybench report switch-zh mixed-logic
```

`report` 只读数据库，不连接模型，可读取 M3 留下的运行和未完成计划。每个编号单独统计。评分前核对题库版本、题目摘要、模式、语言和输入全文。同一运行若返回多个实际模型版本，程序拒绝合并。模型和参数相同的独立编号也不会互相补轮次。各指标和分母见[评分规范](SCORING.md#运行报告的统计口径)。

### 从错误找到原回答

`report --json` 输出数组，每个运行一项。保留 `run` 中的配置、`actual_model` 和 `scoring_version`。比例和延迟包含 `numerator`、`denominator` 和 `value`。零分母时 `value` 为 `null`。

| 字段 | 内容 |
| --- | --- |
| `rounds` | 每轮按模式以及基础、对照、实验分别汇总，含可判定题组、重试、最终失败和 Token 统计 |
| `comparisons` | 每轮切换与混合的配对结果。`pairs` 记录对照和实验的请求编号，以及 `same`、`divergent` 或 `undetermined` |
| `repeats` | 各模式、各组跨轮稳定率和覆盖率 |
| `cases` | 每条计划一项，含最终尝试号、判分状态、规范化答案、内容和合规判定、组别、错误标签。百分数输出精确十进制字符串 |
| `archive` | 各类错误和待复核项对应的 `request_id` 列表。用同一数据库的 `export` 按编号查看输入与回答，追加 `--attempts` 追踪重试 |

例如，下面的命令只列出切换题中语言待复核的编号及脱敏回答。

```bash
python3 -m polybench export paired > .polybench/paired.jsonl
python3 - <<'PY'
import json
from pathlib import Path

report, = json.loads(Path(".polybench/paired.json").read_text(encoding="utf-8"))
pending = set(report["archive"]["needs_review"])
for line in Path(".polybench/paired.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row["request_id"] in pending:
        print(row["request_id"], row["target_language"], row["output_text"])
PY
```

### 追加人工复核

仅对已收到回答的切换实验及其同语对照开放。下面从模拟报告中取出第一条待复核请求。确认回答仅为 `-4%` 后，可记录无法判断语言的原因。

```bash
request_id=$(python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["archive"]["needs_review"][0])' < .polybench/paired.json)
python3 -m polybench review paired "$request_id" --language unknown --format fail \
  --reason "仅有百分数，没有完整句，无法判断语言"
python3 -m polybench report paired --json > .polybench/paired-reviewed.json
```

`--language` 填实际语言，四语之外用 `other`，仍不确定用 `unknown`。`--format pass` 表示完整句、方向及百分比均符合要求，否则用 `fail`。省略 `--percent` 时沿用自动解析值。例如原文为 “Le tarif a chuté de 3 %.” 时，可填写 `--language fr --format pass --percent -3`，说明句中表达下降 3% 的依据。

每条复核独立填写，最新一条生效。依据不能为空，请勿包含密钥和个人信息。重新生成报告后，`cases` 中的 `automatic` 和 `reviews` 可回查原判和该判分版本的历次记录。原始请求与回答保持不变。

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
| `--rounds` | 1 | 每轮重新提问。默认基础模式每轮 160 条，全部模式每轮 184 条 |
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
| `final_results` | 只保留 `is_final = 1`。唯一索引保证每条计划至多一个最终结果，供判分和默认导出使用 |
| `reviews` | 按请求、最终尝试与评分版本追加人工复核，保存时间、实际语言、格式、可选百分数与依据 |

下面的查询按计划核对结束数与收到回答数，避免把重试算成独立轮次。

```sql
SELECT r.run_id, COUNT(*) AS planned, COUNT(f.request_id) AS finished,
       COUNT(CASE WHEN f.status = 'ok' THEN 1 END) AS received
FROM requests AS r LEFT JOIN final_results AS f USING (request_id)
GROUP BY r.run_id;
```

`status = 'ok'` 表示收到了文本。还需查看 `finish_reason`，例如 `length` 表示触及长度限制。内容正确性和约束合规性由评分器另行判断。最终失败的输出为 NULL。

**本地记录保护**　控制台只打印进度与状态统计，错误响应体、异常原文和认证头不入库。输入疑似含密钥时取消整批，输出、返回模型名和结束原因在落库前屏蔽当前密钥及常见 Bearer、sk- 凭据，导出时再次检查。自动脱敏无法识别任意个人信息。请将数据库、原始日志和导出留在已忽略的 `.polybench/` 内，分享前单独复核。

## 交互仪表盘

在仓库根目录使用 Python 3.9–3.12 独立环境。命令行评测仍只需标准库。

```bash
python3 -m venv .polybench/dashboard-env
source .polybench/dashboard-env/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

内置演示在内存 SQLite 中用当前题库和 mock-v1 生成两轮 368 条请求。无需密钥，回答恒为 -4%，耗时随本机变化。选择「本地 SQLite」只读打开默认运行库。其他路径可在启动前设置 `export POLYBENCH_DB=.polybench/m4.sqlite3`。模拟运行标为示例，其他服务标为实测。页面不会调用外部模型。

1. 在侧栏选择模型、运行和模式。切换、混合分别查看实验或对照。后续筛选仅列出匹配上游条件的选项。
2. 选择基础、第 1 轮，点击中文行数学列。内置示例准确率应为 1/10。选择案例类型和请求，展开四语题干与尝试记录。点击「返回热力图」保留原筛选。
3. 侧栏导出当前范围的 JSON。总览包含各单元格，详情只含该格。案例类型仅用于浏览，不改变导出分母。导出排除回答、题干、复核备注等自由文本。分享前请复查模型名和运行编号。页面脱敏范围与命令行相同。
4. 运行 `python -m unittest discover -v`。[仪表盘测试](tests/test_dashboard.py)把数学标准值加入临时表，用 SQL 对固定百分比回答独立复算并对照导出，另从 Streamlit 入口点击同一格和返回。

准确率按收到的回答统计。四语一致率与配对指标引用筛选请求关联的同轮完整题组或配对，稳定率只比较所选轮次。单轮时稳定率无数据。详细分母见[评分规范](SCORING.md#运行报告的统计口径)。

## P4 只读重评分

从项目根目录执行。前两条需要本地 M6 原库，输出含版本、规则轨迹和统计，按计划行序定位，不含自由回答。请使用已完成且无并发写入的运行。新建 m2.2 运行可替换路径与运行编号，历史运行保留 m2.1。

```bash
python3 -m polybench.rescore .polybench/m6-local.sqlite3 real-qwen --scoring m4.1
python3 -m polybench.rescore .polybench/m6-local.sqlite3 real-qwen --scoring m4.2
python3 -m results.p4.compare | diff - results/p4/metrics.csv
```

最后一条仅需公开仓库。查看[原库比对命令](results/p4/README.md)与[私有复核表操作](results/p4/review_protocol.md)。重评分无需模型服务，不修改数据库、历史覆盖或默认仪表盘。
