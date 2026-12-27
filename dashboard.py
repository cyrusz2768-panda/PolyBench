"""Launch with python -m streamlit run dashboard.py from the repository root."""

import os
import sqlite3
from contextlib import closing, nullcontext

import plotly.graph_objects as go
import streamlit as st

from polybench import dashboard as dash, report, storage
from polybench.baseline import load_baseline
from polybench.experiments import expand
from polybench.metrics import summarize_requests
from polybench.providers import redact, redact_fields

MODES = {"base": "基础", "switch": "语言切换", "mixed": "混合输入"}
TASKS = {"math": "数学", "logic": "逻辑", "extract": "抽取", "format": "格式"}
LANG = {"zh": "中文", "en": "英语", "ja": "日语", "fr": "法语", "mixed": "四语混合"}


def rate(stat):
    return "无数据" if stat["value"] is None else f'{stat["value"]:.1%}'


def indicators(stats):
    labels = {"accuracy": "准确率", "compliance": "指令遵循率", "coverage": "回答覆盖率",
              "consistency": "四语一致率", "group_coverage": "题组覆盖率",
              "agreement": "配对相同比例", "pair_coverage": "配对覆盖率", "stability": "重复稳定率"}
    for col, key in zip(st.columns(6), [k for k in labels if k in stats]):
        stat = stats[key]
        col.metric(labels[key], rate(stat))
        col.caption(f'{stat["numerator"]} / {stat["denominator"]}')
    latency = stats["latency_ms"]
    ms = f'{latency["value"]:.3f} ms' if latency["denominator"] else "无数据"
    repeated = stats["repeat_coverage"]
    st.caption(f'计划 {stats["planned"]} · 已回答 {stats["received"]} · 请求失败 {stats["failed"]} · '
               f'待完成 {stats["pending"]} · 重试 {stats["retries"]} · '
               f'平均延迟 {ms}（{latency["denominator"]} 条）')
    st.caption(f'准确率与遵循率只计筛选内的回答。一致性与配对使用同轮完整题组。'
               f'稳定率只比较所选轮次（至少两轮），重复样本覆盖 '
               f'{repeated["numerator"]} / {repeated["denominator"]}。')


def heatmap(groups):
    tasks = list(dict.fromkeys(t for _, t in groups))
    languages = list(dict.fromkeys(l for l, _ in groups))
    columns = st.columns(1 + len(tasks))
    for column, task in zip(columns[1:], tasks):
        column.write("**" + TASKS[task] + "**")
    styles = []
    for lang in languages:
        columns = st.columns(1 + len(tasks))
        columns[0].write(LANG[lang])
        for column, task in zip(columns[1:], tasks):
            if (lang, task) not in groups:
                column.write("—")
                continue
            stat = summarize_requests(groups[lang, task])["accuracy"]
            key = f"cell_{lang}_{task}"
            value = stat["value"]
            color = "#e2e8f0" if value is None else "rgb({},{},{})".format(
                round(255 - 185 * value), round(224 - 23 * value), round(188 - 12 * value))
            styles.append(f".st-key-{key} button {{background:{color};color:#102b39;"
                          "min-height:4rem;border:1px solid transparent}"
                          f".st-key-{key} button:hover {{border-color:#075985}}"
                          f".st-key-{key} button:focus-visible {{outline:3px solid #075985}}")
            if column.button(f'{LANG[lang]} · {TASKS[task]}  \n{rate(stat)} · '
                             f'{stat["numerator"]} / {stat["denominator"]}',
                             key=key, use_container_width=True, help=LANG[lang] + " · " + TASKS[task]):
                return lang, task
    st.markdown("<style>" + "".join(styles) + "</style>", unsafe_allow_html=True)
    errors = summarize_requests([c for group in groups.values() for c in group])["errors"]
    if errors:
        st.subheader("错误分布")
        st.caption("同一请求可以有多种错误。")
        fig = go.Figure(go.Bar(x=list(errors.values()), y=[report.ERRORS[e] for e in errors],
                               orientation="h", marker_color="#159889", text=list(errors.values())))
        fig.update_layout(height=100 + 38 * len(errors), margin=dict(t=5, b=15, l=15, r=15))
        st.plotly_chart(fig, use_container_width=True)


def evidence(case):
    row = case.row
    status = {"pending": "待完成", "request_failed": "请求失败", "unparseable": "解析失败"}
    verdict = status.get(case.score.status, "正确" if case.score.correct else "错误")
    if case.score.compliant is not None:
        verdict += " · 合规" if case.score.compliant else " · 违规"
    st.text(f'#{row["request_id"]} · {row["input_language"]} → {row["target_language"]} · {verdict}')
    if row["output_text"] is not None:
        st.text(redact(row["output_text"]) or "（空回答）")


def browse(db, cases, run_cases, comparisons, dataset_version):
    errors = sorted({e for c in cases for e in c.errors})
    choice = st.selectbox("案例类型", (["失败或待复核"] if errors else []) + ["全部"] + errors,
                          format_func=lambda e: report.ERRORS.get(e, e))
    items = {c.row["request_id"]: c for c in cases if choice == "全部" or
             (choice == "失败或待复核" and c.errors) or choice in c.errors}

    def label(i):
        r = items[i].row
        return f'#{i} · {r["question_id"]} · 第 {r["round_no"]} 轮 · {r["input_language"]} → {r["target_language"]}'

    case = items[st.selectbox("请求", list(items), format_func=label)]
    row = case.row
    base = [s for s in load_baseline(version=dataset_version) if s.question_id == row["question_id"]]
    sample = next(s for s in expand(base, row["mode"]) if s.input_language == row["input_language"]
                  and s.target_language == row["target_language"])
    left, right = st.columns(2)
    left.subheader("实际输入")
    left.text(row["input_text"])
    right.subheader("脱敏回答")
    right.text((redact(row["output_text"]) or "（空回答）") if row["output_text"] is not None else "未收到回答")
    right.text("标准答案示例　" + sample.accepted_answer)
    right.text(sample.rationale)
    st.write(" · ".join(report.ERRORS[e] for e in case.errors) or case.score.status)
    details = {"规则": sample.scorer, "判定": report._decision(case.decision),
               "题组": case.group, "人工复核": case.reviews}
    if case.automatic:
        details["自动判定"] = report._decision(case.automatic)
    st.json(redact_fields(details))
    related = {c.row["request_id"]: c for c in run_cases
               if c.row["round_no"] == row["round_no"] and c.row["question_id"] == row["question_id"]}
    by_language = {c.row["input_language"]: c for c in related.values() if c.arm == "base"}
    with st.expander(f'四语基础题干与回答 · {row["question_id"]} · 第 {row["round_no"]} 轮'):
        for s in base:
            st.text(LANG[s.input_language] + "　" + s.prompt)
            if s.input_language in by_language:
                evidence(by_language[s.input_language])
            else:
                st.text("本轮未安排该语言的基础请求")
    if case.arm != "base":
        with st.expander("同轮对照与实验"):
            for group in comparisons:
                for pair in group["pairs"]:
                    if pair[case.arm] == row["request_id"]:
                        st.caption({"same": "答案相同", "divergent": "答案分歧",
                                    "undetermined": "无法判定"}[pair["status"]])
                        for arm, title in (("control", "对照"), ("treatment", "实验")):
                            st.caption(title)
                            evidence(related[pair[arm]])
    with st.expander("请求追踪"):
        if db is None:
            st.json({k: row[k] for k in ("request_id", "attempt_no", "status", "actual_model", "elapsed_ms")})
        else:
            for attempt in db.execute("""SELECT request_id, attempt_no, started_at, elapsed_ms,
                    status, http_status, actual_model, finish_reason, input_tokens, output_tokens, is_final
                    FROM attempts WHERE request_id=? ORDER BY attempt_no""", (row["request_id"],)):
                st.json(redact_fields(dict(attempt)))


def reset():
    st.session_state.cell = None


def show(db, *, locked, local=False):
    if db is not None:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
    if locked:
        result = dash.readonly_demo(db)
        runs = [result[0]]
    else:
        runs = list(db.execute("SELECT * FROM runs ORDER BY created_at DESC"))
    if not runs:
        st.info("数据库暂无运行记录")
        return
    pick = st.sidebar.selectbox
    if db is None:
        model, name = runs[0]["model"], runs[0]["run_id"]
    else:
        model = pick("模型", sorted({r["model"] for r in runs}), format_func=redact)
        name = pick("运行编号", [r["run_id"] for r in runs if r["model"] == model], format_func=redact)
    run, actual, run_cases, metrics = result if locked else report.evaluate(db, name)
    if not run_cases:
        st.info("本批次没有计划请求")
        return
    st.title("跨语言一致性")
    source = "离线示例 · 固定回答 −4%，不代表模型能力" if run["provider"] == "mock" else "实测记录"
    st.text(f'{source}　｜　{redact(actual or model)} · {redact(name)} · '
            f'题库 {run["dataset_version"]} · 评分 {report.SCORING_VERSION}')
    if db is None:
        st.sidebar.caption(f"模拟数据 · demo.json · {dash.DEMO_SHA256[:12]}")
        st.caption("两轮共 368 条模拟记录。页面和下载均不含实测结果，浏览不会调用模型。")
    mode = pick("模式", list(dict.fromkeys(c.row["mode"] for c in run_cases)), format_func=MODES.get)
    cases = [c for c in run_cases if c.row["mode"] == mode]
    if mode != "base":
        arm = pick("分组", ["treatment", "control"], format_func=lambda a: "实验" if a == "treatment" else "对照")
        cases = [c for c in cases if c.arm == arm]
    for key, title, mapping in [("task", "任务", TASKS), ("input_language", "输入语言", LANG),
                                ("target_language", "目标语言", LANG), ("round_no", "轮次", {})]:
        options = sorted({c.row[key] for c in cases})
        selected = pick(title, ["全部"] + options, format_func=lambda v, labels=mapping: labels.get(v, str(v)))
        if selected != "全部":
            cases = [c for c in cases if c.row[key] == selected]
    if not cases:
        st.info("没有匹配请求")
        return
    scope = (local, model, name, tuple(c.row["request_id"] for c in cases))
    if st.session_state.get("scope") != scope:
        reset()
        st.session_state.scope = scope
    groups = dash.cells(cases)
    cell = st.session_state.cell
    if cell:
        st.button("← 返回热力图", on_click=reset)
        st.subheader(LANG[cell[0]] + " · " + TASKS[cell[1]])
        cases = groups[cell]
    comparisons = metrics["comparisons"]
    indicators(dash.summarize(cases, comparisons))
    st.sidebar.download_button("导出当前范围 · 脱敏 JSON", dash.export(run, actual, cases, comparisons),
                               "polybench.json", "application/json")
    if cell:
        browse(db, cases, run_cases, comparisons, run["dataset_version"])
    else:
        st.subheader("输入语言 × 任务")
        st.caption("点击色块查看案例 · 准确率及正确数 / 回答数　　橙色 0% → 青色 100% · 灰色无回答")
        selected = heatmap(groups)
        if selected:
            st.session_state.cell = selected
            st.rerun()


def main():
    """Local and Docker entrypoint. The public app never selects a database."""
    st.set_page_config(page_title="PolyBench · 评测仪表盘", layout="wide")
    st.sidebar.title("PolyBench")
    locked = os.getenv("POLYBENCH_DEMO_ONLY") == "1"
    local = not locked and st.sidebar.radio("数据来源", ["内置演示", "本地 SQLite"]) == "本地 SQLite"
    try:
        if locked:
            st.sidebar.caption("只读离线演示")
            snapshot = os.getenv("POLYBENCH_DEMO_PATH")
            source = storage.database(snapshot) if snapshot else nullcontext(None)
        elif local:
            source = storage.database(os.getenv("POLYBENCH_DB", ".polybench/runs.sqlite3"))
        else:
            source = closing(dash.demo())
        with source as connection:
            show(connection, locked=locked, local=local)
    except (sqlite3.Error, OSError, ValueError, KeyError, TypeError) as exc:
        if locked:
            st.error("无法验证演示快照，请检查模拟数据版本和完整性。")
        elif isinstance(exc, ValueError):
            st.error(redact(str(exc)))
        else:
            st.error("无法读取运行库，请检查 POLYBENCH_DB 路径和数据库结构。")


if __name__ == "__main__":
    main()
