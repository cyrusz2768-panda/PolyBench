"""Offline M6 breakdown and optional read-only punctuation sensitivity check."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from polybench.baseline import load_baseline
from polybench.dataset import M6_DATASET_VERSION
from polybench.experiments import expand
from polybench.release import export, replay
from polybench.scoring import score

ROOT = Path(__file__).resolve().parents[1]


def load(name, plan):
    data = json.loads((ROOT / "m6" / f"{name}.json").read_text(encoding="utf-8"))
    if data["dataset"] != M6_DATASET_VERSION or data["source"] != "实测":
        raise ValueError("P2 分析需要 M6 原始题库版本的实测记录")
    replay(data)
    rows = data["rows"]
    keys = [(r["round_no"], r["mode"], r["question_id"], r["input_language"],
             r["target_language"]) for r in rows]
    if keys != plan or any(r["status"] == "pending" or r["attempts"] != 1 for r in rows):
        raise ValueError("M6 三轮计划不完整或顺序有变")
    return data


def breakdown(label, rows):
    statuses = Counter(r["status"] for r in rows)
    parsed = statuses["parsed"]
    correct = sum(r["correct"] is True for r in rows)
    answered = parsed + statuses["unparseable"]
    compliant = sum(r["compliant"] is True for r in rows)
    capped = sum(r["length_limit"] for r in rows)
    print(f"| {label} | {answered}/{len(rows)} | {correct} | {parsed - correct} | "
          f"{statuses['unparseable']} | {statuses['request_failed']} | {compliant} | {capped} |")


def describe(data):
    rows = [r for r in data["rows"] if r["mode"] == "base"]
    print(f"\n## {data['model']}\n")
    print("| 范围 | 回答/计划 | 正确 | 可解析但错 | 无法解析 | 请求失败 | 合规 | 触顶 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    breakdown("基础集", rows)
    for field in ("round_no", "input_language", "task", "length_limit"):
        for value in sorted({r[field] for r in rows}):
            batch = [r for r in rows if r[field] == value]
            if field == "length_limit":
                batch = [r for r in batch if r["status"] != "request_failed"]
                value = "触顶回答" if value else "未触顶回答"
            if field == "round_no":
                value = f"第 {value} 轮"
            breakdown(value, batch)
    for task in ("math", "logic", "extract", "format"):
        for lang in ("zh", "en", "ja", "fr"):
            breakdown(f"{task} · {lang}", [r for r in rows if r["task"] == task
                                           and r["input_language"] == lang])
    print("\n### 三轮状态或合规发生变化的题目\n")
    groups = defaultdict(list)
    for r in rows:
        groups[r["question_id"], r["input_language"]].append(
            (r["status"], r["correct"], r["compliant"]))
    changes = {key: seq for key, seq in groups.items() if len(set(seq)) > 1}
    print(f"共 {len(changes)}/{len(groups)} 个题目与语言组合。")
    for (qid, lang), seq in changes.items():
        states = {"parsed": "可解析", "unparseable": "无法解析", "request_failed": "请求失败"}
        descriptions = []
        for status, correct, compliant in seq:
            label = states[status]
            if status == "parsed":
                label += "、正确" if correct else "、错误"
            if compliant is not None:
                label += "、合规" if compliant else "、违规"
            descriptions.append(label)
        print(f"\n- {qid} · {lang} 三轮依次为 " + " → ".join(descriptions))
    return rows


def paired(small, qwen):
    pairs = Counter((x["correct"], y["correct"]) for x, y in zip(small, qwen)
                    if None not in (x["correct"], y["correct"]))
    print("\n## 同题、同语言、同轮均收到回答\n")
    print(f"共 {sum(pairs.values())} 对。两者都正确 {pairs[True, True]}，"
          f"仅 SmolLM2 正确 {pairs[True, False]}，仅 Qwen 正确 {pairs[False, True]}，"
          f"两者均未得分 {pairs[False, False]}。")


def sensitivity(db, name, data, samples):
    run = "real-" + name
    saved = export(db, run)
    if saved["dataset"] != data["dataset"] or saved["source"] != data["source"]:
        raise ValueError("本地批次的题库或来源与 M6 公开记录不匹配")
    public = data["rows"]
    if len(saved["rows"]) != len(public) or any(
        any(row[k] != v for k, v in original.items())
        for row, original in zip(public, saved["rows"])
    ):
        raise ValueError("本地判分与 M6 公开记录不匹配")
    outputs = db.execute("""
        SELECT question_id, input_language, round_no, output_text
        FROM requests JOIN attempts USING(request_id)
        WHERE run_id=? AND mode='base' AND task='logic' AND status='ok'
    """, (run,))
    gains = Counter()
    labels = Counter()
    groups = defaultdict(list)
    for qid, lang, n, text in outputs:
        sample = samples[qid, lang]
        text = text.strip()
        result = score(sample, text)
        if text.endswith((".", "。")) and result.status == "unparseable":
            result = score(sample, text[:-1])
            if result.status == "parsed":
                gains[lang, qid, result.correct] += 1
        if result.status == "parsed":
            labels[lang, result.normalized] += 1
            groups[n, qid].append(result.normalized)
    complete = [values for values in groups.values() if len(values) == 4]
    print(name, "逻辑题标签分布", sorted(labels.items()))
    print("逻辑题三轮一致/可判", sum(len(set(v)) == 1 for v in complete), len(complete))
    print(name, "新增可解析", sum(gains.values()), "新增正确",
          sum(count for key, count in gains.items() if key[2]))
    for key, count in sorted(gains.items()):
        print(*key, count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, help="只读复核本地 M6 逻辑标签句号")
    args = parser.parse_args()
    baseline = load_baseline(version=M6_DATASET_VERSION)
    plan = [(n, s.mode, s.question_id, s.input_language, s.target_language)
            for n in (1, 2, 3) for s in expand(baseline, "all")]
    datasets = {name: load(name, plan) for name in ("small", "qwen")}
    if args.db:
        samples = {(s.question_id, s.input_language): s for s in baseline}
        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            for name, data in datasets.items():
                sensitivity(db, name, data, samples)
        return
    print("# M6 基础集分解\n\n各维度重复使用同一批记录。合规和触顶可与其他列重叠。")
    paired(describe(datasets["small"]), describe(datasets["qwen"]))


if __name__ == "__main__":
    main()
