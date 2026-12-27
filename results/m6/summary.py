"""Recompute the M6 tables from the two text-free public files."""

import json
from pathlib import Path
from statistics import mean

from polybench.baseline import load_baseline
from polybench.dataset import M6_DATASET_VERSION
from polybench.experiments import expand
from polybench.release import replay


def ratio(metric):
    return f"{metric['numerator']}/{metric['denominator']}" if metric["denominator"] else "—"


def render(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["dataset"] != M6_DATASET_VERSION:
        raise ValueError("M6 报告需要原始题库版本")
    stats = replay(data)
    rows = data["rows"]
    plan = expand(load_baseline(version=M6_DATASET_VERSION), "all")
    expected = [(n, s.mode, s.question_id, s.input_language, s.target_language)
                for n in (1, 2, 3) for s in plan]
    actual = [(r["round_no"], r["mode"], r["question_id"], r["input_language"], r["target_language"])
              for r in rows]
    if actual != expected or data["source"] != "实测" or any(
            r["status"] == "pending" or r["attempts"] != 1 for r in rows):
        raise ValueError("需要完整的三轮实测记录，每条恰好一次尝试")
    print(f"\n## {data['model']}\n")
    print(f"模型摘要 `{data['model_digest']}`\n")
    print("| 轮 | 模式 | 组别 | 回答/计划 | 正确/回答 | 合规/回答 | 解析失败 | 触顶 | 平均毫秒 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for item in stats["rounds"]:
        n, mode, arm = (item[k] for k in ("round_no", "mode", "arm"))
        batch = [r for r in rows if r["round_no"] == n and r["mode"] == mode and r["arm"] == arm]
        if len(batch) != item["planned"]:
            raise ValueError("分组不匹配")
        capped = sum(r["length_limit"] for r in batch)
        print(f"| {n} | {mode} | {arm} | {ratio(item['coverage'])} | {ratio(item['accuracy'])} | "
              f"{ratio(item['compliance'])} | {item['errors'].get('unparseable', 0)} | "
              f"{capped} | {item['latency_ms']['value']:.1f} |")
    print("\n| 轮 | 模式 | 一致/可判 | 可判/计划 |")
    print("|---|---|---:|---:|")
    for item in stats["rounds"] + stats["comparisons"]:
        if "consistency" in item:
            agreement, coverage = item["consistency"], item["group_coverage"]
        elif "agreement" in item:
            agreement, coverage = item["agreement"], item["pair_coverage"]
        else:
            continue
        print(f"| {item['round_no']} | {item['mode']} | {ratio(agreement)} | {ratio(coverage)} |")
    print("\n| 模式 | 组别 | 三轮稳定/可判 | 可判/计划 |")
    print("|---|---|---:|---:|")
    for item in stats["repeats"]:
        print(f"| {item['mode']} | {item['arm']} | {ratio(item['stability'])} | {ratio(item['repeat_coverage'])} |")
    print("\n| 基础集语言 | 正确/回答 | 回答/计划 | 合规 | 触顶 | 平均毫秒 |")
    print("|---|---:|---:|---:|---:|---:|")
    for lang in ("zh", "en", "ja", "fr"):
        batch = [r for r in rows if r["mode"] == "base" and r["input_language"] == lang]
        ok = [r for r in batch if r["status"] in ("parsed", "unparseable")]
        print(f"| {lang} | {sum(r['correct'] for r in ok)}/{len(ok)} | {len(ok)}/{len(batch)} | "
              f"{sum(r['compliant'] for r in ok)} | {sum(r['length_limit'] for r in ok)} | "
              f"{mean(r['elapsed_ms'] for r in ok):.1f} |")
    failed = [r for r in rows if r["status"] == "request_failed"]
    print(f"\n共失败 {len(failed)} 次，触顶 {sum(r['length_limit'] for r in rows)} 次。"
          f"成功回答累计输入 {sum(r['input_tokens'] or 0 for r in rows)} Token，"
          f"输出 {sum(r['output_tokens'] or 0 for r in rows)} Token。")
    if failed:
        print()
    for row in failed:
        print(f"- 第 {row['round_no']} 轮 {row['mode']} {row['question_id']} "
              f"{row['input_language']} → {row['target_language']}，HTTP {row['http_status']}")


if __name__ == "__main__":
    print("# 三轮实测明细")
    for name in ("small.json", "qwen.json"):
        render(Path(__file__).with_name(name))
