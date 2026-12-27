"""Verify P3's two reviewed snapshots and reproduce the per-language audit CSV."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from polybench.baseline import load_baseline
from polybench.dataset import DATASET_DIRS, strict_json
from polybench.experiments import expand

HERE = Path(__file__).resolve().parent
BEFORE, AFTER = "m2.1", "m2.2"
PROMPTS = {
    "math-001", "math-002", "math-004", "math-010",
    "logic-005", "logic-006", "logic-008",
    "extract-004", "extract-006",
    "format-002", "format-003", "format-007", "format-008",
}


def audit():
    before = load_baseline(version=BEFORE)
    after = load_baseline(version=AFTER)
    manifest = strict_json((DATASET_DIRS[AFTER] / "reviews.json").read_text(encoding="utf-8"))
    if manifest["method"] != "ai":
        raise ValueError("P3 复核方式与归档记录不符")
    if len(before) != 160 or len(after) != 160:
        raise ValueError("两个快照均须包含 160 条基础样本")

    rows = []
    prompts = set()
    instructions = {}
    unchanged = ("question_id", "input_language", "task", "scorer", "reference",
                 "accepted_answer", "rationale")
    for old, new in zip(before, after):
        qid, lang = new.question_id, new.input_language
        for field in unchanged:
            if getattr(old, field) != getattr(new, field):
                raise ValueError(f"{qid}/{lang} 的 {field} 与原版不符")
        prompt_changed = old.prompt != new.prompt
        instruction_changed = old.instruction != new.instruction
        if prompt_changed != (lang == "ja" and qid in PROMPTS):
            raise ValueError(f"{qid}/{lang} 题干变更与清单不符")
        if prompt_changed:
            prompts.add(qid)
        if instruction_changed != (lang == "ja"):
            raise ValueError(f"{qid}/{lang} 指令变更与清单不符")
        if instruction_changed:
            pair = (old.instruction, new.instruction)
            if instructions.setdefault(new.task, pair) != pair:
                raise ValueError(f"{qid} 的日语指令与同类题目不一致")
        review = manifest["questions"][qid]
        rows.append({
            "dataset_version": new.dataset_version, "question_id": qid, "task": new.task,
            "language": lang, "method": manifest["method"], "status": review["status"],
            "prompt_changed": str(int(prompt_changed)),
            "instruction_changed": str(int(instruction_changed)),
            "prompt": new.prompt, "instruction": new.instruction,
            "group_notes": review["notes"], "question_sha256": new.question_sha256,
        })
    if prompts != PROMPTS or len(instructions) != 4:
        raise ValueError("修订清单缺少题干或共用指令")

    old_plan, new_plan = expand(before, "all"), expand(after, "all")
    if len(old_plan) != 184 or len(new_plan) != 184:
        raise ValueError("每轮应有 184 条请求")
    changes = Counter()
    for old, new in zip(old_plan, new_plan):
        key = ("mode", "question_id", "input_language", "target_language")
        if any(getattr(old, field) != getattr(new, field) for field in key):
            raise ValueError(f"{new.question_id} 的实验计划有变")
        if old.request_text != new.request_text:
            changes[new.mode, new.input_language] += 1
    if changes != {("base", "ja"): 40, ("switch", "ja"): 4}:
        raise ValueError(f"实际请求变化超出 P3 范围：{changes}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="将重新生成的 CSV 写到标准输出")
    args = parser.parse_args()
    rows = audit()
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    with (HERE / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    if len(saved) != len(rows):
        raise ValueError(f"review.csv 缺行或多行，实际 {len(saved)} 条")
    for expected, actual in zip(rows, saved):
        if expected != actual:
            raise ValueError(f"review.csv 与题库不符：{expected['question_id']}/{expected['language']}")
    print("m2.1 → m2.2：40 题、160 条复核记录匹配，13 处日语题干和 4 条共用指令已核对。")
    print("每轮 184 条请求中，40 条基础输入和 4 条语言切换输入发生变化。")


if __name__ == "__main__":
    main()
