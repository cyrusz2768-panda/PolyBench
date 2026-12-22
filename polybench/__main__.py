"""Verify the manual score table without calling any models."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from .dataset import DATASET_VERSION, LANGUAGES, SCORERS, load_samples, strict_json
from .scoring import SCORING_VERSION, Score, classify, score


def verify(samples, path=Path("data/manual_cases.json")):
    table = strict_json(path.read_text(encoding="utf-8"))
    if table["dataset_version"] != DATASET_VERSION or table["scoring_version"] != SCORING_VERSION:
        raise ValueError("判分表版本不匹配")
    index = {(s.question_id, s.input_language): s for s in samples}
    groups = {}
    for case in table["cases"]:
        name, qid = case["id"], case["question_id"]
        if name in groups or set(case["rows"]) != set(LANGUAGES):
            raise ValueError(f"{name} 用例重复或语言不完整")
        scores = {}
        for lang, row in case["rows"].items():
            if qid == "readme-only-discount":
                # Reuse the percent rule, keeping this example out of the base dataset.
                sample = replace(index["math-001", lang], question_id=qid,
                                 prompt=case["prompt"], reference=case["reference"],
                                 rationale="100 × 0.8 × 1.25 = 100")
            else:
                sample = index[qid, lang]
            response, value, correct, compliant = row
            status = "request_failed" if response is None else (
                "unparseable" if value is None else "parsed"
            )
            expected = Score(status, value, correct, compliant)
            actual = score(sample, response)
            if actual != expected:
                raise ValueError(f"{name}/{lang} 预期 {expected}，实际 {actual}")
            scores[lang] = actual
        if classify(scores) != case["expected_group"]:
            raise ValueError(f"{name} 分组不符，实际为 {classify(scores)}")
        groups[name] = scores
    return groups


def ratio(n, d):
    return f"{n}/{d} ({n/d:.0%})" if d else "0/0 (无数据)"


def report(groups):
    received = [s for group in groups for s in group.values() if s.status != "request_failed"]
    valid = [classify(group) for group in groups if classify(group) != "undetermined"]
    accuracy = ratio(sum(s.correct for s in received), len(received))
    consistency = ratio(sum(c != "divergent" for c in valid), len(valid))
    coverage = ratio(len(valid), len(groups))
    return f"准确率 {accuracy}，四语一致率 {consistency}，题组覆盖率 {coverage}"


def main():
    samples = load_samples()
    expected = Counter((task, lang) for task in SCORERS for lang in LANGUAGES)
    if Counter((s.task, s.input_language) for s in samples) != expected:
        raise ValueError("M1 要求每种任务、每种语言恰好 1 条样本")
    groups = verify(samples)
    print(f"题库 {DATASET_VERSION} · {len(SCORERS)} 题 × {len(LANGUAGES)} 语 = {len(samples)} 条基础样本")
    print(f"评分规则 {SCORING_VERSION} · {len(groups)} 组人工构造用例通过（无模型调用）")
    print("README 两题", report([groups["readme-rise"], groups["readme-discount"]]))
    for name, group in groups.items():
        print(name, classify(group), report([group]))


if __name__ == "__main__":
    main()
