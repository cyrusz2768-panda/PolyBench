"""Aggregate a single run's planned requests, including those without an answer."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .experiments import arm
from .scoring import Judgment, classify


@dataclass
class Case:
    row: dict
    decision: Judgment
    reviews: list = field(default_factory=list)
    automatic: Optional[Judgment] = None
    group: Optional[str] = None
    divergent: bool = False

    @property
    def score(self):
        return self.decision.score

    @property
    def arm(self):
        return arm(self.row["mode"], self.row["input_language"], self.row["target_language"])

    @property
    def errors(self):
        if self.score.status == "pending":
            return []
        if self.score.status == "request_failed":
            return ["request_failed"]
        errors = []
        if self.score.status == "unparseable":
            errors.append("unparseable")
        elif not self.score.correct:
            errors.append("wrong_answer")
        language = self.decision.language
        if language == "unknown":
            errors.append("needs_review")
        elif language and language != self.row["target_language"]:
            errors.append("wrong_language")
        if not self.decision.format_ok:
            errors.append("format_violation")
        if self.divergent:
            errors.append("divergent")
        return errors


def ratio(n, d):
    return {"numerator": n, "denominator": d, "value": n / d if d else None}


def _groups(cases, *keys):
    groups = defaultdict(list)
    for c in cases:
        groups[tuple(c.row[k] for k in keys)].append(c)
    return groups


def _base_groups(cases):
    counts = Counter()
    for group in _groups(cases, "question_id").values():
        result = classify({c.row["input_language"]: c.score for c in group})
        counts[result] += 1
        for c in group:
            c.group = result
            c.divergent = result == "divergent"
    consistent = counts["all_correct"] + counts["consistent_wrong"]
    valid = consistent + counts["divergent"]
    return {"groups": dict(counts), "consistency": ratio(consistent, valid),
            "group_coverage": ratio(valid, sum(counts.values()))}


def _compare(cases):
    """Match each intervention to its own control in the same mode and round."""
    pairs = []
    for group in _groups(cases, "question_id").values():
        controls = {c.row["input_language"]: c for c in group if c.arm == "control"}
        for test in group:
            if test.arm == "control":
                continue
            key = "input_language" if test.row["mode"] == "switch" else "target_language"
            control = controls.get(test.row[key])
            if control is None:
                raise ValueError(f"请求 {test.row['request_id']} 缺少配对的对照计划")
            status = "undetermined"
            if test.score.status == control.score.status == "parsed":
                if test.score.normalized == control.score.normalized:
                    status = "same"
                else:
                    status = "divergent"
                    control.divergent = test.divergent = True
            pairs.append({"control": control.row["request_id"], "treatment": test.row["request_id"],
                          "status": status})
    same = sum(p["status"] == "same" for p in pairs)
    valid = sum(p["status"] != "undetermined" for p in pairs)
    return {"pairs": pairs, "agreement": ratio(same, valid), "pair_coverage": ratio(valid, len(pairs))}


def summarize_requests(cases):
    received = [c for c in cases if c.score.status in ("parsed", "unparseable")]
    failed = sum(c.score.status == "request_failed" for c in cases)
    durations = [c.row["elapsed_ms"] for c in received if c.row["elapsed_ms"] is not None]
    stats = {
        "planned": len(cases), "received": len(received), "failed": failed,
        "pending": len(cases) - failed - len(received),
        "retries": sum(max(0, c.row["attempts"] - 1) for c in cases),
        "coverage": ratio(len(received), len(cases)),
        "failure_rate": ratio(failed, failed + len(received)),
        "accuracy": ratio(sum(c.score.correct for c in received), len(received)),
        "compliance": ratio(sum(c.score.compliant for c in received), len(received)),
        "latency_ms": ratio(sum(durations), len(durations)),
        "errors": dict(Counter(error for c in cases for error in c.errors)),
    }
    for key in ("input_tokens", "output_tokens"):
        known = [c.row[key] for c in received if c.row[key] is not None]
        stats[key] = {"total": sum(known) if known else None, "reported": len(known)}
    return stats


def repeat_stats(cases):
    rounds = {c.row["round_no"] for c in cases}
    samples = _groups(cases, "question_id", "input_language", "target_language")
    stable = valid = 0
    if len(rounds) >= 2:
        for group in samples.values():
            if len(group) != len(rounds) or any(c.score.status != "parsed" for c in group):
                continue
            valid += 1
            stable += all(c.score.normalized == group[0].score.normalized for c in group)
    return {"rounds": len(rounds), "stability": ratio(stable, valid),
            "repeat_coverage": ratio(valid, len(samples) if len(rounds) >= 2 else 0)}


def aggregate(cases):
    """Never pool base and extension denominators or treat retries as rounds."""
    summaries, comparisons = [], []
    repeats = defaultdict(list)
    for (number, mode), batch in _groups(cases, "round_no", "mode").items():
        context = {"round_no": number, "mode": mode}
        if mode == "base":
            groups = _base_groups(batch)
        else:
            comparisons.append({**context, **_compare(batch)})
        arms = defaultdict(list)
        for c in batch:
            arms[c.arm].append(c)
            repeats[mode, c.arm].append(c)
        for name, subset in arms.items():
            summary = {**context, "arm": name, **summarize_requests(subset)}
            if mode == "base":
                summary.update(groups)
            summaries.append(summary)
    stability = [{"mode": mode, "arm": name, **repeat_stats(subset)}
                 for (mode, name), subset in repeats.items()]
    return {"rounds": summaries, "comparisons": comparisons, "repeats": stability}
