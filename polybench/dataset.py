"""Read one JSON object per question and expand aligned base samples."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("zh", "en", "ja", "fr")
DATASET_VERSION = "m2.2"
M6_DATASET_VERSION = "m2.1"
DATASET_DIRS = {DATASET_VERSION: Path("data"), M6_DATASET_VERSION: Path("data/m2.1")}
QUESTIONS_PATH = DATASET_DIRS[DATASET_VERSION] / "questions.jsonl"
SCORERS = {
    "math": "percent_change",
    "logic": "entailment",
    "extract": "id_set",
    "format": "shipment_json",
}
LABELS = {
    "zh": ("是", "否", "无法确定"),
    "en": ("Yes", "No", "Unknown"),
    "ja": ("はい", "いいえ", "判断できない"),
    "fr": ("Oui", "Non", "Indéterminé"),
}
CONCLUSIONS = ("yes", "no", "unknown")
QUANTITIES = ("price", "rate", "area", "duration", "count")
ID_PATTERN = re.compile(r"[A-Z][0-9]+")


@dataclass(frozen=True)
class Sample:
    dataset_version: str
    question_id: str
    task: str
    input_language: str
    target_language: str
    mode: str
    prompt: str
    instruction: str
    scorer: str
    reference: object
    rationale: str
    accepted_answer: str
    question_sha256: str

    @property
    def request_text(self):
        return self.prompt + "\n" + self.instruction


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复 JSON 键 {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"非法 JSON 常量 {value}")


def strict_json(text):
    # Standard json.loads silently overwrites repeated language keys.
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def question_sha256(row):
    """Bind a review to the whole question, independent of key order and spacing."""
    content = {k: v for k, v in row.items() if k != "dataset_version"}
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _valid_reference(task, ref):
    if task == "math":
        return (isinstance(ref, dict) and set(ref) == {"value", "unit", "tolerance", "quantity"}
                and ref["quantity"] in QUANTITIES
                and type(ref["value"]) is int and ref["unit"] == "percent"
                and type(ref["tolerance"]) is int and ref["tolerance"] == 0)
    if task == "logic":
        return ref in CONCLUSIONS
    if task == "extract":
        return (isinstance(ref, list)
                and all(_text(x) and ID_PATTERN.fullmatch(x) for x in ref)
                and len(ref) == len(set(ref)))
    return (isinstance(ref, dict) and set(ref) == {"code", "count"}
            and _text(ref["code"]) and type(ref["count"]) is int and ref["count"] >= 0)


def _expand(row, version):
    if not isinstance(row, dict) or row.get("dataset_version") != version:
        raise ValueError("题库版本不匹配")
    task, qid = row.get("task"), row.get("question_id")
    if not _text(task) or task not in SCORERS or row.get("scorer") != SCORERS[task]:
        raise ValueError("任务与评分规则不匹配")
    if not _text(qid) or not re.fullmatch(task + r"-[0-9]{3}", qid):
        raise ValueError(f"无效题号 {qid!r}")
    if not _valid_reference(task, row.get("reference")) or not _text(row.get("rationale")):
        raise ValueError(f"{qid} 标准答案或依据无效")
    for key in ("prompts", "instructions", "accepted_answers"):
        values = row.get(key)
        if (not isinstance(values, dict) or set(values) != set(LANGUAGES)
                or not all(map(_text, values.values()))):
            raise ValueError(f"{qid} {key} 需要完整且非空的四语文本")
    digest = question_sha256(row)
    for lang in LANGUAGES:
        yield Sample(
            dataset_version=version, question_id=qid, task=task,
            input_language=lang, target_language=lang, mode="base",
            prompt=row["prompts"][lang], instruction=row["instructions"][lang],
            scorer=row["scorer"], reference=row["reference"], rationale=row["rationale"],
            accepted_answer=row["accepted_answers"][lang], question_sha256=digest,
        )


def load_samples(path=None, *, version=DATASET_VERSION):
    """Load structurally valid questions, including subsets under review."""
    if not isinstance(version, str) or version not in DATASET_DIRS:
        raise ValueError("不支持的题库版本")
    if path is None:
        path = DATASET_DIRS[version] / "questions.jsonl"
    samples = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                for sample in _expand(strict_json(line), version):
                    key = (sample.question_id, sample.input_language)
                    if key in samples:
                        raise ValueError(f"重复题号与语言组合 {key}")
                    samples[key] = sample
            except ValueError as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc
    if not samples:
        raise ValueError("空题库")
    return list(samples.values())
