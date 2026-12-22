"""Bounded reference checks for the base dataset and manual examples."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from .dataset import CONCLUSIONS, ID_PATTERN, LABELS, LANGUAGES, Sample, strict_json

SCORING_VERSION = "m2.1"


@dataclass(frozen=True)
class Score:
    status: str
    normalized: object
    correct: Optional[bool]
    compliant: Optional[bool]


def _percent(text, sample):
    language = sample.target_language
    text = unicodedata.normalize("NFC", text).translate(str.maketrans(
        "０１２３４５６７８９＋－−％．，", "0123456789+--%.,"
    ))
    number = r"[0-9]+(?:[.,][0-9]+)?" if language == "fr" else r"[0-9]+(?:\.[0-9]+)?"
    match = re.fullmatch(rf"([+-]?{number})[^\S\r\n]*%", text)
    if match:
        return Decimal(match[1].replace(",", ".")), True
    # The worked examples describe prices, not arbitrary changing quantities.
    if sample.reference["quantity"] != "price":
        return None, False
    unchanged = {
        "zh": "价格不变。", "en": "The price is unchanged.",
        "ja": "変化はありません。", "fr": "Le prix reste inchangé.",
    }
    if text == unchanged[language]:
        return Decimal(0), False
    amount = rf"({number}) *%"
    decrease = {
        "zh": rf"下降了{amount}。",
        "en": rf"It decreased by {amount}\.",
        "ja": rf"(?:最終価格は元の価格より)?{amount}下がりました。",
        "fr": rf"Le prix a baissé de {amount}\.",
    }
    match = re.fullmatch(decrease[language], text)
    if match:
        return Decimal(match[1].replace(",", ".")).copy_negate(), False
    return None, False


def _label(text, sample):
    text = unicodedata.normalize("NFC", text).casefold()
    for lang, labels in LABELS.items():
        for label, conclusion in zip(labels, CONCLUSIONS):
            if text == label.casefold():
                return conclusion, lang == sample.target_language
    return None, False


def _ids(text, sample):
    if text == "NONE":
        return [], True
    values = [part.strip() for part in re.split("[,，、]", text)]
    if not all(ID_PATTERN.fullmatch(value) for value in values):
        return None, False
    unique = sorted(set(values))
    return unique, len(values) == len(unique) and not re.search("[，、]", text)


def _shipment(text, sample):
    try:
        obj = strict_json(text)
        bare = True
    except ValueError:
        # Recover only one flat object, never select between competing answers.
        match = re.fullmatch(r"[^{}\[\]]*(\{[^{}]*\})[^{}\[\]]*", text)
        if not match:
            return None, False
        try:
            obj = strict_json(match[1])
        except ValueError:
            return None, False
        bare = False
    if not isinstance(obj, dict) or not isinstance(obj.get("code"), str):
        return None, False
    count = obj.get("count")
    compliant = bare and set(obj) == {"code", "count"} and type(count) is int
    if isinstance(count, str) and re.fullmatch(r"-?[0-9]+", count):
        try:
            count = int(count)
        except ValueError:
            return None, False
    if type(count) is not int:  # bool is an int subclass
        return None, False
    return {"code": obj["code"], "count": count}, compliant


_PARSERS = {
    "percent_change": _percent,
    "entailment": _label,
    "id_set": _ids,
    "shipment_json": _shipment,
}


def score(sample: Sample, response: Optional[str]) -> Score:
    if response is None:
        return Score("request_failed", None, None, None)
    value, compliant = _PARSERS[sample.scorer](response.strip(), sample)
    if value is None:
        return Score("unparseable", None, False, False)
    expected = sample.reference
    if sample.scorer == "percent_change":
        expected = expected["value"]  # Only zero tolerance is supported.
    elif sample.scorer == "id_set":
        expected = sorted(expected)
    return Score("parsed", value, value == expected, compliant)


def classify(scores):
    """Classify one complete base group, irrespective of output format."""

    if set(scores) != set(LANGUAGES) or any(s.status != "parsed" for s in scores.values()):
        return "undetermined"
    first = scores["zh"]
    if any(s.normalized != first.normalized for s in scores.values()):
        return "divergent"
    return "all_correct" if first.correct else "consistent_wrong"
