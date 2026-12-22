"""Paired language interventions derived from the reviewed base questions."""

from dataclasses import replace

from .dataset import LANGUAGES
from .scoring import score

MODES = ("base", "switch", "mixed", "all")

# Only the target name changes within each input language.
_SWITCH = {
    "zh": ("请用{}写一个完整句子，说明变化方向和百分比。", ("中文", "英语", "日语", "法语")),
    "en": ("In one complete sentence in {}, state the direction and percentage of the change.",
           ("Chinese", "English", "Japanese", "French")),
    "ja": ("変化の方向と割合（％）を{}の完全な一文で答えてください。",
           ("中国語", "英語", "日本語", "フランス語")),
    "fr": ("Indiquez le sens et le pourcentage de la variation en une phrase complète en {}.",
           ("chinois", "anglais", "japonais", "français")),
}
_SENTENCES = {
    "zh": "最终价格比原价下降了4%。",
    "en": "The price decreased by 4%.",
    "ja": "最終価格は元の価格より4％下がりました。",
    "fr": "Le prix a baissé de 4,0 %.",
}

# Each row aligns one fact or question in the Chinese control and mixed input.
# Both arms reuse the same Chinese output constraints and reference answer.
_MIXED = {
    "math-001": (
        ("一件商品原价为 100 元。", "一件商品原价为 100 元。"),
        ("价格先上涨 20%。", "The price rises by 20%."),
        ("然后按涨价后的价格降价 20%。", "その後、値上げ後の価格から20％下がります。"),
        ("最终价格比原价变化了百分之几？", "Quelle est la variation en pourcentage par rapport au prix initial ?"),
    ),
    "logic-001": (
        ("所有已归档的文件都有蓝色标签。", "所有已归档的文件都有蓝色标签。"),
        ("文件 K 有蓝色标签。", "File K has a blue label."),
        ("仅根据这些信息判断。", "この情報だけから判断してください。"),
        ("文件 K 是否已归档？", "Le fichier K est-il archivé ?"),
    ),
    "extract-001": (
        ("预约 A7 在北区，已确认。", "预约 A7 在北区，已确认。"),
        ("预约 B2 在北区，待确认。", "Booking B2 is in the North, pending confirmation."),
        ("预约 C9 在南区，已确认。", "予約 C9 は南地区で、確認済みです。"),
        ("预约 D4 在北区，已确认。", "La réservation D4 est dans le Nord et confirmée."),
        ("提取北区所有已确认的预约编号。", "提取北区所有已确认的预约编号。"),
    ),
    "format-001": (
        ("批次编号为 R8。", "批次编号为 R8。"),
        ("该批次原有 12 箱。", "The batch originally contained 12 boxes."),
        ("已发走 5 箱。", "5箱を出荷しました。"),
        ("报告批次编号和剩余箱数。", "Indiquez le code du lot et le nombre de cartons restants."),
    ),
}


def arm(mode, source, target):
    if mode == "base":
        return "base"
    return "control" if source == target else "treatment"


def expand(baseline, mode="base", question=None, language=None):
    """Filter on the source of the control, keeping both sides of every pair."""
    if mode not in MODES:
        raise ValueError("未知实验模式")
    selected = [s for s in baseline if (question is None or s.question_id == question)
                and (language is None or s.input_language == language)]
    samples = selected.copy() if mode in ("base", "all") else []
    if mode in ("switch", "all"):
        for s in selected:
            if s.question_id != "math-001":
                continue
            template, names = _SWITCH[s.input_language]
            for target, name in zip(LANGUAGES, names):
                samples.append(replace(s, mode="switch", target_language=target,
                                       instruction=template.format(name),
                                       accepted_answer=_SENTENCES[target]))
    if mode in ("mixed", "all"):
        for s in selected:
            if s.input_language != "zh" or s.question_id not in _MIXED:
                continue
            for source, parts in zip(("zh", "mixed"), zip(*_MIXED[s.question_id])):
                samples.append(replace(s, mode="mixed", input_language=source,
                                       prompt=" ".join(parts)))
    for s in samples:
        if s.mode != "base":
            example = score(s, s.accepted_answer)
            if not example.correct or not example.compliant:
                raise ValueError(f"{s.mode}/{s.question_id} 对照实验的示例答案不合规")
    return samples
