"""Conservative cross-checks of explicit board, narration and answer claims.

A discrepancy calls for a frame review. This does not infer which source is
right, perform general symbolic algebra or use a similarity score as proof.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from fractions import Fraction

# Preserve the distinction between x², x₂ and x2 before folding typography.
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
_SUB = "₀₁₂₃₄₅₆₇₈₉₋₊"
_DIGITS = "0123456789-+"
_ID = re.compile(r"(?:第\s*(\d+)\s*题|(?:例题?|题号|题目|Question|Problem|Q)\s*[：:#]?\s*(\d+))", re.I)
_STAMP = re.compile(r"\[(?:\d+:)?\d+:\d{2}\]")
_OPTION = re.compile(r"^(?:\(([A-D])\)|([A-D])[.、)]|选项([A-D])[:：]?)")
_REJECT = re.compile(r"错误|误选|错解|排除|舍去|划掉|不成立|不正确|不对|✗|✘|❌|×\s*$")
_CHECK = re.compile(r"✓|✔|✅|√\s*$|正确答案|打勾")
_COND = re.compile(r"(?:若|当|如果|条件[:：]?|^(?=.{1,20}?[时则]))"
                   r"(AB[=≠]BA|[A-Za-z](?:>=?|<=?|!=|=|≥|≤|≠)-?\d+(?:\.\d+)?)(?:时|则|,|$)")
_MATRIX = re.compile(r"矩阵|AB[=≠]BA|[（(]A[+-]?B[）)]|A[与和、]B.{0,8}交换", re.I)
_COMMUTE = re.compile(
    r"(AB[=≠]BA|(?:不(?:可|能)?|非|无法|能|可(?:以)?)?交换)"
    r"(?:的情况下|时|就|则|才能|,|公式)*"
    r"(不能用|不适用|不成立|失效|不能使用|可用|能用|使用|适用|成立|有效|会起作用)")
_NUM = r"[+-]?\d{1,24}(?:\.\d{1,16})?"
_RATIO = re.compile(rf"({_NUM})(?:/({_NUM}))?")
_LINEAR = re.compile(r"([+-]?(?:\d{1,16}(?:\.\d{1,12})?)?)[*×]?([a-zA-Z])")
# Take the entire expression, never just a numeric prefix of e.g. 2x+1.
_EXPR = r"A-Za-z0-9+*/^_~().\-"
_BOUNDARY = rf"[{_EXPR}=<>≤≥≠{{}}\\%÷×±]"
_EQ = re.compile(rf"(?<!{_BOUNDARY})([{_EXPR}]{{1,48}})=([{_EXPR}]{{1,64}})(?!{_BOUNDARY})")
_ASK = re.compile(r"(?:求|解出|确定|^)([a-zA-Z])(?:的值|为多少|是多少|[?？]|$)")
_CHOICE = re.compile(r"(?<![不未误])(?:选(?:择)?|答案|正确选项)[为是:：]*\(?([A-D])\)?(?=[。.,！!]|$)")
_SPLIT = re.compile(r"[\n；;。]|(?=下一题)|[,，]\s*(?=若|当|如果|条件)"
                    r"|(?<=[✓✔✗✘√×])\s*(?=\([A-D]\)|[A-D][.、)])")


def _normalize(text: str) -> str:
    text = _STAMP.sub("", re.sub(r"https?://\S+|~~.*?~~", "", text))
    text = re.sub(r"^\s*(?:\d+:\d{2}\s+)?", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    text = text.translate(str.maketrans("−－＝（），", "--=(),"))
    text = re.sub(r"(?<=\d)\([\u4e00-\u9fff][^()]*\)", "", text)
    for digits, op in ((_SUP, "^"), (_SUB, "_")):
        table = str.maketrans(digits, _DIGITS)
        text = re.sub(f"[{digits}]+", lambda m: op + m[0].translate(table), text)
    text = re.sub(r"\s+|\*\*|\$|\\(?:left|right|,|[()])", "", text)
    text = re.sub(r"\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", r"\1/\2", text)
    text = re.sub(r"\\(?:bar|overline)\{?([A-Za-z])\}?", r"~\1", text)
    text = re.sub(r"([A-Za-z])[\u0304\u0305]", r"~\1", text)
    text = re.sub(r"([_^])\{([+\-\dA-Za-z*]+)\}", r"\1\2", text)
    return text.replace("等于", "=").replace("^*", "*")


def _number(value: str) -> Fraction | None:
    m = _RATIO.fullmatch(value)
    if m:
        den = Fraction(m[2] or "1")
        if den:
            return Fraction(m[1]) / den
    return None


def _equations(text: str):
    """Yield a comparable target and value for a narrow, complete equality."""
    for m in _EQ.finditer(text):
        lhs, rhs = m[1], m[2].rstrip(".")
        if re.match(r":\d", text[m.end():m.end() + 2]):
            continue  # time/ratio, not an integer answer
        if not rhs or not rhs.strip("_") or not re.search("[A-Za-z]", lhs):
            continue
        linear, value = _LINEAR.fullmatch(lhs), _number(rhs)
        if linear and value is not None:
            k = Fraction(linear[1] + "1" if linear[1] in ("", "+", "-") else linear[1])
            if k:
                yield linear[2], str(value / k), "stem" if lhs != linear[2] else "conclusion", m[0]
        elif re.fullmatch(r"[A-Za-z](?:[_^][+-]?\w+)?|[A-Z]{2,}|\(.+\)[*^\d-]*|[A-Za-z]\(.+\)", lhs):
            yield lhs, str(value) if value is not None else rhs, "conclusion", m[0]


def _different(a: str, b: str) -> bool:
    """Restrict structural alerts to sign, index, complement and product order."""
    if a == b:
        return False
    na, nb = _number(a), _number(b)
    if na is not None and nb is not None:
        return na != nb
    if re.fullmatch(r"[A-Z*]+", a) and re.fullmatch(r"[A-Z*]+", b):
        return sorted(a) == sorted(b)
    return re.sub(r"[_^][+-]?(?:\d+|[a-zA-Z])|[~+-]", "", a) == re.sub(
        r"[_^][+-]?(?:\d+|[a-zA-Z])|[~+-]", "", b)


def _marks(line: str):
    """Handle both marks attached to a choice and separate OCR annotations."""
    option = _OPTION.match(line)
    if option:
        letter = next(x for x in option.groups() if x)
        if _REJECT.search(line):
            yield letter, "cross"
        elif _CHECK.search(line):
            yield letter, "check"
    for m in re.finditer(r"(?:RedXnextto|checkmarkon|[✓✔✗✘])\(?([A-D])\)?(?:and\(([A-D])\))?", line, re.I):
        role = "cross" if m[0].lower().startswith(("redx", "✗", "✘")) else "check"
        for letter in m.groups():
            if letter:
                yield letter.upper(), role
    for m in re.finditer(r"(?<![A-Za-z])([A-D])\)?([✓✔✗✘]|[√×](?=$|[,。]))", line):
        yield m[1], "check" if m[2] in "✓✔√" else "cross"


def _claims(line: str, prompt: str, context: dict, matrix: bool):
    """Classify before comparing. A displayed distractor is not an answer."""
    if context["source"] == "qa":
        choice = re.fullmatch(r"\(?([A-D])\)?[。.]?", line)
        if choice:
            yield dict(context, role="conclusion", target="选项", value=choice[1], text=line)
            return
    option = _OPTION.match(line)
    for letter, mark in sorted(set(_marks(line))):
        yield dict(context, role=mark, target="选项", value=letter, text=letter)
    if matrix and not option:
        for match in _COMMUTE.finditer(line):
            negative = match[1].startswith(("不", "无法", "非", "AB≠"))
            invalid = match[2].startswith(("不", "失效"))
            yield {**context, "role": "conclusion", "target": "公式适用性",
                   "condition": "AB≠BA" if negative else "AB=BA",
                   "value": "不成立" if invalid else "成立", "text": match[0]}
    if not option and _REJECT.search(line):
        return
    if not option:
        choice = _CHOICE.search(line)
        if choice:
            yield dict(context, role="conclusion", target="选项", value=choice[1], text=choice[0])
    formula = line[option.end():] if option else _COND.sub("", line)
    for target, value, role, text in _equations(formula):
        fact = dict(context, target=target, value=value, text=text)
        if option:
            fact.update(role="option", option=next(x for x in option.groups() if x))
        elif "推导" in line or "手写等式" in line:
            fact.update(role="derivation")
        else:
            fact.update(role=role)
        yield fact
    if context["source"] == "qa":
        asked = _ASK.search(prompt)
        number = _number(line.rstrip("。."))
        if asked and number is not None:
            yield dict(context, role="conclusion", target=asked[1],
                       value=str(number), text=str(number))


def audit_math(segments, visual_blocks, knowledge: str, rows) -> dict:
    """Return local evidence, conflicts and zero-based indices into *raw* QA rows.

    Keep options separate from assertions. Never match on a variable alone
    across numbered exercises or different explicit conditions. QA is supplied
    separately, so do not count the rendered copy as a second witness.
    """
    # Drop whole rendered Q/A lines before splitting at punctuation or
    # exercise numbers. Otherwise a later clause becomes a second source.
    knowledge = re.sub(r"(?im)^[ \t]*[-*]?[ \t]*[qa][:：].*$", "", knowledge)
    knowledge = re.sub(r"(?m)^[ \t]*[-*][ \t]+", "", knowledge)
    evidence = []
    sources = [("asr", segments), ("visual", visual_blocks),
               ("knowledge", [{"text": knowledge}])]
    sources.extend(("qa", [{"text": str(r[1]), "question": str(r[0]), "row": i}])
                   for i, r in enumerate(rows) if len(r) >= 2)
    ids, matrix = set(), False
    for _, blocks in sources:
        for b in blocks:
            if isinstance(b, dict):
                raw = str(b.get("question", "")) + " " + str(b.get("text", ""))
                ids.update(m[1] or m[2] for m in _ID.finditer(raw))
                matrix = matrix or bool(_MATRIX.search(re.sub(r"\s+", "", raw)))
    default = next(iter(ids)) if len(ids) == 1 else ""
    for source, blocks in sources:
        question = default
        for block in blocks:
            if not isinstance(block, dict):
                continue
            prompt = _normalize(str(block.get("question", "")))
            text = str(block.get("text", ""))
            # Split before every kind of exercise label we recognize. An OCR
            # block can put two numbered questions on a single physical line.
            text = _ID.sub(lambda m: "\n" + m[0], text)
            for raw in _SPLIT.split(text):
                line = _normalize(raw)
                label = _ID.search(prompt) or _ID.search(line)
                if label:
                    question = label[1] or label[2]
                    line = _ID.sub("", line).lstrip(":：")
                elif line.startswith("下一题") or "下一题" in prompt:
                    question += "/next"
                if not line or (len(ids) > 1 and not question):
                    continue  # ambiguous unnumbered evidence in a multi-exercise lesson
                condition = _COND.search(prompt) or _COND.search(line)
                context = {"question": question or "本题", "condition": condition[1] if condition else "",
                           "source": source}
                if source == "qa":
                    context["row"] = block["row"]
                if source in ("visual", "asr"):
                    start = block.get("start")
                    if type(start) in (int, float) and 0 <= start < math.inf:
                        context["start"] = start
                evidence.extend(_claims(line, prompt, context, matrix))
    return _compare(evidence)


def _compare(evidence: list[dict]) -> dict:
    groups = defaultdict(list)
    options = defaultdict(list)
    for e in evidence:
        key = (e["question"], e["condition"], e["target"])
        if e["role"] == "option":
            options[key[:2]].append(e)
        else:
            groups[key].append(e)
    conflicts, blocked = [], set()

    def report(key, claims, reason):
        rows = sorted({e["row"] for e in claims if "row" in e})
        blocked.update(rows)
        frames = sorted({e["start"] for e in claims if e["source"] == "visual" and "start" in e})
        conflicts.append(dict(question=key[0], condition=key[1], target=key[2],
                              values=sorted({e["value"] for e in claims}),
                              frame_times=frames, rows=rows, reason=reason))

    # Only a uniquely marked choice establishes a board assertion. Do not
    # promote every displayed formula, or any formula with a contrary mark.
    rejected_values = defaultdict(set)
    for scope, candidates in options.items():
        labels = groups.get((*scope, "选项"), [])
        checks = {e["value"] for e in labels if e["role"] == "check"}
        crosses = {e["value"] for e in labels if e["role"] == "cross"}
        if len(checks) == 1 and not checks & crosses:
            for option in candidates:
                key = (*scope, option["target"])
                if option["option"] in crosses:
                    rejected_values[key].add(option["value"])
                elif option["source"] == "visual" and option["option"] in checks:
                    groups[key].append(option)

    for key, claims in groups.items():
        if key[2] == "选项":
            checked = {e["value"] for e in claims if e["role"] == "check"}
            crossed = {e["value"] for e in claims if e["role"] == "cross"}
            answers = {e["value"] for e in claims if e["role"] == "conclusion"}
            wrong = (answers & crossed) | (answers - checked if len(checked) == 1 else set())
            if wrong:
                report(key, [e for e in claims if e["role"] == "check" or e["value"] in wrong],
                       "choice")
            for letter in sorted(crossed):
                repeated = []
                for option in options[key[:2]]:
                    if option["option"] == letter:
                        repeated.extend(e for e in groups.get((*key[:2], option["target"]), [])
                                        if e["source"] in ("knowledge", "qa")
                                        and e["value"] == option["value"])
                if repeated:
                    marks = [e for e in claims if e["role"] == "cross" and e["value"] == letter]
                    report(key, [*marks, *repeated], "rejected_option")
            continue
        # A copied distractor has its own review above. When the board has
        # a checked formula, compare the other claims against that formula.
        # Otherwise the copy could suppress a correct, unrelated QA row.
        if key in rejected_values and any(e["role"] == "option" for e in claims):
            claims = [e for e in claims if e["source"] not in ("knowledge", "qa")
                      or e["value"] not in rejected_values[key]]
        values = {e["value"] for e in claims}
        if key[1] == "AB=BA" and values <= {"AB", "BA"}:
            continue
        if len(values) < 2 or len({e["source"] for e in claims}) < 2:
            continue
        if key[2] == "公式适用性" or any(_different(a, b) for a in values for b in values):
            report(key, claims, "condition" if key[2] == "公式适用性" else "equation")
    return {"evidence": evidence, "conflicts": conflicts, "blocked_rows": sorted(blocked)}
