"""Offline document-wide typed numeric membership and smooth scoring verifier."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import re
import unicodedata

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")

DOMAINS = ("medical", "legal", "finacc", "sciwrite")

# Scientific anchor scanner (case-sensitive unit symbols).
SCI_UNITS = {
    "km": ("m", 3), "m": ("m", 0), "cm": ("m", -2), "mm": ("m", -3),
    "um": ("m", -6), "μm": ("m", -6), "nm": ("m", -9),
    "kg": ("g", 3), "g": ("g", 0), "mg": ("g", -3),
    "ug": ("g", -6), "μg": ("g", -6), "L": ("L", 0), "mL": ("L", -3),
    "mol": ("mol", 0), "mmol": ("mol", -3), "K": ("K", 0), "°C": ("°C", 0),
    "Hz": ("Hz", 0), "kHz": ("Hz", 3), "MHz": ("Hz", 6), "GHz": ("Hz", 9),
    "eV": ("eV", 0), "MeV": ("eV", 6), "GeV": ("eV", 9),
    "W": ("W", 0), "MW": ("W", 6), "Pa": ("Pa", 0), "MPa": ("Pa", 6),
    "ha": ("ha", 0), "yr": ("yr", 0), "s": ("s", 0), "ms": ("s", -3),
    "%": ("%", 0),
}
SCALE_STEPS = {
    dim: sorted({i - j for d, i in SCI_UNITS.values() for e, j in SCI_UNITS.values() if d == e == dim and i != j})
    for dim, _ in SCI_UNITS.values()
}
SCI_UNIT_RE = re.compile(r"\s*(" + "|".join(sorted(SCI_UNITS, key=len, reverse=True)) + r")(?![\w])")
SCI_MAG = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,4}(?!\d))?"
SCI_NUMBER = re.compile(SCI_MAG)
SCI_PLACEHOLDER = re.compile(r"@xmath\d+", re.I)
SCI_INEQUALITY = re.compile(r"(<=|>=|[<>≤≥])$")
SCI_STAT = re.compile(r"\b(p|r\s*\^?\s*2|df|n|ci)\s*(<=|>=|[=<>≤≥:])?\s*$", re.I)
SCI_STRUCT = re.compile(r"\b(fig(?:ure)?|table|section|eq(?:uation)?)\.?\s*\(?(\d+(?:\.\d+)*[a-z]?)(?!\w)", re.I)
SCI_POL = re.compile(r"\b(?:(?:not(?:\s+statistically)?|no(?:\s+statistically)?)\s+|non[- ]?)?significant\b", re.I)
SCI_LABEL = re.compile(r"\bR\s*\^?\s*2\b|\bCI\b|\bdf\b|\bet\s+al\b\.?|±", re.I)
SCI_CI = re.compile(r"\bCI\s*[:=]?\s*[\[(]?\s*([+-]?" + SCI_MAG + r")\s*(?:,|\bto\b|[-–—])\s*([+-]?" + SCI_MAG + r")", re.I)

NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+")
CURRENCY = {
    "€": "EUR", "eur": "EUR", "euros": "EUR", "euro": "EUR",
    "$": "USD", "usd": "USD", "dollars": "USD", "dollar": "USD",
    "£": "GBP", "gbp": "GBP", "pounds": "GBP", "pound": "GBP",
}
CUR = r"(?:us\$|[$€£]|\b(?:USD|EUR|GBP))"
PREFIX = re.compile(r"(?P<open>\()?\s*(?P<s1>[+-])?\s*(?P<cur>" + CUR + r")?\s*(?P<s2>[+-])?\s*$", re.I)
SUFFIX = re.compile(
    r"\s*(?:(?P<scale>trillion|billion|million|thousand|mn|bn|[kmbt])\b\s*)?"
    r"(?P<unit>percentage\s+points?|per\s+cent|percent(?:age)?|basis\s+points?|bps?|"
    r"milligrams?|micrograms?|kilograms?|grams?|millilit(?:er|re)s?|lit(?:er|re)s?|"
    r"mmol/l|mg/dl|mmhg|mcg|ug|μg|mg|kg|ml|iu|g|l|days?|months?|years?|"
    r"USD|EUR|GBP|dollars?|euros?|pounds?)\b|\s*%",
    re.I,
)
SCALE_ONLY = re.compile(r"\s*(trillion|billion|million|thousand|mn|bn|[kmbt])\b", re.I)
POW = {
    "trillion": 12, "t": 12, "billion": 9, "bn": 9, "b": 9,
    "million": 6, "m": 6, "mn": 6, "thousand": 3, "k": 3,
}
UNIT = {
    "kilogram": ("mass_g", 3), "kg": ("mass_g", 3), "g": ("mass_g", 0), "gram": ("mass_g", 0),
    "mg": ("mass_g", -3), "milligram": ("mass_g", -3), "mcg": ("mass_g", -6),
    "ug": ("mass_g", -6), "μg": ("mass_g", -6), "microgram": ("mass_g", -6),
    "l": ("volume_l", 0), "liter": ("volume_l", 0), "litre": ("volume_l", 0),
    "ml": ("volume_l", -3), "milliliter": ("volume_l", -3), "millilitre": ("volume_l", -3),
}
CITE = re.compile(
    r"(?<!\w)(?P<label>§{1,2}|sections?|sec\.?|articles?|art\.?|titles?|"
    r"regulations?|directives?|acts?|p\.\s*l\.?|u\.\s*s\.\s*c\.?|c\.\s*f\.\s*r\.?)"
    r"\s*(?:(?:\((?:EU|EC|EEC)\))\s*)?(?:no\.?\s*)?"
    r"(?P<id>\d+(?:[./–-]\d+)*[a-z]?(?:\([a-z0-9]+\))*)(?!\w)",
    re.I,
)
CITE_LABEL = re.compile(
    r"§{1,2}|\b(?:sections?|sec\.?|u\.\s*s\.\s*c\.?|c\.\s*f\.\s*r\.?|"
    r"articles?|art\.?|titles?|regulations?|directives?|acts?|p\.\s*l\.)\b",
    re.I,
)
FEDERAL = re.compile(
    r"\b(\d+)\s+(U\.?\s*S\.?\s*C\.?|C\.?\s*F\.?\s*R\.?)\s*"
    r"(?:§{1,2}\s*|(?:section|sec\.?)\s+)?"
    r"(\d+(?:\.\d+)*[a-z]?(?:\([a-z0-9]+\))*)(?!\w)",
    re.I,
)
PERIOD = re.compile(r"\b(?:FY\s*['’]?\d{2,4}|Q[1-4]|[12]H|10[-‐‑ ]?[KQ])\b", re.I)
ACCOUNT = re.compile(
    r"\b(?:non[- ]GAAP|GAAP|IFRS|EPS|EBITDA|revenues?|net income|operating income|"
    r"net loss(?:es)?|operating loss(?:es)?|impairments?|dividends?)\b",
    re.I,
)
POL = {
    "medical": re.compile(r"\b(?:did not|failed to|no|not|without|never|neither|contraindicated)\b", re.I),
    "legal": re.compile(r"\b(?:shall not|must not|may not|not required|prohibited|exempt|shall|must|required)\b", re.I),
    "finacc": re.compile(
        r"\b(?:net loss(?:es)?|operating loss(?:es)?|loss(?:es)?|declin(?:ed|e)|decreas(?:ed|e)|"
        r"fell|negative|gain(?:ed|s)?|increas(?:ed|e)|rose|profit(?:s)?|positive|net income|operating income)\b",
        re.I,
    ),
}
MED = re.compile(r"(?<!\w)(?:mmol/l|mg/dl|mmhg|mcg|ug|μg|mg|kg|ml|iu|g|l|CI)\b|%|\bp\s*(?:<=|<|≤)|\bn\s*=", re.I)


def scan_science(raw):
    original = unicodedata.normalize("NFKC", raw).replace("−", "-").replace("‑", "-")
    text = SCI_PLACEHOLDER.sub(lambda m: "@" * len(m[0]), original)
    anchors, numbers, signs = Counter(), [], set()
    tagged, ignore = {}, set()
    for m in SCI_STRUCT.finditer(text):
        label = {"fig": "figure", "eq": "equation"}.get(m[1].lower(), m[1].lower())
        key = label + ":" + m[2].lower()
        anchors[key] += 1
        for n in SCI_NUMBER.finditer(text, *m.span(2)):
            tagged[n.start()] = key
    for m in SCI_LABEL.finditer(text):
        label = re.sub(r"[\s.^]", "", m[0].lower())
        anchors["science:" + label] += 1
        if label == "r2":
            ignore.add(m.end() - 1)
    for m in SCI_CI.finditer(text):
        for group, key in ((1, "ci_low"), (2, "ci_high")):
            tagged[m.end(group) - len(m[group].lstrip("+-"))] = key
    for m in SCI_POL.finditer(text):
        sign = "significant" if m[0].lower() == "significant" else "nonsignificant"
        anchors["polarity:" + sign] += 1
        signs.add(sign)
    for m in SCI_NUMBER.finditer(text):
        if m.start() in ignore:
            continue
        before = text[max(0, m.start() - 40) : m.start()]
        prefix = before.rstrip()
        negative = prefix.endswith("-") and not prefix[-2:-1].isdigit()
        if prefix.endswith(("-", "+")):
            prefix = prefix[:-1].rstrip()
        stat = SCI_STAT.search(prefix)
        typ = tagged.get(m.start(), "scalar")
        if typ == "scalar" and prefix.endswith("±"):
            typ = "uncertainty"
        elif typ == "scalar" and stat:
            name = re.sub(r"[\s^]", "", stat[1].lower())
            op = {"≤": "<=", "≥": ">=", ":": "="}.get(stat[2], stat[2])
            if op or name in {"ci", "df", "r2"}:
                typ = name + (op or "=")
        inequality = SCI_INEQUALITY.search(prefix)
        if inequality:
            op = inequality[0].replace("≤", "<=").replace("≥", ">=")
            if typ == "scalar":
                typ = "bound" + op
            signs.add("inequality:" + op)
        unit = SCI_UNIT_RE.match(text, m.end())
        dim, exp = SCI_UNITS[unit[1]] if unit else ("", 0)
        if dim:
            typ = (typ + "|" if typ != "scalar" else "") + "unit:" + dim
        digits = m[0].replace(",", "")
        with localcontext() as ctx:
            ctx.prec = max(28, len(digits))
            value = Decimal(digits).scaleb(exp)
            if negative:
                value = -value
        if typ != "scalar":
            anchors["type:" + typ] += 1
        numbers.append((typ, value, original[max(0, m.start() - 30) : m.end() + 35]))
    return numbers, anchors, signs


def cite_label(s):
    s = re.sub(r"[\s.]", "", s.lower()).rstrip("s")
    return {"§": "section", "§§": "section", "sec": "section", "art": "article"}.get(s, s)


def polarity(domain, s):
    if domain == "medical":
        return "negative"
    if domain == "legal":
        return "mandatory" if s in ("shall", "must", "required") else "restrictive"
    return "negative" if re.search(r"loss|declin|decreas|fell|negative", s) else "positive"


def scan(raw, domain):
    if domain == "sciwrite":
        return scan_science(raw)
    text = unicodedata.normalize("NFKC", raw).replace("−", "-")
    anchors, numbers, signs = Counter(), [], set()
    tagged = {}
    if domain == "legal":
        for m in CITE_LABEL.finditer(text):
            anchors["citation:" + cite_label(m[0])] += 1
        for m in CITE.finditer(text):
            label = cite_label(m["label"])
            key = label + ":" + m["id"].lower().replace("–", "-")
            anchors[key] += 1
            for n in NUM.finditer(text, *m.span("id")):
                tagged[n.start()] = key
        for m in re.finditer(r"\b(\d+)\s+(U\.\s*S\.\s*C\.?|C\.\s*F\.\s*R\.?)", text, re.I):
            tagged[m.start(1)] = "title:" + cite_label(m[2])
        for m in FEDERAL.finditer(text):
            code = cite_label(m[2])
            tagged[m.start(1)] = "title:" + code
            key = f"federal:{m[1]}:{code}:{m[3].lower()}"
            anchors[key] += 1
            for n in NUM.finditer(text, *m.span(3)):
                tagged[n.start()] = key
    elif domain == "finacc":
        for m in PERIOD.finditer(text):
            key = re.sub(r"[\s'’‐‑-]", "", m[0].upper())
            if key.startswith("FY") and len(key) == 4:
                key = "FY" + ("19" if int(key[2:]) >= 70 else "20") + key[2:]
            anchors["period:" + key] += 1
            for n in NUM.finditer(text, *m.span()):
                tagged[n.start()] = "period:" + key
        for m in ACCOUNT.finditer(text):
            name = m[0].lower().replace("non gaap", "non-gaap")
            name = re.sub(r"losses$", "loss", name)
            anchors["account:" + (name[:-1] if name in ("revenues", "dividends", "impairments") else name)] += 1
    else:
        for m in MED.finditer(text):
            k = re.sub(r"\s", "", m[0].lower())
            anchors["medical:" + UNIT.get(k, (k, 0))[0]] += 1
    for m in POL[domain].finditer(text):
        sign = polarity(domain, m[0].lower())
        signs.add(sign)
        anchors["polarity:" + sign] += 1
    for m in NUM.finditer(text):
        before = text[max(0, m.start() - 32) : m.start()]
        after = text[m.end() : m.end() + 55]
        pre = PREFIX.search(before)
        cur = (pre["cur"] or "").lower().replace("us$", "$")
        typ = CURRENCY.get(cur, "scalar")
        s, unit, end = "", "", 0
        post = SUFFIX.match(after)
        if post:
            s, unit, end = post["scale"] or "", post["unit"] or "%", post.end()
        else:
            scale = SCALE_ONLY.match(after)
            if scale:
                s, end = scale[1], scale.end()
        exp = POW.get(s.lower(), 0)
        unit = unit.lower()
        if unit in CURRENCY:
            typ = CURRENCY[unit]
        elif unit:
            simple = unit.removesuffix("s")
            if (
                unit in ("%", "per cent", "percent", "percentage")
                or unit.startswith(("percentage point", "basis point"))
                or unit in ("bp", "bps")
            ):
                typ = "percent"
                if unit.startswith(("basis", "bp")):
                    exp -= 2
            elif domain == "medical" and simple in UNIT:
                typ, power = UNIT[simple]
                exp += power
            elif domain == "medical" and unit in ("mmhg", "mg/dl", "mmol/l", "iu"):
                typ = unit
            elif domain == "legal" and simple in ("day", "month", "year"):
                typ = "deadline:" + simple
        if domain == "medical" and typ == "scalar":
            qualifier = re.search(r"\b(p\s*(?:<=|<|≤)|n\s*=)\s*$", before, re.I)
            if qualifier:
                typ = re.sub(r"\s", "", qualifier[1].lower()).replace("≤", "<=")
        typ = tagged.get(m.start(), typ)
        neg = pre["s1"] == "-" or pre["s2"] == "-"
        if pre.start() and before[pre.start() - 1].isdigit() and pre[0].startswith("-"):
            neg = False
        if pre["open"] and after[end:].lstrip().startswith(")") and (typ in ("USD", "EUR", "GBP") or domain == "finacc"):
            neg = True
        digits = typ.removeprefix("period:FY") if typ.startswith("period:FY") else m[0].replace(",", "")
        with localcontext() as ctx:
            ctx.prec = max(28, len(digits) + 2)
            value = Decimal(digits).scaleb(exp)
            if neg:
                value = -value
        if typ != "scalar":
            anchors["type:" + typ] += 1
        numbers.append((typ, value, text[max(0, m.start() - 30) : min(len(text), m.end() + 35)]))
    return numbers, anchors, signs


def smooth_score(scale_mismatch_flag, target_num_count, num_precision):
    """Zero on a scale mismatch, one for numberless targets, else precision squared."""
    if scale_mismatch_flag:
        return 0.0
    return num_precision**2 if target_num_count else 1.0


def verify(source, target, domain, evidence=False):
    if domain not in DOMAINS:
        raise ValueError(domain)
    sn, sa, ss = scan(source, domain)
    tn, ta, ts = scan(target, domain)
    values = defaultdict(set)
    for typ, value, _ in sn:
        values[typ].add(value)
    misses, scale, sign = [], False, False
    cash = cash_ok = 0
    for typ, value, context in tn:
        ok = value in values[typ]
        if typ in ("USD", "EUR", "GBP"):
            cash += 1
            cash_ok += ok
        if not ok:
            misses.append(context)
            if value:
                with localcontext() as ctx:
                    ctx.prec = max(28, len(value.as_tuple().digits) + 2)
                    powers = (-12, -9, -6, -3, 3, 6, 9, 12)
                    if domain == "sciwrite" and "unit:" in typ:
                        powers = SCALE_STEPS[typ.split("unit:")[-1]]
                    scale |= any(value.scaleb(p) in values[typ] for p in powers)
                    sign |= -value in values[typ]
    na, ng = sum(ta.values()), sum(n for k, n in ta.items() if k in sa)
    n, h = len(tn), len(misses)
    risk = bool(sign or (ts and ss and ts.isdisjoint(ss)) or (domain == "medical" and bool(ts) != bool(ss)))
    if domain == "sciwrite":
        risk = bool(sign or ts - ss)
    strict = h == 0 and not scale and (domain != "sciwrite" or ng == na and not risk)
    out = dict(
        target_num_count=n,
        num_grounded_count=n - h,
        num_precision=(n - h) / n if n else None,
        has_target_numbers=bool(n),
        num_hallucination_count=h,
        target_anchor_count=na,
        anchor_grounded_count=ng,
        anchor_precision=ng / na if na else None,
        target_currency_count=cash,
        currency_grounded_count=cash_ok,
        currency_precision=cash_ok / cash if cash else None,
        scale_mismatch_flag=scale,
        polarity_flip_risk_flag=risk,
        gate0_strict_pass=strict,
        gate0_smooth_score=smooth_score(scale, n, (n - h) / n if n else None),
    )
    if evidence:
        out["ungrounded_target_contexts"] = misses[:5]
        if domain == "sciwrite":
            out["unsupported_target_anchors"] = [k for k in ta if k not in sa][:5]
    return out


def self_test():
    cases = [
        ("finacc", "Revenue was USD 12.5 million.", "Revenue was $12,500,000.", True),
        ("finacc", "Net loss ($12.5 million).", "Net loss -USD 12.5mn.", True),
        ("finacc", "The rate rose by 25 bps.", "It rose by 0.25%.", True),
        ("finacc", "The rate was 2%.", "The rate was 3%.", False),
        ("finacc", "Cost was €2bn.", "Cost was EUR 2 million.", False),
        ("finacc", "Assets were $20.", "Assets were £20.", False),
        ("medical", "Dose: 0.5 mg.", "Dose: 500 mcg.", True),
        ("medical", "Dose: 0.5 mg.", "Dose: 5 mg.", False),
        ("legal", "Section 12 requires payment in 30 days.", "Sec. 12 requires payment in 30 days.", True),
        ("legal", "Section 12 lists 30 days.", "Section 30 applies.", False),
        ("legal", "Section 3(a) applies.", "Section 3(b) applies.", False),
        ("legal", "Under 18 U.S.C. § 922(a).", "See 18 USC 922(a).", True),
        ("legal", "18 U.S.C. § 922 and 42 U.S.C. § 12.", "See 42 USC 922.", False),
        ("legal", "Regulation (EU) No 5/2012; there were 12 cases.", "Regulation (EU) No 12/2012.", False),
        ("finacc", "FY2024 revenue was £2 billion.", "FY24 revenue was GBP 2bn.", True),
        ("finacc", "FY1924 revenue was £2 billion.", "FY2024 revenue was £2 billion.", False),
        ("medical", "No response.", "No response.", True),
    ]
    abstract = "Figure 2 reports a significant change (n=42, p < 0.05) after 5 mg over 10 km."
    cases.append(("sciwrite", abstract, abstract.replace("Figure", "Fig."), True))
    for old, new in (
        ("0.05", "0.01"), ("n=42", "n=2"), ("5 mg", "5 kg"), ("10 km", "10 m"),
        ("p <", "p <="), ("significant", "not significant"), ("Figure 2", "Table 2"),
    ):
        cases.append(("sciwrite", abstract, abstract.replace(old, new), False))
    cases.extend([
        ("sciwrite", "R² = .85, df = 9, 95% CI [3, 5].", "R^2=.85, df=9, CI [3, 5].", True),
        ("sciwrite", "R2=.85 and 9 runs.", "R²=9.", False),
        ("sciwrite", "95% CI [3, 5] and 9 trials.", "CI [3, 9].", False),
        ("sciwrite", "5 ± 2 μm", "5 ± 2000 nm", True),
        ("sciwrite", "3 ± 2 mg", "3 ± 2 kg", False),
        ("sciwrite", "Eq. 3 in Section 4 (Lee et al.).", "Equation 3 in Section 4.", True),
        ("sciwrite", "No significant change.", "A non-significant change.", True),
        ("sciwrite", "Temperature ≤ 5 K", "Temperature > 5 K", False),
        ("sciwrite", "Equation @xmath743", "743", False),
        ("sciwrite", "R²=.2 and @xmath9", "R2=.2", True),
    ])
    for d, s, t, expected in cases:
        assert verify(s, t, d)["gate0_strict_pass"] == expected, (d, s, t)
    assert verify("£2bn", "£2mn", "finacc")["scale_mismatch_flag"]
    assert verify("shall pay", "shall not pay", "legal")["polarity_flip_risk_flag"]
    assert verify("No response.", "No response.", "medical")["num_precision"] is None
    for source, target in (("5 mg", "5 kg"), ("10 km", "10 m"), ("2 mm", "2 cm")):
        gate = verify(source, target, "sciwrite")
        assert gate["scale_mismatch_flag"] and gate["gate0_smooth_score"] == 0
    assert verify("words", "words", "sciwrite")["gate0_smooth_score"] == 1
    assert verify("n=10", "n=10 and p<.04", "sciwrite")["gate0_smooth_score"] == 0.25
    return dict(pair_cases=len(cases), additional_assertions=8, passed=True)


def inputs(parser):
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    a = parser.add_mutually_exclusive_group(required=True)
    a.add_argument("--source", type=Path)
    a.add_argument("--source-text")
    b = parser.add_mutually_exclusive_group(required=True)
    b.add_argument("--candidate", type=Path)
    b.add_argument("--text")


def texts(args):
    return (
        args.source.read_bytes().decode("utf-8-sig") if args.source else args.source_text,
        args.candidate.read_bytes().decode("utf-8-sig") if args.candidate else args.text,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--self-test"]:
        result = self_test()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        inputs(parser)
        args = parser.parse_args()
        result = verify(*texts(args), args.domain, evidence=True)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
