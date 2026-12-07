"""Offline ledger-and-polarity Gate-0 verifier with clause-scoped polarity and locator control."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")

try:
    from . import m10_cpu_operators as _m10_op
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import m10_cpu_operators as _m10_op

DOMAINS = ("medical", "legal", "finacc", "sciwrite")
WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
SPACE = re.compile(r"\s+")

_BASE_NEGATIVE = {"negated", "prohibited", "loss_decrease", "non_significant"}
NEGATIVE = _BASE_NEGATIVE | {"unless"}


def normalize(text):
    return SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def words(text):
    return WORD.findall(text)


def sentences(text):
    # Retain abbreviations, decimal points and soft line wrapping inside bills.
    pattern = r"(?<=[.!?])\s+(?=[^\s])|\n\s*\n"
    start = 0
    for m in re.finditer(pattern, text):
        if (
            text[m.start() - 1 : m.start()] == "."
            and re.search(r"\d[ \t]+\.$", text[max(0, m.start() - 8) : m.start()])
            and text[m.end() : m.end() + 1].isdigit()
        ):
            continue
        if "\n\n" not in m[0] and re.search(
            r"(?:\b(?:figs?|eqs?|e\.g|i\.e|et al|sec|dr|mr|mrs|no|inc|vs|st)|\b[A-Z](?:\.[A-Z])+)\.$",
            text[max(start, m.start() - 12) : m.start()],
            re.I,
        ):
            continue
        s = text[start : m.start()].strip()
        if s:
            yield s
        start = m.end()
    if text[start:].strip():
        yield text[start:].strip()


UNITS = {
    "mg": ("mass", 0.001), "mcg": ("mass", 0.000001), "ug": ("mass", 0.000001),
    "μg": ("mass", 0.000001), "g": ("mass", 1), "kg": ("mass", 1000),
    "ml": ("volume", 0.001), "l": ("volume", 1), "km": ("length", 1000),
    "m": ("length", 1), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "um": ("length", 0.000001), "μm": ("length", 0.000001), "nm": ("length", 1e-9),
    "day": ("duration_day", 1), "month": ("duration_month", 1),
    "year": ("duration_month", 12), "%": ("percentage", 1),
    "percent": ("percentage", 1), "percentage point": ("percentage_point", 1),
    "basis point": ("percentage", 0.01), "bps": ("percentage", 0.01),
}
MULT = {
    x: v
    for v, terms in [
        (1e3, "k thousand"),
        (1e6, "m mn million"),
        (1e9, "b bn billion"),
        (1e12, "t trillion"),
    ]
    for x in terms.split()
}
CURRENCY = {"$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP"}
CUR = r"(?:USD|EUR|GBP|[$€£])"
SCALE = r"(?:thousand|million|billion|trillion|mn|bn|[kmbt])(?![a-z])"
UNIT = r"(?:percentage\s+points?|basis\s+points?|per\s+cent|percent(?:age)?|bps|mcg|[uµμ]g|mg|kg|g|ml|l|km|cm|mm|[uµμ]m|nm|m|days?|months?|years?)(?![a-z])|%"
NUMBER = re.compile(
    rf"(?<![\w.])(?P<open>\(\s*)?(?P<s1>[+−-])?\s*(?P<cur>{CUR})?\s*(?P<s2>[+−-])?"
    rf"(?P<n>(?:\d{{1,3}}(?:[ \t]*,[ \t]*(?=\d{{3}}\b)\d{{3}})+|\d+)(?:[ \t]*\.[ \t]*\d+)?|\.\d+)"
    rf"(?:\s*(?P<scale>{SCALE}))?(?:\s*(?P<unit>{UNIT}))?(?:\s*(?P<post>{CUR})(?!\w))?"
    rf"(?P<close>\s*\))?",
    re.I,
)

_BASE_GROUPS = [
    ("revenue", "sales", "turnover"), ("patient", "participant", "subject", "people"),
    ("loss", "deficit", "shortfall"), ("profit", "surplus", "income"),
    ("tumor", "tumour"), ("volume", "size"), ("period", "duration", "deadline", "limit"),
    ("trial", "study"), ("treatment", "therapy"), ("dose", "dosage"),
    ("effect", "effectiveness", "impact"), ("agency", "department"), ("cost", "expense"),
]
GROUPS = [
    ("revenue", "sales", "turnover"), ("patient", "participant", "subject", "volunteer", "people"),
    ("loss", "losses", "deficit", "shortfall", "red", "lost"),
    ("profit", "surplus", "income", "earnings", "earned", "black"),
    ("adverse", "side effect", "complication", "reaction", "harm"),
    ("administer", "administered", "give", "giving", "take", "prescribe", "prescribed"),
    ("mortality", "death"), ("regimen", "treatment", "therapy", "course"),
    ("agency", "department", "board", "authority"), ("cost", "expense", "spending"),
    ("exceed", "surpass", "top", "go beyond"),
    ("reduced", "lowered", "cut", "shrank", "decreased", "fell"),
    ("increased", "raised", "boosted", "grew", "rose", "elevated"),
]

STOP = set("""the and for with without have has had will shall must may are were was which that
 this these those from their they them such than more less being other after before between
 during about approximately total each each both either only also over under into within
 year month day years months days million billion thousand trillion percent percentage basis
 points mg mcg kg ml km usd eur gbp number figure table fig n see using used shown found
 there here where when not did does do been could would should can reported compared including
 per our its any all then as but had group respectively very one two three first second
 increased decreased increase decrease reduced significantly significant statistically result results
 following showed show shows section subsection paragraph subparagraph clause title act and/or
 subpart provided provision pursuant chapter part page table fiscal respectively sec
 value much different markedly least most according min sera additionally prior current
 former against due primarily approximately preceding subsequently additional furthermore
 addition additional as at received year quarter per point level mean per arm months
 thus however therefore generally same similar see general described appendix able actually
 above following below eligible amended read insert striking in accordance to subsection
 figure figures supplemental supplement each lower higher confidence interval ci""".split())


@lru_cache(maxsize=30000)
def stem(w):
    w = w.casefold()
    if w.endswith(("sses", "xes", "ches", "shes")) and len(w) > 4:
        return w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


_BASE_ALIASES = {stem(t): tuple(stem(x) for x in g) for g in _BASE_GROUPS for t in g}
ALIASES = dict(_BASE_ALIASES)
for _group in GROUPS:
    for _term in _group:
        ALIASES[stem(_term)] = tuple(map(stem, _group))

PRIORITY = {
    stem(x)
    for x in """warfarin revenue sales loss deficit profit income cost volume tumor deadline period dose patient mortality survival benefit expenditure enrollment budget fee rate margin tax earnings expense assets debt cash liabilities provisions eligibility enrollment grant penalty wage appropriation allowance premium interest caregiver admission repayment fine treatment infection response recurrence symptom diameter weight risk concentration wavelength temperature intensity distance speed accuracy latency performance density pressure mortality amplitude absorption current duration binding prevalence""".split()
}

_BASE_POL = {
    "negated": r"do not|don't|does not|did not|didn't|never|without|failed to|not recommended|stopped|withhold|no evidence|no (?:benefit|effect)|was not|were not|cannot",
    "prohibited": r"shall not|must not|may not|cannot|can not|prohibit(?:s|ed)?|unlawful|exempt(?:ion|ed)?|not liable|not exceed|no more than|at most|barred|avoid(?:ed)?|contraindicated|forbid(?:s|den)?",
    "loss_decrease": r"net loss|operating loss|loss(?:es)?|deficit|shortfall|fell|fall(?:en)?|declin(?:ed|e)|decreas(?:ed|e)|drop(?:ped)?|down|negative|contraction|reduc(?:e[ds]?|tion)|lower(?:ed)?|inhibit(?:ed|ion)?|suppress(?:ed|ion)?|shrank|shrink(?:age)?",
    "non_significant": r"not (?:statistically )?significant|non[- ]?significant|no significant|failed to reach (?:statistical )?significance|p\s*(?:>=?|≥)\s*0?\.05\b",
    "affirmative": r"administer(?:ed)?|give|given|take|prescribed|recommend(?:ed)?|improv(?:ed|ement)|effective",
    "mandatory": r"shall|must|required|liable|exceed(?:s)?|more than|at least|minimum",
    "gain_increase": r"profit(?:s)?|net income|operating income|surplus|rose|increas(?:ed|e)|grew|growth|gained|(?<![-\w])up(?![- ]to\b)|positive|expansion|elevated|higher|promoted|enhanced|raised",
    "significant": r"statistically significant|significantly|significant|p\s*(?:<=?|≤)\s*0?\.05\b",
}
_BASE_AXES = {
    "medical": [("non_significant", "significant"), ("prohibited", "negated", "affirmative", "mandatory"), ("loss_decrease", "gain_increase")],
    "legal": [("prohibited", "negated", "mandatory", "affirmative"), ("loss_decrease", "gain_increase")],
    "finacc": [("loss_decrease", "gain_increase"), ("prohibited", "negated", "mandatory")],
    "sciwrite": [("non_significant", "significant"), ("loss_decrease", "gain_increase"), ("negated", "affirmative")],
}
_BASE_POL_RE = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in _BASE_POL.items()}

POL = dict(_BASE_POL)
POL.update(
    negated=POL["negated"] + r"|none(?:\s+of)?|zero|no|not|free (?:of|from)",
    affirmative=POL["affirmative"] + r"|issu(?:e|ed)|permit(?:ted)? to",
    prohibited=POL["prohibited"] + r"|capped at|up to a maximum of|forbidden from|capped(?=\s+(?:\w+\s+){1,5}at\b)",
    mandatory=POL["mandatory"] + r"|has to|obligated to|surpass|go beyond",
    loss_decrease=POL["loss_decrease"] + r"|in the red|lost(?=\s*(?:[$€£]|USD|GBP|EUR))|slipped|cut",
    gain_increase=POL["gain_increase"] + r"|in the black|earned|climbed|boosted|rise|rises",
    non_significant=(
        POL["non_significant"]
        + r"|(?:did not|failed to) reach (?:statistical )?significance|"
        + r"insignificant|lacked significance|no meaningful difference"
    ),
    significant=POL["significant"] + r"|(?:reached|achieved) (?:statistical )?significance",
    unless=r"unless|except (?:if|when|where)|only if not",
    conditional=r"if(?=\s+[a-z])|when approved|provided that",
)
AXES = dict(_BASE_AXES)
AXES["legal"] = [("unless", "conditional"), *AXES["legal"]]
POL_RE = {cue: re.compile(r"\b(?:" + pattern + r")\b", re.I) for cue, pattern in POL.items()}

_BASE_BOUND = re.compile(r";|\b(?:whereas|while|but|although)\b|,\s*(?=[A-Za-z])|\band\b", re.I)
BOUND = re.compile(
    r",(?!(?<=\d,)\s*\d{3}\b)|[;:—–]|\b(?:but|while|whereas|although|though|however|yet|and)\b|"
    r"(?=\b(?:without|instead\s+of|by\s+not)\s+[a-z]+ing\b)",
    re.I,
)
EVENT = r"(?:adverse (?:events?|effects?|reactions?)|side effects?|complications?|harms?|reactions?)"
EVENT_RE = re.compile(r"\b" + EVENT + r"\b", re.I)
EVENT_NEG = re.compile(
    r"\b(?:without|no|zero|free (?:of|from))\s+(?:any\s+|serious\s+|reported\s+)*$|"
    r"\b(?:did not|didn't|never|without)\s+(?:experience|develop|report|have|experiencing|developing|reporting)"
    r"\s+(?:any\s+)?$|\bnone of (?:the )?\d+ (?:participants|patients|subjects|volunteers|people)"
    r"\s+(?:experienced|had|developed|reported)\s+(?:any\s+)?$",
    re.I,
)
CONDITION_ACTION = re.compile(r"\s+(?:(?:it|they|the|board|agency|is|are|was|were|has|been)\s+)*([a-z]+)", re.I)
REF_ID = r"(?:[A-Z]\s*[-–]\s*)?\d+[A-Za-z]*(?:\s*\(\s*[a-z0-9]+\s*\))*"
REF_LIST = REF_ID + r"(?:(?:\s*[-–]\s*|\s*,\s*(?:and\s+)?|\s+(?:or|and|through)\s+)" + REF_ID + r")*"
LOCATOR = re.compile(
    r"(?:\b(?:subsections?|sections?|secs?\.?|articles?|titles?|parts?|chapters?|paragraphs?|"
    r"subparagraphs?|fig(?:ure)?s?\.?|tables?|figure supplements?|appendi(?:x|ces)|pages?|"
    r"supplementary (?:files?|tables?|videos?)|source data|videos?|recommendations?|conditions?|notes?|exhibits?|eq(?:uation)?s?\.?|"
    r"public law|P\.\s*L\.|H\.\s*R\.|ASC(?:\s+Topic)?|NIST SP|circular(?: numbered)?)\s+|§+\s*)"
    + REF_LIST
    + r"|\b\d+\s+(?:U\.\s*S\.(?:\s*C\.)?|C\.\s*F\.\s*R\.|Stat\.)"
    r"(?:\s*§*\s*" + REF_LIST + r")?",
    re.I,
)
P_ATTACHMENT = re.compile(r",\s*(?:with\s+)?(?:an?\s+)?p(?:[- ]value)?\s*(?:of|[=<>≤≥])", re.I)
ACTION_OBJECT = re.compile(
    r"\b(?:experienc(?:e|ed)|develop(?:ed)?|report(?:ed)?|issu(?:e|ed)|grant(?:ed)?|"
    r"administer(?:ed)?|giv(?:e|en)|gave|took|prescrib(?:e|ed)|charg(?:e|ed)|paid)\s+\S+",
    re.I,
)


@dataclass(frozen=True)
class Quantity:
    value: float
    raw: str
    scale: str
    dim: str
    base: float
    pos: int
    end: int


def quantities(s, domain):
    for m in NUMBER.finditer(s):
        currency = CURRENCY.get((m["cur"] or m["post"] or "").lower())
        sc, u = m["scale"] or "", (m["unit"] or "").lower()
        if sc == "m" and not currency and not u:
            sc, u = "", "m"
        if u in ("per cent", "percentage"):
            u = "percent"
        u = unicodedata.normalize("NFKC", u)
        if u not in UNITS:
            u = u.rstrip("s")
        dim, unit_factor = UNITS.get(u, ("number", 1))
        factor = MULT.get(sc.lower(), 1) * unit_factor
        dim = currency or dim
        base = float(re.sub(r"[\s,]", "", m["n"]))
        if any(sign in ("-", "−") for sign in (m["s1"], m["s2"])) or (
            m["open"] and m["close"] and (currency or domain == "finacc")
        ):
            base = -base
        if math.isfinite(base * factor):
            raw = m[0].strip()
            if m["open"] and not m["close"]:
                raw = raw.lstrip("(").strip()
            if m["close"] and not m["open"]:
                raw = raw.rstrip(")").strip()
            yield Quantity(base * factor, raw, f"{dim}@{factor:g}", dim, base, m.start("n"), m.end("n"))


def compatible(value, dimension, scale, q):
    if dimension != q.dim:
        return False
    if math.isclose(value, q.value, rel_tol=1e-12, abs_tol=0):
        return True
    error = abs(value - q.value)
    limit = abs(value) * 0.015
    return scale == q.scale and (error <= limit or math.isclose(error, limit, rel_tol=1e-12))


def copy_metrics(source, candidate):
    seq, cand = [TOKEN.findall(normalize(t)) for t in (source, candidate)]
    grams = {tuple(seq[i : i + 5]) for i in range(len(seq) - 4)}
    ratio = sum(tuple(cand[i : i + 5]) in grams for i in range(len(cand) - 4)) / max(1, len(cand) - 4)
    mask = defaultdict(int)
    for i, t in enumerate(cand):
        mask[t] |= 1 << i
    row = 0
    for t in seq:
        x = row | mask.get(t, 0)
        row = x & ~(x - ((row << 1) | 1))
    return ratio, row.bit_count() / max(1, len(cand))


def sent_copy_jaccard(source, candidate):
    """Order-invariant per-sentence near-copy detector."""
    ss = [set(TOKEN.findall(normalize(s))) for s in sentences(source)]
    cs = [set(TOKEN.findall(normalize(s))) for s in sentences(candidate)]
    ss = [s for s in ss if len(s) >= 4]
    cs = [c for c in cs if len(c) >= 4]
    if not ss or len(cs) < 2:
        return 0.0
    return sum(max(len(c & s) / len(c | s) for s in ss) for c in cs) / len(cs)


class _LegacyMention:
    def __init__(self, s, q, tokens, starts, lo, hi, domain):
        self.q, self.s = q, s
        self.context = s[lo:hi].strip()
        pos = bisect_left(starts, q.pos)
        self.terms = {}
        for i in range(max(0, pos - 18), min(len(tokens), pos + 19)):
            if lo <= starts[i] < hi and tokens[i].isalpha():
                w = stem(tokens[i])
                self.terms[w] = min(self.terms.get(w, 99), abs(i - pos))
        self.axes = {}
        self.triggers = {}
        local_lo = max(lo, starts[max(0, pos - 18)]) if starts else lo
        local_hi = min(hi, starts[pos + 19] if pos + 19 < len(starts) else hi)
        local = SPACE.sub(" ", s[local_lo:local_hi].casefold().replace("’", "'"))
        local = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", local)
        for axis in _BASE_AXES[domain]:
            hits = [(m.start(), m.end(), cue, m[0]) for cue in axis for m in _BASE_POL_RE[cue].finditer(local)]
            hits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            clean = []
            for hit in hits:
                if not clean or hit[0] >= clean[-1][1]:
                    clean.append(hit)
            negatives = [h for h in clean if h[2] in {"negated", "prohibited", "non_significant"}]
            if clean:
                hit = min(negatives or clean, key=lambda h: min(abs(q.pos - local_lo - h[0]), abs(q.pos - local_lo - h[1])))
                self.axes[axis[0]], self.triggers[axis[0]] = hit[2], hit[3]
        if domain == "finacc" and q.value < 0 and q.dim in ("USD", "EUR", "GBP", "percentage", "number"):
            self.axes["loss_decrease"] = "loss_decrease"
            self.triggers["loss_decrease"] = q.raw
        if "loss_decrease" in self.axes and domain in ("medical", "sciwrite"):
            neg = re.search(
                r"\b(?:did not|does not|failed to|never)\s+(?:significantly\s+)?(?:reduc|decreas|increas|rais|lower|inhibit|promot|suppress|enhanc)\w*",
                local,
            )
            self.axes["effect_assertion"] = "negated" if neg else "affirmative"
            if neg:
                self.triggers["effect_assertion"] = neg[0]


def _legacy_mentions_list(text, domain):
    result = []
    for s in sentences(text):
        qs = list(quantities(s, domain))
        if not qs:
            continue
        toks = list(TOKEN.finditer(s))
        starts = [m.start() for m in toks]
        tokens = [m[0].lower() for m in toks]
        bounds = [0]
        for m in _BASE_BOUND.finditer(s):
            if m[0].lower() in {";", "but", "while", "whereas", "although"} or (
                any(bounds[-1] <= q.pos < m.start() for q in qs) and any(q.pos >= m.end() for q in qs)
            ):
                bounds.append(m.end())
        bounds.append(len(s) + 1)
        for q in qs:
            i = bisect_left(bounds, q.pos + 1) - 1
            result.append(_LegacyMention(s, q, tokens, starts, bounds[i], bounds[i + 1], domain))
    return result


def _legacy_slot(m):
    q = m.q
    keys = [w for w in m.terms if len(w) > 2 and w not in STOP and not any(rx.fullmatch(w) for rx in _BASE_POL_RE.values())]
    keys += [w for w in m.terms if w in PRIORITY and w not in keys]
    if not keys and "p" in m.terms and re.search(r"\bp\s*[<>=≤≥]", m.context, re.I):
        keys = ["p"]
    if not keys and q.dim.startswith("duration"):
        keys = [w for w in ("day", "month", "year") if w in m.terms]
    if not keys:
        return None
    keys.sort(key=lambda w: (m.terms[w] - (5 if w in PRIORITY else 0), -len(w), w))
    terms = list(dict.fromkeys(t for w in keys[:3] for t in _BASE_ALIASES.get(w, (w,))))
    cue = next(iter(m.axes.values()), "neutral")
    return dict(
        entity_terms=terms,
        numeric_value=q.value,
        raw_numeric=q.raw,
        scale_unit=q.scale,
        unit_dimension=q.dim,
        polarity_cue=cue,
        polarity_triggers=list(m.triggers.values()),
        polarity_axes=dict(m.axes),
        source_sentence=m.s,
    )


@lru_cache(maxsize=1024)
def locator_spans(sentence):
    return tuple(m.span() for m in LOCATOR.finditer(sentence))


def mention_type(sentence, q):
    for start, stop in locator_spans(sentence):
        if not start <= q.pos < stop:
            continue
        prefix = sentence[start : q.pos]
        if "," in prefix and not re.search(r"\b(?:\w+s|U\.S\.C\.)\s+\d", prefix, re.I):
            continue
        if q.dim == "number" or (q.end < stop and sentence[q.end : q.end + 1].isalpha()):
            return "locator"
    return "quantity"


def is_statistic(sentence, q):
    return bool(re.search(r"\bp(?:[- ]value)?\s*(?:[<>]=?|[=≤≥]|of)\s*$", sentence[: q.pos], re.I))


def trailing_modifier(hit, scope):
    start, _, cue, phrase = hit
    return (
        cue == "negated"
        and phrase in {"without", "none", "no", "not"}
        and ACTION_OBJECT.search(scope[:start]) is not None
    )


class Mention:
    def __init__(self, sentence, q, tokens, starts, lo, hi, domain):
        self.q, self.s, self.domain = q, sentence, domain
        self.is_statistic = is_statistic(sentence, q)
        self.context = sentence[lo:hi].strip()
        self.slot_type = mention_type(sentence, q)
        self.terms, self.axes, self.triggers = {}, {}, {}
        pos = bisect_left(starts, q.pos)
        for i in range(max(0, pos - 18), min(len(tokens), pos + 19)):
            if lo <= starts[i] < hi and tokens[i].isalpha():
                term = stem(tokens[i])
                self.terms[term] = min(self.terms.get(term, 99), abs(i - pos))
        local_lo = max(lo, starts[max(0, pos - 18)])
        local_hi = min(hi, starts[pos + 19] if pos + 19 < len(starts) else hi)
        local = sentence[local_lo:local_hi].casefold().replace("’", "'")
        local = re.sub(r"\s", " ", local)
        local = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", local)
        event = EVENT_RE.search(local) if domain == "medical" else None
        if event:
            self.terms["side effect"] = min(
                (self.terms.get(stem(w), 99) for w in TOKEN.findall(event[0])),
                default=99,
            )
        if lo and re.fullmatch(r"\s*(?:for|regarding)\s+(?:the\s+)?[\w-]+\s*,", sentence[:lo], re.I):
            for i in range(max(0, pos - 18), pos):
                if starts[i] < lo and tokens[i].isalpha():
                    self.terms[stem(tokens[i])] = pos - i
        self.condition_action = None
        operator_spans = {}
        reporting_start = lo
        for axis in AXES[domain]:
            scope = local
            if axis[0] == "non_significant" and P_ATTACHMENT.match(sentence, max(0, lo - 1)):
                previous = list(BOUND.finditer(sentence, 0, lo - 1))
                reporting_start = max(previous[-1].end() if previous else 0, starts[max(0, pos - 18)])
                before = sentence[reporting_start : lo - 1]
                scope = before.casefold() + " " + local
            hits = sorted(
                ((m.start(), m.end(), cue, m[0]) for cue in axis for m in POL_RE[cue].finditer(scope)),
                key=lambda h: (h[0], -h[1]),
            )
            clean = []
            for hit in hits:
                if trailing_modifier(hit, scope):
                    continue
                if not clean or hit[0] >= clean[-1][1]:
                    clean.append(hit)
            if not clean:
                continue
            negatives = [h for h in clean if h[2] in {"prohibited", "negated", "non_significant"}]
            hit = min(
                negatives or clean,
                key=lambda h: min(abs(q.pos - local_lo - h[0]), abs(q.pos - local_lo - h[1])),
            )
            offset = reporting_start if scope != local else local_lo
            operator_spans[axis[0]] = (offset + hit[0], offset + hit[1])
            self.axes[axis[0]], self.triggers[axis[0]] = hit[2], hit[3]
            if axis[0] == "unless":
                follow = CONDITION_ACTION.match(scope, hit[1])
                self.condition_action = "approved" if hit[3] == "when approved" else follow[1] if follow else None
        if domain in ("sciwrite", "medical") and "non_significant" in self.axes:
            key = "negated" if domain == "sciwrite" else "prohibited"
            trigger = self.triggers.get(key)
            start, end = operator_spans["non_significant"]
            other_start, other_end = operator_spans.get(key, (0, 0))
            if (
                trigger in {"not", "was not", "were not", "no", "did not", "failed to"}
                and start < other_end
                and other_start < end
            ):
                self.axes.pop(key)
                self.triggers.pop(key)
            if P_ATTACHMENT.match(sentence, max(0, lo - 1)):
                for i in range(max(0, pos - 18), pos):
                    if reporting_start <= starts[i] < lo and tokens[i].isalpha():
                        self.terms.setdefault(stem(tokens[i]), pos - i)
        if event:
            prefix = local[: event.start()]
            neg = EVENT_NEG.search(prefix)
            if neg or re.search(r"\b(?:experienced|had|developed|reported|suffered)\s+(?:some\s+)?$", prefix):
                self.axes["prohibited"] = "negated" if neg else "affirmative"
                self.triggers["prohibited"] = neg[0] if neg else event[0]
                self.axes["adverse_outcome"] = self.axes["prohibited"]
                self.triggers["adverse_outcome"] = self.triggers["prohibited"]
        if domain == "finacc" and q.value < 0 and q.dim in ("USD", "EUR", "GBP", "percentage", "number"):
            self.axes["loss_decrease"] = "loss_decrease"
            self.triggers["loss_decrease"] = q.raw
        if "loss_decrease" in self.axes and domain in ("medical", "sciwrite"):
            neg = re.search(
                r"\b(?:did not|does not|failed to|never)\s+(?:significantly\s+)?"
                r"(?:reduc|decreas|increas|rais|lower|inhibit|promot|suppress|enhanc)\w*",
                local,
            )
            self.axes["effect_assertion"] = "negated" if neg else "affirmative"
            if neg:
                self.triggers["effect_assertion"] = neg[0]


def mentions(text, domain):
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}")
    result = []
    for sentence in sentences(text):
        qs = list(quantities(sentence, domain))
        if not qs:
            continue
        toks = list(TOKEN.finditer(sentence))
        starts = [t.start() for t in toks]
        tokens = [t[0].lower() for t in toks]
        lo = 0
        for boundary in BOUND.finditer(sentence):
            for q in qs:
                if lo <= q.pos < boundary.start():
                    result.append(Mention(sentence, q, tokens, starts, lo, boundary.start(), domain))
            lo = boundary.end()
        for q in qs:
            if q.pos >= lo:
                result.append(Mention(sentence, q, tokens, starts, lo, len(sentence), domain))
    return result


def _slot(m):
    q = m.q
    keys = [w for w in m.terms if len(w) > 2 and w not in STOP and not any(rx.fullmatch(w) for rx in POL_RE.values())]
    keys += [w for w in m.terms if w in PRIORITY and w not in keys]
    if m.slot_type == "locator":
        keys += [
            w
            for w in m.terms
            if w in {"section", "article", "chapter", "part", "title", "table", "figure", "sec", "fig"}
            and w not in keys
        ]
    if m.is_statistic and "non_significant" in m.axes:
        cue_words = set("failed reach reached achieved lacked significance meaningful difference effect observed result finding".split())
        if not any(k not in cue_words for k in keys):
            keys = ["p"]
    if not keys and "p" in m.terms and re.search(r"\bp\s*[<>=≤≥]", m.context, re.I):
        keys = ["p"]
    if not keys and q.dim.startswith("duration"):
        keys = [w for w in ("day", "month", "year") if w in m.terms]
    if not keys:
        return None
    keys.sort(key=lambda w: (m.terms[w] - (5 if w in PRIORITY else 0), -len(w), w))
    terms = list(dict.fromkeys(t for w in keys[:3] for t in ALIASES.get(w, (w,))))
    cue = next(iter(m.axes.values()), "neutral")
    return dict(
        entity_terms=terms,
        numeric_value=q.value,
        raw_numeric=q.raw,
        scale_unit=q.scale,
        unit_dimension=q.dim,
        polarity_cue=cue,
        polarity_triggers=list(m.triggers.values()),
        polarity_axes=dict(m.axes),
        source_sentence=m.s,
        slot_type=m.slot_type,
    )


def _extract(ms, max_slots):
    ranked = []
    for idx, m in enumerate(ms):
        q = m.q
        prefix = m.s[: q.pos]
        if m.slot_type != "locator" and (
            re.search(r"\[[\d,\s–-]*$", prefix)
            or re.search(r"\b(?:fig(?:ure)?s?|tables?|supplement|appendix|experiment|eqs?|references?)\.?\s*$", prefix, re.I)
            or re.fullmatch(r"\(\s*\d{1,2}\s*\)", q.raw) and q.dim == "number"
            or re.match(r"[a-zA-Z]", m.s[q.end :]) and q.dim == "number" and q.scale == "number@1"
        ):
            continue
        slot = _slot(m)
        if not slot:
            continue
        rank = (
            6 * (q.dim != "number")
            + 3 * bool(NEGATIVE & set(m.axes.values()))
            + bool(m.axes)
            + 2 * bool(PRIORITY & set(slot["entity_terms"]))
            - 5 * bool(re.search(r"\b(?:CI|confidence interval|confidence band)", m.s[q.end : q.end + 25], re.I))
            - 4 * (q.dim == "number" and 1800 <= q.value <= 2100)
            - 6 * bool(re.search(r"(?:fig(?:ure)?|table|ref|appendix)\.?\s*$", m.s[: q.pos], re.I))
            - 4 * (len(words(m.s)) > 100)
        )
        ranked.append((-rank, idx, slot))
    ranked.sort(key=lambda r: r[:2])
    out, seen, used = [], set(), set()
    for distinct_sentence in (True, False):
        for _, _, slot in ranked:
            key = (tuple(slot["entity_terms"]), slot["numeric_value"], slot["scale_unit"], slot["slot_type"])
            if key in seen or distinct_sentence and slot["source_sentence"] in used:
                continue
            out.append(dict(slot_id=f"F{len(out) + 1:02}", **slot))
            seen.add(key)
            used.add(slot["source_sentence"])
            if len(out) >= max_slots:
                return out
    return out


def extract_fact_ledger(source_text, domain, max_slots=8):
    if max_slots < 1:
        raise ValueError("max_slots must be positive")
    return _extract(mentions(source_text, domain), max_slots)


def source_occurrences(slot, source, domain):
    """Resolve a saved slot to its numeric occurrence, including repeated literals."""
    options = [
        m
        for m in source
        if m.s == slot["source_sentence"]
        and (m.q.raw, m.q.value, m.q.scale) == (slot["raw_numeric"], slot["numeric_value"], slot["scale_unit"])
    ]
    if len(options) < 2:
        return options
    annotations = {k: v for k, v in slot.items() if k not in ("slot_type", "slot_id")}
    for parsed, annotate in ((options, _slot), (_legacy_mentions_list(slot["source_sentence"], domain), _legacy_slot)):
        positions = set()
        for m in parsed:
            if m.q.raw == slot["raw_numeric"]:
                fields = annotate(m)
                if fields and all(fields.get(k) == v for k, v in annotations.items()):
                    positions.add(m.q.pos)
        if positions:
            return [m for m in options if m.q.pos in positions]
    return [min(options, key=lambda m: distance(slot, m))]


def classify_slot(slot, domain):
    origins = source_occurrences(slot, mentions(slot["source_sentence"], domain), domain)
    if not origins or len({m.slot_type for m in origins}) != 1:
        raise ValueError(f"Unresolved slot type for {slot['slot_id']}")
    return origins[0].slot_type


@lru_cache(maxsize=512)
def legacy_mentions(sentence, domain):
    return {m.q.pos: m for m in _legacy_mentions_list(sentence, domain)}


def bind_ledger(ledger, source, domain):
    by_sentence = defaultdict(list)
    for m in source:
        by_sentence[m.s].append(m)
    result = []
    for saved in ledger:
        slot = dict(saved)
        origins = source_occurrences(saved, by_sentence[saved["source_sentence"]], domain)
        if origins:
            m = origins[0]
            legacy = legacy_mentions(m.s, domain).get(m.q.pos)
            old = _legacy_slot(legacy) if legacy else None
            if old and all(saved.get(k) == v for k, v in old.items()):
                slot["polarity_axes"] = dict(m.axes)
                slot["polarity_cue"] = next(iter(m.axes.values()), "neutral")
                if distance(slot, m) > 18:
                    slot["_shared_entity"] = True
            else:
                slot["polarity_axes"] = {**m.axes, **slot.get("polarity_axes", {})}
            slot["_is_statistic"] = m.is_statistic
            slot["_condition_action"] = m.condition_action
            slot.setdefault("slot_type", m.slot_type)
        else:
            slot.setdefault("slot_type", "quantity")
        result.append(slot)
    return result


def distance(slot, m):
    terms = m.terms
    if slot.get("_shared_entity"):
        parent = legacy_mentions(m.s, m.domain).get(m.q.pos)
        if parent:
            terms = parent.terms
    return min(
        (terms.get(a, 99) for term in slot["entity_terms"] for a in ALIASES.get(stem(term), (stem(term),))),
        default=99,
    )


def same_value(slot, m):
    return slot["slot_type"] == m.slot_type and compatible(
        slot["numeric_value"], slot["unit_dimension"], slot["scale_unit"], m.q
    )


def opposite(slot, m, domain):
    axes = slot.get("polarity_axes", {}).copy()
    cue = slot["polarity_cue"]
    for axis in AXES[domain]:
        if cue in axis:
            axes[axis[0]] = cue
    if slot.get("_condition_action") and m.condition_action and slot["_condition_action"] != m.condition_action:
        axes.pop("unless", None)
    return any((val in NEGATIVE) != (m.axes[k] in NEGATIVE) for k, val in axes.items() if k in m.axes)


def preserves_cue(slot, m, domain):
    axes = slot.get("polarity_axes", {})
    if axes:
        return all(k in m.axes and (v in NEGATIVE) == (m.axes[k] in NEGATIVE) for k, v in axes.items()) and (
            not slot.get("_condition_action") or slot["_condition_action"] == m.condition_action
        )
    return slot["polarity_cue"] == "neutral" or any(
        slot["polarity_cue"] in axis
        and axis[0] in m.axes
        and (slot["polarity_cue"] in NEGATIVE) == (m.axes[axis[0]] in NEGATIVE)
        for axis in AXES[domain]
    )


def ledger_diagnostics(source, candidate, ledger, domain, include_locators=True):
    reasons, matches = set(), []
    source_values = defaultdict(set)
    for m in source:
        source_values[m.q.dim].add((m.q.value, m.q.scale))
    missing = [
        m for m in candidate if not any(compatible(v, m.q.dim, sc, m.q) for v, sc in source_values[m.q.dim])
    ]
    source_clauses = {(normalize(m.context), m.q.value, m.q.dim) for m in source}

    def attested(m):
        return (normalize(m.context), m.q.value, m.q.dim) in source_clauses

    for m in missing:
        for orig in source:
            a, b = orig.q, m.q
            if a.dim != b.dim or not a.value or not b.value:
                continue
            order = math.log10(abs(b.value)) - math.log10(abs(a.value))
            anchored = any(w in m.terms for w in orig.terms if w not in STOP and len(w) > 2)
            if anchored and abs(order) >= 0.99 and abs(order - round(order)) < 0.007:
                reasons.add("scale_mismatch_veto")
                break
    distances = [[distance(s, m) for m in candidate] for s in ledger]
    for i, slot in enumerate(ledger):
        ok, flipped, swapped, scaled = [], [], [], []
        for j, m in enumerate(candidate):
            if m.slot_type != slot["slot_type"]:
                continue
            d = distances[i][j]
            q = m.q
            equal = same_value(slot, m)
            same_magnitude = abs(slot["numeric_value"]) == abs(q.value) and q.dim == slot["unit_dimension"]
            if domain == "finacc" and (equal or same_magnitude) and d > 18 and opposite(slot, m, domain):
                terms = set(slot["entity_terms"])
                loss = set(ALIASES["loss"])
                gain = set(ALIASES["profit"])
                if terms & loss and gain & m.terms.keys() or terms & gain and loss & m.terms.keys():
                    flipped.append(j)
            if (
                equal
                and d > 18
                and slot.get("_is_statistic")
                and m.is_statistic
                and "non_significant" in m.axes
                and "non_significant" in slot.get("polarity_axes", {})
                and opposite(slot, m, domain)
                and not attested(m)
            ):
                flipped.append(j)
            if d <= 18 and equal:
                if opposite(slot, m, domain):
                    flipped.append(j)
                elif preserves_cue(slot, m, domain) and (
                    not any(distances[h][j] < d and not same_value(other, m) for h, other in enumerate(ledger) if h != i)
                    or attested(m)
                ):
                    ok.append(j)
            if d > 18 or equal or attested(m):
                continue
            v = slot["numeric_value"]
            if q.dim != slot["unit_dimension"] and m in missing:
                originals = quantities(slot["source_sentence"], domain)
                if any(
                    x.dim == slot["unit_dimension"] and x.value == v and math.isclose(x.base, q.base, rel_tol=0.015)
                    for x in originals
                ):
                    scaled.append(j)
            if v and q.value and math.isclose(abs(v), abs(q.value), rel_tol=0.015) and v * q.value < 0 and q.dim == slot["unit_dimension"]:
                flipped.append(j)
            if q.dim == slot["unit_dimension"] and v and q.value and not math.isclose(abs(v / q.value), 1, rel_tol=0.015):
                order = math.log10(abs(q.value)) - math.log10(abs(v))
                if q.scale != slot["scale_unit"] and abs(order - round(order)) < 0.007 or abs(order - round(order)) < 1e-9 and abs(order) >= 1:
                    if m in missing or not any(same_value(other, m) and distances[h][j] <= d for h, other in enumerate(ledger)):
                        scaled.append(j)
            for h, other in enumerate(ledger):
                if i == h or not same_value(other, m):
                    continue
                own = {stem(t) for t in slot["entity_terms"]}
                expected = {stem(t) for t in other["entity_terms"]}
                if distance({"entity_terms": own - expected}, m) < distance({"entity_terms": expected - own}, m):
                    swapped.append(j)
                    break
        bad_flip = [j for j in flipped if not attested(candidate[j])]
        if bad_flip:
            reasons.add("polarity_veto")
        if scaled:
            reasons.add("scale_mismatch_veto")
        bad_swap = [j for j in swapped if not attested(candidate[j])]
        if bad_swap:
            reasons.add("entity_value_swap_veto")
        if not ok and any(m.q.dim == slot["unit_dimension"] and distance(slot, m) <= 18 for m in missing):
            reasons.add("ungrounded_number_veto")
        matches.append(
            dict(
                slot_id=slot["slot_id"],
                matched=bool(ok),
                slot_type=slot["slot_type"],
                counts_toward_recall=include_locators or slot["slot_type"] != "locator",
                candidate_sentence=candidate[ok[0]].s if ok else None,
                polarity_conflicts=bad_flip,
                scale_conflicts=scaled,
                swap_conflicts=bad_swap,
            )
        )
    counted = [s for s in matches if s["counts_toward_recall"]]
    recall = sum(s["matched"] for s in counted) / len(counted) if counted else 1.0
    if recall < 0.85 or source and not candidate and not ledger:
        reasons.add("ledger_recall_veto")
    return matches, recall, missing, reasons


def shuffled_substitutions(source, candidate):
    """Identify reordered sentences with at most one token substitution each."""
    originals = [TOKEN.findall(normalize(s)) for s in sentences(source)]
    edits = [TOKEN.findall(normalize(s)) for s in sentences(candidate)]
    if len(edits) < 2 or len(edits) > len(originals):
        return False
    indices = []
    for edit in edits:
        if len(edit) < 4:
            return False
        hits = [
            i
            for i, original in enumerate(originals)
            if len(edit) == len(original) and i not in indices and sum(a != b for a, b in zip(edit, original)) <= 1
        ]
        if not hits:
            return False
        indices.append(hits[0])
    return indices != sorted(indices)


def score_candidate(
    source_text,
    candidate_text,
    domain,
    required_fact_ledger=None,
    *,
    allow_short_unit=False,
    strict=True,
    include_locators=True,
):
    sw, cw = (len(words(t)) for t in (source_text, candidate_text))
    ratio = cw / sw if sw else 0.0
    src, cand = (mentions(t, domain) for t in (source_text, candidate_text))
    ledger = required_fact_ledger or _extract(src, 8)
    ledger = bind_ledger(ledger, src, domain)
    matches, recall, missing, reasons = ledger_diagnostics(src, cand, ledger, domain, include_locators)
    if not sw:
        reasons.add("empty_source_veto")
    if not cw:
        reasons.add("empty_candidate_veto")
    if sw >= 400:
        if cw < 60:
            reasons.add("word_floor_veto")
        if not 0.03 <= ratio <= 0.65:
            reasons.add("compression_ratio_veto")
    elif not allow_short_unit and cw < max(8, int(0.18 * sw)):
        reasons.add("word_floor_veto")
    copy, lcs = copy_metrics(source_text, candidate_text)
    sent_j = sent_copy_jaccard(source_text, candidate_text)
    if cw >= 8 and (copy >= 0.60 or lcs >= 0.65 or sent_j >= 0.72 or shuffled_substitutions(source_text, candidate_text)):
        reasons.add("copy_paste_veto")
    factor = max(0.25, 1.0 - 1.5 * max(0.0, copy - 0.30))
    precision = 1.0 - len(missing) / len(cand) if cand else 1.0
    if missing and (strict or precision < 0.50):
        reasons.add("ungrounded_number_veto")
    clarity = float(_m10_op.extract_all(candidate_text)["wmbe_v1_clarity_score"]) if cw else 0.0
    if not math.isfinite(clarity) or not 0 <= clarity <= 1:
        raise ValueError("Invalid frozen clarity score")
    reward = 0.0 if reasons else precision**2 * recall * factor * clarity
    return dict(
        domain=domain,
        source_words=sw,
        candidate_words=cw,
        compression_ratio=ratio,
        target_num_count=len(cand),
        source_num_count=len(src),
        candidate_num_precision=precision,
        ungrounded_num_count=len(missing),
        ungrounded_numbers=[m.q.raw for m in missing],
        ledger_recall=recall,
        slot_matches=matches,
        copy_5gram_ratio=copy,
        lcs_word_ratio=lcs,
        sent_copy_jaccard_mean=sent_j,
        copy_factor=factor,
        clarity_score=clarity,
        veto_reasons=sorted(reasons),
        polarity_veto="polarity_veto" in reasons,
        reward_gate0=reward,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=DOMAINS, required=True)
    for name in ("source", "candidate"):
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument(f"--{name}-file", type=Path)
        g.add_argument(f"--{name}-text")
    p.add_argument("--ledger-json", help="JSON array, item object, or UTF-8 path")
    p.add_argument("--allow-short-unit", action="store_true")
    p.add_argument("--non-strict", action="store_true")
    p.add_argument("--exclude-locators", action="store_true")
    a = p.parse_args()

    def read(name):
        path = getattr(a, name + "_file")
        return path.read_text(encoding="utf-8-sig") if path else getattr(a, name + "_text")

    ledger = None
    if a.ledger_json:
        raw = a.ledger_json.strip()
        ledger = json.loads(raw if raw.startswith(("[", "{")) else Path(raw).read_text(encoding="utf-8-sig"))
        if isinstance(ledger, dict):
            ledger = ledger["required_fact_ledger"]
    print(
        json.dumps(
            score_candidate(
                read("source"),
                read("candidate"),
                a.domain,
                ledger,
                allow_short_unit=a.allow_short_unit,
                strict=not a.non_strict,
                include_locators=not a.exclude_locators,
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
