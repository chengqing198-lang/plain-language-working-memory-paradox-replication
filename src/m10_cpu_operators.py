"""Deterministic CPU discourse and surface readability operators (M10 + DualScaleWMBE).

All vocabulary lists, behavioral eye-tracking calibration weights, and 1D dilated
convolutional encoder weights are loaded from local frozen assets bundled under
``src/assets/``. No corpus labels, metadata, fitted corpus statistics, or network
downloads enter feature extraction.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

VOCAB = {
    k: frozenset(v)
    for k, v in json.loads((ASSETS / "vocab.json").read_text(encoding="utf-8")).items()
}
CALIBRATION = json.loads((ASSETS / "calibration.json").read_text(encoding="utf-8"))

GENERIC = frozenset(
    """overall these findings highlight highlights highlighted importance important
broader broad implications insights insight future research work collectively together results
finding findings conclusion study studies demonstrates significant significance framework approach
contributes understanding further avenues potential notable interesting context evidenceTaken
provide provides suggest suggests observations reported illustrate illustrates valuable remarkable
observed obtained given using used revealed showed significant general overall understanding""".lower().split()
)
EXCLUDED = VOCAB["CLOSED"] | VOCAB["VERBS"] | VOCAB["STOP"] | GENERIC

WORD = re.compile(r"(?:[^\W\d_]|\d+(?:[.,]\d+)*)+")
TOKEN = re.compile(WORD.pattern + r"|[^\s]")
ENDS = re.compile(
    r"""(?P<protected>(?i:\b(?:et\s+al|figs?|eqs?|sec|vs|cf|ca|approx|spp?|var|dr|prof|no)\.|\b(?:i\.e\.|e\.g\.))|\b[A-Z]\.(?=\s+[A-Z][a-z])|(?<=\d)\.(?=\d))|(?P<end>[.!?]+(?:["'”’)\]]+)?(?=\s|$))"""
)
BRIDGE = re.compile(
    r"^(?:(?:and|but|yet|so|because|although|though|while|whereas|however|therefore|thus|hence|moreover|nevertheless|furthermore|consequently|instead|similarly|conversely|meanwhile|also)\b|for (?:example|instance|this reason)\b|as a result\b|in (?:contrast|addition|particular)\b|on the other hand\b|that is\b)",
    re.I,
)
PRONOUN = re.compile(r"^(?:this|these|those|it|such|they|that|he|she)\b", re.I)
HOLLOW = re.compile(
    r"^(?:overall|collectively|taken together|in conclusion|together[, ]|these (?:results|findings))",
    re.I,
)
BARE_PRONOUN_VERB = re.compile(
    r"^(?:this|these|those|it|such)\s+(?:is|are|was|were|has|have|had|can|could|will|would|may|might|must|should|shows?|showed|indicates?|indicated|suggests?|suggested|demonstrates?|demonstrated|implies?|implied|reveals?|revealed|means?|meant|reduces?|reduced|increases?|increased|drives?|drove|causes?|caused|makes?|made|allows?|allowed|prevents?|prevented|confirms?|confirmed|proves?|proved|highlights?|underscores?|reflects?|explains?|accounts?)\b",
    re.I,
)
DIAG_HOLLOW = re.compile(
    r"^(?:overall|collectively|taken together|in conclusion|in summary|to summarize|all in all|together[, ]|these (?:results|findings|observations)\s+(?:highlight|underscore|demonstrate|provide|offer|suggest|show\s+the\s+importance))",
    re.I,
)
NUMBER = re.compile(r"(?<!\d)[+−-]?\d+(?:[.,]\d+)*(?:[eE][+−-]?\d+)?(?:\s*[%‰])?")
NOMINAL = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence)$")
PARTICIPLE = re.compile(r"""(?:^|[,;:—–])\s*["'“‘(]*\b[a-z]+ing\b""", re.I)

FEATURES = (
    "unbridged_transition_rate",
    "anaphoric_ambiguity_rate",
    "micro_staccato_burst",
    "micro_rhythm_alternation",
    "intra_sentence_decoding_load",
    "macro_retrieval_surprise",
    "recency_slot_pollution",
    "macro_block_continuity",
    "dag_sink_grounding",
)
HEADS = {
    "regressions": "wmbe_v1_regression_risk",
    "gaze_ms_word": "wmbe_v1_gaze_duration_load",
}

CLASSICAL = [
    "flesch_re", "fkgl", "ari", "smog", "avg_sent_len", "sent_len_std",
    "sent_len_iqr", "ttr", "n_words", "n_sents", "n_paras",
]
FAST = [
    "sent_len_iqr", "sent_len_cv", "monotone_run3_rate", "short_sent_ratio",
    "micro_staccato_burst", "micro_rhythm_alternation_sym", "unbridged_transition_rate",
    "anaphoric_ambiguity_rate", "bare_pronoun_rate", "dag_sink_grounding",
    "hollow_ending_rate", "entity_overlap_adj", "macro_retrieval_surprise",
    "recency_slot_pollution", "macro_block_continuity", "intra_sentence_decoding_load",
    "wmbe_clarity_fast",
]
ADAPTIVE = FAST + [
    "log1p_words", "log1p_sents", "has_multi_sent_para", "has_macro_boundary",
    "dag_grounding_observed", "dag_sink_grounding_centered", "staccato_x_short_passage",
    "cadence_cv_adjusted",
]
FULL = FAST + [
    "learned_state_variation", "micro_rhythm_alternation_full", "wmbe_v1_regression_risk",
    "wmbe_v1_gaze_duration_load", "wmbe_v1_clarity_score",
]

PARA = re.compile(r"\n\s*\n")
DEPTH_TOKEN = re.compile(r"\w+|[(),;]")
COMMAS = re.compile(r"[,;—–]")
LEFT = " \t\n\"'“‘(["


@dataclass
class Document:
    terms: list
    bridges: list
    pronouns: list
    hollow: list
    stable: dict


def sentences(text):
    start = 0
    for match in ENDS.finditer(text):
        if match.lastgroup == "end":
            part = text[start:match.end()].strip()
            start = match.end()
            if WORD.search(part):
                yield part
    tail = text[start:].strip()
    if WORD.search(tail):
        yield tail


@lru_cache(maxsize=32768)
def count_syllables(word):
    w = re.sub("[^a-z]", "", word.lower())
    groups = len(re.findall("[aeiouy]+", w))
    if w.endswith("e") and not re.search("[^aeiouy]le$", w):
        groups -= 1
    return max(1, groups)


def measure(doc, micro_decay=0.3, macro_decay=0.45, slots=4, rho=1.65):
    if slots not in (3, 4, 5) or not 0 < micro_decay <= 1 or not 0 < macro_decay <= 1 or rho <= 0:
        raise ValueError("Invalid memory parameters")
    missed = ambiguous = polluted = 0
    surprise = []
    macro = {}
    previous = []
    for t, terms in enumerate(doc.terms):
        if t:
            scores = Counter()
            for age, items in enumerate(reversed(previous)):
                for j, w in enumerate(items):
                    scores[w] += micro_decay**age * (2 if j == 0 else 1) / (1 + j / 12)
            hits = bool(set(terms).intersection(w for w, _ in scores.most_common(slots)))
            missed += not (hits or doc.bridges[t])
            ambiguous += doc.pronouns[t] and (len(previous[-1]) >= 3 or not hits)
        previous = (previous + [terms])[-2:]
        if t % 6 == 0:
            if t:
                remembered = [w for w in macro if w]
                surprise.append(1 - len(set(terms).intersection(remembered)) / max(1, min(4, len(terms))))
            episode = Counter({w: s for w, s in macro.items() if w})
        closing = t % 6 == 5 or t == len(doc.terms) - 1
        for w in list(episode):
            episode[w] *= macro_decay
        for w in terms:
            episode[w] += rho if closing else 1
        if closing:
            if doc.hollow[t]:
                polluted += 1
                episode[""] = max(episode.values(), default=0) + 1
            macro = dict(episode.most_common(4))
    f = dict(doc.stable)
    denom = max(1, f["micro_boundaries"])
    f.update(
        unbridged_transition_rate=missed / denom,
        anaphoric_ambiguity_rate=ambiguous / denom,
        macro_retrieval_surprise=float(np.mean(surprise)) if surprise else 0.0,
        recency_slot_pollution=polluted / max(1, (f["sentences"] + 5) // 6),
    )
    domains = []
    if f["micro_boundaries"]:
        cadence_signal_share = (1 - f["micro_staccato_burst"] + f["micro_rhythm_alternation"]) / 2
        domains.extend([
            (2 - f["unbridged_transition_rate"] - f["anaphoric_ambiguity_rate"]) / 2,
            cadence_signal_share,
        ])
    if f["macro_boundaries"]:
        domains.append(
            (2 - f["macro_retrieval_surprise"] - f["recency_slot_pollution"] + f["macro_block_continuity"]) / 3
        )
    if f["grounding_opportunities"]:
        domains.append(f["dag_sink_grounding"])
    if f["sentences"]:
        domains.append(1 - f["intra_sentence_decoding_load"])
    f["wmbe_v1_clarity_score"] = float(np.mean(domains)) if domains else 0.0
    return f


@lru_cache(maxsize=65536)
def _noun(token):
    return (
        any(c.isalpha() for c in token)
        and token not in VOCAB["CLOSED"]
        and token not in VOCAB["VERBS"]
        and not token.endswith("ed")
        and (not token.endswith("es") or token in VOCAB["ES_NOUNS"])
    )


@lru_cache(maxsize=65536)
def _entity(token):
    return len(token) >= 3 and token not in EXCLUDED and any(c.isalpha() for c in token)


def _sentence_shape(sent, lower, words, possible, need_encoder):
    depth = peak = 0
    subordinate = VOCAB["SUBORDINATE"]
    for token in DEPTH_TOKEN.findall(lower):
        if token == "(" or token in subordinate:
            depth += 1
            peak = max(peak, depth)
        elif token in (")", ",", ";"):
            depth = max(0, depth - 1)

    run = chain = paren = pairs = 0
    for token in TOKEN.findall(lower):
        if _noun(token):
            run += 1
            chain = max(chain, run)
        else:
            run = 0
        if token == "(":
            paren += 1
        elif token == ")" and paren:
            pairs += 1
            paren -= 1

    n = len(words)
    subordinate_count = sum(w in subordinate for w in words)
    content = possible or words
    decoding = sum((
        min(1, chain / 10),
        min(1, peak / 3),
        min(1, subordinate_count * 6 / n),
        min(1, sum(map(len, content)) / (10 * len(content))),
        min(1, sum(map(count_syllables, content)) / (4 * len(content))),
        min(1, n / 45),
    )) / 6
    if not need_encoder:
        return decoding, None
    raw = WORD.findall(sent)
    n = len(raw)
    low = [w.lower() for w in raw]
    nominals = sum(len(w) >= 7 and NOMINAL.search(w) is not None for w in low)
    acronyms = sum(w.isupper() and sum(c.isalpha() for c in w) >= 2 for w in raw)
    return decoding, [
        n / 25, n <= 16, 0, sum(map(len, raw)) / (7 * n), chain / 5,
        (nominals + len(PARTICIPLE.findall(sent))) / n,
        20 * len(COMMAS.findall(sent)) / n,
        20 * (len(NUMBER.findall(sent)) + pairs) / n,
        20 * acronyms / n,
        20 * sum(w in subordinate for w in low) / n,
        20 * sum(w in VOCAB["PREPOSITIONS"] for w in low) / n,
        0,
    ]


@lru_cache(maxsize=1)
def _encoder():
    with np.load(ASSETS / "encoder.npz", allow_pickle=False) as archive:
        w = {k: archive[k] for k in archive.files}
    layers = []
    for i, dilation in enumerate((1, 2, 4, 8, 16)):
        key = f"blocks.{i}."
        filt = w[key + "conv.weight"]
        scale = w[key + "norm.weight"] / np.sqrt(w[key + "norm.running_var"] + 1e-5)
        layers.append((
            dilation,
            filt,
            w[key + "conv.bias"][:, None],
            w[key + "norm.running_mean"][:, None],
            scale[:, None],
            w[key + "norm.bias"][:, None],
        ))
    return w, layers


def _learned(channels):
    if len(channels) < 2:
        return 0.0
    w, layers = _encoder()
    x = np.asarray(channels, dtype=np.float32).T.copy()
    n = np.rint(25 * x[0])
    x[2, 1:] = np.diff(n) / (n[1:] + n[:-1] + 1)
    x[11] = np.linspace(0, 1, len(channels))
    x = (x - w["mean"]) / w["scale"]
    h = w["projection.weight"][:, :, 0] @ x + w["projection.bias"][:, None]
    for d, filt, bias, mean, scale, offset in layers:
        z = filt[:, :, 1] @ h + bias
        if d < h.shape[1]:
            z[:, d:] += filt[:, :, 0] @ h[:, :-d]
            z[:, :-d] += filt[:, :, 2] @ h[:, d:]
        z = (z - mean) * scale + offset
        gelu = 0.5 * z * (1 + erf((z / math.sqrt(2)).astype(np.float64)))
        h = h + gelu.astype(np.float32)
    change = float(np.abs(np.diff(h, axis=1)).mean())
    return change / (change + float(np.abs(h).mean()) + 1e-8)


def _readability(counts, lengths, paragraphs, iqr, std):
    n = sum(counts.values())
    if not n:
        return dict.fromkeys(CLASSICAL, 0.0)
    s = len(lengths)
    syllables = {word: count_syllables(word) for word in counts}
    avg = sum(syllables[w] * freq for w, freq in counts.items()) / n
    difficult = sum(freq for w, freq in counts.items() if syllables[w] >= 3)
    chars = sum(len(w) * freq for w, freq in counts.items())
    length = n / s
    return dict(zip(CLASSICAL, (
        206.835 - 1.015 * length - 84.6 * avg,
        0.39 * length + 11.8 * avg - 15.59,
        4.71 * chars / n + 0.5 * length - 21.43,
        1.043 * math.sqrt(difficult * 30 / s) + 3.1291,
        length, std, iqr, len(counts) / n, n, s, paragraphs,
    )))


def _extract(text, *, classical=False, structural=True, adaptive=False, full=False):
    counts = Counter()
    lengths, terms, bridges, pronouns, hollow = [], [], [], [], []
    decoding, channels, slices = [], [], []
    bare = hollow_endings = 0
    for para in PARA.split(text):
        start = len(lengths)
        first = ""
        unique = ()
        for sent in sentences(para):
            lower = sent.lower()
            words = WORD.findall(lower)
            if not words:
                continue
            lengths.append(len(words))
            if classical:
                counts.update(words)
            if structural:
                possible = [w for w in words if _entity(w)]
                unique = tuple(dict.fromkeys(possible))
                first = sent.lstrip(LEFT)
                terms.append(unique)
                bridges.append(bool(BRIDGE.match(first)))
                pronouns.append(bool(PRONOUN.match(first)))
                hollow.append(bool(HOLLOW.match(first)) and not unique)
                bare += bool(BARE_PRONOUN_VERB.match(first))
                value, channel = _sentence_shape(sent, lower, words, possible, full)
                decoding.append(value)
                if full:
                    channels.append(channel)
        if len(lengths) > start:
            slices.append((start, len(lengths)))
            if structural:
                hollow_endings += bool(DIAG_HOLLOW.match(first)) or not unique

    n = len(lengths)
    size = np.asarray(lengths, dtype=float)
    iqr = float(np.ptp(np.quantile(size, [0.25, 0.75]))) if n > 1 else 0.0
    std = float(size.std()) if n > 1 else 0.0
    results = _readability(counts, lengths, len(slices), iqr, std) if classical else {}
    if not structural:
        return results

    grounding = []
    for a, b in slices:
        if b - a < 2:
            continue
        reachable = set(terms[a])
        connected = False
        for item in terms[a + 1:b]:
            connected = not reachable.isdisjoint(item)
            if connected:
                reachable.update(item)
        grounding.append(connected)
    short = size <= 16
    band = (size >= 20) & (size <= 32)
    staccato = contrast = switches = overlap = continuity = 0.0
    if n > 1:
        staccato = float(np.mean((size[1:] <= 12) & (size[:-1] <= 12)))
        axis = short.astype(int) - band.astype(int)
        switches = float(np.mean(axis[1:] * axis[:-1] == -1))
        contrast = float(np.mean(np.abs(np.diff(size)) / (size[1:] + size[:-1])))
        entity_sets = [set(item) for item in terms]
        overlap = sum(
            len(a & b) / max(1, len(a | b))
            for a, b in zip(entity_sets, entity_sets[1:])
        ) / (n - 1)
        shapes = np.column_stack([np.minimum(size / 45, 1), decoding, short])
        blocks = [part.mean(axis=0) for part in np.array_split(shapes, min(n, 16))]
        continuity = 1 - float(np.abs(np.diff(blocks, axis=0)).mean())

    sym = (contrast + switches) / 2
    stable = dict(
        sentences=n,
        paragraphs=len(slices),
        micro_boundaries=max(0, n - 1),
        macro_boundaries=max(0, (n - 1) // 6),
        grounding_opportunities=len(grounding),
        micro_staccato_burst=staccato,
        micro_rhythm_alternation=sym,
        intra_sentence_decoding_load=sum(decoding) / max(1, n),
        macro_block_continuity=continuity,
        dag_sink_grounding=sum(grounding) / max(1, len(grounding)),
    )
    doc = Document(terms, bridges, pronouns, hollow, stable)
    profiles = [measure(doc, *model["memory"]) for model in CALIBRATION.values()]
    avg = {k: (profiles[0][k] + profiles[1][k]) / 2 for k in profiles[0]}
    words_total = sum(lengths)
    cv = std / (words_total / n) if n else 0.0
    extra = dict(
        sent_len_iqr=iqr,
        sent_len_cv=cv,
        monotone_run3_rate=float(np.mean(band[:-2] & band[1:-1] & band[2:])) if n >= 3 else 0.0,
        short_sent_ratio=float(np.mean(short)) if n else 0.0,
        micro_rhythm_alternation_sym=sym,
        bare_pronoun_rate=bare / max(1, n),
        hollow_ending_rate=hollow_endings / max(1, len(slices)),
        entity_overlap_adj=overlap,
        wmbe_clarity_fast=avg["wmbe_v1_clarity_score"],
    )
    results.update({k: extra[k] if k in extra else avg[k] for k in FAST})
    if adaptive:
        observed = float(bool(grounding))
        results.update(
            log1p_words=math.log1p(words_total),
            log1p_sents=math.log1p(n),
            has_multi_sent_para=observed,
            has_macro_boundary=float(n >= 7),
            dag_grounding_observed=observed,
            dag_sink_grounding_centered=observed * (avg["dag_sink_grounding"] - 0.5),
            staccato_x_short_passage=staccato * (n <= 3),
            cadence_cv_adjusted=cv * n / (n + 2),
        )
    if full:
        learned = _learned(channels)
        alternation = (contrast + switches + learned) / 3
        domain_count = 2 * (n > 1) + (n >= 7) + bool(grounding) + (n > 0)
        clarity_delta = (alternation - sym) / (2 * domain_count) if n > 1 else 0.0
        results.update(
            learned_state_variation=learned,
            micro_rhythm_alternation_full=alternation,
            wmbe_v1_clarity_score=avg["wmbe_v1_clarity_score"] + clarity_delta,
        )
        for (target, model), profile in zip(CALIBRATION.items(), profiles):
            profile["micro_rhythm_alternation"] = alternation
            values = [profile[k] for k in FEATURES]
            prediction = float(model["intercept"] + np.dot(values, model["weights"]))
            if target == "regressions":
                prediction = min(1.0, prediction)
            results[HEADS[target]] = max(0.0, prediction)
    return results


def extract_classical_surface(text):
    return _extract(text, classical=True, structural=False)


def extract_m10_fastcpu(text):
    return _extract(text)


def extract_m10_length_adaptive(text):
    return _extract(text, adaptive=True)


def extract_m10_dualscale_wmbe(text):
    return _extract(text, full=True)


def extract_all(text):
    """Return every classical, M10, adaptive, and DualScaleWMBE feature."""
    return _extract(text, classical=True, adaptive=True, full=True)
