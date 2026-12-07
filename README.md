# Can editors catch a changed fact in a fluent rewrite?

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-brightgreen.svg)](CITATION.cff)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--4884--3861-A6CE39.svg)](https://orcid.org/0009-0005-4884-3861)

**Author:** Chenchen Wang  
**Affiliations:**  
- Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Xishuangbanna 666303, China  
- Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation, Menglun 666303, China  
- University of Chinese Academy of Sciences, Beijing 100049, China  

**Contact:** wangchengzhi22@mails.ucas.ac.cn | ORCID: [0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861)  
**Version:** `v1.0.0` (7 December 2026)

---

## Overview

A fluent plain-language rewrite can reverse a clinical conclusion, swap two drug doses, or drop a decisive quantity without alerting an editor. Classical readability formulas count words, syllables, and sentence length, yet they cannot locate which source quantity disappeared or which polarity reversed. Whole-document numeric matching also falls short whenever a rewrite copies a real source number onto the wrong clause, omits numbers altogether, or cites dozens of statutory articles.

This repository is the self-contained, offline CPU replication package for **"Can editors catch a changed fact in a fluent rewrite?"** It bundles:

1. **Slot-bound ledger-and-polarity Gate-0 verifier (`src/quad_domain_gate0_v2.py`)**: extracts up to eight source ledger slots binding entities, base-unit quantities, scale dimensions, and clause-scoped polarity cues, enforcing nine hard editorial veto gates before any clarity or readability score is computed.
2. **Document-wide numeric membership & smooth scoring verifier (`src/document_numeric_membership.py`)**: implements strict binary numeric gating ($G_{\mathrm{strict}}$) and squared-precision smooth scoring ($G_{\mathrm{smooth}}$) across medical, legal, financial/accounting, and scientific prose.
3. **Deterministic M10 pure discourse & DualScaleWMBE CPU operators (`src/m10_cpu_operators.py`)**: computes classical readability formulas, 17 pure discourse features (cadence dispersion, local working-memory bridging, paragraph-final entity DAG grounding, and intra-sentence decoding load), length-adaptive features, and frozen behavioral eye-tracking regression/gaze heads using bundled weights (`src/assets/`).
4. **Offline factual challenge cases (`data/offline_factual_challenge_cases.json`)**: all **65 adversarial rewrites** across 12 failure classes, **14 authored faithful plain-language paraphrases**, and **4 baseline faithful controls** for live end-to-end replay.
5. **Audited benchmark receipts (`data/*.json`, `data/table1_unified_benchmark_summary.csv`)** and **pure-vector publication figures (`figures/Figure_1.pdf`–`Figure_3.pdf`)**.

---

## Two-Step Editorial Verification Workflow

```text
Source passage (S) + Plain-language draft (T)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 1 · Source-Linked Factual Veto (Gate-0 Ledger-and-Polarity Check)  │
│  • Bind source quantities, unit scales, entities & clause polarity      │
│  • Hard vetoes: polarity flip, entity-value swap, scale clash,          │
│    ungrounded number, ledger recall < 0.85, verbatim copy, word floor   │
│  • Any triggered gate -> halt review (reward = 0.0) & return slot       │
└─────────────────────────────────────────────────────────────────────────┘
        │  (All factual gates pass)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 2 · Multi-Paragraph Discourse & Working-Memory Friction Screen     │
│  • Check short-sentence bursts, unbridged transitions, anaphoric        │
│    ambiguity, DAG sink grounding, and modeled regression risk           │
│  • Apply only to multi-paragraph rewrites (not single-sentence edits)   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Unified Benchmark Summary (Table 1)

| Suite / Stratum | Domain / Role | Denominator ($N$) | Primary Metric [95% CI] | Secondary / Boundary Metric [95% CI] |
|---|---|---:|---|---|
| **Panel A. Quad-domain paired corpora** | | **17,497 records (17,459 unique)** | **Tier 2 paradox %** | **Severe Tier 2 % / Gate-0 strict %** |
| Financial/accounting pooled (3 corpora) | Financial | 2,525 | 72.28 [70.55, 74.03] | 71.29 [69.48, 73.04] / 73.98 [72.18, 75.64] |
| — ECTSum / FNS / EDGAR\_10K | Financial | 523 / 502 / 1,500 | 84.70 / 72.31 / 67.93 | Strict: 22.56 / 100.00 / 83.20 |
| Medical pooled (5 corpora) | Medical | 9,097 | 27.55 [4.99, 41.58] | 21.90 [4.43, 32.77] / PLABA strict 75.08 |
| — PLABA / Cochrane PLS / ClinicalTrials / Med-EASi / PLOS | Medical | 919 / 4,469 / 440 / 1,893 / 1,376 | 47.99 / 41.55 / 15.45 / 4.33 / 4.22 | Severe: 33.73 / 33.54 / 12.95 / 3.96 / 3.71 |
| Legal pooled (3 corpora) | Legal | 3,375 | 23.82 [22.38, 25.24] | 21.13 [19.77, 22.50] / 55.85 [54.16, 57.55] |
| — EURLexSum / GovReport / BillSum | Legal | 375 / 1,500 / 1,500 | 55.47 / 30.33 / 9.40 | Strict: 0.27 / 38.93 / 86.67 |
| Scientific writing pooled (2 corpora) | Scientific | 2,500 | 11.88 [10.68, 13.16] | 10.44 [9.28, 11.64] / 79.84 [78.28, 81.40] |
| — eLife / arXiv (all; strong chop $\Delta\text{FKGL} \le -4$) | Scientific | 1,000 (10) / 1,500 (9) | 25.50 / 2.80 | Strong chop: 80.00 [50.00, 100.00] / 88.89 [66.67, 100.00] |
| **Panel B. CLEAR 10-fold author-disjoint CV** | **2,643 clusters** | **4,724** | **Pooled OOF $R^2$ (% ceiling)** | **Paired fold $\Delta R^2$ [95% CI] / MC null $p$** |
| All-8 + Length (RidgeCV) | Educational | 4,724 | 0.48178 (62.33%) | Baseline reference (RMSE 0.74402) |
| All-8 + Length + 17 M10 (RidgeCV) | Educational | 4,724 | 0.50354 (65.14%) | +0.02175 [+0.01509, +0.02895] / $p = 0.00100$ (10/10 folds) |
| DeBERTa-v3-base + All-8 + Length (RidgeCV) | Educational | 4,724 | 0.69380 (89.75%) | +0.02785 [+0.00520, +0.04061] / $p = 0.00100$ |
| Full stack + 17 M10 (RidgeCV) | Educational | 4,724 | 0.69256 (89.59%) | -0.00145 [-0.00302, +0.00066] / $p = 0.72527$ (null boundary) |
| **Panel C. Clinical triples & SimpEval** | | | **Primary contrast / OOF $R^2$** | **Uncertainty / structural bound** |
| Clinical ChatGPT vs. clinician | Clinical | 30 cases | $\Delta\text{FKGL}$ -2.47 [-3.07, -1.81] | Burst +0.114 [+0.052, +0.177]; 3 proxies cross 0 |
| SimpEval human judgments (6 systems) | General | 360 pairs | $R^2$: simp 0.281, adeq 0.134 | Fluency $R^2$ -0.008; 0 macro-boundary targets |
| **Panel D. Factual challenges & specificity** | | | **Challenge / Smooth AUC** | **Strict-pass AUC / numeric precision AUC** |
| Offline ledger-and-polarity vetoes | 4 domains | 65 attacks | 65/65 blocked (exact zero) | 3,193/3,193 source slots matched across 400 passages |
| Offline faithful paraphrase controls | 4 domains | 14 controls | 14/14 passed (0.3402–0.7958) | 4/4 baseline controls & 38/38 polarity checks pass |
| ECTSum / FNS pairing controls | Financial | 523 / 502 vs. 300 | Smooth 0.8937 / 0.9933 | Strict 0.6095 / 0.9933 |
| eLife / arXiv pairing controls | Scientific | 1,000 / 1,500 vs. 300 | Smooth 0.5968 / 0.5886 | Strict 0.5978 / 0.5757 |

Complete CSV table: [`data/table1_unified_benchmark_summary.csv`](data/table1_unified_benchmark_summary.csv).

---

## Explicit Empirical Boundaries (`B1–B4`)

- **B1 (Short-excerpt M10 null ceiling on CLEAR):** On 4,724 excerpts of median 175 whitespace-delimited words, `DeBERTa-v3-base + All-8 + Length` captures **89.75%** of the human reliability ceiling ($R^2 = 0.69380$ against $r = 0.7730$). Appending the 17 M10 discourse features yields no detectable gain ($\Delta R^2 = -0.00145$, 95% CI $[-0.00302, +0.00066]$, width-matched Monte Carlo $p = 0.72527$). M10 therefore belongs in lightweight CPU baselines (+0.02175 in 10/10 folds over formulas) and multi-paragraph structural diagnostics rather than stacked atop fine-tuned transformers on ~200-word excerpts.
- **B2 (Sentence-level structural bound on SimpEval):** Across 360 human-rated simplification pairs (6 systems), 348/360 originals are single sentences and **0/360** simplified outputs cross a multi-paragraph macro-boundary. Combined surface and length-adaptive discourse features reach $R^2 = 0.281$ for simplicity and $0.134$ for adequacy, while fluency stays at $-0.008$ under low inter-rater reliability ($\mathrm{ICC}(1,3) = 0.097$).
- **B3 (Unresolved clinical cohesion proxies & live-reader scope):** Across 30 paired clinical notes, ChatGPT lowers FKGL by $-2.47$ grades and raises short-sentence bursts by $+0.114$ relative to human clinicians, but 95% CIs for anaphoric ambiguity ($[-0.03369, +0.02781]$), paragraph-final DAG sink grounding ($[-0.16667, +0.23333]$), and predicted regression risk ($[-0.00073, +0.00041]$) cross zero. All friction metrics are text-derived proxies; prospective patient comprehension and eye-tracking outcomes require live reader studies.
- **B4 (Operational walls of document-wide numeric matching & finite offline challenge):** Smooth document-wide numeric scoring separates true pairs strongly in financial reports (FNS ROC-AUC `0.9933`; ECTSum `0.8937` vs. strict `0.6095`), yet drops to `0.5968` on eLife and `0.5886` on arXiv because 39.90%–46.13% of scientific digests contain no checkable numbers while long source papers share routine integers. At the dense extreme, EURLexSum averages `85.17` numeric occurrences per summary and passes only `0.27%` under strict binary gating. Likewise, `65/65` vetoes and `14/14` faithful passes represent a fixed offline challenge rather than a field error rate.

---

## Repository Structure

```text
├── README.md
├── LICENSE                                         # MIT License
├── CITATION.cff                                    # Citation metadata (v1.0.0)
├── .zenodo.json                                    # Zenodo deposit metadata
├── requirements.txt                                # Minimal CPU deps (numpy, scipy)
├── SHA256SUMS.txt                                  # Exact SHA-256 inventory
├── src/
│   ├── __init__.py
│   ├── quad_domain_gate0_v2.py                     # Slot-bound ledger-and-polarity Gate-0 verifier
│   ├── document_numeric_membership.py              # Document-wide strict & smooth numeric verifier
│   ├── m10_cpu_operators.py                        # 17 M10 discourse + DualScaleWMBE CPU operators
│   └── assets/
│       ├── calibration.json                        # Frozen behavioral head weights
│       ├── encoder.npz                             # Frozen 1D dilated-conv encoder weights
│       └── vocab.json                              # Frozen closed-class & cue vocabularies
├── data/
│   ├── offline_factual_challenge_cases.json        # 65 attacks + 14 faithful paraphrases + 4 controls
│   ├── quaddomain_paradox_and_gate0_results.json   # Quad-domain 13-corpus & 1,200-control receipts
│   ├── summary_clear_10fold_neural.json            # CLEAR 10-fold DeBERTa + RidgeCV + MC null receipts
│   ├── module1_clear_results.json                  # CLEAR CPU formula & M10 ablation receipts
│   ├── module2_clinical_paradox_results.json       # Five-corpus medical paradox receipts
│   ├── module3_human_llm_simpeval_results.json     # 30 clinical triples & 360 SimpEval receipts
│   └── table1_unified_benchmark_summary.csv        # Unified manuscript Table 1
├── figures/
│   ├── Figure_1.pdf                                # Clinical contrasts, SimpEval, Gate-0 specificity & challenge
│   ├── Figure_2.pdf                                # Quad-domain & 13-corpus working-memory paradox
│   └── Figure_3.pdf                                # CLEAR predictability ceiling & M10 null boundary
├── scripts/
│   └── run_benchmark_verification.py               # One-click offline replay & 21+4 fact verifier
└── tests/
    └── test_gate0_and_m10.py                       # Automated unittest suite
```

---

## Quickstart & Offline Verification

Requires Python 3.10+ with `numpy` and `scipy` (CPU-only; no GPU or internet access required):

```bash
pip install -r requirements.txt

# 1. Live-replay all 65 adversarial attacks, 14 faithful paraphrases, 4 baseline controls,
#    worked clinical example, M10 CPU operators, and all 21 locked facts + 4 honest boundaries:
python -B scripts/run_benchmark_verification.py

# 2. Run the full automated unit test suite:
python -B -m unittest discover -s tests -v
```

### Command-Line Usage

```bash
# Score a clinical source-rewrite pair with slot-bound ledger-and-polarity Gate-0:
python -B src/quad_domain_gate0_v2.py \
  --domain medical \
  --source-text "All 40 patients completed the 12-week regimen without adverse events." \
  --candidate-text "All 40 patients experienced adverse events during the 12-week regimen without missing any check-ins."

# Run document-wide typed numeric membership self-test (35 pair cases + 8 assertions):
python -B src/document_numeric_membership.py --self-test
```

---

## Companion Archives & Related Tools

- **Scientific Prose Rhythm Replication Archive (Zenodo Permanent DOI):** [https://doi.org/10.5281/zenodo.24832556](https://doi.org/10.5281/zenodo.24832556) ([GitHub: `chengqing198-lang/scientific-prose-rhythm-replication`](https://github.com/chengqing198-lang/scientific-prose-rhythm-replication))
- **Paper AI Structural Risk Detector:** [`chengqing198-lang/paper-ai-detector`](https://github.com/chengqing198-lang/paper-ai-detector)

---

## Citation

If you use this verifier, operator suite, or benchmark archive, please cite:

```bibtex
@software{wang2026_plain_language_paradox_v1,
  author    = {Wang, Chenchen},
  title     = {Can editors catch a changed fact in a fluent rewrite? (Replication Package v1.0.0)},
  year      = {2026},
  month     = dec,
  version   = {1.0.0},
  publisher = {GitHub / Zenodo},
  url       = {https://github.com/chengqing198-lang/plain-language-working-memory-paradox-replication}
}
```

## License

Released under the [MIT License](LICENSE). All upstream public text corpora (Cochrane PLS, PLABA, ClinicalTrials.gov, BioLaySumm PLOS, Med-EASi, BillSum, GovReport, EURLexSum, ECTSum, EDGAR 10-K, FNS, eLife, arXiv, CLEAR, clinical triples, and SimpEval) remain subject to their original research licenses and citations listed in the manuscript.
