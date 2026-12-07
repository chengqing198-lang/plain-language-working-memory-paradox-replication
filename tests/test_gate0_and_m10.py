"""Automated unit tests for ledger-and-polarity Gate-0, numeric membership, M10 operators, and benchmark receipts."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import document_numeric_membership as dnm
from src import m10_cpu_operators as m10
from src import quad_domain_gate0_v2 as gate0


class TestLedgerAndPolarityGate0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.challenge = json.loads((ROOT / "data" / "offline_factual_challenge_cases.json").read_text(encoding="utf-8"))

    def test_all_65_adversarial_attacks_vetoed_to_exact_zero(self) -> None:
        attacks = self.challenge["attacks"]
        self.assertEqual(len(attacks), 65)
        for row in attacks:
            res = gate0.score_candidate(
                row["source"],
                row["candidate"],
                row["domain"],
                row["required_fact_ledger"],
                **row["options"],
            )
            self.assertEqual(res["reward_gate0"], 0.0, row["case_id"])
            self.assertTrue(set(row["required_reasons"]) <= set(res["veto_reasons"]), row["case_id"])
            self.assertEqual(res["veto_reasons"], row["expected_veto_reasons"], row["case_id"])

    def test_all_14_faithful_paraphrases_and_4_baseline_controls_pass(self) -> None:
        paraphrases = self.challenge["faithful_paraphrases"]
        controls = self.challenge["baseline_faithful_controls"]
        self.assertEqual(len(paraphrases), 14)
        self.assertEqual(len(controls), 4)
        for row in paraphrases + controls:
            res = gate0.score_candidate(
                row["source"],
                row["candidate"],
                row["domain"],
                row["required_fact_ledger"],
                **row["options"],
            )
            self.assertEqual(res["veto_reasons"], [], row["case_id"])
            self.assertEqual(res["ledger_recall"], 1.0, row["case_id"])
            self.assertGreater(res["reward_gate0"], 0.0, row["case_id"])
            self.assertAlmostEqual(res["reward_gate0"], row["expected_reward_gate0"], places=12)

    def test_significance_polarity_and_conditional_reversals(self) -> None:
        polar = {
            "significant": [
                "reached significance", "reached statistical significance", "achieved significance",
                "was statistically significant", "statistically significant", "significantly",
                "p < 0.05", "p <= 0.05",
            ],
            "non_significant": [
                "failed to reach significance", "did not reach significance",
                "did not reach statistical significance", "was not statistically significant",
                "not statistically significant", "not significant", "non-significant", "no significant",
                "insignificant", "lacked significance", "p > 0.05", "p >= 0.05", "no meaningful difference",
            ],
        }
        for cue, phrases in polar.items():
            for phrase in phrases:
                m = gate0.mentions("The survival difference " + phrase + " (p = 0.12).", "sciwrite")[-1]
                self.assertEqual(m.axes.get("non_significant"), cue, phrase)

        for neg in ("unless", "except if", "except when", "except where", "only if not"):
            for pos in ("if approved", "if authorized", "if permitted", "when approved", "provided that approved"):
                action = pos.split()[-1]
                src = f"A permit is withheld for 30 days {neg} {action}."
                cand = f"A permit is withheld for 30 days {pos}."
                res = gate0.score_candidate(src, cand, "legal")
                self.assertIn("polarity_veto", res["veto_reasons"])
                self.assertEqual(res["reward_gate0"], 0.0)

    def test_unit_equivalences_and_tolerance_boundaries(self) -> None:
        pairs = [
            ("EUR 1.25bn", "€1250 million", "finacc"),
            ("£1.5K", "GBP 1500", "finacc"),
            ("USD 2T", "$2000 billion", "finacc"),
            ("100 bps", "1%", "finacc"),
            ("50 mg", "50000 ug", "medical"),
            ("5 mcg", "0.005 mg", "medical"),
            ("1 kg", "1000 g", "medical"),
            ("1 L", "1000 mL", "medical"),
            ("1 km", "100000 cm", "sciwrite"),
            ("1 year", "12 months", "legal"),
            ("($1.5mn)", "-$1.5M", "finacc"),
        ]
        for a, b, domain in pairs:
            qa = next(gate0.quantities(a, domain))
            qb = next(gate0.quantities(b, domain))
            self.assertTrue(gate0.compatible(qa.value, qa.dim, qa.scale, qb), (a, b))

        q100 = next(gate0.quantities("100 mg", "medical"))
        self.assertTrue(gate0.compatible(q100.value, q100.dim, q100.scale, next(gate0.quantities("101.5 mg", "medical"))))
        self.assertFalse(gate0.compatible(q100.value, q100.dim, q100.scale, next(gate0.quantities("101.51 mg", "medical"))))
        self.assertFalse(gate0.compatible(q100.value, q100.dim, q100.scale, next(gate0.quantities("100 mL", "medical"))))

    def test_locator_exclusion_and_cli_parity(self) -> None:
        src = "Under Section 8 the agency shall review the filing within 30 days."
        cand = "The department must finish its review within 30 days of filing."
        included = gate0.score_candidate(src, cand, "legal", include_locators=True)
        excluded = gate0.score_candidate(src, cand, "legal", include_locators=False)
        self.assertEqual(included["ledger_recall"], 0.5)
        self.assertEqual(excluded["ledger_recall"], 1.0)
        self.assertGreater(excluded["reward_gate0"], 0.0)

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "src" / "quad_domain_gate0_v2.py"),
                "--domain",
                "legal",
                "--source-text",
                src,
                "--candidate-text",
                cand,
                "--exclude-locators",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(proc.stdout), excluded)


class TestDocumentNumericMembership(unittest.TestCase):
    def test_builtin_self_test_suite(self) -> None:
        res = dnm.self_test()
        self.assertTrue(res["passed"])
        self.assertEqual(res["pair_cases"], 35)
        self.assertEqual(res["additional_assertions"], 8)

    def test_smooth_vs_strict_scoring(self) -> None:
        src = "Revenue reached $12.5 million in Q4 with margin 24%."
        partial = "Revenue reached $12.5 million in Q4 with margin 25%."
        out = dnm.verify(src, partial, "finacc")
        self.assertFalse(out["gate0_strict_pass"])
        self.assertAlmostEqual(out["num_precision"], 2 / 3, places=12)
        self.assertAlmostEqual(out["gate0_smooth_score"], (2 / 3) ** 2, places=12)


class TestM10CpuOperators(unittest.TestCase):
    def test_deterministic_extraction_and_bounds(self) -> None:
        text = (
            "Clinical trial summaries must retain exact dosage units and treatment negation. "
            "Cutting sentences into short bursts can lower reading grade while breaking coherence.\n\n"
            "Editors should verify numeric facts first and audit transitions across paragraphs next. "
            "This ordered check keeps critical clinical claims accurate for lay readers."
        )
        f1 = m10.extract_all(text)
        f2 = m10.extract_all(text)
        self.assertEqual(f1, f2)
        self.assertEqual(len(m10.FAST), 17)
        for key in m10.CLASSICAL + m10.FAST + m10.ADAPTIVE + m10.FULL:
            self.assertIn(key, f1)
            self.assertTrue(math.isfinite(float(f1[key])), key)
        self.assertGreaterEqual(f1["wmbe_v1_clarity_score"], 0.0)
        self.assertLessEqual(f1["wmbe_v1_clarity_score"], 1.0)

    def test_empty_and_single_sentence_handling(self) -> None:
        empty = m10.extract_all("")
        self.assertEqual(empty["n_words"], 0.0)
        self.assertEqual(empty["wmbe_v1_clarity_score"], 0.0)
        single = m10.extract_all("All 40 patients finished treatment without side effects.")
        self.assertEqual(single["n_sents"], 1)
        self.assertEqual(single["has_macro_boundary"], 0.0)


class TestAuditedBenchmarkIntegrity(unittest.TestCase):
    def test_core_denominators_and_label_flip_invariance(self) -> None:
        qd = json.loads((ROOT / "data" / "quaddomain_paradox_and_gate0_results.json").read_text(encoding="utf-8"))
        nn = json.loads((ROOT / "data" / "summary_clear_10fold_neural.json").read_text(encoding="utf-8"))
        m3 = json.loads((ROOT / "data" / "module3_human_llm_simpeval_results.json").read_text(encoding="utf-8"))
        self.assertEqual(qd["identity_audit"]["distinct_corpora"], 13)
        self.assertEqual(qd["identity_audit"]["matched_records"], 17497)
        self.assertEqual(qd["identity_audit"]["distinct_exact_text_pairs"], 17459)
        self.assertEqual(nn["evaluated_rows"], 4724)
        self.assertEqual(nn["label_flip"]["max_abs_drift"], 0.0)
        self.assertEqual(m3["triples"]["documents"]["n_cases"], 30)
        self.assertEqual(m3["simpeval"]["n_unique_pairs"], 360)


if __name__ == "__main__":
    unittest.main()
