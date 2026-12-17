#!/usr/bin/env python3
"""Integrity verification for headline metrics across Experiments 084, 085, 086, and 087."""
from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def test_summary_084_integrity() -> None:
    s84 = _load("summary_084.json")
    assert s84["total_params_r8k2"] == 4_511_046
    assert s84["total_params_tstd"] == 4_506_912

    c_main = s84["comparisons"]["1.0B_full_F2_vs_tstd_8192"]["pooled_3seed"]
    assert math.isclose(c_main["bpb_a"], 1.846915, abs_tol=5e-7), f"084 F2 bpb mismatch: {c_main['bpb_a']}"
    assert math.isclose(c_main["bpb_b"], 1.922000, abs_tol=5e-7), f"084 T_std_eq bpb mismatch: {c_main['bpb_b']}"

    c_08b = s84["comparisons"]["0.8B_full_coop_direct_vs_self_Fmix"]["pooled_3seed"]
    assert math.isclose(c_08b["rel_gain_pct"], 1.4401, abs_tol=5e-5), f"084 0.8B gain mismatch: {c_08b['rel_gain_pct']}"


def test_summary_085_integrity() -> None:
    s85 = _load("summary_085.json")
    abba = s85["abba_100"]["comparisons"]
    assert math.isclose(abba["Dyn08B_vs_Tstd_prefill_p05"]["ratio"], 2.8195, abs_tol=5e-5)
    assert math.isclose(abba["Dyn08B_vs_Tstd_decode_p05"]["ratio"], 1.6871, abs_tol=5e-5)

    long_modes = s85["long_4000"]["modes"]
    assert math.isclose(long_modes["free_gen"]["comparisons"]["Dyn08B_vs_Tstd_win_p05"]["ratio"], 1.7625, abs_tol=5e-5)
    assert math.isclose(long_modes["fixed_seq"]["comparisons"]["Dyn08B_vs_Tstd_win_p05"]["ratio"], 1.9742, abs_tol=5e-5)


def test_summary_086_integrity() -> None:
    s86 = _load("summary_086.json")
    en = s86["domains"]["en_wiki"]["comparisons"]
    assert math.isclose(en["1.0B_full_F2_vs_tstd_8192"]["rel_gain_pct"], 4.0270, abs_tol=5e-5)
    assert math.isclose(en["1.0B_full_F2_vs_tstd_9734"]["rel_gain_pct"], -0.3340, abs_tol=5e-5)
    assert math.isclose(en["0.8B_full_coop_direct_vs_self_Fmix"]["rel_gain_pct"], 1.7612, abs_tol=5e-5)

    py = s86["domains"]["py_code"]["comparisons"]
    assert math.isclose(py["1.0B_full_F2_vs_tstd_8192"]["rel_gain_pct"], -3.1250, abs_tol=5e-5)
    assert math.isclose(py["1.0B_full_F2_vs_tstd_9734"]["rel_gain_pct"], -12.6459, abs_tol=5e-5)
    assert math.isclose(py["0.8B_full_coop_direct_vs_self_Fmix"]["rel_gain_pct"], 2.1862, abs_tol=5e-5)


def test_summary_087_integrity() -> None:
    s87 = _load("summary_087.json")
    comp = s87["comparisons"]
    assert math.isclose(comp["1.0B_full_F2_vs_tstd_8192"]["rel_gain_pct"], 3.8457, abs_tol=5e-5)
    assert math.isclose(comp["1.0B_full_F2_vs_tstd_match"]["rel_gain_pct"], 0.9617, abs_tol=5e-5)
    assert math.isclose(comp["0.8B_full_coop_direct_vs_self_Fmix_actual"]["rel_gain_pct"], 1.4608, abs_tol=5e-5)


if __name__ == "__main__":
    test_summary_084_integrity()
    test_summary_085_integrity()
    test_summary_086_integrity()
    test_summary_087_integrity()
    print("[PASS] test_results_integrity: all 084/085/086/087 headline metrics verified.")
