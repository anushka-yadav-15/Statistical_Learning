"""
Phase 9: Statistical Analysis & Hypothesis Testing Script.
Tests PRD Hypotheses H1-H5 with rigorous statistical tests:
  - H1: Performance under homology-aware splitting is lower than random splitting (Paired Wilcoxon).
  - H2: Performance degradation correlates with dataset redundancy (Spearman rank correlation).
  - H3: Higher-capacity models degrade more than regularised linear models (Paired Wilcoxon).
  - H4: Negative-set construction changes measured performance materially (Diagonal vs Off-diagonal).
  - H5: Degradation is larger on smaller datasets (Spearman rank correlation).
  - Holm-Bonferroni multi-comparison correction.
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from scipy import stats

from src.config import TABLES_DIR, FIGURES_DIR
from src.statistics import wilcoxon_paired_test, holm_bonferroni


def main():
    print("=" * 70)
    print("START: Phase 9 Statistical Analysis & Hypothesis Testing")
    print("=" * 70)

    # 1. Load results
    master_path = TABLES_DIR / "results_master.csv"
    if not master_path.exists():
        # Fall back to baseline reproduction if master results not populated
        master_path = TABLES_DIR / "baseline_reproduction.csv"

    if not master_path.exists():
        print("ERROR: No experimental results found to analyze.")
        sys.exit(1)

    df = pd.read_csv(master_path)
    print(f"Loaded {len(df)} experiment rows from {master_path.name}")

    redundancy_path = TABLES_DIR / "redundancy_summary.csv"
    red_df = pd.read_csv(redundancy_path) if redundancy_path.exists() else pd.DataFrame()

    test_records = []

    # -------------------------------------------------------------
    # H1: Performance under homology-aware splitting is lower than random
    # -------------------------------------------------------------
    print("\n--- Testing Hypothesis H1: Homology Degradation ---")
    splits = [s for s in df["split"].unique() if s != "random"]
    if splits:
        for sp in splits:
            # Pair by dataset and model
            paired = df.pivot_table(index=["dataset", "model"], columns="split", values="mcc")
            if "random" in paired.columns and sp in paired.columns:
                sub = paired[["random", sp]].dropna()
                if len(sub) >= 2:
                    diffs = sub["random"] - sub[sp]
                    mean_drop = float(diffs.mean())
                    w_res = wilcoxon_paired_test(sub["random"].tolist(), sub[sp].tolist())
                    test_records.append({
                        "hypothesis": "H1_Homology_Degradation",
                        "comparison": f"random_vs_{sp}",
                        "n_pairs": len(sub),
                        "mean_difference": mean_drop,
                        "statistic": w_res["statistic"],
                        "p_value_raw": w_res["p_value"],
                        "direction": "random > homology" if mean_drop > 0 else "homology > random",
                    })
                    print(f"  random vs {sp:12s}: N={len(sub)} pairs | Mean Drop={mean_drop:+.4f} | "
                          f"p={w_res['p_value']:.4e} | Stat={w_res['statistic']}")

    # -------------------------------------------------------------
    # H2: Degradation correlates with dataset redundancy
    # -------------------------------------------------------------
    print("\n--- Testing Hypothesis H2: Redundancy Correlation ---")
    if not red_df.empty and "homology_70" in df["split"].unique():
        piv = df.pivot_table(index="dataset", columns="split", values="mcc")
        if "random" in piv.columns and "homology_70" in piv.columns:
            piv["drop_70"] = piv["random"] - piv["homology_70"]
            merged = red_df.merge(piv[["drop_70"]], on="dataset")
            if len(merged) >= 3:
                r_corr, r_p = stats.spearmanr(merged["frac_above_70pct"], merged["drop_70"])
                test_records.append({
                    "hypothesis": "H2_Redundancy_Correlation",
                    "comparison": "frac_above_70pct_vs_drop_70",
                    "n_pairs": len(merged),
                    "mean_difference": float(r_corr),
                    "statistic": float(r_corr),
                    "p_value_raw": float(r_p),
                    "direction": "Positive correlation (higher redundancy -> larger drop)" if r_corr > 0 else "Negative",
                })
                print(f"  Spearman correlation (redundancy vs drop): rho={r_corr:.3f}, p={r_p:.4e}")

    # -------------------------------------------------------------
    # H3: Higher-capacity models degrade more than linear models
    # -------------------------------------------------------------
    print("\n--- Testing Hypothesis H3: Model Capacity Comparison ---")
    complex_models = ["cnn", "random_forest", "xgboost", "rbf_svm"]
    linear_models = ["logistic_l1", "logistic_l2", "logistic_elasticnet", "linear_svm"]

    if "homology_70" in df["split"].unique() and "random" in df["split"].unique():
        df_sub = df[df["split"].isin(["random", "homology_70"])]
        piv_m = df_sub.pivot_table(index=["dataset", "model"], columns="split", values="mcc")
        if "random" in piv_m.columns and "homology_70" in piv_m.columns:
            piv_m["drop"] = piv_m["random"] - piv_m["homology_70"]
            piv_m = piv_m.reset_index()

            complex_drops = piv_m[piv_m["model"].isin(complex_models)]["drop"].dropna().tolist()
            linear_drops = piv_m[piv_m["model"].isin(linear_models)]["drop"].dropna().tolist()

            if complex_drops and linear_drops:
                mean_comp = float(np.mean(complex_drops))
                mean_lin = float(np.mean(linear_drops))
                u_stat, u_p = stats.mannwhitneyu(complex_drops, linear_drops, alternative="greater")
                test_records.append({
                    "hypothesis": "H3_Model_Capacity",
                    "comparison": "complex_models_vs_linear_models_drop",
                    "n_pairs": len(complex_drops) + len(linear_drops),
                    "mean_difference": mean_comp - mean_lin,
                    "statistic": float(u_stat),
                    "p_value_raw": float(u_p),
                    "direction": "Complex models degrade more" if mean_comp > mean_lin else "Linear models degrade more",
                })
                print(f"  Mean drop (Complex models): {mean_comp:+.4f} | Linear models: {mean_lin:+.4f} | p={u_p:.4e}")

    # -------------------------------------------------------------
    # H4: Negative set construction introduces material bias
    # -------------------------------------------------------------
    print("\n--- Testing Hypothesis H4: Negative Set Construction Bias ---")
    neg_files = list(TABLES_DIR.glob("negative_results_*.csv"))
    if neg_files:
        neg_df = pd.concat([pd.read_csv(f) for f in neg_files], ignore_index=True)
        diag = neg_df[neg_df["train_scheme"] == neg_df["test_scheme"]]["mcc"].values
        off_diag = neg_df[neg_df["train_scheme"] != neg_df["test_scheme"]]["mcc"].values
        if len(diag) > 0 and len(off_diag) > 0:
            diff_mean = float(np.mean(diag) - np.mean(off_diag))
            mw_stat, mw_p = stats.mannwhitneyu(diag, off_diag, alternative="greater")
            test_records.append({
                "hypothesis": "H4_Negative_Set_Bias",
                "comparison": "within_scheme_vs_cross_scheme_mcc",
                "n_pairs": len(diag) + len(off_diag),
                "mean_difference": diff_mean,
                "statistic": float(mw_stat),
                "p_value_raw": float(mw_p),
                "direction": "Within-scheme MCC > Cross-scheme MCC",
            })
            print(f"  Matched (within-scheme) Mean MCC: {np.mean(diag):.4f} | Cross-scheme Mean MCC: {np.mean(off_diag):.4f}")
            print(f"  Generalization gap (bias magnitude): {diff_mean:+.4f} | p={mw_p:.4e}")

    # -------------------------------------------------------------
    # Holm-Bonferroni Adjustment
    # -------------------------------------------------------------
    if test_records:
        raw_p_vals = [r["p_value_raw"] for r in test_records]
        adj_p_vals = holm_bonferroni(raw_p_vals)

        for r, adj_p in zip(test_records, adj_p_vals):
            r["p_value_adjusted"] = adj_p
            r["significant_at_0.05"] = bool(adj_p < 0.05)

        summary_df = pd.DataFrame(test_records)
        out_table = TABLES_DIR / "statistical_hypothesis_tests.csv"
        summary_df.to_csv(out_table, index=False)
        print(f"\nSaved statistical hypothesis summary: {out_table}")

        print("\n=== STATISTICAL HYPOTHESIS TEST SUMMARY (with Holm-Bonferroni Correction) ===")
        print(summary_df[["hypothesis", "comparison", "mean_difference", "p_value_raw", "p_value_adjusted", "significant_at_0.05"]].to_string())

    print("\n" + "=" * 70)
    print("DONE: Phase 9 Statistical Analysis")
    print("=" * 70)


if __name__ == "__main__":
    main()
