"""
Phase 3 Baseline Reproduction Script.
Reproduces published UniDL4BioPep benchmark performance on random train/test splits.
Checks whether reproduced MCC is within 0.02 of the published value (PRD Gate SC-1).

Usage:
    python scripts/train_baseline.py --dataset ace_inhibitory
    python scripts/train_baseline.py --dataset all
"""

import sys
import time
import argparse
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from src.config import (
    ALL_DATASETS, PRIMARY_DATASETS, EMBEDDINGS_DIR,
    TABLES_DIR, DEFAULT_SEED, PUBLISHED_MCC
)
from src.metrics import compute_metrics, bootstrap_ci
from src.models import train_and_predict, AVAILABLE_MODELS
from src.embeddings import format_embedding_df


def run_baseline_for_dataset(dataset: str, model_name: str = "cnn", seed: int = DEFAULT_SEED) -> dict:
    emb_dir = EMBEDDINGS_DIR / dataset
    tr_path = emb_dir / "train.csv"
    te_path = emb_dir / "test.csv"

    if not tr_path.exists() or not te_path.exists():
        print(f"  [SKIP] Embeddings missing for {dataset}")
        return None

    train_df = format_embedding_df(pd.read_csv(tr_path))
    test_df = format_embedding_df(pd.read_csv(te_path))

    feat_cols = [c for c in train_df.columns if c.startswith("esm")]
    train_df = train_df.dropna(subset=feat_cols).reset_index(drop=True)
    test_df = test_df.dropna(subset=feat_cols).reset_index(drop=True)

    y_true = test_df["label"].values.astype(int)

    t0 = time.time()
    y_pred, y_prob = train_and_predict(train_df, test_df, model_name=model_name, seed=seed)
    train_time = round(time.time() - t0, 2)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    ci = bootstrap_ci(y_true, y_pred, y_prob, n_resamples=1000, seed=seed, metric="mcc")

    published = PUBLISHED_MCC.get(dataset)
    mcc_gap = metrics["mcc"] - published if published is not None else None
    within_gate = abs(mcc_gap) <= 0.02 if mcc_gap is not None else False

    result = {
        "dataset": dataset,
        "model": model_name,
        "split": "random",
        "seed": seed,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "train_time_s": train_time,
        **metrics,
        "mcc_ci_lower": ci["ci_lower"],
        "mcc_ci_upper": ci["ci_upper"],
        "published_mcc": published,
        "mcc_gap": mcc_gap,
        "within_0.02_gate": within_gate,
        "timestamp": datetime.datetime.now().isoformat(),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Reproduce published baseline performance")
    parser.add_argument("--dataset", choices=ALL_DATASETS + ["all"], default="all")
    parser.add_argument("--model", choices=AVAILABLE_MODELS + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    print("=" * 70)
    print("START: Phase 3 Baseline Reproduction (Gate SC-1)")
    print(f"Dataset(s): {args.dataset} | Model(s): {args.model} | Seed: {args.seed}")
    print("=" * 70)

    datasets = PRIMARY_DATASETS if args.dataset == "all" else [args.dataset]
    models = ["cnn", "random_forest", "rbf_svm", "logistic_l2"] if args.model == "all" else [args.model]

    results = []
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    baseline_csv = TABLES_DIR / "baseline_reproduction.csv"

    # Load existing if available
    if baseline_csv.exists():
        existing_df = pd.read_csv(baseline_csv)
    else:
        existing_df = pd.DataFrame()

    for ds in datasets:
        print(f"\n--- Dataset: {ds} (Published MCC: {PUBLISHED_MCC.get(ds, 'N/A')}) ---")
        for m in models:
            res = run_baseline_for_dataset(ds, model_name=m, seed=args.seed)
            if res:
                results.append(res)
                gate_str = "PASS (<=0.02)" if res["within_0.02_gate"] else "OUTSIDE (>0.02)"
                print(f"  [{m:18s}] MCC={res['mcc']:.4f} [{res['mcc_ci_lower']:.3f}, {res['mcc_ci_upper']:.3f}] | "
                      f"Published={res['published_mcc']:.3f} | Gap={res['mcc_gap']:+.4f} | Gate: {gate_str}")

    if results:
        new_df = pd.DataFrame(results)
        combined = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
        combined = combined.drop_duplicates(subset=["dataset", "model", "split", "seed"], keep="last")
        combined.to_csv(baseline_csv, index=False)
        print(f"\nSaved baseline reproduction summary: {baseline_csv}")

    print("\n" + "=" * 70)
    print("DONE: Phase 3 Baseline Reproduction")
    print("=" * 70)


if __name__ == "__main__":
    main()
