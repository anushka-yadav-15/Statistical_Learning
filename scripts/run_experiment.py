"""
Main experiment runner: train model on a dataset/split and report metrics.
Features:
- Incremental persisting to results_master.csv (no lost progress)
- In-memory caching of split embeddings
- Automatic resume capability
- Support for CNN, classical ML, and majority baseline

Usage:
    # Smoke test (single model, single split)
    python scripts/run_experiment.py --dataset ace_inhibitory --model random_forest --split random

    # Experiment across all models for a dataset
    python scripts/run_experiment.py --dataset ace_inhibitory --model all --split all

    # Full experiment matrix across datasets
    python scripts/run_experiment.py --full
"""

import sys
import time
import argparse
import json
import warnings
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from src.config import (
    ALL_DATASETS, PRIMARY_DATASETS, EMBEDDINGS_DIR, SPLITS_DIR,
    TABLES_DIR, MANIFESTS_DIR, DEFAULT_SEED, PUBLISHED_MCC
)
from src.metrics import compute_metrics, bootstrap_ci
from src.models import train_and_predict, AVAILABLE_MODELS
from src.embeddings import format_embedding_df

# In-memory cache for loaded splits: (dataset, split_name) -> (train_df, test_df)
_SPLIT_CACHE = {}


def load_embedding_split(dataset: str, split_name: str) -> tuple:
    """Load train/test embedding CSVs with memory caching."""
    cache_key = f"{dataset}_{split_name}"
    if cache_key in _SPLIT_CACHE:
        return _SPLIT_CACHE[cache_key]

    split_dir = SPLITS_DIR / dataset
    emb_dir   = EMBEDDINGS_DIR / dataset

    # For 'random' split use the original pre-computed embeddings directly
    if split_name == "random":
        tr_emb_path = emb_dir / "train.csv"
        te_emb_path = emb_dir / "test.csv"

        if not tr_emb_path.exists() or not te_emb_path.exists():
            raise FileNotFoundError(f"Embeddings not found for {dataset}. Run generate_embeddings first.")

        train_df = pd.read_csv(tr_emb_path)
        test_df  = pd.read_csv(te_emb_path)
        train_df = format_embedding_df(train_df)
        test_df  = format_embedding_df(test_df)
        _SPLIT_CACHE[cache_key] = (train_df, test_df)
        return train_df, test_df

    # For homology splits, load the split CSVs and merge embeddings
    tr_split_path = split_dir / f"{split_name}_train.csv"
    te_split_path = split_dir / f"{split_name}_test.csv"

    if not tr_split_path.exists():
        raise FileNotFoundError(
            f"Split not found: {tr_split_path}. Run generate_splits first."
        )

    tr_split = pd.read_csv(tr_split_path)
    te_split = pd.read_csv(te_split_path)

    # Load all embeddings and filter
    all_emb_tr = pd.read_csv(emb_dir / "train.csv")
    all_emb_te = pd.read_csv(emb_dir / "test.csv")
    all_emb    = pd.concat([all_emb_tr, all_emb_te], ignore_index=True)
    all_emb    = format_embedding_df(all_emb)

    feat_cols = [c for c in all_emb.columns if c.startswith("esm")]

    def merge_embeddings(split_df, emb_df):
        merged = split_df[["sequence", "label"]].merge(
            emb_df[["sequence"] + feat_cols], on="sequence", how="left"
        )
        return merged

    train_emb = merge_embeddings(tr_split, all_emb)
    test_emb  = merge_embeddings(te_split, all_emb)

    _SPLIT_CACHE[cache_key] = (train_emb, test_emb)
    return train_emb, test_emb


def append_to_master(result_dict: dict, master_csv: Path):
    """Atomically append a single experiment result to master results CSV."""
    df_row = pd.DataFrame([result_dict])
    if master_csv.exists():
        df_row.to_csv(master_csv, mode="a", header=False, index=False)
    else:
        df_row.to_csv(master_csv, mode="w", header=True, index=False)


def run_one(dataset: str, model_name: str, split_name: str, seed: int = DEFAULT_SEED) -> dict:
    try:
        train_df, test_df = load_embedding_split(dataset, split_name)
    except FileNotFoundError as e:
        print(f"    SKIP: {e}")
        return None

    feat_cols = [c for c in train_df.columns if c.startswith("esm")]
    if len(feat_cols) == 0:
        print(f"    SKIP: No embedding features found for {dataset}/{split_name}.")
        return None

    train_df = train_df.dropna(subset=feat_cols).reset_index(drop=True)
    test_df  = test_df.dropna(subset=feat_cols).reset_index(drop=True)

    if len(train_df) == 0 or len(test_df) == 0:
        print(f"    SKIP: Empty split after dropping NaN rows.")
        return None

    y_true = test_df["label"].values.astype(int)

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        y_pred, y_prob = train_and_predict(train_df, test_df, model_name, seed=seed)
    elapsed = time.time() - t0

    metrics = compute_metrics(y_true, y_pred, y_prob)
    ci = bootstrap_ci(y_true, y_pred, y_prob, n_resamples=1000, seed=seed, metric="mcc")

    published = PUBLISHED_MCC.get(dataset)
    mcc_gap = metrics["mcc"] - published if published is not None else None

    result = {
        "dataset": dataset,
        "model": model_name,
        "split": split_name,
        "seed": seed,
        "timestamp": datetime.datetime.now().isoformat(),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "train_time_s": round(elapsed, 2),
        **metrics,
        "mcc_ci_lower": ci["ci_lower"],
        "mcc_ci_upper": ci["ci_upper"],
        "published_mcc": published,
        "mcc_gap_vs_published": mcc_gap,
    }

    ci_str = f"[{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]"
    print(f"    MCC={metrics['mcc']:.4f} {ci_str:16s}  ROC-AUC={metrics['roc_auc']:.4f}  "
          f"({elapsed:.2f}s) vs pub={published}")
    return result


def main():
    parser = argparse.ArgumentParser(description="UniDL4BioPep Re-evaluation Experiment Runner")
    parser.add_argument("--dataset",  default="ace_inhibitory", choices=ALL_DATASETS + ["all"])
    parser.add_argument("--model",    default="logistic_l2",    choices=AVAILABLE_MODELS + ["all"])
    parser.add_argument("--split",    default="random",
                        choices=["random", "homology_90", "homology_70", "homology_50", "homology_40", "all"])
    parser.add_argument("--seed",     type=int, default=DEFAULT_SEED)
    parser.add_argument("--full",     action="store_true", help="Run full experiment matrix")
    parser.add_argument("--resume",   action="store_true", default=True, help="Skip already finished runs in master CSV")
    args = parser.parse_args()

    print("=" * 70)
    print("START: run_experiment.py")
    print(f"  Dataset: {args.dataset} | Model: {args.model} | Split: {args.split} | Seed: {args.seed}")
    print("=" * 70)
    overall_start = time.time()

    if args.full:
        datasets = ["ace_inhibitory", "anti_mrsa", "quorum_sensing", "bitter"]
        models   = AVAILABLE_MODELS
        splits   = ["random", "homology_90", "homology_70", "homology_50", "homology_40"]
    else:
        datasets = ["ace_inhibitory", "anti_mrsa", "quorum_sensing", "bitter"] if args.dataset == "all" else [args.dataset]
        models   = AVAILABLE_MODELS if args.model == "all" else [args.model]
        splits   = ["random", "homology_90", "homology_70", "homology_50", "homology_40"] if args.split == "all" else [args.split]

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    master_csv = TABLES_DIR / "results_master.csv"

    # Set of existing runs to skip if resume is True
    existing_runs = set()
    if args.resume and master_csv.exists():
        try:
            m_df = pd.read_csv(master_csv)
            for _, r in m_df.iterrows():
                existing_runs.add((str(r["dataset"]), str(r["model"]), str(r["split"]), int(r["seed"])))
            print(f"Resuming: found {len(existing_runs)} existing experiments in {master_csv.name}")
        except Exception:
            pass

    results = []
    total_combinations = len(datasets) * len(splits) * len(models)
    counter = 0

    for ds in datasets:
        for sp in splits:
            for m in models:
                counter += 1
                key = (ds, m, sp, args.seed)
                if key in existing_runs:
                    print(f"[{counter}/{total_combinations}] SKIP (already in master): {ds} | {m} | {sp}")
                    continue

                print(f"[{counter}/{total_combinations}] RUN: {ds} | {m} | {sp}")
                r = run_one(ds, m, sp, seed=args.seed)
                if r:
                    results.append(r)
                    append_to_master(r, master_csv)
                    existing_runs.add(key)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if results:
        results_df = pd.DataFrame(results)
        out_path = TABLES_DIR / f"results_{ts}.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved run results: {out_path}")

    manifest_path = MANIFESTS_DIR / f"manifest_{ts}.json"
    manifest = {
        "timestamp": ts,
        "datasets": datasets,
        "models": models,
        "splits": splits,
        "seed": args.seed,
        "n_experiments_new": len(results),
        "total_master_records": len(existing_runs),
        "master_file": str(master_csv),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")

    elapsed = time.time() - overall_start
    print(f"\nTotal elapsed: {elapsed:.2f}s")
    print("DONE: run_experiment.py")


if __name__ == "__main__":
    main()
