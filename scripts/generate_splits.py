"""
Script to generate and cache homology-aware splits.
"""

import sys
import time
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import ALL_DATASETS, SPLITS_DIR, DEFAULT_SEED
from src.data_loader import load_dataset_file
from src.splitting import generate_all_splits

THRESHOLDS = [0.90, 0.70, 0.50, 0.40]


def main(dataset: str, threshold: float = None):
    print("START: Phase 5 Generate Homology-Aware Splits")
    start = time.time()

    ds_list = ALL_DATASETS if dataset == "all" else [dataset]

    for ds_name in ds_list:
        print(f"\n[{ds_name}]")
        train_path = Path(f"data/raw/{ds_name}/train.xlsx")
        test_path  = Path(f"data/raw/{ds_name}/test.xlsx")

        if not train_path.exists() or not test_path.exists():
            print(f"  Skipping {ds_name}: raw data not found.")
            continue

        train_df = load_dataset_file(train_path)
        test_df  = load_dataset_file(test_path)

        # Pool all data to re-split homology-aware
        all_df = pd.concat([train_df, test_df], ignore_index=True)
        pos_count = (all_df["label"] == 1).sum()
        neg_count = (all_df["label"] == 0).sum()
        print(f"  Total sequences: {len(all_df)} ({pos_count} pos, {neg_count} neg)")

        thresh_list = [threshold] if threshold else THRESHOLDS
        splits = generate_all_splits(all_df, thresholds=thresh_list, seed=DEFAULT_SEED)

        out_dir = SPLITS_DIR / ds_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for split_name, (tr, te) in splits.items():
            tr_path = out_dir / f"{split_name}_train.csv"
            te_path = out_dir / f"{split_name}_test.csv"
            tr.to_csv(tr_path, index=False)
            te.to_csv(te_path, index=False)

            tr_pos = (tr["label"] == 1).sum()
            te_pos = (te["label"] == 1).sum()
            print(f"  [{split_name}] train={len(tr)} ({tr_pos}+/{len(tr)-tr_pos}-), test={len(te)} ({te_pos}+/{len(te)-te_pos}-)")

    elapsed = time.time() - start
    print(f"\nElapsed time: {elapsed:.2f}s")
    print("DONE: Phase 5 Split Generation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate homology-aware train/test splits")
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS + ["all"], default="all")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Single identity threshold (e.g. 0.70). Default: all thresholds.")
    args = parser.parse_args()
    main(args.dataset, args.threshold)
