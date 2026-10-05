"""
Script to analyze sequence redundancy between train and test partitions.
Produces identity distribution, summary table, and histogram.
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import matplotlib.pyplot as plt

from src.config import ALL_DATASETS, TABLES_DIR, FIGURES_DIR
from src.data_loader import load_dataset_file
from src.redundancy import analyze_redundancy


def main(dataset: str):
    print("START: Phase 4 Redundancy Analysis")
    start = time.time()

    ds_list = ALL_DATASETS if dataset == "all" else [dataset]
    all_reports = []

    for ds_name in ds_list:
        print(f"\n[{ds_name}]")
        train_path = Path(f"data/raw/{ds_name}/train.xlsx")
        test_path  = Path(f"data/raw/{ds_name}/test.xlsx")

        if not train_path.exists() or not test_path.exists():
            print(f"  Skipping {ds_name}: raw data not found.")
            continue

        train_df = load_dataset_file(train_path)
        test_df  = load_dataset_file(test_path)

        report, per_seq_df = analyze_redundancy(train_df, test_df, ds_name)
        all_reports.append(report)

        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        per_seq_df.to_csv(TABLES_DIR / f"redundancy_{ds_name}.csv", index=False)

        print(f"  Mean max identity: {report['mean_max_identity']:.3f}")
        print(f"  Median:            {report['median_max_identity']:.3f}")
        for t in [40, 50, 70, 90]:
            val = report.get(f"frac_above_{t}pct", 0)
            print(f"  Fraction >= {t}%:  {val:.3f}")

        # Histogram
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(per_seq_df["max_train_identity"], bins=30, color="#4C72B0", edgecolor="white")
        ax.set_xlabel("Max Identity to Nearest Training Sequence")
        ax.set_ylabel("Count")
        ax.set_title(f"Identity Distribution: {ds_name}")
        ax.axvline(0.7, color="red", linestyle="--", label="70% threshold")
        ax.axvline(0.4, color="orange", linestyle="--", label="40% threshold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"redundancy_{ds_name}.png", dpi=150)
        plt.close()
        print(f"  Saved figure: figures/redundancy_{ds_name}.png")

    if all_reports:
        new_df = pd.DataFrame(all_reports)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        summary_path = TABLES_DIR / "redundancy_summary.csv"
        if summary_path.exists():
            existing = pd.read_csv(summary_path)
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["dataset"], keep="last")
        else:
            combined = new_df
        combined.to_csv(summary_path, index=False)
        print(f"\nSaved summary table: {summary_path}")

    elapsed = time.time() - start
    print(f"\nElapsed time: {elapsed:.2f}s")
    print("DONE: Redundancy Analysis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze train/test sequence redundancy")
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS + ["all"], default="all")
    args = parser.parse_args()
    main(args.dataset)
