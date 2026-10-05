"""
Script to download/load datasets and run Phase 1 validation.
"""

import sys
import time
import argparse
from pathlib import Path

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests


from src.config import RAW_DATA_DIR, TABLES_DIR, PRIMARY_DATASETS, RESERVE_DATASETS, ALL_DATASETS
from src.data_loader import DATASET_URLS, load_dataset_file
from src.validation import validate_dataset

# Expected counts according to PRD Section 3
EXPECTED_COUNTS = {
    "antimicrobial": {"train_pos": 3876, "train_neg": 9552, "test_pos": 2584, "test_neg": 6369},
    "ace_inhibitory": {"train_pos": 913, "train_neg": 913, "test_pos": 386, "test_neg": 386},
    "anti_mrsa": {"train_pos": 118, "train_neg": 678, "test_pos": 30, "test_neg": 169},
    "quorum_sensing": {"train_pos": 200, "train_neg": 200, "test_pos": 20, "test_neg": 20},
    "bitter": {"train_pos": 256, "train_neg": 256, "test_pos": 64, "test_neg": 64},
}


def download_file(url: str, dest_path: Path) -> bool:
    """Download file with GET request if not already present."""
    if dest_path.exists():
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url)
    if response.status_code == 200:
        with open(dest_path, "wb") as f:
            f.write(response.content)
        return True
    return False


def run_validation(datasets=None):
    print("START: Phase 1 Data Ingestion and Validation")
    start_time = time.time()
    
    if datasets is None:
        datasets = ALL_DATASETS
        
    validation_results = []
    
    for ds_name in datasets:
        print(f"\nProcessing dataset: {ds_name}")
        urls = DATASET_URLS.get(ds_name)
        if not urls:
            print(f"URL configuration missing for dataset {ds_name}")
            continue
            
        train_path = RAW_DATA_DIR / ds_name / "train.xlsx"
        test_path = RAW_DATA_DIR / ds_name / "test.xlsx"
        
        print(f"Downloading/verifying data files for {ds_name}...")
        train_ok = download_file(urls["train"], train_path)
        test_ok = download_file(urls["test"], test_path)
        
        if not train_ok or not test_ok:
            print(f"ERROR: Failed to download files for dataset {ds_name}")
            continue
            
        train_df = load_dataset_file(train_path)
        test_df = load_dataset_file(test_path)
        
        report = validate_dataset(train_df, test_df, ds_name)
        validation_results.append(report)
        
        # Check against expected counts
        exp = EXPECTED_COUNTS.get(ds_name, {})
        discrepancies = []
        if report["train_pos"] != exp.get("train_pos"):
            discrepancies.append(f"train_pos: {report['train_pos']} (expected {exp.get('train_pos')})")
        if report["train_neg"] != exp.get("train_neg"):
            discrepancies.append(f"train_neg: {report['train_neg']} (expected {exp.get('train_neg')})")
        if report["test_pos"] != exp.get("test_pos"):
            discrepancies.append(f"test_pos: {report['test_pos']} (expected {exp.get('test_pos')})")
        if report["test_neg"] != exp.get("test_neg"):
            discrepancies.append(f"test_neg: {report['test_neg']} (expected {exp.get('test_neg')})")
            
        print(f"  Train: {report['train_rows']} rows ({report['train_pos']} pos, {report['train_neg']} neg, {report['train_duplicates']} dup, {report['train_invalid']} invalid)")
        print(f"  Test:  {report['test_rows']} rows ({report['test_pos']} pos, {report['test_neg']} neg, {report['test_duplicates']} dup, {report['test_invalid']} invalid)")
        print(f"  Train/Test Overlap: {report['train_test_overlap']} sequence(s)")
        
        if discrepancies:
            print(f"  [WARNING] Discrepancy detected vs PRD expected counts:")
            for d in discrepancies:
                print(f"    - {d}")
        else:
            print(f"  [OK] Counts exactly match PRD expectations.")
            
    summary_df = pd.DataFrame(validation_results)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_table = TABLES_DIR / "validation_summary.csv"
    summary_df.to_csv(out_table, index=False)
    
    elapsed = time.time() - start_time
    print(f"\nSaved validation summary to: {out_table}")
    print(f"Elapsed time: {elapsed:.2f}s")
    print("DONE: Phase 1 Data Ingestion and Validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate UniDL4BioPep Datasets")
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS + ["all"], default="all")
    args = parser.parse_args()
    
    ds_list = ALL_DATASETS if args.dataset == "all" else [args.dataset]
    run_validation(ds_list)
