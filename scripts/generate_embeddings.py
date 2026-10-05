"""
Script to generate or fetch ESM-2 embeddings for datasets.
"""

import sys
import time
import argparse
from pathlib import Path

# Add root directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ALL_DATASETS
from src.embeddings import get_or_generate_embeddings


def main(dataset: str):
    print(f"START: Generating/fetching ESM-2 embeddings for dataset: {dataset}")
    start = time.time()
    
    ds_list = ALL_DATASETS if dataset == "all" else [dataset]
    for ds in ds_list:
        print(f"\nProcessing {ds}...")
        df_train = get_or_generate_embeddings(ds, "train")
        df_test = get_or_generate_embeddings(ds, "test")
        
        feat_cols = [c for c in df_train.columns if c.startswith("esm")]
        print(f"  Train embeddings: {df_train.shape[0]} sequences, {len(feat_cols)} dimensions")
        print(f"  Test embeddings:  {df_test.shape[0]} sequences, {len(feat_cols)} dimensions")
        
    elapsed = time.time() - start
    print(f"\nElapsed time: {elapsed:.2f}s")
    print("DONE: Phase 2 ESM-2 Embeddings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate/Fetch ESM-2 Embeddings")
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS + ["all"], default="all")
    args = parser.parse_args()
    main(args.dataset)
