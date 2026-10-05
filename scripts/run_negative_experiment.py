"""
Phase 7: Negative-Set Experiment Runner.
Generates 3x3 cross-scheme matrix (Train A/B/C x Test A/B/C):
  Scheme A: Original published negatives
  Scheme B: Shuffled composition-matched negatives
  Scheme C: Random SwissProt fragments matched to positive sequence lengths

Evaluates model generalization across negative set constructions (PRD Gate SC-5, Hypothesis H4).
Usage:
    python scripts/run_negative_experiment.py --dataset quorum_sensing --model random_forest
    python scripts/run_negative_experiment.py --dataset anti_mrsa --model random_forest
"""

import sys
import time
import argparse
import datetime
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ALL_DATASETS, EMBEDDINGS_DIR, TABLES_DIR, FIGURES_DIR,
    DEFAULT_SEED, ESM_EMBEDDING_DIM
)
from src.embeddings import load_esm_model, extract_esm_embeddings_batch, format_embedding_df
from src.negative_sets import (
    generate_shuffled_negatives, generate_swissprot_negatives, get_mock_swissprot_seqs
)
from src.models import train_and_predict, AVAILABLE_MODELS
from src.metrics import compute_metrics, bootstrap_ci


def fetch_swissprot_sequences(n_proteins: int = 50) -> list:
    """Fetch reviewed SwissProt protein sequences via UniProt REST API."""
    try:
        url = f"https://rest.uniprot.org/uniprotkb/search?query=reviewed:true+AND+organism_id:9606&format=fasta&size={n_proteins}"
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            lines = r.text.splitlines()
            seqs = []
            cur = []
            for l in lines:
                if l.startswith(">"):
                    if cur:
                        seqs.append("".join(cur))
                        cur = []
                else:
                    cur.append(l.strip())
            if cur:
                seqs.append("".join(cur))
            if seqs:
                return seqs
    except Exception as e:
        print(f"  Note: UniProt live fetch failed ({e}). Using mock SwissProt sequences.")
    return get_mock_swissprot_seqs(n=100, seed=42)


def get_scheme_embeddings(
    dataset: str,
    scheme: str,
    orig_train_df: pd.DataFrame,
    orig_test_df: pd.DataFrame,
    esm_model=None,
    alphabet=None,
    seed: int = DEFAULT_SEED
) -> tuple:
    """
    Returns (train_emb_df, test_emb_df) for a given negative scheme ('A', 'B', or 'C').
    Caches synthetic negatives to disk.
    """
    feat_cols = [f"esm{i}" for i in range(ESM_EMBEDDING_DIM)]

    if scheme == "A":
        return orig_train_df, orig_test_df

    neg_cache_dir = EMBEDDINGS_DIR / "negative_sets" / dataset
    neg_cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = neg_cache_dir / f"train_scheme_{scheme}.csv"
    te_cache = neg_cache_dir / f"test_scheme_{scheme}.csv"

    if tr_cache.exists() and te_cache.exists():
        tr_df = pd.read_csv(tr_cache)
        te_df = pd.read_csv(te_cache)
        return format_embedding_df(tr_df), format_embedding_df(te_df)

    if esm_model is None or alphabet is None:
        esm_model, alphabet = load_esm_model()

    pos_tr = orig_train_df[orig_train_df["label"] == 1].reset_index(drop=True)
    pos_te = orig_test_df[orig_test_df["label"] == 1].reset_index(drop=True)
    n_neg_tr = len(orig_train_df[orig_train_df["label"] == 0])
    n_neg_te = len(orig_test_df[orig_test_df["label"] == 0])

    if scheme == "B":
        print(f"  Generating Scheme B (shuffled) negatives: {n_neg_tr} train, {n_neg_te} test...")
        neg_tr_seqs = generate_shuffled_negatives(pos_tr["sequence"].tolist(), n=n_neg_tr, seed=seed)
        neg_te_seqs = generate_shuffled_negatives(pos_te["sequence"].tolist(), n=n_neg_te, seed=seed + 1)
    elif scheme == "C":
        print(f"  Generating Scheme C (SwissProt) negatives: {n_neg_tr} train, {n_neg_te} test...")
        swissprot = fetch_swissprot_sequences(n_proteins=50)
        neg_tr_seqs = generate_swissprot_negatives(pos_tr["sequence"].tolist(), swissprot, seed=seed)
        neg_te_seqs = generate_swissprot_negatives(pos_te["sequence"].tolist(), swissprot, seed=seed + 1)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    # Compute ESM-2 embeddings for new negative sequences
    print(f"  Computing ESM-2 embeddings for {scheme} negatives...")
    emb_neg_tr = extract_esm_embeddings_batch(esm_model, alphabet, neg_tr_seqs, batch_size=32)
    emb_neg_te = extract_esm_embeddings_batch(esm_model, alphabet, neg_te_seqs, batch_size=32)

    df_neg_tr = pd.DataFrame(emb_neg_tr, columns=feat_cols)
    df_neg_tr.insert(0, "sequence", neg_tr_seqs)
    df_neg_tr.insert(1, "label", 0)

    df_neg_te = pd.DataFrame(emb_neg_te, columns=feat_cols)
    df_neg_te.insert(0, "sequence", neg_te_seqs)
    df_neg_te.insert(1, "label", 0)

    # Combine with original positives
    final_tr = pd.concat([pos_tr[["sequence", "label"] + feat_cols], df_neg_tr], ignore_index=True)
    final_te = pd.concat([pos_te[["sequence", "label"] + feat_cols], df_neg_te], ignore_index=True)

    final_tr.to_csv(tr_cache, index=False)
    final_te.to_csv(te_cache, index=False)

    return final_tr, final_te


def plot_3x3_heatmap(matrix_df: pd.DataFrame, dataset: str, model_name: str, out_path: Path):
    """Generate and save publication-quality 3x3 heatmap."""
    schemes = ["Scheme A\n(Original)", "Scheme B\n(Shuffled)", "Scheme C\n(SwissProt)"]
    mat_values = matrix_df.values

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat_values, cmap="Blues", vmin=0, vmax=1.0)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(schemes, fontsize=10)
    ax.set_yticklabels(schemes, fontsize=10)
    ax.set_xlabel("Test Negative Scheme", fontsize=11, fontweight="bold")
    ax.set_ylabel("Train Negative Scheme", fontsize=11, fontweight="bold")
    ax.set_title(f"Negative-Set Cross-Evaluation (MCC)\nDataset: {dataset} | Model: {model_name}", fontsize=12, fontweight="bold")

    # Annotate values
    for i in range(3):
        for j in range(3):
            val = mat_values[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.colorbar(im, ax=ax, label="MCC")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved heatmap: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 7: Negative-Set Cross-Evaluation")
    parser.add_argument("--dataset", default="quorum_sensing", choices=ALL_DATASETS)
    parser.add_argument("--model", default="random_forest", choices=AVAILABLE_MODELS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    print("=" * 70)
    print("START: Phase 7 Negative-Set Experiment (PRD Gate SC-5)")
    print(f"Dataset: {args.dataset} | Model: {args.model} | Seed: {args.seed}")
    print("=" * 70)

    # Load original Scheme A embeddings
    orig_tr_path = EMBEDDINGS_DIR / args.dataset / "train.csv"
    orig_te_path = EMBEDDINGS_DIR / args.dataset / "test.csv"
    if not orig_tr_path.exists() or not orig_te_path.exists():
        print(f"Embeddings missing for {args.dataset}. Run generate_embeddings.py first.")
        sys.exit(1)

    orig_tr = format_embedding_df(pd.read_csv(orig_tr_path))
    orig_te = format_embedding_df(pd.read_csv(orig_te_path))

    esm_model, alphabet = load_esm_model()

    # Prepare datasets for all three schemes
    schemes = ["A", "B", "C"]
    scheme_dfs = {}
    for sc in schemes:
        print(f"\nLoading/Preparing negative scheme {sc}...")
        tr_df, te_df = get_scheme_embeddings(args.dataset, sc, orig_tr, orig_te, esm_model, alphabet, seed=args.seed)
        scheme_dfs[sc] = (tr_df, te_df)
        print(f"  Scheme {sc}: train={len(tr_df)}, test={len(te_df)}")

    # 3x3 evaluation matrix
    print("\nRunning 3x3 Cross-Evaluation...")
    matrix = np.zeros((3, 3))
    detailed_results = []

    for i, tr_sc in enumerate(schemes):
        train_df, _ = scheme_dfs[tr_sc]
        for j, te_sc in enumerate(schemes):
            _, test_df = scheme_dfs[te_sc]
            y_true = test_df["label"].values.astype(int)

            y_pred, y_prob = train_and_predict(train_df, test_df, model_name=args.model, seed=args.seed)
            metrics = compute_metrics(y_true, y_pred, y_prob)
            ci = bootstrap_ci(y_true, y_pred, y_prob, n_resamples=1000, seed=args.seed, metric="mcc")

            mcc = metrics["mcc"]
            matrix[i, j] = mcc
            print(f"  Train [{tr_sc}] -> Test [{te_sc}]: MCC={mcc:.4f} [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}] | ROC-AUC={metrics['roc_auc']:.4f}")

            detailed_results.append({
                "dataset": args.dataset,
                "model": args.model,
                "train_scheme": tr_sc,
                "test_scheme": te_sc,
                "mcc": mcc,
                "accuracy": metrics["accuracy"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
                "roc_auc": metrics["roc_auc"],
                "mcc_ci_lower": ci["ci_lower"],
                "mcc_ci_upper": ci["ci_upper"],
                "timestamp": datetime.datetime.now().isoformat(),
            })

    # Save matrix CSV
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    matrix_df = pd.DataFrame(matrix, index=[f"Train_{s}" for s in schemes], columns=[f"Test_{s}" for s in schemes])
    matrix_csv = TABLES_DIR / f"negative_matrix_{args.dataset}_{args.model}.csv"
    matrix_df.to_csv(matrix_csv)
    print(f"\nSaved 3x3 matrix: {matrix_csv}")

    # Detailed results CSV
    det_df = pd.DataFrame(detailed_results)
    det_csv = TABLES_DIR / f"negative_results_{args.dataset}_{args.model}.csv"
    det_df.to_csv(det_csv, index=False)

    # Plot Heatmap
    heatmap_png = FIGURES_DIR / f"negative_matrix_{args.dataset}_{args.model}.png"
    plot_3x3_heatmap(matrix_df, args.dataset, args.model, heatmap_png)

    print("\n=== 3x3 Cross-Scheme MCC Matrix ===")
    print(matrix_df.to_string())

    # H4 Analysis: Diagonal vs Off-Diagonal
    diag_mean = np.mean([matrix[0, 0], matrix[1, 1], matrix[2, 2]])
    off_diag = [matrix[i, j] for i in range(3) for j in range(3) if i != j]
    off_diag_mean = np.mean(off_diag)
    delta = diag_mean - off_diag_mean
    print(f"\n--- Hypothesis H4 Assessment ---")
    print(f"Within-scheme (matched negatives) Mean MCC:     {diag_mean:.4f}")
    print(f"Cross-scheme (unmatched negatives) Mean MCC:    {off_diag_mean:.4f}")
    print(f"Generalization Drop (Bias magnitude):          {delta:+.4f}")
    if delta > 0.05:
        print("  -> HYPOTHESIS H4 CONFIRMED: Negative set construction introduces material evaluation bias.")
    else:
        print("  -> Modest bias observed across tested negative regimes.")

    print("\n" + "=" * 70)
    print("DONE: Phase 7 Negative-Set Experiment")
    print("=" * 70)


if __name__ == "__main__":
    main()
