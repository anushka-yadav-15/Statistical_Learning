"""
ESM-2 Embedding generation and loader module.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import torch
import requests
from typing import Tuple, Optional

from src.config import (
    ESM_MODEL_NAME,
    ESM_EMBEDDING_DIM,
    ESM_REPRESENTATION_LAYER,
    EMBEDDINGS_DIR,
    RAW_DATA_DIR,
)
from src.data_loader import DATASET_URLS, load_dataset_file, is_valid_sequence

# Direct pre-computed embedding URLs from author GitHub repository dzjxzyd/UniDL4BioPep
EMBEDDING_URLS = {
    "antimicrobial": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/5.%20Antimicrobial%20activity/AMP_train.csv",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/5.%20Antimicrobial%20activity/AMP_test.csv",
    },
    "ace_inhibitory": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/1.%20ACE%20inhibitory%20activity/AHT_train_esm2_t6_8M_UR50D_unified_320_dimension.csv",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/1.%20ACE%20inhibitory%20activity/AHT_test_esm2_t6_8M_UR50D_unified_320_dimension.csv",
    },
    "anti_mrsa": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/9.%20Anti-MRSA%20strains%20activity/SCMRSA_train_esm2_t6_8M_UR50D_unified_320_dimension.csv",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/9.%20Anti-MRSA%20strains%20activity/SCMRSA_test_esm2_t6_8M_UR50D_unified_320_dimension.csv",
    },
    "quorum_sensing": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/7.%20Quorum%20sensing%20activity/QS_train_esm2_t6_8M_UR50D_unified_320_dimension.csv",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/7.%20Quorum%20sensing%20activity/QS_test_esm2_t6_8M_UR50D_unified_320_dimension.csv",
    },
    "bitter": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/3.%20Bitter/bitter_train_esm2_t6_8M_UR50D_unified_320_dimension.csv",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/3.%20Bitter/bitter_test_esm2_t6_8M_UR50D_unified_320_dimension.csv",
    }
}


def load_esm_model():
    """Load fair-esm model esm2_t6_8M_UR50D and alphabet."""
    import esm
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    return model, alphabet


def extract_esm_embedding(model, alphabet, sequence: str) -> np.ndarray:
    """
    Extract 320-dim embedding vector for a single peptide sequence.
    Mean-pools layer 6 outputs across real residue positions (excluding BOS/EOS/padding).
    """
    batch_converter = alphabet.get_batch_converter()
    data = [("seq", sequence)]
    _, _, batch_tokens = batch_converter(data)

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[ESM_REPRESENTATION_LAYER], return_contacts=False)
    
    token_representations = results["representations"][ESM_REPRESENTATION_LAYER]
    
    # Exclude BOS (index 0) and EOS (last non-pad index)
    seq_len = len(sequence)
    # Token 0 is BOS, tokens 1..seq_len are residues, token seq_len+1 is EOS
    residue_representations = token_representations[0, 1:seq_len + 1]
    
    mean_embedding = residue_representations.mean(dim=0).cpu().numpy()
    return mean_embedding


def extract_esm_embeddings_batch(model, alphabet, sequences: list, batch_size: int = 32) -> np.ndarray:
    """
    Extract 320-dim embeddings for a list of sequences in batches for maximum speed.
    """
    batch_converter = alphabet.get_batch_converter()
    all_embs = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i:i + batch_size]
        data = [(f"seq_{j}", s) for j, s in enumerate(batch_seqs)]
        _, _, batch_tokens = batch_converter(data)
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[ESM_REPRESENTATION_LAYER], return_contacts=False)
        token_reps = results["representations"][ESM_REPRESENTATION_LAYER]
        for j, seq in enumerate(batch_seqs):
            seq_len = len(seq)
            residue_reps = token_reps[j, 1:seq_len + 1]
            mean_emb = residue_reps.mean(dim=0).cpu().numpy()
            all_embs.append(mean_emb)
    return np.array(all_embs)


def format_embedding_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure dataframe has columns: sequence, label, esm0..esm319.
    Handles CSVs that already have correct names (no-op) or need renaming.
    """
    cols = list(df.columns)

    # Already correct format
    if "sequence" in cols and "label" in cols and "esm0" in cols:
        return df

    # If 'sequence' and 'label' are missing entirely (pure embedding CSV), re-add from index
    if "sequence" not in cols and "label" not in cols:
        # Drop row-index col if present
        if cols[0] == "Unnamed: 0" or str(cols[0]).isdigit() is False:
            df = df.drop(columns=[cols[0]])
        feat_cols = [f"esm{i}" for i in range(df.shape[1])]
        df.columns = feat_cols
        return df

    # sequence+label present but feat cols need renaming
    feat_cols = [c for c in df.columns if c not in ["sequence", "label"]]
    if len(feat_cols) == ESM_EMBEDDING_DIM:
        rename_map = {old: f"esm{i}" for i, old in enumerate(feat_cols)}
        df = df.rename(columns=rename_map)
    return df


def get_or_generate_embeddings(dataset_name: str, split: str) -> pd.DataFrame:
    """
    Load cached embeddings if available, download precomputed CSV, or compute using ESM-2.
    Returns DataFrame with columns: sequence, label, esm0..esm319.
    """
    out_dir = EMBEDDINGS_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{split}.csv"

    if out_file.exists():
        df = pd.read_csv(out_file)
        return format_embedding_df(df)

    # Try downloading pre-computed embeddings from authors
    urls = EMBEDDING_URLS.get(dataset_name, {})
    url = urls.get(split)
    if url:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                with open(out_file, "wb") as f:
                    f.write(resp.content)
                df = pd.read_csv(out_file)
                df = format_embedding_df(df)
                df.to_csv(out_file, index=False)
                return df
        except Exception as e:
            print(f"Pre-computed download failed for {dataset_name} {split}: {e}. Generating via fair-esm...")

    # Otherwise generate via fair-esm
    raw_file = RAW_DATA_DIR / dataset_name / f"{split}.xlsx"
    df_raw = load_dataset_file(raw_file)
    
    model, alphabet = load_esm_model()
    embeddings = []
    
    for seq in df_raw["sequence"]:
        if is_valid_sequence(seq):
            vec = extract_esm_embedding(model, alphabet, seq)
        else:
            # Fallback zero vector for invalid amino acids
            vec = np.zeros(ESM_EMBEDDING_DIM)
        embeddings.append(vec)
        
    emb_array = np.vstack(embeddings)
    feat_cols = [f"esm{i}" for i in range(ESM_EMBEDDING_DIM)]
    emb_df = pd.DataFrame(emb_array, columns=feat_cols)
    
    df_out = pd.concat([df_raw[["sequence", "label"]].reset_index(drop=True), emb_df], axis=1)
    df_out.to_csv(out_file, index=False)
    return df_out
