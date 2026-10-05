"""
Data loading and normalization module.
"""

from pathlib import Path
import pandas as pd
from typing import Tuple, Dict
from src.config import STANDARD_AMINO_ACIDS, RAW_DATA_DIR

DATASET_URLS = {
    "antimicrobial": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/5.%20Antimicrobial%20activity/AMP_train.xlsx",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/5.%20Antimicrobial%20activity/AMP_test.xlsx",
    },
    "ace_inhibitory": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/1.%20ACE%20inhibitory%20activity/AHT_train.xlsx",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/1.%20ACE%20inhibitory%20activity/AHT_test.xlsx",
    },
    "anti_mrsa": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/9.%20Anti-MRSA%20strains%20activity/SCMRSA_train.xlsx",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/9.%20Anti-MRSA%20strains%20activity/SCMRSA_test.xlsx",
    },
    "quorum_sensing": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/7.%20Quorum%20sensing%20activity/QS_train.xlsx",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/7.%20Quorum%20sensing%20activity/QS_test.xlsx",
    },
    "bitter": {
        "train": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/3.%20Bitter/bitter_train.xlsx",
        "test": "https://raw.githubusercontent.com/dzjxzyd/UniDL4BioPep/main/3.%20Bitter/bitter_test.xlsx",
    }
}


def normalize_sequence(seq: str) -> str:
    """Uppercase and strip whitespace from peptide sequence."""
    if not isinstance(seq, str):
        return ""
    return seq.strip().upper()


def is_valid_sequence(seq: str) -> bool:
    """Check if sequence contains only standard amino acids."""
    if not seq:
        return False
    return set(seq).issubset(STANDARD_AMINO_ACIDS)


def load_dataset_file(filepath_or_url: str) -> pd.DataFrame:
    """
    Load sequence and label data from xlsx or csv file.
    Normalizes column names to ['sequence', 'label'].
    """
    if str(filepath_or_url).endswith('.csv'):
        df = pd.read_csv(filepath_or_url)
    else:
        df = pd.read_excel(filepath_or_url)
        
    # Expect 2 columns: sequence and label
    df = df.iloc[:, :2]
    df.columns = ["sequence", "label"]
    
    # Normalize sequence and label
    df["sequence"] = df["sequence"].apply(normalize_sequence)
    df["label"] = pd.to_numeric(df["label"], errors='coerce').astype(int)
    
    return df
