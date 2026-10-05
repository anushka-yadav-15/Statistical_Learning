"""
Central configuration module for UniDL4BioPep re-evaluation project.
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"
MANIFESTS_DIR = RESULTS_DIR / "manifests"

# Standard Amino Acids
STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

# ESM-2 Settings
ESM_MODEL_NAME = "esm2_t6_8M_UR50D"
ESM_EMBEDDING_DIM = 320
ESM_REPRESENTATION_LAYER = 6

# Supported Datasets
PRIMARY_DATASETS = ["antimicrobial", "ace_inhibitory", "anti_mrsa", "quorum_sensing"]
RESERVE_DATASETS = ["bitter"]
ALL_DATASETS = PRIMARY_DATASETS + RESERVE_DATASETS

# Dataset Published MCC targets (from PRD Section 3)
PUBLISHED_MCC = {
    "antimicrobial": 0.908,
    "ace_inhibitory": 0.703,
    "anti_mrsa": 0.960,
    "quorum_sensing": 0.905,
    "bitter": 0.875,
}

# Reproducibility
DEFAULT_SEED = 42
