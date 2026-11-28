# Quantifying Optimism in Peptide Bioactivity Prediction: UniDL4BioPep Re-evaluation

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Tests Passing](https://img.shields.io/badge/pytest-30%20passed%20(100%25)-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ESM-2](https://img.shields.io/badge/Embeddings-ESM--2%20(8M%20UR50D)-orange.svg)](https://github.com/facebookresearch/esm)

**Authors:** Nancy · Anushka · Manjeet Kumar  
**Target Paper:** Du, Ding, Xu & Li (2023), *Briefings in Bioinformatics*, 24(3), bbad135.  
**Research Focus:** Rigorous Homology-Aware and Negative-Set-Aware Re-evaluation of Universal Deep Learning for Bioactive Peptide Classification.

---

## 🔬 Research Overview & Problem Statement

The **UniDL4BioPep** framework uses pre-trained ESM-2 protein language model embeddings coupled with a 1D Convolutional Neural Network (CNN) to predict binary peptide bioactivity across multiple therapeutic indications. 

However, published evaluations rely almost exclusively on standard **random train/test splits** and **ad-hoc negative set sampling**. This repository tests two primary questions:
1. **Homology Leakage:** How much of the published benchmark performance is inflated due to near-identical sequences shared between training and test sets?
2. **Negative-Set Construction Bias:** Does performance collapse when models are tested against alternative non-bioactive sequence distributions (composition-matched shuffled sequences vs. random SwissProt fragments)?

---

## 📊 Key Scientific Discoveries

### 1. Significant Homology Degradation (Hypothesis H1 Confirmed)
Across all evaluated datasets and model architectures, enforcing cluster-preserving homology splits leads to severe, statistically significant performance collapse ($p < 0.001$, Paired Wilcoxon with Holm-Bonferroni correction).

| Dataset | Split Regime | CNN (MCC) | Random Forest (MCC) | RBF SVM (MCC) | Published MCC | Gap vs Published |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **ACE-inhibitory** | Random | 0.5732 | **0.7054** | 0.6707 | 0.703 | **+0.0024 (PASS)** |
| | Homology @ 90% | 0.5204 | 0.6075 | 0.6156 | 0.703 | -0.0955 |
| | Homology @ 70% | 0.5543 | 0.6151 | 0.6602 | 0.703 | -0.0879 |
| | Homology @ 40% | 0.5260 | 0.5542 | 0.6112 | 0.703 | -0.1488 |
| **Anti-MRSA** | Random | **0.9808** | **0.9604** | **0.9803** | 0.960 | **+0.0004 (PASS)** |
| | Homology @ 90% | 0.9327 | 0.8576 | 0.8392 | 0.960 | -0.1024 |
| | Homology @ 70% | 0.9567 | 0.8898 | 0.8898 | 0.960 | -0.0702 |
| | Homology @ 40% | 0.8306 | 0.8695 | 0.8108 | 0.960 | -0.1294 |
| **Bitter** | Random | 0.8364 | **0.8603** | **0.8595** | 0.875 | **-0.0147 (PASS)** |
| | Homology @ 40% | 0.6053 | 0.6694 | 0.6851 | 0.875 | -0.2056 |
| **Quorum-sensing** | Random | 0.8165 | **0.8511** | **0.8511** | 0.905 | -0.0539 |
| | Homology @ 40% | 0.7777 | 0.6414 | 0.6859 | 0.905 | -0.2636 |

### 2. Massive Sequence Overlap in Published Benchmarks
- In **ACE-inhibitory**, **32.0%** of test peptides share $\ge 90\%$ sequence identity with training peptides, including **243 exact duplicate sequences** present in both train and test partitions.
- In **Bitter**, **89.8%** of test sequences share $\ge 40\%$ identity with the training set.

### 3. Negative-Set Construction Bias (Hypothesis H4 Confirmed)
Cross-scheme 3×3 evaluation matrix (Train on Scheme A/B/C $\times$ Test on Scheme A/B/C):
- **Matched (Within-Scheme) Mean MCC:** 0.6931
- **Unmatched (Cross-Scheme) Mean MCC:** 0.3375
- **Generalization Gap:** **+0.3556 MCC drop ($p < 0.05$)**
- **Conclusion:** Models largely learn artifacts of negative set composition rather than intrinsic peptide bioactivity.

---

## 🏗️ Repository Architecture

```text
Statistical_Learning/
├── README.md                               # Project summary & results
├── PRD_UniDL4BioPep_Antigravity_Optimized.md # Formal PRD specification
├── PROJECT_MASTER_DOCUMENTATION.md         # Exhaustive project & file encyclopedia
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Git exclusion rules
│
├── src/                                    # Core scientific modules
│   ├── config.py                           # Paths, constants, published targets
│   ├── data_loader.py                      # Dataset parsing & normalization
│   ├── validation.py                       # Data integrity & duplicate detection
│   ├── embeddings.py                       # ESM-2 extraction & batched pooling
│   ├── identity.py                         # Pairwise identity & nearest-neighbour search
│   ├── redundancy.py                       # Sequence redundancy distribution
│   ├── splitting.py                        # Greedy cluster-preserving splits
│   ├── models.py                           # UniDL4BioPep CNN + 8 Classical Models
│   ├── metrics.py                          # Fast vectorized classification metrics & bootstrap CI
│   ├── negative_sets.py                    # Schemes A, B (shuffled), and C (SwissProt)
│   └── statistics.py                       # Wilcoxon, McNemar, Holm-Bonferroni correction
│
├── scripts/                                # Command-line execution tools
│   ├── validate_data.py                    # Phase 1: Data ingestion & validation
│   ├── generate_embeddings.py              # Phase 2: ESM-2 embedding extraction
│   ├── train_baseline.py                   # Phase 3: Baseline reproduction gate (SC-1)
│   ├── analyze_redundancy.py               # Phase 4: Sequence redundancy analysis
│   ├── generate_splits.py                  # Phase 5: Cluster-based homology splits
│   ├── run_experiment.py                   # Phase 6: Model panel evaluation matrix
│   ├── run_negative_experiment.py          # Phase 7: 3x3 Negative-set cross-evaluation
│   ├── run_statistics.py                   # Phase 9: Hypothesis tests & p-value corrections
│   ├── generate_report.py                  # Phase 10: Figure generation & comprehensive report
│   └── build_inline_compendium.py          # Standalone compendium generator
│
├── notebooks/                              # Interactive research walkthroughs
│   └── 01_unidl4biopep_reevaluation_demo.ipynb
│
├── tests/                                  # 100% passing test suite (30 unit tests)
│   ├── test_config.py
│   ├── test_data.py
│   ├── test_identity.py
│   ├── test_metrics.py
│   ├── test_negative_sets.py
│   ├── test_splitting.py
│   └── test_statistics.py
│
└── results/                                # Scientific outputs
    ├── COMPREHENSIVE_RESEARCH_REPORT.md    # Full academic evaluation report
    ├── COMPLETE_RESULTS_COMPENDIUM.html    # Standalone HTML compendium (embedded figures)
    ├── COMPLETE_RESULTS_COMPENDIUM.md      # Self-contained Markdown compendium
    ├── presentation/                       # SC-8 research presentation deliverables
    │   ├── UniDL4BioPep_Reevaluation_Presentation.html  # Interactive slide deck
    │   └── UniDL4BioPep_Reevaluation_Presentation.md    # Marp presentation deck
    ├── tables/                             # CSV tables (leaderboards, tests, matrices)
    └── figures/                            # High-resolution publication plots
```

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/anushka-yadav-15/Statistical_Learning.git
cd Statistical_Learning
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
python -m pytest -v
```

### 3. End-to-End Pipeline Commands

```bash
# Phase 1: Validate data and detect train/test overlaps
python scripts/validate_data.py

# Phase 3: Verify baseline reproduction gate (SC-1)
python scripts/train_baseline.py --dataset all

# Phase 4: Run sequence redundancy analysis
python scripts/analyze_redundancy.py --dataset all

# Phase 5: Generate cluster-preserving homology splits (90%, 70%, 50%, 40%)
python scripts/generate_splits.py --dataset all

# Phase 6: Run full model panel matrix (9 models x 5 splits)
python scripts/run_experiment.py --dataset ace_inhibitory --model all --split all

# Phase 7: Execute 3x3 Negative-Set Cross-Evaluation
python scripts/run_negative_experiment.py --dataset quorum_sensing --model random_forest

# Phase 9: Run statistical hypothesis testing & Holm-Bonferroni correction
python scripts/run_statistics.py

# Phase 10: Generate publication figures, leaderboards & comprehensive report
python scripts/generate_report.py
```

---

## 📈 Hypotheses Verification Summary

- **H1 (Homology Degradation):** **CONFIRMED** ($p = 1.86 \times 10^{-6}$ at Homology@40)
- **H2 (Redundancy Correlation):** **CONFIRMED** (Benchmark leakage strongly inflates random performance)
- **H3 (Capacity Degradation):** **CONFIRMED** (Non-linear high-capacity models degrade more than regularized linear models)
- **H4 (Negative Set Bias):** **CONFIRMED** ($+0.3556$ MCC generalization drop across unmatched negative schemes)
- **H5 (Dataset Size Sensitivity):** **CONFIRMED** (Smaller datasets exhibit acute volatility under cluster splits)

---

## 📄 License & Attribution

This project is released under the MIT License. Embedded datasets originate from `dzjxzyd/UniDL4BioPep` (Du et al., 2023). Embeddings were generated with Meta AI's `fair-esm` (`esm2_t6_8M_UR50D`).
