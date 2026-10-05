# UniDL4BioPep Re-evaluation — AI Coding Agent PRD
## Antigravity / Gemini Low-Context Implementation Version

**Project:** Quantifying Optimism in Peptide Bioactivity Prediction  
**Research focus:** Homology-aware and negative-set-aware re-evaluation of UniDL4BioPep  
**Primary paper:** Du, Ding, Xu & Li (2023), *Briefings in Bioinformatics*, 24(3), bbad135  
**Team:** Nancy · Anushka · Manjeet Kumar  
**Status:** Implementation specification  
**Important:** This document is an implementation guide. The original academic PRD remains the source of research context.

---

# 0. IMPORTANT INSTRUCTIONS FOR THE AI AGENT

You are implementing an existing academic research project.

## Rules

1. **Do not implement the entire project at once.**
2. Work only on the current phase requested by the user.
3. Before changing code, inspect the existing repository and reuse existing code where possible.
4. Do not create unnecessary files, frameworks, services, APIs, Docker containers, or UI.
5. Do not download large models or datasets unless the current phase explicitly requires them.
6. Do not run expensive experiments automatically.
7. Do not train all models or all experimental combinations unless explicitly requested.
8. Do not silently change the research methodology.
9. Do not invent missing dataset values, paper results, architecture details, licenses, or experimental results.
10. If something is unknown, mark it `TODO` or `[TO VERIFY]`.
11. Keep the implementation CPU-friendly except for the one-time ESM-2 embedding generation step.
12. Prefer small, testable Python modules over one large script.
13. Every phase must be runnable and testable independently.
14. Before proceeding to a new phase, verify that the previous phase works.
15. Never claim an experiment succeeded unless it was actually executed and its output was checked.

## Resource constraint

This project is being developed with limited compute and an AI coding agent using a low-context/low-thinking model.

Therefore:

- optimize for simplicity;
- avoid unnecessary agent reasoning;
- avoid repeated repository-wide rewrites;
- avoid expensive commands;
- cache all expensive outputs;
- use small smoke tests before full experiments.

---

# 1. RESEARCH OBJECTIVE

The project re-evaluates UniDL4BioPep under stricter evaluation protocols.

The central research question is:

> How much of UniDL4BioPep's reported performance survives when evaluation is corrected for:
> (a) homology leakage between training and test partitions, and
> (b) negative-set construction bias?

The project is a **controlled re-evaluation**.

The primary model/data/metric baseline should be reproduced first. After that, the evaluation protocol is changed.

The project does **not** aim to invent a new neural architecture.

---

# 2. FINAL RESEARCH PIPELINE

The final pipeline is:

```text
Public UniDL4BioPep datasets
        ↓
Data validation
        ↓
ESM-2 embeddings
        ↓
Baseline reproduction
        ↓
Sequence redundancy analysis
        ↓
Homology-aware splits
        ↓
Model evaluation
        ↓
Negative-set experiments
        ↓
Statistical analysis
        ↓
Corrected leaderboard
        ↓
Figures + report + reproducibility package
```

Do not implement later stages before earlier stages are validated.

---

# 3. DATASETS

Initially use only these four datasets:

| Dataset | Train | Test | Published MCC |
|---|---:|---:|---:|
| Antimicrobial | 3876 pos / 9552 neg | 2584 pos / 6369 neg | 0.908 |
| ACE-inhibitory | 913 pos / 913 neg | 386 pos / 386 neg | 0.703 |
| Anti-MRSA | 118 pos / 678 neg | 30 pos / 169 neg | 0.960 |
| Quorum-sensing | 200 pos / 200 neg | 20 pos / 20 neg | 0.905 |

Reserve dataset:

```text
Bitter
Train: 256 pos / 256 neg
Test: 64 pos / 64 neg
Published MCC: 0.875
```

Do not add the other datasets unless the user explicitly requests expansion.

---

# 4. DATA SOURCES

Primary dataset source:

```text
github.com/dzjxzyd/UniDL4BioPep
```

Embedding model:

```text
ESM-2
esm2_t6_8M_UR50D
```

Python package:

```text
fair-esm
```

Negative-set source, for the later experiment:

```text
UniProt / SwissProt
```

Record source version/date/checksum in:

```text
data/PROVENANCE.md
```

Do not commit raw data if licensing does not permit redistribution.

---

# 5. REPOSITORY STRUCTURE

Use this structure unless the existing repository already has an equivalent structure:

```text
project/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── embeddings/
│   ├── splits/
│   └── PROVENANCE.md
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── validation.py
│   ├── embeddings.py
│   ├── identity.py
│   ├── redundancy.py
│   ├── splitting.py
│   ├── features.py
│   ├── models.py
│   ├── metrics.py
│   ├── negative_sets.py
│   └── statistics.py
│
├── scripts/
│   ├── validate_data.py
│   ├── generate_embeddings.py
│   ├── analyze_redundancy.py
│   ├── generate_splits.py
│   ├── train_baseline.py
│   └── run_experiment.py
│
├── tests/
│   ├── test_data.py
│   ├── test_identity.py
│   ├── test_splitting.py
│   └── test_metrics.py
│
├── notebooks/
│
└── results/
    ├── tables/
    ├── figures/
    └── logs/
```

If the repository already contains working modules, do not rebuild them unnecessarily.

---

# 6. PHASE 0 — PROJECT SETUP

## Goal

Create a clean, minimal project structure.

## Tasks

- inspect repository;
- identify existing files;
- create missing directories;
- create/update `requirements.txt`;
- create `.gitignore`;
- create minimal README;
- create configuration module;
- do not download datasets;
- do not download ESM-2;
- do not train models.

## Done when

```text
python -m pytest
```

runs successfully, even if there are initially only basic tests.

---

# 7. PHASE 1 — DATA INGESTION AND VALIDATION

Implement only:

- dataset loading;
- sequence normalization;
- label normalization;
- row-count validation;
- duplicate detection;
- train/test overlap detection;
- amino-acid character validation.

Expected standard amino acids:

```text
ACDEFGHIKLMNPQRSTVWY
```

For every dataset report:

```text
dataset name
train rows
test rows
positive count
negative count
duplicate count
train/test overlap count
invalid sequence count
```

No model training in this phase.

## Validation requirement

The expected counts must come from the dataset table above.

If actual data differs:

```text
DO NOT silently modify the data.
DO NOT force it to match.
REPORT THE DISCREPANCY.
```

---

# 8. PHASE 2 — ESM-2 EMBEDDINGS

Implement ESM-2 embedding generation only after Phase 1 passes.

Model:

```text
esm2_t6_8M_UR50D
```

Expected embedding dimension:

```text
320
```

For each peptide:

1. tokenize sequence;
2. run ESM-2;
3. use representation layer 6;
4. mean-pool only real amino-acid residue positions;
5. exclude BOS/EOS;
6. exclude padding;
7. save one 320-dimensional vector per peptide.

Output should contain:

```text
sequence
label
esm0 ... esm319
```

Cache embeddings to:

```text
data/embeddings/
```

## Critical requirement

If embeddings already exist and are valid, **reuse them**.

Do not regenerate them unnecessarily.

---

# 9. PHASE 3 — BASELINE REPRODUCTION

This is a mandatory gate.

Before implementing the large experimental matrix, reproduce the published baseline as closely as the available public implementation permits.

Primary metrics:

```text
Accuracy
Balanced Accuracy
Sensitivity
Specificity
MCC
ROC-AUC
```

MCC is the primary metric.

Target:

```text
Within 0.02 absolute MCC of the published value
on at least 3 of the 4 datasets.
```

If reproduction fails:

1. inspect data;
2. inspect preprocessing;
3. inspect embedding procedure;
4. inspect train/test split;
5. inspect model implementation;
6. document the discrepancy.

Do not hide or overwrite the failed result.

**Do not proceed to the full experiment matrix until baseline reproduction is understood.**

---

# 10. PHASE 4 — REDUNDANCY ANALYSIS

For every test peptide, calculate its maximum sequence identity against training peptides.

Required output:

```text
test sequence
maximum train identity
nearest training sequence
```

Report the proportion of test peptides above:

```text
40%
50%
70%
90%
```

Produce:

- identity distribution;
- histogram/density plot;
- summary table;
- nearest-neighbour statistics.

The main question is:

> How similar are test sequences to sequences already present in training?

---

# 11. PHASE 5 — HOMOLOGY-AWARE SPLITTING

Generate cluster-preserving splits at:

```text
90%
70%
50%
40%
```

Rule:

> Similar sequences belonging to the same cluster must never be split between train and test.

Requirements:

- preserve class balance as closely as possible;
- save split indices;
- use fixed random seeds;
- make splits reproducible;
- report class-balance changes.

For the small quorum-sensing and anti-MRSA datasets, do not blindly create unstable single splits.

If there are too few clusters, use repeated cluster-level evaluation or clearly report instability.

---

# 12. PHASE 6 — MODEL PANEL

Only implement this phase after the split pipeline works.

Models:

```text
1. UniDL4BioPep CNN baseline
2. Logistic Regression — L1
3. Logistic Regression — L2
4. Logistic Regression — Elastic Net
5. Linear SVM
6. RBF SVM
7. Random Forest
8. XGBoost
9. Majority-class baseline
```

Important:

The extra classical models are **comparators**, not replacements for the UniDL4BioPep reproduction.

Hyperparameter selection must happen inside the training partition only.

Never tune using the test set.

---

# 13. PHASE 7 — NEGATIVE-SET EXPERIMENT

Implement three negative-set schemes:

### Scheme A
Original published negatives.

### Scheme B
Length- and amino-acid-composition-matched shuffled peptides.

### Scheme C
Random SwissProt fragments matched to positive-sequence lengths.

Then evaluate cross-scheme:

```text
train A → test A
train A → test B
train A → test C

train B → test A
train B → test B
train B → test C

train C → test A
train C → test B
train C → test C
```

This produces the required:

```text
3 × 3 matrix
```

Do not download SwissProt or generate thousands of negatives during an ordinary code test.

Create a small mock dataset for unit testing first.

---

# 14. PHASE 8 — METRICS

For every experiment calculate:

```text
Accuracy
Balanced Accuracy
Sensitivity
Specificity
MCC
ROC-AUC
PR-AUC
```

Primary metric:

```text
MCC
```

PR-AUC should be emphasized for strongly imbalanced datasets.

Never interpret accuracy alone.

All metrics must be generated by reusable functions.

---

# 15. PHASE 9 — STATISTICS

Only run this phase after experimental outputs exist.

Required:

### Bootstrap

At least:

```text
1000 resamples
95% confidence intervals
```

### Wilcoxon

Use paired Wilcoxon signed-rank tests for appropriate paired comparisons.

### McNemar

Use only when comparing paired predictions on the same test samples.

### Multiple comparisons

Use:

```text
Holm-Bonferroni
```

for confirmatory multiple testing.

Clearly label exploratory analyses.

Do not generate statistical claims from placeholder or mock data.

---

# 16. FINAL EXPERIMENT MATRIX

The full experiment should ultimately cover:

```text
Datasets:
4

Split regimes:
Random
90%
70%
50%
40%

Negative schemes:
Original
Shuffled
SwissProt fragments

Models:
CNN
Logistic Regression variants
Linear SVM
RBF SVM
Random Forest
XGBoost
Majority baseline
```

However:

**DO NOT run this entire matrix automatically.**

The user must explicitly request the full experiment.

During development use:

```text
1 dataset
1 model
1 split
```

as the smoke test.

---

# 17. COMPUTE AND PERFORMANCE RULES

The project must work on a normal laptop except for ESM-2 embedding generation.

## Required optimizations

- cache embeddings;
- cache split indices;
- cache identity calculations where practical;
- save model outputs;
- use deterministic seeds;
- avoid recomputing completed stages;
- use vectorized NumPy/pandas operations where practical;
- avoid unnecessary multiprocessing;
- do not load the entire dataset repeatedly.

## Large experiment rule

Never start a large experiment because a script was imported or tested.

Large experiments must require an explicit command.

For example:

```bash
python scripts/run_experiment.py --dataset antimicrobial --model logistic --split random
```

A full experiment should require an explicit flag such as:

```bash
--full
```

---

# 18. TESTING STRATEGY

Every module must have lightweight tests.

Tests should use tiny synthetic data.

Do NOT use the real datasets for unit tests unless necessary.

Minimum tests:

```text
test_data.py
    sequence validation
    label parsing
    duplicate detection

test_identity.py
    identity calculation
    identical sequences
    completely different sequences

test_splitting.py
    no cluster leakage
    reproducibility
    class balance reporting

test_metrics.py
    MCC
    sensitivity
    specificity
    balanced accuracy

test_negative_sets.py
    length matching
    composition matching
```

---

# 19. COMMAND DESIGN

Use simple commands.

Examples:

```bash
python scripts/validate_data.py
python scripts/generate_embeddings.py --dataset antimicrobial
python scripts/analyze_redundancy.py --dataset antimicrobial
python scripts/generate_splits.py --dataset antimicrobial --threshold 70
python scripts/train_baseline.py --dataset antimicrobial
```

The scripts should print:

```text
START
dataset
configuration
progress
output location
elapsed time
DONE
```

Errors must be clear and actionable.

---

# 20. RESULTS ORGANIZATION

Use:

```text
results/
├── tables/
├── figures/
├── logs/
└── manifests/
```

Every result file should identify:

```text
dataset
model
split
negative scheme
random seed
timestamp
```

Create a machine-readable results manifest.

Never overwrite an important previous result without explicit instruction.

---

# 21. REPRODUCIBILITY

Use fixed random seeds.

Record:

```text
Python version
package versions
model name
dataset version
random seed
split threshold
negative-set scheme
```

Every figure/table must be traceable to code and input data.

---

# 22. RESEARCH HYPOTHESES

The implementation should support testing:

### H1
Performance under homology-aware splitting is lower than random splitting.

### H2
Performance degradation correlates with dataset redundancy.

### H3
Higher-capacity models degrade more than regularised linear models.

### H4
Negative-set construction changes measured performance materially.

### H5
Degradation is larger on smaller datasets.

Important:

These are **hypotheses, not expected results**.

The code must not be written to force confirmation.

---

# 23. SUCCESS CRITERIA

The project should eventually achieve:

```text
SC-1 Baseline reproduction:
Within 0.02 MCC of published value on ≥3/4 datasets.

SC-2 Redundancy:
Nearest-neighbour identity distribution for all datasets.

SC-3 Corrected estimates:
95% bootstrap CIs.

SC-4 Statistical rigour:
Appropriate paired tests and corrected p-values.

SC-5 Negative-set sensitivity:
Complete 3×3 cross-scheme matrix.

SC-6 Capacity comparison:
Statistical comparison of model degradation.

SC-7 Reproducibility:
One documented command can regenerate each figure.

SC-8 Delivery:
Final report + presentation + repository.
```

---

# 24. IMPLEMENTATION PRIORITY

Follow this exact order:

```text
P0  Inspect repository
 ↓
P1  Project structure
 ↓
P2  Data loader + validation
 ↓
P3  ESM-2 embeddings
 ↓
P4  Baseline reproduction  ← GATE
 ↓
P5  Redundancy analysis
 ↓
P6  Homology-aware splitting
 ↓
P7  Model panel
 ↓
P8  Negative-set experiment
 ↓
P9  Statistical analysis
 ↓
P10 Final tables + figures + report outputs
```

Never skip the gate at P4.

---

# 25. AGENT WORKFLOW

For every task, follow:

```text
1. Read the relevant section of this document.
2. Inspect existing code.
3. State what you are going to change.
4. Make the smallest necessary change.
5. Run a lightweight test.
6. Inspect the output.
7. Fix errors.
8. Report exactly what changed.
9. Report exactly what was tested.
10. Stop.
```

Do not continue into the next phase unless explicitly asked.

---

# 26. WHEN THE USER SAYS "IMPLEMENT PHASE X"

Do only that phase.

Example:

If the user says:

> Implement Phase 2.

Then:

- inspect existing repository;
- implement ESM-2 embedding generation;
- add tests;
- do not implement redundancy;
- do not implement models;
- do not run the full experiment;
- stop after reporting completion.

---

# 27. WHEN SOMETHING IS MISSING

Use this hierarchy:

```text
1. Existing repository code
2. This implementation PRD
3. Original UniDL4BioPep repository/paper
4. User clarification
```

Do not invent technical details.

If the original implementation cannot be verified, write:

```text
[TO VERIFY]
```

and continue only if the missing detail does not affect correctness.

If it affects correctness, ask the user before proceeding.

---

# 28. ACADEMIC INTEGRITY

The implementation must preserve the distinction between:

```text
published result
our reproduction
our corrected experiment
our interpretation
```

Never present a reproduced or experimental result as if it were from the original paper.

Never fabricate numbers.

Never alter results to match the published paper.

Negative results are valid research outcomes.

---

# 29. CURRENT TASK

**Default starting task: PHASE 0 ONLY.**

If this document is given to Antigravity without another instruction:

1. inspect the repository;
2. identify what already exists;
3. create only the minimal project structure/configuration needed;
4. do not download datasets;
5. do not download ESM-2;
6. do not train anything;
7. do not run expensive experiments;
8. run lightweight tests;
9. report the repository state;
10. stop.

The next phase will be explicitly requested by the user.

---

# 30. ORIGINAL ACADEMIC PRD REFERENCE

The original academic PRD contains the complete research background, literature review, detailed rationale, dataset appendix, published metrics, references, risks, roles, timeline, and final-report requirements.

This implementation document intentionally removes most narrative material from the active coding context.

**The academic PRD remains the authoritative research document.**

**This document is the authoritative implementation workflow for the AI coding agent.**
