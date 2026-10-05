# Data Provenance Log

This document records data sources, dates, versions, and checksums for UniDL4BioPep re-evaluation.

## Standard Datasets
- Source: GitHub `dzjxzyd/UniDL4BioPep`
- Reference Paper: Du, Ding, Xu & Li (2023), *Briefings in Bioinformatics*, 24(3), bbad135

| Dataset | Split | Expected Positives | Expected Negatives |
|---|---|---|---|
| Antimicrobial | Train | 3876 | 9552 |
| Antimicrobial | Test | 2584 | 6369 |
| ACE-inhibitory | Train | 913 | 913 |
| ACE-inhibitory | Test | 386 | 386 |
| Anti-MRSA | Train | 118 | 678 |
| Anti-MRSA | Test | 30 | 169 |
| Quorum-sensing | Train | 200 | 200 |
| Quorum-sensing | Test | 20 | 20 |
| Bitter (Reserve) | Train | 256 | 256 |
| Bitter (Reserve) | Test | 64 | 64 |

## ESM-2 Embedding Model
- Model: `esm2_t6_8M_UR50D`
- Embedding Dimension: 320
- Extraction layer: Layer 6 mean pooling (excluding BOS/EOS/padding)
