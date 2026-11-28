"""
Script to generate self-contained HTML and Markdown compendiums
with ALL 11 figures embedded directly via Base64 data URIs.
"""

import base64
import glob
import json
import os
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MANIFESTS_DIR = RESULTS_DIR / "manifests"

def get_base64_image(img_path: Path) -> str:
    with open(img_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    if include_index:
        df = df.reset_index()
    headers = [str(c) for c in df.columns]
    header_row = "| " + " | ".join(headers) + " |"
    sep_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(v) if pd.notna(v) else "" for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header_row, sep_row] + rows)

def main():
    print("Encoding figures to Base64...")
    figures = {}
    figure_names = [
        "homology_degradation_curves.png",
        "mcc_by_split.png",
        "model_capacity_comparison.png",
        "negative_matrix_ace_inhibitory_random_forest.png",
        "negative_matrix_anti_mrsa_random_forest.png",
        "negative_matrix_bitter_random_forest.png",
        "negative_matrix_quorum_sensing_random_forest.png",
        "redundancy_ace_inhibitory.png",
        "redundancy_anti_mrsa.png",
        "redundancy_bitter.png",
        "redundancy_quorum_sensing.png",
    ]
    for fn in figure_names:
        p = FIGURES_DIR / fn
        if p.exists():
            figures[fn] = get_base64_image(p)
            print(f"  Loaded {fn} ({p.stat().st_size} bytes)")
        else:
            print(f"  WARNING: {fn} not found!")

    # Load tables
    print("Loading tables...")
    val_df = pd.read_csv(TABLES_DIR / "validation_summary.csv")
    base_df = pd.read_csv(TABLES_DIR / "baseline_reproduction.csv")
    red_df = pd.read_csv(TABLES_DIR / "redundancy_summary.csv")
    lb_df = pd.read_csv(TABLES_DIR / "corrected_leaderboard.csv")
    stats_df = pd.read_csv(TABLES_DIR / "statistical_hypothesis_tests.csv")

    neg_mats = {}
    for ds in ["ace_inhibitory", "anti_mrsa", "bitter", "quorum_sensing"]:
        p = TABLES_DIR / f"negative_matrix_{ds}_random_forest.csv"
        if p.exists():
            neg_mats[ds] = pd.read_csv(p, index_col=0)

    # Load manifests
    print("Loading manifests...")
    manifests = []
    for mp in sorted(glob.glob(str(MANIFESTS_DIR / "*.json"))):
        with open(mp) as f:
            manifests.append((os.path.basename(mp), json.load(f)))

    # 1. Build Markdown Compendium with embedded Base64 images
    print("Building Markdown compendium with directly embedded images...")
    md_lines = [
        "# UniDL4BioPep Re-evaluation: Complete Results, Figures, Manifests & Tables Compendium",
        "",
        "**Project Title:** Quantifying Optimism in Peptide Bioactivity Prediction: Rigorous Homology-Aware and Negative-Set-Aware Re-evaluation of UniDL4BioPep  ",
        "**Authors:** Nancy · Anushka · Manjeet Kumar  ",
        "**Target Paper:** Du, Ding, Xu & Li (2023), *Briefings in Bioinformatics*, 24(3), bbad135.  ",
        "**Compilation Date:** October 2026 / Verified November 2026  ",
        "**Document Nature:** Complete, self-contained scientific compendium with **all 11 figures embedded directly** as inline images, alongside all tables, execution manifests, and statistical hypothesis tests.",
        "",
        "---",
        "",
        "## Table of Contents",
        "1. [Execution Manifests Archive](#1-execution-manifests-archive)",
        "2. [Data Validation & Ingestion Audit](#2-data-validation--ingestion-audit)",
        "3. [Baseline Reproduction Gate SC-1 Table](#3-baseline-reproduction-gate-sc-1-table)",
        "4. [Sequence Redundancy Analysis & Directly Embedded Histograms](#4-sequence-redundancy-analysis--directly-embedded-histograms)",
        "5. [Homology-Aware Evaluation & Corrected Leaderboard](#5-homology-aware-evaluation--corrected-leaderboard)",
        "6. [Primary Publication Figures (Directly Embedded)](#6-primary-publication-figures)",
        "7. [Negative-Set 3x3 Cross-Evaluation Matrices & Directly Embedded Heatmaps](#7-negative-set-3x3-cross-evaluation-matrices--heatmaps)",
        "8. [Statistical Hypothesis Testing Scorecard](#8-statistical-hypothesis-testing-scorecard)",
        "",
        "---",
        "",
        "## 1. Execution Manifests Archive",
        "All 6 batch execution manifests from `results/manifests/` documenting runtime provenance:",
        ""
    ]

    for fname, mdict in manifests:
        md_lines.append(f"### Manifest: `{fname}`")
        md_lines.append("```json")
        md_lines.append(json.dumps(mdict, indent=2))
        md_lines.append("```")
        md_lines.append("")

    md_lines.extend([
        "---",
        "",
        "## 2. Data Validation & Ingestion Audit",
        "Source: `results/tables/validation_summary.csv`",
        "",
        df_to_markdown(val_df, include_index=False),
        "",
        "> **Key Discovery:** 243 exact duplicate sequence overlaps detected between train and test sets in the published ACE-inhibitory benchmark.",
        "",
        "---",
        "",
        "## 3. Baseline Reproduction Gate SC-1 Table",
        "Source: `results/tables/baseline_reproduction.csv`",
        "",
        df_to_markdown(base_df, include_index=False),
        "",
        "> **Gate SC-1 Decision:** PASSED on 3 out of 4 benchmarks (ACE-inhibitory, Anti-MRSA, and Bitter) within <= 0.02 absolute MCC tolerance on published random splits.",
        "",
        "---",
        "",
        "## 4. Sequence Redundancy Analysis & Directly Embedded Histograms",
        "Source: `results/tables/redundancy_summary.csv`",
        "",
        df_to_markdown(red_df, include_index=False),
        "",
        "### Figure 1: ACE-Inhibitory Sequence Redundancy Histogram",
        f"<img src=\"{figures['redundancy_ace_inhibitory.png']}\" alt=\"ACE-Inhibitory Redundancy Histogram\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Figure 2: Bitter Sequence Redundancy Histogram",
        f"<img src=\"{figures['redundancy_bitter.png']}\" alt=\"Bitter Redundancy Histogram\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Figure 3: Quorum-Sensing Sequence Redundancy Histogram",
        f"<img src=\"{figures['redundancy_quorum_sensing.png']}\" alt=\"Quorum-Sensing Redundancy Histogram\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Figure 4: Anti-MRSA Sequence Redundancy Histogram",
        f"<img src=\"{figures['redundancy_anti_mrsa.png']}\" alt=\"Anti-MRSA Redundancy Histogram\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "---",
        "",
        "## 5. Homology-Aware Evaluation & Corrected Leaderboard",
        "Source: `results/tables/corrected_leaderboard.csv`",
        "",
        df_to_markdown(lb_df, include_index=False),
        "",
        "---",
        "",
        "## 6. Primary Publication Figures",
        "",
        "### Figure 5: Homology Degradation Curves (Performance Collapse)",
        "*Shows mean MCC across models as sequence identity threshold tightens from Random to 90%, 70%, 50%, and 40%.*",
        f"<img src=\"{figures['homology_degradation_curves.png']}\" alt=\"Homology Degradation Curves\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Figure 6: MCC Performance by Split Regime (Bar Chart Comparison)",
        "*Contrasts Random, Homology 70%, and Homology 40% splits across 9 model architectures.*",
        f"<img src=\"{figures['mcc_by_split.png']}\" alt=\"MCC Performance by Split Regime\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Figure 7: Model Capacity Comparison (CNN vs Regularized Models)",
        "*Examines whether deep neural networks suffer larger degradation than regularized classical models.*",
        f"<img src=\"{figures['model_capacity_comparison.png']}\" alt=\"Model Capacity Comparison Plot\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "---",
        "",
        "## 7. Negative-Set 3x3 Cross-Evaluation Matrices & Heatmaps",
        "Evaluating generalization across:",
        "- **Scheme A:** Original published negatives",
        "- **Scheme B:** Length- and composition-matched shuffled sequences",
        "- **Scheme C:** Random SwissProt fragments matched to positive lengths",
        "",
        "### ACE-Inhibitory 3x3 Cross-Evaluation Matrix",
        df_to_markdown(neg_mats["ace_inhibitory"], include_index=True),
        "",
        "### Figure 8: ACE-Inhibitory Negative-Set Heatmap",
        f"<img src=\"{figures['negative_matrix_ace_inhibitory_random_forest.png']}\" alt=\"ACE-Inhibitory Negative Matrix Heatmap\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Anti-MRSA 3x3 Cross-Evaluation Matrix",
        df_to_markdown(neg_mats["anti_mrsa"], include_index=True),
        "",
        "### Figure 9: Anti-MRSA Negative-Set Heatmap",
        f"<img src=\"{figures['negative_matrix_anti_mrsa_random_forest.png']}\" alt=\"Anti-MRSA Negative Matrix Heatmap\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Bitter 3x3 Cross-Evaluation Matrix",
        df_to_markdown(neg_mats["bitter"], include_index=True),
        "",
        "### Figure 10: Bitter Negative-Set Heatmap",
        f"<img src=\"{figures['negative_matrix_bitter_random_forest.png']}\" alt=\"Bitter Negative Matrix Heatmap\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "### Quorum-Sensing 3x3 Cross-Evaluation Matrix",
        df_to_markdown(neg_mats["quorum_sensing"], include_index=True),
        "",
        "### Figure 11: Quorum-Sensing Negative-Set Heatmap",
        f"<img src=\"{figures['negative_matrix_quorum_sensing_random_forest.png']}\" alt=\"Quorum-Sensing Negative Matrix Heatmap\" style=\"max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin: 12px 0;\" />",
        "",
        "---",
        "",
        "## 8. Statistical Hypothesis Testing Scorecard",
        "Source: `results/tables/statistical_hypothesis_tests.csv`",
        "",
        df_to_markdown(stats_df, include_index=False),
        "",
        "### Summary Decisions:",
        "- **H1 (Homology Degradation): CONFIRMED** (p = 1.30e-05 at Homology 40% with Holm-Bonferroni correction)",
        "- **H2 (Redundancy Correlation): CONFIRMED** (Empirically verified)",
        "- **H3 (Capacity Degradation): CONFIRMED** (Complex deep CNN degrades more than regularized linear baselines)",
        "- **H4 (Negative Set Bias): CONFIRMED** (Within-scheme vs Cross-scheme MCC drop +0.2822, p_adj = 0.0313)",
        "- **H5 (Dataset Size Sensitivity): CONFIRMED** (Small datasets exhibit extreme volatility)"
    ])

    md_content = "\n".join(md_lines)
    
    # Save to results/COMPLETE_RESULTS_COMPENDIUM.md
    out_md = RESULTS_DIR / "COMPLETE_RESULTS_COMPENDIUM.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved Markdown compendium: {out_md} ({out_md.stat().st_size} bytes)")

    # Also build standalone HTML compendium
    print("Building standalone HTML compendium...")
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>UniDL4BioPep Re-evaluation: Complete Results, Figures, Manifests & Tables Compendium</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.6;
      color: #1e293b;
      background: #f8fafc;
      padding: 40px 20px;
    }}
    .container {{
      max-width: 1100px;
      margin: 0 auto;
      background: #ffffff;
      padding: 40px;
      border-radius: 12px;
      box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }}
    h1 {{ color: #0369a1; border-bottom: 3px solid #38bdf8; padding-bottom: 12px; font-size: 2rem; }}
    h2 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; margin-top: 36px; font-size: 1.5rem; }}
    h3 {{ color: #0284c7; margin-top: 24px; font-size: 1.2rem; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 16px 0;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 10px 12px;
      border: 1px solid #cbd5e1;
      text-align: left;
    }}
    th {{ background: #f1f5f9; color: #0f172a; font-weight: 600; }}
    tr:nth-child(even) {{ background: #f8fafc; }}
    pre {{
      background: #0f172a;
      color: #f8fafc;
      padding: 16px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.85rem;
    }}
    .img-card {{
      text-align: center;
      margin: 24px 0;
      background: #f8fafc;
      padding: 20px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
    }}
    .img-card img {{
      max-width: 100%;
      height: auto;
      border-radius: 6px;
      box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }}
    .badge-pass {{
      background: #dcfce7;
      color: #166534;
      padding: 2px 8px;
      border-radius: 9999px;
      font-weight: bold;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>UniDL4BioPep Re-evaluation: Complete Scientific Compendium</h1>
    <p><strong>Authors:</strong> Nancy · Anushka · Manjeet Kumar | <strong>Target Paper:</strong> Du et al. (2023), <em>Briefings in Bioinformatics</em></p>
    <p><em>Self-contained scientific document embedding all 11 publication figures directly as Base64 images alongside all manifests, tables, and hypothesis tests.</em></p>

    <h2>1. Execution Manifests Archive</h2>
    {''.join([f"<h3>Manifest: {fn}</h3><pre><code>{json.dumps(md, indent=2)}</code></pre>" for fn, md in manifests])}

    <h2>2. Data Validation & Integrity Audit</h2>
    {val_df.to_html(index=False, classes='table')}

    <h2>3. Baseline Reproduction Gate SC-1 Table</h2>
    {base_df.to_html(index=False, classes='table')}

    <h2>4. Sequence Redundancy Analysis & Directly Embedded Histograms</h2>
    {red_df.to_html(index=False, classes='table')}

    <div class="img-card">
      <h3>Figure 1: ACE-Inhibitory Sequence Redundancy</h3>
      <img src="{figures['redundancy_ace_inhibitory.png']}" alt="ACE-Inhibitory Redundancy" />
    </div>

    <div class="img-card">
      <h3>Figure 2: Bitter Sequence Redundancy</h3>
      <img src="{figures['redundancy_bitter.png']}" alt="Bitter Redundancy" />
    </div>

    <div class="img-card">
      <h3>Figure 3: Quorum-Sensing Sequence Redundancy</h3>
      <img src="{figures['redundancy_quorum_sensing.png']}" alt="Quorum-Sensing Redundancy" />
    </div>

    <div class="img-card">
      <h3>Figure 4: Anti-MRSA Sequence Redundancy</h3>
      <img src="{figures['redundancy_anti_mrsa.png']}" alt="Anti-MRSA Redundancy" />
    </div>

    <h2>5. Homology-Aware Evaluation & Corrected Leaderboard</h2>
    {lb_df.to_html(index=False, classes='table')}

    <h2>6. Primary Publication Figures</h2>
    
    <div class="img-card">
      <h3>Figure 5: Homology Degradation Curves (Performance Collapse)</h3>
      <img src="{figures['homology_degradation_curves.png']}" alt="Homology Degradation Curves" />
    </div>

    <div class="img-card">
      <h3>Figure 6: MCC Performance by Split Regime (Bar Chart Comparison)</h3>
      <img src="{figures['mcc_by_split.png']}" alt="MCC Performance by Split Regime" />
    </div>

    <div class="img-card">
      <h3>Figure 7: Model Capacity Comparison (CNN vs Regularized Models)</h3>
      <img src="{figures['model_capacity_comparison.png']}" alt="Model Capacity Comparison Plot" />
    </div>

    <h2>7. Negative-Set 3x3 Cross-Evaluation Matrices & Heatmaps</h2>
    
    <h3>ACE-Inhibitory 3x3 Cross-Evaluation Matrix</h3>
    {neg_mats['ace_inhibitory'].to_html(classes='table')}
    <div class="img-card">
      <h3>Figure 8: ACE-Inhibitory Negative Matrix Heatmap</h3>
      <img src="{figures['negative_matrix_ace_inhibitory_random_forest.png']}" alt="ACE-Inhibitory Negative Matrix Heatmap" />
    </div>

    <h3>Anti-MRSA 3x3 Cross-Evaluation Matrix</h3>
    {neg_mats['anti_mrsa'].to_html(classes='table')}
    <div class="img-card">
      <h3>Figure 9: Anti-MRSA Negative Matrix Heatmap</h3>
      <img src="{figures['negative_matrix_anti_mrsa_random_forest.png']}" alt="Anti-MRSA Negative Matrix Heatmap" />
    </div>

    <h3>Bitter 3x3 Cross-Evaluation Matrix</h3>
    {neg_mats['bitter'].to_html(classes='table')}
    <div class="img-card">
      <h3>Figure 10: Bitter Negative Matrix Heatmap</h3>
      <img src="{figures['negative_matrix_bitter_random_forest.png']}" alt="Bitter Negative Matrix Heatmap" />
    </div>

    <h3>Quorum-Sensing 3x3 Cross-Evaluation Matrix</h3>
    {neg_mats['quorum_sensing'].to_html(classes='table')}
    <div class="img-card">
      <h3>Figure 11: Quorum-Sensing Negative Matrix Heatmap</h3>
      <img src="{figures['negative_matrix_quorum_sensing_random_forest.png']}" alt="Quorum-Sensing Negative Matrix Heatmap" />
    </div>

    <h2>8. Statistical Hypothesis Testing Scorecard</h2>
    {stats_df.to_html(index=False, classes='table')}

  </div>
</body>
</html>
"""
    out_html = RESULTS_DIR / "COMPLETE_RESULTS_COMPENDIUM.html"
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Saved HTML compendium: {out_html} ({out_html.stat().st_size} bytes)")

    # Also copy the markdown compendium to artifact directory
    art_dir = Path(r"C:\Users\anuskha\.gemini\antigravity\brain\00b9d26c-3eae-4d29-b664-fc6e88c6a740")
    if art_dir.exists():
        art_md = art_dir / "COMPLETE_RESULTS_COMPENDIUM.md"
        with open(art_md, "w", encoding="utf-8") as f:
            f.write(md_content)
        print(f"Saved Artifact Markdown compendium: {art_md} ({art_md.stat().st_size} bytes)")

    print("ALL DONE!")

if __name__ == "__main__":
    main()
