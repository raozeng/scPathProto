# scPathProto: Pathway-Guided Evidential Prototype Learning for Cross-Platform and Open-Set Single-Cell Annotation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

Official implementation, pretrained real-atlas checkpoints (`.pth` and `.pkl`), 126-task benchmark tables, mechanistic and clinical analysis scripts, and publication figure generation scripts for:

> **scPathProto: Pathway-Guided Evidential Prototype Learning for Cross-Platform and Open-Set Single-Cell Annotation**  
> Fang Fang<sup>1</sup>, Yonghui Jiang<sup>2,\*</sup>, and Rao Zeng<sup>2,3,\*</sup>  
> <sup>1</sup> School of Information Engineering, Hainan Vocational University of Science and Technology, Haikou 571126, China  
> <sup>2</sup> School of Artificial Intelligence, Hainan Normal University, Haikou 571158, China  
> <sup>3</sup> Key Laboratory of Data Science and Smart Education, Ministry of Education, Hainan Normal University, Haikou 571158, China  
> <sup>\*</sup> Corresponding authors: [yh-jiang@hainnu.edu.cn](mailto:yh-jiang@hainnu.edu.cn), [rao.zeng@hainnu.edu.cn](mailto:rao.zeng@hainnu.edu.cn)

---

## Overview

<p align="center">
  <img src="figures/graphical_abstract.png" alt="scPathProto Graphical Abstract" width="98%"/>
</p>
<p align="center">
  <em><strong>Graphical Abstract.</strong> Overview of real-world scRNA-seq annotation challenges, the four-stage pathway-guided scPathProto pipeline, and benchmark &amp; translational validation across 181,437 cells and 126 evaluation tasks.</em>
</p>

**scPathProto** is a lightweight, CPU-efficient, white-box single-cell RNA-seq annotation framework that unites structured biological ontology priors with decoupled Subjective Logic evidential uncertainty:

1. **Zero-Inflated Residual Gate (ZIRG):** Conservatively denoises technical dropout via pathway co-expression priors while preserving observed non-zeros and true biological silence.
2. **Masked Pathway Cross-Attention (MPCA):** Combines up to 300 curated species-matched biological pathways with **8 disjoint-support variance-ranked *de novo* gene-program slots** strictly outside curated masks, elevating cross-protocol biological-to-batch signal-to-noise ratio **9.39×** across 7 PBMC sequencing chemistries and recovering prior-excluded canonical drivers (*IL3RA*, *NKG7*, *TUBB1*; mean cross-protocol Spearman $\bar{\rho} = 0.884$).
3. **Proto-Align & HA-SGMP:** Composition-decoupled moment alignment removes platform drift before boundary-gated heterophily-aware subspace smoothing protects rare lineages (`< 2.5%` prevalence; homophilic $\kappa = 0.783$ vs. heterophilic $0.530$).
4. **Hyperspherical Rare-Margin Prototypes & Decoupled Dirichlet Evidential Calibration:** Cuts open-set Expected Calibration Error by roughly half (**ECE = 0.0877** across 1,087,596 query evaluations) without interfering with closed-set boundaries, verifies causal coupling under targeted knock-out (`-42.6 pp` Macro-F1, `2.38×` vacuity surge) and counterfactual swaps (`6.2×` vacuity ridge across `< 8%` HVGs), and flags infiltrating *FCN1*<sup>+</sup> hyper-inflammatory macrophages in severe COVID-19 without substate supervision (`+34.0%` median vacuity, exploratory cell-level two-sided $p = 1.35 \times 10^{-47}$, concordant across 5/6 Severe donors).

---

## Framework Architecture

<p align="center">
  <img src="figures/fig0_model_architecture.png" alt="scPathProto End-to-End Framework Architecture" width="98%"/>
</p>
<p align="center">
  <em><strong>Fig. 1. End-to-end architecture of scPathProto.</strong> (a) Zero-Inflated Residual Gate (ZIRG) denoising; (b) Hybrid curated (&le;300 pathways) + 8 disjoint-support de novo MPCA representation; (c) Proto-Align moment alignment &amp; HA-SGMP rare-boundary k-NN smoothing; (d) Hyperspherical rare-margin prototypes &amp; dual-stream fusion; (e) Decoupled Dirichlet evidential calibration &amp; open-set gating; (f) Two-hop biological attribution &amp; clinical substate alerting.</em>
</p>

---

## Headline Multi-Atlas Benchmark Summary (181,437 Cells · 126 Tasks)

Unweighted 4-dataset means across **Pancreas** (14,229 cells), **PBMC / PbmcBench** (23,154 cells), **Tabula Muris** (78,241 cells), and **Lung COVID-19 BALF** (65,813 cells); `Open ECE` is the 37-task unweighted mean:

| Method | Intra Acc | Intra Rare-F1 | Cross Acc | Cross Rare-F1 | Open AUROC | Open AUPRC | Open H-score | Open ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SingleR | 0.8964 | 0.7886 | 0.8302 | 0.7339 | 0.6186 | 0.2209 | 0.3186 | 0.2505 |
| scANVI | 0.9311 | 0.8360 | 0.8847 | 0.7310 | 0.7304 | 0.2332 | 0.4662 | 0.1718 |
| CellTypist | 0.9522 | 0.8647 | 0.8848 | 0.7354 | 0.7229 | 0.2445 | 0.3885 | 0.1586 |
| TOSICA | 0.9476 | 0.8699 | 0.8722 | 0.7057 | 0.7234 | 0.2488 | 0.4891 | 0.1929 |
| Linear SVM | 0.9596 | 0.8623 | 0.8918 | 0.7682 | 0.7639 | 0.2819 | **0.5944** | 0.1255 |
| **scPathProto (Ours)** | **0.9617** | **0.8778** | **0.8980** | **0.7858** | **0.7977** | **0.3333** | 0.5935 | **0.0877** |

Complete per-atlas results, Wilcoxon tests, ablation tables, and mechanistic/clinical tables are stored in [`results/real_benchmark/`](results/real_benchmark/) and [`results/tables/`](results/tables/).

<details>
<summary><strong>Preview Key Mechanistic &amp; Clinical Figures (Figs. 4–7)</strong></summary>

<p align="center">
  <img src="figures/fig13_denovo_regulon_decoding.png" alt="De Novo Gene-Program Decoding" width="96%"/>
  <br/>
  <em><strong>Fig. 4.</strong> Disjoint-support de novo gene-program decoding recovers prior-excluded canonical drivers (IL3RA, NKG7, TUBB1) across 7 PBMC sequencing chemistries.</em>
</p>

<p align="center">
  <img src="figures/fig10_causal_faithfulness.png" alt="Causal Faithfulness Perturbation Validation" width="96%"/>
  <br/>
  <em><strong>Fig. 5.</strong> Causal faithfulness validation via targeted driver knock-out and counterfactual lineage swaps.</em>
</p>

<p align="center">
  <img src="figures/fig11_cross_platform_mechanism.png" alt="Cross-Platform Pathway Signal-to-Noise Mechanism" width="96%"/>
  <br/>
  <em><strong>Fig. 6.</strong> Cross-platform biological-to-batch SNR elevation (9.39× median on PBMC) and single-cell 10x v2 &rarr; Smart-seq2 error-correction dissection.</em>
</p>

<p align="center">
  <img src="figures/fig12_covid_clinical_discovery.png" alt="Label-Free Clinical COVID-19 Substate Alerting" width="96%"/>
  <br/>
  <em><strong>Fig. 7.</strong> Label-free Dirichlet vacuity alerting flags infiltrating FCN1+ hyper-inflammatory macrophages in severe COVID-19 BALF.</em>
</p>

</details>

---

## Pretrained Real-Atlas Checkpoints (`checkpoints/`)

All checkpoints are trained with zero data leakage (85%/15% stratified split, `G = 3,000` training-only HVGs, species-matched official MSigDB/MGI pathway masks, `P_latent = 8`, `k = 15`, `m_0 = 0.18`, `tau_proto = 0.12`, `T = 45`, `seed = 0`) and verified for round-trip loading (see [`checkpoints/checkpoint_manifest.json`](checkpoints/checkpoint_manifest.json) for SHA-256 checksums):

| Atlas | Checkpoint Files (`.pth` / `.pkl`) | Cells | Classes | Pathways (`Curated + De Novo`) | GMT Mask | Val Acc | Val Macro-F1 | Val Rare-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pancreas** | `pancreas_scPathProto.pth` (11.61 MB) / `pancreas_scPathProto.pkl` (8.67 MB) | 14,229 | 14 | 300 + 8 | `GO_bp.gmt` | **0.9902** | **0.9926** | **0.9983** |
| **PBMC** | `pbmc_scPathProto.pth` (11.54 MB) / `pbmc_scPathProto.pkl` (12.33 MB) | 23,154 | 9 | 300 + 8 | `immune.gmt` | **0.9116** | **0.8892** | **0.7970** |
| **Tabula Muris** | `tabula_muris_scPathProto.pth` (12.43 MB) / `tabula_muris_scPathProto.pkl` (47.37 MB) | 78,241 | 74 | 300 + 8 | `m_GO_bp.gmt` | **0.9525** | **0.8502** | **0.8313** |
| **Lung COVID-19** | `lung_covid_scPathProto.pth` (11.56 MB) / `lung_covid_scPathProto.pkl` (31.29 MB) | 65,813 | 10 | 300 + 8 | `immune.gmt` | **0.9720** | **0.9069** | **0.8761** |

### Quickstart Demo (~2 Seconds, No External Download Required)

A 536-cell stratified PBMC subset spanning all 9 lineages and 8 batches is bundled at `data/demo/pbmc_demo_500cells.h5ad`. Run end-to-end annotation and Dirichlet vacuity scoring immediately after cloning:

```bash
python3 code/demo_inference.py
```

Or load the `.pth` / `.pkl` checkpoints programmatically:

```python
import sys, joblib, torch
sys.path.insert(0, "code")

# 1. Inspect portable PyTorch tensor bundle (.pth)
ckpt = torch.load("checkpoints/pbmc_scPathProto.pth", map_location="cpu", weights_only=False)
print("Atlas:", ckpt["dataset_name"], "| Classes:", ckpt["class_names"])
print("Hyperspherical prototypes shape:", ckpt["state_tensors"]["prototypes"].shape)
print("Gene-to-pathway W_pg shape:", ckpt["state_tensors"]["W_pg"].shape)

# 2. One-line inference & epistemic vacuity prediction (.pkl)
model = joblib.load("checkpoints/pbmc_scPathProto.pkl")
# X_query: log1p-normalized expression matrix aligned to ckpt["gene_names"] (shape [N_query, 3000])
# out = model.predict_detailed(X_query, batch_query)
# pred_labels, vacuity, novelty_score = out["pred_labels"], out["vacuity"], out["novelty_score"]
```

---

## Repository Structure

```text
scPathProto/
├── README.md                                  # Project overview, visual highlights, benchmarks & contact info
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── checkpoints/                               # Real-atlas pretrained checkpoints (.pth + .pkl + manifest)
├── code/
│   ├── model.py                               # Core scPathProto engine (ScPathProtoModel & ScPathProtoTorch)
│   ├── demo_inference.py                      # 2-second zero-download quickstart demo on bundled PBMC slice
│   ├── download_only.sh                       # Automated download & preprocessing for all 4 public atlases
│   ├── export_checkpoints.py                  # Reproduce all 4 real-atlas .pth & .pkl checkpoints
│   ├── run_all.sh                             # Full 126-task multi-atlas benchmark runner
│   ├── plot_architecture_figure.py            # Main Fig. 1 & Graphical Abstract
│   ├── plot_paper_figures.py                  # Main Figs. 2–3 & Supplementary Figs. S1–S7
│   ├── plot_mechanistic_figures.py            # Main Figs. 5–6 (Causal faithfulness & Cross-platform SNR)
│   ├── plot_clinical_and_regulon_figures.py   # Main Figs. 4 & 7 (De novo gene-program slots & COVID-19 alerting)
│   ├── real_data/                             # 126-task benchmark, mechanistic, and clinical evaluation scripts
│   └── third_party/TOSICA/                    # TOSICA baseline adapter & official GMT pathway masks
├── data/
│   ├── README.md                              # Public accessions, automated download & SHA-256 verification
│   ├── demo/pbmc_demo_500cells.h5ad           # Bundled 536-cell PBMC demo subset (9 lineages, 8 batches)
│   └── real/processed/                        # Per-atlas celltype-by-batch composition CSVs & .h5ad checksums
├── figures/                                   # README overview & key preview PNGs (run plotting scripts to generate all paper figures)
└── results/
    ├── real_benchmark/                        # Complete 126-task benchmark metrics, per-class F1 & runtimes
    └── tables/                                # Summary CSV tables backing all figures and tables
```

---

## Installation & Full Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/raozeng/scPathProto.git
cd scPathProto
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download the Four Public scRNA-seq Atlases
Raw `.h5ad` datasets (~1.9 GB processed) are excluded from Git due to repository size limits and are publicly accessible from their primary repositories:
- **Human Pancreas:** `GSE84133` (Baron), `GSE85241` (Muraro), `E-MTAB-5061` (Segerstolpe), `GSE81608` (Xin)
- **Human PBMC (PbmcBench):** Broad Institute Single Cell Portal `SCP424` / `GSE132044` (7 sequencing chemistries)
- **Mouse Tabula Muris:** `GSE109774` / Figshare (10x Droplet & FACS Smart-seq2)
- **Human Lung COVID-19 BALF:** `GSE145926` (Liao et al., 2020) and healthy control HC4 `GSM3660650` from `GSE128033` (Morse et al., 2019)

Automated download & preprocessing of all four `.h5ad` benchmarks (see [`data/README.md`](data/README.md) for checksum verification):
```bash
bash code/download_only.sh
```

### 3. Reproduce Benchmarks, Checkpoints, Mechanistic Experiments & Figures
```bash
# A. Full 126-task multi-atlas benchmark (scPathProto + 5 baselines + 5 ablations)
bash code/run_all.sh start

# B. Rebuild real-atlas pretrained checkpoints (.pth & .pkl)
python3 code/export_checkpoints.py

# C. Reproduce mechanistic, causal perturbation, de novo gene-program slot & clinical COVID-19 tables
python3 code/real_data/build_real_figure_tables.py
python3 code/real_data/build_mechanistic_experiments.py
python3 code/real_data/build_clinical_and_regulon_experiments.py

# D. Generate all paper figures (fig0–fig13 & graphical abstract, PDF + PNG) directly from results/tables/*.csv (no raw .h5ad needed)
python3 code/plot_architecture_figure.py
python3 code/plot_paper_figures.py
python3 code/plot_mechanistic_figures.py
python3 code/plot_clinical_and_regulon_figures.py
```

> **Note on Figures:** Only the overview schematics and preview PNGs displayed in this README (`graphical_abstract.png`, `fig0_model_architecture.png`, and `fig10`–`fig13` `.png`) are bundled in `figures/`. All underlying source tables are provided in `results/tables/`, and running the four plotting scripts above reproduces all paper figures (`fig0`–`fig13`) in both vector `.pdf` and `.png` formats.

---

## Acknowledgments & Funding

This work was supported by the **National Natural Science Foundation of China** (Grant No. `62441210`) and the **Hainan Provincial Natural Science Foundation of China** (Grant Nos. `624QN282` and `223QN231`).

---

## Contact

For questions regarding the manuscript, code, pretrained checkpoints, or collaboration inquiries, please contact the corresponding authors or open a GitHub issue:

| Author | Role | Affiliation | Contact |
| :--- | :--- | :--- | :--- |
| **Rao Zeng** | Corresponding Author (`Associate Professor`) | School of Artificial Intelligence & Key Laboratory of Data Science and Smart Education, Ministry of Education, Hainan Normal University, No. 99 Longkun South Road, Haikou 571158, Hainan, China | [rao.zeng@hainnu.edu.cn](mailto:rao.zeng@hainnu.edu.cn) |
| **Yonghui Jiang** | Corresponding Author (`Associate Professor`) | School of Artificial Intelligence, Hainan Normal University, No. 99 Longkun South Road, Haikou 571158, Hainan, China | [yh-jiang@hainnu.edu.cn](mailto:yh-jiang@hainnu.edu.cn) |
| **Fang Fang** | First Author (`Lecturer`) | School of Information Engineering, Hainan Vocational University of Science and Technology, No. 18 Qiongshan Avenue, Haikou 571126, Hainan, China | [fangf.0110@gmail.com](mailto:fangf.0110@gmail.com) |

- **Bug Reports & Feature Requests:** [https://github.com/raozeng/scPathProto/issues](https://github.com/raozeng/scPathProto/issues)
- **License:** Distributed under the [MIT License](LICENSE).
