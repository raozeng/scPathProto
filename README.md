# scPathProto (Anonymous Supplementary Code Archive)

Source code, verification tables, bundled PBMC quickstart demo, and figure reproduction scripts accompanying the manuscript:

> **scPathProto: Pathway-Guided Evidential Prototype Learning for Cross-Platform and Open-Set Single-Cell Annotation**  
> *Anonymized for Double-Blind Peer Review*

## Contents

```text
scPathProto_Anonymous_Code/
├── README.md                                  # Usage and reproduction guide
├── LICENSE                                    # MIT License (anonymized)
├── requirements.txt                           # Python dependencies
├── checkpoints/
│   ├── pbmc_scPathProto.pth                   # Bundled PBMC PyTorch state bundle for quickstart demo
│   ├── pbmc_scPathProto.pkl                   # Bundled PBMC serialized model for quickstart demo
│   └── checkpoint_manifest.json               # Metadata and SHA-256 checksums for all 4 atlas checkpoints
├── code/
│   ├── model.py                               # Core scPathProto engine and PyTorch reference template
│   ├── demo_inference.py                      # 2-second offline quickstart demo on bundled PBMC subset
│   ├── export_checkpoints.py                  # Train and export all 4 multi-atlas checkpoints
│   ├── plot_architecture_figure.py            # Fig. 1 and graphical abstract script
│   ├── plot_paper_figures.py                  # Figs. 2-3 and Supplementary Figs. S1-S7 scripts
│   ├── plot_mechanistic_figures.py            # Figs. 5-6 scripts
│   ├── plot_clinical_and_regulon_figures.py   # Figs. 4 and 7 scripts
│   ├── run_all.sh                             # Full 126-task benchmark runner
│   ├── download_only.sh                       # Public benchmark download script
│   ├── real_data/                             # Data loaders, baseline wrappers, benchmark & analysis scripts
│   └── third_party/TOSICA/                    # Third-party TOSICA baseline code and GMT pathway libraries
├── data/
│   ├── README.md                              # Public accessions and checksum instructions
│   ├── demo/pbmc_demo_500cells.h5ad           # Bundled 536-cell PBMC subset (9 cell types, 8 batches)
│   └── real/processed/                        # Per-atlas composition summaries and SHA-256 checksums
└── results/
    ├── real_benchmark/                        # Complete 126-task benchmark CSV outputs
    └── tables/                                # Summary CSV tables backing all manuscript figures and tables
```

## 1. Environment Setup

Python 3.10+ is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Offline Quickstart Demo (~2 Seconds)

A 536-cell stratified PBMC subset (`data/demo/pbmc_demo_500cells.h5ad`) and pretrained PBMC model (`checkpoints/pbmc_scPathProto.{pth,pkl}`) are bundled in this archive so reviewers can verify end-to-end annotation and Dirichlet vacuity scoring without external downloads:

```bash
python3 code/demo_inference.py
```

Expected output: `Accuracy: 0.9590`, `Macro-F1: 0.9695`.

## 3. Regenerating Figures from Bundled Tables (No Raw Data Needed)

All summary CSV tables used for manuscript and supplementary figures are included under `results/tables/`. Figures can be regenerated directly:

```bash
python3 code/plot_architecture_figure.py
python3 code/plot_paper_figures.py
python3 code/plot_mechanistic_figures.py
python3 code/plot_clinical_and_regulon_figures.py
```

## 4. Full Four-Atlas Benchmark & Checkpoint Reproduction

To keep this supplementary archive compact for peer-review download, the four raw `.h5ad` atlases (~1.9 GiB) and the three larger pretrained checkpoints (Pancreas, Tabula Muris, and Lung COVID-19) are omitted and can be reproduced directly from public repositories:

```bash
# 1. Download and build the four public scRNA-seq atlases
bash code/download_only.sh

# 2. Run the full 126-task benchmark (scPathProto, 5 baselines, 5 ablations)
bash code/run_all.sh --fg

# 3. Export all four pretrained multi-atlas checkpoints (.pth and .pkl)
python3 code/export_checkpoints.py

# 4. Rebuild mechanistic, de novo slot, and clinical COVID-19 summary tables
python3 code/real_data/build_real_figure_tables.py
python3 code/real_data/build_mechanistic_experiments.py
python3 code/real_data/build_clinical_and_regulon_experiments.py
```
