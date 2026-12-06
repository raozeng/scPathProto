# Benchmark scRNA-seq Datasets

## 1. Bundled Quickstart Demo Dataset (`data/demo/`)

- `data/demo/pbmc_demo_500cells.h5ad` (0.57 MB): Stratified 536-cell subset from the Human PBMC (PbmcBench / SCP424) atlas spanning 9 immune cell types and 8 batches (7 sequencing protocols) over 3,000 PBMC HVGs.
- Run `python3 code/demo_inference.py` to test loading and inference directly.

## 2. Full Four-Atlas Processed Benchmarks (`data/real/processed/*.h5ad`)

The four processed `.h5ad` files (~1.89 GiB total) are excluded from the supplementary archive due to file-size limits and are publicly available from their primary repositories:

| File | Atlas | Cells | Cell Types | Batches | Size | Public Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `pancreas.h5ad` | Human Pancreas | 14,229 | 14 | 4 | 257 MiB | GSE84133, GSE85241, E-MTAB-5061, GSE81608 |
| `pbmc.h5ad` | Human PBMC (PbmcBench) | 23,154 | 9 | 8 | 94 MiB | Broad Single Cell Portal SCP424 |
| `tabula_muris.h5ad` | Mouse Tabula Muris (12 Organs) | 78,241 | 74 | 2 | 986 MiB | GSE109774 / Figshare |
| `lung_covid.h5ad` | Human BALF COVID-19 | 65,813 | 10 | 13 | 550 MiB | GSE145926 & GSM3660650 (GSE128033) |

Download and build all four processed `.h5ad` files automatically:

```bash
bash code/download_only.sh
```

Verify checksums against `data/real/processed/dataset_checksums.sha256`:

```bash
cd data/real/processed && shasum -a 256 -c dataset_checksums.sha256
```
