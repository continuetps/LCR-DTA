# LCR-DTA

**Layer-aware aggregation and cross-layer relation modeling for drug–target affinity prediction**

LCR-DTA is a structure-based drug–target affinity regression model. It represents a drug as an atom-level molecular graph together with a 2,048-dimensional molecular fingerprint, and represents a target protein as a residue-level spatial graph. The implementation follows the final manuscript architecture.

<p align="center">
  <img src="assets/lcr_dta_architecture.jpg" width="900" alt="LCR-DTA architecture">
</p>

## Model overview

LCR-DTA contains five stages:

1. **Multimodal input.** A 23-dimensional atom feature vector is used for each drug node. Each protein residue has 40 features derived from DSSP, AAPHY7 and BLOSUM62. A 2,048-dimensional Morgan fingerprint provides complementary global drug information.
2. **Multi-layer RES-GAT encoding.** Six drug layers and four protein layers extract graph representations at progressively larger structural scales. The protein branch applies a one-dimensional convolution before graph attention to retain short-range residue-order context.
3. **LayerAttentionPool.** Drug and protein layer outputs are weighted independently for each sample instead of retaining only the final encoder layer.
4. **Cross-Layer Relation Head.** Projected drug and protein layer representations form an explicit layer-to-layer relation matrix. Row, column and global statistics produce a 22-dimensional relation feature.
5. **Affinity regression.** The drug representation, protein representation, projected fingerprint and cross-layer relation feature are concatenated and passed to a multilayer regression head.

## Repository layout

```text
LCR-DTA/
├── lcr_dta/
│   ├── config.py          # final model configuration
│   ├── data.py            # five-fold train/validation and independent test loading
│   ├── metrics.py         # MSE, RMSE, MAE, Pearson, Spearman, R², r_m² and CI
│   ├── model.py           # RES-GAT, LAP, CRH and LCR-DTA
│   └── training.py        # PyTorch Lightning training wrapper
├── preprocess/
│   ├── prepare_drugs.py   # drug graphs and Morgan fingerprints
│   └── prepare_proteins.py# residue spatial graphs
├── resources/             # AAPHY7 and BLOSUM62 descriptors
├── data/README.md         # required processed-data layout
├── train.py
├── evaluate.py
└── requirements.txt
```

## Installation

Python 3.9 or 3.10 is recommended.

```bash
git clone https://github.com/continuetps/LCR-DTA.git
cd LCR-DTA
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip wheel
pip install -r requirements.txt
```

PyTorch Geometric binary wheels must match the installed PyTorch and CUDA versions. If the direct installation above is not compatible with the local CUDA runtime, install `torch-scatter` and `torch-sparse` from the official PyTorch Geometric wheel index before installing the remaining requirements.

## Data preparation

The processed directory for each dataset must contain:

```text
data/<dataset>/
├── affinity_samples.pkl
├── drug_graphs.pkl
├── drug_fingerprints.pkl
├── protein_graphs.pkl
└── folds/
    ├── train_folds.json
    └── test_indices.json
```

`affinity_samples.pkl` is a list of `[drug_index, protein_index, affinity]` records. `train_folds.json` contains five lists of sample indices. `test_indices.json` contains the independent test-set indices. See [data/README.md](data/README.md) for details.

Drug features can be prepared from an ordered CSV file containing `drug_id` and `smiles` columns:

```bash
python preprocess/prepare_drugs.py \
  --input data/davis/drugs.csv \
  --output-dir data/davis
```

Protein graphs can be prepared from PDB files and an ordered text file of protein identifiers:

```bash
python preprocess/prepare_proteins.py \
  --pdb-dir data/davis/pdb \
  --protein-order data/davis/protein_ids.txt \
  --output-dir data/davis \
  --dssp-executable mkdssp
```

### Regression labels

- **Davis:** the experimental label is the dissociation constant in nM, transformed as `pKd = 9 - log10(Kd)`.
- **KIBA:** the regression label is the KIBA score, which integrates measurements derived from Kd, Ki and IC50.

## Cross-validation protocol

For validation fold `k`, LCR-DTA trains on the other four training folds, validates on fold `k`, and evaluates the selected checkpoint only on the independent test split. Repeating `k = 0, ..., 4` implements five-fold cross-validation without using the test set for checkpoint selection.

## Training

Train one fold:

```bash
python train.py --dataset davis --fold 0 --data-root data
python train.py --dataset kiba --fold 0 --data-root data
```

Train all five folds:

```bash
python train.py --dataset davis --all-folds --data-root data
```

Default settings used by the final manuscript implementation are:

| Setting | Davis | KIBA |
|---|---:|---:|
| Drug RES-GAT layers | 6 | 6 |
| Protein RES-GAT layers | 4 | 4 |
| Hidden dimension | 256 | 256 |
| Learning rate | 5e-5 | 5e-5 |
| Batch size | 64 | 256 |
| Maximum epochs | 2,000 | 2,000 |

Checkpoints are selected by validation MSE and saved without metric values in the filename, for example `lcr_dta_0042.ckpt`. Pretrained checkpoints are not bundled with this repository.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/checkpoints/davis/fold_0/lcr_dta_0042.ckpt \
  --dataset davis \
  --fold 0 \
  --data-root data
```

## Reported results

| Dataset | MSE ↓ | r_m² ↑ | CI ↑ |
|---|---:|---:|---:|
| Davis | 0.151 | 0.796 | 0.921 |
| KIBA | 0.135 | 0.798 | 0.895 |

These values are the results reported in the manuscript. Reproduction depends on using the same processed data, split files, random seeds and software environment.

