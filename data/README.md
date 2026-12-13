# Processed data layout

Create one directory per dataset:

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

The four pickle files must contain:

- `affinity_samples.pkl`: a list of `[drug_index, protein_index, affinity]` records;
- `drug_graphs.pkl`: an ordered list of PyTorch Geometric drug graphs;
- `drug_fingerprints.pkl`: an ordered list of 2,048-dimensional float tensors;
- `protein_graphs.pkl`: an ordered list of PyTorch Geometric protein graphs.

`train_folds.json` must be a JSON list containing five lists of indices into `affinity_samples.pkl`. `test_indices.json` must be a JSON list containing the independent test indices.

The order of graphs and fingerprints must match the integer indices used in `affinity_samples.pkl`.

