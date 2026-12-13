import json
import pickle
from pathlib import Path
from typing import List, Sequence, Tuple

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data


AffinityRecord = Tuple[int, int, float]


class AffinityDataset(Dataset):
    def __init__(
        self,
        records: Sequence[AffinityRecord],
        drug_graphs: Sequence[Data],
        drug_fingerprints: Sequence[torch.Tensor],
        protein_graphs: Sequence[Data],
    ):
        self.records = list(records)
        self.drug_graphs = drug_graphs
        self.drug_fingerprints = drug_fingerprints
        self.protein_graphs = protein_graphs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> AffinityRecord:
        return self.records[index]

    def collate(self, batch: Sequence[AffinityRecord]):
        drug_graph_batch: List[Data] = []
        protein_graph_batch: List[Data] = []
        fingerprint_batch: List[torch.Tensor] = []
        targets = []

        for drug_index, protein_index, affinity in batch:
            drug_graph_batch.append(self.drug_graphs[drug_index])
            protein_graph_batch.append(self.protein_graphs[protein_index])
            fingerprint_batch.append(
                torch.as_tensor(self.drug_fingerprints[drug_index], dtype=torch.float32)
            )
            targets.append(float(affinity))

        return (
            torch.tensor(targets, dtype=torch.float32),
            torch.stack(fingerprint_batch),
            Batch.from_data_list(drug_graph_batch),
            Batch.from_data_list(protein_graph_batch),
        )


class AffinityDataModule(pl.LightningDataModule):
    """Four training folds, one validation fold and an independent test split."""

    def __init__(
        self,
        dataset_dir: Path,
        validation_fold: int,
        batch_size: int,
        num_workers: int = 0,
    ):
        super().__init__()
        if validation_fold not in range(5):
            raise ValueError("validation_fold must be in [0, 4]")
        self.dataset_dir = Path(dataset_dir)
        self.validation_fold = validation_fold
        self.batch_size = batch_size
        self.num_workers = num_workers

    @staticmethod
    def _load_pickle(path: Path):
        with path.open("rb") as handle:
            return pickle.load(handle)

    def setup(self, stage=None):
        records = self._load_pickle(self.dataset_dir / "affinity_samples.pkl")
        drug_graphs = self._load_pickle(self.dataset_dir / "drug_graphs.pkl")
        drug_fingerprints = self._load_pickle(
            self.dataset_dir / "drug_fingerprints.pkl"
        )
        protein_graphs = self._load_pickle(self.dataset_dir / "protein_graphs.pkl")

        with (self.dataset_dir / "folds" / "train_folds.json").open(
            encoding="utf-8"
        ) as handle:
            train_folds = json.load(handle)
        with (self.dataset_dir / "folds" / "test_indices.json").open(
            encoding="utf-8"
        ) as handle:
            test_indices = json.load(handle)

        if len(train_folds) != 5:
            raise ValueError("train_folds.json must contain exactly five folds")

        training_indices = [
            sample_index
            for fold_index, fold in enumerate(train_folds)
            if fold_index != self.validation_fold
            for sample_index in fold
        ]
        validation_indices = train_folds[self.validation_fold]

        train_records = [records[index] for index in training_indices]
        validation_records = [records[index] for index in validation_indices]
        test_records = [records[index] for index in test_indices]

        shared = (drug_graphs, drug_fingerprints, protein_graphs)
        self.train_dataset = AffinityDataset(train_records, *shared)
        self.validation_dataset = AffinityDataset(validation_records, *shared)
        self.test_dataset = AffinityDataset(test_records, *shared)

    def _loader(self, dataset: AffinityDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=dataset.collate,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.validation_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, shuffle=False)

