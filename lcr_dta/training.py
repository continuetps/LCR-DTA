from dataclasses import asdict
from typing import Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
from torch import nn

from .config import LCRDTAConfig
from .metrics import regression_metrics
from .model import LCRDTA


class LCRDTATrainingModule(pl.LightningModule):
    def __init__(self, model_config: Dict, learning_rate: float = 5e-5):
        super().__init__()
        self.save_hyperparameters()
        self.model = LCRDTA(LCRDTAConfig(**model_config))
        self.learning_rate = learning_rate
        self.loss_function = nn.MSELoss()
        self.validation_targets: List[torch.Tensor] = []
        self.validation_predictions: List[torch.Tensor] = []
        self.test_targets: List[torch.Tensor] = []
        self.test_predictions: List[torch.Tensor] = []

    @classmethod
    def from_config(
        cls,
        config: LCRDTAConfig,
        learning_rate: float = 5e-5,
    ) -> "LCRDTATrainingModule":
        return cls(asdict(config), learning_rate)

    def forward(self, drug_fingerprint, drug_graph, protein_graph):
        return self.model(drug_fingerprint, drug_graph, protein_graph)

    def training_step(self, batch, batch_index):
        targets, drug_fingerprint, drug_graph, protein_graph = batch
        predictions = self(drug_fingerprint, drug_graph, protein_graph)
        loss = self.loss_function(predictions, targets)
        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=targets.size(0),
        )
        return loss

    def on_validation_epoch_start(self):
        self.validation_targets.clear()
        self.validation_predictions.clear()

    def validation_step(self, batch, batch_index):
        targets, drug_fingerprint, drug_graph, protein_graph = batch
        predictions = self(drug_fingerprint, drug_graph, protein_graph)
        self.validation_targets.append(targets.detach().cpu())
        self.validation_predictions.append(predictions.detach().cpu())

    def on_validation_epoch_end(self):
        if not self.validation_targets:
            return
        targets = torch.cat(self.validation_targets).numpy()
        predictions = torch.cat(self.validation_predictions).numpy()
        metrics = regression_metrics(targets, predictions)
        for name, value in metrics.items():
            self.log(f"val_{name}", value, prog_bar=name in {"mse", "rm2", "ci"})

    def on_test_epoch_start(self):
        self.test_targets.clear()
        self.test_predictions.clear()

    def test_step(self, batch, batch_index):
        targets, drug_fingerprint, drug_graph, protein_graph = batch
        predictions = self(drug_fingerprint, drug_graph, protein_graph)
        self.test_targets.append(targets.detach().cpu())
        self.test_predictions.append(predictions.detach().cpu())

    def on_test_epoch_end(self):
        if not self.test_targets:
            return
        targets = torch.cat(self.test_targets).numpy()
        predictions = torch.cat(self.test_predictions).numpy()
        metrics = regression_metrics(targets, predictions)
        for name, value in metrics.items():
            self.log(f"test_{name}", value, prog_bar=name in {"mse", "rm2", "ci"})

    def predict_step(self, batch, batch_index, dataloader_index=0):
        targets, drug_fingerprint, drug_graph, protein_graph = batch
        predictions = self(drug_fingerprint, drug_graph, protein_graph)
        return {"target": targets, "prediction": predictions}

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

