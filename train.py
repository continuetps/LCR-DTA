import argparse
from pathlib import Path
from typing import Iterable

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from lcr_dta.config import LCRDTAConfig
from lcr_dta.data import AffinityDataModule
from lcr_dta.training import LCRDTATrainingModule


DATASET_DEFAULTS = {
    "davis": {"batch_size": 64},
    "kiba": {"batch_size": 256},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train LCR-DTA")
    parser.add_argument("--dataset", choices=sorted(DATASET_DEFAULTS), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser.parse_args()


def folds_to_run(selected_fold: int, all_folds: bool) -> Iterable[int]:
    return range(5) if all_folds else [selected_fold]


def train_fold(args, fold: int):
    pl.seed_everything(args.seed + fold, workers=True)
    batch_size = args.batch_size or DATASET_DEFAULTS[args.dataset]["batch_size"]
    dataset_dir = args.data_root / args.dataset
    data_module = AffinityDataModule(
        dataset_dir=dataset_dir,
        validation_fold=fold,
        batch_size=batch_size,
        num_workers=args.num_workers,
    )
    training_module = LCRDTATrainingModule.from_config(
        LCRDTAConfig(),
        learning_rate=args.learning_rate,
    )

    checkpoint_dir = args.output_root / "checkpoints" / args.dataset / f"fold_{fold}"
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="lcr_dta_{epoch:04d}",
        monitor="val_mse",
        mode="min",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    logger = TensorBoardLogger(
        save_dir=args.output_root / "logs",
        name=f"{args.dataset}_fold_{fold}",
    )
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=[checkpoint_callback, LearningRateMonitor(logging_interval="epoch")],
        deterministic=True,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
    )
    trainer.fit(training_module, datamodule=data_module)
    trainer.test(training_module, datamodule=data_module, ckpt_path="best")
    print(f"Fold {fold} best checkpoint: {checkpoint_callback.best_model_path}")


def main():
    args = parse_args()
    for fold in folds_to_run(args.fold, args.all_folds):
        train_fold(args, fold)


if __name__ == "__main__":
    main()

