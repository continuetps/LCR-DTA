import argparse
from pathlib import Path

import pytorch_lightning as pl

from lcr_dta.data import AffinityDataModule
from lcr_dta.training import LCRDTATrainingModule


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an LCR-DTA checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    batch_size = args.batch_size or (64 if args.dataset == "davis" else 256)
    data_module = AffinityDataModule(
        dataset_dir=args.data_root / args.dataset,
        validation_fold=args.fold,
        batch_size=batch_size,
        num_workers=args.num_workers,
    )
    model = LCRDTATrainingModule.load_from_checkpoint(args.checkpoint)
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        logger=False,
    )
    trainer.test(model, datamodule=data_module)


if __name__ == "__main__":
    main()

