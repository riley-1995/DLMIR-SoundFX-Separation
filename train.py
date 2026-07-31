"""Train a four-output Asteroid Conv-TasNet on sound-effect stems."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from typing import Any, cast

import torch
from asteroid.engine import System
from asteroid.losses import singlesrc_neg_sisdr
from torch import nn
from torch.utils.data import DataLoader

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from core.dataset import SoundEffectsDataset, is_active
from core.experiment import (
    RunPaths,
    build_run_id,
    parse_config_and_args,
    record_latest_run,
    run_paths,
    setup_logging,
    write_run_config,
)
from core.models import build_model, build_optimizer, build_scheduler, save_model


class FixedOrderLoss(nn.Module):
    """Reconstruct present stems and suppress outputs for absent stems.

    Output indices have fixed semantic meanings, so this loss deliberately does
    not use permutation-invariant training. Subclasses supply the reconstruction
    term; the silence term is shared, because SI-SDR and every other
    reconstruction measure is undefined against a silent reference.
    """

    def __init__(self, silence_threshold: float, silence_weight: float) -> None:
        super().__init__()
        self.silence_threshold = silence_threshold
        self.silence_weight = silence_weight

    def reconstruction(
        self,
        estimates: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Per-stem cost for stems that carry signal, shaped (batch, source)."""

        raise NotImplementedError

    def forward(
        self,
        estimates: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # Conv-TasNet can differ from the target by a few edge samples.
        length = min(estimates.shape[-1], targets.shape[-1])
        estimates = estimates[..., :length]
        targets = targets[..., :length]

        active = is_active(targets, self.silence_threshold)
        inactive = ~active

        per_stem_reconstruction = self.reconstruction(estimates, targets)
        per_stem_output_energy = estimates.abs().mean(dim=-1)

        active_loss = (
            per_stem_reconstruction[active].mean()
            if active.any()
            else estimates.new_zeros(())
        )
        silence_loss = (
            per_stem_output_energy[inactive].mean()
            if inactive.any()
            else estimates.new_zeros(())
        )

        return active_loss + self.silence_weight * silence_loss


class FixedOrderL1Loss(FixedOrderLoss):
    """Mean absolute error on the waveform, as Demucs uses.

    Scale- and phase-sensitive, which is a mismatch with the SI-SDR reported at
    evaluation; `FixedOrderSISDRLoss` is the scale-invariant alternative.
    """

    def reconstruction(
        self,
        estimates: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return (estimates - targets).abs().mean(dim=-1)


class FixedOrderSISDRLoss(FixedOrderLoss):
    """Negative SI-SDR, matching the metric evaluation reports."""

    def reconstruction(
        self,
        estimates: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        length = estimates.shape[-1]
        return singlesrc_neg_sisdr(
            estimates.reshape(-1, length),
            targets.reshape(-1, length),
        ).reshape(estimates.shape[:-1])


LOSS_REGISTRY: dict[str, type[FixedOrderLoss]] = {
    "fixed_order_l1": FixedOrderL1Loss,
    "fixed_order_sisdr": FixedOrderSISDRLoss,
}


def build_loss(conf: dict[str, Any]) -> FixedOrderLoss:
    """Construct the loss named by ``loss.objective`` in the config."""

    name = str(conf["loss"]["objective"])
    if name not in LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss.objective {name!r}. Available: {', '.join(sorted(LOSS_REGISTRY))}"
        )

    return LOSS_REGISTRY[name](
        silence_threshold=float(conf["data"]["silence_threshold"]),
        silence_weight=float(conf["loss"]["silence_weight"]),
    )


def seed_dataset_worker(seed: int):
    """Give each loader worker its own crop stream.

    Workers receive identical copies of the dataset, generator state included,
    so without this they would all draw the same sequence of crop offsets.
    """

    def initialize(worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        if info is not None and isinstance(info.dataset, SoundEffectsDataset):
            info.dataset.generator.manual_seed(seed + worker_id + 1)

    return initialize


def make_dataloaders(
    conf: dict[str, Any],
    debug: bool,
    seed: int,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    data_conf = conf["data"]
    training_conf = conf["training"]

    shared_dataset_args = {
        "manifest_path": data_conf["manifest_path"],
        "clips_dir": data_conf["clips_dir"],
        "sample_rate": int(data_conf["sample_rate"]),
        "chunk_seconds": float(data_conf["chunk_seconds"]),
        "debug_only": debug,
        "resample": bool(data_conf["resample"]),
        "seed": seed,
    }

    train_set = SoundEffectsDataset(
        split="train",
        random_crop=True,
        **shared_dataset_args,
    )
    val_set = SoundEffectsDataset(
        split="val",
        random_crop=False,
        **shared_dataset_args,
    )

    loader_args = {
        "batch_size": int(training_conf["batch_size"]),
        "num_workers": int(training_conf["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
        # Persistent workers keep their generators alive, so crops keep varying
        # from epoch to epoch instead of replaying the first epoch's choices.
        "persistent_workers": int(training_conf["num_workers"]) > 0,
    }

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=len(train_set) >= int(training_conf["batch_size"]),
        worker_init_fn=seed_dataset_worker(seed),
        **loader_args,
    )
    val_loader = DataLoader(
        val_set,
        shuffle=False,
        drop_last=False,
        **loader_args,
    )
    return train_loader, val_loader


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional suffix for the run id, e.g. --tag pretrained.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use only manifest rows with is_debug=1.",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run one small train/validation pass to verify the pipeline.",
    )


def setup_run(
    conf: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[RunPaths, logging.Logger, int]:
    """Create the run directory, seed everything, and snapshot the config."""

    timestamp = datetime.now()
    run_id = build_run_id(conf, tag=args.tag, timestamp=timestamp)
    paths = run_paths(conf, run_id)
    paths.run_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(paths.log_dir, "train.log")
    logger.info("Run id: %s", run_id)

    # Seed before anything samples: model init, shuffling, and dataset crops.
    seed = int(conf["run"]["seed"])
    seed_everything(seed, workers=True)
    logger.info("Seed: %d", seed)

    # Preserve the exact configuration and metadata used for this run.
    write_run_config(
        paths,
        conf,
        timestamp=timestamp,
        tag=args.tag,
        debug=args.debug,
        config_source=args.config,
    )
    record_latest_run(paths)

    return paths, logger, seed


def build_trainer(
    conf: dict[str, Any],
    paths: RunPaths,
    checkpoint_callback: ModelCheckpoint,
    fast_dev_run: bool,
) -> Trainer:
    training_conf = conf["training"]

    callbacks: list[Callback] = [checkpoint_callback]
    early_stop_patience = int(training_conf["early_stop_patience"])
    if early_stop_patience > 0:
        callbacks.append(
            EarlyStopping(monitor="val_loss", mode="min", patience=early_stop_patience)
        )

    return Trainer(
        max_epochs=int(training_conf["epochs"]),
        accelerator=training_conf["accelerator"],
        devices=training_conf["devices"],
        precision=training_conf["precision"],
        gradient_clip_val=float(training_conf["gradient_clip_val"]),
        callbacks=callbacks,
        logger=TensorBoardLogger(save_dir=str(paths.log_dir), name="", version=""),
        log_every_n_steps=int(training_conf["log_every_n_steps"]),
        fast_dev_run=fast_dev_run,
    )


def main() -> None:
    conf, args = parse_config_and_args(
        add_arguments,
        description="Train a fixed-order sound-effect separation model.",
    )

    paths, logger, seed = setup_run(conf, args)

    train_loader, val_loader = make_dataloaders(conf, debug=args.debug, seed=seed)

    model = build_model(conf)
    optimizer = build_optimizer(model, conf)

    system = System(
        model=model,
        optimizer=optimizer,
        loss_func=build_loss(conf),
        train_loader=train_loader,
        val_loader=val_loader,
        scheduler=build_scheduler(optimizer, conf),
        config=conf,
    )

    # save_top_k=1 keeps overwriting best.ckpt, and save_last writes last.ckpt.
    checkpoint_callback = ModelCheckpoint(
        dirpath=paths.run_dir,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    trainer = build_trainer(conf, paths, checkpoint_callback, args.fast_dev_run)
    trainer.fit(system)

    if args.fast_dev_run:
        logger.info("Fast dev run finished; no checkpoints were written.")
        return

    # DataLoader.dataset is typed loosely; this is the dataset built just above.
    train_dataset = cast(SoundEffectsDataset, train_loader.dataset)
    export_best_model(system, checkpoint_callback, train_dataset, paths, logger)

    logger.info("Run directory: %s", paths.run_dir)
    logger.info("Run logs: %s", paths.log_dir)
    logger.info("Evaluate with: python eval.py --run-id %s", paths.run_id)


def export_best_model(
    system: System,
    checkpoint_callback: ModelCheckpoint,
    dataset: SoundEffectsDataset,
    paths: RunPaths,
    logger: logging.Logger,
) -> None:
    """Save the best weights together with the arguments needed to rebuild them.

    Lightning checkpoints hold weights but not the architecture, so evaluating
    one means reconstructing the model from a config that may have changed since.
    `best_model.pth` closes that gap and lets eval stay architecture-agnostic.
    """

    best_path = checkpoint_callback.best_model_path
    if not best_path:
        logger.warning("No best checkpoint was recorded; skipping best_model.pth")
        return

    logger.info("Best checkpoint: %s", best_path)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    system.load_state_dict(checkpoint["state_dict"])
    system.cpu()

    save_model(system.model, paths.best_model, infos=dataset.get_infos())
    logger.info("Portable model: %s", paths.best_model)


if __name__ == "__main__":
    main()
