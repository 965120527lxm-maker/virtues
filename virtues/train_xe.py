from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from virtues.data.xe_collate import xenium_collate
from virtues.data.xe_datasets import XeniumDataset
from virtues.modules.xe_pretraining import (
    XeniumMaskedReconstructionLoss,
    XeniumPretrainingModel,
    evaluate_xenium_model,
)
from virtues.utils.utils import set_seed, to_device


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_gene_vocab(gene_panel_path: Path) -> dict[str, int]:
    targets = json.loads(gene_panel_path.read_text(encoding="utf-8"))["payload"]["targets"]
    names: list[str] = []
    seen: set[str] = set()
    for target in targets:
        target_type = target.get("type", {})
        if target_type.get("descriptor") != "gene":
            continue
        name = target_type.get("data", {}).get("name")
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    if not names:
        raise ValueError(f"No gene targets found in {gene_panel_path}.")
    return {name: index for index, name in enumerate(names)}


def _spatial_block_split(
    tiles: pd.DataFrame,
    *,
    block_tiles: int,
    n_block_cols: int,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out complete spatial blocks matching the transcript block grid."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_block_fraction must be in (0, 1).")
    block_ids = (
        tiles["row"].to_numpy(dtype=np.int64) // int(block_tiles) * int(n_block_cols)
        + tiles["col"].to_numpy(dtype=np.int64) // int(block_tiles)
    )
    unique_blocks = np.unique(block_ids)
    if unique_blocks.size < 2:
        raise ValueError("Need at least two spatial blocks for validation.")
    n_val = min(
        max(1, int(round(unique_blocks.size * val_fraction))),
        unique_blocks.size - 1,
    )
    rng = random.Random(int(seed))
    val_blocks = set(rng.sample([int(v) for v in unique_blocks], n_val))
    val_mask = np.isin(block_ids, list(val_blocks))
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def _build_datasets(
    conf: Any,
    base_dataset: XeniumDataset,
) -> tuple[Subset, Subset | None]:
    eligible = np.arange(len(base_dataset), dtype=np.int64)
    limit_tiles = conf.data.get("limit_tiles")
    if limit_tiles is not None:
        eligible = eligible[: min(int(limit_tiles), len(base_dataset))]
        logging.info("Limited dataset to %d tiles for this run.", len(eligible))

    val_fraction = float(conf.data.get("val_block_fraction", 0.0))
    validation_conf = conf.get("validation", {})
    val_dataset: Subset | None = None
    if val_fraction > 0.0:
        local_tiles = base_dataset.tiles.iloc[eligible].reset_index(drop=True)
        local_train, local_val = _spatial_block_split(
            local_tiles,
            block_tiles=int(base_dataset.block_tiles),
            n_block_cols=int(base_dataset.n_block_cols),
            val_fraction=val_fraction,
            seed=int(conf.data.get("val_split_seed", 42)),
        )
        train_indices = eligible[local_train].tolist()
        val_indices = eligible[local_val].tolist()
        max_val_tiles = validation_conf.get("max_tiles")
        if max_val_tiles is not None and len(val_indices) > int(max_val_tiles):
            rng = random.Random(int(conf.data.get("val_split_seed", 42)))
            picked = rng.sample(range(len(val_indices)), int(max_val_tiles))
            val_indices = [val_indices[i] for i in sorted(picked)]
        val_dataset = Subset(base_dataset, val_indices)
    else:
        train_indices = eligible.tolist()

    train_dataset = Subset(base_dataset, train_indices)
    logging.info(
        "Dataset split: total=%d train=%d val=%d (val_block_fraction=%.3f).",
        len(base_dataset),
        len(train_dataset),
        len(val_dataset) if val_dataset is not None else 0,
        val_fraction,
    )
    return train_dataset, val_dataset


def _build_loaders(
    conf: Any,
    train_dataset: Subset,
    val_dataset: Subset | None,
    device: torch.device,
) -> tuple[DataLoader, DataLoader | None]:
    num_workers = int(conf.training.num_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(conf.training.batch_size),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=xenium_collate,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    validation_conf = conf.get("validation", {})
    val_loader = None
    if (
        bool(validation_conf.get("enabled", False))
        and val_dataset is not None
        and len(val_dataset) > 0
    ):
        val_workers = int(validation_conf.get("num_workers", 0))
        val_loader = DataLoader(
            val_dataset,
            batch_size=int(
                validation_conf.get("batch_size", int(conf.training.batch_size))
            ),
            shuffle=False,
            num_workers=val_workers,
            collate_fn=xenium_collate,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
            prefetch_factor=2 if val_workers > 0 else None,
        )
    return train_loader, val_loader


def _build_model(conf: Any, *, num_genes: int, device: torch.device) -> XeniumPretrainingModel:
    model = XeniumPretrainingModel(
        num_genes=num_genes,
        tile_size_px=int(conf.data.tile_size_px),
        patch_size_px=int(conf.data.patch_size_px),
        model_dim=int(conf.model.model_dim),
        feedforward_dim=int(conf.model.feedforward_dim),
        num_heads=int(conf.model.num_heads),
        encoder_pattern=str(conf.model.encoder_pattern),
        decoder_pattern=str(conf.model.decoder_pattern),
        num_decoder_hidden_layers=int(conf.model.get("num_decoder_hidden_layers", 0)),
        positional_embedding_type=str(conf.model.positional_embedding_type),
        dropout=float(conf.model.dropout),
        norm_after_encoder_decoder=bool(conf.model.norm_after_encoder_decoder),
        masking_ratio=tuple(float(v) for v in conf.model.masking_ratio),
        qv_min=conf.data.get("qv_min"),
        qv_scale=float(conf.data.get("qv_scale", 40.0)),
    ).to(device)
    logging.info("Model parameters: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
    return model


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    config: Any,
    metrics: dict[str, float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "config": OmegaConf.to_container(config, resolve=True),
            "metrics": metrics or {},
        },
        tmp_path,
    )
    tmp_path.replace(path)


def _build_optimizer_scheduler(model: torch.nn.Module, conf: Any, steps_per_epoch: int):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(conf.training.lr),
        weight_decay=float(conf.training.weight_decay),
    )
    grad_accum = max(1, int(conf.training.grad_accum_steps))
    planned_steps = steps_per_epoch * int(conf.training.epochs)
    if conf.training.max_steps is not None:
        planned_steps = min(planned_steps, int(conf.training.max_steps))
    total_updates = max(1, math.ceil(planned_steps / grad_accum))
    warmup_steps = min(int(conf.training.warmup_steps), max(0, total_updates - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_updates - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _validate_epoch(
    conf: Any,
    *,
    model: XeniumPretrainingModel,
    val_loader: DataLoader,
    checkpoints_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    no_improve: int,
) -> tuple[float, int, bool]:
    validation_conf = conf.get("validation", {})
    metrics = evaluate_xenium_model(
        model,
        val_loader,
        device=device,
        amp_dtype=amp_dtype,
        mask_seed=int(validation_conf.get("mask_seed", 1234)),
    )
    logging.info(
        "VAL epoch=%d step=%d val_loss=%.4f val_tiles=%d",
        epoch,
        global_step,
        metrics["val_loss"],
        int(metrics["val_tiles"]),
    )
    early_conf = conf.get("early_stopping", {})
    early_enabled = bool(early_conf.get("enabled", False))
    patience = max(1, int(early_conf.get("patience", 2)))
    min_delta = float(early_conf.get("min_delta", 0.0))
    if metrics["val_loss"] < best_val_loss - min_delta:
        best_val_loss = metrics["val_loss"]
        no_improve = 0
        _save_checkpoint(
            checkpoints_dir / "checkpoint_best.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            config=conf,
            metrics=metrics,
        )
        logging.info("New best validation loss %.4f.", best_val_loss)
    else:
        no_improve += 1
        logging.info(
            "Validation did not improve (best=%.4f, no_improve=%d/%d).",
            best_val_loss,
            no_improve,
            patience,
        )
    return best_val_loss, no_improve, early_enabled and no_improve >= patience


def _train_loop(
    conf: Any,
    *,
    model: XeniumPretrainingModel,
    criterion: XeniumMaskedReconstructionLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    checkpoints_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    start_epoch: int,
    global_step: int,
) -> tuple[int, int]:
    steps_per_epoch = len(train_loader)
    grad_accum = max(1, int(conf.training.grad_accum_steps))
    max_steps = conf.training.max_steps
    log_every = max(1, int(conf.training.log_every))
    save_every = int(conf.training.save_every_steps)
    validation_conf = conf.get("validation", {})
    best_val_loss = float("inf")
    no_improve = 0
    latest_checkpoint = checkpoints_dir / "checkpoint_latest.pt"
    log_accum = {"loss": 0.0, "masked": 0.0}
    log_count = 0
    log_start = time.time()
    stop_training = False
    epoch = start_epoch - 1

    for epoch in range(start_epoch, int(conf.training.epochs)):
        model.train()
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_index, raw_batch in enumerate(train_loader):
            batch = to_device(raw_batch, device)
            do_step = ((batch_index + 1) % grad_accum == 0) or (
                batch_index + 1 == steps_per_epoch
            )
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    output = model(batch)
                    loss, metrics = criterion(output)
            else:
                output = model(batch)
                loss, metrics = criterion(output)

            scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            loss_value = float(loss.detach().item())
            log_accum["loss"] += loss_value
            log_accum["masked"] += int(metrics["masked"].item())
            log_count += 1
            epoch_loss += loss_value
            epoch_steps += 1

            if do_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(conf.training.grad_clip)
                )
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % log_every == 0 or log_count >= log_every:
                    denom = max(1, log_count)
                    elapsed = max(1e-6, time.time() - log_start)
                    lr = optimizer.param_groups[0]["lr"]
                    mem = (
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    logging.info(
                        "epoch=%d step=%d loss=%.4f masked=%.1f lr=%.2e "
                        "speed=%.2fsteps/s mem=%.1fGiB",
                        epoch,
                        global_step,
                        log_accum["loss"] / denom,
                        log_accum["masked"] / denom,
                        lr,
                        log_count / elapsed,
                        mem,
                    )
                    log_accum = {"loss": 0.0, "masked": 0.0}
                    log_count = 0
                    log_start = time.time()

                if save_every > 0 and global_step % save_every == 0:
                    _save_checkpoint(
                        latest_checkpoint,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        config=conf,
                    )
                    logging.info("Saved checkpoint at step %d.", global_step)

                if max_steps is not None and global_step >= int(max_steps):
                    stop_training = True
                    if batch_index + 1 < steps_per_epoch:
                        break

        logging.info(
            "Epoch %d finished: optimizer_steps=%d avg_loss=%.4f elapsed=%.1fs.",
            epoch,
            epoch_steps // grad_accum,
            epoch_loss / max(1, epoch_steps),
            max(1e-6, time.time() - epoch_start),
        )
        _save_checkpoint(
            latest_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            config=conf,
        )

        if val_loader is not None and (
            epoch % max(1, int(validation_conf.get("every_epochs", 1))) == 0
        ):
            best_val_loss, no_improve, should_stop = _validate_epoch(
                conf,
                model=model,
                val_loader=val_loader,
                checkpoints_dir=checkpoints_dir,
                device=device,
                amp_dtype=amp_dtype,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                no_improve=no_improve,
            )
            if should_stop:
                logging.info("Early stopping at epoch %d.", epoch)
                stop_training = True
        if stop_training:
            break

    return epoch, global_step


def _setup_logging(experiment_dir: Path) -> None:
    logs_dir = experiment_dir / "logs"
    checkpoints_dir = experiment_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(logs_dir / "train.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RNA-only Xenium pretraining model.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/xe_pretraining_config.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit-tiles", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    conf = OmegaConf.load(args.config)
    for key, value in (
        ("max_steps", args.max_steps),
        ("limit_tiles", args.limit_tiles),
        ("batch_size", args.batch_size),
        ("num_workers", args.num_workers),
        ("log_every", args.log_every),
    ):
        if value is None:
            continue
        if key == "limit_tiles":
            conf.data.limit_tiles = value
        else:
            conf.training[key] = value
    if args.experiment_name is not None:
        conf.experiment.name = args.experiment_name
    if args.resume:
        conf.experiment.resume = True

    experiment_dir = _resolve_path(conf.experiment.experiments_dir) / conf.experiment.name
    _setup_logging(experiment_dir)
    OmegaConf.save(conf, experiment_dir / "config.yaml")
    set_seed(int(conf.training.seed))

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        torch.cuda.set_device(device)
        logging.info("Using %s (%s).", device, torch.cuda.get_device_name(device))
    else:
        logging.info("Using device %s.", device)

    index_dir = _resolve_path(conf.data.index_dir)
    transcript_dir = _resolve_path(conf.data.transcript_dir)
    gene_panel = _resolve_path(conf.data.gene_panel)
    gene_vocab = _load_gene_vocab(gene_panel)
    logging.info("Vocabulary: %d genes.", len(gene_vocab))

    base_dataset = XeniumDataset(
        index_dir=index_dir,
        transcript_dir=transcript_dir,
        gene_vocab=gene_vocab,
    )
    train_dataset, val_dataset = _build_datasets(conf, base_dataset)
    train_loader, val_loader = _build_loaders(conf, train_dataset, val_dataset, device)
    model = _build_model(conf, num_genes=len(gene_vocab), device=device)
    criterion = XeniumMaskedReconstructionLoss()
    optimizer, scheduler = _build_optimizer_scheduler(model, conf, len(train_loader))

    checkpoint_dir = experiment_dir / "checkpoints"
    latest_checkpoint = checkpoint_dir / "checkpoint_latest.pt"
    start_epoch, global_step = 0, 0
    if bool(conf.experiment.resume) and latest_checkpoint.is_file():
        ckpt = torch.load(latest_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        logging.info("Resumed at epoch=%d step=%d.", start_epoch, global_step)

    amp_name = str(conf.training.amp).lower()
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp_name)
    if amp_name in {"none", "fp32", "false"}:
        amp_dtype = None
    elif amp_dtype is None:
        raise ValueError(f"Unsupported amp mode {conf.training.amp!r}.")
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    epoch, global_step = _train_loop(
        conf,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints_dir=checkpoint_dir,
        device=device,
        amp_dtype=amp_dtype,
        start_epoch=start_epoch,
        global_step=global_step,
    )
    logging.info("Training finished at epoch=%d step=%d.", epoch, global_step)
    del train_loader, val_loader, base_dataset
    gc.collect()


if __name__ == "__main__":
    main()
