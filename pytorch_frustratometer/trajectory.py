"""Single-device trajectory execution and frame-aware result publication."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
from dataclasses import fields, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from lightning.pytorch import LightningModule, Trainer
from torch.utils.data import DataLoader

from .data.dataset import collate_frustratometer
from .data.trajectory import (
    TrajectoryBatchDataset, TrajectoryDataset, finalize_manifest, write_json_atomic,
    trajectory_reader,
)
from .structure.trajectory import load_trajectory_topology
from .data.trajectory_shards import TrajectoryShardWriter, require_shard_backend
from .utils.density import compute_residue_densities

logger = logging.getLogger(__name__)


def _archive_run(output: Path, shards: Path) -> None:
    """Preserve a previous run, rebasing its metadata to relocated shard files."""
    relocations = []
    if shards.exists() and output.resolve() not in shards.parents and any(shards.iterdir()):
        archived_shards = shards.with_name(f"{shards.name}.previous_{uuid4().hex}")
        shards.rename(archived_shards)
        relocations.append((shards, archived_shards))
    if not output.exists() or not any(output.iterdir()):
        return
    archived_output = output.with_name(f"{output.name}.previous_{uuid4().hex}")
    output.rename(archived_output)
    relocations.append((output.resolve(), archived_output.resolve()))
    metadata_path = archived_output / "trajectory.json"
    if not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "ShardDirectory" in metadata:
        previous = Path(metadata["ShardDirectory"])
        if not previous.is_absolute():
            previous = (output / previous).resolve()
        for source, destination in relocations:
            if previous == source or source in previous.parents:
                previous = destination / previous.relative_to(source)
                break
        metadata["ShardDirectory"] = os.path.relpath(previous, archived_output)
        write_json_atomic(metadata_path, metadata)


def _input_identity(path: Path, checksum: bool = False) -> dict:
    """Describe an input without reading a potentially huge XTC into memory."""
    stat = path.stat()
    result = {"Path": str(path.resolve()), "Size": stat.st_size, "Mtime_ns": stat.st_mtime_ns}
    if checksum:
        with path.open("rb") as handle:
            result["SHA256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def _validate_execution(accelerator: str, devices: str, strategy: str) -> None:
    """Reject unsupported launch modes while leaving device selection to Trainer."""
    if devices not in ("auto", "1") or strategy not in ("auto", "single_device"):
        raise ValueError("Trajectory v1 requires --devices 1 (or auto) and a single-device strategy")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Distributed trajectory launchers are not supported in v1")
    if accelerator not in ("auto", "cpu", "gpu", "cuda", "mps"):
        raise ValueError("Trajectory v1 supports a single CPU or GPU")


def _calculate_frame_batch(model, batch: dict, energy_function: str) -> dict:
    """Evaluate a frame batch, preparing the density fields required by MJ."""
    if energy_function == "mj":
        batch["residue_density"], batch["burial_density"], _ = compute_residue_densities(
            batch["atom_positions"], batch["aa_type"], batch["seq_mask"], batch["hetatm"],
            batch["residue_index"], batch["distance"], model.coefficients,
            chain_index=batch["chain_index"], edge_index=batch["edge_index"], dtype=model._dtype,
        )
    return model(batch)


class TrajectoryPredictor(LightningModule):
    """Use Lightning prediction without invoking static structure output hooks."""

    def __init__(self, model, dataset: TrajectoryDataset, writer: TrajectoryShardWriter,
                 energy_function: str):
        """Register the scientific model and bounded trajectory output writer."""
        super().__init__()
        self.model, self.dataset, self.writer = model, dataset, writer
        self.energy_function = energy_function

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        """Move calculation tensors through Lightning while keeping frame metadata on CPU."""
        batch = dict(batch)
        metadata = {key: batch.pop(key) for key in ("frame_index", "time_ps", "load_time_sec")}
        if device.type == "mps":
            batch = {key: value.float() if isinstance(value, torch.Tensor)
                     and value.dtype == torch.float64 else value for key, value in batch.items()}
        return {**super().transfer_batch_to_device(batch, device, dataloader_idx), **metadata}

    def predict_step(self, dataloader_iter) -> None:
        """Consume one batch without Lightning prefetching the next possibly invalid frame.

        Lightning's iterator-based prediction hook requires explicit fetching and
        device transfer. Its standard transfer hook still owns tensor movement.
        Prediction arrays are written immediately and never returned to Trainer.
        """
        from .frustratometer import Frustratometer3

        batch, _, dataloader_idx = next(dataloader_iter)
        batch = self.transfer_batch_to_device(batch, self.device, dataloader_idx)
        result = _calculate_frame_batch(self.model, batch, self.energy_function)
        if self.energy_function == "mj":
            result = {key.replace("mj", "mutational", 1): value for key, value in result.items()}
        records = Frustratometer3.iter_shard_features(self.model, batch, result)
        metadata = zip(batch["frame_index"], batch["time_ps"], strict=True)
        for (frame_index, time), (entry, features, length) in zip(metadata, records, strict=True):
            time_ps = float(time)
            residues = self.dataset.topology.residues
            features.update(Trajectory=self.dataset.trajectory.stem, Frame=int(frame_index),
                            Time_ps=None if math.isnan(time_ps) else time_ps,
                            ResidueIndex=np.arange(length, dtype=np.int64),
                            InsCode=np.array([residue["InsCode"] for residue in residues]),
                            Res=np.array([residue["Res"] for residue in residues]),
                            ChainRes=np.array([residue["ChainRes"] for residue in residues]))
            for mode in ("mutational", "configurational"):
                if f"{mode}_edge_index" not in features:
                    continue
                edges = features[f"{mode}_edge_index"].numpy()
                for side in ("1", "2"):
                    for column in ("Res", "ChainRes"):
                        features[f"{mode}_{column}{side}"] = features[column][edges[int(side) - 1]]
            self.writer.add(entry, features, length)
        if self.logger is not None:
            self.logger.log_metrics(self.dataset.counts, step=self.dataset.counts["calculated"])


def discover_trajectories(source: Path) -> list[Path]:
    """Select immediate XTC/DCD files in filename order, rejecting ambiguous stems."""
    paths = (sorted((p for p in source.iterdir() if p.is_file() and
                     p.suffix.lower() in (".xtc", ".dcd")), key=lambda p: p.name)
             if source.is_dir() else [source])
    if not paths:
        raise ValueError(f"No XTC or DCD trajectories found in {source}")
    stems, resolved = set(), set()
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in (".xtc", ".dcd"):
            raise ValueError(f"Trajectory requires an existing .xtc or .dcd file: {path}")
        if path.stem in stems or path.resolve() in resolved:
            raise ValueError(f"Duplicate trajectory file or filename stem: {path}")
        stems.add(path.stem)
        resolved.add(path.resolve())
    return paths


def trajectory_destinations(paths: list[Path], output: Path, shards: Path | None,
                            force: bool) -> list[Path | None]:
    """Preflight every batch destination before any calculation or archiving."""
    destinations = []
    custom = []
    for path in paths:
        metadata = (output / path.stem).resolve()
        selected = shards / path.stem if shards is not None and len(paths) > 1 else shards
        shard = (selected if selected is not None else metadata / "shards").resolve()
        if shard == metadata or shard in metadata.parents:
            raise ValueError("The shard directory must not equal or contain the trajectory metadata directory")
        pair = (metadata, shard)
        for previous in destinations:
            if any(a == b or a in b.parents or b in a.parents for a in pair for b in previous):
                raise ValueError("Trajectory output destinations overlap")
        for directory in pair:
            if directory.exists() and (not directory.is_dir() or (any(directory.iterdir()) and not force)):
                raise ValueError(f"Trajectory output directory is nonempty or not a directory: {directory}")
        destinations.append(pair)
        custom.append(selected)
    return custom


def run_trajectory(*, trajectory: Path, topology_path: Path, coefficients, output_dir: Path,
                   chain: str | None, pbc: str, start: int, stop: int | None, stride: int,
                   dtype: torch.dtype, batch_size: int, accelerator: str, devices: str,
                   strategy: str, force: bool, scratch_dir: str | None,
                   energy_function: str, use_c_rand: bool, write_pdb: bool,
                   draw_figure: bool, write_pymol: bool, write_mvsj: bool,
                   render_structure: bool, image_formats: tuple, verbose: bool,
                   use_wandb: bool = False, wandb_project: str = "frustratometer",
                   wandb_run_name: str | None = None, wandb_offline: bool = False,
                   shard_output: Path | None = None, shard_format: str = "parquet",
                   shard_size: int = 200, shard_size_large: int = 16,
                   skip_bond_check: bool = False) -> Path:
    """Execute bounded frame batches and finalize only successfully published results."""
    from .frustratometer import Frustratometer3

    if batch_size < 1:
        raise ValueError("Trajectory batch size must be positive")
    if shard_format not in ("parquet", "hdf5"):
        raise ValueError("Trajectory output requires parquet or hdf5")
    if shard_size < 1 or shard_size_large < 1:
        raise ValueError("Trajectory shard sizes must be positive")
    if write_pdb:
        raise ValueError("Trajectory input does not support PDB exports")
    if draw_figure or write_pymol or write_mvsj or render_structure:
        raise ValueError("Trajectory input does not support plots or visualization exports")
    if scratch_dir not in (None, ""):
        raise ValueError("Trajectory shards are published on the destination filesystem; --scratch-dir is unsupported (omit it or pass an empty string)")
    modes = [coefficients.mode] if isinstance(coefficients.mode, str) else coefficients.mode
    if "smooth" in modes:
        raise ValueError("Trajectory binary output does not support smooth mode")
    if coefficients.run_dmfs and (energy_function != "awsem" or list(modes) != ["singleresidue"]):
        raise ValueError("Trajectory --save-mutations requires AWSEM singleresidue mode only; pairwise mutation exports are unsupported")
    if energy_function not in ("awsem", "mj"):
        raise ValueError(f"Unsupported energy function: {energy_function}")
    if pbc not in ("unwrap", "none"):
        raise ValueError(f"Unsupported trajectory PBC mode: {pbc}")
    if coefficients.max_len is not None:
        raise ValueError("Trajectory input does not support max_len truncation or padding")
    if start < 0 or stride < 1 or (stop is not None and stop <= start):
        raise ValueError("Frame selection requires start >= 0, stride >= 1, and stop > start")
    if energy_function == "mj":
        modes = [coefficients.mode] if isinstance(coefficients.mode, str) else coefficients.mode
        if any(mode not in ("mutational", "all") for mode in modes):
            raise ValueError("MJ supports mutational mode only")
        coefficients = replace(coefficients, mode="mutational")
    trajectory_reader(trajectory)
    require_shard_backend(shard_format)
    _validate_execution(accelerator, devices, strategy)
    output = output_dir / trajectory.stem
    shards = (shard_output if shard_output is not None else output / "shards").resolve()
    if shards == output.resolve() or shards in output.resolve().parents:
        raise ValueError("The shard directory must not equal or contain the trajectory metadata directory")
    for directory in (output, shards):
        if directory.exists() and any(directory.iterdir()) and not force:
            raise ValueError(f"Trajectory output directory is nonempty; use --force or a new directory: {directory}")
    topology = load_trajectory_topology(topology_path, chain, pbc)
    settings = {f.name: (getattr(coefficients, f.name).tolist()
                         if isinstance(getattr(coefficients, f.name), torch.Tensor)
                         else getattr(coefficients, f.name)) for f in fields(coefficients)}
    options = dict(dtype=str(dtype), energy_function=energy_function, use_c_rand=use_c_rand,
                   shard_format=shard_format, shard_size=shard_size, shard_size_large=shard_size_large,
                   skip_bond_check=skip_bond_check)
    import biotite
    metadata = {"Schema": 2, "Topology": _input_identity(topology_path, checksum=True),
                "Trajectory": _input_identity(trajectory), "Coefficients": settings,
                "Options": options, "Chain": chain, "PBC": pbc,
                "Biotite": biotite.__version__, "Torch": str(torch.__version__),
                "ShardDirectory": os.path.relpath(shards, output.resolve()),
                "Selection": {"Start": start, "Stop": stop, "Stride": stride}}
    signature = uuid4().hex
    metadata["Signature"] = signature
    metadata_path = output / "trajectory.json"
    if force:
        _archive_run(output, shards)
    output.mkdir(parents=True, exist_ok=True)
    dataset = TrajectoryDataset(trajectory, topology, coefficients, output,
                                dtype, start, stop, stride, pbc, skip_bond_check=skip_bond_check)
    shard_writer = TrajectoryShardWriter(shards, signature, shard_format,
                                         shard_size_large if len(topology.residues) > 500 else shard_size,
                                         dataset.mark_calculated, coefficients=coefficients)
    metadata.update(Status="in_progress")
    write_json_atomic(metadata_path, metadata)
    with (output / "residues.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(topology.residues[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(topology.residues)
    wandb_logger = None
    batches = TrajectoryBatchDataset(dataset, batch_size)
    try:
        if energy_function == "mj":
            from .algorithm.mj import MJFrustratometer
            model = MJFrustratometer(coefficients, dtype=dtype)
            model.use_c_rand = use_c_rand
        else:
            model = Frustratometer3(coefficients, dtype=dtype, write_pdb=write_pdb,
                                   draw_figure=draw_figure, write_pymol=write_pymol,
                                   write_mvsj=write_mvsj, render_structure=render_structure,
                                   image_formats=image_formats, verbose=verbose)
            model.awsem.use_c_rand = use_c_rand
        if use_wandb:
            from lightning.pytorch.loggers import WandbLogger
            wandb_logger = WandbLogger(project=wandb_project, name=wandb_run_name, offline=wandb_offline)
        trainer = Trainer(
            accelerator="gpu" if accelerator == "cuda" else accelerator,
            devices=1, strategy="auto", logger=wandb_logger or False,
            enable_model_summary=False, enable_checkpointing=False,
            use_distributed_sampler=False,
        )
        device = trainer.strategy.root_device
        if device.type == "mps" and (dtype == torch.float64 or use_c_rand):
            raise ValueError("MPS trajectories require float32 and do not support --use-c-rand")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        metadata["Device"] = str(device)
        write_json_atomic(metadata_path, metadata)
        if wandb_logger is not None:
            wandb_logger.log_hyperparams(metadata)
        dataloader = DataLoader(batches, batch_size=None, num_workers=0,
                                collate_fn=collate_frustratometer)
        predictor = TrajectoryPredictor(model, dataset, shard_writer, energy_function)
        trainer.predict(predictor, dataloaders=dataloader, return_predictions=False)
        if trainer.interrupted:
            raise RuntimeError("Trajectory prediction was interrupted")
        batches.close()
        shard_writer.finalize()
        finalize_manifest(dataset.manifest_path)
        metadata["Status"] = "complete"
        metadata["Counts"] = dataset.counts
        write_json_atomic(metadata_path, metadata)
    except BaseException as exc:
        batches.close()
        metadata["Status"] = "failed"
        metadata["Error"] = str(exc) or type(exc).__name__
        metadata["Counts"] = dataset.counts
        write_json_atomic(metadata_path, metadata)
        if dataset.manifest_path.exists():
            finalize_manifest(dataset.manifest_path)
        if dataset.log_path.exists() and not dataset.counts["failed"]:
            with dataset.log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"ERROR {metadata['Error']}\n")
        raise
    finally:
        batches.close()
        if dataset.log_path.exists():
            with dataset.log_path.open("a", encoding="utf-8") as handle:
                handle.write("SUMMARY " + " ".join(f"{key}={value}" for key, value in dataset.counts.items()) + "\n")
        if wandb_logger is not None:
            wandb_logger.finalize("success" if metadata["Status"] == "complete" else "failed")
    logger.info("Trajectory completed: %s", dataset.counts)
    print(f"[Trajectory] {dataset.counts['calculated']} calculated, "
          f"{dataset.counts['failed']} failed; "
          f"output: {output}", flush=True)
    return output
