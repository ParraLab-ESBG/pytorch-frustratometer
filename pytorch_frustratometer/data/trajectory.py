"""Stream trajectory frames, recording validation and completion independently."""
from __future__ import annotations

import csv
import json
import logging
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import NoReturn

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..structure.trajectory import (
    TrajectoryTopology, frame_discontinuities, prepare_frame, prepare_frame_coordinates,
)

logger = logging.getLogger(__name__)
FRAME_FIELDS = ("Frame", "Time_ps", "Name", "Status", "Reason")


def trajectory_reader(path: Path):
    """Select a Biotite streaming reader from the case-insensitive file extension."""
    from biotite.structure.io.xtc import XTCFile
    from biotite.structure.io.dcd import DCDFile

    readers = {".xtc": XTCFile, ".dcd": DCDFile}
    if path.suffix.lower() not in readers:
        raise ValueError("Trajectory input requires an .xtc or .dcd file")
    return readers[path.suffix.lower()]


def frame_name(index: int) -> str:
    """Return a collision-free frame name based on its original zero-based index."""
    return f"frame_{index:012d}"


def write_json_atomic(path: Path, value: dict) -> None:
    """Publish a small metadata document only after its contents are complete."""
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


class TrajectoryDataset(IterableDataset):
    """Read one XTC or DCD sequentially, stopping at the first invalid frame.

    A single-process consumer owns the log and manifest. Each run calculates all
    selected frames and records completion only after publishing its shards.
    """

    def __init__(self, trajectory: Path, topology: TrajectoryTopology, coefficients,
                 output: Path, dtype: torch.dtype = torch.float32,
                 start: int = 0, stop: int | None = None, stride: int = 1,
                 pbc: str = "none", skip_bond_check: bool = False):
        """Store immutable settings; frame coordinates are never cached."""
        super().__init__()
        if start < 0 or stride < 1 or (stop is not None and stop <= start):
            raise ValueError("Frame selection requires start >= 0, stride >= 1, and stop > start")
        if pbc not in ("unwrap", "none"):
            raise ValueError(f"Unknown trajectory PBC mode: {pbc}")
        self.trajectory, self.topology, self.coefficients = trajectory, topology, coefficients
        self.output, self.dtype = output, dtype
        self.start, self.stop, self.stride, self.pbc = start, stop, stride, pbc
        self.counts = dict(selected=0, calculated=0, failed=0)
        self.skip_bond_check = skip_bond_check
        self.log_path = output / f"{trajectory.stem}.pdb.frames.log"
        self.manifest_path = output / "frames.tsv"
        self._log = None
        self._manifest = None

    def warning(self, message: str) -> None:
        """Send an identical warning to stderr and the persistent trajectory log."""
        logger.warning(message)
        self._log.write(f"WARNING {message}\n")
        self._log.flush()

    def record(self, index: int, time_ps: float | None, status: str, reason: str = "") -> None:
        """Append an outcome using original frame indices and simulation times."""
        with self.manifest_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle, delimiter="\t", lineterminator="\n").writerow(
                (index, "" if time_ps is None else time_ps, frame_name(index), status, reason))

    def mark_calculated(self, index: int, time_ps: float | None) -> None:
        """Record a calculated frame after its output publication succeeds."""
        self.counts["calculated"] += 1
        self.record(index, time_ps, "calculated")

    def fail_frame(self, index: int, time_ps: float | None, reason: str) -> NoReturn:
        """Record the first invalid frame and stop, preserving committed shard results."""
        message = f"Invalid frame={index} time_ps={time_ps} pbc={self.pbc}: {reason}"
        self.counts["failed"] += 1
        self.record(index, time_ps, "failed", reason)
        logger.error(message)
        self._log.write(f"ERROR {message}\n")
        self._log.flush()
        raise ValueError(message)

    def __iter__(self):
        """Stream selected frames with bounded coordinate memory and explicit validation."""
        if get_worker_info() is not None:
            raise RuntimeError("TrajectoryDataset requires num_workers=0")
        reader = trajectory_reader(self.trajectory)
        is_dcd = self.trajectory.suffix.lower() == ".dcd"
        format_name = self.trajectory.suffix[1:].upper()

        self.output.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8") as log, \
                self.manifest_path.open("w", encoding="utf-8", newline="") as manifest:
            self._log, self._manifest = log, manifest
            policy = "skipped" if self.skip_bond_check else "accepted in [1.2, 1.8] Angstrom"
            log.write(f"# {self.trajectory}\n# PBC={self.pbc}; backbone bond-length checks {policy}\n")
            csv.writer(manifest, delimiter="\t", lineterminator="\n").writerow(FRAME_FIELDS)
            manifest.flush()
            try:
                for message in self.topology.breaks:
                    self.warning(message)
                for r, mask in zip(self.topology.residues, self.topology.prot.atom_mask):
                    generated = [name for slot, name in ((3, "CB"), (4, "O"))
                                 if not mask[slot] and not (name == "CB" and
                                     self.topology.prot.aatype[r["ResidueIndex"]] == 5)]
                    if generated:
                        self.warning(f"{r}: generating missing atoms per frame: {','.join(generated)}")
                # Validate unfiltered atom count before applying the cached atom selection.
                with closing(reader.read_iter(str(self.trajectory), start=0, stop=1)) as probe:
                    first = next(probe, None)
                    if first is None:
                        raise ValueError(f"{format_name} trajectory contains no frames")
                    if len(first[0]) != self.topology.atom_count:
                        raise ValueError(f"Topology has {self.topology.atom_count} atoms but {format_name} has {len(first[0])}")
                    del first
                with closing(reader.read_iter(
                    str(self.trajectory), start=self.start, stop=self.stop, step=1 if is_dcd else self.stride,
                    atom_i=self.topology.atom_indices,
                )) as frames:
                    for ordinal, (coordinates, box, time_ps) in enumerate(frames):
                        if is_dcd and ordinal % self.stride:
                            continue
                        index = self.start + ordinal * (1 if is_dcd else self.stride)
                        time_ps = None if time_ps is None else float(time_ps)
                        self.counts["selected"] += 1
                        if time_ps is not None and not np.isfinite(time_ps):
                            self.fail_frame(index, time_ps, "Nonfinite simulation time")
                        try:
                            coords = prepare_frame_coordinates(self.topology, coordinates, box, self.pbc)
                        except ValueError as exc:
                            self.fail_frame(index, time_ps, str(exc))
                        issues = frame_discontinuities(coords, self.topology.pairs,
                                                       check_bond_lengths=not self.skip_bond_check)
                        if issues:
                            reason = "\n".join(f"  {issue}" for issue in issues)
                            if np.isfinite(coords).all():
                                reason = (
                                    "Backbone bond-length check failed.\n"
                                    "Discontinuities may be caused by periodic boundary conditions (PBC). "
                                    "Correct the periodic images to make the protein whole, or use "
                                    "--trajectory-pbc unwrap for a single connected protein chain.\n"
                                    "To calculate with the supplied geometry without checking bond lengths, "
                                    "use --skip-bond-check. This does not repair discontinuities.\n"
                                    + reason
                                )
                            self.fail_frame(index, time_ps, reason)
                        started = perf_counter()
                        item = prepare_frame(self.topology, coords, self.coefficients, self.dtype)
                        if item["edge_index"].shape[-1] == 0:
                            self.fail_frame(index, time_ps, "No residue contacts found within the configured cutoff")
                        item.update(structure_file=str(self.output / f"{frame_name(index)}.pdb"),
                                    frame_index=torch.tensor(index),
                                    time_ps=torch.tensor(float("nan") if time_ps is None else time_ps,
                                                         dtype=torch.float64),
                                    load_time_sec=torch.tensor(perf_counter() - started))
                        yield item
                if self.counts["selected"] == 0:
                    raise ValueError("Frame selection contains no frames")
            finally:
                log.flush()
                self._log, self._manifest = None, None


class TrajectoryBatchDataset(IterableDataset):
    """Stream bounded frame lists for a DataLoader with automatic batching disabled."""

    def __init__(self, frames: TrajectoryDataset, batch_size: int):
        """Retain the frame source and explicit iterator ownership for error cleanup."""
        super().__init__()
        if batch_size < 1:
            raise ValueError("Trajectory batch size must be positive")
        self.frames, self.batch_size = frames, batch_size
        self._iterator = None

    def __iter__(self):
        """Create one sequential batch stream without workers or frame lookahead."""
        if get_worker_info() is not None:
            raise RuntimeError("TrajectoryBatchDataset requires num_workers=0")
        if self._iterator is not None:
            raise RuntimeError("Trajectory batch iterator is already active")
        self._iterator = self._batches()
        return self._iterator

    def _batches(self):
        """Yield consecutive frames in fixed-size batches, including the final partial batch."""
        with closing(iter(self.frames)) as frames:
            items = []
            for item in frames:
                items.append(item)
                if len(items) == self.batch_size:
                    yield items
                    items = []
            if items:
                yield items

    def close(self) -> None:
        """Close active batch and trajectory readers, including on Trainer interruption."""
        if self._iterator is not None:
            self._iterator.close()
            self._iterator = None


def ordered_frame_records(path: Path) -> list[dict]:
    """Read compact frame metadata in original order, never loading prediction arrays."""
    with path.open(encoding="utf-8", newline="") as handle:
        return sorted(csv.DictReader(handle, delimiter="\t"), key=lambda row: int(row["Frame"]))


def finalize_manifest(path: Path) -> None:
    """Order batched completion and failure records deterministically."""
    records = ordered_frame_records(path)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)
