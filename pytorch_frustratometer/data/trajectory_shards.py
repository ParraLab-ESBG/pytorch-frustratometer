"""Atomic multi-mode shard groups and trajectory publication records."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from .shard_formats import HDF5ShardWriter, ParquetShardWriter, _arr
from .trajectory import write_json_atomic


def resolve_shard_directory(results_dir: Path, metadata: dict) -> Path:
    """Resolve portable shard metadata; legacy absolute paths select local shards."""
    recorded = Path(metadata["ShardDirectory"])
    directory = results_dir / ("shards" if recorded.is_absolute() else recorded)
    if not directory.is_dir():
        raise FileNotFoundError(f"Trajectory shard directory does not exist: {directory}")
    return directory


def _trajectory_rows(table: "pd.DataFrame", mode: str,
                     records: dict[str, tuple[dict, int]]) -> "pd.DataFrame":
    """Add frame metadata to upstream rows using their preserved within-entry order.

    Author residue numbers may repeat. Row counts and cached tensor indices,
    rather than residue-number joins, establish insertion-aware identities.
    """
    if mode not in ("singleresidue", "singleresidue_mutations", "mutational", "configurational", "repair"):
        raise ValueError(f"Unsupported trajectory table: {mode}")
    pairwise = mode in ("mutational", "configurational")
    scan = mode == "singleresidue_mutations"
    sides = ("1", "2") if pairwise else (() if mode == "repair" else ("",))
    columns = {"Trajectory": np.empty(len(table), dtype=object),
               "Frame": np.empty(len(table), dtype=np.int64),
               "Time_ps": np.empty(len(table), dtype=np.float64)}
    for side in sides:
        columns[f"ResidueIndex{side}"] = np.empty(len(table), dtype=np.int64)
        columns[f"InsCode{side}"] = np.empty(len(table), dtype=object)
    scientific = ("DensityRes", "DensityRes1", "DensityRes2", "NativeEnergy",
                  "DecoyEnergy", "SDEnergy", "FrstIndex", "MutantEnergy", "ScanFrstIndex")
    grouped = table.groupby("entry", sort=False, dropna=False).indices
    unknown = set(grouped) - set(records)
    if unknown:
        raise ValueError(f"Unknown trajectory entries in {mode} table: {unknown}")
    for entry, (record, length) in records.items():
        if mode == "repair":
            present = record.get("repair_log") is not None or record.get("repair_map") is not None
        else:
            output_key = f"{mode}_FrstIndex" if pairwise else ("ScanFrstIndex" if scan else "FrstIndex")
            present = record.get(output_key) is not None
        if not present:
            if entry in grouped:
                raise ValueError(f"Unexpected trajectory entry for {mode}: {entry}")
            continue
        rows = grouped.get(entry, np.empty(0, dtype=np.int64))
        if pairwise:
            edges = _arr(record, f"{mode}_edge_index")
            if (edges is None or edges.ndim != 2 or edges.shape[0] != 2
                    or not np.issubdtype(edges.dtype, np.integer)
                    or np.any(edges < 0) or np.any(edges >= length)):
                raise ValueError(f"Invalid trajectory contact indices for {entry}: {mode}")
            expected = edges.shape[1]
        else:
            expected = 1 if mode == "repair" else length * (20 if scan else 1)
        if len(rows) != expected:
            raise ValueError(f"Trajectory row count mismatch for {entry}: {mode}, "
                             f"expected {expected}, got {len(rows)}")
        for key in scientific:
            source = f"{mode}_{key}" if pairwise else key
            if len(rows) and key in table and _arr(record, source) is None:
                raise ValueError(f"Missing scientific field {source} for {entry}: {mode}")
        columns["Trajectory"][rows] = record["Trajectory"]
        columns["Frame"][rows] = record["Frame"]
        columns["Time_ps"][rows] = np.nan if record["Time_ps"] is None else record["Time_ps"]
        for key in ("ResidueIndex", "InsCode") if sides else ():
            values = _arr(record, key)
            if values is None or values.shape != (length,):
                raise ValueError(f"Invalid {key} mapping for trajectory entry {entry}")
            for side in sides:
                selected = values[edges[int(side) - 1]] if pairwise else (
                    np.repeat(values, 20) if scan else values)
                columns[f"{key}{side}"][rows] = selected
    result = table.copy()
    for name, values in columns.items():
        result[name] = values
    return result


class _TrajectoryParquetWriter(ParquetShardWriter):
    """Enrich trajectory rows before delegating serialization to upstream Parquet."""

    def __init__(self, records: dict[str, tuple[dict, int]], **kwargs):
        """Store frame mappings for the current bounded shard group."""
        self._frame_records = records
        super().__init__(**kwargs)

    def _write_shard(self, df: "pd.DataFrame", path: Path, mode: str) -> None:
        """Keep string schemas consistent even for empty contact tables."""
        table = _trajectory_rows(df, mode, self._frame_records)
        for name in table.columns:
            if name in ("entry", "Trajectory") or name.startswith(("ChainRes", "InsCode")):
                table[name] = table[name].astype("string")
        super()._write_shard(table, path, mode)


class _TrajectoryHDF5Writer(HDF5ShardWriter):
    """Enrich trajectory rows before delegating serialization to upstream HDF5."""

    def __init__(self, records: dict[str, tuple[dict, int]], **kwargs):
        """Store frame mappings for the current bounded shard group."""
        self._frame_records = records
        super().__init__(**kwargs)

    def _write_shard(self, df: "pd.DataFrame", path: Path, mode: str) -> None:
        """Use upstream PyTables-compatible string and coefficient handling."""
        super()._write_shard(_trajectory_rows(df, mode, self._frame_records), path, mode)


def require_shard_backend(fmt: str) -> None:
    """Fail with installation instructions before mutating an existing run."""
    if fmt == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise ImportError("Parquet trajectory output requires pyarrow; install with: python -m pip install pyarrow") from exc
    elif fmt == "hdf5":
        try:
            import tables  # noqa: F401
            import h5py  # noqa: F401 -- upstream embeds coefficients as an HDF5 attribute
        except ImportError as exc:
            raise ImportError("HDF5 trajectory output requires tables and h5py; install with: python -m pip install tables h5py") from exc
    else:
        raise ValueError("Trajectory shards require parquet or hdf5")


def committed_groups(directory: Path, signature: str | None = None) -> list[tuple[Path, dict]]:
    """Read only atomically published groups, rejecting missing or incompatible data."""
    groups = []
    seen = set()
    for path in sorted(directory.glob("group_*")):
        if not path.is_dir():
            continue
        marker = path / "complete.json"
        if not marker.is_file():
            raise ValueError(f"Incomplete published trajectory shard group: {path}")
        data = json.loads(marker.read_text(encoding="utf-8"))
        if signature is not None and data["Signature"] != signature:
            raise ValueError(f"Incompatible trajectory shards at {path}; use --force or a new directory")
        for name in data["Files"]:
            if not (path / name).is_file():
                raise ValueError(f"Missing committed trajectory shard: {path / name}")
        indices = [frame["Frame"] for frame in data["Frames"]]
        if len(indices) != len(set(indices)) or seen.intersection(indices):
            raise ValueError(f"Duplicate committed trajectory frames at {path}")
        seen.update(indices)
        groups.append((path, data))
    return groups


class TrajectoryShardWriter:
    """Buffer frame records and publish all modes together by directory rename.

    Hidden pending groups are never considered complete. Each published group
    contains ordinary upstream per-mode shards, metadata and a completion record.
    """

    def __init__(self, directory: Path, signature: str, fmt: str, capacity: int,
                 on_commit: Callable[[int, float | None], None], coefficients=None):
        """Start a new run in an empty directory; existing results are never resumed."""
        if fmt not in ("parquet", "hdf5") or capacity < 1:
            raise ValueError("Trajectory shards require parquet/hdf5 and a positive shard size")
        require_shard_backend(fmt)
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Trajectory shard directory is nonempty; use --force or a new directory: {directory}")
        self.directory, self.signature, self.fmt = directory, signature, fmt
        self.capacity, self.on_commit = capacity, on_commit
        self.coefficients = coefficients
        self.pending: list[tuple[str, dict, int]] = []
        directory.mkdir(parents=True, exist_ok=True)
        self._published_frames: set[int] = set()
        self.next_group = 0

    def add(self, entry: str, features: dict, length: int) -> None:
        """Buffer one frame's tabular fields, committing at the frame limit."""
        index = features["Frame"]
        if index in self._published_frames or any(record[1]["Frame"] == index for record in self.pending):
            raise ValueError(f"Trajectory frame {index} was supplied twice")
        if any(record[0] == entry for record in self.pending):
            raise ValueError(f"Trajectory entry {entry} was supplied twice in one shard group")
        self.pending.append((entry, {key: value for key, value in features.items() if key != "X"}, length))
        if len(self.pending) >= self.capacity:
            self.finalize()

    def finalize(self) -> None:
        """Publish the pending complete group; propagate every serialization error."""
        if not self.pending:
            return
        staging = self.directory / f".pending_{uuid4().hex}"
        records = {entry: (features, length) for entry, features, length in self.pending}
        writer_type = _TrajectoryParquetWriter if self.fmt == "parquet" else _TrajectoryHDF5Writer
        writer = writer_type(records, output_dir=staging, coefficients=self.coefficients,
                             shard_size=self.capacity, shard_size_large=self.capacity)
        for entry, features, length in self.pending:
            writer.add(entry, features, length)
        writer.finalize()
        extension = ".parquet" if self.fmt == "parquet" else ".h5"
        tables = sorted(path.name for path in staging.iterdir()
                        if path.is_file() and path.name.startswith("shard_") and path.suffix == extension)
        if not tables:
            raise ValueError("Trajectory calculation produced no supported result tables")
        frames = [{"Frame": features["Frame"], "Time_ps": features["Time_ps"]}
                  for _, features, _ in self.pending]
        write_json_atomic(staging / "complete.json", {
            "Signature": self.signature, "Format": self.fmt,
            "Frames": frames, "Tables": tables, "Files": tables + ["metadata.json"],
        })
        destination = self.directory / f"group_{self.next_group:08d}"
        staging.rename(destination)
        self.next_group += 1
        self._published_frames.update(frame["Frame"] for frame in frames)
        self.pending.clear()
        for frame in frames:
            self.on_commit(frame["Frame"], frame["Time_ps"])
