"""Generic shard-writer interface for large-scale frustration precomputation.

Four concrete formats are supported:

    parquet   — per-mode Parquet files; default, best for downstream analysis
    hdf5      — per-mode HDF5 files via pandas/PyTables (requires ``pip install tables``)
    h5native  — native h5py; one file per shard, one group per protein, N-D arrays at true shape

Factory::

    writer = make_shard_writer("parquet", output_dir="/path/to/shards",
                               shard_size=200, rank=0, world_size=4)
    for entry, features, length in stream:
        writer.add(entry, features, length)
    writer.finalize()

Schema (parquet / hdf5) — ASCII column names
---------------------------------------------
singleresidue         : entry, Res, ChainRes, AA, DensityRes, NativeEnergy, DecoyEnergy, SDEnergy, FrstIndex, FrstState
singleresidue_mutations: entry, Res, ChainRes, AA_native, AA_mutant, NativeEnergy, MutantEnergy, ScanFrstIndex, ScanFrstState
mutational            : entry, Res1, Res2, ChainRes1, ChainRes2, AA1, AA2, DensityRes1, DensityRes2, NativeEnergy, DecoyEnergy, SDEnergy, Welltype, FrstIndex, FrstState
configurational       : (same columns as mutational)
structure             : entry, Res, ChainRes, AA, x_N, y_N, z_N, x_CA, y_CA, z_CA, x_C, y_C, z_C, x_CB, y_CB, z_CB, x_O, y_O, z_O
                        [, x_SC, y_SC, z_SC when save_sidechain_centroid=True]
                        (written only when save_structure=True; atom_positions[L, ≥5, 3] expected in features)
repair                : entry, repair_log, repair_map  (one row per protein; empty strings when no repairs were made)

Shard filenames
---------------
shard_{mode}_{bucket}[_rank{r}]_{idx:04d}.{ext}
  mode   = singleresidue | mutational | configurational
  bucket = normal | large
  ext    = parquet | h5
"""

from __future__ import annotations

import gc
import json
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Literal

import numpy as np

_PAIRWISE_MODES = ("mutational", "configurational")
_MODES = ("singleresidue",) + _PAIRWISE_MODES
_DMFS_MODES = ("mutational_dmfs", "configurational_dmfs")
_ALL_MODES = _MODES + ("singleresidue_mutations",) + _DMFS_MODES + ("structure", "repair")

# Decimal digits retained for each table's float columns, shared by every shard
# format so the three writers cannot drift apart. A mode absent here is stored
# losslessly.
#
# The DMFS mutation-scan tables are ~99% of the bytes written, and they are
# float32 — on which general-purpose codecs achieve almost nothing, because the
# entropy sits in mantissa bits no dictionary coder can model. Measured on a
# real shard, lzf stored FrstIndex in 1570 kB from a 1565 kB array, i.e. very
# slightly LARGER than raw; gzip alone reaches only 1.13x. What actually shrinks
# this data is reducing precision to what the numbers mean, then compressing.
#
# Digits per mode are chosen against each mode's own reproducibility:
#   * configurational is sampled, so repeat runs with different seeds already
#     disagree by ~0.008 (worst case ~0.027) at the 100k-decoy default. 3
#     digits puts quantization ~30x below that noise floor — the discarded
#     digits do not survive recomputing the value anyway.
#   * mutational is enumerated and therefore exactly reproducible, so nothing
#     masks an error introduced here; it gets 4 digits. That is still an order
#     below the 3 decimals that both references express (FrustratometeR's
#     FrustrationData files and the LAMMPS .dat), so no parity test against
#     either can resolve the difference.
#
# Max error 1e-3 configurational / 1e-4 mutational, flipping 0.0122% / 0.0013%
# of FrstState labels — all of them values sitting within one quantum of the
# 0.78 / -1.0 class cutoffs, i.e. already boundary coin-flips.
#
# The singleresidue mutation scan is deliberately absent, so it stays lossless
# in every format: it is ~1% of the bytes written (19 kB of a 1620 kB parquet
# set; 0.6% of an h5native shard), so quantizing it saves nothing measurable
# while giving up bit-exactness on an exhaustive, deterministic calculation. It
# is also the table carrying the clash sentinels — |MutantEnergy| reaching 3.7e7
# where the median is ~1.0 — on which HDF5's scale-offset filter behaves
# erratically, silently declining to filter some datasets and degrading others.
_SCALEOFFSET_DIGITS = {
    "mutational_dmfs":      4,
    "configurational_dmfs": 3,
}

_BACKBONE_ATOMS = ("N", "CA", "C", "CB", "O")  # indices 0–4 of atom_positions per residue_constants.atom_types


# ── shared row conversion ─────────────────────────────────────────────────────

def _arr(features: dict, key: str):
    """Return a numpy array for *key*, or None if the key is absent."""
    v = features.get(key)
    if v is None:
        return None
    try:
        return v.cpu().numpy()
    except AttributeError:
        return np.asarray(v)


def amino_acid_letters(values):
    """Normalize alphabetical amino-acid indices or letters to one-letter codes."""
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    result = []
    for value in values:
        if isinstance(value, (str, np.str_)) and value in (*alphabet, "X"):
            result.append(value)
        elif isinstance(value, (int, np.integer)) and -1 <= value <= 20:
            result.append(alphabet[value] if 0 <= value < 20 else "X")
        else:
            raise ValueError(f"Invalid amino-acid value: {value!r}")
    return np.asarray(result, dtype=str)


def _features_to_rows(
    entry: str,
    features: dict,
    save_structure: bool = False,
    save_sidechain_centroid: bool = False,
) -> dict[str, "pd.DataFrame"]:
    """Convert one protein's feature dict to per-mode DataFrames (ASCII naming)."""
    import pandas as pd

    dfs: dict[str, pd.DataFrame] = {}

    # ── singleresidue ──────────────────────────────────────────────────────────
    fi_sr = _arr(features, "FrstIndex")
    if fi_sr is not None:
        L = fi_sr.shape[0]

        def _sr(key, dtype, fill):
            v = _arr(features, key)
            return v.astype(dtype) if v is not None else np.full(L, fill, dtype)

        row: dict = {
            "entry":        entry,
            "Res":          _sr("Res",        np.int32,   -1),
            "ChainRes":     _arr(features, "ChainRes") if _arr(features, "ChainRes") is not None
                            else np.full(L, "", object),
            "AA":           _sr("AA",         np.int8,    -1),
            "DensityRes":   _sr("DensityRes", np.float32, np.nan),
            "NativeEnergy": _sr("NativeEnergy", np.float32, np.nan),
            "DecoyEnergy":  _sr("DecoyEnergy",  np.float32, np.nan),
            "SDEnergy":     _sr("SDEnergy",     np.float32, np.nan),
            "FrstIndex":    fi_sr.astype(np.float32),
            "FrstState":    _sr("FrstState",  np.int8,    -1),
        }
        dfs["singleresidue"] = pd.DataFrame(row)

    # ── mutation scan ([L,20] → L*20 rows) ────────────────────────────────────
    fi_scan = _arr(features, "ScanFrstIndex")
    if fi_scan is not None:
        L = fi_scan.shape[0]

        res     = _arr(features, "Res")
        chain   = _arr(features, "ChainRes")
        aa_nat  = _arr(features, "AA")
        nat_e   = _arr(features, "NativeEnergy")
        mut_e   = _arr(features, "MutantEnergy")
        fs_scan = _arr(features, "ScanFrstState")

        dfs["singleresidue_mutations"] = pd.DataFrame({
            "entry":        np.repeat(entry, L * 20),
            "Res":          np.repeat(res, 20).astype(np.int32)   if res    is not None else np.full(L * 20, -1,     np.int32),
            "ChainRes":     np.repeat(chain, 20)                  if chain  is not None else np.full(L * 20, "",     object),
            "AA_native":    np.repeat(aa_nat, 20).astype(np.int8) if aa_nat is not None else np.full(L * 20, -1,     np.int8),
            "AA_mutant":    np.tile(np.arange(20, dtype=np.int8), L),
            "NativeEnergy": np.repeat(nat_e, 20).astype(np.float32) if nat_e  is not None else np.full(L * 20, np.nan, np.float32),
            "MutantEnergy": mut_e.reshape(-1).astype(np.float32)     if mut_e  is not None else np.full(L * 20, np.nan, np.float32),
            "ScanFrstIndex": fi_scan.reshape(-1).astype(np.float32),
            "ScanFrstState": fs_scan.reshape(-1).astype(np.int8)     if fs_scan is not None else np.full(L * 20, -1, np.int8),
        })

    # ── pairwise modes (mutational / configurational) ─────────────────────────
    for mode in _PAIRWISE_MODES:
        fi_pw = _arr(features, f"{mode}_FrstIndex")
        if fi_pw is None:
            continue
        E = fi_pw.shape[0]

        def _pw(key, dtype, fill):
            v = _arr(features, key)
            return v.astype(dtype) if v is not None else np.full(E, fill, dtype)

        dfs[mode] = pd.DataFrame({
            "entry":        entry,
            "Res1":         _pw(f"{mode}_Res1",        np.int32,   -1),
            "Res2":         _pw(f"{mode}_Res2",        np.int32,   -1),
            "ChainRes1":    _arr(features, f"{mode}_ChainRes1") if _arr(features, f"{mode}_ChainRes1") is not None
                            else np.full(E, "", object),
            "ChainRes2":    _arr(features, f"{mode}_ChainRes2") if _arr(features, f"{mode}_ChainRes2") is not None
                            else np.full(E, "", object),
            "AA1":          _pw(f"{mode}_AA1",         np.int8,    -1),
            "AA2":          _pw(f"{mode}_AA2",         np.int8,    -1),
            "DensityRes1":  _pw(f"{mode}_DensityRes1", np.float32, np.nan),
            "DensityRes2":  _pw(f"{mode}_DensityRes2", np.float32, np.nan),
            "NativeEnergy": _pw(f"{mode}_NativeEnergy", np.float32, np.nan),
            "DecoyEnergy":  _pw(f"{mode}_DecoyEnergy",  np.float32, np.nan),
            "SDEnergy":     _pw(f"{mode}_SDEnergy",     np.float32, np.nan),
            "Welltype":     _pw(f"{mode}_Welltype",    np.int8,    -1),
            "FrstIndex":    fi_pw.astype(np.float32),
            "FrstState":    _pw(f"{mode}_FrstState",   np.int8,    -1),
        })

    # ── DMFS mutation scan (mutational / configurational) — E*400 rows ────────
    for dmfs_mode in ("mutational", "configurational"):
        mut_e = _arr(features, f"{dmfs_mode}_dmfs_MutantEnergy")  # [E, 400]
        if mut_e is None:
            continue
        E, n_combos = mut_e.shape
        nat_e   = _arr(features, f"{dmfs_mode}_dmfs_NativeEnergy")  # [E]
        all_aas = _arr(features, f"{dmfs_mode}_dmfs_all_aas")       # [2, 400]

        fi    = _arr(features, f"{dmfs_mode}_dmfs_FrstIndex")   # [E, 400] or None
        fstate= _arr(features, f"{dmfs_mode}_dmfs_FrstState")   # [E, 400] or None

        row: dict = {
            "entry":        np.repeat(entry, E * n_combos),
            "NativeEnergy": np.repeat(nat_e.astype(np.float32), n_combos) if nat_e is not None
                            else np.full(E * n_combos, np.nan, np.float32),
            "MutantEnergy": mut_e.astype(np.float32).ravel(),
        }
        if fi is not None:
            row["FrstIndex"] = fi.astype(np.float32).ravel()
        if fstate is not None:
            row["FrstState"] = fstate.astype(np.int8).ravel()
        if all_aas is not None:
            row["AA1_mutant"] = np.tile(all_aas[0].astype(np.int8), E)
            row["AA2_mutant"] = np.tile(all_aas[1].astype(np.int8), E)

        # pairwise contact residue labels — repeat each E entry n_combos times
        for suffix in ("Res1", "Res2", "AA1", "AA2", "ChainRes1", "ChainRes2"):
            base_key = f"{dmfs_mode}_{suffix}"
            v = _arr(features, base_key) if suffix not in ("ChainRes1", "ChainRes2") \
                else features.get(base_key)
            if v is None:
                continue
            row[suffix] = np.repeat(np.asarray(v), n_combos)

        if dmfs_mode == "configurational":
            dm = features.get("configurational_dmfs_DecoyMean")
            ds = features.get("configurational_dmfs_DecoyStd")
            if dm is not None:
                row["DecoyMean"] = float(dm)
            if ds is not None:
                row["DecoyStd"] = float(ds)

        import pandas as pd
        dfs[f"{dmfs_mode}_dmfs"] = pd.DataFrame(row)

    # ── repair log ────────────────────────────────────────────────────────────
    repair_log = features.get("repair_log")
    repair_map = features.get("repair_map")
    if repair_log is not None or repair_map is not None:
        dfs["repair"] = pd.DataFrame({
            "entry":      [entry],
            "repair_log": [repair_log if repair_log is not None else ""],
            "repair_map": [repair_map if repair_map is not None else ""],
        })

    # ── structure (backbone atom positions ± sidechain centroid) ─────────────
    if save_structure:
        ap = _arr(features, "atom_positions")
        if ap is not None and ap.ndim == 3:
            L = ap.shape[0]
            bb = ap[:, :5, :]  # [L, 5, 3] — N, CA, C, O, CB
            row: dict = {
                "entry":    entry,
                "Res":      (_arr(features, "Res").astype(np.int32)
                             if _arr(features, "Res") is not None
                             else np.arange(L, dtype=np.int32)),
                "ChainRes": (_arr(features, "ChainRes")
                             if _arr(features, "ChainRes") is not None
                             else np.full(L, "", object)),
                "AA":       (_arr(features, "AA").astype(np.int8)
                             if _arr(features, "AA") is not None
                             else np.full(L, -1, np.int8)),
            }
            for i, atom in enumerate(_BACKBONE_ATOMS):
                row[f"x_{atom}"] = bb[:, i, 0].astype(np.float32)
                row[f"y_{atom}"] = bb[:, i, 1].astype(np.float32)
                row[f"z_{atom}"] = bb[:, i, 2].astype(np.float32)
            if save_sidechain_centroid:
                sc = _arr(features, "sidechain_centroid")
                if sc is None:
                    # average of non-backbone heavy atoms (indices 4+, non-zero)
                    sc_mask = (ap != 0).all(axis=-1)      # [L, N_atoms]
                    sc_mask[:, :4] = False                 # exclude N, CA, C, O
                    count = sc_mask.sum(axis=-1, keepdims=True).astype(np.float32) + 1e-8
                    sc = (ap * sc_mask[..., None]).sum(axis=-2).astype(np.float32) / count
                row["x_SC"] = sc[:, 0].astype(np.float32)
                row["y_SC"] = sc[:, 1].astype(np.float32)
                row["z_SC"] = sc[:, 2].astype(np.float32)
            dfs["structure"] = pd.DataFrame(row)

    for table in dfs.values():
        for column in ("AA", "AA1", "AA2", "AA_native", "AA_mutant"):
            if column in table:
                table[column] = amino_acid_letters(table[column])
    return dfs


# ── abstract base ─────────────────────────────────────────────────────────────

class BaseShardWriter(ABC):
    """Common interface for all shard writers."""

    @abstractmethod
    def add(self, entry: str, features: dict, length: int) -> None: ...

    @abstractmethod
    def record_failure(self) -> None: ...

    @abstractmethod
    def finalize(self) -> None: ...


# ── tabular base (shared by parquet + hdf5) ───────────────────────────────────

class TabularShardWriter(BaseShardWriter):
    """Accumulate per-protein DataFrames and flush to per-shard files.

    Subclasses provide ``_ext`` (file extension) and ``_write_shard()``.
    """

    _ext: str = ""  # override in subclass

    def __init__(
        self,
        output_dir: str | Path,
        shard_size: int = 200,
        shard_size_large: int = 16,
        large_threshold: int = 500,
        rank: int = 0,
        world_size: int = 1,
        coefficients=None,
        save_structure: bool = False,
        save_sidechain_centroid: bool = False,
    ):
        self.output_dir               = Path(output_dir)
        self._coefficients            = coefficients
        self._save_structure          = save_structure
        self._save_sidechain_centroid = save_sidechain_centroid
        self.shard_size       = shard_size
        self.shard_size_large = shard_size_large
        self.large_threshold  = large_threshold
        self.rank             = rank
        self.world_size       = world_size

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        # _buffers[mode][bucket] = list[pd.DataFrame]
        self._buffers: dict[str, dict[str, list]] = {
            m: {"normal": [], "large": []} for m in _ALL_MODES
        }
        self._counts: dict[str, dict[str, int]] = {
            m: {"normal": 0, "large": 0} for m in _ALL_MODES
        }
        self._n_ok    = 0
        self._n_fail  = 0
        self._lengths: list[int] = []

    # ── public API ────────────────────────────────────────────────────────────

    def add(self, entry: str, features: dict, length: int) -> None:
        bucket = "large" if length > self.large_threshold else "normal"
        cap    = self.shard_size_large if bucket == "large" else self.shard_size

        row_dfs = _features_to_rows(
            entry, features,
            save_structure=self._save_structure,
            save_sidechain_centroid=self._save_sidechain_centroid,
        )
        flushes: dict[str, tuple] = {}

        with self._lock:
            self._lengths.append(length)
            self._n_ok += 1
            for mode, df in row_dfs.items():
                self._buffers[mode][bucket].append(df)
                if len(self._buffers[mode][bucket]) >= cap:
                    flushes[mode] = (self._buffers[mode][bucket][:],
                                     self._counts[mode][bucket])
                    self._buffers[mode][bucket].clear()
                    self._counts[mode][bucket] += 1

        for mode, (buf, idx) in flushes.items():
            self._flush(buf, mode, bucket, idx)

    def record_failure(self) -> None:
        with self._lock:
            self._n_fail += 1

    def finalize(self) -> None:
        for mode in _ALL_MODES:
            for bucket in ("normal", "large"):
                with self._lock:
                    buf = self._buffers[mode][bucket][:]
                    idx = self._counts[mode][bucket]
                    self._buffers[mode][bucket].clear()
                    self._counts[mode][bucket] += 1
                if buf:
                    self._flush(buf, mode, bucket, idx)

        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump({
                "format":      self._ext.lstrip("."),
                "num_samples": self._n_ok,
                "lengths":     self._lengths,
                "rank":        self.rank,
                "world_size":  self.world_size,
            }, f)
        tag = self._ext.lstrip(".")
        print(f"[Shards/{tag}] rank={self.rank}: {self._n_ok} ok, "
              f"{self._n_fail} failed → {self.output_dir}", flush=True)

    # ── internals ─────────────────────────────────────────────────────────────

    def _shard_path(self, mode: str, bucket: str, idx: int) -> Path:
        suffix = f"_rank{self.rank}" if self.world_size > 1 else ""
        return self.output_dir / f"shard_{mode}_{bucket}{suffix}_{idx:04d}{self._ext}"

    def _round_floats(self, df: "pd.DataFrame", mode: str) -> "pd.DataFrame":
        """Reduce this mode's float columns to their retained precision.

        Neither tabular format has a scale-offset filter, so unlike h5native
        the quantization has to happen in the values themselves. It also buys
        less here — the floats keep their 32-bit width either way, and the gain
        comes only from the codec seeing repeated low-order bytes (parquet
        1.65x → 1.69x). Matching h5native's 2.2x would mean storing scaled
        integers, i.e. changing the schema.
        """
        digits = _SCALEOFFSET_DIGITS.get(mode)
        if digits is None:
            return df
        cols = [c for c in df.columns if df[c].dtype.kind == "f"]
        if cols:
            df[cols] = df[cols].round(digits)
        return df

    def _flush(self, buf: list, mode: str, bucket: str, idx: int) -> None:
        import pandas as pd
        df   = pd.concat(buf, ignore_index=True)
        path = self._shard_path(mode, bucket, idx)
        n    = df["entry"].nunique()
        self._write_shard(self._round_floats(df, mode), path, mode)
        tag = self._ext.lstrip(".")
        print(f"[Shards/{tag}] wrote {path.name}  "
              f"({n} proteins, {len(df):,} rows)", flush=True)
        del df, buf
        gc.collect()

    @abstractmethod
    def _write_shard(self, df: "pd.DataFrame", path: Path, mode: str) -> None: ...


# ── parquet ───────────────────────────────────────────────────────────────────

class ParquetShardWriter(TabularShardWriter):
    """Write per-mode Parquet shards (zstd-compressed)."""

    _ext = ".parquet"

    def __init__(self, *args, compression: str = "zstd", **kwargs):
        super().__init__(*args, **kwargs)
        self.compression = compression

    def _write_shard(self, df: "pd.DataFrame", path: Path, mode: str) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(df, preserve_index=False)
        if self._coefficients is not None:
            existing = table.schema.metadata or {}
            table = table.replace_schema_metadata(
                {**existing, b"coefficients": json.dumps(self._coefficients.to_dict()).encode()}
            )

        # Parquet dictionary-encodes every column by default, which is
        # pathological for high-cardinality floats: the dictionary grows to
        # nearly the size of the data and the indices are then stored on top of
        # it, so the DMFS tables came out LARGER than their raw float32 input
        # (7581 kB written from 5338 kB of values). Keep dictionaries for the
        # low-cardinality string columns, where they pay for themselves, and
        # give the float columns BYTE_STREAM_SPLIT — parquet's analogue of
        # HDF5's shuffle, which groups each float's bytes by position so zstd
        # sees runs of near-identical exponents. 1.65x over the old default,
        # losslessly.
        floats = [n for n, t in zip(table.schema.names, table.schema.types)
                  if pa.types.is_floating(t)]
        strs   = [n for n, t in zip(table.schema.names, table.schema.types)
                  if pa.types.is_string(t) or pa.types.is_large_string(t)]
        kw = dict(compression=self.compression, use_dictionary=strs or False)
        if floats:
            kw["column_encoding"] = {n: "BYTE_STREAM_SPLIT" for n in floats}
        try:
            pq.write_table(table, path, **kw)
        except (TypeError, ValueError, pa.ArrowNotImplementedError):
            # Older pyarrow without column_encoding, or a type it refuses to
            # byte-split: the dictionary fix alone is still most of the win.
            pq.write_table(table, path, compression=self.compression,
                           use_dictionary=strs or False)


# ── hdf5 ──────────────────────────────────────────────────────────────────────

class HDF5ShardWriter(TabularShardWriter):
    """Write per-mode HDF5 shards via pandas / PyTables (requires ``pip install tables``).

    Each shard is an HDF5 file readable with ``pd.read_hdf(path, key=mode)``.
    Columns match the ASCII output files; see module docstring for the full schema.
    """

    _ext = ".h5"

    def __init__(self, *args, compression: str = "zlib", compression_opts: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.compression      = compression
        self.compression_opts = compression_opts

    def _write_shard(self, df: "pd.DataFrame", path: Path, mode: str) -> None:
        try:
            df.to_hdf(path, key=mode, mode="w",
                      complib=self.compression, complevel=self.compression_opts)
        except ImportError:
            raise ImportError(
                "PyTables is required for HDF5 shard output. "
                "Install it with: pip install tables"
            ) from None
        if self._coefficients is not None:
            import h5py
            with h5py.File(str(path), "a") as hf:
                hf.attrs["coefficients"] = json.dumps(self._coefficients.to_dict())


# ── native h5py writer ───────────────────────────────────────────────────────

# h5native applies _SCALEOFFSET_DIGITS through HDF5's scale-offset filter,
# which rounds to the given decimals and repacks to minimum-width integers —
# 2.2x overall on the CATH-expansion run (14 TB → 6.3 TB).
#
# Everything else — integers, strings, coordinates, and the non-DMFS tables —
# is stored losslessly. shuffle byte-transposes before deflate, which both
# compresses better than bare gzip (1.26x vs 1.13x) and runs faster, since
# deflate has less work to do on the transposed stream.
_H5_LOSSLESS = {"compression": "gzip", "compression_opts": 4, "shuffle": True}


class NativeHDF5ShardWriter(BaseShardWriter):
    """Native h5py shard writer — one file per shard, one group per protein.

    Unlike ``HDF5ShardWriter`` (pandas/PyTables), this class writes arrays at
    their true shape with no flattening:

    * ``singleresidue/*``      — [L] per field
    * ``mutational/*``         — [E] per field; ``edge_index`` is [2, E]
    * ``configurational/*``    — same as mutational
    * ``singleresidue_dmfs/*`` — [L, 20] per field (no unrolling)
    * ``structure/atom_positions`` — [L, 5, 3] backbone coords (N, CA, C, CB, O)

    All modes present for a given protein land in the same shard file under
    ``/<entry>/``, where ``<entry>`` is the structure's IDENTIFIER (its file
    stem, e.g. ``1g3iW02``) -- not the path it was read from. The originating
    path is kept per group in the ``source`` attribute and shard-wide in the
    ``source_paths`` dataset, so nothing is lost but the file no longer nests
    every protein under a machine-specific directory chain. The root
    ``entries`` dataset lists the group names, which is what readers index by.
    Coefficients are stored as a root JSON attribute.

    Datasets are filtered per group — see ``_SCALEOFFSET_DIGITS`` above:
    the DMFS tables are scale-offset quantized (4 decimals for the enumerated
    modes, 3 for sampled configurational) and everything else is stored
    losslessly with gzip+shuffle. Pass ``compression="lzf"`` to disable the
    policy and reproduce pre-policy shards byte-for-byte.

    Format name: ``"h5native"``
    """

    _ext = ".h5native"

    def __init__(
        self,
        output_dir: str | Path,
        shard_size: int = 200,
        shard_size_large: int = 16,
        large_threshold: int = 500,
        rank: int = 0,
        world_size: int = 1,
        coefficients=None,
        save_structure: bool = False,
        save_sidechain_centroid: bool = False,
        compression: str | None = None,
        scaleoffset_digits: dict[str, int] | None = None,
        extra_features_fn: "Callable[[str, dict], dict[str, dict] | None] | None" = None,
    ):
        self.output_dir               = Path(output_dir)
        self._coefficients            = coefficients
        self._save_structure          = save_structure
        self._save_sidechain_centroid = save_sidechain_centroid
        # Generic per-protein extension point, deliberately tool-agnostic: PTF
        # has no idea what this does or who defines it. Called once per protein
        # as extra_features_fn(entry, features) -- entry is the same string key
        # this protein's group gets, features is the SAME dict PTF just used to
        # compute its own frustration labels (atom_positions included, when
        # save_structure=True -- same in-memory coordinates, never a second PDB
        # reload). Returns {group_name: {field_name: array}} or None/empty to add
        # nothing; each returned group is written under this protein's own HDF5
        # group using the writer's normal per-group filter policy. Resolved from
        # a CLI-supplied dotted import path (run_cmd's --extra-features-module),
        # never imported by PTF itself -- see FrustrAI-Fold's
        # frustrai_fold/data/ptf_hooks.py for the first real consumer.
        self._extra_features_fn       = extra_features_fn
        self.shard_size               = shard_size
        self.shard_size_large         = shard_size_large
        self.large_threshold          = large_threshold
        self.rank                     = rank
        self.world_size               = world_size
        # compression=None selects the per-group policy above. Passing an
        # explicit codec ("lzf", "gzip", …) forces it uniformly with no
        # scale-offset, which is how shards written before this default
        # existed were produced — keep it for reproducing them exactly.
        self._compression             = compression
        self._scaleoffset_digits      = (_SCALEOFFSET_DIGITS
                                         if scaleoffset_digits is None
                                         else scaleoffset_digits)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._lock   = threading.Lock()
        self._buf_normal: list[tuple[str, dict]] = []
        self._buf_large:  list[tuple[str, dict]] = []
        self._idx_normal  = 0
        self._idx_large   = 0
        self._n_ok   = 0
        self._n_fail = 0
        self._lengths: list[int] = []

    # ── public API ────────────────────────────────────────────────────────────

    def add(self, entry: str, features: dict, length: int) -> None:
        bucket = "large" if length > self.large_threshold else "normal"
        cap    = self.shard_size_large if bucket == "large" else self.shard_size

        with self._lock:
            self._lengths.append(length)
            self._n_ok += 1
            if bucket == "large":
                self._buf_large.append((entry, features))
                if len(self._buf_large) >= cap:
                    buf, idx = self._buf_large[:], self._idx_large
                    self._buf_large.clear()
                    self._idx_large += 1
                else:
                    buf = None
            else:
                self._buf_normal.append((entry, features))
                if len(self._buf_normal) >= cap:
                    buf, idx = self._buf_normal[:], self._idx_normal
                    self._buf_normal.clear()
                    self._idx_normal += 1
                else:
                    buf = None

        if buf is not None:
            self._flush(buf, bucket, idx)

    def record_failure(self) -> None:
        with self._lock:
            self._n_fail += 1

    def finalize(self) -> None:
        for bucket, buf_attr, idx_attr in (
            ("normal", "_buf_normal", "_idx_normal"),
            ("large",  "_buf_large",  "_idx_large"),
        ):
            with self._lock:
                buf = getattr(self, buf_attr)[:]
                idx = getattr(self, idx_attr)
                getattr(self, buf_attr).clear()
            if buf:
                self._flush(buf, bucket, idx)

        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump({
                "format":      "h5native",
                "num_samples": self._n_ok,
                "lengths":     self._lengths,
                "rank":        self.rank,
                "world_size":  self.world_size,
            }, f)
        print(f"[Shards/h5native] rank={self.rank}: {self._n_ok} ok, "
              f"{self._n_fail} failed → {self.output_dir}", flush=True)

    # ── internals ─────────────────────────────────────────────────────────────

    def _shard_path(self, bucket: str, idx: int) -> Path:
        suffix = f"_rank{self.rank}" if self.world_size > 1 else ""
        return self.output_dir / f"shard_{bucket}{suffix}_{idx:04d}{self._ext}"

    def _flush(self, buf: list[tuple[str, dict]], bucket: str, idx: int) -> None:
        import h5py
        path = self._shard_path(bucket, idx)

        with h5py.File(path, "w") as hf:
            if self._coefficients is not None:
                hf.attrs["coefficients"] = json.dumps(self._coefficients.to_dict())

            entries, sources, used = [], [], {}
            for entry, features in buf:
                name = self._group_name(entry, used)
                grp = hf.require_group(name)
                # Provenance the group name no longer carries.
                grp.attrs["source"] = str(entry)
                entries.append(name)
                sources.append(str(entry))
                self._write_protein(grp, entry, features)

            dt = h5py.string_dtype()
            # Readers resolve a protein by indexing hf[<entries[i]>] (see
            # evo/shards.py's _read_h5native), so this index must hold the real
            # group names, with the original paths kept beside it.
            hf.create_dataset("entries", data=np.array(entries, dtype=object), dtype=dt)
            hf.create_dataset("source_paths", data=np.array(sources, dtype=object), dtype=dt)

        print(f"[Shards/h5native] wrote {path.name}  ({len(buf)} proteins)", flush=True)
        gc.collect()

    @staticmethod
    def _group_name(entry: str, used: dict) -> str:
        """Group name for one protein: its identifier, not its file path.

        The entry PTF hands the writer is whatever identified the structure --
        for a `run` over files that is batch["structure_file"], an ABSOLUTE
        path. Using it verbatim as the HDF5 group name embedded the whole
        filesystem path in the file, so a protein sat nine levels deep at
        /gpfs/projects/.../dompdb_v4.4/1g3iW02.pdb and the file's top level was
        the literal directory "gpfs". That is machine-specific, defeats a flat
        listing of hf.keys(), and says nothing a reader wants: every reader
        already reduces the key to its stem (evo/shards.py's entry_stem,
        analysis/dynamic_clusters.py, FrustrAI-Fold's _entry_key) before using
        it. So store the stem and keep the original path in the group's own
        "source" attribute plus the shard's "source_paths" index.

        Stems can collide where paths do not (the same domain under two
        directories, two trajectories' frame 1). A collision would silently
        merge two proteins into one group, so disambiguate with a numeric
        suffix instead -- same convention dynamic_clusters.py already treats as
        an error condition when it finds ambiguous stems.
        """
        from pathlib import Path as _Path

        base = _Path(str(entry)).name
        for suffix in (".gz", ".pdb", ".cif", ".ent", ".mmcif"):
            base = base.removesuffix(suffix)
        base = base.replace("/", "_") or "struct"

        if base not in used:
            used[base] = 1
            return base
        used[base] += 1
        name = f"{base}__{used[base]}"
        print(f"[Shards/h5native] entry name {base!r} already used in this shard "
              f"({entry}); storing as {name!r}", flush=True)
        return name

    def _filter_kw(self, grp, arr) -> dict:
        """HDF5 filter kwargs for one dataset, per the policy above.

        Tiny arrays get no filters at all — below ~16 values a filter's own
        chunk bookkeeping costs more than it saves.
        """
        if arr.size <= 16:
            return {}
        if self._compression is not None:
            return {"compression": self._compression}   # explicit codec, uniform
        kw     = dict(_H5_LOSSLESS)
        digits = self._scaleoffset_digits.get(grp.name.rsplit("/", 1)[-1])
        # Floats only: on integers scaleoffset means bit truncation rather than
        # decimal rounding, which would quietly corrupt AA/Res/FrstState codes.
        if digits is not None and np.issubdtype(arr.dtype, np.floating):
            kw.pop("shuffle", None)        # superseded: scale-offset already packs
            kw["scaleoffset"] = digits
        return kw

    def _ds(self, grp, name, data):
        """Create a dataset with its group's filter policy applied."""
        arr = np.asarray(data)
        grp.create_dataset(name, data=arr, **self._filter_kw(grp, arr))

    def _str_ds(self, grp, name, data):
        """Same, for the fixed-width-string ChainRes columns."""
        arr = np.asarray(data).astype("S")
        grp.create_dataset(name, data=arr, **self._filter_kw(grp, arr))

    def _write_protein(self, grp, entry: str, features: dict) -> None:
        ds = self._ds

        # ── singleresidue ──────────────────────────────────────────────────────
        fi_sr = _arr(features, "FrstIndex")
        if fi_sr is not None:
            sg = grp.require_group("singleresidue")
            for key, dtype in (
                ("Res",          np.int32),
                ("AA",           np.int8),
                ("DensityRes",   np.float32),
                ("NativeEnergy", np.float32),
                ("DecoyEnergy",  np.float32),
                ("SDEnergy",     np.float32),
                ("FrstState",    np.int8),
            ):
                v = _arr(features, key)
                if v is not None:
                    ds(sg, key, v.astype(dtype))
            ds(sg, "FrstIndex", fi_sr.astype(np.float32))
            chain = _arr(features, "ChainRes")
            if chain is not None:
                self._str_ds(sg, "ChainRes", chain)

        # ── mutation scan [L, 20] — stored at native shape ─────────────────────
        fi_scan = _arr(features, "ScanFrstIndex")
        if fi_scan is not None:
            mg = grp.require_group("singleresidue_dmfs")
            ds(mg, "FrstIndex", fi_scan.astype(np.float32))
            for key, dtype, name in (
                ("ScanFrstState", np.int8,     "FrstState"),
                ("MutantEnergy",  np.float32,  "MutantEnergy"),
                ("NativeEnergy",  np.float32,  "NativeEnergy"),
                ("Res",           np.int32,    "Res"),
                ("AA",            np.int8,     "AA"),
            ):
                v = _arr(features, key)
                if v is not None:
                    ds(mg, name, v.astype(dtype))
            chain = _arr(features, "ChainRes")
            if chain is not None:
                self._str_ds(mg, "ChainRes", chain)

        # ── pairwise modes (mutational / configurational) ──────────────────────
        for mode in _PAIRWISE_MODES:
            fi_pw = _arr(features, f"{mode}_FrstIndex")
            if fi_pw is None:
                continue
            pg = grp.require_group(mode)
            ds(pg, "FrstIndex", fi_pw.astype(np.float32))
            r1 = _arr(features, f"{mode}_Res1")
            r2 = _arr(features, f"{mode}_Res2")
            if r1 is not None and r2 is not None:
                ds(pg, "edge_index",
                   np.stack([r1.astype(np.int32), r2.astype(np.int32)]))
            for key, dtype in (
                (f"{mode}_AA1",          np.int8),
                (f"{mode}_AA2",          np.int8),
                (f"{mode}_DensityRes1",  np.float32),
                (f"{mode}_DensityRes2",  np.float32),
                (f"{mode}_NativeEnergy", np.float32),
                (f"{mode}_DecoyEnergy",  np.float32),
                (f"{mode}_SDEnergy",     np.float32),
                (f"{mode}_Welltype",     np.int8),
                (f"{mode}_FrstState",    np.int8),
            ):
                v = _arr(features, key)
                if v is not None:
                    short = key[len(mode) + 1:]  # strip "mode_" prefix
                    ds(pg, short, v.astype(dtype))
            for side in ("1", "2"):
                chain = _arr(features, f"{mode}_ChainRes{side}")
                if chain is not None:
                    self._str_ds(pg, f"ChainRes{side}", chain)

        # ── DMFS mutation scan [E, 400] ────────────────────────────────────────
        for dmfs_mode in ("mutational", "configurational"):
            mut_e = _arr(features, f"{dmfs_mode}_dmfs_MutantEnergy")
            if mut_e is None:
                continue
            dg = grp.require_group(f"{dmfs_mode}_dmfs")
            ds(dg, "MutantEnergy", mut_e.astype(np.float32))
            nat_e = _arr(features, f"{dmfs_mode}_dmfs_NativeEnergy")
            if nat_e is not None:
                ds(dg, "NativeEnergy", nat_e.astype(np.float32))
            all_aas = _arr(features, f"{dmfs_mode}_dmfs_all_aas")
            if all_aas is not None:
                ds(dg, "all_aas", all_aas.astype(np.int8))
            for key, dtype in (
                (f"{dmfs_mode}_dmfs_FrstIndex", np.float32),
                (f"{dmfs_mode}_dmfs_FrstState", np.int8),
            ):
                v = _arr(features, key)
                if v is not None:
                    short = key[len(dmfs_mode) + 6:]  # strip "{mode}_dmfs_"
                    ds(dg, short, v.astype(dtype))
            # contact residue metadata (same edge set as pairwise mode)
            for key, dtype in (
                (f"{dmfs_mode}_Res1", np.int32),
                (f"{dmfs_mode}_Res2", np.int32),
                (f"{dmfs_mode}_AA1",  np.int8),
                (f"{dmfs_mode}_AA2",  np.int8),
            ):
                v = _arr(features, key)
                if v is not None:
                    short = key[len(dmfs_mode) + 1:]  # e.g. "Res1"
                    ds(dg, short, v.astype(dtype))
            for side in ("1", "2"):
                chain = features.get(f"{dmfs_mode}_ChainRes{side}")
                if chain is not None:
                    self._str_ds(dg, f"ChainRes{side}", chain)
            if dmfs_mode == "configurational":
                dm = features.get("configurational_dmfs_DecoyMean")
                dst_ = features.get("configurational_dmfs_DecoyStd")
                if dm is not None:
                    dg.attrs["DecoyMean"] = float(dm)
                if dst_ is not None:
                    dg.attrs["DecoyStd"] = float(dst_)

        # ── structure [L, 5, 3] ────────────────────────────────────────────────
        if self._save_structure:
            ap = _arr(features, "atom_positions")
            if ap is not None and ap.ndim == 3:
                sg = grp.require_group("structure")
                X = ap[:, :5, :].astype(np.float32)  # N, CA, C, CB, O
                if self._save_sidechain_centroid:
                    sc = _arr(features, "sidechain_centroid")
                    if sc is None:
                        sc_mask = (ap != 0).all(axis=-1)
                        sc_mask[:, :4] = False
                        count = sc_mask.sum(axis=-1, keepdims=True).astype(np.float32) + 1e-8
                        sc = (ap * sc_mask[..., None]).sum(axis=-2).astype(np.float32) / count
                    X = np.concatenate([X, sc[:, None, :].astype(np.float32)], axis=1)
                ds(sg, "atom_positions", X)
                res = _arr(features, "Res")
                if res is not None:
                    ds(sg, "Res", res.astype(np.int32))
                aa = _arr(features, "AA")
                if aa is not None:
                    ds(sg, "AA", aa.astype(np.int8))

        # ── generic extension groups (extra_features_fn) ────────────────────────
        if self._extra_features_fn is not None:
            extra = self._extra_features_fn(entry, features)
            if extra:
                for group_name, field_dict in extra.items():
                    eg = grp.require_group(group_name)
                    for field_name, arr in field_dict.items():
                        ds(eg, field_name, arr)



# ── factory ───────────────────────────────────────────────────────────────────

_FORMATS = ("parquet", "hdf5", "h5", "h5native")

def make_shard_writer(
    fmt: Literal["parquet", "hdf5", "h5", "h5native"],
    output_dir: str | Path,
    shard_size: int = 200,
    shard_size_large: int = 16,
    large_threshold: int = 500,
    rank: int = 0,
    world_size: int = 1,
    coefficients=None,
    save_structure: bool = False,
    save_sidechain_centroid: bool = False,
    extra_features_fn: "Callable[[str, dict], dict[str, dict] | None] | None" = None,
    **fmt_kwargs,
) -> BaseShardWriter:
    """Return a shard writer for the requested format.

    Parameters
    ----------
    fmt:
        Output format: ``"parquet"`` (default), ``"hdf5"`` / ``"h5"``,
        or ``"h5native"``.
    output_dir:
        Directory where shard files will be written.
    shard_size:
        Proteins per shard for normal-length (≤ ``large_threshold``) proteins.
    shard_size_large:
        Proteins per shard for large proteins.
    large_threshold:
        Residue-count threshold separating normal from large buckets.
    rank / world_size:
        For multi-process runs; each rank writes its own shard stream.
    coefficients:
        ``Coefficients`` instance. When provided, embedded natively in each
        shard file at write time — as parquet schema metadata (key
        ``"coefficients"``) for parquet, or as an HDF5 root attribute for
        hdf5.
    save_structure:
        When True, backbone atom positions (N, CA, C, O, CB) are written
        alongside frustration data. For parquet/hdf5 a ``structure`` table is
        added. ``features`` must contain ``"atom_positions"``
        (shape ``[L, ≥5, 3]``) for this to have any effect.
    save_sidechain_centroid:
        When True (and ``save_structure=True``), the average position of
        non-backbone heavy atoms is stored as ``x_SC, y_SC, z_SC`` columns
        (parquet/hdf5).
        Computed from ``atom_positions`` when not pre-supplied in ``features``
        as ``"sidechain_centroid"``.
    **fmt_kwargs:
        Format-specific options forwarded to the writer constructor.
        Parquet: ``compression`` (default ``"zstd"``).
        HDF5:    ``compression`` (default ``"zlib"``),
                 ``compression_opts`` (default ``4``) — passed to PyTables.
        h5native: ``compression`` (default ``None`` — use the per-group filter
                 policy; set a codec name to force it uniformly instead),
                 ``scaleoffset_digits`` (default ``_SCALEOFFSET_DIGITS``) —
                 group name → decimal digits kept for that group's floats.
    extra_features_fn:
        h5native only. A generic, tool-agnostic per-protein extension point --
        PTF never inspects or imports whatever this points to. Called once per
        protein as ``extra_features_fn(entry, features)`` (the same ``entry``
        key and ``features`` dict PTF just used for its own labels -- includes
        ``"atom_positions"`` when ``save_structure=True``, so a consumer never
        needs a second structure reload). Returns
        ``{group_name: {field_name: array}}`` (or ``None``/``{}`` for nothing
        extra), each written under that protein's own HDF5 group via the
        writer's normal per-group filter policy. In practice this is resolved
        from a dotted import-path string at the CLI (``run_cmd``'s
        ``--extra-features-module``), so PTF itself carries no dependency on
        whatever the hook does -- see FrustrAI-Fold's own
        ``frustrai_fold/data/ptf_hooks.py`` for the first real consumer, which
        computes its model's node/edge features inline instead of a separate,
        later re-read-and-recompute pass over every structure.
    """
    kw = dict(
        output_dir=output_dir,
        shard_size=shard_size,
        shard_size_large=shard_size_large,
        large_threshold=large_threshold,
        rank=rank,
        world_size=world_size,
        coefficients=coefficients,
        save_structure=save_structure,
        save_sidechain_centroid=save_sidechain_centroid,
        **fmt_kwargs,
    )
    if extra_features_fn is not None:
        if fmt != "h5native":
            raise ValueError(
                f"extra_features_fn is only implemented for fmt='h5native', got fmt={fmt!r}")
        kw["extra_features_fn"] = extra_features_fn
    if fmt == "parquet":
        return ParquetShardWriter(**kw)
    if fmt in ("hdf5", "h5"):
        return HDF5ShardWriter(**kw)
    if fmt == "h5native":
        return NativeHDF5ShardWriter(**kw)
    raise ValueError(f"Unknown shard format {fmt!r}. Choose from {_FORMATS}.")
