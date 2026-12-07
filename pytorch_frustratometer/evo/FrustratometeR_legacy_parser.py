"""Read frustration data from FrustratometeR ``.done`` directory trees.

Produces :class:`~pytorch_frustratometer.evo.shards.Store` objects compatible
with the rest of the evo pipeline so ``.done`` directories can be used wherever
shard files would otherwise be required.

Directory layout expected::

    <root>/
        {stem}.done/
            FrustrationData/
                {stem}.pdb_singleresidue
                {stem}.pdb_mutational
                {stem}.pdb_configurational

``done_sources`` accepted by every public function is a sequence of paths where
each path is either:

* a **directory** whose immediate children are ``*.done`` sub-directories, or
* a **text file** listing ``.done`` directory paths (one per line).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .shards import COLUMNS, Store, _DTYPES, _empty, _merge, AA_ORDER, ONE_TO_THREE


_AA_MAP = {aa: i for i, aa in enumerate(AA_ORDER)}
_THREE_TO_ONE = {v: k for k, v in ONE_TO_THREE.items()}

_MODE_SUFFIX = {
    "singleresidue":   "pdb_singleresidue",
    "mutational":      "pdb_mutational",
    "configurational": "pdb_configurational",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def expand_sources(done_sources) -> list:
    """Return a flat list of ``.done`` :class:`Path` objects from all sources.

    Each source may be a directory of ``*.done`` sub-directories or a text file
    listing ``.done`` paths, one per line.
    """
    paths = []
    for src in done_sources:
        src = Path(src)
        if src.is_file():
            for line in src.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                p = Path(line)
                if p.is_dir() and not line.endswith(".done"):
                    # directory listed in text file → expand its *.done children
                    paths.extend(sorted(p.glob("*.done")))
                else:
                    paths.append(p)
        elif src.is_dir():
            paths.extend(sorted(src.glob("*.done")))
        else:
            raise ValueError("not a file or directory: %s" % src)
    return paths


def _aa_to_int(series: pd.Series) -> np.ndarray:
    """Convert an AA column (int index, 1-letter, or 3-letter string) to int8 AA_ORDER indices."""
    if pd.api.types.is_integer_dtype(series):
        return series.to_numpy(dtype=np.int8)

    def _conv(x):
        x = str(x).strip().upper()
        if x in _AA_MAP:
            return _AA_MAP[x]
        one = _THREE_TO_ONE.get(x, x[0] if x else "?")
        return _AA_MAP.get(one, -1)

    return np.array([_conv(v) for v in series], dtype=np.int8)


# ── public API ────────────────────────────────────────────────────────────────

def read_done_dirs(done_sources, wanted, mode="singleresidue") -> Store:
    """Build a :class:`~shards.Store` from FrustratometeR ``.done`` trees.

    Only entries whose stem is in ``wanted`` are loaded.
    """
    columns = COLUMNS[mode]
    suffix  = _MODE_SUFFIX[mode]
    wanted  = set(wanted)

    done_dirs = expand_sources(done_sources)

    pieces = []
    for done_dir in done_dirs:
        done_dir = Path(done_dir)
        stem = done_dir.name.removesuffix(".done")
        if stem not in wanted:
            continue
        frust_file = done_dir / "FrustrationData" / ("%s.%s" % (stem, suffix))
        if not frust_file.exists():
            continue
        try:
            df = pd.read_csv(frust_file, sep=r"\s+", engine="python")
        except Exception:
            continue
        if "FrstIndex" not in df.columns or df.empty:
            continue
        df = df.dropna(subset=["FrstIndex"])
        if df.empty:
            continue

        cols: dict = {}
        if mode == "singleresidue":
            cols["Res"]      = torch.from_numpy(df["Res"].to_numpy(dtype=np.int32).copy()).to(_DTYPES["Res"])
            cols["ChainRes"] = df["ChainRes"].to_numpy(dtype=object)
            cols["AA"]       = torch.from_numpy(_aa_to_int(df["AA"])).to(_DTYPES["AA"])
        else:
            cols["Res1"] = torch.from_numpy(df["Res1"].to_numpy(dtype=np.int32).copy()).to(_DTYPES["Res1"])
            cols["Res2"] = torch.from_numpy(df["Res2"].to_numpy(dtype=np.int32).copy()).to(_DTYPES["Res2"])
        cols["FrstIndex"] = torch.from_numpy(
            df["FrstIndex"].to_numpy(dtype=np.float32).copy()).to(_DTYPES["FrstIndex"])

        pieces.append((np.array([stem], dtype=object),
                       torch.tensor([len(df)], dtype=torch.long),
                       cols))

    return _merge(pieces, columns)


def read_store(shard_dir, done_sources, wanted, mode="singleresidue") -> Store:
    """Unified reader: shards first, ``.done`` dirs for anything not found there.

    Pass ``shard_dir=None`` to read only from ``.done`` dirs, or
    ``done_sources=None`` / ``[]`` to read only from shards.
    """
    from .shards import read_shards

    columns = COLUMNS[mode]
    wanted  = set(wanted)

    shard_store = read_shards(shard_dir, wanted, mode) if shard_dir else _merge([], columns)
    remaining   = wanted - set(shard_store.ids.tolist())

    if remaining and done_sources:
        done_store = read_done_dirs(done_sources, remaining, mode)
        if len(done_store.ids):
            return _merge(
                [(shard_store.ids, shard_store.length, shard_store.cols),
                 (done_store.ids,  done_store.length,  done_store.cols)],
                columns,
            )

    return shard_store
