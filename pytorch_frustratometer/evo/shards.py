"""Read frustration from precomputed PyTorch-frustratometer shards into flat tensor stores.

Four shard layouts are understood (see ``pytorch_frustratometer.data.shard_formats``):

    parquet   shard_{mode}_{bucket}[_rank{r}]_{idx}.parquet
    hdf5      shard_{mode}_{bucket}[_rank{r}]_{idx}.h5          (key=mode)
    h5native  shard_{bucket}[_rank{r}]_{idx}.h5native           (one group per protein, all modes)

``mode`` is ``singleresidue``, ``mutational`` or ``configurational``.

A :class:`Store` keeps every wanted entry back to back in one flat tensor per column plus
per-entry ``offset`` / ``length``, so later steps can gather with plain index arithmetic.
"""
import io
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
ONE_TO_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
PAIR_MODES = ("mutational", "configurational")

COLUMNS = {
    "singleresidue": ("Res", "ChainRes", "AA", "FrstIndex"),
    "mutational": ("Res1", "Res2", "FrstIndex"),
    "configurational": ("Res1", "Res2", "FrstIndex"),
}
_DTYPES = {"Res": torch.int32, "Res1": torch.int32, "Res2": torch.int32, "AA": torch.int8,
           "FrstIndex": torch.float32}


@dataclass
class Store:
    ids: np.ndarray      # [S] entry names
    length: torch.Tensor  # [S] rows per entry
    offset: torch.Tensor  # [S] first row of each entry
    cols: dict            # column -> flat tensor [sum(length)] (ChainRes: object ndarray)

    def index(self, names) -> torch.Tensor:
        """Store index of each name (-1 if absent)."""
        return torch.from_numpy(pd.Index(self.ids).get_indexer(names)).long()


def entry_stem(name) -> str:
    """Normalise a shard entry name (path / file name) to the MSA identifier."""
    name = Path(str(name)).name
    for suffix in (".gz", ".pdb", ".cif", ".ent"):
        name = name.removesuffix(suffix)
    return name


INDEX_NAME = "entries_index.parquet"
HDF5_INDEX_NAME = "entries_index.h5"


def _shard_entries(path):
    """Read and normalize the distinct entry IDs in one shard."""
    if path.suffix == ".parquet":
        entries = pd.read_parquet(path, columns=["entry"])["entry"]
    elif path.suffix == ".h5":
        entries = pd.read_hdf(path, key=path.name.split("_")[1])["entry"]
    else:
        import h5py

        with h5py.File(path, "r") as hf:
            entries = pd.Series(hf["entries"].asstr()[:])
    return entries.map(entry_stem).unique()


def build_index(shard_dir, fmt="auto", *, workers=1) -> pd.DataFrame:
    """Write an entry-to-shard index, using HDF5 for HDF5-only inputs in auto mode."""
    if fmt not in {"auto", "parquet", "hdf5"}:
        raise ValueError(f"Unknown index format: {fmt}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    shard_dir = Path(shard_dir)
    paths = sorted(path for path in shard_dir.rglob("shard_*")
                   if path.suffix in {".parquet", ".h5", ".h5native"})
    suffixes = {path.suffix for path in paths}

    def make_frames(entries):
        return [pd.DataFrame({"entry": ids, "file": str(path.relative_to(shard_dir))})
                for path, ids in zip(paths, entries)]

    if workers > 1 and len(paths) > 1:
        # Spawn clean interpreters so workers never inherit open HDF5 handles.
        workers = min(workers, len(paths))
        chunksize = max(1, min(8, len(paths) // (workers * 2)))
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=get_context("spawn")) as pool:
            frames = make_frames(pool.map(_shard_entries, paths, chunksize=chunksize))
    else:
        frames = make_frames(map(_shard_entries, paths))
    index = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({"entry": [], "file": []})
    use_hdf5 = fmt == "hdf5" or (fmt == "auto" and suffixes and ".parquet" not in suffixes)
    path = shard_dir / (HDF5_INDEX_NAME if use_hdf5 else INDEX_NAME)
    with NamedTemporaryFile(dir=shard_dir, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        if use_hdf5:
            import h5py

            with h5py.File(temp_path, "w") as hf:
                for column in ("entry", "file"):
                    hf.create_dataset(column, data=index[column].to_numpy(dtype=object),
                                      dtype=h5py.string_dtype())
        else:
            index.to_parquet(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return index


def _indexed_entries(shard_dir, wanted):
    """Find index rows for the requested entries."""
    indexes = [path for name in (INDEX_NAME, HDF5_INDEX_NAME)
               if (path := shard_dir / name).is_file()]
    if not indexes:
        return None
    path = max(indexes, key=lambda item: item.stat().st_mtime_ns)
    index = _load_index(path, path.stat().st_mtime_ns)
    return index.loc[index["entry"].isin(wanted)]


@lru_cache(maxsize=1)
def _load_index(path, modified_ns):
    if path.name == HDF5_INDEX_NAME:
        import h5py

        with h5py.File(path, "r") as hf:
            index = pd.DataFrame({column: hf[column].asstr()[:] for column in ("entry", "file")})
    else:
        index = pd.read_parquet(path)
    return index


def read_shards(shard_dir, wanted, mode="singleresidue") -> Store:
    """Flat :class:`Store` of the entries in ``wanted`` (first occurrence wins across shards).

    Reading stops once every wanted entry has been found.
    """
    shard_dir = Path(shard_dir)
    wanted = set(wanted)
    columns = COLUMNS[mode]
    pieces, found = [], set()
    entries = _indexed_entries(shard_dir, wanted)
    allowed = None if entries is None else set(entries["file"])

    def usable(paths):
        return [p for p in paths if allowed is None or str(p.relative_to(shard_dir)) in allowed]

    def collect(piece_iter):
        for piece in piece_iter:
            pieces.append(piece)
            found.update(piece[0])
        return wanted <= found

    tabular = (
        (usable(sorted(shard_dir.rglob("shard_%s_*.parquet" % mode))),
         lambda path: pd.read_parquet(path, columns=["entry", *columns])),
        (usable(sorted(shard_dir.rglob("shard_%s_*.h5" % mode))), lambda path: pd.read_hdf(path, key=mode)),
    )
    done = False
    for files, load in tabular:
        for path in files:
            done = collect([_split_table(load(path), wanted - found, columns)])
            if done:
                break
        if done:
            break
    if not done:
        paths = usable(sorted(shard_dir.rglob("shard_*.h5native")))
        workers = int(os.environ.get("FRUSTRAEVO_SHARD_READERS", "1"))
        if workers < 1:
            raise ValueError("FRUSTRAEVO_SHARD_READERS must be at least 1")
        if paths and entries is not None and not entries["entry"].duplicated().any():
            by_file = entries.groupby("file")["entry"].agg(set)
            requests = [by_file[str(path.relative_to(shard_dir))] - found for path in paths]
            read = partial(_read_h5native, mode=mode, columns=columns)
            if workers == 1 or len(paths) == 1:
                collect(map(read, paths, requests))
            else:
                read_arrays = partial(_read_h5native_arrays, mode=mode, columns=columns)
                with ProcessPoolExecutor(max_workers=min(workers, len(paths)),
                                         mp_context=get_context("spawn")) as pool:
                    for ids, lengths, arrays in pool.map(read_arrays, paths, requests, chunksize=8):
                        pieces.append((ids, torch.from_numpy(lengths), {
                            key: array if key == "ChainRes" else torch.from_numpy(array)
                            for key, array in arrays.items()
                        }))
        else:
            for path in paths:
                if collect([_read_h5native(path, wanted - found, mode, columns)]):
                    break
    return _merge(pieces, columns)


def _split_table(table: pd.DataFrame, wanted, columns):
    stems = table["entry"].map(entry_stem)
    table, stems = table[stems.isin(wanted)], stems[stems.isin(wanted)]
    codes, uniques = pd.factorize(stems)
    order = np.argsort(codes, kind="stable")
    table = table.iloc[order]
    lengths = np.bincount(codes, minlength=len(uniques))
    cols = {key: table[key].to_numpy() if key == "ChainRes"
            else torch.from_numpy(table[key].to_numpy().copy()).to(_DTYPES[key]) for key in columns}
    return np.asarray(uniques, dtype=object), torch.from_numpy(lengths).long(), cols



def _read_h5native_arrays(path, wanted, mode, columns):
    """Return NumPy arrays across processes to avoid per-tensor shared-memory handles."""
    ids, lengths, cols = _read_h5native(path, wanted, mode, columns)
    return ids, lengths.numpy(), {
        key: value if key == "ChainRes" else value.numpy()
        for key, value in cols.items()
    }


def _read_h5native(path, wanted, mode, columns):
    """Read wanted entries for *mode* from a native h5py shard file."""
    import h5py
    ids_out, lengths_out, col_bufs = [], [], {k: [] for k in columns}

    with h5py.File(path, "r") as hf:
        raw_entries = hf["entries"][:]
        file_entries = [e.decode() if isinstance(e, bytes) else e for e in raw_entries]

        for entry in file_entries:
            stem = entry_stem(entry)
            if stem not in wanted:
                continue
            grp = hf.get(entry)
            if grp is None or mode not in grp:
                continue
            mg = grp[mode]

            if mode == "singleresidue":
                L = mg["FrstIndex"].shape[0]
                res = mg["Res"][:].astype(np.int32) if "Res" in mg else np.full(L, -1, dtype=np.int32)
                # Older shards can retain the batch's trailing padding. Residue
                # number zero is valid, so also check the stored coordinates.
                if L and res[-1] == 0 and "structure/atom_positions" in grp:
                    positions = grp["structure/atom_positions"]
                    if positions.shape[0] == L:
                        numbered = np.flatnonzero(res)
                        start = int(numbered[-1]) + 1 if numbered.size else 0
                        located = np.flatnonzero(np.any(positions[start:] != 0, axis=(1, 2)))
                        L = start + int(located[-1]) + 1 if located.size else start
                fi = torch.from_numpy(mg["FrstIndex"][:L].astype(np.float32))
                aa  = torch.from_numpy(mg["AA"][:L].astype(np.int8)) if "AA" in mg \
                      else torch.full((L,), -1, dtype=torch.int8)
                if "ChainRes" in mg:
                    cr_raw = mg["ChainRes"][:L]
                    chain = np.array([c.decode() if isinstance(c, bytes) else c
                                      for c in cr_raw], dtype=object)
                else:
                    chain = np.full(L, "", dtype=object)
                col_map = {"Res": torch.from_numpy(res[:L]), "AA": aa, "FrstIndex": fi, "ChainRes": chain}
                n = L
            else:
                if "edge_index" not in mg:
                    continue
                ei = mg["edge_index"][:]           # [2, E]
                E  = ei.shape[1]
                fi = torch.from_numpy(mg["FrstIndex"][:].astype(np.float32)) if "FrstIndex" in mg \
                     else torch.zeros(E, dtype=torch.float32)
                r1 = torch.from_numpy(ei[0].astype(np.int32))
                r2 = torch.from_numpy(ei[1].astype(np.int32))
                col_map = {"Res1": r1, "Res2": r2, "FrstIndex": fi}
                n = E

            ids_out.append(stem)
            lengths_out.append(n)
            for key in columns:
                col_bufs[key].append(col_map[key])

    if not ids_out:
        return np.empty(0, dtype=object), torch.zeros(0, dtype=torch.long), {k: _empty(k) for k in columns}

    cols = {}
    for key in columns:
        if key == "ChainRes":
            cols[key] = np.concatenate(col_bufs[key])
        else:
            cols[key] = torch.cat(col_bufs[key]).to(_DTYPES[key])
    return np.asarray(ids_out, dtype=object), torch.tensor(lengths_out, dtype=torch.long), cols


def _empty(key):
    return np.empty(0, dtype=object) if key == "ChainRes" else torch.zeros(0, dtype=_DTYPES[key])


def _merge(pieces, columns) -> Store:
    if not pieces:
        return Store(np.empty(0, dtype=object), torch.zeros(0, dtype=torch.long),
                     torch.zeros(0, dtype=torch.long), {k: _empty(k) for k in columns})
    ids = np.concatenate([p[0] for p in pieces])
    length = torch.cat([p[1] for p in pieces])
    cols = {key: np.concatenate([p[2][key] for p in pieces]) if key == "ChainRes"
            else torch.cat([p[2][key] for p in pieces]) for key in columns}
    return Store(ids, length, torch.cumsum(length, 0) - length, cols)


def read_mode_shards(shard_dir, mode: str = "singleresidue"):
    """Every shard for one mode under `shard_dir`, concatenated.

    The plain-DataFrame counterpart to read_shards() above, which takes an
    entry set and returns a Store. Consumers that just want the whole mode
    were writing this themselves -- three copies of it existed in
    FrustrAI-Fold alone, and one of them hardcoded
    "shard_<mode>_normal_0000.parquet". A 502-residue structure shards into a
    "large" bucket and splits across several files, so that copy found
    nothing and every contact lookup reported "unavailable" while the data sat
    there under another name. The glob is deliberately loose about the bucket.

    Returns None when there are no shards, so a caller can tell "not computed"
    from "computed and empty".
    """
    hits = sorted(Path(shard_dir).glob(f"shard_{mode}_*.parquet"))
    if not hits:
        return None
    if len(hits) == 1:
        return pd.read_parquet(hits[0])
    return pd.concat((pd.read_parquet(h) for h in hits), ignore_index=True)


def normalize_evo_shards(source: Path, destination: Path, contact_maps=False):
    shards = sorted(source.glob("shard_singleresidue_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No single-residue Parquet shards in {source}")
    destination.mkdir(parents=True, exist_ok=True)
    if contact_maps:
        for mode in ("mutational", "configurational"):
            pair_shards = sorted(source.glob(f"shard_{mode}_*.parquet"))
            if not pair_shards:
                raise FileNotFoundError(f"No {mode} Parquet shards in {source}")
            shards.extend(pair_shards)
    for shard in shards:
        frame = pd.read_parquet(shard)
        columns = (("Res", np.int32), ("AA", np.int8)) if "AA" in frame else (
            ("Res1", np.int32), ("Res2", np.int32))
        print(f"{shard.name}: {len(frame)} scored rows", flush=True)
        for column, dtype in (*columns, ("FrstIndex", np.float32)):
            data = frame[column]
            if column == "AA" and pd.api.types.is_string_dtype(data):
                codes = {aa: i for i, aa in enumerate(AA_ORDER + "X")}
                labels = data.astype("string").str.upper()
                data = labels.map(codes).where(labels.isin(codes), labels)
            values = pd.to_numeric(data, errors="raise")
            if np.issubdtype(dtype, np.integer):
                limits = np.iinfo(dtype)
                if not (values.between(limits.min, limits.max) & (values % 1 == 0)).all():
                    raise ValueError(f"{shard.name}: invalid integer values in {column}")
            frame[column] = values.astype(dtype)
        frame.to_parquet(destination / shard.name, index=False)
