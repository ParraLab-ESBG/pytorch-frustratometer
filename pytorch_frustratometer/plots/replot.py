"""Re-draw frustration figures from results that already exist on disk.

Supported inputs (see :func:`discover`):

* a single ``<stem>.done`` directory,
* a directory that contains many ``*.done`` directories (searched recursively),
* a text file listing any of the above (one path per line, ``#`` comments allowed),
* a shard directory written with ``run --shard-output`` (parquet, hdf5 or h5native).

Nothing is recomputed: the per-protein ``*_singleresidue`` / ``*_mutational`` /
``*_configurational`` / ``*_smooth`` tables are read and handed to the same figure functions
that ``run --draw-figure`` uses.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_MODES = ("mutational", "configurational", "smooth")
CONTACT_MUT = "contact-mutations"   # aggregate per-contact mutation figure (needs --DMFS)
ALL_MODES = ("singleresidue",) + PAIR_MODES
_SHARD_GLOBS = ("shard_*.parquet", "shard_*.h5", "shard_*.h5native")


def _is_shard_dir(path: Path) -> bool:
    return path.is_dir() and any(next(path.rglob(g), None) for g in _SHARD_GLOBS)


def discover(inputs) -> tuple[list[Path], list[Path]]:
    """Resolve CLI inputs to ``(done_dirs, shard_dirs)``."""
    done: list[Path] = []
    shards: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_file():
            for line in path.read_text().splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    add(Path(line))
            return
        key = path.resolve()
        if key in seen:
            return
        seen.add(key)
        if path.name.endswith(".done"):
            done.append(path)
        elif _is_shard_dir(path):
            shards.append(path)
        else:
            found = sorted(p for p in path.rglob("*.done") if p.is_dir())
            for p in found:
                if p.resolve() not in seen:
                    seen.add(p.resolve())
                    done.append(p)

    for item in inputs:
        add(Path(item))
    return done, shards


def _configure(image_formats, render_structure, verbose):
    from . import per_protein as pp, singleresidue as sr, mutations as mu
    pp._FORMATS = sr._FORMATS = mu._FORMATS = list(image_formats)
    pp._RENDER_STRUCTURE = bool(render_structure)
    pp._VERBOSE = sr._VERBOSE = bool(verbose)


def _wanted_modes(modes):
    modes = [m.lower() for m in modes] if modes else ["all"]
    if "all" in modes:
        return set(ALL_MODES) | {CONTACT_MUT}
    return set(modes)


def _parse_residue(spec: str):
    """'45' -> (None, 45); 'A:45' -> ('A', 45)."""
    chain, _, num = str(spec).rpartition(":")
    return (chain or None), int(num)


def plot_residues(stem, dmfs_file, residues, fig_dir: Path) -> int:
    """Draw the single-residue 20-variant plot for each requested residue.

    ``dmfs_file`` is a ``*_singleresidue_mutations`` text table (AA_mutant as letters).
    Per-contact figures are drawn separately by :func:`plot_residue_contacts_for_mode`,
    which reads the pairwise mutational/configurational tables rather than this one.
    """
    from .mutations import plot_mutate_res, plot_delta_frus, _AA_TO_IDX, _savefig
    df = pd.read_csv(dmfs_file, sep=r"\s+")
    if "Res" in df:
        df["Res"] = pd.to_numeric(df["Res"], errors="coerce")
    fig_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for spec in residues:
        chain, num = _parse_residue(spec)
        sel = df[df["Res"] == num]
        if chain is not None and "ChainRes" in sel:
            sel = sel[sel["ChainRes"].astype(str) == chain]
        if sel.empty:
            print(f"[plot] {stem}: residue {spec} not found in singleresidue scan", flush=True)
        else:
            row = np.full(20, np.nan, dtype=np.float32)
            for aa, fi in zip(sel["AA_mutant"], sel["FrstIndex"]):
                if aa in _AA_TO_IDX:
                    row[_AA_TO_IDX[aa]] = fi
            native = _AA_TO_IDX.get(str(sel["AA_native"].iloc[0]), 0)
            ax = plot_mutate_res(row, 0, native, res_num=num, stem=stem)
            tag = f"{chain}{num}" if chain else str(num)
            _savefig(ax.figure, fig_dir / f"{stem}_mutate_res_{tag}.png")
            n += 1

            # Single-residue frustration is per-position rather than per-contact, so the
            # informative companion figure is the change relative to the native residue.
            try:
                plot_delta_frus(stem, num, dmfs_file, fig_dir, chain=chain)
                n += 1
            except Exception as exc:
                print(f"[plot] {stem} delta-frus res {spec}: {exc}", flush=True)

    return n


def plot_residue_contacts_for_mode(stem, residues, mut_file, pair_file,
                                   fig_dir: Path, mode: str) -> int:
    """Draw the per-residue contact figure for one pairwise mode.

    For each requested residue this plots every substitution at every contact the
    residue makes, which is the figure that answers "how frustrated is this position,
    and what would fix it". It needs only the pairwise DMFS tables
    (``*_<mode>_mutations`` + ``*_<mode>``), so it is drawn for mutational and
    configurational independently of whether a single-residue scan exists.
    """
    from .contact_mutations import plot_mutate_res as _plot_contact_mutate_res
    fig_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for spec in residues:
        _chain, num = _parse_residue(spec)
        try:
            _plot_contact_mutate_res(stem=stem, res_num=num, mut_file=mut_file,
                                     pair_file=pair_file, out_dir=fig_dir, mode=mode)
            n += 1
        except Exception as exc:
            print(f"[plot] {stem} {mode} contact plot res {spec}: {exc}", flush=True)
    return n


def _plot_files(stem, files: dict, pdb_file, fig_dir: Path, modes, dmfs_file=None, residues=(),
                contact_files=None):
    """Draw every figure for one protein from {mode: results-file}. Returns count of figures attempted.

    ``contact_files`` maps a pairwise mode -> (``*_<mode>_mutations``, ``*_<mode>``).
    """
    from .per_protein import make_per_protein_figure, make_pairwise_figure
    contact_files = contact_files or {}
    n = 0
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "singleresidue" in modes and "singleresidue" in files:
        make_per_protein_figure(stem, files["singleresidue"], pdb_file, fig_dir)
        n += 1
    for mode in PAIR_MODES:
        if mode in modes and mode in files:
            make_pairwise_figure(stem, files[mode], pdb_file, fig_dir, mode=mode)
            n += 1
    if CONTACT_MUT in modes:
        from .contact_mutations import plot_contact_mutation_summary
        for mode, cf in contact_files.items():
            # Tag the stem so mutational and configurational summaries don't collide.
            plot_contact_mutation_summary(f"{stem}_{mode}", *cf, fig_dir)
            n += 1
    if "singleresidue" in modes and dmfs_file is not None:
        from .mutations import draw_scanning_from_file
        draw_scanning_from_file(dmfs_file, out_dir=fig_dir)
        n += 1
        if residues:
            n += plot_residues(stem, dmfs_file, residues, fig_dir)
    # Per-residue contact figures for every pairwise mode with DMFS data. Previously these
    # were nested under singleresidue, so --residue drew nothing without a single-residue
    # scan even when mutational/configurational DMFS tables were present.
    if residues:
        for mode, cf in contact_files.items():
            if mode in modes:
                n += plot_residue_contacts_for_mode(stem, residues, *cf, fig_dir, mode)
    return n


# ── .done directories ────────────────────────────────────────────────────────

def _find_in_done(done_dir: Path):
    """Return (stem, {mode: file}, structure_file, dmfs_file) for a ``<stem>.done`` directory."""
    stem = done_dir.name[:-len(".done")]
    data = done_dir / "FrustrationData"
    if not data.is_dir():
        return stem, {}, None, None
    files = {}
    for mode in ALL_MODES:
        for ext in ("pdb", "cif", "bcif", "mmtf"):
            cand = data / f"{stem}.{ext}_{mode}"
            if cand.exists():
                files[mode] = cand
                break
    pdb = next((data / f"{stem}.{e}" for e in ("pdb", "cif", "bcif", "mmtf")
                if (data / f"{stem}.{e}").exists()), data / f"{stem}.pdb")
    dmfs = next((data / f"{stem}.{e}_singleresidue_mutations" for e in ("pdb", "cif", "bcif", "mmtf")
                 if (data / f"{stem}.{e}_singleresidue_mutations").exists()), None)
    return stem, files, pdb, dmfs


def replot_done_dir(done_dir: Path, modes, output_dir: Path | None = None, residues=()) -> int:
    stem, files, pdb, dmfs = _find_in_done(done_dir)
    from .contact_mutations import _find
    data = done_dir / "FrustrationData"
    # Every pairwise mode that has a DMFS table, not just mutational.
    contact = {}
    for _mode in PAIR_MODES:
        _mut, _pair = _find(data, stem, f"{_mode}_mutations"), files.get(_mode)
        if _mut and _pair:
            contact[_mode] = (_mut, _pair)
    if not files:
        print(f"[plot] {done_dir}: no frustration results found — skipped", flush=True)
        return 0
    fig_dir = (output_dir / done_dir.name / "Visualizations") if output_dir else done_dir / "Visualizations"
    return _plot_files(stem, files, pdb, fig_dir, modes, dmfs, residues, contact)


# ── shards (parquet / hdf5) ───────────────────────────────────────────────────

def _aa_letter(series: pd.Series) -> pd.Series:
    from ..structure.residue_constants import ID_TO_AA
    return series.map(lambda v: ID_TO_AA.get(int(v), "X") if pd.notna(v) else "X")


DMFS_MODES = tuple(f"{m}_dmfs" for m in PAIR_MODES)
_TABLE_MODES = ("singleresidue", "singleresidue_mutations", *PAIR_MODES, *DMFS_MODES)
# shard_{mode}_{bucket}[_rank{r}]_{idx}.{ext}
_SHARD_RE = re.compile(r"^shard_(?P<mode>.+)_(?P<bucket>normal|large)(?:_rank\d+)?_(?P<idx>\d+)$")


def _shard_files(shard_dir: Path):
    """Yield ``(mode, path, fmt)`` for tabular shards, parsing the mode from the filename.

    Globbing ``shard_{mode}_*`` matches any longer mode sharing that prefix, so
    ``shard_configurational_*`` also picked up ``shard_configurational_dmfs_*`` (feeding a
    DMFS table to the pairwise plotter) and ``shard_singleresidue_*`` picked up
    ``shard_singleresidue_mutations_*`` (reading it twice). Parsing avoids both.
    """
    for ext, fmt in ((".parquet", "parquet"), (".h5", "hdf5")):
        for path in sorted(shard_dir.rglob(f"shard_*{ext}")):
            m = _SHARD_RE.match(path.stem)
            if m and m.group("mode") in _TABLE_MODES:
                yield m.group("mode"), path, fmt


def _read_shard(path: Path, fmt: str, mode: str) -> pd.DataFrame:
    return pd.read_parquet(path) if fmt == "parquet" else pd.read_hdf(path, key=mode)


_PDB_ATOMS = ("N", "CA", "C", "CB", "O")


def _structure_tables(shard_dir: Path) -> list[tuple[Path, str]]:
    out = [(p, "parquet") for p in sorted(shard_dir.rglob("shard_structure_*.parquet"))]
    return out + [(p, "hdf5") for p in sorted(shard_dir.rglob("shard_structure_*.h5"))]


class _StructureStore:
    """Finds a protein's backbone coordinates in the ``structure`` shards and writes a PDB for PyMOL."""

    def __init__(self, shard_dir: Path):
        self.files = _structure_tables(shard_dir)
        self._where: dict[str, tuple[Path, str]] | None = None
        self._cache: tuple[Path, pd.DataFrame] | None = None

    def __bool__(self):
        return bool(self.files)

    def _index(self):
        self._where = {}
        for path, fmt in self.files:
            ent = (pd.read_parquet(path, columns=["entry"])["entry"] if fmt == "parquet"
                   else pd.read_hdf(path, key="structure")["entry"])
            for e in ent.unique():
                self._where.setdefault(_entry_stem(e), (path, fmt))

    def write_pdb(self, stem: str, out: Path) -> bool:
        if self._where is None:
            self._index()
        hit = self._where.get(stem)
        if hit is None:
            return False
        path, fmt = hit
        if self._cache is None or self._cache[0] != path:
            self._cache = (path, _read_shard(path, fmt, "structure"))
        table = self._cache[1]
        df = table[table["entry"].map(_entry_stem) == stem]
        return _write_backbone_pdb(out, df["Res"].to_numpy(), df["ChainRes"].to_numpy(),
                                   df["AA"].to_numpy(),
                                   np.stack([df[[f"{c}_{a}" for c in "xyz"]].to_numpy(dtype=float)
                                             for a in _PDB_ATOMS], axis=1))


def _write_backbone_pdb(out: Path, res, chains, aa_ids, X) -> bool:
    """Write N/CA/C/CB/O (X is [L, >=5, 3]) as a PDB; all-zero atoms and glycine CB are omitted."""
    from ..evo.shards import ONE_TO_THREE
    lines, serial = [], 1
    for i in range(len(res)):
        aa = _aa_letter(pd.Series([aa_ids[i]])).iloc[0]
        resn = ONE_TO_THREE.get(aa, "UNK")
        chain = (str(chains[i]) or "A")[0]
        for k, atom in enumerate(_PDB_ATOMS):
            x, y, z = (float(v) for v in X[i, k])
            if x == y == z == 0.0 or (atom == "CB" and aa == "G"):
                continue
            name = f" {atom:<3}" if len(atom) < 4 else atom
            lines.append(f"ATOM  {serial:5d} {name} {resn:>3} {chain}{int(res[i]):4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom[0]:>2}")
            serial += 1
    if not lines:
        return False
    out.write_text("\n".join(lines) + "\nEND\n")
    return True


def _entry_stem(entry) -> str:
    from ..evo.shards import entry_stem
    return entry_stem(entry)


def _dec(a):
    return np.array([c.decode() if isinstance(c, bytes) else str(c) for c in a], dtype=object)


def _h5native_tables(grp) -> tuple[dict, tuple | None]:
    """Per-mode DataFrames (+ optional (Res, ChainRes, AA, X) structure) of one h5native protein group."""
    tables = {}
    if "singleresidue" in grp:
        g = grp["singleresidue"]
        L = g["FrstIndex"].shape[0]
        d = {k: g[k][:] for k in ("Res", "AA", "FrstIndex", "FrstState") if k in g}
        d["ChainRes"] = _dec(g["ChainRes"][:]) if "ChainRes" in g else np.full(L, "A", object)
        d.setdefault("Res", np.arange(1, L + 1))
        tables["singleresidue"] = pd.DataFrame(d)
    for mode in PAIR_MODES:
        if mode in grp and "edge_index" in grp[mode]:
            g = grp[mode]
            ei = g["edge_index"][:]
            d = {"Res1": ei[0], "Res2": ei[1]}
            for k in ("FrstIndex", "FrstState", "Welltype", "AA1", "AA2",
                      "NativeEnergy", "DecoyEnergy", "SDEnergy",
                      "DensityRes1", "DensityRes2"):
                if k in g:
                    d[k] = g[k][:]
            # Chain ids are stored as fixed-width bytes and need decoding, which is why
            # they were previously dropped — leaving h5native pair tables without the
            # ChainRes1/ChainRes2 that parquet and hdf5 shards carry.
            for side in ("1", "2"):
                key = f"ChainRes{side}"
                d[key] = (_dec(g[key][:]) if key in g
                          else np.full(ei.shape[1], "A", object))
            tables[mode] = pd.DataFrame(d)
    if "mutation_scan" in grp and "singleresidue" in tables:
        sr = tables["singleresidue"]
        fi = grp["mutation_scan/ScanFrstIndex"][:]            # [L, 20]
        L = fi.shape[0]
        tables["singleresidue_mutations"] = pd.DataFrame({
            "Res": np.repeat(sr["Res"].to_numpy(), 20),
            "ChainRes": np.repeat(sr["ChainRes"].to_numpy(), 20),
            "AA_native": np.repeat(sr["AA"].to_numpy(), 20) if "AA" in sr else -1,
            "AA_mutant": np.tile(np.arange(20), L),
            "ScanFrstIndex": fi.reshape(-1),
        })
    struct = None
    if "structure" in grp and "singleresidue" in tables:
        sr = tables["singleresidue"]
        st = grp["structure"]
        struct = (st["Res"][:] if "Res" in st else sr["Res"].to_numpy(),
                  sr["ChainRes"].to_numpy(),
                  st["AA"][:] if "AA" in st else sr["AA"].to_numpy(),
                  st["atom_positions"][:])
    return tables, struct


def _draw_tables(stem, tables: dict, struct, fig_dir: Path, modes, render_structure: bool,
                 residues=()) -> int:
    """Write the tables as text files in a temp dir and draw every figure for one protein."""
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pdb = tmp / f"{stem}.pdb"
        if render_structure and not (struct is not None and _write_backbone_pdb(pdb, *struct)):
            print(f"[plot] {stem}: no coordinates in structure data", flush=True)
        files = {}
        for mode, df in tables.items():
            df = df.copy()
            if mode == "singleresidue_mutations":
                df["AA_native"] = _aa_letter(df["AA_native"])
                df["AA_mutant"] = _aa_letter(df["AA_mutant"])
                df = df.rename(columns={"ScanFrstIndex": "FrstIndex"})
            elif mode == "singleresidue" and "AA" in df:
                df["AA"] = _aa_letter(df["AA"])
            files[mode] = tmp / f"{stem}.pdb_{mode}"
            df.to_csv(files[mode], sep=" ", index=False)
        try:
            n += _plot_files(stem, {m: f for m, f in files.items() if m != "singleresidue_mutations"},
                             pdb, fig_dir, modes, files.get("singleresidue_mutations"), residues)
        except Exception as exc:
            print(f"[plot] {stem}: {exc}", flush=True)
    return n


def _replot_h5native(shard_dir: Path, modes, output_dir: Path, entries, render_structure: bool,
                     residues=()) -> int:
    import h5py
    n = 0
    for path in sorted(shard_dir.rglob("shard_*.h5native")):
        with h5py.File(path, "r") as hf:
            for entry in _dec(hf["entries"][:]):
                stem = _entry_stem(entry)
                if entries is not None and stem not in entries:
                    continue
                tables, struct = _h5native_tables(hf[entry])
                fig_dir = output_dir / f"{stem}.done" / "Visualizations"
                n += _draw_tables(stem, tables, struct, fig_dir, modes, render_structure, residues)
    return n


def replot_shard_dir(shard_dir: Path, modes, output_dir: Path, entries=None,
                     render_structure: bool = False, residues=()) -> int:
    """Re-plot every protein in tabular shards under *shard_dir* into ``<output_dir>/<stem>.done/Visualizations``."""
    n = _replot_h5native(shard_dir, modes, output_dir, entries, render_structure, residues)
    structures = _StructureStore(shard_dir) if render_structure else None
    if render_structure and not structures and not any(shard_dir.rglob("shard_*.h5native")):
        print(f"[plot] {shard_dir}: no structure shards found — structure panels skipped "
              "(re-run with --shard-save-structure to store coordinates)", flush=True)
    # Pass 1 — the small per-mode tables, grouped so each protein is drawn once with all
    # of its modes rather than once per mode.
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for mode, path, fmt in _shard_files(shard_dir):
        if mode in DMFS_MODES:
            continue
        table = _read_shard(path, fmt, mode)
        for entry, df in table.groupby("entry", sort=False):
            stem = _entry_stem(entry)
            if entries is not None and stem not in entries:
                continue
            frames.setdefault(stem, {})[mode] = df.copy()
        del table

    for stem, by_mode in frames.items():
        fig_dir = output_dir / f"{stem}.done" / "Visualizations"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            files, dmfs_file = {}, None
            for mode, df in by_mode.items():
                df = df.drop(columns=["entry"]).copy()
                if mode == "singleresidue_mutations":
                    df["AA_native"] = _aa_letter(df["AA_native"])
                    df["AA_mutant"] = _aa_letter(df["AA_mutant"])
                    df = df.rename(columns={"ScanFrstIndex": "FrstIndex"})
                    dmfs_file = tmp / f"{stem}.pdb_singleresidue_mutations"
                    df.to_csv(dmfs_file, sep=" ", index=False)
                    continue
                if mode == "singleresidue":
                    df["AA"] = _aa_letter(df["AA"])
                out = tmp / f"{stem}.pdb_{mode}"
                df.to_csv(out, sep=" ", index=False)
                files[mode] = out
            pdb = tmp / f"{stem}.pdb"
            if structures and not structures.write_pdb(stem, pdb):
                print(f"[plot] {stem}: no coordinates in structure shards", flush=True)
            try:
                n += _plot_files(stem, files, pdb, fig_dir, modes, dmfs_file, residues)
            except Exception as exc:
                print(f"[plot] {stem}: {exc}", flush=True)

    # Pass 2 — contact figures from the DMFS tables. These are ~400x the size of the
    # pairwise tables, so they are streamed one shard file at a time and handed to the
    # plotters as DataFrames; nothing is round-tripped through text.
    for mode, path, fmt in _shard_files(shard_dir):
        if mode not in DMFS_MODES:
            continue
        base = mode[: -len("_dmfs")]
        if base not in modes and CONTACT_MUT not in modes:
            continue
        table = _read_shard(path, fmt, mode)
        for entry, mut_df in table.groupby("entry", sort=False):
            stem = _entry_stem(entry)
            if entries is not None and stem not in entries:
                continue
            pair_df = frames.get(stem, {}).get(base)
            if pair_df is None:
                print(f"[plot] {stem}: {mode} shard has no matching {base} table — "
                      "contact figures skipped", flush=True)
                continue
            n += _plot_contacts_from_frames(
                stem, mut_df, pair_df, output_dir / f"{stem}.done" / "Visualizations",
                modes, base, residues)
        del table
    return n


def _plot_contacts_from_frames(stem, mut_df, pair_df, fig_dir: Path, modes,
                               mode: str, residues) -> int:
    """Draw the DMFS contact figures for one protein directly from in-memory tables."""
    from .contact_mutations import plot_contact_mutation_summary
    fig_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    if CONTACT_MUT in modes:
        try:
            # Tag the stem so mutational and configurational summaries don't collide.
            plot_contact_mutation_summary(f"{stem}_{mode}", mut_df, pair_df, fig_dir)
            n += 1
        except Exception as exc:
            print(f"[plot] {stem} {mode} contact summary: {exc}", flush=True)
    if residues and mode in modes:
        n += plot_residue_contacts_for_mode(stem, residues, mut_df, pair_df, fig_dir, mode)
    return n
