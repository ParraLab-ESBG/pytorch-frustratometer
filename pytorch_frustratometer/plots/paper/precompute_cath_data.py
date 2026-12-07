"""
Pre-compute CATH frustration data into parquet files so that all figure
scripts can load data instantly instead of re-reading 34k CSV files each.

Run once per (ptf_dir, fr_dir) combination before running the figure scripts.

Outputs (in --out-dir):
  ptf_fr_singleresidue.parquet    — columns: domain, pred, true, gly
  ptf_fr_mutational.parquet       — columns: domain, pred, true, gly
  ptf_fr_configurational.parquet  — columns: domain, pred, true, gly
  fr_consistency_singleresidue.parquet  — columns: domain, fi_1, fi_2
  fr_consistency_mutational.parquet
  fr_consistency_configurational.parquet
  smooth.parquet                  — columns: domain, Res1, Res2, ChainRes1, ChainRes2,
                                             PtfSmooth, PtfMut, RefSmooth

Usage:
    python -m pytorch_frustratometer.plots.paper.precompute_cath_data \\
        --ptf-dir   results/final_best_results_real_completed_pdb \\
        --fr-dir    ../dompdb_v4.4 \\
        --out-dir   results/precomputed_cath

    # also precompute FR self-consistency:
    python -m pytorch_frustratometer.plots.paper.precompute_cath_data \\
        --ptf-dir   results/final_best_results_real_completed_pdb \\
        --fr-dir    ../dompdb_v4.4 \\
        --fr-rerun-dir ../dompdb_v4.4_rerun \\
        --out-dir   results/precomputed_cath

    # also precompute smooth frustration:
    python -m pytorch_frustratometer.plots.paper.precompute_cath_data \\
        --ptf-dir   results/cath_decoys2000 \\
        --fr-dir    ../dompdb_v4.4 \\
        --out-dir   results/precomputed_cath \\
        --smooth
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

MODES = ["singleresidue", "mutational", "configurational"]

# Total concurrent file readers (split across processes as threads)
_DEFAULT_WORKERS = 128


def _load_domain_list(path: Path) -> list[str]:
    """Read a plain-text file of domain names (one per line, no extension)."""
    lines = path.read_text().splitlines()
    domains = []
    for l in lines:
        l = l.strip()
        if not l:
            continue
        # Strip path prefix and .pdb suffix if present (e.g. ../dompdb_v4.4/1abc.pdb → 1abc)
        stem = Path(l).stem   # removes one extension
        if stem.endswith(".pdb"):
            stem = stem[:-4]  # handle double .pdb.pdb edge case
        domains.append(stem)
    return domains


# Columns we ever use — everything else is skipped at parse time.
_WANT_COLS = frozenset({"Res", "ChainRes", "Res1", "Res2", "ChainRes1", "ChainRes2",
                        "FrstIndex", "AA", "AA1", "AA2"})
# Same values as paper_figures._JOIN_KEYS / _PAIR_MODES; duplicated so worker
# processes don't have to import the plotting stack (~20 s per import).
_JOIN_KEYS = {
    "singleresidue":   ["Res"],
    "mutational":      ["Res1", "Res2"],
    "configurational": ["Res1", "Res2"],
}
_PAIR_MODES = {"mutational", "configurational"}
_GLY_INT = 5  # GLY amino acid index in the integer encoding used by frustratometer


def _candidate_paths(domain: str, results_dir: Path, mode: str) -> tuple[Path, Path]:
    """Expected file locations for *domain*, in the order they are tried.

    No stat()/exists() — on GPFS that costs as much as just opening the file.
    Readers try each path and treat a failed open as "missing".
    """
    return (results_dir / f"{domain}.done" / "FrustrationData" / f"{domain}.pdb_{mode}",
            results_dir / f"{domain}.frustratometer3.{mode}")


def _read_table(path):
    """Parse one frustration output file (needed columns only); None on any failure."""
    try:
        df = pd.read_csv(path, sep=" ", skipinitialspace=True, comment="#",
                         usecols=lambda c: c in _WANT_COLS)
    except Exception:
        return None
    if "FrstIndex" not in df.columns:
        return None
    df["FrstIndex"] = pd.to_numeric(df["FrstIndex"], errors="coerce")
    return df.dropna(subset=["FrstIndex"])


def _read_first(domain: str, results_dir: Path, mode: str):
    """Read the first loadable layout for *domain*; None if none can be read."""
    for p in _candidate_paths(domain, results_dir, mode):
        df = _read_table(p)
        if df is not None:
            return df
    return None


def _discover_domains(results_dir: Path) -> list[str]:
    """Domain stems from a single listing of *results_dir* (no per-file checks)."""
    stems = set()
    for p in results_dir.glob("*.done"):
        stems.add(p.name[:-len(".done")])
    for p in results_dir.glob("*.frustratometer3.*"):
        stems.add(p.name.split(".")[0])
    return sorted(stems)


def _align_key_dtypes(left, right, keys):
    """Cast join keys to str only where the two sides disagree on dtype."""
    bad = [k for k in keys if left[k].dtype != right[k].dtype]
    if bad:
        left = left.astype({k: str for k in bad})
        right = right.astype({k: str for k in bad})
    return left, right


def _is_gly(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_integer_dtype(s):
        return (s == _GLY_INT).to_numpy()
    return s.astype(str).str.upper().isin(["GLY", "G"]).to_numpy()


# ---------------------------------------------------------------------------
# PTF vs FR  (pred / true)
# ---------------------------------------------------------------------------

def _ptf_fr_arrays(our_df, ref_df, mode, exclude_fi_zeros: bool = True):
    """Join one domain's PTF + FR tables → (pred, true, gly) float32/bool arrays, or None."""
    if our_df is None or ref_df is None or our_df.empty or ref_df.empty:
        return None

    # Drop FrustratometeR NaN→0 artefact (contacts FR couldn't compute)
    if exclude_fi_zeros:
        ref_df = ref_df[ref_df["FrstIndex"] != 0.0]

    pair_mode  = mode in _PAIR_MODES
    chain_keys = [c for c in (["ChainRes"] if not pair_mode
                               else ["ChainRes1", "ChainRes2"])
                  if c in our_df.columns and c in ref_df.columns]
    keys = [k for k in _JOIN_KEYS[mode] if k in our_df.columns and k in ref_df.columns] + chain_keys

    if not keys:
        n = min(len(our_df), len(ref_df))
        pred = our_df["FrstIndex"].to_numpy(np.float32)[:n]
        true = ref_df["FrstIndex"].to_numpy(np.float32)[:n]
        gly  = np.zeros(n, dtype=bool)
    else:
        aa_cols = (["AA"] if "AA" in our_df.columns
                   else [c for c in ("AA1", "AA2") if c in our_df.columns])
        left  = our_df[keys + ["FrstIndex"] + aa_cols]
        right = ref_df[keys + ["FrstIndex"]].rename(columns={"FrstIndex": "FrstIndex_ref"})
        left, right = _align_key_dtypes(left, right, keys)
        merged = left.merge(right, on=keys, how="inner")
        if merged.empty:
            return None
        pred = merged["FrstIndex"].to_numpy(np.float32)
        true = merged["FrstIndex_ref"].to_numpy(np.float32)
        if "AA" in aa_cols:
            gly = _is_gly(merged["AA"])
        elif aa_cols:
            gly = np.zeros(len(merged), dtype=bool)
            for c in aa_cols:
                gly |= _is_gly(merged[c])
        else:
            gly = np.zeros(len(merged), dtype=bool)

    ok = np.isfinite(pred) & np.isfinite(true)
    if not ok.any():
        return None
    return pred[ok], true[ok], gly[ok]


# ---------------------------------------------------------------------------
# FR self-consistency  (fi_1 / fi_2)
# ---------------------------------------------------------------------------

def _fr_fr_arrays(df1, df2, mode):
    """Join two FrustratometeR runs of one domain → (fi_1, fi_2) arrays, or None."""
    if df1 is None or df2 is None:
        return None
    if mode in _PAIR_MODES:
        keys = (["ChainRes1", "Res1", "ChainRes2", "Res2"]
                if "ChainRes1" in df1.columns and "ChainRes1" in df2.columns
                else ["Res1", "Res2"])
    else:
        keys = (["ChainRes", "Res"]
                if "ChainRes" in df1.columns and "ChainRes" in df2.columns
                else ["Res"])
    if not all(k in df1.columns and k in df2.columns for k in keys):
        n = min(len(df1), len(df2))
        v1 = df1["FrstIndex"].to_numpy(np.float32)[:n]
        v2 = df2["FrstIndex"].to_numpy(np.float32)[:n]
    else:
        left  = df1[keys + ["FrstIndex"]]
        # Keep the last row per key in run 2 (matches the previous dict lookup)
        right = df2[keys + ["FrstIndex"]].drop_duplicates(keys, keep="last")
        left, right = _align_key_dtypes(left, right, keys)
        merged = left.merge(right, on=keys, how="inner", suffixes=("_1", "_2"))
        v1 = merged["FrstIndex_1"].to_numpy(np.float32)
        v2 = merged["FrstIndex_2"].to_numpy(np.float32)
    ok = np.isfinite(v1) & np.isfinite(v2)
    if not ok.any():
        return None
    return v1[ok], v2[ok]


# ---------------------------------------------------------------------------
# Shard reading (parquet / hdf5 / h5native)
# ---------------------------------------------------------------------------

def _shard_cols(df: "pd.DataFrame") -> "pd.DataFrame | None":
    """Keep only the columns the comparison needs; drop rows with no usable FI."""
    df = df[[c for c in df.columns if c in _WANT_COLS]]
    if "FrstIndex" not in df.columns or df.empty:
        return None
    df = df.copy()
    df["FrstIndex"] = pd.to_numeric(df["FrstIndex"], errors="coerce")
    df = df.dropna(subset=["FrstIndex"])
    return df if not df.empty else None


def _load_shard_lookups(shard_dir: Path) -> dict[str, dict[str, "pd.DataFrame"]]:
    """Load every protein from a shard directory into ``{mode: {entry_stem: df}}``.

    Handles the tabular (parquet / hdf5) and native-HDF5 formats written by
    ``run --shard-output``. The reader helpers live in plots.replot, whose
    module-level imports are only pathlib/numpy/pandas — the heavy plotting stack
    is imported lazily inside its drawing functions, so this stays cheap.
    """
    from pytorch_frustratometer.plots.replot import (
        _shard_files, _read_shard, _h5native_tables, _entry_stem, _dec)

    result: dict[str, dict[str, pd.DataFrame]] = {m: {} for m in MODES}
    n_files = 0

    # ── tabular shards ───────────────────────────────────────────────────────
    for mode, path, fmt in _shard_files(shard_dir):
        if mode not in MODES:
            continue
        n_files += 1
        try:
            table = _read_shard(path, fmt, mode)
        except Exception as exc:
            log.warning("[shards] failed to load %s: %s", path.name, exc)
            continue
        for entry, df in table.groupby("entry", sort=False):
            keep = _shard_cols(df)
            if keep is not None:
                result[mode][_entry_stem(entry)] = keep
        del table

    # ── native-HDF5 shards ───────────────────────────────────────────────────
    h5n = sorted(shard_dir.rglob("shard_*.h5native"))
    if h5n:
        import h5py
        for path in h5n:
            n_files += 1
            try:
                with h5py.File(path, "r") as hf:
                    for entry in _dec(hf["entries"][:]):
                        tables, _ = _h5native_tables(hf[entry])
                        for mode in MODES:
                            if mode not in tables:
                                continue
                            keep = _shard_cols(tables[mode])
                            if keep is not None:
                                result[mode][_entry_stem(entry)] = keep
            except Exception as exc:
                log.warning("[shards] failed to load %s: %s", path.name, exc)

    if n_files == 0:
        raise FileNotFoundError(
            f"No parquet / hdf5 / h5native shard files found in {shard_dir}")
    log.info("[shards] read %d shard files from %s", n_files, shard_dir)
    for mode in MODES:
        log.info("[shards] mode=%-22s  %d domains loaded", mode, len(result[mode]))
    return result


# ---------------------------------------------------------------------------
# Combined pass: each FR file is read once and used for both outputs.
# Work runs in processes (parsing/merging is CPU-bound and threads serialise
# on the GIL); each process overlaps file I/O with a few threads.
# ---------------------------------------------------------------------------

def _domain_job(i, stem, mode, ptf_dir, fr_dir, rerun_dir, do_ptf, do_cons, exclude_fi_zeros, ptf_df=None):
    ref_df = _read_first(stem, fr_dir, mode)
    if ref_df is None:
        return i, None, None
    ptf = cons = None
    try:
        if do_ptf:
            our_df = ptf_df
            if our_df is None:
                if ptf_dir is None:
                    return i, None, None
                our_df = _read_first(stem, ptf_dir, mode)
            ptf = _ptf_fr_arrays(our_df, ref_df, mode, exclude_fi_zeros=exclude_fi_zeros)
        if do_cons:
            cons = _fr_fr_arrays(ref_df, _read_first(stem, rerun_dir, mode), mode)
    except Exception as exc:
        log.debug("worker failed for %s/%s: %s", stem, mode, exc)
    return i, ptf, cons


def _process_chunk(job):
    """Run one chunk of domains in a worker process; return concatenated arrays."""
    (items, mode, ptf_dir, fr_dir, rerun_dir, do_ptf, do_cons,
     exclude_fi_zeros, n_threads, ptf_chunk_lookup) = job
    p_idx, p_pred, p_true, p_gly = [], [], [], []
    c_idx, c_fi1, c_fi2 = [], [], []

    def _one(item):
        ptf_df = ptf_chunk_lookup.get(item[1]) if ptf_chunk_lookup else None
        return _domain_job(item[0], item[1], mode, ptf_dir, fr_dir, rerun_dir,
                           do_ptf, do_cons, exclude_fi_zeros, ptf_df=ptf_df)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for i, ptf, cons in pool.map(_one, items):
            if ptf is not None:
                pred, true, gly = ptf
                p_idx.append(np.full(len(pred), i, dtype=np.int32))
                p_pred.append(pred); p_true.append(true); p_gly.append(gly)
            if cons is not None:
                fi1, fi2 = cons
                c_idx.append(np.full(len(fi1), i, dtype=np.int32))
                c_fi1.append(fi1); c_fi2.append(fi2)

    def _cat(parts, dtype):
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    return (len(items),
            (_cat(p_idx, np.int32), _cat(p_pred, np.float32),
             _cat(p_true, np.float32), _cat(p_gly, bool)),
            (_cat(c_idx, np.int32), _cat(c_fi1, np.float32), _cat(c_fi2, np.float32)))


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))   # respects SLURM/SGE cpu binding
    except AttributeError:
        return os.cpu_count() or 1


def precompute_ptf_fr_and_consistency(samples_dir: Path | None, ref_dir: Path, out_dir: Path,
                                      rerun_dir: Path | None = None,
                                      n_workers: int = _DEFAULT_WORKERS,
                                      n_procs: int | None = None,
                                      skip_existing: bool = True,
                                      domains: list[str] | None = None,
                                      exclude_fi_zeros: bool = True,
                                      chunk_size: int = 100,
                                      ptf_shard_dir: Path | None = None):
    if domains is None:
        domains = _discover_domains(ref_dir)
        log.info("Found %d domains in %s", len(domains), ref_dir)
    else:
        domains = list(dict.fromkeys(domains))   # de-duplicate, keep order
        log.info("Using domain list (%d domains) — skipping filesystem scan", len(domains))
    if not domains:
        log.warning("no domains — nothing to do")
        return

    n_procs   = max(1, n_procs or _available_cpus())
    n_threads = max(1, n_workers // n_procs)   # --workers = total concurrent readers
    log.info("Using %d processes × %d threads", n_procs, n_threads)
    domain_cat = pd.CategoricalDtype(domains)

    # Load shard lookups once (all modes in one I/O pass) if shard dir is given
    shard_lookups: dict[str, dict] = {}
    if ptf_shard_dir is not None:
        shard_lookups = _load_shard_lookups(ptf_shard_dir)

    ptf_results: dict[str, tuple] = {}
    with ProcessPoolExecutor(max_workers=n_procs) as pool:
        for mode in MODES:
            ptf_path  = out_dir / f"ptf_fr_{mode}.parquet"
            cons_path = out_dir / f"fr_consistency_{mode}.parquet"
            do_ptf  = not (skip_existing and ptf_path.exists())
            do_cons = rerun_dir is not None and not (skip_existing and cons_path.exists())
            if not do_ptf:
                log.info("[ptf_fr/%s] %s already exists — skip", mode, ptf_path)
            if rerun_dir is not None and not do_cons:
                log.info("[fr_fr/%s] %s already exists — skip", mode, cons_path)
            if not (do_ptf or do_cons):
                continue

            mode_lookup = shard_lookups.get(mode)  # None → fall back to per-file reading
            items = list(enumerate(domains))
            jobs = [
                (items[s:s + chunk_size], mode, samples_dir, ref_dir, rerun_dir,
                 do_ptf, do_cons, exclude_fi_zeros, n_threads,
                 {item[1]: mode_lookup[item[1]] for item in items[s:s + chunk_size]
                  if item[1] in mode_lookup} if mode_lookup is not None else None)
                for s in range(0, len(items), chunk_size)
            ]

            p_parts, c_parts = [], []
            done = next_log = 0
            for n, p, c in pool.map(_process_chunk, jobs):
                p_parts.append(p); c_parts.append(c)
                done += n
                if done >= next_log:
                    log.info("[%s] %d / %d domains processed", mode, done, len(domains))
                    next_log += 5000

            if do_ptf:
                ptf_results[mode] = tuple(np.concatenate(col) for col in zip(*p_parts))
            if do_cons:
                idx, fi1, fi2 = (np.concatenate(col) for col in zip(*c_parts))
                if len(idx):
                    result = pd.DataFrame({
                        "domain": pd.Categorical.from_codes(idx, dtype=domain_cat),
                        "fi_1": fi1, "fi_2": fi2,
                    })
                    result.to_parquet(cons_path, index=False)
                    log.info("[fr_fr/%s] saved %d rows (%d domains) → %s",
                             mode, len(result), len(np.unique(idx)), cons_path)
                else:
                    log.warning("[fr_fr/%s] no data — skipping", mode)

    # Pairwise modes must cover the same domains (previously enforced via
    # file-existence indices; now enforced on what actually loaded).
    pair_domains = {}
    for m in ("mutational", "configurational"):
        if m in ptf_results:
            pair_domains[m] = set(np.unique(ptf_results[m][0]).tolist())
        else:
            try:
                d = pd.read_parquet(out_dir / f"ptf_fr_{m}.parquet", columns=["domain"])["domain"]
                pos = {s: i for i, s in enumerate(domains)}
                pair_domains[m] = {pos[s] for s in d.astype(str).unique() if s in pos}
            except Exception:
                pair_domains[m] = None
    shared = (pair_domains["mutational"] & pair_domains["configurational"]
              if None not in pair_domains.values() else None)

    for mode, (idx, pred, true, gly) in ptf_results.items():
        out_path = out_dir / f"ptf_fr_{mode}.parquet"
        if shared is not None and mode in ("mutational", "configurational"):
            keep = np.isin(idx, np.fromiter(shared, dtype=np.int32, count=len(shared)))
            idx, pred, true, gly = idx[keep], pred[keep], true[keep], gly[keep]
        if not len(idx):
            log.warning("[ptf_fr/%s] no data — skipping parquet write", mode)
            continue
        result = pd.DataFrame({
            "domain": pd.Categorical.from_codes(idx, dtype=domain_cat),
            "pred": pred, "true": true, "gly": gly,
        })
        result.to_parquet(out_path, index=False)
        log.info("[ptf_fr/%s] saved %d rows (%d domains) → %s",
                 mode, len(result), len(np.unique(idx)), out_path)


# ---------------------------------------------------------------------------
# Smooth frustration
# ---------------------------------------------------------------------------

_PAIR_KEYS = ["Res1", "Res2", "ChainRes1", "ChainRes2"]
_SMOOTH_COLS = _PAIR_KEYS + ["PtfSmooth", "PtfMut", "RefSmooth"]


def _smooth_frame(smooth_df, ref_sr, mut_df):
    """PTF smooth FI joined with FR fake smooth -(FI_i + FI_j) and PTF mutational FI.

    Same left joins as compare_smooth_frustration_cath.process_domain, on tables
    read with _read_table. Returns a DataFrame with _SMOOTH_COLS, or None.
    """
    if smooth_df is None or smooth_df.empty:
        return None
    if not all(k in smooth_df.columns for k in _PAIR_KEYS):
        return None
    df = smooth_df[_PAIR_KEYS + ["FrstIndex"]].rename(columns={"FrstIndex": "PtfSmooth"})
    df = df.astype({"ChainRes1": str, "ChainRes2": str})

    # FrustratometeR fake smooth via (Res, ChainRes) lookups for both residues
    ref_smooth = np.full(len(df), np.nan)
    if ref_sr is not None and {"Res", "ChainRes"} <= set(ref_sr.columns):
        sr = ref_sr[["Res", "ChainRes", "FrstIndex"]].astype({"ChainRes": str})
        fi = []
        for res, chain in (("Res1", "ChainRes1"), ("Res2", "ChainRes2")):
            left = df[[res, chain]]
            right = sr.rename(columns={"Res": res, "ChainRes": chain, "FrstIndex": "FI"})
            left, right = _align_key_dtypes(left, right, [res, chain])
            fi.append(left.merge(right, on=[res, chain], how="left")["FI"].to_numpy(float))
        if len(fi[0]) == len(df) and len(fi[1]) == len(df):
            ref_smooth = -(fi[0] + fi[1])
        else:
            # duplicate (Res, ChainRes) rows in the FR file — fall back to the slow path
            m = df.merge(sr.rename(columns={"Res": "Res1", "ChainRes": "ChainRes1", "FrstIndex": "FI_i"}),
                         on=["Res1", "ChainRes1"], how="left")
            df = m.merge(sr.rename(columns={"Res": "Res2", "ChainRes": "ChainRes2", "FrstIndex": "FI_j"}),
                         on=["Res2", "ChainRes2"], how="left")
            ref_smooth = -(df.pop("FI_i").to_numpy(float) + df.pop("FI_j").to_numpy(float))
    df["RefSmooth"] = ref_smooth

    # PTF mutational FI at the same contact pairs
    if mut_df is not None and all(k in mut_df.columns for k in _PAIR_KEYS):
        mut = mut_df[_PAIR_KEYS + ["FrstIndex"]].rename(columns={"FrstIndex": "PtfMut"})
        mut = mut.astype({"ChainRes1": str, "ChainRes2": str})
        left, mut = _align_key_dtypes(df, mut, _PAIR_KEYS)
        df = left.merge(mut, on=_PAIR_KEYS, how="left")
    else:
        df["PtfMut"] = np.nan
    return df[_SMOOTH_COLS]


def _smooth_job(i, stem, smooth_dir, mut_dir, ref_dir):
    try:
        smooth_df = _read_first(stem, smooth_dir, "smooth")
        if smooth_df is None:
            return None
        df = _smooth_frame(smooth_df,
                           _read_first(stem, ref_dir, "singleresidue"),
                           _read_first(stem, mut_dir, "mutational") if mut_dir else None)
    except Exception as exc:
        log.debug("[smooth] %s failed: %s", stem, exc)
        return None
    if df is None:
        return None
    df.insert(0, "domain_idx", np.int32(i))
    return df


def _smooth_chunk(job):
    """Run one chunk of domains in a worker process; return one concatenated frame."""
    items, smooth_dir, mut_dir, ref_dir, n_threads = job

    def _one(item):
        return _smooth_job(item[0], item[1], smooth_dir, mut_dir, ref_dir)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        frames = [df for df in pool.map(_one, items) if df is not None]
    return len(items), (pd.concat(frames, ignore_index=True) if frames else None)


def precompute_smooth(smooth_dir: Path, mut_dir: Path | None, ref_dir: Path,
                      out_dir: Path, n_workers: int = _DEFAULT_WORKERS,
                      n_procs: int | None = None,
                      skip_existing: bool = True, domains: list[str] | None = None,
                      chunk_size: int = 100):
    out_path = out_dir / "smooth.parquet"
    if skip_existing and out_path.exists():
        log.info("[smooth] %s already exists — skip", out_path)
        return

    if domains is None:
        domains = _discover_domains(smooth_dir)
    else:
        domains = list(dict.fromkeys(domains))
    # No per-file existence filtering: domains without a smooth file just return None
    log.info("[smooth] %d candidate domains in %s", len(domains), smooth_dir)
    if not domains:
        log.warning("[smooth] no smooth files found — skipping")
        return

    n_procs   = max(1, n_procs or _available_cpus())
    n_threads = max(1, n_workers // n_procs)
    log.info("[smooth] using %d processes × %d threads", n_procs, n_threads)
    items = list(enumerate(domains))
    jobs = [(items[s:s + chunk_size], smooth_dir, mut_dir, ref_dir, n_threads)
            for s in range(0, len(items), chunk_size)]

    frames = []
    done = next_log = 0
    with ProcessPoolExecutor(max_workers=n_procs) as pool:
        for n, df in pool.map(_smooth_chunk, jobs):
            if df is not None:
                frames.append(df)
            done += n
            if done >= next_log:
                log.info("[smooth] %d / %d domains processed", done, len(domains))
                next_log += 5000

    if not frames:
        log.warning("[smooth] no data — skipping")
        return

    result = pd.concat(frames, ignore_index=True)
    idx = result.pop("domain_idx").to_numpy(np.int32)
    result.insert(0, "domain", pd.Categorical.from_codes(idx, dtype=pd.CategoricalDtype(domains)))
    result.to_parquet(out_path, index=False)
    log.info("[smooth] saved %d rows (%d domains) → %s",
             len(result), len(np.unique(idx)), out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptf-dir",      default=None,
                    help="PTF results directory (per-domain .done/ files). "
                         "Required unless --ptf-shard-dir is given.")
    ap.add_argument("--ptf-shard-dir", default=None,
                    help="Directory of shard files (parquet / hdf5 / h5native) written by pytorch_frustratometer "
                         "(overrides --ptf-dir for the PTF vs FR comparison)")
    ap.add_argument("--fr-dir",       required=True,
                    help="FrustratometeR reference directory (dompdb_v4.4)")
    ap.add_argument("--fr-rerun-dir", default=None,
                    help="FrustratometeR rerun directory (for self-consistency)")
    ap.add_argument("--smooth-dir",   default=None,
                    help="PTF smooth results directory (defaults to --ptf-dir if --smooth given)")
    ap.add_argument("--out-dir",      required=True,
                    help="Output directory for parquet files")
    ap.add_argument("--domain-list",  default=None,
                    help="Plain-text file of domain names (one per line) — skips filesystem scan. "
                         "Use dompdb_v4.4/alldoms.txt for CATH runs.")
    ap.add_argument("--smooth",       action="store_true",
                    help="Also precompute smooth frustration data")
    ap.add_argument("--include-fi-zeros", action="store_true",
                    help="Include FrustratometeR contacts where FI=0 (normally excluded "
                         "as FR's NaN sentinel). Useful for comparison only.")
    ap.add_argument("--workers",      type=int, default=_DEFAULT_WORKERS,
                    help=f"Total concurrent file readers, split across --procs "
                         f"(default: {_DEFAULT_WORKERS})")
    ap.add_argument("--procs",        type=int, default=None,
                    help="Worker processes for parsing/joining (default: all CPUs "
                         "available to this job)")
    ap.add_argument("--force",        action="store_true",
                    help="Overwrite existing parquet files")
    args = ap.parse_args()

    ptf_shard_dir = Path(args.ptf_shard_dir) if args.ptf_shard_dir else None
    ptf_dir = Path(args.ptf_dir) if args.ptf_dir else None
    if ptf_dir is None and ptf_shard_dir is None:
        ap.error("one of --ptf-dir or --ptf-shard-dir is required")
    fr_dir  = Path(args.fr_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = not args.force

    domains = None
    if args.domain_list:
        domains = _load_domain_list(Path(args.domain_list))
        log.info("Domain list: %d domains from %s", len(domains), args.domain_list)

    log.info("PTF dir       : %s", ptf_dir or "(shard mode)")
    log.info("PTF shard dir : %s", ptf_shard_dir or "(not used)")
    log.info("FR dir        : %s", fr_dir)
    log.info("Out dir       : %s", out_dir)
    log.info("Workers       : %d readers, %s processes", args.workers, args.procs or _available_cpus())

    exclude_fi_zeros = not args.include_fi_zeros
    if not exclude_fi_zeros:
        log.info("FI=0 exclusion DISABLED — including FR contacts where FI=0")

    rerun_dir = Path(args.fr_rerun_dir) if args.fr_rerun_dir else None
    log.info("=== PTF vs FR%s ===", " + FR self-consistency" if rerun_dir else "")
    precompute_ptf_fr_and_consistency(ptf_dir, fr_dir, out_dir, rerun_dir=rerun_dir,
                                      n_workers=args.workers, n_procs=args.procs,
                                      skip_existing=skip,
                                      domains=domains, exclude_fi_zeros=exclude_fi_zeros,
                                      ptf_shard_dir=ptf_shard_dir)

    if args.smooth:
        if ptf_dir is None:
            log.warning("--smooth requires --ptf-dir; skipping smooth precompute")
        else:
            smooth_dir = Path(args.smooth_dir) if args.smooth_dir else ptf_dir
            log.info("=== Smooth frustration (dir: %s) ===", smooth_dir)
            precompute_smooth(smooth_dir, ptf_dir, fr_dir, out_dir,
                              n_workers=args.workers, n_procs=args.procs,
                              skip_existing=skip, domains=domains)

    log.info("=== Done — parquet files in %s ===", out_dir)


if __name__ == "__main__":
    main()
