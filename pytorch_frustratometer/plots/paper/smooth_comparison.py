#!/usr/bin/env python
"""
Two scatter plots for smooth frustration validation across CATH dataset:

  Plot 1: PTF smooth FI  vs  FrustratometeR fake smooth = -(FI_i + FI_j)
  Plot 2: PTF smooth FI  vs  PTF mutational FI  (same contact pairs)

Pair matching is done by (Res, ChainRes) merge in pandas — no matrix
index alignment needed, so PDB-numbered and sequential-numbered files
all work correctly.

Usage:
    python -m pytorch_frustratometer.plots.paper.smooth_comparison \\
        --ptf_smooth_dir  results/smooth_validation \\
        --ptf_mut_dir     results/mutational_validation \\
        --ref_dir         /path/to/dompdb_v4.4 \\
        --out             results/smooth_comparison

    # combine CSVs written by an array job and re-plot:
    python ... --combine_csvs results/smooth_comparison --out results/smooth_comparison
"""

from __future__ import annotations
import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_MAX_SCATTER = 500_000


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _find(base_dir: Path, domain: str, suffix: str) -> Path | None:
    # done-subdir layout: {domain}.done/FrustrationData/{domain}.pdb_{suffix}
    for stem in (domain, f"{domain}.pdb"):
        p = base_dir / f"{domain}.done" / "FrustrationData" / f"{stem}.pdb_{suffix}"
        if p.exists():
            return p
    # flat layout: {domain}.frustratometer3.{suffix}
    p = base_dir / f"{domain}.frustratometer3.{suffix}"
    if p.exists():
        return p
    return None


def _ref_sr_file(ref_dir: Path, domain: str) -> Path | None:
    for stem in (f"{domain}.done.pdb", domain, f"{domain}.pdb"):
        p = ref_dir / f"{domain}.done" / "FrustrationData" / f"{stem}.pdb_singleresidue"
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# Per-domain processing  (pure pandas — correct for any residue numbering)
# ---------------------------------------------------------------------------

def process_domain(domain: str, ptf_smooth_dir: Path,
                   ptf_mut_dir: Path | None, ref_dir: Path) -> pd.DataFrame | None:
    sf = _find(ptf_smooth_dir, domain, "smooth")
    if sf is None:
        return None

    try:
        smooth_df = pd.read_csv(str(sf), sep=" ", comment="#",
                                usecols=["Res1", "Res2", "ChainRes1", "ChainRes2", "FrstIndex"])
        smooth_df = smooth_df.rename(columns={"FrstIndex": "PtfSmooth"})
        smooth_df["ChainRes1"] = smooth_df["ChainRes1"].astype(str)
        smooth_df["ChainRes2"] = smooth_df["ChainRes2"].astype(str)
    except Exception as exc:
        log.debug("smooth parse failed for %s: %s", domain, exc)
        return None

    if smooth_df.empty:
        return None

    # ── FrustratometeR ref smooth via (Res, ChainRes) join ───────────────────
    smooth_df["RefSmooth"] = np.nan
    rf = _ref_sr_file(ref_dir, domain)
    if rf is not None:
        try:
            sr = pd.read_csv(str(rf), sep=" ", comment="#",
                             usecols=["Res", "ChainRes", "FrstIndex"])
            sr["ChainRes"] = sr["ChainRes"].astype(str)
            sr = sr.rename(columns={"FrstIndex": "FI"})

            smooth_df = smooth_df.merge(
                sr.rename(columns={"Res": "Res1", "ChainRes": "ChainRes1", "FI": "FI_i"}),
                on=["Res1", "ChainRes1"], how="left",
            )
            smooth_df = smooth_df.merge(
                sr.rename(columns={"Res": "Res2", "ChainRes": "ChainRes2", "FI": "FI_j"}),
                on=["Res2", "ChainRes2"], how="left",
            )
            smooth_df["RefSmooth"] = -(smooth_df["FI_i"] + smooth_df["FI_j"])
            smooth_df = smooth_df.drop(columns=["FI_i", "FI_j"])
        except Exception as exc:
            log.debug("ref smooth failed for %s: %s", domain, exc)

    # ── PTF mutational FI at the same pairs ─────────────────────────────────
    smooth_df["PtfMut"] = np.nan
    if ptf_mut_dir is not None:
        mf = _find(ptf_mut_dir, domain, "mutational")
        if mf is not None:
            try:
                mut = pd.read_csv(str(mf), sep=" ", comment="#",
                                  usecols=["Res1", "Res2", "ChainRes1", "ChainRes2", "FrstIndex"])
                mut["ChainRes1"] = mut["ChainRes1"].astype(str)
                mut["ChainRes2"] = mut["ChainRes2"].astype(str)
                mut = mut.rename(columns={"FrstIndex": "PtfMut"})
                smooth_df = smooth_df.merge(
                    mut, on=["Res1", "Res2", "ChainRes1", "ChainRes2"], how="left",
                    suffixes=("", "_mut"),
                )
                if "PtfMut_mut" in smooth_df.columns:
                    smooth_df["PtfMut"] = smooth_df["PtfMut_mut"].fillna(smooth_df["PtfMut"])
                    smooth_df = smooth_df.drop(columns=["PtfMut_mut"])
            except Exception as exc:
                log.debug("mutational parse failed for %s: %s", domain, exc)

    smooth_df["domain"] = domain
    return smooth_df[["domain", "Res1", "Res2", "ChainRes1", "ChainRes2",
                       "PtfSmooth", "PtfMut", "RefSmooth"]]


# ---------------------------------------------------------------------------
# Plotting  (uses paper style from pytorch_frustratometer.plots.common)
# ---------------------------------------------------------------------------

def make_plots(df: pd.DataFrame, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from pytorch_frustratometer.plots.common import draw_scatter_hexbin, LO_PAIR, HI_PAIR

    # Restrict to the common subset where all three values are available,
    # so both panels report the same n.
    n_before = len(df)
    df = df[df["PtfMut"].notna() & df["RefSmooth"].notna() & df["PtfSmooth"].notna()].copy()
    log.info("make_plots: restricted to common subset %d → %d pairs (%d domains)",
             n_before, len(df), df["domain"].nunique())

    plt.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":          11,
        "axes.titlesize":     13,
        "axes.labelsize":     11,
        "axes.titleweight":   "bold",
        "axes.labelweight":   "bold",
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,
        "axes.linewidth":     1.3,
        "xtick.major.width":  1.3,
        "ytick.major.width":  1.3,
        "xtick.major.size":   5,
        "ytick.major.size":   5,
        "legend.fontsize":    9,
    })

    rng = np.random.default_rng(42)

    # Smooth uses reversed thresholds (Guan et al. 2024): lo=-1.2=minimally, hi=0.8=highly
    SMOOTH_LO, SMOOTH_HI = -1.2, 0.8

    def _panel(ax, x_col, xlabel, title, color, x_reversed=True, ylabel="PTF smooth FI"):
        mask = df[x_col].notna() & df["PtfSmooth"].notna()
        x = df.loc[mask, x_col].values.astype(float)
        y = df.loc[mask, "PtfSmooth"].values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 2:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes)
            return
        if len(x) > _MAX_SCATTER:
            idx = rng.choice(len(x), _MAX_SCATTER, replace=False)
            xs, ys = x[idx], y[idx]
        else:
            xs, ys = x, y
        cmap = LinearSegmentedColormap.from_list("_c", ["#f0f0f0", color])
        # x-axis thresholds
        lo = SMOOTH_LO if x_reversed else LO_PAIR
        hi = SMOOTH_HI if x_reversed else HI_PAIR
        # y-axis is always PTF smooth (reversed scale): lo=-1.2=minimally, hi=0.8=highly
        draw_scatter_hexbin(
            ax, xs, ys,
            title=title,
            cmap=cmap,
            xlabel=xlabel,
            ylabel=ylabel,
            line_color=color,
            lo=lo, hi=hi,
            lo_y=SMOOTH_LO, hi_y=SMOOTH_HI,
            metric_pred=y,
            metric_true=x,
            true_n=len(x),
            reversed_scale=x_reversed,
            reversed_scale_y=True,
            ref_slope=1.0 if x_reversed else None,
            legend_loc="lower right" if x_reversed else "lower left",
            legend_alpha=0.65,
        )
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)

    YLABEL = r"PyTorch Frustratometer $F^{\mathrm{smooth}}$"

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8))

    _panel(axes[0],
           "RefSmooth",
           r"FrustratometeR $-(FI_i + FI_j)$",
           title=None,
           color="#8E44AD",
           ylabel=YLABEL)

    _panel(axes[1],
           "PtfMut",
           r"PyTorch Frustratometer $F^{\mathrm{mutational}}$",
           title=None,
           color="#FF4081",
           x_reversed=False,
           ylabel="")

    fig.tight_layout()
    for ax, label in zip(axes, "AB"):
        ax.text(-0.10, 1.04, label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="bottom", ha="right")

    out = out_dir / "smooth_comparison.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    fig.savefig(str(out.with_suffix(".svg")), bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptf_smooth_dir", type=Path,
                    help="PTF smooth results dir (required unless --combine_csvs or --precomputed_dir)")
    ap.add_argument("--ref_dir",        type=Path,
                    help="FrustratometeR dompdb dir (e.g. dompdb_v4.4)")
    ap.add_argument("--ptf_mut_dir",    type=Path, default=None,
                    help="PTF mutational results dir (omit to skip plot 2)")
    ap.add_argument("--out",            required=True, type=Path)
    ap.add_argument("--domain_list",    type=Path, default=None)
    ap.add_argument("--rank",           type=int, default=0)
    ap.add_argument("--world_size",     type=int, default=1)
    ap.add_argument("--n_workers",      type=int, default=None,
                    help="Parallel workers (default: SLURM_CPUS_PER_TASK or cpu_count)")
    ap.add_argument("--combine_csvs",   type=Path, default=None,
                    help="Directory of rank CSVs to combine and re-plot")
    ap.add_argument("--precomputed_dir", type=Path, default=None,
                    help="Directory of parquet files from precompute_cath_data.py; "
                         "if smooth.parquet exists there, skip per-domain processing")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # ── Parquet fast-path ─────────────────────────────────────────────────────
    if args.precomputed_dir is not None:
        parquet_path = args.precomputed_dir / "smooth.parquet"
        if parquet_path.exists():
            log.info("Loading smooth data from parquet: %s", parquet_path)
            combined = pd.read_parquet(parquet_path)
            log.info("Loaded %d pairs, %d domains", len(combined), combined["domain"].nunique())
            make_plots(combined, args.out)
            return
        log.warning("--precomputed_dir given but smooth.parquet not found; falling back")

    # ── Combine mode ─────────────────────────────────────────────────────────
    if args.combine_csvs is not None:
        csvs = sorted(args.combine_csvs.glob("smooth_comparison_rank*.csv"))
        if not csvs:
            log.error("No rank CSVs found in %s", args.combine_csvs)
            sys.exit(1)
        combined = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
        log.info("Combined %d CSVs → %d pairs, %d domains",
                 len(csvs), len(combined), combined["domain"].nunique())
        combined.to_csv(args.out / "smooth_comparison_combined.csv", index=False)
        make_plots(combined, args.out)
        return

    # ── Processing mode ───────────────────────────────────────────────────────
    if args.ptf_smooth_dir is None or args.ref_dir is None:
        ap.error("--ptf_smooth_dir and --ref_dir are required unless using --combine_csvs")

    if args.domain_list:
        domains = [l.strip() for l in args.domain_list.read_text().splitlines() if l.strip()]
    else:
        # Discover domains from both done-subdir and flat layouts
        from pytorch_frustratometer.plots.paper.paper_figures import _iter_output_files
        domains = sorted({
            p.name.split(".")[0]
            for p in _iter_output_files(args.ptf_smooth_dir, "smooth")
        })

    domains = domains[args.rank::args.world_size]
    log.info("Rank %d/%d — %d domains", args.rank, args.world_size, len(domains))

    import multiprocessing
    n_workers = args.n_workers or int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
    log.info("Using %d workers", n_workers)

    def _worker(domain):
        return process_domain(domain,
                              ptf_smooth_dir=args.ptf_smooth_dir,
                              ptf_mut_dir=args.ptf_mut_dir,
                              ref_dir=args.ref_dir)

    records = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for i, df in enumerate(pool.map(_worker, domains)):
            if i % 2000 == 0:
                log.info("  %d / %d", i, len(domains))
            if df is not None:
                records.append(df)

    if not records:
        log.error("No data collected — check paths")
        sys.exit(1)

    combined = pd.concat(records, ignore_index=True)
    csv_path = args.out / f"smooth_comparison_rank{args.rank:04d}.csv"
    combined.to_csv(csv_path, index=False)
    log.info("Wrote %s  (%d pairs, %d domains)",
             csv_path, len(combined), combined["domain"].nunique())

    if args.rank == 0 and args.world_size == 1:
        make_plots(combined, args.out)


if __name__ == "__main__":
    main()
