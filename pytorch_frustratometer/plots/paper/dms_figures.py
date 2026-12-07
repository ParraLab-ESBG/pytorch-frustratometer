#!/usr/bin/env python3
"""
Merged DMS figures (replaces plot_dms_vs_true_frust.py + plot_class_switching.py).

Main figure (fig_dms_main):
    A  β-lactamase crystal-structure WT/mutant pairs: DMFS estimate vs mutant-structure FI
    B  Megascale: DMFS estimate vs Rosetta-modeled mutant FI (hexbin)

Supplementary figure (fig_dms_supp):
    top row   A  Megascale: WT FI vs Rosetta-modeled mutant FI (hexbin)      [was panel C]
              B  raw ΔΔG_ML vs ΔF (DMFS estimate:  DMS FI − WT FI)
              C  raw ΔΔG_ML vs ΔF (Rosetta mutant: mutant FI − WT FI)
    below     the full class-switching figure (ΔF vs ΔΔG for frustration-class switches)
Standalone class-switching figures for natural / designed / buried / exposed subsets are
also written (fig_class_switching[_<subset>]).

Usage (from repo root on bsc4):
    python scripts/plot_dms_figures.py
    python scripts/plot_dms_figures.py --collect-only
    python scripts/plot_dms_figures.py --plot-only
    python scripts/plot_dms_figures.py --workers 32
    python scripts/plot_dms_figures.py --burial1   # burial-min-sep=1 data; outputs get a _burial1 tag
"""
import re
import sys
import gc
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

# ── paths ──────────────────────────────────────────────────────────────────
# Repo root when running from a source checkout. Every input path below is
# overridable on the command line; see _add_path_args().
REPO            = Path(__file__).resolve().parents[3]

# External datasets: no default, because they are not part of the repo.
SCANS           = None   # <scans>/<protein>/pdb_models/, supplies protein and mutant names
DMS_DIR         = None   # non-burial1 WT DMFS tree
MEGA_CSV        = None   # MegaScale single-mutant ddG table
MUTANT_VAL_CSV  = REPO / "results" / "mutant_validation" / "mutant_validation.csv"
OUT_DIR         = Path("dms_figures")

DATA_PARQUET    = REPO / "logs" / "dms_vs_true_frust.parquet"
DATA_PARQUET_B1 = REPO / "logs" / "dms_vs_true_frust_burial1.parquet"
CS_PARQUET      = REPO / "logs" / "class_switching.parquet"
CS_PARQUET_B1   = REPO / "logs" / "class_switching_burial1.parquet"

# burial1 (burial-min-sep=1) paths
BURIAL1_WT_DIR   = None  # burial-min-sep=1 WT DMFS tree (the published figure)
BURIAL1_MUT_DIR  = None  # burial-min-sep=1 mutant-structure frustration tree
BURIAL1_XTAL_WT  = REPO / "results" / "mutant_validation" / "pytorch_burial1_wt"
BURIAL1_XTAL_MUT = REPO / "results" / "mutant_validation" / "pytorch_burial1_mut"

sys.path.insert(0, str(REPO))
from pytorch_frustratometer.plots.common import CLASS_COLORS, MODE_THRESHOLDS

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"]  = ["Times New Roman", "DejaVu Serif"]
mpl.rcParams["mathtext.fontset"] = "stix"  # matches Times in math mode

# ── constants ──────────────────────────────────────────────────────────────
# Megascale hexbins (~300k points): log10 count per hexagon, shared scale across figures
HEX_GRID  = 90
DENS_CMAP = LinearSegmentedColormap.from_list("dens", ["#FFFFFF", "#762A83", "#40004B"])

# Single-residue frustration thresholds (highly <= LO < neutral <= HI < minimally)
SR_LO, SR_HI = MODE_THRESHOLDS["singleresidue"]

# class-switching thresholds (singleresidue, from weights.py)
HIGHLY_THR    = -1.00
MINIMALLY_THR =  0.55
DENSITY_THR   =  2.6   # from pytorch_frustratometer/coefficients.py
DDG_THR       =  1.2   # crossover of high->min / min->high ΔΔG distributions

MUT_RE     = re.compile(r'[A-Z]\[([A-Z])(\d+)([A-Z])\]')
MUTTYPE_RE = re.compile(r'([A-Z])(\d+)([A-Z])')
_PDB_ID_RE = re.compile(r'^[0-9][A-Z0-9]{3}$')

NON_CATALYTIC_COLOR = "#555555"  # uniform gray for all non-catalytic-site mutations
# Colors matching plot_4blm_heatmap.py _ACTIVE_SITE_COLORS (by Ambler mutation name)
VAL_COLORS = {
    "S70A":  "#E07B00",   # orange
    "S70G":  "#E07B00",   # same active site, same orange
    "K73A":  "#7B2D8B",   # purple
    "E166A": "#007B8F",   # teal
}
# β-lactamase mutations left out of the dashed regression line in panel A.
# (The legend text previously said "D179Y/Y105W" although only D179Y was excluded.)
VAL_EXCLUDE = ["D179Y"]


# ── shared helpers ─────────────────────────────────────────────────────────
def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")


def panel_letter(ax, letter):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes,
            fontsize=22, fontweight="bold", va="bottom", ha="left")


def add_sr_thresholds(ax, legend=True):
    """Neutral band + dashed threshold lines on both axes (single-residue cutoffs)."""
    ax.axvspan(SR_LO, SR_HI, alpha=0.12, color="gray", zorder=0)
    ax.axhspan(SR_LO, SR_HI, alpha=0.12, color="gray", zorder=0)
    for v, c in ((SR_LO, CLASS_COLORS[0]), (SR_HI, CLASS_COLORS[2])):
        ax.axvline(v, color=c, lw=1.5, ls="--", zorder=4)   # above the hexbins
        ax.axhline(v, color=c, lw=1.5, ls="--", zorder=4)
    if legend:
        leg = ax.legend(handles=[
            mpatches.Patch(facecolor=CLASS_COLORS[0], alpha=0.85,
                           label=rf"Highly ($\mathrm{{FI}} \leq {SR_LO}$)"),
            mpatches.Patch(color="gray", alpha=0.3,
                           label=rf"Neutral (${SR_LO} < \mathrm{{FI}} \leq {SR_HI}$)"),
            mpatches.Patch(facecolor=CLASS_COLORS[2], alpha=0.85,
                           label=rf"Minimally ($\mathrm{{FI}} > {SR_HI}$)"),
        ], loc="lower right", fontsize=8, framealpha=0.9, edgecolor="#aaaaaa")
        ax.add_artist(leg)   # keep it when another legend is added to the axes


def r2_box(ax, text, fontsize=10):
    """Rounded white box with a single line of text, upper left."""
    box = AnchoredOffsetbox(
        loc="upper left",
        child=VPacker(children=[TextArea(text, textprops=dict(fontsize=fontsize))],
                      align="left", pad=0, sep=0.2),
        bbox_to_anchor=(0.02, 0.98), bbox_transform=ax.transAxes,
        frameon=True, borderpad=0.0,
    )
    box.patch.set(facecolor="white", edgecolor="#cccccc", alpha=0.9,
                  boxstyle="round,pad=0.1")
    ax.add_artist(box)


def save_fig(fig, stem, exts=("png", "svg", "pdf")):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        out = Path(f"{stem}.{ext}")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}", flush=True)


# ── loaders ────────────────────────────────────────────────────────────────
def load_ddg_table():
    """Return dict (protein_stem, wt_aa, pos, mut_aa) → ddG_ML."""
    df = pd.read_csv(MEGA_CSV, low_memory=False,
                     usecols=['WT_name', 'mut_type', 'ddG_ML'])
    df['ddG_ML'] = pd.to_numeric(df['ddG_ML'], errors='coerce')
    df = df.dropna(subset=['ddG_ML', 'mut_type'])
    df['stem'] = df['WT_name'].str.replace(r'\.pdb$', '', regex=True)
    out = {}
    for row in df.itertuples(index=False):
        m = MUTTYPE_RE.fullmatch(row.mut_type.strip())
        if m:
            out[(row.stem, m.group(1), int(m.group(2)), m.group(3))] = row.ddG_ML
    return out


def load_dms(protein, burial1=False, missing_ok=False):
    """Return dict (wt_aa, pos, mut_aa) → FrstIndex for this protein's DMS scan."""
    base = BURIAL1_WT_DIR if burial1 else DMS_DIR
    p = base / f"{protein}.done" / "FrustrationData" / \
        f"{protein}.pdb_singleresidue_mutations"
    if not p.exists():
        assert missing_ok, f"Missing DMS singleresidue_mutations file: {p}"
        return {}
    print(f"Loading DMS data: {p}", flush=True)
    df = pd.read_csv(p, sep=r'\s+',
                     usecols=['Res', 'AA_native', 'AA_mutant', 'FrstIndex'])
    df['Res'] = pd.to_numeric(df['Res'], errors='coerce')
    df['FrstIndex'] = pd.to_numeric(df['FrstIndex'], errors='coerce')
    df = df.dropna()
    return {(r.AA_native, int(r.Res), r.AA_mutant): r.FrstIndex
            for r in df.itertuples(index=False)}


def load_wt_frust(protein, burial1=False, missing_ok=False):
    """Return (pos → FrstIndex, pos → DensityRes) for this protein's WT singleresidue scan."""
    base = BURIAL1_WT_DIR if burial1 else DMS_DIR
    p = base / f"{protein}.done" / "FrustrationData" / f"{protein}.pdb_singleresidue"
    if not p.exists():
        assert missing_ok, f"Missing WT singleresidue file: {p}"
        return {}, {}
    try:
        df = pd.read_csv(p, sep=r'\s+', usecols=['Res', 'FrstIndex', 'DensityRes'])
    except ValueError:
        df = pd.read_csv(p, sep=r'\s+', usecols=['Res', 'FrstIndex'])
        df['DensityRes'] = float('nan')
    for col in ['Res', 'FrstIndex', 'DensityRes']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['Res', 'FrstIndex'])
    fi_map  = {int(r.Res): r.FrstIndex  for r in df.itertuples(index=False)}
    den_map = {int(r.Res): r.DensityRes for r in df.itertuples(index=False)}
    return fi_map, den_map


def parse_mutation(stem):
    m = MUT_RE.search(stem)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def get_frust_at_pos(path, pos):
    """Line-scan a singleresidue file for the FrstIndex at residue pos."""
    pos_s = str(pos)
    n = len(pos_s)
    try:
        with open(path) as f:
            next(f)
            for line in f:
                if len(line) > n and line[n] in (' ', '\t') and line[:n] == pos_s:
                    parts = line.split()
                    if parts[0] == pos_s:
                        return float(parts[-1])
    except Exception:
        pass
    return None


def scan_proteins():
    return sorted(p.name for p in SCANS.iterdir() if (p / 'pdb_models').is_dir())


def run_pool(fn, proteins, n_workers):
    rows, n_done = [], 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(fn, p): p for p in proteins}
        for fut in as_completed(futures):
            rows.extend(fut.result())
            n_done += 1
            if n_done % 20 == 0:
                print(f"  {n_done}/{len(futures)} proteins done, "
                      f"{len(rows):,} pairs so far ...", flush=True)
    print(f"Proteins processed: {n_done}  →  {len(rows):,} total pairs", flush=True)
    return rows


# ── collect: DMS estimate vs Rosetta-modeled mutant ─────────────────────────
def collect_protein_dms(protein, ddg_table, burial1=False):
    """Return list of (dms_fi, true_fi, ddg, tool, wt_g, mut_g, wt_fi) tuples."""
    dms = load_dms(protein, burial1=burial1)
    if not dms:
        return []
    wt, _ = load_wt_frust(protein, burial1=burial1)
    if not wt:
        return []

    pdb_dir = SCANS / protein / "pdb_models"
    rows = []

    if burial1:
        pt_files = {}
        protein_mut_dir = BURIAL1_MUT_DIR / protein
        for pdb in sorted(pdb_dir.glob("A[[]*.pdb")):
            stem = pdb.stem
            sr = protein_mut_dir / f"{stem}.done" / "FrustrationData" / f"{stem}.pdb_singleresidue"
            if sr.exists():
                pt_files[stem] = sr
    else:
        pt_files = {
            p.stem.replace('.pdb_singleresidue', ''): p
            for p in pdb_dir.glob("*.done/FrustrationData/*.pdb_singleresidue")
            if not p.stem.endswith('_A')
        }
    r_files = {
        p.stem.replace('_A.pdb_singleresidue', ''): p
        for p in pdb_dir.glob("*_A.done/FrustrationData/*_A.pdb_singleresidue")
    }

    for tool, files in [('PyTorch Frustratometer', pt_files), ('FrustratometeR', r_files)]:
        for stem, path in files.items():
            parsed = parse_mutation(stem)
            if not parsed:
                continue
            wt_aa, pos, mut_aa = parsed
            dms_fi = dms.get((wt_aa, pos, mut_aa))
            if dms_fi is None or np.isnan(dms_fi):
                continue
            true_fi = get_frust_at_pos(path, pos)
            if true_fi is None:
                continue
            ddg = ddg_table.get((protein, wt_aa, pos, mut_aa), float('nan'))
            rows.append((dms_fi, true_fi, ddg, tool,
                         wt_aa == 'G', mut_aa == 'G', wt.get(pos)))
    return rows


def collect_dms(ddg_table, n_workers=16, burial1=False):
    proteins = scan_proteins()
    print(f"Scan proteins: {len(proteins)}", flush=True)
    rows = run_pool(lambda p: collect_protein_dms(p, ddg_table, burial1), proteins, n_workers)

    parquet = DATA_PARQUET_B1 if burial1 else DATA_PARQUET
    parquet.parent.mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=['dms', 'true', 'ddg', 'tool', 'wt_g', 'mut_g', 'wt_fi'])
    df.to_parquet(parquet, index=False)
    print(f"Saved: {parquet}", flush=True)
    return df


# ── collect: class switching ────────────────────────────────────────────────
def protein_type(stem: str) -> str:
    return "natural" if _PDB_ID_RE.match(stem.upper()) else "designed"


def frust_class(fi: float) -> int:
    """0=highly, 1=neutral, 2=minimally."""
    if fi < HIGHLY_THR:    return 0
    if fi > MINIMALLY_THR: return 2
    return 1


def collect_protein_cs(protein, ddg_table, burial1=False):
    dms = load_dms(protein, burial1=burial1, missing_ok=True)
    wt_fi_map, wt_den_map = load_wt_frust(protein, burial1=burial1, missing_ok=True)
    if not dms or not wt_fi_map:
        return []

    rows = []
    for (wt_aa, pos, mut_aa), dms_fi in dms.items():
        wt_fi = wt_fi_map.get(pos)
        if wt_fi is None:
            continue
        wt_cls = frust_class(wt_fi)
        mut_cls = frust_class(dms_fi)

        # cross-class switches, same-class controls, and neutral baseline
        if wt_cls == 0 and mut_cls == 2:
            switch = "high→min"
        elif wt_cls == 2 and mut_cls == 0:
            switch = "min→high"
        elif wt_cls == 0 and mut_cls == 0:
            switch = "high→high"
        elif wt_cls == 2 and mut_cls == 2:
            switch = "min→min"
        elif wt_cls == 1 and mut_cls == 1:
            switch = "neutral→neutral"
        else:
            continue  # partial switches (e.g. high→neutral) — skip

        ddg = ddg_table.get((protein, wt_aa, pos, mut_aa))
        if ddg is None or np.isnan(ddg):
            continue
        rows.append(dict(
            protein=protein, wt_aa=wt_aa, pos=pos, mut_aa=mut_aa,
            wt_fi=wt_fi, dms_fi=dms_fi, delta_f=dms_fi - wt_fi, ddg=ddg,
            switch=switch, wt_density=wt_den_map.get(pos, float('nan')),
        ))
    return rows


def collect_cs(ddg_table, n_workers=16, burial1=False):
    proteins = scan_proteins()
    print(f"Scan proteins: {len(proteins)}", flush=True)
    rows = run_pool(lambda p: collect_protein_cs(p, ddg_table, burial1), proteins, n_workers)

    df = pd.DataFrame(rows)
    parquet = CS_PARQUET_B1 if burial1 else CS_PARQUET
    parquet.parent.mkdir(exist_ok=True)
    df.to_parquet(parquet, index=False)
    print(f"Saved: {parquet}", flush=True)
    return df


# ── β-lactamase validation pairs ───────────────────────────────────────────
def load_validation(burial1=False):
    if not MUTANT_VAL_CSV.exists():
        return None
    val_df = pd.read_csv(MUTANT_VAL_CSV)
    if burial1:
        for i, row in val_df.iterrows():
            wt_code  = row['wt_pdb'].lower()
            mut_code = row['mut_pdb'].lower()
            wt_sr    = BURIAL1_XTAL_WT  / f"{wt_code}_A.done/FrustrationData/{wt_code}_A.pdb_singleresidue"
            mut_sr   = BURIAL1_XTAL_MUT / f"{mut_code}_A.done/FrustrationData/{mut_code}_A.pdb_singleresidue"
            mut_file = BURIAL1_XTAL_WT  / f"{wt_code}_A.done/FrustrationData/{wt_code}_A.pdb_singleresidue_mutations"
            val_df.at[i, 'fi_wt_pt']  = get_frust_at_pos(wt_sr,  row['wt_pdb_res'])
            val_df.at[i, 'fi_mut_pt'] = get_frust_at_pos(mut_sr, row['mut_pdb_res'])
            # recompute DMS estimate (x-axis) from burial1 xtal WT mutations scan
            assert mut_file.exists(), f"Missing burial1 DMS file: {mut_file}"
            # dtype=str: insertion-code residues (e.g. "51A") make `Res` a string column,
            # so an int comparison would never match.
            mdf = pd.read_csv(mut_file, sep=r'\s+', dtype=str,
                              usecols=['Res', 'AA_native', 'AA_mutant', 'FrstIndex'])
            match = mdf[(mdf['Res'] == str(int(row['wt_pdb_res']))) &
                        (mdf['AA_native'] == row['wt_aa']) &
                        (mdf['AA_mutant'] == row['mut_aa'])]
            if match.empty:
                val_df.at[i, 'fi_dms_wt_pt'] = float("nan")
                print(f"Warning: no match in burial1 DMS file for {row['mutation']} "
                      f"{row['wt_pdb_res']} {row['wt_aa']} {row['mut_aa']} in {mut_file}", flush=True)
            else:
                val_df.at[i, 'fi_dms_wt_pt'] = float(match.iloc[0]['FrstIndex'])
    print(f"Loaded {len(val_df)} validation pairs from {MUTANT_VAL_CSV}", flush=True)
    return val_df


# ── main-figure panels ─────────────────────────────────────────────────────
def draw_panel_xtal(ax, val_df):
    """Main panel A: β-lactamase WT/mutant crystal-structure pairs."""
    xl = np.array([-4, 4])
    excl = "/".join(VAL_EXCLUDE)

    # linregress returns NaN if any input is NaN (e.g. missing burial1 FI): fit complete pairs only
    bad = val_df[["fi_dms_wt_pt", "fi_mut_pt"]].isna().any(axis=1)
    if bad.any():
        print(f"Warning: dropping {int(bad.sum())} validation pairs with missing FI from "
              f"panel A: {val_df[bad].mutation.tolist()}", flush=True)
    val_df = val_df[~bad].astype({"fi_dms_wt_pt": float, "fi_mut_pt": float})

    slope_all, icpt_all, r_all, *_ = stats.linregress(
        val_df["fi_dms_wt_pt"], val_df["fi_mut_pt"])
    ax.plot(xl, slope_all * xl + icpt_all, color='black', lw=1.8, zorder=5)

    val_filt = val_df[~val_df.mutation.isin(VAL_EXCLUDE)]
    slope_f, icpt_f, r_filt, *_ = stats.linregress(
        val_filt["fi_dms_wt_pt"], val_filt["fi_mut_pt"])
    ax.plot(xl, slope_f * xl + icpt_f, color='black', lw=1.8, ls='--', zorder=5)

    add_sr_thresholds(ax)

    seen_70G = False
    left_labels = ["E166A", "Y105W", "D179Y"]
    for top_layer in [False, True]:     # draw catalytic-site mutations on top
        for _, row in val_df.iterrows():
            name = row['mutation']
            if (name in VAL_COLORS) != top_layer:
                continue
            c = VAL_COLORS.get(name, NON_CATALYTIC_COLOR)
            x_dms, y_mut = row.get('fi_dms_wt_pt'), row.get('fi_mut_pt')
            if pd.isna(x_dms) or pd.isna(y_mut):
                continue
            ax.scatter(x_dms, y_mut, s=30, c=[c], zorder=11,
                       linewidths=0.6, edgecolors=[c])
            if name in ["E166A", "S70A", "K73A", "D179Y"] or (name == "S70G" and not seen_70G):
                right = name in left_labels
                ax.annotate(name, xy=(x_dms, y_mut),
                            xytext=(8 if right else -8, 0), textcoords='offset points',
                            ha='left' if right else 'right', va='center',
                            fontsize=7, color='white', fontweight='bold', zorder=12,
                            bbox=dict(boxstyle='round,pad=0.15', facecolor=c,
                                      edgecolor='none', alpha=0.9))
                if name == "S70G":
                    seen_70G = True

    ax.legend(
        handles=[Line2D([0, 1], [0, 0], color='black', lw=2.0, ls='-'),
                 Line2D([0, 1], [0, 0], color='black', lw=2.0, ls='--')],
        labels=[rf"$R^2$={r_all**2:.3f}  (all,  n={len(val_df)}) mutations",
                rf"$R^2$={r_filt**2:.3f}  (excl. {excl},  n={len(val_filt)}) mutations"],
        loc='upper left', fontsize=10, framealpha=0.9, edgecolor='#cccccc',
        fancybox=True, handlelength=2.2)

    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_title("β-Lactamases\nWT–Mutant Structural Pairs", fontsize=20, fontweight='bold')
    ax.set_xlabel('Frustration Index (DMFS Estimate)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frustration Index (Mutant Structure, Xtal)', fontsize=12,
                  fontweight='bold', labelpad=10)
    style_axes(ax)


def hexbin_fi(ax, x, y, vmax):
    """Hexbin on the standard [-4, 4] FI window with thresholds, fit line and R² box."""
    add_sr_thresholds(ax)
    hb = ax.hexbin(x, y, cmap=DENS_CMAP, mincnt=1, gridsize=HEX_GRID,
                   extent=(-4, 4, -4, 4), linewidths=0, zorder=2,
                   norm=mcolors.LogNorm(vmin=1, vmax=vmax))
    slope, intercept, r, *_ = stats.linregress(x, y)
    xl = np.array([-4, 4])
    ax.plot(xl, slope * xl + intercept, color='black', lw=1.8, zorder=5)
    r2_box(ax, rf"$\mathbf{{R^2}}$ = {r**2:.3f}   n = {len(x):,} mutations")
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    style_axes(ax)
    return hb


def hex_vmax(*xy_pairs):
    """Largest per-hexagon count across (x, y) pairs, so figures share one colour scale."""
    fig, ax = plt.subplots()
    vmax = 1.0
    for x, y in xy_pairs:
        hb = ax.hexbin(x, y, mincnt=1, gridsize=HEX_GRID, extent=(-4, 4, -4, 4))
        vmax = max(vmax, float(hb.get_array().max()))
    plt.close(fig)
    return vmax


# Older collect runs wrote the tool as "PyTorchFrustratometer"; this module and
# the plotting code below expect "PyTorch Frustratometer". Accept either.
TOOL_PT = 'PyTorch Frustratometer'


def _normalise_tool_labels(df):
    if 'tool' not in df.columns:
        return df
    squashed = {t: t for t in df['tool'].unique()}
    for raw in list(squashed):
        if isinstance(raw, str) and raw.replace(' ', '') == TOOL_PT.replace(' ', ''):
            squashed[raw] = TOOL_PT
    if any(k != v for k, v in squashed.items()):
        print("Normalising tool labels: "
              + ", ".join(f"{k!r} -> {v!r}" for k, v in squashed.items() if k != v),
              flush=True)
        df = df.copy()
        df['tool'] = df['tool'].map(squashed)
    return df


def megascale_pt(df):
    """PyTorch Frustratometer rows restricted to mutations present in both tools."""
    df = df.copy()
    def _key(row):
        return (round(row['dms'], 8), round(row['ddg'], 8) if not np.isnan(row['ddg']) else float('nan'))
    for t in ['PyTorch Frustratometer', 'FrustratometeR']:
        m = df['tool'] == t
        df.loc[m, '_k'] = df[m].apply(_key, axis=1).astype(str)
    common = (set(df[df['tool'] == 'PyTorch Frustratometer']['_k'])
              & set(df[df['tool'] == 'FrustratometeR']['_k']))
    df = df[df['_k'].isin(common)].drop(columns='_k')
    sub = df[df['tool'] == 'PyTorch Frustratometer'].dropna(subset=['dms', 'true'])
    print(f"DDG values: min={sub['ddg'].min():.3f}, max={sub['ddg'].max():.3f}, "
          f"mean={sub['ddg'].mean():.3f}, std={sub['ddg'].std():.3f}", flush=True)
    return sub


def make_main_figure(val_df, sub, vmax, out_stem):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), constrained_layout=True)

    draw_panel_xtal(axes[0], val_df)

    ax = axes[1]
    hb = hexbin_fi(ax, sub['dms'].values, sub['true'].values, vmax)
    ax.set_title("Megascale\nWT–Mutant Structural Pairs", fontsize=20, fontweight='bold')
    ax.set_xlabel('Frustration Index (DMFS Estimate)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frustration Index (Mutant Structure, Rosetta)', fontsize=12,
                  fontweight='bold', labelpad=10)
    cb = fig.colorbar(hb, ax=ax, orientation='vertical', fraction=0.046, pad=0.02)
    cb.set_label('Mutations per bin', fontsize=10, fontweight='bold')

    panel_letter(axes[0], "A")
    panel_letter(axes[1], "B")
    save_fig(fig, out_stem)
    plt.close(fig)


# ── supplementary: WT vs mutant FI, raw ΔΔG vs ΔF ───────────────────────────
def draw_panel_wt_vs_mut(fig, ax, sub, vmax):
    x, y = sub['wt_fi'].values, sub['true'].values
    mask = np.isfinite(x) & np.isfinite(y)
    hb = hexbin_fi(ax, x[mask], y[mask], vmax)
    ax.set_title("Megascale: WT vs mutant structure", fontsize=14, fontweight='bold')
    ax.set_xlabel('Frustration Index (WT)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frustration Index (Mutant Structure, Rosetta)', fontsize=12,
                  fontweight='bold', labelpad=10)
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label('Mutations per bin', fontsize=10, fontweight='bold')


def draw_panel_ddg_vs_df(fig, ax, delta_f, ddg, xlabel, title):
    """Raw ΔΔG_ML (y) vs ΔF (x) hexbin; stats on all finite points, view clipped to 1–99 %."""
    x, y = np.asarray(delta_f, float), np.asarray(ddg, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    xlim = tuple(np.percentile(x, [1, 99]))
    ylim = tuple(np.percentile(y, [1, 99]))
    view = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])

    hb = ax.hexbin(x[view], y[view], gridsize=HEX_GRID, cmap=DENS_CMAP, mincnt=1,
                   linewidths=0, bins="log", extent=(*xlim, *ylim), zorder=2)
    slope, intercept, r, *_ = stats.linregress(x, y)
    rho, _ = stats.spearmanr(x, y)
    xl = np.array(xlim)
    ax.plot(xl, slope * xl + intercept, color='black', lw=1.8, zorder=5)
    r2_box(ax, rf"$\mathbf{{R^2}}$ = {r**2:.3f}   Spearman $\rho$ = {rho:.3f}"
               "\n" f"n = {len(x):,} mutations", fontsize=9)
    ax.axhline(0, color="grey", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="grey", lw=0.7, ls="--", alpha=0.5, zorder=4)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(r"$\Delta\Delta G_\mathrm{ML}$ (kcal/mol)" "\n(stabilizing − destabilizing)",
                  fontsize=12, fontweight='bold')
    style_axes(ax)
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label('Mutations per bin', fontsize=10, fontweight='bold')


def draw_supp_top(fig, sub, vmax):
    axes = fig.subplots(1, 3)
    draw_panel_wt_vs_mut(fig, axes[0], sub, vmax)
    wt = sub['wt_fi'].values
    draw_panel_ddg_vs_df(fig, axes[1], sub['dms'].values - wt, sub['ddg'].values,
                         r"$\Delta F$ (DMFS estimate − WT frustration index)",
                         r"Raw $\Delta\Delta G$ vs $\Delta F$ (DMFS estimate)")
    draw_panel_ddg_vs_df(fig, axes[2], sub['true'].values - wt, sub['ddg'].values,
                         r"$\Delta F$ (Rosetta mutant − WT frustration index)",
                         r"Raw $\Delta\Delta G$ vs $\Delta F$ (Rosetta mutant)")
    for ax, letter in zip(axes, "ABC"):
        panel_letter(ax, letter)


# ── class-switching panels ─────────────────────────────────────────────────
COLOR     = {"high→min": "#2ca02c", "min→high": "#d62728",
             "high→high": "#8b0000", "min→min": "#1a6e1a",
             "neutral→neutral": "#888888"}
LINESTYLE = {"high→min": "-",  "min→high": "-",
             "high→high": "--", "min→min": "--",
             "neutral→neutral": "-"}
HEXCMAP   = {"high→min": "Greens", "min→high": "Reds",
             "high→high": "RdPu",  "min→min":  "YlGn",
             "neutral→neutral": "Blues"}
LABEL     = {"high→min":        "High→Min (switch)",
             "min→high":        "Min→High (switch)",
             "high→high":       "High→High (control)",
             "min→min":         "Min→Min (control)",
             "neutral→neutral": "Neutral→Neutral (null)"}
SWITCH_CONFIGS = [(s, COLOR[s]) for s in
                  ("high→min", "min→high", "high→high", "min→min", "neutral→neutral")]


def _r2_anchored(ax, r2, n):
    r2_box(ax, rf"$\mathbf{{R^2}}$ = {r2:.3f}   n = {n:,}", fontsize=9)


def _hexbin_panel(ax, df, switch, xlim, ylim):
    sub = df[df["switch"] == switch].dropna(subset=["delta_f", "ddg"]).copy()
    if sub.empty:
        ax.set_title(f"{switch}\nNo data")
        return
    x = sub["delta_f"].values
    y = sub["ddg"].values
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    xlo, xhi = xlim
    ylo, yhi = ylim
    in_view = (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)
    hb = ax.hexbin(x[in_view], y[in_view], gridsize=40, cmap=HEXCMAP[switch],
                   mincnt=1, linewidths=0.2, bins="log")
    ax.figure.colorbar(hb, ax=ax, label="log₁₀(count)", pad=0.01)
    if in_view.sum() > 1:
        slope, intercept, r, *_ = stats.linregress(x[in_view], y[in_view])
        xl = np.array([xlo, xhi])
        ax.plot(xl, slope * xl + intercept, color="black", linewidth=1.8, zorder=5)
        _r2_anchored(ax, r**2, int(in_view.sum()))
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.axhline(0, color="grey", linewidth=0.7, linestyle="--", alpha=0.5)
    ax.axvline(0, color="grey", linewidth=0.7, linestyle="--", alpha=0.5, zorder=4)
    ax.set_title(LABEL[switch], fontsize=12, fontweight="bold", color=COLOR[switch])
    ax.set_xlabel(r"$\Delta F_\mathrm{local}$ (mutant − WT frustration index)",
                  fontsize=11, fontweight="bold")
    ax.set_ylabel(r"$\Delta\Delta G$ (kcal/mol)" + "\n(stabilizing - destabilizing)",
                  fontsize=11, fontweight="bold")
    style_axes(ax)


def _kde_panel(ax, df, xcol, xlabel, xrange):
    """KDE of `xcol` by switch type, using the global `xrange`."""
    for switch in ["neutral→neutral", "high→high", "min→min", "high→min", "min→high"]:
        vals = df[df["switch"] == switch][xcol].dropna().values
        vals = vals[np.isfinite(vals)]
        vals = vals[(vals >= xrange[0]) & (vals <= xrange[1])]
        if len(vals) < 10:
            continue
        kde = gaussian_kde(vals, bw_method="scott")
        ls  = LINESTYLE[switch]
        lw    = 2.5 if ls == "-" else 1.8
        alpha = 0.08 if switch == "neutral→neutral" else 0.12
        grid = np.linspace(xrange[0], xrange[1], 300)
        ax.plot(grid, kde(grid), color=COLOR[switch], linewidth=lw, linestyle=ls,
                label=f"{LABEL[switch]} (n={len(vals):,})", zorder=3 if ls == "-" else 2)
        if ls == "-":
            ax.fill_between(grid, kde(grid), color=COLOR[switch], alpha=alpha, zorder=1)
    ax.axvline(0, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel(xlabel, fontsize=11, fontweight="bold")
    ax.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    style_axes(ax)


def _multiclass_roc(ax_roc, ax_prc, df, n_bins=12, switches=("high→min", "min→high")):
    """
    Multi-class OvR ROC + PRC: ΔΔG split into n_bins equal-frequency bins.
    Per-bin curves are macro-averaged onto a common grid → one line each.
    """
    sub = df[df["switch"].isin(switches)].dropna(subset=["delta_f", "ddg"])
    sub = sub[np.isfinite(sub["delta_f"]) & np.isfinite(sub["ddg"])]
    if len(sub) < n_bins * 5:
        return

    ddg  = sub["ddg"].values
    df_v = sub["delta_f"].values

    edges = np.unique(np.percentile(ddg, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 3:
        return
    labels_int = np.digitize(ddg, edges[1:-1])
    n_actual   = len(edges) - 1

    fpr_grid = np.linspace(0, 1, 300)
    rec_grid = np.linspace(0, 1, 300)
    tpr_interps, prc_interps, baselines = [], [], []

    for c in range(n_actual):
        centre = 0.5 * (edges[c] + edges[c + 1])
        y_true = (labels_int == c).astype(int)
        if y_true.sum() < 5 or y_true.sum() == len(y_true):
            continue
        y_score = (-1.0 if centre >= 0 else 1.0) * df_v

        fpr, tpr, _ = roc_curve(y_true, y_score)
        tpr_interps.append(np.interp(fpr_grid, fpr, tpr))

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        # precision_recall_curve returns decreasing recall; reverse for interp
        prc_interps.append(np.interp(rec_grid, rec[::-1], prec[::-1]))
        baselines.append(y_true.mean())

    color = "#1f77b4"

    # ── ROC ──
    ax_roc.plot([0, 1], [0, 1], color="grey", linewidth=0.8, linestyle="--", alpha=0.5)
    if tpr_interps:
        mean_tpr  = np.mean(tpr_interps, axis=0)
        std_tpr   = np.std(tpr_interps,  axis=0)
        macro_auc = float(np.trapezoid(mean_tpr, fpr_grid))
        ax_roc.plot(fpr_grid, mean_tpr, color=color, linewidth=2.2,
                    label=f"Macro-avg OvR  AUC={macro_auc:.3f}")
        ax_roc.fill_between(fpr_grid, np.clip(mean_tpr - std_tpr, 0, 1),
                            np.clip(mean_tpr + std_tpr, 0, 1), color=color, alpha=0.15,
                            label=f"±1 SD  ({len(tpr_interps)} bins)")

    ax_roc.set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    ax_roc.set_title(f"Multi-class OvR ROC (macro-avg)\nΔF predicts ΔΔG bin (n={n_actual})",
                     fontsize=12, fontweight="bold")
    ax_roc.set_xlim(0, 1); ax_roc.set_ylim(0, 1)
    ax_roc.legend(fontsize=9, frameon=False, loc="lower right")
    style_axes(ax_roc)

    # ── PRC ──
    if prc_interps:
        mean_prc  = np.mean(prc_interps, axis=0)
        std_prc   = np.std(prc_interps,  axis=0)
        macro_ap  = float(np.trapezoid(mean_prc, rec_grid))
        mean_base = float(np.mean(baselines))
        ax_prc.plot(rec_grid, mean_prc, color=color, linewidth=2.2,
                    label=f"Macro-avg OvR  AUPRC={macro_ap:.3f}")
        ax_prc.fill_between(rec_grid, np.clip(mean_prc - std_prc, 0, 1),
                            np.clip(mean_prc + std_prc, 0, 1), color=color, alpha=0.15,
                            label=f"±1 SD  ({len(prc_interps)} bins)")
        ax_prc.axhline(mean_base, color="grey", linewidth=0.8, linestyle=":",
                       alpha=0.5, label=f"Baseline={mean_base:.3f}")

    ax_prc.set_xlabel("Recall", fontsize=11, fontweight="bold")
    ax_prc.set_ylabel("Precision", fontsize=11, fontweight="bold")
    ax_prc.set_title(f"Multi-class OvR PRC (macro-avg)\nΔF predicts ΔΔG bin (n={n_actual})",
                     fontsize=12, fontweight="bold")
    ax_prc.set_xlim(0, 1); ax_prc.set_ylim(0, 1)
    ax_prc.legend(fontsize=9, frameon=False, loc="upper right")
    style_axes(ax_prc)


def _roc_prc_pooled(ax_roc, ax_prc, df, ddg_thrs=(0.0, 0.5, 1.0, 1.2, 1.5, 2.0),
                    switches=("high→min", "min→high"), per_switch=False):
    """
    Pooled ROC/PRC: score = ΔF, positive = ΔΔG < thr.
    ddg_thrs: one curve per threshold (plasma colormap).
    per_switch: if True, also overlay individual switch-type curves (single thr = ddg_thrs[-1]).
    """
    sub_all = df.dropna(subset=["delta_f", "ddg"])
    sub_all = sub_all[np.isfinite(sub_all["delta_f"]) & np.isfinite(sub_all["ddg"])]
    sub     = sub_all[sub_all["switch"].isin(switches)]

    cmap   = plt.cm.plasma
    colors = [cmap(i / max(len(ddg_thrs) - 1, 1)) for i in range(len(ddg_thrs))]

    ax_roc.plot([0, 1], [0, 1], color="grey", linewidth=0.8, linestyle="--", alpha=0.5)

    for thr, color in zip(ddg_thrs, colors):
        y_true  = (sub["ddg"].values < thr).astype(int)
        x_score = sub["delta_f"].values
        if y_true.sum() < 10 or y_true.sum() == len(y_true):
            continue
        fpr, tpr, _ = roc_curve(y_true, x_score)
        prec, rec, _ = precision_recall_curve(y_true, x_score)
        ax_roc.plot(fpr, tpr, color=color, linewidth=2.0,
                    label=f"ΔΔG < {thr}  AUC={auc(fpr, tpr):.3f}")
        ax_prc.plot(rec, prec, color=color, linewidth=2.0,
                    label=f"ΔΔG < {thr}  AUPRC={average_precision_score(y_true, x_score):.3f}")
        ax_prc.axhline(y_true.mean(), color=color, linewidth=0.6, linestyle=":", alpha=0.4)

    if per_switch:
        thr = ddg_thrs[-1]
        sw_configs = [
            ("high→min",        "#2ca02c", "-"),
            ("min→high",        "#d62728", "-"),
            ("high→high",       "#8b0000", "--"),
            ("min→min",         "#1a6e1a", "--"),
            ("neutral→neutral", "#888888", ":"),
        ]
        for switch, color, ls in sw_configs:
            s = sub_all[sub_all["switch"] == switch]
            if len(s) < 40:
                continue
            y_true  = (s["ddg"].values < thr).astype(int)
            x_score = s["delta_f"].values
            if y_true.sum() == 0 or y_true.sum() == len(y_true):
                continue
            lw = 1.8 if ls == "-" else 1.3
            fpr, tpr, _ = roc_curve(y_true, x_score)
            prec, rec, _ = precision_recall_curve(y_true, x_score)
            ax_roc.plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls,
                        label=f"{LABEL[switch]}  AUC={auc(fpr, tpr):.3f}")
            ax_prc.plot(rec, prec, color=color, linewidth=lw, linestyle=ls,
                        label=f"{LABEL[switch]}  AUPRC={average_precision_score(y_true, x_score):.3f}")
            ax_prc.axhline(y_true.mean(), color=color, linewidth=0.5, linestyle=":", alpha=0.35)

    sw_label = "+".join(s.replace("→", "-") for s in switches)
    for ax, xlabel, ylabel, title, loc in [
        (ax_roc, "False Positive Rate", "True Positive Rate",
         f"ROC (pooled {sw_label})\nΔF predicts ΔΔG < threshold", "lower right"),
        (ax_prc, "Recall", "Precision",
         f"PR (pooled {sw_label})\nΔF predicts ΔΔG < threshold", "upper right"),
    ]:
        ax.set_xlabel(xlabel, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=7, frameon=False, loc=loc)
        style_axes(ax)


def subset_cs(df, subset=None, burial=None):
    """subset: None=all, 'natural', 'designed'; burial: None=all, 'buried', 'exposed'."""
    if subset is not None:
        df = df[df["protein_type"] == subset]
    if burial == "buried":
        df = df[df["wt_density"] > DENSITY_THR]
    elif burial == "exposed":
        df = df[df["wt_density"] <= DENSITY_THR]
    parts = []
    if subset is not None:
        parts.append(subset.capitalize() + " proteins")
    if burial is not None:
        parts.append(burial)
    label = (" - " + ", ".join(parts)) if parts else ""
    suffix = "".join("_" + p for p in (subset, burial) if p is not None)
    return df, label, suffix


def draw_class_switching(fig, df, label=""):
    """Draw the 4x3 class-switching grid onto `fig` (a Figure or SubFigure)."""
    all_x = df["delta_f"].dropna().values
    all_y = df["ddg"].dropna().values
    all_x = all_x[np.isfinite(all_x)]
    all_y = all_y[np.isfinite(all_y)]
    xlim = (float(np.percentile(all_x, 1)), float(np.percentile(all_x, 99)))
    ylim = (float(np.percentile(all_y, 1)), float(np.percentile(all_y, 99)))

    axes = fig.subplots(4, 3)

    _hexbin_panel(axes[0, 0], df, "high→min",  xlim, ylim)
    _hexbin_panel(axes[0, 1], df, "min→high",  xlim, ylim)
    _hexbin_panel(axes[1, 0], df, "high→high", xlim, ylim)
    _hexbin_panel(axes[1, 1], df, "min→min",   xlim, ylim)
    _hexbin_panel(axes[2, 0], df, "neutral→neutral", xlim, ylim)
    _multiclass_roc(axes[2, 1], axes[2, 2], df)
    axes[3, 0].set_visible(False)
    _roc_prc_pooled(axes[3, 1], axes[3, 2], df, ddg_thrs=(DDG_THR,), per_switch=True)

    axes[0, 2].set_title(r"$\Delta\Delta G$ distribution by switch", fontsize=12, fontweight="bold")
    _kde_panel(axes[0, 2], df, "ddg",
               r"$\Delta\Delta G$ (kcal/mol)" + "\n(stabilizing - destabilizing)", ylim)
    axes[1, 2].set_title(r"$\Delta F_\mathrm{local}$ distribution by switch",
                         fontsize=12, fontweight="bold")
    _kde_panel(axes[1, 2], df, "delta_f",
               r"$\Delta F_\mathrm{local}$ (mutant − WT frustration index)", xlim)

    fig.suptitle(f"Class-Switching Mutations: ΔF vs. ΔΔG (MegaScale{label})",
                 fontsize=14, fontweight="bold")


# ── figure assembly ────────────────────────────────────────────────────────
def make_supp_figure(sub, cs_df, vmax, out_stem):
    """Supp: WT-vs-mutant FI + raw ΔΔG vs ΔF on top, class-switching grid below."""
    fig = plt.figure(figsize=(17, 24), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[6, 18])
    draw_supp_top(top, sub, vmax)
    draw_class_switching(bottom, cs_df)
    save_fig(fig, out_stem)
    plt.close(fig)
    gc.collect()


def make_class_switching_figure(cs_df, subset=None, burial=None, tag=""):
    df, label, suffix = subset_cs(cs_df, subset, burial)
    fig = plt.figure(figsize=(17, 18), layout="constrained")
    draw_class_switching(fig, df, label)
    save_fig(fig, OUT_DIR / f"fig_class_switching{tag}_combined{suffix}", exts=("png", "svg"))
    plt.close(fig)
    gc.collect()


# ── main ───────────────────────────────────────────────────────────────────
def main():
    global SCANS, DMS_DIR, MEGA_CSV, BURIAL1_WT_DIR, BURIAL1_MUT_DIR
    global MUTANT_VAL_CSV, OUT_DIR, BURIAL1_XTAL_WT, BURIAL1_XTAL_MUT
    global DATA_PARQUET, DATA_PARQUET_B1, CS_PARQUET, CS_PARQUET_B1
    ap = argparse.ArgumentParser()
    ap.add_argument('--collect-only', action='store_true')
    ap.add_argument('--plot-only',    action='store_true')
    ap.add_argument('--workers',      type=int, default=16,
                    help='Parallel protein workers for collect step (default: 16)')
    ap.add_argument('--burial1', action='store_true',
                    help='Use burial-min-sep=1 output directories (all figures)')
    ap.add_argument('--scans-dir', type=Path,
                    help='<scans>/<protein>/pdb_models/; supplies the protein list '
                         'and the mutant model names (needed to collect)')
    ap.add_argument('--dms-dir', type=Path,
                    help='non-burial1 WT DMFS tree (needed to collect without --burial1)')
    ap.add_argument('--megascale-csv', type=Path,
                    help='MegaScale single-mutant ddG table (needed to collect)')
    ap.add_argument('--burial1-wt-dir', type=Path,
                    help='burial-min-sep=1 WT DMFS tree (needed to collect with --burial1)')
    ap.add_argument('--burial1-mut-dir', type=Path,
                    help='burial-min-sep=1 mutant-structure tree (needed to collect with --burial1)')
    ap.add_argument('--xtal-wt-dir', type=Path, default=BURIAL1_XTAL_WT,
                    help='beta-lactamase wild-type .done tree for panel A '
                         f'(default: {BURIAL1_XTAL_WT})')
    ap.add_argument('--xtal-mut-dir', type=Path, default=BURIAL1_XTAL_MUT,
                    help='beta-lactamase mutant .done tree for panel A '
                         f'(default: {BURIAL1_XTAL_MUT})')
    ap.add_argument('--mutant-val-csv', type=Path, default=MUTANT_VAL_CSV,
                    help=f'beta-lactamase validation table (default: {MUTANT_VAL_CSV})')
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR,
                    help=f'where to write the figures (default: {OUT_DIR})')
    ap.add_argument('--cache-dir', type=Path, default=REPO / "logs",
                    help='directory holding the collected parquet tables '
                         f'(default: {REPO / "logs"})')
    args = ap.parse_args()

    SCANS           = args.scans_dir
    DMS_DIR         = args.dms_dir
    MEGA_CSV        = args.megascale_csv
    BURIAL1_WT_DIR  = args.burial1_wt_dir
    BURIAL1_MUT_DIR = args.burial1_mut_dir
    MUTANT_VAL_CSV   = args.mutant_val_csv
    BURIAL1_XTAL_WT  = args.xtal_wt_dir
    BURIAL1_XTAL_MUT = args.xtal_mut_dir
    OUT_DIR         = args.out_dir
    DATA_PARQUET    = args.cache_dir / "dms_vs_true_frust.parquet"
    DATA_PARQUET_B1 = args.cache_dir / "dms_vs_true_frust_burial1.parquet"
    CS_PARQUET      = args.cache_dir / "class_switching.parquet"
    CS_PARQUET_B1   = args.cache_dir / "class_switching_burial1.parquet"

    if not args.plot_only:
        required = [('--scans-dir', SCANS), ('--megascale-csv', MEGA_CSV)]
        required += ([('--burial1-wt-dir', BURIAL1_WT_DIR),
                      ('--burial1-mut-dir', BURIAL1_MUT_DIR)] if args.burial1
                     else [('--dms-dir', DMS_DIR)])
        missing = [flag for flag, val in required if val is None]
        if missing:
            raise SystemExit(
                "The collect step needs these paths: " + ", ".join(missing)
                + "\nPass --plot-only to plot from the cached parquet tables instead.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dms_parquet = DATA_PARQUET_B1 if args.burial1 else DATA_PARQUET
    if args.plot_only:
        dms_df = _normalise_tool_labels(pd.read_parquet(dms_parquet))
        cs_path = CS_PARQUET_B1 if args.burial1 else CS_PARQUET
        if cs_path.exists():
            cs_df = pd.read_parquet(cs_path)
        else:
            # The class-switching table is an internal analysis, not used by any
            # manuscript figure; without it the main figure is still produced.
            print(f"No class-switching table at {cs_path}; "
                  "skipping the supplementary and class-switching figures.",
                  flush=True)
            cs_df = None
    else:
        print("Loading ddG table ...", flush=True)
        ddg_table = load_ddg_table()
        print(f"  {len(ddg_table):,} single-mutant ddG entries", flush=True)
        dms_df = collect_dms(ddg_table, n_workers=args.workers, burial1=args.burial1)
        cs_df  = collect_cs(ddg_table, n_workers=args.workers, burial1=args.burial1)
    if args.collect_only:
        return

    for tool, grp in dms_df.groupby('tool'):
        print(f"  {tool}: {len(grp):,} pairs", flush=True)

    if cs_df is not None:
        cs_df["protein_type"] = cs_df["protein"].apply(protein_type)
        if "wt_density" not in cs_df.columns:
            cs_df["wt_density"] = float('nan')
        for pt, grp in cs_df.groupby("protein_type"):
            print(f"  {pt}: {grp['protein'].nunique()} proteins, {len(grp):,} pairs", flush=True)
        for sw, grp in cs_df.groupby("switch"):
            print(f"  {sw}: {len(grp):,} pairs", flush=True)

    sub = megascale_pt(dms_df)
    sub = sub.dropna(subset=['wt_fi'])
    vmax = hex_vmax((sub['dms'].values, sub['true'].values),
                    (sub['wt_fi'].values, sub['true'].values))

    tag = "_burial1" if args.burial1 else ""
    val_df = load_validation(burial1=args.burial1)
    if val_df is not None:
        make_main_figure(val_df, sub, vmax, OUT_DIR / f"fig_dms_main{tag}_combined")
    else:
        print(f"Skipping main figure: {MUTANT_VAL_CSV} not found", flush=True)

    if cs_df is None:
        return

    make_supp_figure(sub, cs_df, vmax, OUT_DIR / f"fig_dms_supp{tag}")

    for subset in (None, "natural", "designed"):
        make_class_switching_figure(cs_df, subset=subset, tag=tag)
    for burial in ("buried", "exposed"):
        make_class_switching_figure(cs_df, burial=burial, tag=tag)
    for subset in ("natural", "designed"):
        for burial in ("buried", "exposed"):
            make_class_switching_figure(cs_df, subset=subset, burial=burial, tag=tag)


if __name__ == '__main__':
    main()
