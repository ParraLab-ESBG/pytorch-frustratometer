"""
Assemble fig1: 3×3 grid with row labels and panel letters.

Usage:
  python paper_figures/fig1-overview/make_fig1.py \\
      --samples-dir results/frustration_data_compare_latest/run_info \\
      --out paper_figures/fig1-overview/fig1_new.svg

  # without scatter data (layout only):
  python paper_figures/fig1-overview/make_fig1.py \\
      --out paper_figures/fig1-overview/fig1_layout.svg
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]

_MODES = ["singleresidue", "mutational", "configurational"]

_PANEL_LETTERS = [
    ["A", "B", "C"],
    ["D", "E", "F"],
    ["G", "H", "I"],
]

_MODE_LABELS   = ["Single Residue", "Mutational", "Configurational"]
_MODE_COLORS   = ["#1E88E5", "#8E44AD", "#FF4081"]
_MODE_COLOR    = dict(zip(_MODE_LABELS, _MODE_COLORS))

_ROW_LABELS = [
    "FRUSTRATION\nMODES",
    "CASE STUDY\n(β-lac. 4blmA)",
    "NUMERICAL\nVALIDATION",
]

_SCATTER_TITLES = {
    "singleresidue":   "Single-residue FI",
    "mutational":      "Mutational FI",
    "configurational": "Configurational FI",
}

_MAX_SCATTER = 200_000

_N_UNIT = {"singleresidue": "residues", "mutational": "contacts",
           "configurational": "contacts"}

# Compact bullets — one line each (no nested notes)
_BULLETS = {
    "Single Residue": [
        ("Decoys",  "All 20 AA at position i; μ/σ-weighted"),
        ("Fixed",   "Backbone + all contacts j"),
        ("Energy",  r"$\Sigma_j$[water(i,j) + burial(i) + elec(i,j)]"),
    ],
    "Mutational": [
        ("Decoys",  "1 000 random (AA₁, AA₂) pairs at (i, j)"),
        ("Varies",  "AA₁ at i and AA₂ at j independently"),
        ("Energy",  r"direct(i,j) + $\Sigma_k$[water + elec]"),
    ],
    "Configurational": [
        ("Decoys",  "1 000 random residue pairs from the fold"),
        ("Varies",  "Distance, density and AA type"),
        ("Energy",  r"water(i,j) + burial(i,j) + elec(i,j)"),
    ],
}

_LEGEND_ITEMS = {
    "Single Residue": [
        ("i (native AA)",         "#D4A017"),
        ("water contact j",       "#00ACC1"),
        ("direct contact j",      "#1E88E5"),
        ("context",               "#aaaaaa"),
    ],
    "Mutational": [
        ("i-j (native pair)",     "#D4A017"),
        ("water contact k",       "#C0CA33"),
        ("direct contact k",      "#43A047"),
        ("context",               "#aaaaaa"),
    ],
    "Configurational": [
        ("i-j (native pair)",     "#D4A017"),
        ("water contact",         "#DDA0DD"),
        ("direct contact",        "#FF4081"),
        ("context",               "#aaaaaa"),
        ("random pair",           "#666666"),
    ],
}

# Rendered 4BLM structures for panels A-F; set from --assets-dir. Panels whose
# render is missing are left blank (see _load_img), so G-I still plot without them.
ASSETS_DIR = Path(__file__).resolve().parent


def _struct_imgs(assets_dir):
    return {
        "Single Residue":  assets_dir / "4blm_panel_A_singleresidue.png",
        "Mutational":      assets_dir / "4blm_panel_B_mutational.png",
        "Configurational": assets_dir / "4blm_panel_C_configurational.png",
    }


def _case_study_imgs(assets_dir):
    return {
        "singleresidue":   assets_dir / "4blm_struct_true.png",
        "mutational":      assets_dir / "4blm_mutational_struct_true.png",
        "configurational": assets_dir / "4blm_configurational_struct_true.png",
    }


_STRUCT_IMGS     = _struct_imgs(ASSETS_DIR)
_CASE_STUDY_IMGS = _case_study_imgs(ASSETS_DIR)


# ── rcParams ──────────────────────────────────────────────────────────────────

def _rcparams():
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"]  = [
        "Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif",
    ]
    plt.rcParams.update({
        "axes.linewidth":    1.2,
        "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.major.size":  4,   "ytick.major.size":  4,
        "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
        "xtick.minor.size":  2,   "ytick.minor.size":  2,
        "axes.titlesize":    8,
        "axes.titleweight":  "bold",
        "axes.labelsize":    7,
        "axes.labelweight":  "bold",
        "xtick.labelsize":   6,
        "ytick.labelsize":   6,
        "legend.fontsize":   6,
    })


# ── image helpers ─────────────────────────────────────────────────────────────

def _load_img(path, crop=True, rotate180=False):
    """Load (and crop) an image; return None if it can't be read."""
    import matplotlib.image as mpimg
    try:
        img = mpimg.imread(str(path))
    except (OSError, ValueError, SyntaxError):
        return None
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if crop:
        if img.ndim == 3 and img.shape[2] == 4:
            mask = img[:, :, 3] > 10
        elif img.ndim == 3:
            mask = ~np.all(img[:, :, :3] >= 248, axis=2)
        else:
            mask = img < 248
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if rows.any() and cols.any():
            r0, r1 = np.where(rows)[0][[0, -1]]
            c0, c1 = np.where(cols)[0][[0, -1]]
            pad = 4
            r0 = max(0, r0 - pad);  r1 = min(img.shape[0], r1 + pad + 1)
            c0 = max(0, c0 - pad);  c1 = min(img.shape[1], c1 + pad + 1)
            img = img[r0:r1, c0:c1]
    if rotate180:
        img = np.rot90(img, k=2)
    return img


def _show_img(ax, img):
    """Show an already-loaded image array; hide axes decorations."""
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ── panel drawing ─────────────────────────────────────────────────────────────

def _panel_base(ax, edge_color, lw=1.5):
    """Bare white axes with a solid colored border."""
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_color(edge_color)


def _draw_mode_panel(ax, mode_label, mode_color):
    """Row 0: schematic image (left) + bullet list (right) + horizontal legend (bottom)."""
    _panel_base(ax, mode_color, lw=1.5)

    LEGEND_H  = 0.22   # bottom fraction reserved for the legend
    IMG_FRAC  = 0.52   # left fraction for the image

    # ── Structure image — left column, above legend strip ────────────────────
    img_path = _STRUCT_IMGS.get(mode_label)
    img = _load_img(img_path) if img_path else None
    if img is not None:
        ax_img = ax.inset_axes([0.01, LEGEND_H + 0.01, IMG_FRAC - 0.02, 1.0 - LEGEND_H - 0.02])
        _show_img(ax_img, img)

    # ── Bullet list — right column ────────────────────────────────────────────
    bx = IMG_FRAC + 0.03
    by = 0.96
    dy = 0.27   # step between bullets (axes fraction)

    for kw, desc in _BULLETS[mode_label]:
        ax.text(bx, by, kw + ":",
                transform=ax.transAxes, fontsize=7, fontweight="bold",
                color=mode_color, ha="left", va="top", clip_on=True)
        ax.text(bx, by - 0.10, desc,
                transform=ax.transAxes, fontsize=6.5, color="#222",
                ha="left", va="top", clip_on=True,
                multialignment="left")
        by -= dy

    # ── Horizontal legend — bottom strip ──────────────────────────────────────
    items = _LEGEND_ITEMS[mode_label]
    n     = len(items)
    col_w = 1.0 / n
    ly    = LEGEND_H / 2          # vertical center of legend strip
    dot_y = ly + 0.04
    lbl_y = ly - 0.06

    # thin separator line above legend
    ax.axhline(LEGEND_H, color="#dddddd", lw=0.6)

    for i, (txt, color) in enumerate(items):
        cx = (i + 0.5) * col_w
        dot_color = color if color else "#999999"
        ax.plot([cx], [dot_y], "o", color=dot_color, ms=4.5,
                transform=ax.transAxes, clip_on=False, zorder=8)
        ax.text(cx, lbl_y, txt,
                transform=ax.transAxes, fontsize=5.5,
                color="#333", ha="center", va="top", clip_on=True)


def _draw_case_panel(ax, mode, mode_color):
    """Row 1: case-study image filling the panel with a colored frame."""
    img_path = _CASE_STUDY_IMGS.get(mode)
    _panel_base(ax, mode_color, lw=1.8)
    img = _load_img(img_path, rotate180=True) if img_path else None
    if img is not None:
        ax_img = ax.inset_axes([0.01, 0.01, 0.98, 0.98])
        _show_img(ax_img, img)


# ── data loading ──────────────────────────────────────────────────────────────

def _load_scatter(samples_dir: Path, ref_dir: Path | None = None,
                  precomputed_dir: Path | None = None):
    """Return {mode: (pred, true, gly_mask, true_n)} or {}."""
    if samples_dir is None and precomputed_dir is None:
        return {}
    try:
        import pandas as pd
        from pytorch_frustratometer.plots.paper.paper_figures import (
            _load_samples, _drop_excluded,
        )
    except ImportError as e:
        print(f"[warn] cannot import scatter loader: {e}")
        return {}

    true_n = {}
    avg_cos = {}
    if samples_dir is not None:
        all_csv = samples_dir / "all_results.csv"
        try:
            ar = pd.read_csv(all_csv)
        except (FileNotFoundError, IsADirectoryError):
            ar = None
        if ar is not None:
            ar = _drop_excluded(ar)   # EXCLUDE_DOMAINS from paper_figures
            for m, g in ar.groupby("mode"):
                print(f"  [scatter] {m}: {len(g)} rows, n={g['n'].sum()}")
                true_n[str(m)] = int(g["n"].sum())
                if "cosine_similarity" in g.columns:
                    cos_vals = pd.to_numeric(g["cosine_similarity"], errors="coerce").dropna()
                    if len(cos_vals) > 0:
                        avg_cos[str(m)] = float(cos_vals.mean())
                    else:
                        print(f"  [scatter] {m}: all_results.csv cosine_similarity is empty")
                else:
                    print(f"  [scatter] {m}: all_results.csv has no cosine_similarity column")
        else:
            print(f"[warn] all_results.csv not found in {samples_dir}")

    out = {}
    for mode in _MODES:
        d = _load_samples(samples_dir, mode, ref_dir=ref_dir,
                          precomputed_dir=precomputed_dir)
        if d is not None and d[0] is not None:
            # Cosine similarity, best source first:
            #   1. all_results.csv: mean of per-protein cosine_similarity
            #   2. precomputed parquet: mean of per-domain cosine (recomputed)
            #   3. plotted points: one cosine over all of them (no per-domain info)
            if mode in avg_cos:
                cos_line, src = f"Avg cos sim = {avg_cos[mode]:.4f}", "all_results.csv"
            else:
                cos = (_avg_cos_from_parquet(precomputed_dir, mode, _drop_excluded)
                       if precomputed_dir is not None else None)
                if cos is not None:
                    cos_line, src = f"Avg cos sim = {cos:.4f}", "parquet (per-domain mean)"
                else:
                    p, t = np.asarray(d[0], float), np.asarray(d[1], float)
                    ok = np.isfinite(p) & np.isfinite(t)
                    p, t = p[ok], t[ok]
                    cos = float(p @ t / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))
                    cos_line, src = f"Cos sim = {cos:.4f}", "all plotted points (pooled)"
            print(f"  [scatter] {mode}: {cos_line}  (from {src})")
            # Use actual loaded count (inner join with FR) as n, not all_results.csv count.
            # all_results.csv counts PTF-only residues before FR join — always larger and misleading.
            loaded_n = len(d[0])
            out[mode] = (d[0], d[1], d[2], loaded_n, cos_line)
    return out


def _avg_cos_from_parquet(precomputed_dir: Path, mode: str, drop_excluded):
    """Mean per-domain cosine similarity of pred vs true FI from the precomputed parquet.

    Fallback for when all_results.csv (which has a cosine_similarity column) is
    not available. Same equal-weight-per-domain averaging.
    """
    import pandas as pd
    try:
        df = pd.read_parquet(precomputed_dir / f"ptf_fr_{mode}.parquet",
                             columns=["domain", "pred", "true"])
    except Exception:
        return None
    df = drop_excluded(df)
    df = df[np.isfinite(df["pred"]) & np.isfinite(df["true"])]
    if df.empty:
        return None
    p = df["pred"].to_numpy(float)
    t = df["true"].to_numpy(float)
    g = df.assign(pt=p * t, pp=p * p, tt=t * t).groupby("domain", observed=True)[["pt", "pp", "tt"]].sum()
    denom = np.sqrt(g["pp"] * g["tt"])
    cos = (g["pt"] / denom)[denom > 0]
    return float(cos.mean()) if len(cos) else None


# ── scatter panel ─────────────────────────────────────────────────────────────

def _draw_scatter(ax, mode, scatter_data):
    from matplotlib.colors import LinearSegmentedColormap
    from pytorch_frustratometer.plots.common import (
        draw_scatter_hexbin, PALETTE, MODE_THRESHOLDS, LO_PAIR, HI_PAIR,
    )

    title = _SCATTER_TITLES[mode]
    col   = _MODES.index(mode)

    if mode not in scatter_data:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#aaa", fontsize=7)
        ax.set_title(title, loc="left")
        return

    pred, true, gly_mask, true_n, cos_line = scatter_data[mode]
    metric_pred, metric_true = pred.copy(), true.copy()

    if len(pred) > _MAX_SCATTER:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pred), size=_MAX_SCATTER, replace=False)
        pred, true = pred[idx], true[idx]

    lo, hi = MODE_THRESHOLDS.get(mode, (LO_PAIR, HI_PAIR))
    cmap   = LinearSegmentedColormap.from_list(f"_c_{mode}", ["#f0f0f0", PALETTE[mode]])

    draw_scatter_hexbin(
        ax, pred, true,
        title="",
        cmap=cmap,
        xlabel=r"FrustratometeR $\mathrm{FI}$",
        ylabel=r"PyTorch Frustratometer $\mathrm{FI}$" if col == 0 else "",
        line_color=PALETTE[mode],
        gly_mask=None,
        lo=lo, hi=hi,
        metric_pred=metric_pred,
        metric_true=metric_true,
        true_n=true_n,
        stats_lines=([cos_line] if cos_line else [])
                    + [f"n = {true_n:,} {_N_UNIT[mode]}"],
    )
    if col != 0:
        ax.yaxis.label.set_visible(False)

    ax.set_title(title, loc="left")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.tick_params(width=1.2, length=4, which="major")
    ax.tick_params(width=0.8, length=2, which="minor")


# ── standalone G/H/I panels ───────────────────────────────────────────────────

def save_scatter_panels(samples_dir, out_dir, ref_dir=None, precomputed_dir=None):
    """Save G, H, I scatter panels as individual PNG + SVG files."""
    scatter_data = _load_scatter(samples_dir, ref_dir=ref_dir,
                                 precomputed_dir=precomputed_dir)
    if not scatter_data:
        print("No scatter data — nothing to save.")
        return

    _rcparams()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    letters = {"singleresidue": "G", "mutational": "H", "configurational": "I"}

    for mode in _MODES:
        letter = letters[mode]
        fig, ax = plt.subplots(figsize=(3.0, 3.0))
        _draw_scatter(ax, mode, scatter_data)
        # Always show y-label on standalone panels
        ax.set_ylabel(r"PyTorch Frustratometer $\mathrm{FI}$")
        ax.yaxis.label.set_visible(True)
        fig.tight_layout()
        stem = out_dir / f"panel_{letter}_{mode}"
        fig.savefig(str(stem) + ".png", dpi=300, bbox_inches="tight")
        fig.savefig(str(stem) + ".svg", bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved panel {letter} → {stem}.png / .svg")


# ── main figure ───────────────────────────────────────────────────────────────

def make_fig1(samples_dir, out, ref_dir=None, precomputed_dir=None):
    _rcparams()

    scatter_data = _load_scatter(samples_dir, ref_dir=ref_dir,
                                 precomputed_dir=precomputed_dir)
    if scatter_data:
        print(f"Loaded scatter data for: {list(scatter_data)}")
    else:
        print("No scatter data — G/H/I will show 'no data'.")

    fig = plt.figure(figsize=(7.5, 9.5))

    # Outer gridspec — left margin for row labels, right edge tight
    outer = gridspec.GridSpec(
        1, 1, figure=fig,
        left=0.07, right=0.98,
        top=0.94, bottom=0.04,
    )

    # 3 rows; row 0 gets more height (mode schematics have more content)
    row_gs = gridspec.GridSpecFromSubplotSpec(
        3, 1,
        subplot_spec=outer[0, 0],
        hspace=0.38,
        height_ratios=[1.35, 1.0, 1.0],
    )

    wspace = 0.18
    panel_gs = [
        gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=row_gs[r, 0], wspace=wspace)
        for r in range(3)
    ]

    all_axes = {}

    # Row 0 — mode schematics
    for col, mode_label in enumerate(_MODE_LABELS):
        ax = fig.add_subplot(panel_gs[0][0, col])
        _draw_mode_panel(ax, mode_label, _MODE_COLORS[col])
        all_axes[(0, col)] = ax

    # Row 1 — case study
    for col, mode in enumerate(_MODES):
        ax = fig.add_subplot(panel_gs[1][0, col])
        _draw_case_panel(ax, mode, _MODE_COLORS[col])
        all_axes[(1, col)] = ax

    # Row 2 — scatter
    for col, mode in enumerate(_MODES):
        ax = fig.add_subplot(panel_gs[2][0, col])
        _draw_scatter(ax, mode, scatter_data)
        all_axes[(2, col)] = ax

    # ── Post-draw annotations ─────────────────────────────────────────────────
    fig.canvas.draw()

    # Column headers — bold mode name above each column, colored
    for col, (label, color) in enumerate(zip(_MODE_LABELS, _MODE_COLORS)):
        pos = all_axes[(0, col)].get_position()
        cx  = (pos.x0 + pos.x1) / 2
        fig.text(cx, pos.y1 + 0.008, label,
                 fontsize=9, fontweight="bold", color=color,
                 ha="center", va="bottom", transform=fig.transFigure)

    # Panel letters — top-left corner, just inside each panel
    for row in range(3):
        for col in range(3):
            pos = all_axes[(row, col)].get_position()
            fig.text(pos.x0 + 0.004, pos.y1 - 0.004,
                     f"{_PANEL_LETTERS[row][col]}.",
                     fontsize=9, fontweight="bold",
                     color="white" if row == 1 else "black",
                     va="top", ha="left",
                     transform=fig.transFigure)

    # Row labels — rotated text on the far left
    for row in range(3):
        pos = all_axes[(row, 0)].get_position()
        yc  = (pos.y0 + pos.y1) / 2
        fig.text(0.012, yc, _ROW_LABELS[row],
                 rotation=90, ha="center", va="center",
                 fontsize=7.5, fontweight="bold",
                 transform=fig.transFigure)

    # Thin horizontal dividers between rows
    for r_above, r_below in [(0, 1), (1, 2)]:
        y_above = all_axes[(r_above, 0)].get_position().y0
        y_below = all_axes[(r_below, 0)].get_position().y1
        y_mid   = (y_above + y_below) / 2
        fig.add_artist(mlines.Line2D(
            [0.03, 0.99], [y_mid, y_mid],
            transform=fig.transFigure,
            color="#cccccc", lw=0.7, clip_on=False,
        ))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), bbox_inches="tight", dpi=200)
    fig.savefig(str(out) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def main():
    global _STRUCT_IMGS, _CASE_STUDY_IMGS, ASSETS_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-dir", default=None)
    ap.add_argument("--ref-dir", default=None,
                    help="Directory with FrustratometeR reference files for comparison "
                         "(required when PTF output files lack TrueFrstIndex)")
    ap.add_argument("--precomputed-dir", default=None,
                    help="Directory of parquet files from precompute_cath_data.py "
                         "(fastest; skips per-file CSV loading)")
    ap.add_argument("--out", default="fig1.svg")
    ap.add_argument("--assets-dir", default=None,
                    help="directory holding the rendered 4BLM structures for "
                         "panels A-F (4blm_panel_{A,B,C}_*.png, "
                         "4blm_*struct_true.png); those panels are left blank "
                         "if it is not given")
    ap.add_argument("--panels-only", action="store_true",
                    help="Save G/H/I scatter panels as individual PNG+SVG instead of the full figure")
    ap.add_argument("--panels-dir", default=None,
                    help="Output directory for individual panels (default: same dir as --out)")
    args = ap.parse_args()
    if args.assets_dir is not None:
        ASSETS_DIR = Path(args.assets_dir)
        _STRUCT_IMGS     = _struct_imgs(ASSETS_DIR)
        _CASE_STUDY_IMGS = _case_study_imgs(ASSETS_DIR)
        missing = [p for p in list(_STRUCT_IMGS.values()) + list(_CASE_STUDY_IMGS.values())
                   if not p.exists()]
        if missing:
            print(f"  warning: {len(missing)} structure render(s) not found in "
                  f"{ASSETS_DIR}; those panels will be blank")

    ref_dir       = Path(args.ref_dir)       if args.ref_dir       else None
    samples_dir   = Path(args.samples_dir)   if args.samples_dir   else None
    precomputed_dir = Path(args.precomputed_dir) if args.precomputed_dir else None

    if args.panels_only:
        panels_dir = Path(args.panels_dir) if args.panels_dir else Path(args.out).parent
        save_scatter_panels(samples_dir, panels_dir, ref_dir=ref_dir,
                            precomputed_dir=precomputed_dir)
    else:
        make_fig1(samples_dir, Path(args.out), ref_dir=ref_dir,
                  precomputed_dir=precomputed_dir)


if __name__ == "__main__":
    main()
