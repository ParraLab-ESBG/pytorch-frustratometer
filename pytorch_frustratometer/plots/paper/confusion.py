"""
Confusion matrix: PyTorch Frustratometer vs FrustratometeR classification.

Off-diagonal cells show mean distance of FrustratometeR FI from the nearest
classification boundary (small = borderline threshold case, large = genuine
disagreement).

Usage:
  python paper_figures/fig1-overview/make_confusion.py \\
      --samples-dir results/frustration_data_compare_dompdb/debug_failures \\
      --out paper_figures/fig1-overview/confusion.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

_REPO_ROOT = Path(__file__).resolve().parents[3]

_MODES         = ["singleresidue", "mutational", "configurational"]
_MODE_LABELS   = ["Single Residue", "Mutational", "Configurational"]
_MODE_COLORS   = ["#1E88E5", "#8E44AD", "#FF4081"]
_PANEL_LETTERS = ["A", "B", "C"]
_CLASS_LABELS  = ["Highly\nFrustrated", "Neutral", "Minimally\nFrustrated"]


def _rcparams():
    import matplotlib.font_manager as fm
    # Pick Times New Roman if available, otherwise closest serif on the system
    _available = {f.name for f in fm.fontManager.ttflist}
    _preference = ["Times New Roman", "Times", "Nimbus Roman No9 L",
                   "Nimbus Roman", "FreeSerif", "Liberation Serif", "DejaVu Serif"]
    _face = next((f for f in _preference if f in _available), "serif")
    plt.rcParams.update({
        "font.family":      _face,
        "axes.linewidth":   0,
        "axes.titlesize":   8,
        "axes.titleweight": "bold",
        "axes.labelsize":   7,
        "xtick.labelsize":  7,
        "ytick.labelsize":  7,
        "mathtext.fontset": "custom",
        "mathtext.rm":      _face,
        "mathtext.it":      _face + ":italic",
        "mathtext.bf":      _face + ":bold",
    })


def _load_scatter(samples_dir: Path, ref_dir: Path | None = None,
                  precomputed_dir: Path | None = None):
    try:
        from pytorch_frustratometer.plots.paper.paper_figures import (
            _load_samples, _drop_excluded,
        )
    except ImportError as e:
        print(f"[warn] {e}")
        return {}

    true_n = {}
    if samples_dir is not None:
        all_csv = samples_dir / "all_results.csv"
        if all_csv.is_file():
            import pandas as pd
            ar = _drop_excluded(pd.read_csv(all_csv))   # EXCLUDE_DOMAINS
            for m, g in ar.groupby("mode"):
                true_n[str(m)] = int(g["n"].sum())
        else:
            print("[warn] all_results.csv not found")

    out = {}
    for mode in _MODES:
        d = _load_samples(samples_dir, mode, ref_dir=ref_dir,
                          precomputed_dir=precomputed_dir)
        if d is not None and d[0] is not None:
            out[mode] = (d[0], d[1], true_n.get(mode),
                         _load_domains(precomputed_dir, mode, len(d[0])))
    return out


def _load_domains(precomputed_dir, mode, n_expected):
    """Per-point domain names, aligned with _load_samples' pred/true.

    Only the precomputed parquet carries a domain column; returns None otherwise
    (or if the row count doesn't line up with what _load_samples returned).
    """
    if precomputed_dir is None:
        return None
    import pandas as pd
    from pytorch_frustratometer.plots.paper.paper_figures import _drop_excluded
    try:
        df = pd.read_parquet(precomputed_dir / f"ptf_fr_{mode}.parquet",
                             columns=["domain", "pred", "true"])
    except Exception:
        return None
    # Same exclusion + finite filter as paper_figures._load_samples/_load_from_parquet
    df = _drop_excluded(df)
    ok = np.isfinite(df["pred"].to_numpy(float)) & np.isfinite(df["true"].to_numpy(float))
    dom = df["domain"].astype(str).to_numpy()[ok]
    return dom if len(dom) == n_expected else None


def _print_domains_with_dist(mode, i, j, domains, dist, min_dist=0.0):
    """Print domains whose mean boundary distance in off-diagonal cell (i, j) > min_dist."""
    import pandas as pd
    per_dom = (pd.DataFrame({"domain": domains, "d": dist})
               .groupby("domain")["d"].agg(["size", "mean"])
               .query("mean > @min_dist")
               .sort_values("mean", ascending=False))
    pt, fr = (_CLASS_LABELS[k].replace("\n", " ") for k in (i, j))
    print(f"\n[{mode}] PyTorch={pt} / FrustratometeR={fr}: "
          f"{len(per_dom)} domains with avg distance > {min_dist:g}")
    for dom, row in per_dom.iterrows():
        print(f"  {dom}\tn={int(row['size'])}\tavg_d={row['mean']:.3f}")
    return per_dom.reset_index().assign(mode=mode, pytorch_cls=pt, fr_cls=fr)


def _classify(fi, lo, hi):
    import torch
    from pytorch_frustratometer.utils.weights import classify_frustration
    thr = torch.tensor([lo, hi])
    return classify_frustration(torch.from_numpy(np.asarray(fi, dtype=np.float32)), thr).numpy()


def _dist_to_boundary(true_fi, true_cls, pred_cls, lo, hi):
    """Mean distance of true FI from the boundary separating true_cls and pred_cls."""
    # Relevant boundary
    pair = (true_cls, pred_cls)
    if pair in ((0, 1), (1, 0)):
        bnd = lo
    elif pair in ((1, 2), (2, 1)):
        bnd = hi
    elif true_cls == 0:   # 0→2: nearest boundary for class 0 is lo
        bnd = lo
    else:                 # 2→0: nearest boundary for class 2 is hi
        bnd = hi
    distance = np.abs(true_fi - bnd)
    return float(np.mean(distance)), distance


def _draw_panel(ax, pred, true, lo, hi, mode_color, letter, label, n_total, show_ylabel,
                domains=None, mode="", min_dist=0.0, dist_rows=None):
    from sklearn.metrics import confusion_matrix

    ok    = np.isfinite(pred) & np.isfinite(true)
    p, t  = pred[ok], true[ok]
    doms  = domains[ok] if domains is not None else None
    p_cls = _classify(p, lo, hi)
    t_cls = _classify(t, lo, hi)

    cm      = confusion_matrix(p_cls, t_cls, labels=[0, 1, 2])   # rows=PyTorch, cols=FrustratometeR
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    # ── Heatmap (no interpolation, no tick lines) ─────────────────────────────
    cmap = LinearSegmentedColormap.from_list("_cm", ["#ffffff", mode_color])
    im   = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1,
                     aspect="equal", interpolation="nearest")

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.invert_yaxis()

    # axes-fraction helpers: cell j maps to x_f, cell i (inverted) maps to y_f
    def xf(j): return (j + 0.5) / 3.0
    def yf(i): return (2.5 - i) / 3.0

    # ── X class labels just below the axes ────────────────────────────────────
    for j, lbl in enumerate(_CLASS_LABELS):
        ax.text(xf(j), -0.04, lbl, ha="center", va="top", fontsize=6.5,
                transform=ax.transAxes, clip_on=False)

    # ── X axis title below the class labels ───────────────────────────────────
    ax.text(0.5, -0.26, "FrustratometeR", ha="center", va="top",
            fontsize=7, fontweight="bold", transform=ax.transAxes, clip_on=False)

    # ── Y class labels and axis title (first column only) ────────────────────
    if show_ylabel:
        for i, lbl in enumerate(_CLASS_LABELS):
            ax.text(-0.04, yf(i), lbl, ha="right", va="center", fontsize=6.5,
                    transform=ax.transAxes, clip_on=False)
        ax.text(-0.45, 0.5, "PyTorch Frustratometer", ha="center", va="center",
                fontsize=7, fontweight="bold", rotation=90,
                transform=ax.transAxes, clip_on=False)

    # ── Cell annotations ──────────────────────────────────────────────────────
    for i in range(3):
        for j in range(3):
            val  = cm_norm[i, j]
            cnt  = cm[i, j]
            ink  = "black" if val < 0.50 else "white"

            if i == j:
                ax.text(j, i, f"{cnt:,}\n({val*100:.2f}%)",
                        ha="center", va="center", fontsize=5,
                        color=ink, fontweight="bold")
            else:
                mask = (p_cls == i) & (t_cls == j)   # rows=PyTorch(i), cols=FrustratometeR(j)
                avg_dist, dist = _dist_to_boundary(t[mask], i, j, lo, hi) if mask.any() else (0.0, None)
                if doms is not None and dist is not None:
                    rows = _print_domains_with_dist(mode, i, j, doms[mask], dist, min_dist)
                    if dist_rows is not None:
                        dist_rows.append(rows)
                ax.text(j, i, f"{cnt:,}\n({val*100:.2f}%)",
                        ha="center", va="center", fontsize=5, color=ink)
                if avg_dist > 0:
                    ax.text(j, i + 0.30+.005, f"d={avg_dist:.2f}",
                            ha="center", va="center", fontsize=4.5,
                            color=ink, fontstyle="italic", alpha=0.9)
                    

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.set_title(f"{letter}. {label}", fontsize=8, fontweight="bold",
                 loc="left", pad=8)
    n_shown = int(ok.sum())
    unit = "residues" if "Single" in label else "contacts"
    ax._n_label = f"n = {n_shown:,} {unit}"
    if n_total and n_total != n_shown:
        ax._n_label += f" (of {n_total:,})"

    return im


def make_confusion(samples_dir, out, ref_dir=None, precomputed_dir=None, min_dist=0.0):
    _rcparams()

    data = _load_scatter(samples_dir, ref_dir=ref_dir, precomputed_dir=precomputed_dir)
    if not data:
        print("No data — aborting.")
        return
    if all(v[3] is None for v in data.values()):
        print("[warn] per-domain listing needs --precomputed-dir (only the parquet "
              "files carry domain names) — skipping it")
    dist_rows = []

    from pytorch_frustratometer.plots.common import MODE_THRESHOLDS, LO_PAIR, HI_PAIR

    fig = plt.figure(figsize=(7.5, 3.8))
    outer = gridspec.GridSpec(1, 1, figure=fig,
                              left=0.13, right=0.94, top=0.82, bottom=0.18)
    gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[0, 0], wspace=0.50)

    axes    = [fig.add_subplot(gs[0, c]) for c in range(3)]
    last_im = None

    for col, mode in enumerate(_MODES):
        ax     = axes[col]
        label  = _MODE_LABELS[col]
        color  = _MODE_COLORS[col]
        lo, hi = MODE_THRESHOLDS.get(mode, (LO_PAIR, HI_PAIR))

        if mode not in data:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, color="#aaa")
            ax.set_title(f"{_PANEL_LETTERS[col]}. {label}", fontsize=8,
                         fontweight="bold", loc="left")
            ax._n_label = ""
            continue

        pred, true, n_total, domains = data[mode]
        im = _draw_panel(ax, pred, true, lo, hi, color,
                         _PANEL_LETTERS[col], label, n_total,
                         show_ylabel=(col == 0), domains=domains, mode=mode,
                         min_dist=min_dist, dist_rows=dist_rows)
        last_im = im

    # ── n= labels: small gray, below the bold title ───────────────────────────
    fig.canvas.draw()
    for ax in axes:
        n_lbl = getattr(ax, "_n_label", "")
        if not n_lbl:
            continue
        pos = ax.get_position()
        fig.text(0.0, 1.04, n_lbl,
                 fontsize=5, color="#888888",
                 va="top", ha="left",
                 transform=ax.transAxes)

    # ── Shared colorbar — neutral gray scale (same intensity, different hue per panel) ──
    import matplotlib.cm as mcm
    gray_cmap = LinearSegmentedColormap.from_list("_gray", ["#ffffff", "#222222"])
    sm = mcm.ScalarMappable(cmap=gray_cmap,
                            norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cax = fig.add_axes([0.955, 0.18, 0.016, 0.64])
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_label("Row fraction", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)

    out.parent.mkdir(parents=True, exist_ok=True)
    if dist_rows:
        import pandas as pd
        csv = out.with_name(out.stem + "_offdiag_domains.csv")
        pd.concat(dist_rows, ignore_index=True).rename(
            columns={"size": "n", "mean": "avg_dist"}).to_csv(csv, index=False)
        print(f"\nPer-domain off-diagonal distances → {csv}")
    fig.savefig(str(out), bbox_inches="tight", dpi=200)
    fig.savefig(str(out) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-dir", default=None)
    ap.add_argument("--ref-dir", default=None,
                    help="Directory with FrustratometeR reference files for comparison "
                         "(required when PTF output files lack TrueFrstIndex)")
    ap.add_argument("--precomputed-dir", default=None,
                    help="Directory of parquet files from precompute_cath_data.py")
    ap.add_argument("--out", default="confusion.png")
    ap.add_argument("--min-dist", type=float, default=0.0,
                    help="List domains whose mean off-diagonal distance to the "
                         "boundary exceeds this (default: 0)")
    args = ap.parse_args()
    samples_dir     = Path(args.samples_dir)     if args.samples_dir     else None
    precomputed_dir = Path(args.precomputed_dir) if args.precomputed_dir else None
    make_confusion(samples_dir, Path(args.out),
                   ref_dir=Path(args.ref_dir) if args.ref_dir else None,
                   precomputed_dir=precomputed_dir, min_dist=args.min_dist)


if __name__ == "__main__":
    main()
