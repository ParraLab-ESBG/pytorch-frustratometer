"""
DMS frustration heatmaps (Supp. Fig. 4).

Reads the burial-min-sep=1 DMFS outputs, which are what the published figure
used, and writes one heatmap per species plus a combined figure.

Usage:
    python -m pytorch_frustratometer.plots.paper.dms_heatmaps \\
        --dms-dir results/mutant_validation/pytorch_burial1_wt \\
        --validated-csv results/mutant_validation/mutant_validation.csv \\
        --out-dir dms_heatmaps
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.gridspec as gridspec
import matplotlib.patches
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
# Repo root when running from a source checkout; all three are overridable on
# the command line.
REPO     = Path(__file__).resolve().parents[3]
DMS_DIR  = REPO / "results" / "mutant_validation" / "pytorch_burial1_wt"
MAIN_DMS_FILE = (DMS_DIR / "4blm_A.done" / "FrustrationData"
                 / "4blm_A.pdb_singleresidue_mutations")
VALIDATED_MUTATIONS_FILE = REPO / "results/mutant_validation/mutant_validation.csv"
OUT_DIR  = Path("dms_heatmaps")

from pytorch_frustratometer.plots.mutations import (
    _draw_heatmap, _AA_TO_IDX, _build_crop_arrays, _CROP_SENTINEL,
)
from pytorch_frustratometer.plots.common import CMAP_FI

# ── What to mark ──────────────────────────────────────────────────────────────
ORGANISM_COL = "mut_organism"

ACTIVE_SITE = {70: ("S", "#E07B00", "right"),
               73: ("K", "#7B2D8B", "left"),
               166: ("E", "#007B8F", "center")}

MAIN_PDB             = "4BLM"
MAIN_ORGANISMS       = ["Klebsiella pneumoniae"]
MAIN_EXTRA_MUTATIONS = ["E166A", "K73A", "S70A", "S70G"]

EXCLUDE_MUTATIONS = ["D179Y"]

NON_AMBLER_WT = {"1XX2": "class C"}

STRUCTURE_ORGANISM = {"4BLM": "Bacillus licheniformis",
                      "1YLY": "Escherichia coli"}

# ── Star colours by species ────────────────────────────────────────────────────
OWN_SPECIES_COLOR = "black"
SPECIES_COLORS = {
    "Klebsiella pneumoniae":  "#1F4FD1",
    "Bacillus licheniformis": "#C2185B",
    "Escherichia coli":       "#8C6D1F",
    "Staphylococcus aureus":  "#5E35B1",
    "Enterobacter cloacae":   "#00838F",
}
_FALLBACK_COLORS = ["#6D4C41", "#455A64", "#AD1457", "#283593"]
STAR_LW = 2.0
DIAMOND_SIZE = 110
STRUCTURE_CLASS = "class A"
LEGEND_TITLE = "Valid mutations (species, Ambler mapped)"
LEGEND_FACE, LEGEND_EDGE, LEGEND_ALPHA = "#D9D9D9", "#8C8C8C", 0.8
SHOW_TITLE   = True

# ── Style ─────────────────────────────────────────────────────────────────────
ACTIVE_SITE_LABEL_SIZE = 20
ACTIVE_SITE_BOX_LW     = 4.0
ACTIVE_SITE_LABEL_GAP  = 0.15
XTICK_SIZE_CROPPED     = 12
XTICK_EVERY_OTHER      = True
CBAR_LABEL_SIZE, CBAR_TICK_SIZE = 12, 11
XTICK_SIZE_FULL        = 11
XTICK_ROTATION         = 45
TITLE_SIZE             = 15
TITLE_PAD              = 34
CROP_FIGSIZE   = (850 / 72, 507 / 72)
CROP_MAX_COLS  = 52
CROP_MIN_WINDOW, CROP_MERGE_GAP, CROP_END_RES = 4, 6, 1

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"]  = ["Times New Roman", "FreeSerif",
                                      "Nimbus Roman No9 L", "DejaVu Serif"]
matplotlib.rcParams["mathtext.fontset"] = "custom"
matplotlib.rcParams["mathtext.it"] = "serif:italic"
matplotlib.rcParams["mathtext.rm"] = "serif"
FI_NORM = TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4)


# ── Data ──────────────────────────────────────────────────────────────────────

def load_dms(path):
    df = pd.read_csv(path, sep=r"\s+")
    df.columns = [c.lstrip("#") for c in df.columns]
    df["Res"] = pd.to_numeric(df["Res"], errors="coerce")
    df["FrstIndex"] = pd.to_numeric(df["FrstIndex"], errors="coerce")
    df = df.dropna(subset=["Res", "FrstIndex"])
    df["Res"] = df["Res"].astype(int)

    res_order = sorted(df["Res"].unique())
    pos = {r: i for i, r in enumerate(res_order)}
    fi = np.full((len(res_order), 20), np.nan, dtype=np.float32)
    wt_idx = np.full(len(res_order), -1, dtype=int)
    wt_aas = ["?"] * len(res_order)
    for r, wt, mut, v in zip(df["Res"], df["AA_native"], df["AA_mutant"], df["FrstIndex"]):
        i = pos[r]
        j = _AA_TO_IDX.get(str(mut))
        if j is not None:
            fi[i, j] = v
        if str(wt) in _AA_TO_IDX:
            wt_idx[i], wt_aas[i] = _AA_TO_IDX[str(wt)], str(wt)
    return res_order, fi, wt_idx, wt_aas


def _crop_windows(centres, n, window):
    spans = [(max(0, c - window), min(n, c + window + 1)) for c in centres]
    spans += [(0, CROP_END_RES), (n - CROP_END_RES, n)]
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1] + CROP_MERGE_GAP:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(m) for m in merged]


def _n_cols(windows):
    return sum(e - s for s, e in windows) + len(windows) - 1


def make_crop_ranges(positions, res_order):
    idx = {r: i for i, r in enumerate(res_order)}
    centres = [idx[r] for r in positions if r in idx]
    n = len(res_order)
    best = _crop_windows(centres, n, CROP_MIN_WINDOW)
    for w in range(CROP_MIN_WINDOW + 1, n):
        cand = _crop_windows(centres, n, w)
        if _n_cols(cand) > CROP_MAX_COLS:
            break
        best = cand
    return best


def pick_numbering(rows, aa_at):
    best, best_hits = "wt_pdb_res", -1
    for col in ("wt_pdb_res", "wt_1based"):
        hits = sum(aa_at.get(int(r)) == a for r, a in zip(rows[col], rows["wt_aa"]))
        if hits > best_hits:
            best, best_hits = col, hits
    return best, best_hits


def structure_organism(pdb, val):
    if pdb in STRUCTURE_ORGANISM:
        return STRUCTURE_ORGANISM[pdb]
    own = val[val["wt_pdb"].str.upper() == pdb]
    return own["wt_organism"].mode().iat[0] if len(own) else None


def marks_for(pdb, aa_at, val):
    notes, outside, active_stars, boxes = [], [], {}, {}
    star_species = {}

    for n, (aa, colour, align) in ACTIVE_SITE.items():
        if aa_at.get(n) == aa:
            boxes[n] = (f"{aa}{n}", colour, align)

    org = structure_organism(pdb, val)
    rows = val[val[ORGANISM_COL] == org] if org else val.iloc[:0]
    if org is None:
        notes.append("no CSV rows for this structure and not in STRUCTURE_ORGANISM — no stars")

    own_mask = rows["wt_pdb"].str.upper() == pdb
    own_col = "wt_pdb_res"
    if own_mask.any():
        own_col, hits = pick_numbering(rows[own_mask], aa_at)
        notes.append(f"own mutations: numbering from CSV column {own_col} "
                     f"({hits}/{int(own_mask.sum())} WT residues match)")

    for is_own, (_, row) in zip(own_mask, rows.iterrows()):
        wt, mut, amb, name = row["wt_aa"], row["mut_aa"], int(row["ref_pdb_res"]), row["mutation"]
        src = f"{name} ({row['wt_pdb']})"
        if is_own:
            r = int(row[own_col])
            if aa_at.get(r) != wt:
                notes.append(f"{src}: residue {r} is {aa_at.get(r, 'missing')}, CSV WT is {wt} — skipped")
                continue
        else:
            if str(row["wt_pdb"]).upper() in NON_AMBLER_WT:
                notes.append(f"{src}: WT is not class A (NON_AMBLER_WT) — not mapped onto {pdb}")
                continue
            if own_col != "wt_pdb_res":
                notes.append(f"{src}: run is renumbered, cannot map by Ambler number — skipped")
                continue
            r = amb
            if r not in aa_at:
                notes.append(f"{src}: Ambler {r} not in {pdb} — skipped")
                continue
            if aa_at[r] == mut:
                notes.append(f"{src}: {pdb} already has {mut}{r} — skipped")
                continue
            if aa_at[r] != wt:
                notes.append(f"{src}: mapped onto {pdb} {aa_at[r]}{r} (WT differs)")
        wt_pdb = str(row["wt_pdb"]).upper()
        if amb in ACTIVE_SITE and (r in boxes or is_own) and pdb not in NON_AMBLER_WT:
            _, colour, align = ACTIVE_SITE[amb]
            boxes.setdefault(r, (f"{aa_at[r]}{r}", colour, align))
            active_stars.setdefault(r, [])
            if mut not in active_stars[r]:
                active_stars[r].append(mut)
        elif (r, mut) not in outside:
            outside.append((r, mut))
            star_species[(r, mut)] = (row[ORGANISM_COL],
                                      None if is_own else NON_AMBLER_WT.get(wt_pdb))

    return outside, boxes, active_stars, rows, notes, star_species


# ── Drawing ───────────────────────────────────────────────────────────────────

def restyle(ax, xtick_size, boxes):
    ax.tick_params(axis="x", labelsize=xtick_size)
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "…":
            lbl.set_rotation(0); lbl.set_ha("center")
            continue
        lbl.set_rotation(XTICK_ROTATION); lbl.set_ha("right"); lbl.set_rotation_mode("anchor")

    colours = {matplotlib.colors.to_hex(c) for _, c, _ in boxes.values()}
    active_site_cols = set()
    for p in ax.patches:
        if isinstance(p, matplotlib.patches.Rectangle) and \
                matplotlib.colors.to_hex(p.get_edgecolor()) in colours:
            p.set_linewidth(ACTIVE_SITE_BOX_LW)
            active_site_cols.add(round(p.get_x() + 0.5))

    BLACK = matplotlib.colors.to_hex("black")
    for p in ax.patches:
        if (isinstance(p, matplotlib.patches.Rectangle) and
                matplotlib.colors.to_hex(p.get_edgecolor()) == BLACK and
                abs(p.get_width() - 1.0) < 0.01 and abs(p.get_height() - 1.0) < 0.01 and
                round(p.get_x() + 0.5) in active_site_cols):
            p.set_linewidth(ACTIVE_SITE_BOX_LW)

    top = max(ax.get_ylim())
    align = {lab: a for lab, _, a in boxes.values()}
    for t in ax.texts:
        a = align.get(t.get_text())
        if a is None:
            continue
        t.set_fontsize(ACTIVE_SITE_LABEL_SIZE)
        t.set_y(top + ACTIVE_SITE_LABEL_GAP); t.set_va("bottom")
        x = t.get_position()[0]
        if a == "right":
            t.set_x(x + 0.5); t.set_ha("right")
        elif a == "left":
            t.set_x(x - 0.5); t.set_ha("left")
        else:
            t.set_ha("center")


def species_color(org, own_org, _cache={}):
    if org == own_org:
        return OWN_SPECIES_COLOR
    if org in SPECIES_COLORS:
        return SPECIES_COLORS[org]
    if org not in _cache:
        _cache[org] = _FALLBACK_COLORS[len(_cache) % len(_FALLBACK_COLORS)]
    return _cache[org]


def thin_xticks(ax, drawn_res, primary_res, secondary_res=(), spacing=1):
    labels = ax.get_xticklabels()
    ticks = ax.xaxis.get_major_ticks()
    n = len(drawn_res)
    res = [int(r) for r in drawn_res]
    sep = [r == _CROP_SENTINEL for r in res]
    keep = [r in primary_res for r in res]

    def free(p):
        return not any(0 <= q < n and (keep[q] or sep[q])
                       for q in range(p - spacing, p + spacing + 1) if q != p)

    for p in range(n):
        if not keep[p] and not sep[p] and res[p] in secondary_res and free(p):
            keep[p] = True
    for p in range(n):
        if not keep[p] and not sep[p] and free(p):
            keep[p] = True
    for p, (lbl, tick) in enumerate(zip(labels, ticks)):
        if p < n and not keep[p]:
            lbl.set_visible(False)
            if not sep[p]:
                tick.tick1line.set_markersize(2)


def color_stars(ax, drawn_res, star_species, own_org, has_active_muts=False, own_note=None):
    idx_to_aa = {i: a for a, i in _AA_TO_IDX.items()}
    used = {}
    for coll in ax.collections:
        sizes = coll.get_sizes()
        if len(sizes) != 1 or sizes[0] != 100:
            continue
        col, row = coll.get_offsets()[0]
        res = int(drawn_res[int(round(col))])
        if res == _CROP_SENTINEL:
            continue
        key = star_species.get((res, idx_to_aa.get(int(round(row)))))
        if key is None:
            continue
        org, note = key
        c = species_color(org, own_org)
        coll.set_facecolor(c)
        used[key] = c
    if not used:
        if has_active_muts and own_org:
            used[(own_org, own_note)] = OWN_SPECIES_COLOR
        else:
            return

    def label(org, note):
        if org == own_org:
            class_str = own_note or STRUCTURE_CLASS
            tag = f"{class_str}; WT species"
        else:
            tag = note or "class A"
        return r"$\it{" + org.replace(" ", r"\ ") + "}$ (" + tag + ")"

    order = sorted(used, key=lambda k: (k[0] != own_org, k[1] is not None, k[0]))
    handles = [plt.Line2D([], [], marker="o", linestyle="none",
                          markersize=9,
                          markerfacecolor=used[(org, note)], markeredgecolor="none",
                          label=label(org, note))
               for org, note in order]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=len(handles), frameon=False, fontsize=11,
              handletextpad=0.3, labelspacing=0.4,
              title=LEGEND_TITLE, title_fontsize=11)


def resize_dots(ax):
    import math
    fig = ax.get_figure()
    fig.canvas.draw()
    p0 = ax.transData.transform([0, 0])
    p1 = ax.transData.transform([1, 0])
    cell_width_px = abs(p1[0] - p0[0])
    cell_width_pts = cell_width_px * 72.0 / fig.dpi
    new_s = math.pi * (cell_width_pts / 2) ** 2
    for coll in ax.collections:
        sizes = coll.get_sizes()
        if len(sizes) == 1 and abs(sizes[0] - 100) < 1:
            coll.set_sizes([new_s])


def fit_to_figure(fig, gs, pad=0.01, iters=6):
    W, H = fig.get_size_inches()
    box = dict(left=0.08, right=0.97, bottom=0.25, top=0.80)
    gs.update(**box)
    for _ in range(iters):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        box["left"]   += (pad * W - bb.x0) / W
        box["right"]  += ((1 - pad) * W - bb.x1) / W
        box["bottom"] += (pad * H - bb.y0) / H
        box["top"]    += ((1 - pad) * H - bb.y1) / H
        gs.update(**box)


def title(ax, pdb, chain, rows, val, fontsize=None):
    org = structure_organism(pdb, val) or "unknown organism"
    org_tex = r"$\it{" + org.replace(" ", r"\ ") + "}$"
    struct = f"{pdb}" + (f" chain {chain}" if chain else "")
    line2 = f"WT structure: {struct}"
    others = sorted({str(o) for o in rows[ORGANISM_COL]} - {org})
    if others:
        line2 += "   |   mutations also from: " + ", ".join(others)
    ax.set_title(f"{org_tex}\n{line2}", fontsize=fontsize or TITLE_SIZE, pad=TITLE_PAD)


def draw_one(name, dms_path, val, out_name=None):
    pdb = name[:4].upper()
    chain = name.split("_", 1)[1] if "_" in name else ""
    if out_name is None:
        out_name = name
    res_order, fi, wt_idx, wt_aas = load_dms(dms_path)
    aa_at = dict(zip(res_order, wt_aas))

    outside, boxes, active_stars, rows, notes, star_species = marks_for(pdb, aa_at, val)
    own_org = structure_organism(pdb, val)
    print(f"\n[{name}] {len(res_order)} residues ({res_order[0]}–{res_order[-1]})")
    for n in notes:
        print("   ", n)
    print(f"    boxes: {[b[0] for b in boxes.values()]}  active-site stars: {active_stars}  "
          f"other stars: {outside}")

    common = dict(
        title=name, cmap=CMAP_FI, norm=FI_NORM,
        active_site_res=list(boxes),
        active_site_label_names={r: b[0] for r, b in boxes.items()},
        active_site_colors={r: b[1] for r, b in boxes.items()},
        active_site_mutant_aa=active_stars,
        validated_res=outside,
        show_title=False, color_yticks_by_property=False,
    )
    marked = set(boxes) | {r for r, _ in outside}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kind, kw, xt in (
        ("heatmap",      dict(tick_step=1,  crop_ranges=make_crop_ranges(marked, res_order) or None),
         XTICK_SIZE_CROPPED),
        ("heatmap_full", dict(tick_step=10, crop_ranges=None), XTICK_SIZE_FULL),
    ):
        size = (11.5, 6) if kind == "heatmap" else (max(11.5, len(res_order) * 0.12), 6)
        fig = plt.figure(figsize=size)
        fig.patch.set_facecolor("white")
        gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[20, 0.5], wspace=0.02)
        ax, ax_cb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        im = _draw_heatmap(ax, fi, wt_idx, np.array(res_order), wt_aas, **kw, **common)
        restyle(ax, xt, boxes)
        if kw["crop_ranges"]:
            drawn_res = _build_crop_arrays(fi, wt_idx, np.array(res_order), wt_aas,
                                           kw["crop_ranges"])[2]
        else:
            drawn_res = np.array(res_order)
        color_stars(ax, drawn_res, star_species, own_org,
                    has_active_muts=bool(active_stars),
                    own_note=NON_AMBLER_WT.get(pdb))
        resize_dots(ax)
        if kind == "heatmap" and XTICK_EVERY_OTHER:
            thin_xticks(ax, drawn_res,
                        primary_res=set(boxes) | {res_order[0], res_order[-1]},
                        secondary_res={r for r, _ in outside})
        ax.set_xlabel(f"{pdb}" + (f", chain {chain}" if chain else "") + " residues",
                      fontsize=14, fontweight="bold")
        if SHOW_TITLE:
            title(ax, pdb, chain, rows, val)
        out_stem = out_name + f"_burial1_{kind}"
        ax_cb.axis("off")
        cb = fig.colorbar(im, ax=ax_cb, fraction=0.9, pad=0.05, aspect=20)
        cb.set_label("Frustration Index", size=CBAR_LABEL_SIZE, fontweight="bold")
        cb.ax.tick_params(labelsize=CBAR_TICK_SIZE)
        cb.ax.invert_yaxis()
        for ext in ("png", "svg", "pdf"):
            out = OUT_DIR / f"{out_stem}.{ext}"
            fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"    saved {OUT_DIR / out_stem}.png/.svg/.pdf")
        plt.close(fig)
    return pdb


def draw_combined(species_runs, val):
    """All species in one figure: A = Bacillus (full-width top row), B–E as 2×2."""
    explicit_order = [
        "Bacillus licheniformis",
        "Escherichia coli",
        "Klebsiella pneumoniae",
        "Staphylococcus aureus",
        "Enterobacter cloacae",
    ]
    panels = [(org, species_runs[org]) for org in explicit_order if org in species_runs]
    seen = {org for org, _ in panels}
    panels += [(org, info) for org, info in sorted(species_runs.items()) if org not in seen]

    fig = plt.figure(figsize=(18, 18))
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(3, 2, figure=fig,
                              hspace=1.20, wspace=0.08,
                              height_ratios=[1, 1, 1])

    heatmap_axes = []
    last_im = None

    for idx, (org, (name, path, _)) in enumerate(panels):
        panel_lbl = "ABCDE"[idx] + "."
        pdb = name[:4].upper()
        chain = name.split("_", 1)[1] if "_" in name else ""

        res_order, fi, wt_idx, wt_aas = load_dms(path)
        aa_at = dict(zip(res_order, wt_aas))
        outside, boxes, active_stars, rows, notes, star_species = marks_for(pdb, aa_at, val)
        own_org = structure_organism(pdb, val)
        marked = set(boxes) | {pos for pos, _ in outside}
        crop_ranges = make_crop_ranges(marked, res_order) or None

        if idx == 0:
            spec = outer[0, :]
        else:
            grow, gcol = (idx - 1) // 2 + 1, (idx - 1) % 2
            spec = outer[grow, gcol]

        ax = fig.add_subplot(spec)
        heatmap_axes.append(ax)

        common = dict(
            title=name, cmap=CMAP_FI, norm=FI_NORM,
            active_site_res=list(boxes),
            active_site_label_names={pos: b[0] for pos, b in boxes.items()},
            active_site_colors={pos: b[1] for pos, b in boxes.items()},
            active_site_mutant_aa=active_stars,
            validated_res=outside,
            show_title=False, color_yticks_by_property=False,
            tick_step=1, crop_ranges=crop_ranges,
        )
        last_im = _draw_heatmap(ax, fi, wt_idx, np.array(res_order), wt_aas, **common)
        restyle(ax, XTICK_SIZE_CROPPED, boxes)

        drawn_res = (
            _build_crop_arrays(fi, wt_idx, np.array(res_order), wt_aas, crop_ranges)[2]
            if crop_ranges else np.array(res_order)
        )

        color_stars(ax, drawn_res, star_species, own_org,
                    has_active_muts=bool(active_stars),
                    own_note=NON_AMBLER_WT.get(pdb))
        resize_dots(ax)

        if XTICK_EVERY_OTHER:
            thin_xticks(ax, drawn_res,
                        primary_res=set(boxes) | {res_order[0], res_order[-1]},
                        secondary_res={pos for pos, _ in outside},
                        spacing=2)

        ax.set_xlabel(
            f"{pdb}" + (f", chain {chain}" if chain else "") + " residues",
            fontsize=14, fontweight="bold")
        if SHOW_TITLE:
            title(ax, pdb, chain, rows, val, fontsize=17)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_bbox = ax.get_window_extent(renderer=renderer)
        if SHOW_TITLE and ax.get_title():
            ttl_bbox = ax.title.get_window_extent(renderer=renderer)
            lbl_y = (ttl_bbox.y1 - ax_bbox.y0) / ax_bbox.height
            lbl_va = "top"
        else:
            lbl_y = 1.04
            lbl_va = "bottom"
        ax.text(0.0, lbl_y, panel_lbl, transform=ax.transAxes,
                fontsize=26, fontweight="bold", va=lbl_va, ha="left")

    cb = fig.colorbar(last_im, ax=heatmap_axes, fraction=0.012, pad=0.01,
                      shrink=0.8, aspect=30)
    cb.set_label("Frustration Index", size=CBAR_LABEL_SIZE, fontweight="bold")
    cb.ax.tick_params(labelsize=CBAR_TICK_SIZE)
    cb.ax.invert_yaxis()

    out_stem = "all_species_heatmaps_burial1"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT_DIR / f"{out_stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"\nSaved combined: {OUT_DIR / out_stem}.png/.svg/.pdf")
    plt.close(fig)


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dms-dir", type=Path, default=DMS_DIR,
                    help=f"burial-min-sep=1 WT DMFS tree (default: {DMS_DIR})")
    ap.add_argument("--validated-csv", type=Path, default=VALIDATED_MUTATIONS_FILE,
                    help=f"validated-mutation table (default: {VALIDATED_MUTATIONS_FILE})")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help=f"where to write the figures (default: {OUT_DIR})")
    return ap.parse_args()


def main():
    global DMS_DIR, MAIN_DMS_FILE, VALIDATED_MUTATIONS_FILE, OUT_DIR
    args = _parse_args()
    DMS_DIR = args.dms_dir
    MAIN_DMS_FILE = (DMS_DIR / "4blm_A.done" / "FrustrationData"
                     / "4blm_A.pdb_singleresidue_mutations")
    VALIDATED_MUTATIONS_FILE = args.validated_csv
    OUT_DIR = args.out_dir

    val = pd.read_csv(VALIDATED_MUTATIONS_FILE)
    val = val[~val["mutation"].isin(EXCLUDE_MUTATIONS)]
    runs = sorted(DMS_DIR.glob("*.done/FrustrationData/*.pdb_singleresidue_mutations"))
    names = [p.parents[1].name[:-len(".done")] for p in runs]
    if not any(n[:4].upper() == MAIN_PDB for n in names):
        if MAIN_DMS_FILE.exists():
            runs.insert(0, MAIN_DMS_FILE)
            names.insert(0, MAIN_DMS_FILE.parents[1].name[:-len(".done")])
        else:
            print(f"Warning: main DMS file not found: {MAIN_DMS_FILE}")

    species_runs = {}
    for name, path in zip(names, runs):
        pdb = name[:4].upper()
        org = structure_organism(pdb, val)
        if org is None:
            continue
        n_own = len(val[val["wt_pdb"].str.upper() == pdb])
        prev = species_runs.get(org)
        if prev is None or n_own > prev[2]:
            species_runs[org] = (name, path, n_own)

    shown_orgs = set()
    for org, (name, path, _) in sorted(species_runs.items()):
        org_slug = org.replace(" ", "_")
        print(f"\n=== {org} → {name} ===")
        try:
            draw_one(name, path, val, out_name=org_slug)
        except FileNotFoundError as e:
            print(f"  DMS file not found: {path} — skipped; {e}")
            continue
        shown_orgs.add(org)

    missing = val[~val[ORGANISM_COL].isin(shown_orgs)]
    if len(missing):
        print("\nValidated mutations from organisms with no DMS run here (not plotted):")
        print(missing[["mutation", "wt_pdb", "wt_organism", ORGANISM_COL]].to_string(index=False))

    print("\n=== Combined figure ===")
    draw_combined(species_runs, val)


if __name__ == "__main__":
    main()
