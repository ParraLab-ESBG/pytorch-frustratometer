"""Aggregate view of per-contact mutation frustration across *all* residues.

FrustratometeR's ``plot_mutate_res`` (panel C of the paper figure) shows one mutated residue
against each of its contacts.  This module stacks that analysis over every residue:

* top: for each position i, the % of (contact j, substitution at i) pairs that are
  highly frustrated / neutral / minimally frustrated -- the mutation analogue of the
  5 Å density proportions plot;
* bottom: heatmap of the mean frustration index over contacts for each position i (x) and
  substituted amino acid (y).

Data come from a ``.done`` directory: ``<stem>.<ext>_mutational_mutations`` (written by
``run --DMFS``) supplies the mutant pair energies and ``<stem>.<ext>_mutational`` supplies the
per-contact decoy mean / SD, so  FI = (DecoyEnergy - MutantEnergy) / SDEnergy.
Only substitutions at one position of the contact are used (the partner stays native),
which is exactly what ``plot_mutate_res`` shows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
EXTS = ("pdb", "cif", "bcif", "mmtf")

_AA_3LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def _violin_halfwidth(parts, y_vals, position=0.0, frac=0.70, cap=0.18):
    """Half-width available for letter placement inside a drawn violin, per y value.

    Reads the body's own polygon so the result tracks whatever matplotlib actually
    rendered. Returns ``cap``-limited offsets: letters in the fat middle spread out,
    letters at the thin extremes stay near the centre line instead of floating outside.
    """
    try:
        verts = parts["bodies"][0].get_paths()[0].vertices
    except (KeyError, IndexError, AttributeError):
        return np.full(len(y_vals), cap, dtype=float)
    right = verts[verts[:, 0] >= position]
    if len(right) < 2:
        return np.full(len(y_vals), cap, dtype=float)
    right = right[np.argsort(right[:, 1])]
    halfw = np.interp(y_vals, right[:, 1], right[:, 0] - position)
    return np.minimum(np.abs(halfw) * frac, cap)


def _find(data_dir: Path, stem: str, suffix: str):
    return next((data_dir / f"{stem}.{e}_{suffix}" for e in EXTS
                 if (data_dir / f"{stem}.{e}_{suffix}").exists()), None)


_AA_PAIR_COLS = ("AA1_native", "AA2_native", "AA1_mutant", "AA2_mutant")


def _as_frame(obj, **read_kw) -> pd.DataFrame:
    """Accept an in-memory table (shards) or a path to a whitespace-delimited text table."""
    if isinstance(obj, pd.DataFrame):
        return obj
    return pd.read_csv(obj, sep=r"\s+", **read_kw)


def _normalize_contact_table(df: pd.DataFrame) -> pd.DataFrame:
    """Reconcile shard-table naming/encoding with the ``.done`` text tables, in memory.

    Shard DMFS tables name the native amino acids ``AA1``/``AA2`` and store every amino
    acid as an integer index into :data:`AA_ORDER`; the text tables use
    ``AA1_native``/``AA2_native`` with one-letter codes. Normalising here means a shard
    can be plotted straight from its DataFrame — no remapped file is written to disk.
    """
    df = df.drop(columns=[c for c in ("entry",) if c in df.columns])
    df = df.rename(columns={c: f"{c}_native" for c in ("AA1", "AA2")
                            if c in df.columns and f"{c}_native" not in df.columns})
    for col in _AA_PAIR_COLS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(
                lambda v: AA_ORDER[int(v)] if pd.notna(v) and 0 <= int(v) < len(AA_ORDER) else "X")
    return df


def load_contact_mutations(mut_file, pair_file) -> pd.DataFrame:
    """Long table: Res, ChainRes, AA_native, AA_mutant, Partner, FrstIndex (one row per contact x substitution).

    ``mut_file`` / ``pair_file`` may each be a path to a ``.done`` text table or an
    already-loaded DataFrame (a shard's ``{mode}_dmfs`` / ``{mode}`` table).

    If the mutations table already contains a FrstIndex column (written by PTF with
    per-contact composition-weighted reference), that value is used directly.
    Otherwise FrstIndex is recomputed from the pair table's DecoyEnergy/SDEnergy.
    """
    mut = _normalize_contact_table(_as_frame(mut_file))

    if "FrstIndex" in mut.columns:
        # Pre-computed per-contact FI — use directly, no pair file needed for FI.
        df = mut.copy()
        df["FrstIndex"] = pd.to_numeric(df["FrstIndex"], errors="coerce")
        df = df.dropna(subset=["FrstIndex"])
    else:
        pair = _normalize_contact_table(_as_frame(pair_file, comment="#"))
        pair = pair.rename(columns={"i": "Res1", "j": "Res2"})
        key  = ["Res1", "Res2"]
        df   = mut.merge(pair[key + ["DecoyEnergy", "SDEnergy"]], on=key, how="inner")
        df   = df[df["SDEnergy"] > 0]
        df["FrstIndex"] = (df["DecoyEnergy"] - df["MutantEnergy"]) / df["SDEnergy"]

    # mutate residue 1, partner (2) stays native
    a = df[df["AA2_mutant"] == df["AA2_native"]].copy()
    a = a.rename(columns={"Res1": "Res", "ChainRes1": "ChainRes", "AA1_native": "AA_native",
                          "AA1_mutant": "AA_mutant", "Res2": "Partner",
                          "AA2_native": "AA_partner", "ChainRes2": "ChainRes_partner"})
    # mutate residue 2, partner (1) stays native
    b = df[df["AA1_mutant"] == df["AA1_native"]].copy()
    b = b.rename(columns={"Res2": "Res", "ChainRes2": "ChainRes", "AA2_native": "AA_native",
                          "AA2_mutant": "AA_mutant", "Res1": "Partner",
                          "AA1_native": "AA_partner", "ChainRes1": "ChainRes_partner"})
    cols = ["Res", "ChainRes", "AA_native", "AA_mutant", "Partner", "AA_partner",
            "ChainRes_partner", "FrstIndex"]
    return (pd.concat([a[cols], b[cols]], ignore_index=True)
              .drop_duplicates(subset=["Res", "Partner", "AA_mutant"])
              .reset_index(drop=True))


def summarize(df: pd.DataFrame, lo: float, hi: float):
    """Per-position class percentages and the position x amino-acid mean-FI matrix."""
    cls = np.where(df["FrstIndex"] <= lo, "highly", np.where(df["FrstIndex"] >= hi, "minimally", "neutral"))
    d = df.assign(cls=cls)
    counts = d.groupby(["Res", "cls"]).size().unstack(fill_value=0)
    for c in ("highly", "neutral", "minimally"):
        if c not in counts:
            counts[c] = 0
    pct = counts[["highly", "neutral", "minimally"]].div(counts.sum(axis=1), axis=0) * 100
    pct["n_contacts"] = d.groupby("Res")["Partner"].nunique()
    pct["AA_native"] = d.groupby("Res")["AA_native"].first()
    mean_fi = (d.pivot_table(index="Res", columns="AA_mutant", values="FrstIndex", aggfunc="mean")
               .reindex(columns=list(AA_ORDER)))
    return pct, mean_fi.reindex(pct.index)


def plot_mutate_res(
    stem: str,
    res_num: int,
    mut_file,
    pair_file,
    out_dir: Path,
    *,
    mode: str = "configurational",
    savefig=None,
) -> "matplotlib.axes.Axes":
    """Exact recreation of FrustratometeR's plot_mutate_res scatter plot.

    For a given residue, shows the pairwise frustration index of every amino acid
    substitution at that position against each of its contact partners.
    x = contact partner (THREE NUM CHAIN), y = FI, color = frustration class,
    blue = native AA at the mutated position. Matches FrustratometeR output exactly.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from .common import CLASS_COLORS, LO_PAIR, HI_PAIR

    COLOR_HIGH = CLASS_COLORS[0]
    COLOR_NEU  = CLASS_COLORS[1]
    COLOR_MIN  = CLASS_COLORS[2]
    COLOR_NAT  = [0.12, 0.47, 0.71]  # blue

    df = load_contact_mutations(mut_file, pair_file)
    sub = df[df["Res"] == res_num].copy()
    if sub.empty:
        raise ValueError(f"no pairwise mutations found for residue {res_num}")

    native_aa = sub["AA_native"].iloc[0]
    native_label = f"{_AA_3LETTER.get(native_aa, native_aa)}_{res_num}"

    partners = sorted(sub["Partner"].unique())

    # Build x-axis labels: "THREE NUM CHAIN" matching FrustratometeR
    partner_labels = []
    for p in partners:
        rows = sub[sub["Partner"] == p]
        aa_p = rows["AA_partner"].iloc[0]
        p_chain = rows["ChainRes_partner"].iloc[0]
        three = _AA_3LETTER.get(aa_p, aa_p)
        partner_labels.append(f"{three} {p} {p_chain}")

    FS = 13

    fig, ax = plt.subplots(figsize=(max(10, len(partners) * 0.8 + 2), 9))

    fi_min, fi_max = sub["FrstIndex"].min(), sub["FrstIndex"].max()
    y_min, y_max = min(-4, fi_min - 0.25), max(4, fi_max + 0.25)

    # Threshold background shading
    ax.axhspan(y_min, LO_PAIR, alpha=0.08, color=COLOR_HIGH, zorder=0)
    ax.axhspan(HI_PAIR, y_max, alpha=0.08, color=COLOR_MIN, zorder=0)
    ax.axhline(LO_PAIR, color=COLOR_HIGH, lw=1.4, ls="--", zorder=3)
    ax.axhline(HI_PAIR, color=COLOR_MIN,  lw=1.4, ls="--", zorder=3)

    for xi, p in enumerate(partners):
        psub = sub[sub["Partner"] == p].dropna(subset=["FrstIndex"])
        if psub.empty:
            continue
        fi_vals  = psub["FrstIndex"].to_numpy()
        aa_vals  = psub["AA_mutant"].to_numpy()

        # violin background
        parts = ax.violinplot(fi_vals, positions=[xi], widths=0.72,
                              showextrema=False, showmedians=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#d0d0d0")
            pc.set_edgecolor("#888888")
            pc.set_alpha(0.55)
            pc.set_zorder(2)
        ax.hlines(np.median(fi_vals), xi - 0.28, xi + 0.28,
                  color="black", lw=2.0, zorder=5)

        # rank-based x placement: sorts letters by FI so no two share the same x,
        # preventing overlaps even when multiple AAs cluster at similar FI values.
        # The spread is scaled by the violin's own half-width at each FI, so the
        # extreme values stay inside the body instead of floating beside the tip.
        n_pts = len(fi_vals)
        # rank  = np.argsort(np.argsort(fi_vals))
        # jitter = np.linspace(-1.0, 1.0, n_pts)[rank] * _violin_halfwidth(parts, fi_vals, xi)

       # Deterministic horizontal separation of nearby FI values
        # jitter = np.zeros(n_pts)

        # # Sort points by FI
        # sorted_idx = np.argsort(fi_vals)
        # sorted_fi = fi_vals[sorted_idx]

        # # Group points whose FI values are within 0.20 of each other
        # groups = []
        # current = [sorted_idx[0]]
        # group_min = sorted_fi[0]

        # for i in range(1, n_pts):
        #     idx = sorted_idx[i]

        #     if sorted_fi[i] - group_min <= 0.20:
        #         current.append(idx)
        #     else:
        #         groups.append(current)
        #         current = [idx]
        #         group_min = sorted_fi[i]

        # groups.append(current)

        # # Spread each group horizontally across the violin
        # for group in groups:
        #     n = len(group)

        #     if n > 1:
        #         jitter[group] = np.linspace(-0.30, 0.30, n)

        # Collision-based horizontal jitter (beeswarm-style)
        jitter = np.zeros(n_pts)

        # Minimum vertical separation between labels (FI units)
        min_dy = 0.16

        # Horizontal spacing between label columns
        dx = 0.11

        # Sort by FI
        sorted_idx = np.argsort(fi_vals)

        # Track occupied FI positions in each horizontal column
        occupied = {}

        # Column order: center, right, left, further right, further left...
        columns = [0, 1, -1, 2, -2, 3, -3, 4, -4]

        for idx in sorted_idx:
            fi = fi_vals[idx]

            # Find the first column without a nearby label
            for col in columns:
                previous = occupied.get(col, [])

                if all(abs(fi - prev_fi) >= min_dy for prev_fi in previous):
                    jitter[idx] = col * dx
                    occupied.setdefault(col, []).append(fi)
                    break

        # draw non-native first so native renders on top
        order = np.argsort(aa_vals == native_aa)
        for aa, fi, jit in zip(aa_vals[order], fi_vals[order], jitter[order]):
            if aa == native_aa:
                color, fs, zorder = COLOR_NAT, FS, 10
            elif fi <= LO_PAIR:
                color, fs, zorder = COLOR_HIGH, FS - 3, 5
            elif fi >= HI_PAIR:
                color, fs, zorder = COLOR_MIN, FS - 3, 5
            else:
                color, fs, zorder = COLOR_NEU, FS - 3, 4
            ax.text(xi + jit, fi, aa, ha="center", va="center",
                    fontsize=fs, color=color, fontweight="bold", zorder=zorder)

    ax.set_xticks(range(len(partners)))
    ax.set_xticklabels(partner_labels, rotation=90, fontsize=FS, fontweight="bold")
    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="y", labelsize=FS)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.set_xlim(-0.6, len(partners) - 0.4)
    ax.set_xlabel("Contact residue", fontsize=FS + 1, labelpad=8, fontweight="bold")
    ax.set_ylabel("Frustration Index", fontsize=FS + 1, labelpad=8, fontweight="bold")
    # Title sits above the legend strip, so it needs enough pad to clear it.
    ax.set_title(f"Contact Frustration {mode} of residue {native_label}",
                 fontsize=FS + 2, pad=26, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)

    # Legend goes outside the data area (one row between plot and title) so it can never
    # occlude a violin — an inside placement collided with the right-most group.
    ax.legend(handles=[
        mpatches.Patch(color=COLOR_MIN,  alpha=0.85, label=f"Minimally (FI ≥ {HI_PAIR})"),
        mpatches.Patch(color=COLOR_NEU,  alpha=0.5,  label="Neutral"),
        mpatches.Patch(color=COLOR_HIGH, alpha=0.85, label=f"Highly (FI ≤ {LO_PAIR})"),
        mpatches.Patch(color=COLOR_NAT,  alpha=0.85, label="Native"),
    ], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=FS - 1,
       frameon=False, handlelength=1.1, handletextpad=0.5, columnspacing=1.6,
       borderaxespad=0.0)

    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{native_aa}{res_num}"
    if savefig is None:
        from .mutations import _savefig as savefig
    outfile =  out_dir / f"{stem}_mutate_res_{tag}_{mode}.png"
    savefig(fig, outfile)
    print(f"Figure saved to {outfile}")
    return ax


def plot_contact_mutation_summary(stem, mut_file, pair_file, out_dir: Path, *, savefig=None):
    """Draw the aggregate figure and write ``<stem>_contact_mutations.tsv``. Returns the percentage table."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from .common import CLASS_COLORS, CMAP_FI, NORM_FI, LO_PAIR, HI_PAIR

    df = load_contact_mutations(mut_file, pair_file)
    if df.empty:
        raise ValueError("no single-position contact mutations found")
    pct, mean_fi = summarize(df, LO_PAIR, HI_PAIR)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pct.to_csv(out_dir / f"{stem}_contact_mutations.tsv", sep="\t")

    n = len(pct)
    # The colorbar gets its own gridspec cell. Letting sns.heatmap carve it out of ax2
    # instead makes the heatmap ~20% narrower than the bar panel, so a position in the
    # top panel no longer lines up with its column underneath.
    fig = plt.figure(figsize=(min(30, max(10, n * 0.12 + 2)), 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.4], width_ratios=[60, 1],
                          hspace=0.06, wspace=0.015)
    ax1 = fig.add_subplot(gs[0, 0])
    # Bars use the heatmap's cell convention (centre of cell i at i+0.5) so the two
    # panels share one x axis exactly.
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    cax = fig.add_subplot(gs[1, 1])

    x = np.arange(n) + 0.5
    bottom = np.zeros(n)
    for key, label in (("highly", "Highly frustrated"), ("neutral", "Neutral"),
                       ("minimally", "Minimally frustrated")):
        ax1.bar(x, pct[key].to_numpy(), bottom=bottom, width=1.0, label=label,
                color=CLASS_COLORS[{"highly": 0, "neutral": 1, "minimally": 2}[key]])
        bottom += pct[key].to_numpy()
    FS = 13   # same type scale as plot_mutate_res
    ax1.set_xlim(0, n)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("% of contact × substitution", fontsize=FS + 1, labelpad=8,
                   fontweight="bold")
    ax1.set_title(f"{stem} — frustration of single-position mutations over all contacts",
                  fontsize=FS + 2, pad=28, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=FS)
    for lab in ax1.get_yticklabels():
        lab.set_fontweight("bold")
    # Legend above the bar panel: the space under it now belongs to the heatmap.
    ax1.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               fontsize=FS - 1, handlelength=1.1, handletextpad=0.5, columnspacing=1.6,
               borderaxespad=0.0)
    # ax1 shares its x axis with ax2, so set_xticks([]) here would be undone when the
    # heatmap sets its own ticks. Hide the labels instead — that is not shared.
    ax1.tick_params(axis="x", labelbottom=False, bottom=False)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["left"].set_linewidth(1.5)
    ax1.spines["bottom"].set_linewidth(1.5)

    sns.heatmap(mean_fi.T, ax=ax2, cmap=CMAP_FI, norm=NORM_FI,
                cbar_ax=cax, cbar_kws={"label": "mean FI over contacts"},
                xticklabels=False, yticklabels=list(AA_ORDER))
    # Thin out the position ticks so they stay legible at the larger font.
    step = max(1, n // 18)
    ticks = np.arange(0, n, step)
    ax2.set_xticks(ticks + 0.5)
    ax2.set_xticklabels([f"{pct['AA_native'].iloc[i]}{pct.index[i]}" for i in ticks],
                        rotation=90, fontsize=FS - 2, fontweight="bold")
    ax2.set_yticklabels(list(AA_ORDER), fontsize=FS - 3, fontweight="bold")
    ax2.set_xlabel("Mutated position", fontsize=FS + 1, labelpad=8, fontweight="bold")
    ax2.set_ylabel("Substituted amino acid", fontsize=FS + 1, labelpad=8,
                   fontweight="bold")
    ax2.tick_params(axis="y", rotation=0)

    cax.set_ylabel("mean FI over contacts", fontsize=FS, labelpad=8, fontweight="bold")
    cax.tick_params(labelsize=FS - 3)
    for lab in cax.get_yticklabels():
        lab.set_fontweight("bold")

    # No tight_layout(): it re-solves the two columns independently and would undo the
    # bar/heatmap width match the gridspec above establishes.
    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.16)
    if savefig is None:
        from .mutations import _savefig as savefig
    savefig(fig, out_dir / f"{stem}_contact_mutations.png")
    return pct
