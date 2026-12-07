"""Figures (biotite + matplotlib) built from in-memory results."""
import biotite.sequence as seq
import biotite.sequence.graphics as seq_graphics
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATE_COLORS = {"MAX": "#8B0000", "MIN": "#006400", "NEU": "#BEBEBE"}
MSFA_COLORS = {"MIN": "green", "NEU": "gray", "MAX": "red", "N/A": "white"}


def _save(fig, path, **kwargs):
    fig.savefig(path, **kwargs)
    plt.close(fig)


def _profile(counts):
    """Biotite SequenceProfile from per-column ASCII counts ``[L, 128]``."""
    alphabet = seq.ProteinSequence().get_alphabet()
    symbols = np.zeros((counts.shape[0], len(alphabet)), dtype=int)
    for code in range(128):
        if chr(code) in alphabet:
            symbols[:, alphabet.encode(chr(code))] = counts[:, code]
    return seq.SequenceProfile(symbols, counts.sum(1).astype(int) - symbols.sum(1), alphabet)


def plot_frustration_logo(ic: pd.DataFrame, column_counts, path):
    """Sequence logo above stacked per-position frustration IC (``Generator.R``)."""
    n = len(ic)
    positions = np.arange(1, n + 1)
    fig, (ax_logo, ax_bar) = plt.subplots(
        2, 1, figsize=(max(n * 0.2, 6), 4.8), dpi=100, sharex=True, gridspec_kw={"height_ratios": [0.75, 1]})
    seq_graphics.plot_sequence_logo(ax_logo, _profile(np.asarray(column_counts)), scheme="clustalx")
    ax_logo.set_xlim(0.5, n + 0.5)

    bottom = np.zeros(n)
    for label, column, state in (("Maximum", "ICMax", "MAX"), ("Minimum", "ICMin", "MIN"), ("Neutral", "ICNeu", "NEU")):
        heights = ic[column].fillna(0).to_numpy()
        ax_bar.bar(positions, heights, bottom=bottom, color=STATE_COLORS[state], edgecolor="black",
                   linewidth=0.5, width=1.0, label=label)
        bottom += heights
    ax_bar.set_xticks([1] + list(range(5, n + 1, 5)))
    ax_bar.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    for ax in (ax_logo, ax_bar):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def plot_msfa(ids, state, aa_names, path):
    """Multiple sequence frustration alignment: a tile per residue colored by state (``MSFA.R``).

    ``state`` is ``[P, L]`` with 0 MIN, 1 NEU, 2 MAX, 3 gap; ``aa_names`` is ``[P, L]``.
    """
    n_rows, n_cols = state.shape
    names = ("MIN", "NEU", "MAX", "N/A")
    image = np.array([matplotlib.colors.to_rgb(MSFA_COLORS[name]) for name in names])[np.asarray(state)]

    # sizes follow the original R script
    rows, cells = n_rows, n_rows * n_cols
    if rows < 20:
        cells, rows = cells * rows, 20
    fig, ax = plt.subplots(figsize=(min(max(cells * 0.0025, 4), 200), min(max(rows * 0.08, 2), 200)))
    ax.imshow(image, aspect="auto", interpolation="nearest")
    if n_rows * n_cols <= 100_000:
        for i in range(n_rows):
            for j in range(n_cols):
                if aa_names[i, j] != "-":
                    ax.text(j, i, aa_names[i, j], ha="center", va="center", fontsize=max(rows * 0.03, 2))
    step = max(n_cols // 20, 1)
    ax.set_xticks(range(0, n_cols, step))
    ax.set_xticklabels(range(1, n_cols + 1, step))
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(ids, fontsize=max(rows * 0.1, 2))
    ax.tick_params(length=0, labelsize=max(rows * 0.1, 2))
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [matplotlib.patches.Patch(color=MSFA_COLORS[s], label=s) for s in ("MAX", "MIN", "NEU")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=5)
    _save(fig, path, dpi=300, bbox_inches="tight", facecolor="white")


def _gaussian_density(values, bandwidth=0.07, points=512):
    values = np.asarray(values, dtype=float)
    grid = np.linspace(values.min() - 3 * bandwidth, values.max() + 3 * bandwidth, points)
    kernel = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bandwidth) ** 2)
    return grid, kernel.sum(axis=1) / (len(values) * bandwidth * np.sqrt(2 * np.pi))


def plot_contact_ic(ic: pd.DataFrame, length: int, label: str, prefix):
    """Histogram, density and contact-map figures; ``prefix`` is ``<dir>/<name>`` (``IC_conts_*.r``)."""
    colors = {"MAX": "red", "MIN": "green", "NEU": "grey"}
    states = {s: ic[ic["FstConserved"] == s] for s in colors}
    weighted = {s: (f["ICtotal"] * f["FreqConts"]).to_numpy() for s, f in states.items()}

    fig, ax = plt.subplots(figsize=(6, 4))
    for s in ("NEU", "MIN", "MAX"):
        if len(weighted[s]):
            ax.hist(weighted[s], bins=20, density=True, histtype="bar" if s == "NEU" else "step", color=colors[s])
    ax.set_xlabel("IC of %s Frustration" % label)
    _save(fig, "%s_hist.png" % prefix)

    fig, ax = plt.subplots(figsize=(6, 4))
    for s in ("MAX", "NEU", "MIN"):
        if len(weighted[s]):
            ax.plot(*_gaussian_density(weighted[s]), color=colors[s])
    ax.set_xlabel("FIC")
    _save(fig, "%s_density.png" % prefix)

    # contact map: gray ramp by contact frequency, conserved states on top
    levels = pd.cut(ic["FreqConts"], bins=10, labels=False)
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("gb", ["grey", "black"])(np.linspace(0, 1, 10))
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.scatter(ic["Res2"], ic["Res1"], c=ramp[levels.fillna(0).astype(int)], marker="s", s=12)
    for s in ("NEU", "MIN", "MAX"):
        ax.scatter(states[s]["Res1"], states[s]["Res2"], c=colors[s], marker="s", s=12)
    ax.plot([1, length], [1, length], "k--", linewidth=1)
    ax.set_xlim(1, length)
    ax.set_ylim(1, length)
    ax.set_xlabel("Res i", fontsize=16)
    ax.set_ylabel("Res j", fontsize=16)
    edges = np.linspace(ic["FreqConts"].min(), ic["FreqConts"].max(), 11)
    ax.legend(handles=[matplotlib.patches.Patch(color=ramp[i], label="[%.2f - %.2f]" % (edges[i], edges[i + 1]))
                       for i in range(10)], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _save(fig, "%s_map.png" % prefix, bbox_inches="tight", facecolor="white")
