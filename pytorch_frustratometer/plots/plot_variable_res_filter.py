"""Plot all residues against the dynamic-frustration selection thresholds.

Uses the project's LOWESS implementation rather than R's loess. Filter arguments
must match clustering; clusters.tsv alone cannot reconstruct this diagnostic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from adjustText import adjust_text

from pytorch_frustratometer.analysis.dynamic_clusters import (
    _find_frustration_files, _load_frame, _load_trajectory_shards, _lowess_torch,
)


def load_results(results: Path, order_list: Path | None) -> pd.DataFrame:
    """Load a residue-by-frame matrix using clustering's input ordering contract."""
    if (results / "trajectory.json").is_file():
        if order_list is not None:
            raise ValueError("Trajectory order comes from frames.tsv; omit --order-list")
        return _load_trajectory_shards(results, "singleresidue")
    order = order_list.read_text().splitlines() if order_list is not None else None
    paths = _find_frustration_files(results, order, "singleresidue")
    frames = [_load_frame(path) for path in paths]
    first = frames[0]
    for frame in frames:
        if not frame.index.is_unique or set(frame.index) != set(first.index):
            raise ValueError("Inconsistent residue identities across frames")
        left = first.attrs.get("residue_identities")
        right = frame.attrs.get("residue_identities")
        if (left is None) != (right is None) or (
            left is not None and not left.sort_index().equals(right.sort_index())
        ):
            raise ValueError("Inconsistent residue identities across frames")
    matrix = pd.DataFrame([frame.reindex(first.index).values for frame in frames],
                          columns=first.index).T
    matrix.attrs.update(first.attrs)
    return matrix


def filter_statistics(matrix: pd.DataFrame, span: float = 0.05,
                      quantile: float = 0.7, mean_threshold: float = 0.15
                      ) -> tuple[pd.DataFrame, float]:
    """Calculate smoothed statistics with strict range and inclusive mean filters."""
    if not np.isfinite([span, quantile, mean_threshold]).all() or not (
        0 < span <= 1 and 0 <= quantile <= 1 and mean_threshold >= 0
    ):
        raise ValueError("Require 0 < span <= 1, 0 <= quantile <= 1 and mean threshold >= 0")
    values = matrix.to_numpy(dtype=float)
    if values.shape[0] == 0 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Require finite residue data and at least two frames")
    indices = torch.tensor(matrix.columns.to_numpy(dtype=float))
    fitted = _lowess_torch(torch.tensor(values, dtype=torch.float32), frac=span,
                           frame_indices=indices)
    means = fitted.mean(dim=1)
    ranges = fitted.max(dim=1).values - fitted.min(dim=1).values
    threshold = torch.quantile(ranges, quantile)
    stats = pd.DataFrame({"Mean": means.numpy(), "FrstRange": ranges.numpy(),
                          "Variable": ((ranges > threshold) &
                                       (means.abs() >= mean_threshold)).numpy()}, index=matrix.index)
    stats.attrs.update(matrix.attrs)
    return stats, float(threshold)


def plot_filter(stats: pd.DataFrame, range_threshold: float, mean_threshold: float):
    """Build the R-style scatter diagnostic with locally adjusted residue labels."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for selected, color, label in ((True, "red", "Variable"), (False, "0.35", "Non variable")):
        subset = stats.loc[stats["Variable"] == selected]
        ax.scatter(subset["Mean"], subset["FrstRange"], color=color, s=30, label=label)
    ax.axhline(range_threshold, color="red", linestyle="--")
    for threshold in (-mean_threshold, mean_threshold):
        ax.axvline(threshold, color="red", linestyle="--")
    identities = stats.attrs.get("residue_identities")
    annotations = []
    for label, row in stats.loc[stats["Variable"]].iterrows():
        text = str(label)
        if identities is not None:
            identity = identities.loc[label]
            from pytorch_frustratometer.data.shard_formats import amino_acid_letters
            aa = amino_acid_letters([identity.AA])[0]
            insertion = str(identity.InsCode).strip()
            text = f"{aa} {identity.ChainRes}:{identity.Res}{'' if insertion == '.' else insertion}"
        else:
            from pytorch_frustratometer.structure.residue_constants import restype_3to1
            aa, number = text.rsplit("_", 1)
            text = f"{restype_3to1[aa]}_{number}"
        annotations.append(ax.text(row.Mean, row.FrstRange, text, fontsize=8))
    ax.set(xlabel="Mean frustration", ylabel="Frustration dynamic range")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="State")
    fig.tight_layout()
    if annotations:
        selected = stats.loc[stats["Variable"]]
        adjust_text(
            annotations, x=stats["Mean"].to_numpy(), y=stats["FrstRange"].to_numpy(),
            target_x=selected["Mean"].to_numpy(), target_y=selected["FrstRange"].to_numpy(),
            ax=ax, force_pull=(0.05, 0.05), max_move=(5, 5),
            ensure_inside_axes=True, prevent_crossings=True, iter_lim=200,
            min_arrow_len=8, arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.5},
        )
    return fig, ax


def plot_variable_res_filter(result: dict):
    """Plot cached clustering statistics without rereading or fitting data."""
    ranges = result["frst_range"].detach().cpu()
    means = result["means"].detach().cpu()
    threshold = float(torch.quantile(ranges, result["min_frst_range"]))
    stats = pd.DataFrame({"Mean": means.numpy(), "FrstRange": ranges.numpy(),
                          "Variable": ((ranges > threshold) &
                                       (means.abs() >= result["filt_mean"])).numpy()},
                         index=result["frustra_data"].index)
    stats.attrs.update(result["frustra_data"].attrs)
    return plot_filter(stats, threshold, result["filt_mean"])[0]


def main() -> None:
    """Write the filter diagnostic without running PCA or community detection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--order-list", type=Path)
    parser.add_argument("--loess-span", type=float, default=0.05)
    parser.add_argument("--min-frst-range", type=float, default=0.7)
    parser.add_argument("--filt-mean", type=float, default=0.15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results_dir / "DynamicClusters" / "Filters_plot.png"
    if output.suffix.lower() not in (".png", ".pdf", ".svg"):
        parser.error("--output must end in .png, .pdf or .svg")
    stats, threshold = filter_statistics(load_results(args.results_dir, args.order_list),
                                         args.loess_span, args.min_frst_range, args.filt_mean)
    fig, _ = plot_filter(stats, threshold, args.filt_mean)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
