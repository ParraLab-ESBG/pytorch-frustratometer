"""Plot single-residue or multipanel cluster dynamics in FrustratometeR style.

Accepts trajectory Parquet/HDF5 results or per-frame .done/FrustrationData outputs.
Static frame names are sorted naturally (612_2 before 612_10); --order-list can
specify their exact order. Smoothing uses this project's degree-1 local regression,
not R's loess implementation. The default colour thresholds match the R plot.
Use --residue with --chain for one residue, or --clusters-file for one multipanel
PDF per cluster. Legacy cluster tables require --chain; XTC labels encode it.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pytorch_frustratometer.analysis.dynamic_clusters import _lowess_torch
from pytorch_frustratometer.data.trajectory_shards import committed_groups, resolve_shard_directory


@dataclass(frozen=True)
class Residue:
    """Full author identity with an optional trajectory index for cross-checking."""

    chain: str
    number: int
    insertion: str = ""
    index: int | None = None

    def sort_key(self) -> tuple:
        """Order panels by chain, author number, insertion code and internal index."""
        return self.chain, self.number, self.insertion, -1 if self.index is None else self.index

    def title(self) -> str:
        """Describe the residue without confusing author and internal numbering."""
        return f"Chain {self.chain}, residue {self.number}{self.insertion}"


def read_clusters(path: Path, chain: str | None,
                  cluster_ids: list[int] | None = None) -> dict[int, list[Residue]]:
    """Parse explicit, encoded trajectory, or legacy residue identities."""
    table = pd.read_csv(path, sep="\t", dtype={"ChainRes": str}, keep_default_na=False)
    if table.empty:
        raise ValueError("The cluster table is empty")
    numeric = pd.to_numeric(table["Cluster"], errors="raise")
    if not np.isfinite(numeric).all() or not (numeric == np.floor(numeric)).all():
        raise ValueError("Cluster IDs must be finite integers")
    table["Cluster"] = numeric.astype(int)
    if cluster_ids is not None:
        missing = set(cluster_ids) - set(table["Cluster"])
        if missing:
            raise ValueError(f"Unknown cluster IDs: {sorted(missing)}")
        table = table.loc[table["Cluster"].isin(cluster_ids)]
    identity_columns = {"ChainRes", "InsCode", "ResidueIndex"}
    explicit = bool(identity_columns.intersection(table.columns))
    if explicit and not (identity_columns | {"Res"}).issubset(table.columns):
        raise ValueError("Explicit cluster identities require ChainRes, Res, InsCode and ResidueIndex")
    if explicit and chain is not None:
        raise ValueError("Explicit cluster identities contain chain IDs; omit --chain")
    pattern = r"(?P<chain>[^:]+):(?P<number>-?\d+)(?P<insertion>[^:]*):(?P<index>\d+)"
    encoded = table["AA"].astype(str).str.fullmatch(pattern)
    encoded_labels = bool(encoded.all())
    if not explicit and encoded.any() and not encoded.all():
        raise ValueError("Cluster table mixes legacy and trajectory residue labels")
    if not explicit and encoded_labels and chain is not None:
        raise ValueError("Trajectory cluster labels contain chain IDs; omit --chain")
    if not explicit and not encoded.any() and chain is None:
        raise ValueError("Legacy cluster tables omit chain IDs; specify --chain")
    groups = {}
    seen, indices = set(), set()
    for row in table.itertuples(index=False):
        if explicit:
            number, index = float(row.Res), float(row.ResidueIndex)
            if not np.isfinite(number) or not number.is_integer():
                raise ValueError("Author residue numbers must be finite integers")
            if not np.isfinite(index) or not index.is_integer() or index < 0:
                raise ValueError("ResidueIndex must be a nonnegative finite integer")
            insertion = str(row.InsCode).strip()
            member = Residue(str(row.ChainRes), int(number),
                             "" if insertion == "." else insertion, int(index))
        elif encoded_labels:
            match = re.fullmatch(pattern, str(row.AA))
            member = Residue(match["chain"], int(match["number"]), match["insertion"], int(match["index"]))
        else:
            number = float(row.Res)
            if not np.isfinite(number) or not number.is_integer():
                raise ValueError("Author residue numbers must be finite integers")
            member = Residue(chain, int(number))
        key = (member.chain, member.number, member.insertion)
        if key in seen or (member.index is not None and member.index in indices):
            raise ValueError(f"Duplicate cluster residue identity: {member.title()}")
        seen.add(key)
        if member.index is not None:
            indices.add(member.index)
        groups.setdefault(int(row.Cluster), []).append(member)
    return {cluster: sorted(groups[cluster], key=Residue.sort_key) for cluster in sorted(groups)}


def select_residue(table: pd.DataFrame, chain: str, residue: int, ins_code: str) -> pd.DataFrame:
    """Select a full author identity, treating blank and dot insertion codes equally."""
    insertion = (table["InsCode"].fillna("").astype(str).str.strip().replace(".", "")
                 if "InsCode" in table else pd.Series("", index=table.index))
    return table.loc[(table["ChainRes"] == chain) & (table["Res"] == residue)
                     & (insertion == ins_code)]


def load_shards(results: Path, chain: str, residue: int, ins_code: str) -> pd.DataFrame:
    """Read one residue from published trajectory shards in manifest frame order."""
    frames, values = load_series(results, [Residue(chain, residue, ins_code)])
    return frames.assign(FrstIndex=values[0])


def selected_values(table: pd.DataFrame, members: list[Residue]) -> pd.DataFrame:
    """Match all requested author identities and verify encoded trajectory indices."""
    table = table.copy()
    table["InsCode"] = (table["InsCode"].fillna("").astype(str).str.strip().replace(".", "")
                        if "InsCode" in table else "")
    lookup = pd.DataFrame([
        {"ChainRes": member.chain, "Res": member.number, "InsCode": member.insertion,
         "Member": index, "ExpectedIndex": member.index}
        for index, member in enumerate(members)
    ])
    selected = table.merge(lookup, on=["ChainRes", "Res", "InsCode"], how="inner", validate="many_to_one")
    indexed = selected["ExpectedIndex"].notna()
    if indexed.any():
        if "ResidueIndex" not in selected or not (
            selected.loc[indexed, "ResidueIndex"] == selected.loc[indexed, "ExpectedIndex"]
        ).all():
            raise ValueError("Cluster residue indices do not match the result data")
    return selected[["Frame", "Member", "FrstIndex"]]


def load_series(results: Path, members: list[Residue],
                order_list: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Read every source table once and return a complete residue-by-frame matrix."""
    if not members:
        raise ValueError("No residues were requested")
    if (results / "trajectory.json").is_file():
        if order_list is not None:
            raise ValueError("Trajectory frame order comes from frames.tsv; omit --order-list")
        frames, tables = read_shard_series(results, members)
    else:
        directories = text_frame_directories(results, order_list)
        frames = pd.DataFrame({"Frame": np.arange(1, len(directories) + 1)})
        tables = []
        for frame, directory in enumerate(directories, start=1):
            name = directory.name.removesuffix(".done")
            path = directory / "FrustrationData" / f"{name}.pdb_singleresidue"
            table = pd.read_csv(path, sep=r"\s+", comment="#")
            table["Frame"] = frame
            tables.append(selected_values(table, members))
    if not tables:
        raise ValueError("No single-residue result tables found")
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["Frame", "Member"]).any():
        raise ValueError("Duplicate or ambiguous residue/frame values")
    matrix = table.pivot(index="Member", columns="Frame", values="FrstIndex")
    values = matrix.reindex(index=range(len(members)), columns=frames["Frame"]).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite residue/frame values in the requested results")
    return frames, values


def read_shard_series(results: Path, members: list[Residue]) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Select a union of residues from committed shards, retaining original frame/time metadata."""
    metadata = json.loads((results / "trajectory.json").read_text())
    if metadata["Schema"] != 2:
        raise ValueError("Trajectory plotting requires schema-2 Parquet/HDF5 output")
    manifest = pd.read_csv(results / "frames.tsv", sep="\t")
    frames = manifest.loc[manifest["Status"].isin(["calculated", "completed"]),
                          ["Frame", "Time_ps"]].sort_values("Frame")
    if frames.empty or frames["Frame"].duplicated().any():
        raise ValueError("Expected unique, successfully calculated frames in frames.tsv")
    columns = ["Frame", "ChainRes", "Res", "InsCode", "ResidueIndex", "FrstIndex"]
    tables = []
    for directory, group in committed_groups(resolve_shard_directory(results, metadata), metadata["Signature"]):
        for name in group["Tables"]:
            if not name.startswith(("shard_singleresidue_normal_", "shard_singleresidue_large_")):
                continue
            if group["Format"] == "parquet":
                table = pd.read_parquet(directory / name, columns=columns,
                                        filters=[("ChainRes", "in", sorted({m.chain for m in members})),
                                                 ("Res", "in", sorted({m.number for m in members}))])
            elif group["Format"] == "hdf5":
                table = pd.read_hdf(directory / name, key="singleresidue")[columns]
            else:
                raise ValueError(f"Unsupported shard format: {group['Format']}")
            tables.append(selected_values(table.loc[table["Frame"].isin(frames["Frame"])], members))
    return frames, tables


def natural_key(path: Path) -> list[tuple[int, str | int]]:
    """Sort numeric filename components numerically rather than alphabetically."""
    return [(1, int(part)) if part.isdigit() else (0, part)
            for part in re.split(r"(\d+)", path.name)]


def text_frame_directories(results: Path, order_list: Path | None) -> list[Path]:
    """Resolve explicit ordering or natural numeric ordering for individual structures."""
    if order_list is not None:
        names = [Path(line.strip()).stem for line in order_list.read_text().splitlines() if line.strip()]
        if not names or len(names) != len(set(names)):
            raise ValueError("--order-list must contain nonempty, unique structure names")
        directories = [results / f"{name}.done" for name in names]
    else:
        directories = sorted(results.glob("*.done"), key=natural_key)
    if not directories:
        raise ValueError(f"No per-frame .done directories found in {results}")
    return directories


def load_text_frames(results: Path, chain: str, residue: int, ins_code: str,
                     order_list: Path | None) -> pd.DataFrame:
    """Read exactly one matching residue per structure in explicit or natural order."""
    frames, values = load_series(results, [Residue(chain, residue, ins_code)], order_list)
    return frames.assign(FrstIndex=values[0])


def fit_series(frames: pd.DataFrame, values: np.ndarray, span: float,
               device: str, x_axis: str) -> tuple[np.ndarray, np.ndarray]:
    """Smooth a residue matrix once on the shared frame grid and validate axis values."""
    if not np.isfinite(values).all():
        raise ValueError("The residue has missing or nonfinite frustration values")
    if not 0 < span <= 1 or math.ceil(span * len(frames)) < 4:
        raise ValueError("--loess-span must be in (0, 1] and cover at least four frames")
    if x_axis == "time" and "Time_ps" not in frames:
        raise ValueError("--x-axis time requires trajectory output with simulation timestamps")
    x = frames["Time_ps" if x_axis == "time" else "Frame"].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("The requested x-axis has missing or nonfinite values")
    with torch.inference_mode():
        fitted = _lowess_torch(
            torch.as_tensor(values, dtype=torch.float64, device=device), span,
            frame_indices=torch.as_tensor(frames["Frame"].to_numpy(), dtype=torch.float64, device=device),
        ).cpu().numpy()
    return x, fitted


def validate_plot_style(highly: float, minimally: float, ylim: tuple[float, float]) -> None:
    """Require meaningful finite classification thresholds and plot limits."""
    if not np.isfinite([highly, minimally, *ylim]).all() or highly >= minimally or ylim[0] >= ylim[1]:
        raise ValueError("Thresholds and plot limits must be finite and increasing")


def draw_residue_panel(ax, x: np.ndarray, values: np.ndarray, fitted: np.ndarray,
                       member: Residue, span: float, x_axis: str, highly: float,
                       minimally: float, ylim: tuple[float, float]) -> None:
    """Draw the same class-coloured points and blue fit for single and cluster plots."""
    classes = (
        (values >= minimally, "Minimally frustrated", "green"),
        ((values > highly) & (values < minimally), "Neutral", "gray"),
        (values <= highly, "Highly frustrated", "red"),
    )
    for selected, label, color in classes:
        ax.scatter(x[selected], values[selected], s=12, color=color, alpha=0.6, label=label)
    ax.plot(x, fitted, color="blue", linewidth=1.8, label=f"Local regression (span={span:g})")
    ax.set_ylim(ylim[1], ylim[0])
    ax.set_xlabel("Simulation time (ps)" if x_axis == "time" else "Frame")
    ax.set_ylabel("Single-residue frustration index")
    ax.set_title(member.title())
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig, output: Path, dpi: int = 200, *, image_formats=()) -> list[Path]:
    """Save the figure in the requested formats and release it even on write errors."""
    try:
        paths = [output.with_suffix(f".{fmt}") for fmt in dict.fromkeys(image_formats)]
        paths = paths or [output]
        for path in paths:
            fig.savefig(path, dpi=dpi)
        return paths
    finally:
        plt.close(fig)


def plot_dynamics(data: pd.DataFrame, output: Path, chain: str, residue: int,
                  ins_code: str, span: float, device: str, x_axis: str,
                  highly: float, minimally: float, ylim: tuple[float, float]) -> None:
    """Preserve the original single-residue plotting interface and appearance."""
    validate_plot_style(highly, minimally, ylim)
    values = data["FrstIndex"].to_numpy(dtype=float)
    x, fitted = fit_series(data, values[None], span, device, x_axis)
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    draw_residue_panel(ax, x, values, fitted[0], Residue(chain, residue, ins_code),
                       span, x_axis, highly, minimally, ylim)
    ax.legend(frameon=False, loc="best")
    save_figure(fig, output)


def cluster_figure(x: np.ndarray, values: np.ndarray, fitted: np.ndarray,
                   members: list[Residue], cluster: int, ncols: int, span: float,
                   x_axis: str, highly: float, minimally: float, ylim: tuple[float, float]):
    """Create one panel per residue with shared axes and a single figure legend."""
    validate_plot_style(highly, minimally, ylim)
    if ncols < 1 or not members:
        raise ValueError("Cluster figures require residues and a positive --ncols")
    columns = min(ncols, len(members))
    rows = math.ceil(len(members) / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, sharex=True, sharey=True,
                             figsize=(7 * columns, 3.5 * rows), layout="constrained")
    try:
        for index, member in enumerate(members):
            ax = axes.flat[index]
            draw_residue_panel(ax, x, values[index], fitted[index], member,
                               span, x_axis, highly, minimally, ylim)
            ax.label_outer()
        for ax in list(axes.flat)[len(members):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
        fig.suptitle(f"Cluster {cluster} — {len(members)} residues")
    except BaseException:
        plt.close(fig)
        raise
    return fig


def plot_cluster_dynamics(result: dict, cluster_id: int, ncols: int = 2):
    """Plot a community directly from cached clustering series and fitted curves."""
    data = result["frustra_data"]
    labels = sorted(result["communities"][cluster_id])
    positions = [data.index.get_loc(label) for label in labels]
    identities = data.attrs.get("residue_identities")
    members = []
    for label in labels:
        if identities is not None:
            row = identities.loc[label]
            insertion = str(row.InsCode).strip()
            members.append(Residue(str(row.ChainRes), int(row.Res),
                                   "" if insertion == "." else insertion,
                                   int(row.ResidueIndex) if "ResidueIndex" in identities else None))
        else:
            members.append(Residue("", int(label.rsplit("_", 1)[1])))
    return cluster_figure(np.asarray(data.attrs["frame_indices"]),
                          data.iloc[positions].to_numpy(),
                          result["fitted"].detach().cpu().numpy()[positions], members,
                          cluster_id, ncols, result["loess_span"], "frame", -1.0, 0.55, (-4, 4))


def main() -> None:
    """Read a residue series and write a plot without recalculating frustration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--residue", type=int, help="Author residue number, equivalent to Resno")
    mode.add_argument("--clusters-file", type=Path, help="Create one multipanel figure per cluster in this TSV")
    parser.add_argument("--cluster", type=int, action="append", help="Plot only this cluster; repeat to select several")
    parser.add_argument("--chain", help="Required for a single residue or a legacy cluster table without chain IDs")
    parser.add_argument("--ins-code", default="", help="Insertion code; default: blank")
    parser.add_argument("--order-list", type=Path, help="One PDB path/name per line, for per-frame text results")
    parser.add_argument("--loess-span", type=float, default=0.05)
    parser.add_argument("--device", default="cpu", help="Smoothing device, e.g. cpu or cuda")
    parser.add_argument("--x-axis", choices=("frame", "time"), default="frame")
    parser.add_argument("--highly-threshold", type=float, default=-1.0)
    parser.add_argument("--minimally-threshold", type=float, default=0.55,
                        help="Use 0.55 for this package's default")
    parser.add_argument("--ylim", nargs=2, type=float, default=(-4.0, 4.0), metavar=("MIN", "MAX"))
    parser.add_argument("--output", type=Path, help="PNG/PDF/SVG path; default: RESULTS_DIR/res_CHAIN_NUMBER_dynamics.png")
    parser.add_argument("--output-dir", type=Path, help="Cluster figures directory; default: RESULTS_DIR/cluster_dynamics")
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf", help="Cluster output format (default: pdf)")
    parser.add_argument("--ncols", type=int, default=2, help="Columns per cluster figure (default: 2)")
    args = parser.parse_args()
    ins_code = args.ins_code.strip().replace(".", "")
    if args.clusters_file is not None:
        if args.output is not None:
            parser.error("Cluster mode uses --output-dir, not --output")
        if ins_code:
            parser.error("Cluster mode reads insertion codes from cluster identities; omit --ins-code")
        if args.ncols < 1:
            parser.error("--ncols must be positive")
        if args.x_axis == "time" and not (args.results_dir / "trajectory.json").is_file():
            parser.error("Individual-PDB outputs have no timestamps; use --x-axis frame")
        groups = read_clusters(args.clusters_file, args.chain, args.cluster)
        members = sorted({member for group in groups.values() for member in group}, key=Residue.sort_key)
        frames, values = load_series(args.results_dir, members, args.order_list)
        validate_plot_style(args.highly_threshold, args.minimally_threshold, tuple(args.ylim))
        x, fitted = fit_series(frames, values, args.loess_span, args.device, args.x_axis)
        positions = {member: index for index, member in enumerate(members)}
        output_dir = args.output_dir or args.results_dir / "cluster_dynamics"
        output_dir.mkdir(parents=True, exist_ok=True)
        for cluster, group in groups.items():
            selected = [positions[member] for member in group]
            fig = cluster_figure(x, values[selected], fitted[selected], group, cluster,
                                 args.ncols, args.loess_span, args.x_axis,
                                 args.highly_threshold, args.minimally_threshold, tuple(args.ylim))
            output = output_dir / f"cluster_{cluster}.{args.format}"
            save_figure(fig, output)
            print(f"Saved cluster {cluster}: {len(group)} residues × {len(frames)} frames to {output}")
        return
    if args.chain is None:
        parser.error("Single-residue mode requires --chain")
    if args.cluster is not None or args.output_dir is not None:
        parser.error("--cluster and --output-dir require --clusters-file")
    if (args.results_dir / "trajectory.json").is_file():
        if args.order_list is not None:
            parser.error("Trajectory frame order comes from frames.tsv; omit --order-list")
        data = load_shards(args.results_dir, args.chain, args.residue, ins_code)
    else:
        data = load_text_frames(args.results_dir, args.chain, args.residue, ins_code, args.order_list)
    output = args.output or args.results_dir / f"res_{args.chain}_{args.residue}{ins_code}_dynamics.png"
    plot_dynamics(data, output, args.chain, args.residue, ins_code, args.loess_span,
                  args.device, args.x_axis, args.highly_threshold, args.minimally_threshold, tuple(args.ylim))
    print(f"Saved {len(data)} frames for {args.chain}:{args.residue}{ins_code} to {output}")


if __name__ == "__main__":
    main()
