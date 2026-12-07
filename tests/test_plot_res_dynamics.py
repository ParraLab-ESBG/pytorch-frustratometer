"""Residue identity, frame ordering and panel layout checks for dynamics plots."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def plotting():
    """Import the repository script without executing its command-line entrypoint."""
    path = Path(__file__).resolve().parents[1] / "pytorch_frustratometer/plots/plot_res_dynamics.py"
    spec = importlib.util.spec_from_file_location("_plot_res_dynamics_tests", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def write_clusters(path: Path, rows: list[tuple]) -> Path:
    """Write a minimal cluster table using either supported identity representation."""
    pd.DataFrame(rows, columns=["AA", "Res", "Cluster"]).to_csv(path, sep="\t", index=False)
    return path


def test_legacy_cluster_chain_selection_and_sorting(plotting, tmp_path):
    """Legacy identities require a chain and cluster selection preserves numeric order."""
    path = write_clusters(tmp_path / "clusters.tsv", [("ALA", 85, 2), ("LEU", 10, 0), ("GLY", 2, 0)])
    with pytest.raises(ValueError, match="specify --chain"):
        plotting.read_clusters(path, None)
    groups = plotting.read_clusters(path, "A")
    assert list(groups) == [0, 2]
    assert groups[0] == [plotting.Residue("A", 2), plotting.Residue("A", 10)]
    assert list(plotting.read_clusters(path, "A", [2])) == [2]
    with pytest.raises(ValueError, match="Unknown cluster IDs"):
        plotting.read_clusters(path, "A", [99])


def test_trajectory_cluster_identities_preserve_chains_and_insertions(plotting, tmp_path):
    """Repeated author numbering remains distinct across chains and insertion codes."""
    path = write_clusters(tmp_path / "clusters.tsv", [
        ("B:85:9", -1, 0), ("A:85A:8", -1, 0), ("A:85:7", -1, 0),
    ])
    groups = plotting.read_clusters(path, None)
    assert groups[0] == [plotting.Residue("A", 85, "", 7),
                         plotting.Residue("A", 85, "A", 8), plotting.Residue("B", 85, "", 9)]
    with pytest.raises(ValueError, match="omit --chain"):
        plotting.read_clusters(path, "A")


def test_duplicate_cluster_membership_is_rejected(plotting, tmp_path):
    """A residue cannot be silently repeated within or across requested communities."""
    path = write_clusters(tmp_path / "clusters.tsv", [("ALA", 85, 0), ("ALA", 85, 1)])
    with pytest.raises(ValueError, match="Duplicate cluster residue"):
        plotting.read_clusters(path, "A")


def test_explicit_cluster_identities(plotting, tmp_path):
    """Current cluster exports retain identity and support cluster selection."""
    path = tmp_path / "clusters.tsv"
    pd.DataFrame([
        ("K", 192, 0, "A", ".", 191), ("D", 197, 0, "A", "", 196),
        ("G", 214, 1, "A", ".", 213), ("P", 91, 1, "A", ".", 90),
        ("A", -3, 2, "01", "B", 7),
    ], columns=["AA", "Res", "Cluster", "ChainRes", "InsCode", "ResidueIndex"]).to_csv(
        path, sep="\t", index=False)
    groups = plotting.read_clusters(path, None)
    assert groups[0] == [plotting.Residue("A", 192, "", 191), plotting.Residue("A", 197, "", 196)]
    assert groups[1] == [plotting.Residue("A", 91, "", 90), plotting.Residue("A", 214, "", 213)]
    assert groups[2] == [plotting.Residue("01", -3, "B", 7)]
    assert list(plotting.read_clusters(path, None, [1])) == [1]
    with pytest.raises(ValueError, match="omit --chain"):
        plotting.read_clusters(path, "A")


@pytest.mark.parametrize("change,error", [
    ({"ResidueIndex": -1}, "ResidueIndex"),
    ({"ResidueIndex": 1.5}, "ResidueIndex"),
    ({"Res": float("inf")}, "residue numbers"),
])
def test_invalid_explicit_cluster_identity(plotting, tmp_path, change, error):
    """Invalid explicit numbers fail rather than silently truncating."""
    row = dict(AA="G", Res=1, Cluster=0, ChainRes="A", InsCode=".", ResidueIndex=0)
    row.update(change)
    path = tmp_path / "clusters.tsv"
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match=error):
        plotting.read_clusters(path, None)


def test_incomplete_and_duplicate_explicit_identities(plotting, tmp_path):
    """Partial schemas and repeated identities are rejected."""
    path = tmp_path / "clusters.tsv"
    row = dict(AA="G", Res=1, Cluster=0, ChainRes="A", InsCode=".", ResidueIndex=0)
    pd.DataFrame([row, row]).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Duplicate cluster residue"):
        plotting.read_clusters(path, None)
    del row["InsCode"]
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Explicit cluster identities require"):
        plotting.read_clusters(path, None)


def write_frame(root: Path, number: int, rows: list[tuple]) -> Path:
    """Create one per-frame single-residue table with controlled values."""
    directory = root / f"612_{number}.done" / "FrustrationData"
    directory.mkdir(parents=True)
    path = directory / f"612_{number}.pdb_singleresidue"
    pd.DataFrame(rows, columns=["Res", "ChainRes", "FrstIndex"]).to_csv(path, sep=" ", index=False)
    return path


def test_cluster_members_are_loaded_once_per_frame_in_numeric_order(plotting, tmp_path, monkeypatch):
    """Bulk loading preserves requested row order and reads each static frame only once."""
    for number in (10, 2, 1):
        write_frame(tmp_path, number, [(85, "A", number), (10, "A", -number)])
    members = [plotting.Residue("A", 85), plotting.Residue("A", 10)]
    original = plotting.pd.read_csv
    calls = []

    def read(path, *args, **kwargs):
        """Count physical table reads while delegating parsing to pandas."""
        calls.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(plotting.pd, "read_csv", read)
    frames, values = plotting.load_series(tmp_path, members)
    assert frames["Frame"].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(values, [[1, 2, 10], [-1, -2, -10]])
    assert calls == [f"612_{number}.pdb_singleresidue" for number in (1, 2, 10)]
    order = tmp_path / "order.txt"
    order.write_text("612_10.pdb\n612_1.pdb\n612_2.pdb\n")
    _, reordered = plotting.load_series(tmp_path, members, order)
    np.testing.assert_array_equal(reordered, [[10, 1, 2], [-10, -1, -2]])
    single = plotting.load_text_frames(tmp_path, "A", 85, "", order)
    assert single["FrstIndex"].tolist() == [10, 1, 2]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nonfinite"])
def test_incomplete_residue_series_is_rejected(plotting, tmp_path, problem):
    """Missing or ambiguous identities and invalid values cannot be hidden in panels."""
    rows = [(85, "A", 1.0), (10, "A", 2.0)]
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    else:
        rows[0] = (85, "A", float("inf"))
    write_frame(tmp_path, 1, rows)
    with pytest.raises(ValueError, match="Missing|Duplicate"):
        plotting.load_series(tmp_path, [plotting.Residue("A", 85), plotting.Residue("A", 10)])


@pytest.mark.parametrize("fmt", ["parquet", "hdf5"])
def test_shard_series_preserves_frame_time_and_encoded_identities(plotting, tmp_path, monkeypatch, fmt):
    """Binary input preserves frame gaps and validates author/index correspondence."""
    pytest.importorskip("pyarrow" if fmt == "parquet" else "tables")
    shard = tmp_path / "shards"
    shard.mkdir()
    name = f"shard_singleresidue_normal_0000.{ 'parquet' if fmt == 'parquet' else 'h5'}"
    table = pd.DataFrame([
        (2, "A", 85, "A", 8, 2.0), (0, "A", 85, "A", 8, 1.0),
        (2, "B", 85, ".", 9, 4.0), (0, "B", 85, ".", 9, 3.0),
    ], columns=["Frame", "ChainRes", "Res", "InsCode", "ResidueIndex", "FrstIndex"])
    if fmt == "parquet":
        table.to_parquet(shard / name)
    else:
        table.to_hdf(shard / name, key="singleresidue")
    (tmp_path / "trajectory.json").write_text(json.dumps({
        "Schema": 2, "Signature": "test", "ShardDirectory": str(shard),
    }))
    pd.DataFrame({"Frame": [2, 0], "Time_ps": [5.0, 0.0],
                  "Status": ["calculated", "completed"]}).to_csv(tmp_path / "frames.tsv", sep="\t", index=False)
    monkeypatch.setattr(plotting, "committed_groups", lambda *args: [
        (shard, {"Tables": [name], "Format": fmt}),
    ])
    members = [plotting.Residue("A", 85, "A", 8), plotting.Residue("B", 85, "", 9)]
    frames, values = plotting.load_series(tmp_path, members)
    assert frames["Frame"].tolist() == [0, 2]
    assert frames["Time_ps"].tolist() == [0.0, 5.0]
    np.testing.assert_array_equal(values, [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="indices do not match"):
        plotting.load_series(tmp_path, [plotting.Residue("A", 85, "A", 99)])


def test_cluster_figure_has_one_panel_per_residue(plotting):
    """Every visible panel uses the original point classes, blue curve and reversed axis."""
    x = np.arange(4)
    values = np.array([[-2, 0, 1, 2], [-1, 0, 2, 3], [-3, -2, 0, 1]])
    members = [plotting.Residue("A", 2), plotting.Residue("A", 10), plotting.Residue("B", 85, "A", 8)]
    fig = plotting.cluster_figure(x, values, values, members, 0, 2, 0.5,
                                  "frame", -1, 0.58, (-4, 4))
    try:
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 3
        assert len(fig.axes) == 4
        assert len(fig.legends) == 1
        for ax, member in zip(visible, members, strict=True):
            assert ax.get_title() == member.title()
            assert ax.get_ylim() == (4, -4)
            assert ax.lines[0].get_color() == "blue"
            assert len(ax.collections) == 3
    finally:
        plotting.plt.close(fig)
