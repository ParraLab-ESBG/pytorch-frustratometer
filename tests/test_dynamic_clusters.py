"""PCA invariants and explicit CPU/GPU backend selection for dynamic clustering."""
from __future__ import annotations

import pytest
import torch

from pytorch_frustratometer.analysis.dynamic_clusters import _leiden_communities, _pca_torch


@pytest.mark.parametrize("options,graph_dir", [
    ([], "DynamicClusters"),
    (["--plot-dir", "figures"], "figures"),
    (["--no-plots", "--format", "svg"], None),
    (["--format", "svg", "--no-pymol-labels"], "DynamicClusters"),
    (["--format", "png"], "DynamicClusters"),
    (["--format", "pdf"], "DynamicClusters"),
])
def test_cluster_network_outputs(tmp_path, monkeypatch, options, graph_dir):
    """Export signed edges and draw the same graph using the chosen plot destination."""
    import json
    import networkx as nx
    import pandas as pd
    from click.testing import CliRunner
    from pytorch_frustratometer.analysis import dynamic_clusters as analysis
    from pytorch_frustratometer.cli import cli

    nodes = ["A:1", "B:1", "A:3"]
    data = pd.DataFrame([[1., 2., 3.]] * 3, index=nodes)
    data.attrs["frame_indices"] = [0, 1, 2]
    data.attrs["residue_identities"] = pd.DataFrame(
        {"AA": ["K", "K", "G"], "Res": [1, 1, 3], "ChainRes": ["A", "B", "A"],
         "InsCode": ["", "", ""]}, index=nodes)
    graph = nx.Graph()
    graph.add_edge(nodes[1], nodes[0], corr=0.96, weight=0.96)
    graph.add_edge(nodes[1], nodes[2], corr=-0.99, weight=0.99)
    result = dict(graph=graph, frustra_data=data, fitted=torch.tensor(data.values),
                  means=torch.tensor([2.] * 3), sd=torch.ones(3), frst_range=torch.ones(3),
                  communities=[nodes[:2], nodes[2:]], n_communities=2,
                  node_community=dict(zip(nodes, [0, 0, 1])), corr_type="spearman",
                  min_frst_range=0.7, filt_mean=0.15, loess_span=0.05)
    monkeypatch.setattr(analysis, "detect_dynamic_clusters", lambda **kwargs: result)
    options = [str(tmp_path / value) if value == "figures" else value for value in options]
    structure = tmp_path / "topology with spaces.pdb"
    structure.write_bytes(b"HEADER    ORIGINAL TOPOLOGY\n")
    recorded = structure if graph_dir != "figures" else tmp_path / "moved.pdb"
    (tmp_path / "trajectory.json").write_text(json.dumps({"Topology": {"Path": str(recorded)}}))
    if graph_dir == "figures":
        options += ["--pymol-structure", str(structure),
                    "--image-format", "png", "--image-format", "svg"]
    response = CliRunner().invoke(cli, ["clusters", str(tmp_path), *options])
    assert response.exit_code == 0, f"{response.output}\n{response.exception!r}"
    edges = pd.read_csv(tmp_path / "cluster_edges.tsv", sep="\t")
    assert edges[["Node1", "Node2", "Residue1", "Residue2", "Correlation"]].values.tolist() == [
        ["A:1", "B:1", "K1", "K1", 0.96], ["A:3", "B:1", "G3", "K1", -0.99],
    ]
    plot_format = options[options.index("--format") + 1] if "--format" in options else None
    image_formats = [options[i + 1] for i, option in enumerate(options) if option == "--image-format"]
    expected_plots = set()
    if graph_dir:
        for stem, default in (("Filters_plot", "png"), ("cluster_graph", "pdf"),
                              ("cluster_000_dynamics", "pdf"), ("cluster_001_dynamics", "pdf")):
            for ext in image_formats or [plot_format or default]:
                expected_plots.add(tmp_path / graph_dir / f"{stem}.{ext}")
    assert {path for path in tmp_path.rglob("*")
            if path.suffix in {".svg", ".png", ".pdf"}} == expected_plots
    scripts = list(tmp_path.rglob("cluster_structure.pml"))
    assert scripts == ([tmp_path / graph_dir / "cluster_structure.pml"] if graph_dir else [])
    if scripts:
        from pytorch_frustratometer.plots.plot_cluster_graph import cluster_palette

        source = scripts[0].read_text()
        assert f"label_residues = {'--no-pymol-labels' not in options!r}" in source
        assert 'cmd.set("label_bg_color", color, anchor_selection)' in source
        assert 'cmd.set("label_bg_transparency", 0.15, anchor_selection)' in source
        assert 'cmd.set("label_color", "black", anchor_selection)' in source
        bundled = scripts[0].with_name("cluster_topology.pdb")
        assert bundled.read_bytes() == structure.read_bytes()
        assert str(structure) not in source
        assert "Path(cmd._pymol.__script__).resolve().with_name('cluster_topology.pdb')" in source
        assert "'cluster_000': [('A', '1', 'K'), ('B', '1', 'K')]" in source
        color = tuple(float(channel) for channel in cluster_palette(2)(0)[:3])
        assert f"'cluster_000': {color!r}" in source
        compile("\n".join(source.splitlines()[1:-1]), str(scripts[0]), "exec")
    assert analysis.cluster_edges({**result, "graph": nx.Graph(), "communities": []}).empty


def test_clusters_rejects_unsupported_plot_format(tmp_path):
    """Reject unsupported figure formats during CLI argument parsing."""
    from click.testing import CliRunner
    from pytorch_frustratometer.cli import cli

    response = CliRunner().invoke(cli, ["clusters", str(tmp_path), "--format", "gif"])
    assert response.exit_code == 2
    assert "Invalid value for '--format'" in response.output


def test_pymol_export_preserves_author_numbering(tmp_path):
    """Blank and missing chains have distinct meanings in generated selections."""
    import pandas as pd
    from pytorch_frustratometer.plots.cluster_pymol import write_cluster_pml

    script = tmp_path / "cluster_structure.pml"
    members = pd.DataFrame({"Cluster": [0, 1], "ChainRes": ["", "02"],
                            "AA": ["G", "A"], "Res": [-3, 12], "InsCode": ["B", "."]})
    write_cluster_pml(script, tmp_path / "structure.mmcif", members)
    source = script.read_text()
    assert "structure_format = 'cif'" in source
    assert "'cluster_000': [('', '-3B', 'G')]" in source
    assert "'cluster_001': [('02', '12', 'A')]" in source
    assert "label_texts = {'cluster_000': ['G-3'], 'cluster_001': ['A12']}" in source
    write_cluster_pml(script, tmp_path / "structure.pdb", members.drop(columns="ChainRes"))
    assert "'cluster_000': [(None, '-3B', 'G')]" in script.read_text()


def test_pca_gives_equal_weight_to_frame_columns() -> None:
    """A tenfold difference in frame amplitude must not dominate standardized PCA."""
    data = torch.tensor([[-1, -10], [1, -10], [-1, 10], [1, 10]], dtype=torch.float64)
    coords, explained = _pca_torch(data, 2)
    expected_distances = torch.tensor([
        [0, 4, 4, 8], [4, 0, 8, 4], [4, 8, 0, 4], [8, 4, 4, 0],
    ], dtype=torch.float64)
    actual = (coords[:, None] - coords[None, :]).square().sum(dim=-1)
    torch.testing.assert_close(actual, expected_distances, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(explained, torch.tensor([0.5, 0.5], dtype=torch.float64),
                               rtol=1e-10, atol=1e-10)


def test_pca_is_invariant_to_positive_frame_rescaling_and_offsets() -> None:
    """Frame units/offsets do not change PCA geometry after column standardization."""
    data = torch.tensor([
        [0, 1, 4], [2, -1, 3], [3, 5, 0], [-2, 4, 1], [1, 0, -3],
    ], dtype=torch.float64)
    transformed = data * torch.tensor([10, 0.1, 100], dtype=torch.float64) + 7
    coords, explained = _pca_torch(data, 3)
    other, other_explained = _pca_torch(transformed, 3)
    # Compare geometry rather than arbitrary SVD axis signs.
    torch.testing.assert_close(coords @ coords.T, other @ other.T, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(explained, other_explained, rtol=1e-10, atol=1e-10)


def test_constant_frame_column_contributes_no_variance() -> None:
    """A constant frame remains zero and does not cause division by zero."""
    data = torch.tensor([[-1, -10], [1, -10], [-1, 10], [1, 10]], dtype=torch.float64)
    coords, explained = _pca_torch(data, 2)
    with_constant = torch.cat([data, torch.full((4, 1), 7.0, dtype=torch.float64)], dim=1)
    other, other_explained = _pca_torch(with_constant, 2)
    torch.testing.assert_close(coords @ coords.T, other @ other.T, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(explained, other_explained, rtol=1e-10, atol=1e-10)


def test_pca_rejects_data_without_variation() -> None:
    """An all-constant input has no defined explained-variance fractions."""
    with pytest.raises(ValueError, match="nonzero variation"):
        _pca_torch(torch.ones((4, 3), dtype=torch.float64), 2)


def test_cpu_leiden_preserves_labels_and_seed(monkeypatch) -> None:
    """CPU clustering separates disconnected triangles without importing cuGraph."""
    import sys
    import networkx as nx

    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    monkeypatch.setitem(sys.modules, "nx_cugraph", None)
    groups = [frozenset(("A:85:0", "A:167:1", "B:85:2")),
              frozenset(("C:10:3", "D:10:4", "D:11:5"))]
    graph = nx.Graph()
    for group in groups:
        nodes = sorted(group)
        graph.add_weighted_edges_from([(nodes[0], nodes[1], 0.96),
                                      (nodes[1], nodes[2], 0.98),
                                      (nodes[0], nodes[2], 0.99)])
    first = _leiden_communities(graph, resolution=1.0, seed=42, device="cpu")
    second = _leiden_communities(graph, resolution=1.0, seed=42, device="cpu")
    assert set(first) == set(groups)
    assert set(first) == set(second)


def test_cpu_leiden_reports_missing_dependencies(monkeypatch) -> None:
    """A missing CPU backend gives an installation hint without trying CUDA."""
    import sys
    import networkx as nx

    monkeypatch.setitem(sys.modules, "igraph", None)
    monkeypatch.setitem(sys.modules, "nx_cugraph", None)
    with pytest.raises(ImportError, match="analysis-cpu"):
        _leiden_communities(nx.Graph(), resolution=1.0, seed=42, device="cpu")


def test_cpu_leiden_honors_resolution() -> None:
    """A sufficiently high modularity resolution separates even a complete triangle."""
    import networkx as nx

    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    graph = nx.Graph()
    graph.add_weighted_edges_from([("A", "B", 0.96), ("B", "C", 0.98), ("A", "C", 0.99)])
    low = _leiden_communities(graph, resolution=1.0, seed=42, device="cpu")
    high = _leiden_communities(graph, resolution=10.0, seed=42, device="cpu")
    assert low == [frozenset(("A", "B", "C"))]
    assert set(high) == {frozenset((node,)) for node in graph}


def test_cuda_leiden_dispatches_explicitly_and_propagates_errors(monkeypatch) -> None:
    """Mock CUDA dispatch on CPU hardware; backend errors must never trigger CPU Leiden."""
    import sys
    from types import SimpleNamespace
    import networkx as nx

    monkeypatch.setitem(sys.modules, "nx_cugraph", SimpleNamespace())
    graph = nx.Graph()
    graph.add_weighted_edges_from([("A", "B", 0.99)])
    calls = []

    def gpu_partition(received, **options):
        """Check every graph option before returning a synthetic backend partition."""
        assert received is graph
        assert options == dict(weight="weight", resolution=0.5, seed=13, backend="cugraph")
        calls.append(True)
        return [{"A", "B"}]

    monkeypatch.setattr(nx.community, "leiden_communities", gpu_partition, raising=False)
    assert _leiden_communities(graph, resolution=0.5, seed=13, device="cuda") == [frozenset(("A", "B"))]
    assert calls == [True]

    def fail_gpu(*args, **kwargs):
        """Simulate an installed but failing GPU backend."""
        raise RuntimeError("simulated GPU Leiden failure")

    monkeypatch.setattr(nx.community, "leiden_communities", fail_gpu)
    with pytest.raises(RuntimeError, match="simulated GPU Leiden failure"):
        _leiden_communities(graph, resolution=0.5, seed=13, device="cuda")


def test_dynamic_clusters_runs_entirely_on_cpu(tmp_path, monkeypatch) -> None:
    """Run smoothing, PCA, correlations and real CPU Leiden on a small frame matrix."""
    import json
    import sys
    import pandas as pd
    from pytorch_frustratometer.analysis import dynamic_clusters as analysis

    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    monkeypatch.setitem(sys.modules, "nx_cugraph", None)
    x = torch.arange(60, dtype=torch.float64)
    data = torch.stack([0.5 + (i + 1) * x / 60 + 0.1 * torch.sin(x / (i + 2))
                        for i in range(6)])
    matrix = pd.DataFrame(data.numpy(), index=[f"A:{i + 1}:{i}" for i in range(6)])
    (tmp_path / "trajectory.json").write_text(json.dumps({"Schema": 2}))
    monkeypatch.setattr(analysis, "_load_trajectory_shards", lambda *args: matrix)
    result = analysis.detect_dynamic_clusters(
        tmp_path, device="cpu", loess_span=0.2, min_frst_range=0,
        filt_mean=0, n_components=5, min_corr=0, p_threshold=1, verbose=False,
    )
    assert result["fitted"].device.type == "cpu"
    assert result["frustra_data"].shape == (6, 60)
    assert result["n_communities"] > 0
    assert set().union(*result["communities"]) == set(result["graph"].nodes)


@pytest.mark.parametrize("options,cutoff,expected", [
    ({}, 0.75, [0.875]),
    ({"corr_mode": "signed"}, -0.75, [-0.875]),
    ({}, 0.0, [0.75, 0.875]),
    ({"corr_mode": "absolute"}, 0.75, [-0.875, 0.875]),
    ({}, 1.0, []),
])
def test_correlation_cutoff(tmp_path, monkeypatch, options, cutoff, expected):
    """Apply the selected cutoff and p-value filter to known correlations."""
    import pandas as pd
    from pytorch_frustratometer.analysis import dynamic_clusters as analysis

    (tmp_path / "trajectory.json").write_text('{"Schema": 2}')
    data = pd.DataFrame([[float(scale * i) for i in range(12)] for scale in (1, 2, 3, 4, 0)],
                        index=["A:1", "A:2", "A:3", "A:4", "A:5"])
    monkeypatch.setattr(analysis, "_load_trajectory_shards", lambda *args: data)
    corr = torch.eye(4)
    rows, cols = torch.triu_indices(4, 4, offset=1)
    corr[rows, cols] = torch.tensor([0.875, -0.875, 0.75, -0.75, 0.0, 0.95])
    corr[cols, rows] = corr[rows, cols]
    p_values = torch.zeros_like(corr)
    p_values[2, 3] = p_values[3, 2] = 0.1
    monkeypatch.setattr(analysis, "_correlation_matrix", lambda *args: (corr, p_values))
    monkeypatch.setattr(analysis, "_leiden_communities", lambda graph, **kwargs: [set(graph)])
    result = analysis.detect_dynamic_clusters(
        tmp_path, min_frst_range=0, filt_mean=0, min_corr=cutoff,
        device="cpu", loess_span=0.5, verbose=False, **options,
    )
    assert result["corr_mode"] == options.get("corr_mode", "signed")
    edges = list(result["graph"].edges(data=True))
    assert sorted(data["corr"] for _, _, data in edges) == expected
    assert all(data["weight"] == abs(data["corr"]) for _, _, data in edges)


@pytest.mark.parametrize("flags,mode,cutoff", [
    ([], "signed", 0.95),
    (["--corr-mode", "absolute", "--min_corr", "0.8"], "absolute", 0.8),
    (["--min_corr", "-0.8"], "signed", -0.8),
])
def test_cli_correlation_cutoff(tmp_path, monkeypatch, flags, mode, cutoff):
    """Forward the CLI mode and cutoff to the clustering runner."""
    import importlib
    from click.testing import CliRunner

    cli_module = importlib.import_module("pytorch_frustratometer.cli")
    received = {}
    monkeypatch.setattr(cli_module, "_run_clusters", lambda **kwargs: received.update(kwargs))
    response = CliRunner().invoke(cli_module.cli, ["clusters", str(tmp_path), *flags])
    assert response.exit_code == 0, response.output
    assert received["corr_mode"] == mode
    assert received["min_corr"] == cutoff


def write_pdb_frame_result(root, name: str, value: float):
    """Write a tiny result table without requiring the corresponding source PDB."""
    import pandas as pd

    path = root / f"{name}.done" / "FrustrationData" / f"{name}.pdb_singleresidue"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"AA": ["A"], "Res": [85], "FrstIndex": [value]}).to_csv(path, sep="\t", index=False)
    return path


def test_pdb_order_is_required_even_with_folders_and_manifest(tmp_path) -> None:
    """Neither discovered folders nor a text-frame manifest can supply missing order."""
    from pytorch_frustratometer.analysis.dynamic_clusters import _find_frustration_files

    write_pdb_frame_result(tmp_path, "frame", 1)
    (tmp_path / "frames.tsv").write_text("Frame\tName\tStatus\n0\tframe\tcalculated\n")
    with pytest.raises(ValueError, match="requires --pdb-order-list"):
        _find_frustration_files(tmp_path, None, "singleresidue")


@pytest.mark.parametrize("order", [[], [" ", "\t"]])
def test_pdb_order_rejects_empty_lists(tmp_path, order) -> None:
    """Blank-only files and empty API lists are not interpreted as auto-discovery."""
    from pytorch_frustratometer.analysis.dynamic_clusters import _find_frustration_files

    with pytest.raises(ValueError, match="at least one source PDB"):
        _find_frustration_files(tmp_path, order, "singleresidue")


def test_pdb_order_rejects_duplicate_stems_and_missing_results(tmp_path) -> None:
    """Distinct source paths cannot resolve to the same result; missing results fail."""
    from pytorch_frustratometer.analysis.dynamic_clusters import _find_frustration_files

    with pytest.raises(ValueError, match="Duplicate PDB stems"):
        _find_frustration_files(tmp_path, ["first/frame.pdb", "second/frame.pdb"], "singleresidue")
    with pytest.raises(FileNotFoundError, match="Missing frustration file.*absent.done"):
        _find_frustration_files(tmp_path, ["/original/absent.pdb"], "singleresidue")


def test_pdb_paths_define_input_and_smoothing_order(tmp_path, monkeypatch) -> None:
    """Source path stems select frames in list order, ignoring alphabetical/manifest order."""
    from pathlib import Path
    from pytorch_frustratometer.analysis import dynamic_clusters as analysis

    later = write_pdb_frame_result(tmp_path, "zeta", 3)
    earlier = write_pdb_frame_result(tmp_path, "alpha", 1)
    (tmp_path / "frames.tsv").write_text(
        "Frame\tName\tStatus\n0\talpha\tcalculated\n1\tzeta\tfailed\n")
    order = [" /original/zeta.pdb ", "", Path("relative/alpha.pdb")]
    assert analysis._find_frustration_files(tmp_path, order, "singleresidue") == [later, earlier]

    def check_order(data, frac, frame_indices):
        """Check the matrix and ordinal smoothing grid before any clustering is attempted."""
        torch.testing.assert_close(data, torch.tensor([[3., 1.]]))
        assert frame_indices is None
        raise RuntimeError("input order verified")

    monkeypatch.setattr(analysis, "_lowess_torch", check_order)
    with pytest.raises(RuntimeError, match="input order verified"):
        analysis.detect_dynamic_clusters(tmp_path, order_list=order, device="cpu", verbose=False)


def test_trajectory_api_rejects_pdb_order_list(tmp_path, monkeypatch) -> None:
    """A PDB list cannot override or subset the trajectory Frame key."""
    from pytorch_frustratometer.analysis import dynamic_clusters as analysis

    (tmp_path / "trajectory.json").write_text('{"Schema": 2}')

    def reject_read(*args):
        """The invalid ordering option must be rejected before loading shards."""
        pytest.fail("Trajectory shards were read before rejecting the PDB ordering list")

    monkeypatch.setattr(analysis, "_load_trajectory_shards", reject_read)
    with pytest.raises(ValueError, match="only for individual-PDB"):
        analysis.detect_dynamic_clusters(tmp_path, order_list=["frame.pdb"], device="cpu", verbose=False)


def test_cluster_cli_accepts_only_pdb_order_list(tmp_path, monkeypatch) -> None:
    """The new flag passes source paths in order while both removed aliases fail."""
    import importlib
    from click.testing import CliRunner

    cli_module = importlib.import_module("pytorch_frustratometer.cli")
    order = tmp_path / "order.txt"
    order.write_text(" /original/zeta.pdb \n\nrelative/alpha.pdb\n")
    calls = []
    monkeypatch.setattr(cli_module, "_run_clusters", lambda **kwargs: calls.append(kwargs))
    runner = CliRunner()
    result = runner.invoke(cli_module.cli, ["clusters", str(tmp_path), "--pdb-order-list", str(order)])
    assert result.exit_code == 0, result.output
    assert calls[0]["order_list"] == ["/original/zeta.pdb", "relative/alpha.pdb"]
    for flag in ("--order_list", "-l"):
        result = runner.invoke(cli_module.cli, ["clusters", str(tmp_path), flag, str(order)])
        assert result.exit_code == 2
        assert "No such option" in result.output
    assert len(calls) == 1


def test_cluster_cli_reports_input_specific_order_errors(tmp_path) -> None:
    """CLI users receive actionable errors for missing and inapplicable ordering lists."""
    from click.testing import CliRunner
    from pytorch_frustratometer.cli import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["clusters", str(tmp_path), "--device", "cpu"])
    assert result.exit_code != 0
    assert "requires --pdb-order-list" in result.output
    order = tmp_path / "order.txt"
    order.write_text("frame.pdb\n")
    (tmp_path / "trajectory.json").write_text('{"Schema": 2}')
    result = runner.invoke(cli, ["clusters", str(tmp_path), "--pdb-order-list", str(order), "--device", "cpu"])
    assert result.exit_code != 0
    assert "only for individual-PDB" in result.output
def test_cluster_export_preserves_structured_identity():
    """Trajectory identities survive export without parsing graph labels."""
    import pandas as pd
    from pytorch_frustratometer.analysis.dynamic_clusters import get_clusters

    label = "A:-3B:7"
    data = pd.DataFrame([[1.0]], index=[label])
    data.attrs["residue_identities"] = pd.DataFrame(
        [{"AA": "G", "Res": -3, "ChainRes": "A", "InsCode": "B", "ResidueIndex": 7}],
        index=[label],
    )
    result = dict(frustra_data=data, communities=[[label]], means=torch.tensor([0.5]),
                  sd=torch.tensor([0.2]), frst_range=torch.tensor([0.8]))
    row = get_clusters(result).iloc[0]
    assert (row["AA"], row["Res"], row["ChainRes"], row["InsCode"], row["ResidueIndex"]) == (
        "G", -3, "A", "B", 7)
    assert row["Mean"] == 0.5
    result["communities"] = []
    assert "ResidueIndex" in get_clusters(result).columns
def test_ordered_pdb_parquet_shards(tmp_path):
    """Stored entry order is irrelevant; frame stems must match the list exactly."""
    import pandas as pd
    from pytorch_frustratometer.analysis.dynamic_clusters import _load_pdb_shards

    data = pd.DataFrame([
        ("/source/frame_2.pdb", "A", 1, "G", 0.8),
        ("/source/frame_1.pdb", "A", 1, "G", 0.2),
        ("/source/frame_2.pdb", "B", 1, "A", 0.9),
        ("/source/frame_1.pdb", "B", 1, "A", 0.3),
    ], columns=["entry", "ChainRes", "Res", "AA", "FrstIndex"])
    path = tmp_path / "shard_singleresidue_normal_0000.parquet"
    data.to_parquet(path)
    matrix = _load_pdb_shards([path], ["elsewhere/frame_1.pdb", "frame_2.pdb"])
    assert matrix.loc["A:1"].tolist() == [0.2, 0.8]
    assert matrix.loc["B:1"].tolist() == [0.3, 0.9]
    assert "ResidueIndex" not in matrix.attrs["residue_identities"]
    with pytest.raises(ValueError, match="extra="):
        _load_pdb_shards([path], ["frame_1.pdb"])
    with pytest.raises(ValueError, match="missing="):
        _load_pdb_shards([path], ["frame_1.pdb", "frame_3.pdb"])
    with pytest.raises(ValueError, match="Duplicate residue"):
        _load_pdb_shards([path, path], ["frame_1.pdb", "frame_2.pdb"])
    data.loc[1, "AA"] = "A"
    data.to_parquet(path)
    with pytest.raises(ValueError, match="Inconsistent residue"):
        _load_pdb_shards([path], ["frame_1.pdb", "frame_2.pdb"])
