"""Synthetic trajectory tests: no external structures, MODELLER, or GPU required."""
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pandas as pd
import pytest
import torch
from biotite.structure.io import save_structure
from biotite.structure.io.xtc import XTCFile
from biotite.structure.io.dcd import DCDFile
from click.testing import CliRunner

from pytorch_frustratometer.cli import cli
from pytorch_frustratometer.coefficients import Coefficients
from pytorch_frustratometer.data.trajectory import TrajectoryBatchDataset, TrajectoryDataset, frame_name
from pytorch_frustratometer.structure.load_structure import load_structure
from pytorch_frustratometer.structure.trajectory import (
    BackbonePair, frame_discontinuities, prepare_frame, load_trajectory_topology,
    prepare_frame_coordinates,
)
from pytorch_frustratometer.structure import residue_constants
from pytorch_frustratometer.trajectory import run_trajectory


@pytest.fixture
def peptide() -> struc.AtomArray:
    """Build a complete, non-collinear peptide with plausible backbone bond lengths."""
    records = []
    for r, name in enumerate(("ALA", "ARG", "GLY", "LEU", "ASP", "VAL")):
        origin = np.array([3.0, 0.4, 0.2]) * r + [1, 2, 3]
        offsets = {"N": [0, 0, 0], "CA": [1.4, 0, 0], "C": [2, 1.3, 0],
                   "O": [2, 1.7, 1.1], "CB": [1.5, -0.9, 1.2]}
        for atom, offset in offsets.items():
            if name != "GLY" or atom != "CB":
                records.append((r + 1, name, atom, origin + offset))
    atoms = struc.AtomArray(len(records))
    atoms.coord = np.array([row[3] for row in records])
    atoms.chain_id[:] = "A"
    atoms.res_id = np.array([row[0] for row in records])
    atoms.res_name = np.array([row[1] for row in records])
    atoms.atom_name = np.array([row[2] for row in records])
    atoms.element = np.array([row[2][0] for row in records])
    atoms.box = np.eye(3) * 40
    return atoms


def _write_inputs(directory: Path, atoms, frames: list[np.ndarray], box=None,
                  extension: str = ".xtc") -> tuple[Path, Path]:
    """Write a matching topology and trajectory using only Biotite APIs."""
    directory.mkdir(parents=True, exist_ok=True)
    topology_path, trajectory_path = directory / "topology.pdb", directory / f"movie{extension}"
    save_structure(str(topology_path), atoms)
    arrays = []
    for coords in frames:
        frame = atoms.copy()
        frame.coord = coords
        frame.box = atoms.box if box is None else box
        arrays.append(frame)
    trajectory = DCDFile() if extension.lower() == ".dcd" else XTCFile()
    trajectory.set_structure(struc.stack(arrays))
    if extension.lower() == ".xtc":
        trajectory.set_time(np.arange(len(frames), dtype=float) * 2.5)
    trajectory.write(str(trajectory_path))
    return topology_path, trajectory_path


def _run(topology: Path, trajectory: Path, output: Path, **overrides) -> Path:
    """Execute a small CPU trajectory with all defaults explicit for reproducibility."""
    options = dict(trajectory=trajectory, topology_path=topology,
                   coefficients=Coefficients(mode="singleresidue", tert_frust_ndecoys=16),
                   output_dir=output, chain=None, pbc="none", start=0, stop=None, stride=1,
                   dtype=torch.float64, batch_size=2, accelerator="cpu", devices="1",
                   strategy="auto", force=False, scratch_dir="", energy_function="awsem",
                   use_c_rand=False, write_pdb=False, draw_figure=False, write_pymol=False,
                   write_mvsj=False, render_structure=False, image_formats=("png",), verbose=False)
    options.update(overrides)
    return run_trajectory(**options)


def _read_results(output: Path, mode: str = "singleresidue") -> pd.DataFrame:
    """Read the logical dataset from committed multi-frame shard groups."""
    from pytorch_frustratometer.data.trajectory_shards import committed_groups
    metadata = json.loads((output / "trajectory.json").read_text())
    tables = []
    for directory, group in committed_groups(output / metadata["ShardDirectory"], metadata["Signature"]):
        for name in group["Tables"]:
            if name.startswith((f"shard_{mode}_normal_", f"shard_{mode}_large_")):
                path = directory / name
                tables.append(pd.read_parquet(path) if group["Format"] == "parquet"
                              else pd.read_hdf(path, key=mode))
    return pd.concat(tables, ignore_index=True)


def test_streamed_batches_preserve_order_and_partial_batch():
    """Batching preserves frame order, pads variable contact counts, and closes its reader."""
    from torch.utils.data import DataLoader
    from pytorch_frustratometer.data.dataset import collate_frustratometer

    closed = []

    class Frames:
        """Provide a bounded synthetic frame stream with observable cleanup."""

        def __iter__(self):
            """Yield a mix of contact counts without scientific calculations."""
            try:
                for index, count in enumerate((1, 2, 2, 1, 3)):
                    yield {"frame_index": torch.tensor(index),
                           "edge_index": torch.zeros((2, count), dtype=torch.long)}
            finally:
                closed.append(True)

    batches = TrajectoryBatchDataset(Frames(), 2)
    loader = DataLoader(batches, batch_size=None, collate_fn=collate_frustratometer, num_workers=0)
    try:
        actual = list(loader)
    finally:
        batches.close()
    assert [batch["frame_index"].tolist() for batch in actual] == [[0, 1], [2, 3], [4]]
    assert [batch["edge_index"].shape[-1] for batch in actual] == [2, 2, 3]
    assert closed == [True]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("fmt", ["parquet", "hdf5"])
def test_trainer_streams_predictions_without_static_outputs(peptide, tmp_path, monkeypatch, dtype, fmt):
    """Real Trainer prediction streams all batches and retains no prediction arrays."""
    if fmt == "hdf5":
        pytest.importorskip("tables")
    from lightning.pytorch import Trainer
    from torch.utils.data import DataLoader
    from pytorch_frustratometer import trajectory as runner
    from pytorch_frustratometer.frustratometer import Frustratometer3

    original_predict = Trainer.predict
    original_calculate = runner._calculate_frame_batch
    batch_sizes = []
    calls = []

    def predict(self, model, dataloaders, return_predictions):
        """Check that the real DataLoader and explicit no-retention option reach Trainer."""
        assert isinstance(dataloaders, DataLoader)
        assert dataloaders.num_workers == 0
        assert dataloaders.batch_size is None
        assert return_predictions is False
        calls.append(True)
        result = original_predict(self, model, dataloaders=dataloaders,
                                  return_predictions=return_predictions)
        assert result is None
        assert self.predict_loop.predictions == []
        return result

    def calculate(model, batch, energy_function):
        """Check calculation dtype and inference mode before evaluating the real model."""
        assert not torch.is_grad_enabled()
        assert batch["atom_positions"].dtype == dtype
        assert batch["distance"].dtype == torch.float64
        assert batch["time_ps"].device.type == "cpu"
        batch_sizes.append(batch["aa_type"].shape[0])
        return original_calculate(model, batch, energy_function)

    def reject_static(*args, **kwargs):
        """Trajectory prediction must not invoke static PDB output or I/O hooks."""
        pytest.fail("Static output hook invoked for a trajectory")

    monkeypatch.setattr(Trainer, "predict", predict)
    monkeypatch.setattr(runner, "_calculate_frame_batch", calculate)
    monkeypatch.setattr(Frustratometer3, "_write_outputs", reject_static)
    monkeypatch.setattr(Frustratometer3, "_setup_rank_io", reject_static)
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord + i * 0.1 for i in range(3)])
    output = _run(top, xtc, tmp_path / "results", dtype=dtype, batch_size=2, shard_format=fmt)
    assert calls == [True]
    assert batch_sizes == [2, 1]
    assert _read_results(output)["Frame"].unique().tolist() == [0, 1, 2]
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Counts"] == dict(selected=3, calculated=3, failed=0)


@pytest.mark.parametrize("interrupted", [False, True])
def test_prediction_failure_closes_xtc_reader(peptide, tmp_path, monkeypatch, interrupted):
    """A write error or interrupted Trainer return closes streams and marks the run failed."""
    from lightning.pytorch import Trainer
    from lightning.pytorch.trainer.states import TrainerStatus
    from pytorch_frustratometer.data.trajectory_shards import TrajectoryShardWriter

    original = XTCFile.read_iter
    active = set()

    def tracked_frames(*args, **kwargs):
        """Track both the atom-count probe and the selected-frame reader."""
        token = object()
        active.add(token)
        try:
            with closing(original(*args, **kwargs)) as frames:
                yield from frames
        finally:
            active.remove(token)

    def interrupted_predict(self, model, dataloaders, return_predictions):
        """Simulate Lightning returning after an interrupt while a reader is open."""
        next(iter(dataloaders))
        assert active
        self.state.status = TrainerStatus.INTERRUPTED

    def fail_write(*args, **kwargs):
        """Fail after calculation, before any results are published."""
        assert active
        raise OSError("simulated trajectory write failure")

    monkeypatch.setattr(XTCFile, "read_iter", tracked_frames)
    if interrupted:
        monkeypatch.setattr(Trainer, "predict", interrupted_predict)
        error, message = RuntimeError, "interrupted"
    else:
        monkeypatch.setattr(TrajectoryShardWriter, "add", fail_write)
        error, message = OSError, "simulated trajectory write failure"
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord] * 3)
    with pytest.raises(error, match=message):
        _run(top, xtc, tmp_path / "results", batch_size=1)
    assert not active
    output = tmp_path / "results" / "movie"
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Status"] == "failed"
    assert message in metadata["Error"]
    assert not list((output / "shards").glob("group_*"))
    assert message in (output / "movie.pdb.frames.log").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_trainer_predicts_trajectory_on_cuda(peptide, tmp_path):
    """Trainer selects one CUDA device while keeping output frame metadata intact."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    output = _run(top, xtc, tmp_path / "results", accelerator="gpu", dtype=torch.float32)
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Device"] == "cuda:0"
    assert _read_results(output)["Frame"].unique().tolist() == [0]


@pytest.mark.parametrize("distance,invalid", [(1.2, False), (1.8, False), (1.19, True),
                                              (1.81, True), (0, True), (float("nan"), True)])
def test_backbone_distance_interval(distance, invalid):
    """Every expected bond is tested, including exact endpoints and nonfinite values."""
    issues = frame_discontinuities(np.array([[0., 0, 0], [distance, 0, 0]]),
                                    (BackbonePair(0, 1, "A:1:N--A:1:CA"),))
    assert bool(issues) == invalid


def test_none_does_not_modify_coordinates(peptide, tmp_path):
    """PBC none returns the supplied coordinate values without centering or imaging."""
    topology_path, _ = _write_inputs(tmp_path, peptide, [peptide.coord])
    topology = load_trajectory_topology(topology_path, None, "none")
    coordinates = peptide.coord[topology.atom_indices]
    actual = prepare_frame_coordinates(topology, coordinates, None, "none")
    assert np.array_equal(actual, coordinates)
    assert not np.shares_memory(actual, coordinates)


@pytest.mark.parametrize("box", [np.diag([10., 12., 14.]),
                                 np.array([[10., 0, 0], [2., 12., 0], [1., 1., 14.]])])
def test_unwrap_restores_wrapped_backbone(peptide, tmp_path, box):
    """Orthorhombic and triclinic wrapping is corrected before discontinuity checks."""
    topology_path, _ = _write_inputs(tmp_path, peptide, [peptide.coord])
    topology = load_trajectory_topology(topology_path, None, "unwrap")
    whole = peptide.coord[topology.atom_indices]
    wrapped = (whole @ np.linalg.inv(box) % 1.0) @ box
    assert frame_discontinuities(wrapped, topology.pairs)
    restored = prepare_frame_coordinates(topology, wrapped, box, "unwrap")
    assert not frame_discontinuities(restored, topology.pairs)
    expected = np.linalg.norm(whole[:, None] - whole[None], axis=-1)
    actual = np.linalg.norm(restored[:, None] - restored[None], axis=-1)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("select_chain", [False, True])
def test_unwrap_preserves_explicit_ile_connectivity(peptide, tmp_path, explicit, select_chain):
    """Partial CONECT bonds retain ILE CD connectivity through chain/H filtering."""
    peptide.res_name[peptide.res_id == 1] = "ILE"
    extra = struc.AtomArray(4)
    extra.chain_id[:] = "A"
    extra.res_id[:] = 1
    extra.res_name[:] = "ILE"
    extra.atom_name = np.array(["H", "CG1", "CG2", "CD"])
    extra.element = np.array(["H", "C", "C", "C"])
    extra.coord = peptide.coord[0] + np.array([
        [0, 0, 1], [2, -2, 1], [1, -2, 2], [3, -2, 1],
    ])
    atoms = peptide[peptide.res_id == 1] + extra + peptide[peptide.res_id != 1]
    if select_chain:
        other = peptide.copy()
        other.chain_id[:] = "B"
        atoms = other + atoms
    path = tmp_path / "topology.pdb"
    save_structure(str(path), atoms)
    if explicit:
        # Write CONECT directly: Biotite's writer omits ordinary protein bonds.
        lines = path.read_text().splitlines()
        serials = {line[12:16].strip(): int(line[6:11]) for line in lines
                   if line.startswith("ATOM") and line[21:22] == "A" and int(line[22:26]) == 1}
        end = next((i for i, line in enumerate(lines) if line.startswith("END")), len(lines))
        lines.insert(end, f"CONECT{serials['CD']:5d}{serials['CG1']:5d}")
        path.write_text("\n".join(lines) + "\n")
    chain = "A" if select_chain else None
    if not explicit:
        with pytest.raises(ValueError, match="disconnected atoms"):
            load_trajectory_topology(path, chain, "unwrap")
        return
    topology = load_trajectory_topology(path, chain, "unwrap")
    assert len(struc.find_connected(topology.atoms.bonds, 0)) == len(topology.atoms)
    assert "H" not in topology.atoms.atom_name
    assert set(topology.atoms.chain_id) == {"A"}
    np.testing.assert_array_equal(topology.atoms.atom_name, atoms.atom_name[topology.atom_indices])
    np.testing.assert_allclose(topology.atoms.coord, atoms.coord[topology.atom_indices], atol=1e-3)
    names = topology.atoms.atom_name
    first_residue = topology.atoms.res_id == 1
    cd = int(np.flatnonzero(first_residue & (names == "CD"))[0])
    cg1 = int(np.flatnonzero(first_residue & (names == "CG1"))[0])
    edges = {tuple(sorted((int(a), int(b)))) for a, b, _ in topology.atoms.bonds.as_array()}
    assert tuple(sorted((cd, cg1))) in edges


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("missing", [(), ("CB",), ("O",), ("CB", "O")])
def test_prepare_frame_matches_static_reader(peptide, tmp_path, dtype, missing):
    """Decoded coordinates use the same physics preparation as PDB input."""
    peptide = peptide[~((peptide.res_id == 2) & np.isin(peptide.atom_name, missing))]
    topology_path, trajectory = _write_inputs(tmp_path, peptide, [peptide.coord])
    topology = load_trajectory_topology(topology_path, None, "none")
    with closing(XTCFile.read_iter(str(trajectory))) as frames:
        coordinates, _, _ = next(frames)
    decoded = peptide.copy()
    decoded.coord = coordinates
    decoded_path = tmp_path / "decoded.pdb"
    save_structure(str(decoded_path), decoded)
    cfg = Coefficients(mode="singleresidue")
    item = prepare_frame(topology, coordinates[topology.atom_indices], cfg, dtype)
    static = load_structure(decoded_path, cfg=cfg, rotate=False, multichain=True, dtype=dtype)
    assert item["atom_positions"].dtype == static[1].dtype == dtype
    assert item["distance"].dtype == static[4].dtype == torch.float64
    torch.testing.assert_close(item["atom_positions"], static[1], atol=1e-4, rtol=1e-5)
    assert torch.equal(item["aa_type"], static[2])
    assert torch.equal(item["seq_mask"], static[3])
    assert torch.equal(item["edge_index"], static[5])
    assert torch.allclose(item["distance"], static[4], atol=1e-4)
    assert torch.equal(item["residue_index"], static[6])
    assert torch.equal(item["hetatm"], static[8])
    assert torch.equal(item["chain_index"], static[9])
    assert item["chain_id_map"] == static[10].tolist()
    assert item["res_labels"] == static[11].tolist()


@pytest.mark.parametrize("min_seq_sep", [2, 3, 4])
@pytest.mark.parametrize("multichain", [False, True])
def test_structure_readers_honor_min_seq_separation(peptide, tmp_path, min_seq_sep, multichain):
    """Both readers filter contacts by sequence separation without restricting density."""
    from pytorch_frustratometer.utils.density import compute_residue_densities

    if multichain:
        peptide.chain_id[peptide.res_id > 3] = "B"
    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    topology = load_trajectory_topology(path, None, "none")
    cfg = Coefficients(mode="singleresidue", min_seq_distance=min_seq_sep)
    item = prepare_frame(topology, topology.atoms.coord, cfg, torch.float64)
    static = load_structure(path, cfg=cfg, rotate=False, multichain=True, dtype=torch.float64)

    chains = item["chain_index"]
    expected = {
        (i, j) for i in range(len(chains)) for j in range(i + 1, len(chains))
        if item["distance"][i, j] < cfg.tert_frust_cutoff
        and (j - i >= min_seq_sep or chains[i] != chains[j])
    }
    for edges in (item["edge_index"], static[5]):
        actual = {tuple(pair) for pair in edges.T.tolist() if min(pair) >= 0}
        assert actual == expected
        inputs = (item["atom_positions"][None], item["aa_type"][None],
                  item["seq_mask"][None], item["hetatm"][None],
                  item["residue_index"][None], item["distance"][None], cfg)
        density = compute_residue_densities(
            *inputs, chain_index=chains[None], edge_index=edges[None], dtype=torch.float64)
        reference = compute_residue_densities(
            *inputs, chain_index=chains[None], dtype=torch.float64)
        for actual_density, expected_density in zip(density[:2], reference[:2]):
            torch.testing.assert_close(actual_density, expected_density)


def test_prepare_frame_preserves_chain_and_insertion_labels(peptide, tmp_path):
    """The in-memory adapter matches upstream's author IDs for multiple chains."""
    peptide.chain_id[peptide.res_id >= 4] = "B"
    peptide.ins_code[peptide.res_id == 2] = "A"
    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    cfg = Coefficients(mode="singleresidue")
    topology = load_trajectory_topology(path, None, "none")
    item = prepare_frame(topology, topology.atoms.coord, cfg, torch.float64)
    static = load_structure(path, cfg=cfg, rotate=False, multichain=True, dtype=torch.float64)
    assert item["res_labels"] == static[11].tolist()
    assert item["res_labels"][1] == "2A"
    assert item["chain_id_map"] == static[10].tolist() == ["A", "B"]
    assert torch.equal(item["residue_index"], static[6])
    assert torch.equal(item["chain_index"], static[9])
    assert torch.equal(item["edge_index"], static[5])
    torch.testing.assert_close(item["distance"], static[4])


@pytest.mark.parametrize("atom", ["N", "CA", "C", "CB", "O"])
def test_prepare_frame_preserves_present_atoms_at_origin(peptide, tmp_path, atom):
    """An explicit atom mask prevents overwriting a present atom at (0, 0, 0)."""
    peptide.coord[(peptide.res_id == 2) & (peptide.atom_name == atom)] = 0
    path = tmp_path / "origin.pdb"
    save_structure(str(path), peptide)
    topology = load_trajectory_topology(path, None, "none")
    item = prepare_frame(topology, topology.atoms.coord, Coefficients(), torch.float64)
    slot = residue_constants.atom_order[atom]
    assert torch.equal(item["atom_positions"][1, slot], torch.zeros(3, dtype=torch.float64))


def test_prepare_frame_density_and_energy_match_upstream_pdb(peptide, tmp_path):
    """Both preparation paths feed equivalent coordinates to upstream density and AWSEM."""
    from pytorch_frustratometer.data.dataset import collate_frustratometer
    from pytorch_frustratometer.frustratometer import Frustratometer3

    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    cfg = Coefficients(mode="singleresidue", tert_frust_ndecoys=16)
    topology = load_trajectory_topology(path, None, "none")
    item = prepare_frame(topology, topology.atoms.coord, cfg, torch.float64)
    static = load_structure(path, cfg=cfg, rotate=False, multichain=True, dtype=torch.float64)
    pdb_item = {**item, "atom_positions": static[1], "aa_type": static[2],
                "seq_mask": static[3], "distance": static[4], "edge_index": static[5],
                "residue_index": static[6], "hetatm": static[8], "chain_index": static[9]}
    batch = collate_frustratometer([item, pdb_item])
    model = Frustratometer3(cfg, dtype=torch.float64, write_pdb=False).eval()
    with torch.inference_mode():
        result = model(batch)
    for key in ("residue_density", "burial_density"):
        torch.testing.assert_close(batch[key][0], batch[key][1], atol=1e-10, rtol=1e-10)
    for key in ("singleresidue", "_singleresidue_native_energy", "_singleresidue_decoy_stats"):
        torch.testing.assert_close(result[key][0], result[key][1], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mj_frame_uses_upstream_density_without_featurizer(peptide, tmp_path, dtype):
    """MJ frame evaluation uses standalone densities with the model's cfg and dtype."""
    from pytorch_frustratometer.algorithm.mj import MJFrustratometer
    from pytorch_frustratometer.data.dataset import collate_frustratometer
    from pytorch_frustratometer.trajectory import _calculate_frame_batch
    from pytorch_frustratometer.utils.density import compute_residue_densities

    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    cfg = Coefficients(mode="mutational", tert_frust_ndecoys=16, burial_min_sep=2)
    topology = load_trajectory_topology(path, None, "none")
    batch = collate_frustratometer([prepare_frame(topology, topology.atoms.coord, cfg, dtype)])
    model = MJFrustratometer(cfg, dtype=dtype).eval()
    assert not hasattr(model, "featurizer")
    with torch.inference_mode():
        result = _calculate_frame_batch(model, batch, "mj")
        water, burial, _ = compute_residue_densities(
            batch["atom_positions"], batch["aa_type"], batch["seq_mask"], batch["hetatm"],
            batch["residue_index"], batch["distance"], model.coefficients,
            chain_index=batch["chain_index"], edge_index=batch["edge_index"], dtype=dtype,
        )
    assert "mj" in result
    assert batch["residue_density"].dtype == dtype
    torch.testing.assert_close(batch["residue_density"], water)
    torch.testing.assert_close(batch["burial_density"], burial)


@pytest.mark.parametrize("alias,parent", sorted(residue_constants.standardize_aa_mapping.items()))
@pytest.mark.parametrize("hetero", [False, True], ids=["ATOM", "HETATM"])
def test_residue_alias_connectivity_and_inclusion(peptide, tmp_path, alias, parent, hetero):
    """Supported aliases retain their atoms and both neighboring peptide bonds."""
    canonical = peptide.copy()
    canonical.res_name[canonical.res_id == 2] = parent
    canonical_path = tmp_path / "canonical.pdb"
    save_structure(str(canonical_path), canonical)
    variant = canonical.copy()
    variant.res_name[variant.res_id == 2] = alias
    variant.hetero[variant.res_id == 2] = hetero
    alias_path = tmp_path / "alias.pdb"
    save_structure(str(alias_path), variant)
    original_text = alias_path.read_text()

    expected = load_trajectory_topology(canonical_path, None, "none")
    actual = load_trajectory_topology(alias_path, None, "none")
    assert alias_path.read_text() == original_text
    assert not actual.breaks
    assert len(actual.residues) == 6
    assert len(actual.pairs) == 3 * len(actual.residues) - 1
    assert actual.prot.aatype[1] == residue_constants.AA_TO_ID[residue_constants.restype_3to1[parent]]
    assert actual.residues == expected.residues
    for key in ("atom_indices", "residue_indices", "atom_slots"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    np.testing.assert_array_equal(actual.atoms.coord, expected.atoms.coord)
    np.testing.assert_array_equal(actual.prot.atom_positions, expected.prot.atom_positions)
    assert actual.pairs == expected.pairs
    assert set(actual.atoms.res_name[actual.atoms.res_id == 2]) == {parent}


@pytest.mark.parametrize("alias,parent", sorted(residue_constants.standardize_aa_mapping.items()))
def test_residue_alias_features_and_frustration_match_parent(peptide, tmp_path, alias, parent):
    """Identical coordinates give identical features and deterministic parent-AA energies."""
    from pytorch_frustratometer.data.dataset import collate_frustratometer
    from pytorch_frustratometer.frustratometer import Frustratometer3

    cfg = Coefficients(mode="singleresidue", tert_frust_ndecoys=16)
    items = []
    for name in (parent, alias):
        atoms = peptide.copy()
        atoms.res_name[atoms.res_id == 2] = name
        path = tmp_path / f"{name}.pdb"
        save_structure(str(path), atoms)
        topology = load_trajectory_topology(path, None, "none")
        items.append(prepare_frame(topology, atoms.coord[topology.atom_indices], cfg, torch.float64))
    for key in ("aa_type", "seq_mask", "edge_index", "distance", "atom_positions",
                "residue_index", "hetatm", "chain_index"):
        assert torch.equal(items[0][key], items[1][key]), key
    model = Frustratometer3(cfg, dtype=torch.float64, write_pdb=False).eval()
    with torch.inference_mode():
        batch = collate_frustratometer(items)
        result = model(batch)
    for key in ("singleresidue", "_singleresidue_native_energy", "_singleresidue_decoy_stats"):
        torch.testing.assert_close(result[key][0], result[key][1], rtol=0, atol=0)
    torch.testing.assert_close(batch["residue_density"][0], batch["residue_density"][1], rtol=0, atol=0)


@pytest.mark.parametrize("alias", ["HID", "HIE"])
@pytest.mark.parametrize("pbc", ["none", "unwrap"])
@pytest.mark.parametrize("atom,bond", [("N", "A:1:C--A:2:N"), ("C", "A:2:C--A:3:N")])
def test_alias_neighbor_discontinuities_are_checked(peptide, tmp_path, alias, pbc, atom, bond):
    """Both sides of an alias remain validated after the chosen PBC handling."""
    peptide.res_name[peptide.res_id == 2] = alias
    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    topology = load_trajectory_topology(path, None, pbc)
    box = np.eye(3) * 20
    coordinates = peptide.coord[topology.atom_indices].copy() + [18, 0, 0]
    broken = coordinates.copy()
    shifted = (topology.atoms.res_id == 2) & (topology.atoms.atom_name == atom)
    broken[shifted] += [0, 0, 4]
    if pbc == "unwrap":
        coordinates = (coordinates @ np.linalg.inv(box) % 1) @ box
        broken = (broken @ np.linalg.inv(box) % 1) @ box
    intact = prepare_frame_coordinates(topology, coordinates, box, pbc)
    assert not frame_discontinuities(intact, topology.pairs)
    processed = prepare_frame_coordinates(topology, broken, box, pbc)
    assert any(bond in issue for issue in frame_discontinuities(processed, topology.pairs))


@pytest.mark.parametrize("boundary", ["chain", "segment"])
@pytest.mark.parametrize("explicit", [False, True])
def test_alias_normalization_preserves_boundaries(peptide, tmp_path, boundary, explicit):
    """Canonical names must not reconnect residues across real chain/TER boundaries."""
    peptide.res_name[peptide.res_id == 2] = "HIE"
    if boundary == "chain":
        peptide.chain_id[peptide.res_id >= 3] = "B"
    path = tmp_path / "topology.pdb"
    save_structure(str(path), peptide)
    if boundary == "segment":
        lines = path.read_text().splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines)
                     if line.startswith("ATOM") and int(line[22:26]) == 3)
        lines.insert(index, "TER\n")
        path.write_text("".join(lines))
    if explicit:
        lines = path.read_text().splitlines()
        first = next(int(line[6:11]) for line in lines if line.startswith("ATOM")
                     and int(line[22:26]) == 2 and line[12:16].strip() == "C")
        second = next(int(line[6:11]) for line in lines if line.startswith("ATOM")
                      and int(line[22:26]) == 3 and line[12:16].strip() == "N")
        # Exercise TER filtering; chain boundaries remain rejected by unwrap.
        end = next((i for i, line in enumerate(lines) if line.startswith("END")), len(lines))
        lines.insert(end, f"CONECT{first:5d}{second:5d}")
        path.write_text("\n".join(lines) + "\n")
    topology = load_trajectory_topology(path, None, "none")
    labels = {pair.label for pair in topology.pairs}
    assert "A:1:C--A:2:N" in labels
    assert not any(label.startswith("A:2:C--") for label in labels)
    assert len(topology.pairs) == 3 * len(topology.residues) - 2
    with pytest.raises(ValueError, match="one continuous chain"):
        load_trajectory_topology(path, None, "unwrap")


@pytest.mark.parametrize("pbc", ["none", "unwrap"])
def test_invalid_frame_stops_and_preserves_committed_shards(peptide, tmp_path, caplog, pbc):
    """Stop at a broken middle frame without losing an earlier committed shard."""
    broken = peptide.coord.copy()
    broken[peptide.res_id == 3] += [4, 0, 0]
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord, broken, peptide.coord + 0.1])
    with pytest.raises(ValueError, match="Invalid frame=1") as error:
        _run(top, xtc, tmp_path / "results", batch_size=1, shard_size=1, pbc=pbc)
    output = tmp_path / "results" / "movie"
    frames = pd.read_csv(output / "frames.tsv", sep="\t")
    assert frames["Status"].tolist() == ["calculated", "failed"]
    assert frames["Frame"].tolist() == [0, 1]
    assert "Invalid frame=1" in caplog.text
    assert "time_ps=2.5" in str(error.value)
    assert f"pbc={pbc}" in str(error.value)
    assert "A:2:C--A:3:N" in str(error.value)
    assert "distance=" in str(error.value)
    log = (output / "movie.pdb.frames.log").read_text()
    assert "ERROR Invalid frame=1" in log
    assert "calculated=1 failed=1" in log
    combined = _read_results(output)
    assert combined["Frame"].unique().tolist() == [0]
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Status"] == "failed"
    assert metadata["Counts"] == dict(selected=2, calculated=1, failed=1)
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "results", batch_size=1, shard_size=1, pbc=pbc)
    assert pd.read_csv(output / "frames.tsv", sep="\t")["Status"].tolist() == ["calculated", "failed"]
    assert len(list((output / "shards").glob("group_*"))) == 1


def test_first_invalid_frame_retains_diagnostics_without_results(peptide, tmp_path):
    """A first-frame failure leaves diagnostics and publishes no result shards."""
    broken = peptide.coord.copy()
    broken[0] += 5
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [broken])
    with pytest.raises(ValueError, match="Invalid frame=0"):
        _run(top, xtc, tmp_path / "results")
    output = tmp_path / "results" / "movie"
    assert "failed=1" in (output / "movie.pdb.frames.log").read_text()
    assert not list((output / "shards").glob("group_*"))
    assert json.loads((output / "trajectory.json").read_text())["Status"] == "failed"


@pytest.mark.parametrize("batch_size", [1, 2])
def test_invalid_frame_does_not_publish_buffered_results(peptide, tmp_path, batch_size):
    """Failure does not flush earlier frames buffered in the runner or shard writer."""
    broken = peptide.coord.copy()
    broken[peptide.res_id == 3] += [4, 0, 0]
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord, broken])
    with pytest.raises(ValueError, match="Invalid frame=1"):
        _run(top, xtc, tmp_path / "results", batch_size=batch_size, shard_size=3)
    output = tmp_path / "results" / "movie"
    assert not list((output / "shards").glob("group_*"))
    assert pd.read_csv(output / "frames.tsv", sep="\t")["Status"].tolist() == ["failed"]
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Counts"] == dict(selected=2, calculated=0, failed=1)


@pytest.mark.parametrize("pbc", ["none", "unwrap"])
def test_skip_bond_check_processes_all_frames_and_final_partial_batch(peptide, tmp_path, pbc):
    """The explicit bypass retains a finite frame with an out-of-range peptide bond."""
    broken = peptide.coord.copy()
    broken[peptide.res_id == 3] += [4, 0, 0]
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord, broken, peptide.coord + 0.1])
    output = _run(top, xtc, tmp_path / "results", pbc=pbc, skip_bond_check=True,
                  batch_size=5, shard_size=2)
    frames = pd.read_csv(output / "frames.tsv", sep="\t")
    assert frames["Status"].tolist() == ["calculated"] * 3
    assert _read_results(output)["Frame"].unique().tolist() == [0, 1, 2]
    metadata = json.loads((output / "trajectory.json").read_text())
    assert metadata["Options"]["skip_bond_check"] is True
    assert metadata["Counts"]["failed"] == 0
    assert "bond-length checks skipped" in (output / "movie.pdb.frames.log").read_text()
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "results", pbc=pbc, skip_bond_check=False, shard_size=2)


@pytest.mark.parametrize("pbc", ["none", "unwrap"])
def test_skip_bond_check_still_rejects_nonfinite_coordinates(peptide, tmp_path, monkeypatch, pbc):
    """Even non-backbone NaNs are fatal when bond-length validation is disabled."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    original = XTCFile.read_iter

    def nonfinite_frames(*args, **kwargs):
        """Inject a NaN only into selected-frame decoding, preserving the count probe."""
        with closing(original(*args, **kwargs)) as frames:
            for coordinates, box, time_ps in frames:
                if kwargs.get("atom_i") is not None:
                    coordinates = coordinates.copy()
                    coordinates[peptide.atom_name == "CB", 0] = float("nan")
                yield coordinates, box, time_ps

    monkeypatch.setattr(XTCFile, "read_iter", nonfinite_frames)
    with pytest.raises(ValueError, match="Nonfinite selected protein coordinates"):
        _run(top, xtc, tmp_path / "results", pbc=pbc, skip_bond_check=True)
    output = tmp_path / "results" / "movie"
    assert pd.read_csv(output / "frames.tsv", sep="\t")["Status"].tolist() == ["failed"]
    assert not list((output / "shards").glob("group_*"))


def test_selection_requires_new_output_or_force(peptide, tmp_path):
    """Selection preserves original indices; force archives and recalculates every frame."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord + i * 0.1 for i in range(5)])
    output = _run(top, xtc, tmp_path / "results", start=1, stop=5, stride=2)
    first = _read_results(output)
    assert first["Frame"].unique().tolist() == [1, 3]
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "results", start=1, stop=5, stride=2)
    assert pd.read_csv(output / "frames.tsv", sep="\t")["Status"].tolist() == ["calculated", "calculated"]
    pd.testing.assert_frame_equal(first, _read_results(output))
    old_signature = json.loads((output / "trajectory.json").read_text())["Signature"]
    _run(top, xtc, tmp_path / "results", start=1, stop=5, stride=2, force=True)
    assert pd.read_csv(output / "frames.tsv", sep="\t")["Status"].tolist() == ["calculated", "calculated"]
    assert len(list(output.parent.glob("movie.previous_*"))) == 1
    assert json.loads((output / "trajectory.json").read_text())["Signature"] != old_signature
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "results", dtype=torch.float32)


@pytest.mark.parametrize("mode", ["singleresidue", "mutational", "configurational"])
def test_modes_export_combined_tables(peptide, tmp_path, mode):
    """Supported AWSEM modes produce frame-aware binary output."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    output = _run(top, xtc, tmp_path / "results", coefficients=Coefficients(mode=mode, tert_frust_ndecoys=16))
    table = _read_results(output, mode)
    assert {"Frame", "Time_ps"} <= set(table.columns)
    assert len(table) > 0


def test_trajectory_pdb_export_is_rejected(peptide, tmp_path):
    """The Python runner cannot enable forbidden per-frame PDB exports."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord + [3, 2, 1]])
    with pytest.raises(ValueError, match="PDB exports"):
        _run(top, xtc, tmp_path / "results", write_pdb=True)


def test_batch_size_agreement(peptide, tmp_path):
    """Deterministic single-residue results are invariant to frame batching."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord, peptide.coord + 0.1])
    one = _run(top, xtc, tmp_path / "one", batch_size=1)
    two = _run(top, xtc, tmp_path / "two", batch_size=2)
    first, second = _read_results(one), _read_results(two)
    # Static entry paths differ between output directories; trajectory identity does not.
    pd.testing.assert_frame_equal(first.drop(columns="entry"), second.drop(columns="entry"),
                                  atol=0.001, rtol=0.001)


@pytest.mark.parametrize("fmt", ["parquet", "hdf5"])
def test_trajectory_binary_shards_and_mutation_scans(peptide, tmp_path, fmt):
    """Actual inference uses frame-count sharding and exports mutation scans in binary."""
    pytest.importorskip("pyarrow" if fmt == "parquet" else "tables")
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord + i * 0.1 for i in range(3)])
    output = _run(top, xtc, tmp_path / "results", shard_format=fmt, shard_size=2, batch_size=3,
                  coefficients=Coefficients(mode="singleresidue", run_dmfs=True, tert_frust_ndecoys=16))
    assert len(list((output / "shards").glob("group_*/complete.json"))) == 2
    table = _read_results(output)
    scans = _read_results(output, "singleresidue_mutations")
    assert table["Frame"].unique().tolist() == [0, 1, 2]
    assert len(scans) == len(table) * 20
    assert table["FrstIndex"].dtype == np.float32
    assert set(scans["ResidueIndex"]) == set(table["ResidueIndex"])
    assert not list(output.glob("*.done"))
    assert (output / "movie.pdb.frames.log").is_file()
    assert not list(output.rglob("*.pdb"))


def test_mj_binary_output_and_archived_external_shards(peptide, tmp_path):
    """MJ uses the shared pair schema; force preserves readable external results."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    options = dict(energy_function="mj", coefficients=Coefficients(mode="mutational"),
                   shard_output=tmp_path / "external")
    output = _run(top, xtc, tmp_path / "results", **options)
    first = _read_results(output, "mutational")
    assert not first.empty
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "other_results", **options)
    _run(top, xtc, tmp_path / "results", force=True, **options)
    archived = next(output.parent.glob("movie.previous_*"))
    pd.testing.assert_frame_equal(first, _read_results(archived, "mutational"))
    assert list(tmp_path.glob("external.previous_*"))


def test_binary_values_match_model_tensors(peptide, tmp_path, monkeypatch):
    """Float64 calculations are rounded to float32 only when serializing the results."""
    from pytorch_frustratometer.frustratometer import Frustratometer3
    original = Frustratometer3.iter_shard_features
    expected = []

    def capture(self, batch, result):
        """Capture model values independently of the tabular serializer."""
        expected.append(result["singleresidue"].detach().cpu().numpy().reshape(-1))
        for record in original(self, batch, result):
            assert record[1]["FrstIndex"].dtype == result["singleresidue"].dtype
            yield record

    monkeypatch.setattr(Frustratometer3, "iter_shard_features", capture)
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord, peptide.coord + 0.1])
    output = _run(top, xtc, tmp_path / "results")
    assert all(values.dtype == np.float64 for values in expected)
    np.testing.assert_array_equal(_read_results(output)["FrstIndex"].values,
                                  np.concatenate(expected).astype(np.float32))


def test_legacy_text_output_requires_force(peptide, tmp_path):
    """Legacy frame directories are preserved instead of mixed with binary results."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    output = tmp_path / "results" / "movie"
    old_frame = output / f"{frame_name(0)}.done"
    old_frame.mkdir(parents=True)
    (old_frame / "legacy.txt").write_text("old results\n")
    (output / "trajectory.json").write_text(json.dumps({"Schema": 1, "Signature": "legacy"}))
    with pytest.raises(ValueError, match="nonempty"):
        _run(top, xtc, tmp_path / "results")
    _run(top, xtc, tmp_path / "results", force=True)
    archived = next(output.parent.glob("movie.previous_*"))
    assert (archived / old_frame.name / "legacy.txt").read_text() == "old results\n"
    assert not list(output.glob("*.done"))


def test_topology_atom_count_mismatch(peptide, tmp_path):
    """Atom selection cannot hide a topology/XTC count mismatch."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    save_structure(str(top), peptide[:-1])
    with pytest.raises(ValueError, match="Topology has .* atoms but XTC has"):
        _run(top, xtc, tmp_path / "results")


def test_topology_requires_complete_backbone(peptide, tmp_path):
    """Trajectory backbones cannot be silently repaired or partially excluded."""
    incomplete = peptide[~((peptide.res_id == 3) & (peptide.atom_name == "N"))]
    top, _ = _write_inputs(tmp_path, incomplete, [incomplete.coord])
    with pytest.raises(ValueError, match="complete N/CA/C"):
        load_trajectory_topology(top, None, "none")


def test_topology_filtering_preserves_original_atom_indices(peptide, tmp_path):
    """Solvent atoms in the XTC remain accounted for before protein selection."""
    water = struc.AtomArray(1)
    water.coord = np.array([[25., 25., 25.]])
    water.atom_name[:] = "O"
    water.element[:] = "O"
    water.res_name[:] = "HOH"
    water.chain_id[:] = "W"
    water.res_id[:] = 300
    water.hetero[:] = True
    solvated = struc.concatenate([water, peptide])
    solvated.box = peptide.box
    top, _ = _write_inputs(tmp_path, solvated, [solvated.coord])
    topology = load_trajectory_topology(top, None, "unwrap")
    assert topology.atom_count == len(solvated)
    np.testing.assert_array_equal(topology.atom_indices, np.arange(1, len(solvated)))
    assert topology.prot.chain_id_map.tolist() == ["A"]


def test_mmcif_topology_keeps_author_identifiers(peptide, tmp_path):
    """Topology readers retain chain names, author numbers, and insertion codes."""
    peptide.res_id = peptide.res_id + 100
    peptide.ins_code[peptide.res_id == 103] = "A"
    path = tmp_path / "topology.cif"
    save_structure(str(path), peptide)
    topology = load_trajectory_topology(path, None, "none")
    assert topology.residues[2]["Res"] == 103
    assert topology.residues[2]["InsCode"] == "A"


def test_multichain_selection_and_pbc_restriction(peptide, tmp_path):
    """Only selected atoms are analyzed; multichain unwrapping is explicit error."""
    peptide.chain_id[peptide.res_id >= 4] = "B"
    top, _ = _write_inputs(tmp_path, peptide, [peptide.coord])
    with pytest.raises(ValueError, match="one continuous chain"):
        load_trajectory_topology(top, None, "unwrap")
    topology = load_trajectory_topology(top, "B", "unwrap")
    assert topology.prot.chain_id_map.tolist() == ["B"]
    assert [row["Res"] for row in topology.residues] == [4, 5, 6]
    assert not frame_discontinuities(peptide.coord[topology.atom_indices], topology.pairs)


def test_duplicate_atoms_are_rejected(peptide, tmp_path):
    """Ambiguous topology atom identities cannot silently overwrite coordinates."""
    duplicate = struc.concatenate([peptide[:1], peptide])
    top, _ = _write_inputs(tmp_path, duplicate, [duplicate.coord], box=np.eye(3) * 40)
    with pytest.raises(ValueError, match="duplicate atom identities") as error:
        load_trajectory_topology(top, None, "none")
    message = str(error.value)
    assert str(top) in message
    assert "chain 'A', residue 1, insertion code '.', atom 'N'" in message
    records = [(number, line) for number, line in enumerate(top.read_text().splitlines(), 1)
               if line.startswith("ATOM") and line[12:16].strip() == "N"
               and int(line[22:26]) == 1]
    assert len(records) == 2
    for number, line in records:
        assert f"PDB line {number} " in message
        assert line in message


def test_duplicate_hydrogen_names_preserve_xtc_mapping(peptide, tmp_path):
    """Ignored duplicate H names cannot block reading or shift retained coordinates."""
    hydrogens = peptide[:2].copy()
    hydrogens.res_id[:] = 2
    hydrogens.res_name[:] = "ARG"
    hydrogens.atom_name[:] = "H"
    hydrogens.element[:] = "H"
    atoms = struc.concatenate([peptide[peptide.res_id <= 2], hydrogens,
                              peptide[peptide.res_id > 2]])
    atoms.box = peptide.box
    path, trajectory = _write_inputs(tmp_path / "inputs", atoms, [atoms.coord])
    topology = load_trajectory_topology(path, None, "none")
    assert topology.atom_count == len(atoms)
    np.testing.assert_array_equal(topology.atom_indices, np.flatnonzero(atoms.atom_name != "H"))
    assert "H" not in topology.atoms.atom_name
    control_path = tmp_path / "control.pdb"
    save_structure(str(control_path), peptide)
    control = load_trajectory_topology(control_path, None, "none")
    cfg = Coefficients(mode="singleresidue")
    with closing(XTCFile.read_iter(str(trajectory))) as reader:
        coordinates, _, _ = next(reader)
    expected = prepare_frame(control, coordinates[topology.atom_indices], cfg, torch.float64)
    dataset = TrajectoryDataset(trajectory, topology, cfg, tmp_path / "results",
                                dtype=torch.float64, pbc="none")
    with closing(iter(dataset)) as reader:
        frames = list(reader)
    assert len(frames) == 1
    for key in ("aa_type", "atom_positions", "distance", "edge_index"):
        torch.testing.assert_close(frames[0][key], expected[key], rtol=0, atol=0)


def test_duplicate_atoms_in_excluded_hetero_residues_are_ignored(peptide, tmp_path):
    """Excluded standard-name HETATM records do not participate in uniqueness checks."""
    excluded = peptide[:2].copy()
    excluded.res_id[:] = 100
    excluded.res_name[:] = "ALA"
    excluded.atom_name[:] = "CA"
    excluded.hetero[:] = True
    atoms = struc.concatenate([peptide, excluded])
    path = tmp_path / "excluded.pdb"
    save_structure(str(path), atoms)
    topology = load_trajectory_topology(path, None, "none")
    assert len(topology.residues) == 6
    assert topology.atom_count == len(atoms)
    np.testing.assert_array_equal(topology.atom_indices, np.arange(len(peptide)))


def test_duplicate_altloc_diagnostics_after_chain_selection(peptide, tmp_path):
    """Selected atoms retain original source lines and both alternate-location labels."""
    second = peptide.copy()
    second.chain_id[:] = "B"
    atoms = struc.concatenate([peptide, second])
    path = tmp_path / "alternate.pdb"
    save_structure(str(path), atoms)
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines)
                 if line.startswith("ATOM") and line[21] == "B"
                 and int(line[22:26]) == 1 and line[12:16].strip() == "CA")
    original = lines[index]
    lines[index] = original[:16] + "A" + original[17:]
    lines.insert(index + 1, original[:16] + "B" + original[17:])
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="duplicate atom identities") as error:
        load_trajectory_topology(path, "B", "none")
    message = str(error.value)
    assert "chain 'B', residue 1, insertion code '.', atom 'CA'" in message
    for offset, altloc in enumerate(("A", "B")):
        assert f"PDB line {index + offset + 1} " in message
        assert f"altloc='{altloc}'" in message
        assert lines[index + offset] in message


def test_duplicate_identity_in_separate_segments_reports_both_records(peptide, tmp_path):
    """TER boundaries are shown when separate segments reuse the same atom identity."""
    path = tmp_path / "segments.pdb"
    save_structure(str(path), peptide)
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("ATOM"))
    record = lines[index]
    end = next((i for i, line in enumerate(lines) if line.startswith("END")), len(lines))
    lines[end:end] = ["TER", record]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="duplicate atom identities") as error:
        load_trajectory_topology(path, None, "none")
    message = str(error.value)
    assert f"PDB line {index + 1} " in message
    assert f"PDB line {end + 2} " in message
    assert message.count(record) == 2
    assert "segment=" in message


def test_normalized_duplicate_reports_original_pdb_records(peptide, tmp_path):
    """The post-conversion check reports SE/SD source records after MSE normalization."""
    peptide.res_name[peptide.res_id == 1] = "MSE"
    extra = peptide[:2].copy()
    extra.atom_name = np.array(["SE", "SD"])
    extra.element = np.array(["SE", "S"])
    atoms = struc.concatenate([peptide[peptide.res_id == 1], extra, peptide[peptide.res_id != 1]])
    path = tmp_path / "normalized.pdb"
    save_structure(str(path), atoms)
    with pytest.raises(ValueError, match="duplicate atom identities") as error:
        load_trajectory_topology(path, None, "none")
    message = str(error.value)
    assert "atom 'SD'" in message
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.startswith("ATOM") and line[12:16].strip() in ("SE", "SD"):
            assert f"PDB line {number} " in message
            assert line in message


def test_interleaved_chains_with_unique_identities_are_accepted(peptide, tmp_path):
    """Returning to chain A after chain B is not itself a duplicate atom identity."""
    peptide.chain_id[np.isin(peptide.res_id, [3, 4])] = "B"
    path = tmp_path / "interleaved.pdb"
    save_structure(str(path), peptide)
    topology = load_trajectory_topology(path, None, "none")
    assert [row["ChainRes"] for row in topology.residues] == ["A", "A", "B", "B", "A", "A"]
    np.testing.assert_array_equal(topology.atom_indices, np.arange(len(peptide)))
    np.testing.assert_array_equal(topology.atoms.chain_id, peptide.chain_id)


def test_mmcif_duplicate_diagnostics_use_atom_rows(peptide, tmp_path):
    """mmCIF ambiguity identifies source atom rows without inventing PDB line numbers."""
    duplicate = struc.concatenate([peptide[:1], peptide])
    path = tmp_path / "duplicate.cif"
    save_structure(str(path), duplicate)
    with pytest.raises(ValueError, match="duplicate atom identities") as error:
        load_trajectory_topology(path, None, "none")
    message = str(error.value)
    assert str(path) in message
    assert "mmCIF model-one atom row" in message
    assert "PDB line" not in message


def test_missing_box_is_not_silently_ignored(peptide, tmp_path):
    """Unwrapping without a valid box raises instead of using unmodified coordinates."""
    top, _ = _write_inputs(tmp_path, peptide, [peptide.coord])
    topology = load_trajectory_topology(top, None, "unwrap")
    with pytest.raises(ValueError, match="simulation box"):
        prepare_frame_coordinates(topology, peptide.coord, None, "unwrap")


@pytest.mark.parametrize("extension", [".xtc", ".dcd", ".DCD"])
def test_iterator_does_not_read_entire_trajectory(peptide, tmp_path, monkeypatch, extension):
    """Frame iteration must never call the full-trajectory read API."""
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord] * 6,
                             extension=extension)

    def reject_full_read(*args, **kwargs):
        """Fail if implementation changes to an eager trajectory load."""
        pytest.fail("Trajectory must be streamed")

    monkeypatch.setattr(XTCFile, "read", reject_full_read)
    monkeypatch.setattr(DCDFile, "read", reject_full_read)
    topology = load_trajectory_topology(top, None, "none")
    output = tmp_path / "results"
    dataset = TrajectoryDataset(xtc, topology, Coefficients(), output, pbc="none",
                                start=1, stop=6, stride=2)
    with closing(iter(dataset)) as frames:
        for i, item in enumerate(frames):
            assert int(item["frame_index"]) == 1 + i * 2
            dataset.mark_calculated(1 + i * 2, None if extension.lower() == ".dcd"
                                    else float(item["time_ps"]))
    assert dataset.counts["calculated"] == 3


def test_cluster_text_loading_preserves_explicit_order_and_identity(tmp_path):
    """Explicit PDB order is authoritative and residue insertion/chain labels stay unique."""
    from pytorch_frustratometer.analysis.dynamic_clusters import _find_frustration_files, _load_frame
    pd.DataFrame({"Frame": [0, 1, 3], "Name": [frame_name(i) for i in (0, 1, 3)],
                  "Status": ["calculated", "failed", "calculated"]}).to_csv(tmp_path / "frames.tsv", sep="\t", index=False)
    expected = []
    for index in (3, 0):
        name = frame_name(index)
        path = tmp_path / f"{name}.done" / "FrustrationData" / f"{name}.pdb_singleresidue"
        path.parent.mkdir(parents=True)
        pd.DataFrame({"Res": [42, 42, 42], "ChainRes": ["A", "A", "B"], "InsCode": [".", "A", "."],
                      "ResidueIndex": [0, 1, 2], "AA": ["A"] * 3, "FrstIndex": [0.1, 0.2, 0.3]}).to_csv(
                          path, sep="\t", index=False)
        expected.append(path)
    paths = _find_frustration_files(tmp_path, [f"{frame_name(i)}.pdb" for i in (3, 0)], "singleresidue")
    assert paths == expected
    assert _load_frame(paths[0]).index.is_unique


def test_cluster_smoothing_uses_original_frame_spacing():
    """LOWESS retains a linear signal on its real, irregular frame grid."""
    from pytorch_frustratometer.analysis.dynamic_clusters import _lowess_torch
    grid = torch.tensor([0., 1., 2., 10., 11.], dtype=torch.float64)
    values = (grid * 0.25 + 1).unsqueeze(0)
    fitted = _lowess_torch(values, frac=1.0, frame_indices=grid)
    assert torch.allclose(fitted, values, atol=1e-8)
    assert not torch.allclose(_lowess_torch(values, frac=1.0), values, atol=1e-3)


@pytest.mark.parametrize("options", [["--frame-stride", "2"], ["--trajectory-skip-bond-check"]])
def test_cli_rejects_trajectory_flags_without_trajectory(options):
    """Trajectory-only options cannot be silently ignored on static runs."""
    result = CliRunner().invoke(cli, ["run", "-s", "unused.pdb", *options])
    assert result.exit_code != 0
    assert "require --trajectory" in result.output


@pytest.mark.parametrize("options", [
    ["--shard-format", "parquet"],
    ["--shard-rank", "0"],
    ["--shard-world-size", "1"],
    ["--shard-size", "200"],
    ["--shard-size-large", "16"],
    ["--shard-save-structure"],
    ["--shard-save-sidechain-centroid"],
])
def test_cli_requires_shard_output_for_explicit_shard_options(tmp_path, options):
    """Regular structures require shard output even for explicit default options."""
    result = CliRunner().invoke(
        cli, ["run", "-s", "unused.pdb", *options])
    assert result.exit_code == 2
    assert f"{options[0]} require --shard-output DIRECTORY" in result.output


@pytest.mark.parametrize("skip_flag", ["--skip-bond-check", "--trajectory-skip-bond-check"])
def test_cli_skip_bond_check_and_default_pbc_none(peptide, tmp_path, skip_flag):
    """The CLI defaults to none and propagates the explicit bond-check bypass."""
    broken = peptide.coord.copy()
    broken[peptide.res_id == 3] += [4, 0, 0]
    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [broken])
    arguments = ["run", "-s", str(top), "--trajectory", str(xtc), "--mode", "singleresidue",
                 "--accelerator", "cpu", "--devices", "1", "--num-workers", "0"]
    failure = CliRunner().invoke(cli, [*arguments, "-o", str(tmp_path / "checked")])
    assert failure.exit_code != 0
    assert "Invalid frame=0" in failure.output
    assert "Backbone bond-length check failed" in failure.output
    assert "Correct the periodic images" in failure.output
    assert "--trajectory-pbc unwrap" in failure.output
    assert "--skip-bond-check" in failure.output
    success = CliRunner().invoke(cli, [*arguments, "-o", str(tmp_path / "unchecked"),
                                      skip_flag])
    assert success.exit_code == 0, success.output
    metadata = json.loads((tmp_path / "unchecked" / "movie" / "trajectory.json").read_text())
    assert metadata["PBC"] == "none"
    assert metadata["Options"]["skip_bond_check"] is True


@pytest.mark.parametrize("options,message", [
    (["--num-workers", "2"], "--num-workers 0"),
    (["--backbone-method", "modeller"], "complete N/CA/C"),
    (["--compare-to-original"], "reference/completed-PDB"),
    (["--devices", "2"], "single-device"),
    (["--draw-figure"], "does not support --draw-figure"),
    (["--write-pymol"], "does not support --write-pymol"),
    (["--write-mvsj"], "does not support --write-mvsj"),
    (["--render-structure"], "does not support --render-structure"),
    (["--shard-format", "h5native"], "parquet or hdf5"),
    (["--shard-world-size", "2"], "--shard-world-size 1"),
    (["--task-index", "1"], "--task-index 0 and --num-tasks 1"),
    (["--num-tasks", "2"], "--task-index 0 and --num-tasks 1"),
    (["--shard-save-structure"], "does not support --shard-save-structure"),
    (["--shard-save-sidechain-centroid"], "does not support --shard-save-sidechain-centroid"),
    (["--mode", "smooth"], "does not support smooth"),
    (["--scratch-dir", "/tmp"], "--scratch-dir is unsupported"),
    (["--mode", "mutational", "--save-mutations"], "pairwise mutation exports are unsupported"),
])
@pytest.mark.parametrize("custom_shards", [False, True])
def test_cli_rejects_incompatible_flags(peptide, tmp_path, options, message, custom_shards):
    """Unsupported trajectory options fail clearly instead of being ignored."""
    top, xtc = _write_inputs(tmp_path, peptide, [peptide.coord])
    result = CliRunner().invoke(cli, ["run", "-s", str(top), "--trajectory", str(xtc),
                                     "-o", str(tmp_path / "results"),
                                     *(["--shard-output", str(tmp_path / "shards")] if custom_shards else []),
                                     *options])
    assert result.exit_code != 0
    assert message in result.output
def test_trajectory_directory_discovery_and_destinations(tmp_path):
    """Mixed-format batches are sorted, nonrecursive, and have independent shards."""
    from pytorch_frustratometer.trajectory import discover_trajectories, trajectory_destinations
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("b.DCD", "a.xtc", "ignore.txt"):
        (source / name).touch()
    (source / "nested").mkdir()
    (source / "nested" / "c.xtc").touch()
    paths = discover_trajectories(source)
    assert [p.name for p in paths] == ["a.xtc", "b.DCD"]
    assert trajectory_destinations(paths, tmp_path / "out", tmp_path / "shards", False) == [
        tmp_path / "shards/a", tmp_path / "shards/b"]
    (source / "a.dcd").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        discover_trajectories(source)


def test_trajectory_batch_preflights_later_output(tmp_path):
    """A conflict in the final destination fails before earlier outputs are created."""
    from pytorch_frustratometer.trajectory import trajectory_destinations
    occupied = tmp_path / "out/b"
    occupied.mkdir(parents=True)
    (occupied / "existing.txt").touch()
    with pytest.raises(ValueError, match="nonempty"):
        trajectory_destinations([Path("a.xtc"), Path("b.dcd")], tmp_path / "out", None, False)
    assert not (tmp_path / "out/a").exists()


def test_cli_processes_mixed_trajectory_directory(peptide, tmp_path):
    """The CLI calculates XTC and DCD independently against one topology."""
    source = tmp_path / "inputs"
    top, xtc = _write_inputs(source, peptide, [peptide.coord])
    xtc.rename(source / "first.xtc")
    _, dcd = _write_inputs(source, peptide, [peptide.coord], extension=".dcd")
    output = tmp_path / "results"
    result = CliRunner().invoke(cli, ["run", "-s", str(top), "--trajectory", str(source),
        "-o", str(output), "--mode", "singleresidue", "--accelerator", "cpu",
        "--devices", "1", "--num-workers", "0", "--shard-size", "1",
        "--shard-size-large", "200", "--shard-format", "parquet"])
    assert result.exit_code == 0, f"{result.output}: {result.exception!r}"
    for stem in ("first", dcd.stem):
        metadata = json.loads((output / stem / "trajectory.json").read_text())
        assert metadata["Status"] == "complete"
        assert metadata["Counts"]["calculated"] == 1
        assert metadata["ShardDirectory"] == "shards"


@pytest.mark.parametrize("fmt", ["parquet", "hdf5"])
def test_cli_trajectory_options_use_default_shards(peptide, tmp_path, monkeypatch, fmt):
    """Explicit supported options reach the runner without a custom shard path."""
    import pytorch_frustratometer.trajectory as runner

    top, xtc = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    calls = []

    def capture(**kwargs):
        """Record runner options without calculating frames."""
        calls.append(kwargs)
        return kwargs["output_dir"] / kwargs["trajectory"].stem

    monkeypatch.setattr(runner, "run_trajectory", capture)
    output = tmp_path / "results"
    result = CliRunner().invoke(cli, ["run", "-s", str(top), "--trajectory", str(xtc),
        "-o", str(output), "--shard-size", "3", "--shard-size-large", "200",
        "--shard-format", fmt, "--shard-rank", "0", "--shard-world-size", "1"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0]["shard_output"] is None
    assert calls[0]["output_dir"] == output
    assert calls[0]["shard_size"] == 3
    assert calls[0]["shard_size_large"] == 200
    assert calls[0]["shard_format"] == fmt
@pytest.mark.parametrize("options,expected", [
    ([], (2, 1)),
    (["--reproduce-FrustratometeR"], (2, 3)),
    (["--reproduce-FrustratometeR", "--min-seq-sep", "5", "--burial-min-sep", "7"], (5, 7)),
    (["--reproduce-FrustratometeR", "--set", "min_seq_distance=4", "--set", "burial_min_sep=6"], (4, 6)),
])
def test_cli_sequence_separation_defaults_and_preset(peptide, tmp_path, monkeypatch, options, expected):
    """Default and legacy preset separations reach the runner with explicit overrides."""
    import pytorch_frustratometer.trajectory as runner
    from pytorch_frustratometer.coefficients import Coefficients

    assert Coefficients().min_seq_distance == 2
    top, trajectory = _write_inputs(tmp_path / "inputs", peptide, [peptide.coord])
    captured = []

    def capture(**kwargs):
        """Capture resolved settings without calculating trajectory frames."""
        coefficients = kwargs["coefficients"]
        captured.append((coefficients.min_seq_distance, coefficients.burial_min_sep))
        return kwargs["output_dir"] / kwargs["trajectory"].stem

    monkeypatch.setattr(runner, "run_trajectory", capture)
    config = tmp_path / "settings.yaml"
    if "--reproduce-FrustratometeR" in options:
        config.write_text("min_seq_distance: 8\nburial_min_sep: 9\n")
        options = ["--config", str(config), *options]
    result = CliRunner().invoke(cli, ["run", "-s", str(top), "--trajectory", str(trajectory),
                                     "-o", str(tmp_path / "out"), *options])
    assert result.exit_code == 0, result.output
    assert captured == [expected]
