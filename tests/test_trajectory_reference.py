"""Compare small trajectories with committed per-frame PDB calculation results.

Only single-residue frustration is evaluated: ten frames of ADK (214 residues)
or Trp-cage (20 residues), on CPU in float32. References used auto backbone
handling. Scientific settings come from the reference Parquet metadata.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from click.testing import CliRunner, Result

from pytorch_frustratometer.cli import cli
from pytorch_frustratometer.data.trajectory_shards import committed_groups


DATA = Path(__file__).parent / "data"
WRAPPED = ("adk_oplsaa", "adk_protein_nowater")
KEYS = ["Frame", "ChainRes", "Res"]
NUMERIC_COLUMNS = ("DensityRes", "NativeEnergy", "DecoyEnergy", "SDEnergy", "FrstIndex")
FRAME_COUNT = 10
RESIDUE_COUNT = 214
RTOL = 1e-4
ATOL = 1e-4
# Biotite and MDAnalysis unwrapping can produce small differences in results.
UNWRAP_ATOL = 1e-2


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread() -> Iterator[None]:
    """Avoid thread-pool overhead for these small matrices and restore prior settings."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _reference_path(dataset: str) -> Path:
    """Locate the committed single-residue reference; missing data is a test failure."""
    path = DATA / "frustration_parquet" / dataset / "shard_singleresidue_normal_0000.parquet"
    if dataset == "trpcage_10":
        path = DATA / "trpcage_frustration_parquet" / path.name
    assert path.is_file(), f"Missing reference fixture: {path}"
    return path


def _run_case(tmp_path: Path, dataset: str, pbc: str,
              skip_bond_check: bool = False,
              trajectory_format: str = "xtc") -> tuple[Result, Path]:
    """Run the real CLI with reference coefficients and isolated temporary outputs."""
    topology = DATA / f"{dataset}.pdb"
    trajectory = DATA / f"{dataset}.{trajectory_format}"
    for path in (topology, trajectory):
        assert path.is_file(), f"Missing trajectory fixture: {path}"
    reference = _reference_path(dataset)
    metadata = pq.read_schema(reference).metadata
    assert metadata and b"coefficients" in metadata, f"Missing coefficients in {reference}"
    coefficients = json.loads(metadata[b"coefficients"])
    coefficients["mode"] = "singleresidue"
    config = tmp_path / "coefficients.json"
    # JSON is accepted by the CLI's YAML configuration reader.
    config.write_text(json.dumps(coefficients), encoding="utf-8")
    output_root = tmp_path / "results"
    arguments = [
        "run", "--structure", str(topology), "--trajectory", str(trajectory),
        "--config", str(config), "--mode", "singleresidue", "--dtype", "float32",
        "--min-seq-sep", "2",
        "--accelerator", "cpu", "--devices", "1", "--num-workers", "0",
        "--batch-size", "1", "--frame-start", "0", "--frame-stop", str(FRAME_COUNT),
        "--frame-stride", "1", "--trajectory-pbc", pbc, "--shard-format", "parquet",
        "--shard-output", str(output_root / dataset / "shards"),
        "--output-dir", str(output_root),
    ]
    if skip_bond_check:
        arguments.append("--trajectory-skip-bond-check")
    return CliRunner().invoke(cli, arguments), output_root / dataset


def _read_trajectory_results(output: Path) -> pd.DataFrame:
    """Read only single-residue files belonging to successfully committed groups."""
    metadata = json.loads((output / "trajectory.json").read_text(encoding="utf-8"))
    assert metadata["Status"] == "complete", f"Trajectory did not complete: {metadata}"
    tables = []
    for directory, group in committed_groups(output / metadata["ShardDirectory"], metadata["Signature"]):
        assert group["Format"] == "parquet"
        for name in group["Tables"]:
            if name.startswith(("shard_singleresidue_normal_", "shard_singleresidue_large_")):
                tables.append(pd.read_parquet(directory / name))
    assert tables, f"No committed single-residue results at {output}"
    return pd.concat(tables, ignore_index=True)


def _read_reference(dataset: str) -> pd.DataFrame:
    """Recover original frame indices from reference entries named <dataset>_mNNNN.pdb."""
    table = pd.read_parquet(_reference_path(dataset))
    stems = table["entry"].map(lambda entry: Path(entry).stem)
    frames = stems.str.extract(rf"^{re.escape(dataset)}_m(\d{{4}})$", expand=False)
    assert frames.notna().all(), f"Unexpected reference frame names for {dataset}: {stems.unique()}"
    table["Frame"] = frames.astype(np.int64)
    return table


def _compare_results(dataset: str, actual: pd.DataFrame, reference: pd.DataFrame,
                     residue_count: int = RESIDUE_COUNT, *, atol: float = ATOL) -> None:
    """Match identities/states exactly and compare finite values with explicit tolerance."""
    ordered = []
    for label, table in (("trajectory", actual), ("reference", reference)):
        assert not table.duplicated(KEYS).any(), f"{dataset}: duplicate {label} frame/residue keys"
        assert set(table["Frame"].unique()) == set(range(FRAME_COUNT)), (
            f"{dataset}: unexpected {label} frame indices")
        counts = table.groupby("Frame").size().sort_index()
        assert (counts == residue_count).all(), f"{dataset}: {label} residue counts: {counts.to_dict()}"
        ordered.append(table.sort_values(KEYS).reset_index(drop=True))
    actual, reference = ordered
    from pytorch_frustratometer.data.shard_formats import amino_acid_letters
    for table in (actual, reference):
        table["AA"] = amino_acid_letters(table["AA"])
    np.testing.assert_array_equal(actual[KEYS].to_numpy(), reference[KEYS].to_numpy(),
                                  err_msg=f"{dataset}: frame/chain/residue identities differ")
    for column in ("AA", "FrstState", *NUMERIC_COLUMNS):
        actual_values = actual[column].to_numpy()
        expected_values = reference[column].to_numpy()
        if column in NUMERIC_COLUMNS:
            matches = (np.isfinite(actual_values) & np.isfinite(expected_values)
                       & np.isclose(actual_values, expected_values, rtol=RTOL, atol=atol,
                                    equal_nan=False))
        else:
            matches = actual_values == expected_values
        mismatches = np.flatnonzero(~matches)
        if len(mismatches):
            index = int(mismatches[0])
            identity = tuple(actual.loc[index, KEYS])
            pytest.fail(f"{dataset}: {column} differs at (Frame, ChainRes, Res)={identity}: "
                        f"trajectory={actual_values[index]!r}, reference={expected_values[index]!r}; "
                        f"rtol={RTOL}, atol={atol}")


@pytest.mark.parametrize("dataset", WRAPPED)
@pytest.mark.parametrize("trajectory_format", ["xtc", "dcd"])
def test_wrapped_trajectory_requires_bond_check_bypass(tmp_path, dataset, trajectory_format):
    """Wrapped coordinates must fail specifically on bond lengths with PBC mode none."""
    result, output = _run_case(tmp_path, dataset, pbc="none",
                               trajectory_format=trajectory_format)
    assert result.exit_code != 0, f"{dataset}: expected a bond-length error"
    for detail in ("Invalid frame=", "distance=", "allowed 1.2–1.8"):
        assert detail in result.output, f"{dataset}: wrong failure: {result.output}"
    metadata = json.loads((output / "trajectory.json").read_text(encoding="utf-8"))
    assert metadata["Status"] == "failed"
    assert metadata["Counts"]["failed"] == 1
    frames = pd.read_csv(output / "frames.tsv", sep="\t")
    failed = frames[frames["Status"] == "failed"]
    assert len(failed) == 1
    assert "distance=" in failed.iloc[0]["Reason"]


@pytest.mark.parametrize("dataset,pbc,skip_bond_check", [
    ("adk_oplsaa", "none", True),
    ("adk_protein_nowater", "none", True),
    ("adk_protein_noPBC", "unwrap", False),
])
@pytest.mark.parametrize("trajectory_format", ["xtc", "dcd"])
def test_trajectory_matches_individual_frame_references(tmp_path, dataset, pbc, skip_bond_check,
                                                       trajectory_format):
    """Ten XTC or DCD frames reproduce their single-PDB reference results."""
    result, output = _run_case(tmp_path, dataset, pbc, skip_bond_check,
                               trajectory_format=trajectory_format)
    assert result.exit_code == 0, f"{dataset}: {result.output}\nException: {result.exception!r}"
    frames = pd.read_csv(output / "frames.tsv", sep="\t")
    assert frames["Frame"].tolist() == list(range(FRAME_COUNT))
    assert frames["Status"].tolist() == ["calculated"] * FRAME_COUNT
    _compare_results(dataset, _read_trajectory_results(output), _read_reference(dataset),
                     atol=UNWRAP_ATOL if pbc == "unwrap" else ATOL)


def test_trpcage_matches_individual_frame_references(tmp_path: Path) -> None:
    """Compare all ten Trp-cage frames using their supplied wrapped geometry."""
    dataset = "trpcage_10"
    # The fixture has a wrapped backbone bond; preserve the exported-PDB geometry.
    result, output = _run_case(tmp_path, dataset, pbc="none", skip_bond_check=True)
    assert result.exit_code == 0, f"{dataset}: {result.output}\nException: {result.exception!r}"
    frames = pd.read_csv(output / "frames.tsv", sep="\t")
    assert frames["Frame"].tolist() == list(range(FRAME_COUNT))
    assert frames["Status"].tolist() == ["calculated"] * FRAME_COUNT
    _compare_results(dataset, _read_trajectory_results(output), _read_reference(dataset),
                     residue_count=20)
