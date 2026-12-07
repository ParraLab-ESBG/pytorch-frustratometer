"""Contract: the X→X row of the deep mutational frustration scan is the native residue.

A mutation to the wild-type residue is not a mutation: the mutant structure is the native
structure, so its MutantEnergy equals NativeEnergy exactly and its frustration index must equal
the residue's singleresidue FrstIndex. The scan standardises its 20 columns against
`stats_native` (which carries the glycine water correction globally), so without an explicit
substitution the identity row is standardised against a different decoy background than the
singleresidue file and the two disagree.

Regressions these cover (ParraLab-ESBG/pytorch-frustratometer#2):

- Native glycine was off by up to 0.57 on 1l63 (1.3-1.9 reported on Top7-derived designs).
  `_compute_gly_mutant_fi` returns a virtual-CB value for all 20 slots and its docstring asks
  callers to substitute the native FI at the G→G slot; neither writer did. The only code that
  did was a helper inside tests/test_gly_correction.py, which does not currently collect.
- Every other residue was off by up to 0.049 (19 of 162 positions above 0.01) for the decoy
  background reason above.

Both writers are checked because the model was never wrong -- the bug was in the two output
paths, so a model-level assertion would not have caught it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pytorch_frustratometer.cli import cli

DATA = Path(__file__).parent / "data"
# The written files carry three decimals, so half a unit in the last place is an exact match.
FILE_PRECISION = 5e-4
GLY_IDX = 5


def run_dmfs(out: Path, structure: str, *options: str):
    # -o is required: without it the CLI writes to a timestamped directory in the cwd,
    # which both hides the output from these assertions and litters the repository.
    args = ["run", "-s", str(DATA / f"{structure}.pdb"), "-m", "singleresidue", "--DMFS",
            "-o", str(out), "--decoys", "10", "--accelerator", "cpu", "--num-workers", "0",
            "--no-pdb-write", "--electrostatics", "false", *options]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return result


def identity_rows(out: Path) -> pd.DataFrame:
    """The singleresidue table joined to the scan rows whose mutant equals the wild type."""
    (sr_path,) = out.glob("**/*.pdb_singleresidue")
    (mut_path,) = out.glob("**/*.pdb_singleresidue_mutations")
    sr = pd.read_csv(sr_path, sep=r"\s+").rename(columns=lambda n: n.lstrip("#"))
    mut = pd.read_csv(mut_path, sep=r"\s+").rename(columns=lambda n: n.lstrip("#"))
    identity = mut[mut["AA_native"] == mut["AA_mutant"]]
    merged = sr.merge(identity, on=["Res", "ChainRes"], suffixes=("_sr", "_id"))
    assert len(merged) == len(sr), "every position should have exactly one identity row"
    return merged


@pytest.mark.parametrize("structure", ["1l63", "1r69"])
def test_identity_row_energy_is_the_native_energy(tmp_path: Path, structure: str) -> None:
    """Feature: X→X is not a mutation, so its MutantEnergy is the native energy exactly."""
    run_dmfs(tmp_path, structure)
    rows = identity_rows(tmp_path)
    np.testing.assert_array_equal(rows["MutantEnergy"].to_numpy(), rows["NativeEnergy_id"].to_numpy())


@pytest.mark.parametrize("structure", ["1l63", "1r69"])
def test_identity_row_frustration_matches_singleresidue(tmp_path: Path, structure: str) -> None:
    """Feature: the X→X frustration index equals the residue's singleresidue index, at every position."""
    run_dmfs(tmp_path, structure)
    rows = identity_rows(tmp_path)
    np.testing.assert_allclose(rows["FrstIndex_id"].to_numpy(), rows["FrstIndex_sr"].to_numpy(),
                               atol=FILE_PRECISION)


def test_identity_row_matches_at_native_glycines(tmp_path: Path) -> None:
    """Feature: native glycines are not a special case — the vCB value is not used for G→G.

    Separated from the test above so a glycine-only regression names itself: the virtual-CB
    substitution applies to the 19 real G→X mutations, never to G→G.
    """
    run_dmfs(tmp_path, "1l63", "--burial-min-sep", "12")
    rows = identity_rows(tmp_path)
    glycines = rows[rows["AA"] == "G"]
    assert len(glycines) >= 5, "1l63 should contribute several native glycines"
    np.testing.assert_allclose(glycines["FrstIndex_id"].to_numpy(),
                               glycines["FrstIndex_sr"].to_numpy(), atol=FILE_PRECISION)


def test_real_mutations_are_not_flattened_to_the_native_value(tmp_path: Path) -> None:
    """Feature: only the identity column is substituted — the other 19 stay distinct.

    Guards the obvious wrong fix of overwriting the whole row at a position.
    """
    run_dmfs(tmp_path, "1l63")
    (mut_path,) = tmp_path.glob("**/*.pdb_singleresidue_mutations")
    mut = pd.read_csv(mut_path, sep=r"\s+").rename(columns=lambda n: n.lstrip("#"))
    real = mut[mut["AA_native"] != mut["AA_mutant"]]
    assert len(real) == 19 * mut["Res"].nunique()
    spread = real.groupby("Res")["FrstIndex"].std()
    assert (spread > 1e-3).all(), "the 19 real mutations at a position must not be identical"


def test_shard_identity_column_matches_shard_singleresidue(tmp_path: Path) -> None:
    """Feature: the h5native scan table obeys the same contract as the written text files.

    The shard writer is a separate code path from the text writer and had the same defect, so
    the two are checked independently rather than assuming they share an implementation.
    """
    h5py = pytest.importorskip("h5py")
    shards = tmp_path / "shards"
    run_dmfs(tmp_path / "out", "1l63", "--shard-output", str(shards), "--shard-format", "h5native")
    (shard,) = shards.glob("*.h5native")
    with h5py.File(shard, "r") as handle:
        groups = []
        handle.visit(lambda name: groups.append(name) if name.endswith("/singleresidue_dmfs") else None)
        (group,) = groups
        protein = group.rsplit("/", 1)[0]
        aa = handle[f"{protein}/singleresidue/AA"][:]
        native_fi = handle[f"{protein}/singleresidue/FrstIndex"][:]
        scan = handle[f"{protein}/singleresidue_dmfs/FrstIndex"][:]
    known = np.flatnonzero(aa < 20)          # aa_type 20 is unknown and has no scan column
    assert known.size > 100
    np.testing.assert_allclose(scan[known, aa[known]], native_fi[known], atol=FILE_PRECISION)
    assert (aa[known] == GLY_IDX).sum() >= 5, "the glycine case must be exercised here too"
