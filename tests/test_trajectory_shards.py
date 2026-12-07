"""Binary trajectory schema, precision and atomic publication regression tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pytorch_frustratometer.data.shard_formats import _features_to_rows, ParquetShardWriter
from pytorch_frustratometer.data.trajectory_shards import TrajectoryShardWriter, committed_groups


def _features(frame: int) -> dict:
    """Build two residue rows with precise values and ambiguous author numbering."""
    precise = np.array([1.123456789123, 2.987654321987], dtype=np.float64)
    return dict(Trajectory="movie", Frame=frame, Time_ps=frame * 2.5,
                ResidueIndex=np.array([0, 1]), InsCode=np.array([".", "A"]),
                Res=np.array([42, 42]), ChainRes=np.array(["A", "A"]),
                AA=np.array([0, 1], dtype=np.int8), DensityRes=precise.copy(),
                NativeEnergy=precise.copy(), DecoyEnergy=precise.copy(),
                SDEnergy=precise.copy(), FrstIndex=precise.copy(), FrstState=np.array([1, 2]))


def _read_groups(directory: Path, fmt: str) -> pd.DataFrame:
    """Read only committed single-residue tables for either backend."""
    frames = []
    for path, group in committed_groups(directory, "test"):
        for name in group["Tables"]:
            frames.append(pd.read_parquet(path / name) if fmt == "parquet"
                          else pd.read_hdf(path / name, key="singleresidue"))
    return pd.concat(frames, ignore_index=True)


def _pair_features(frame: int, empty: bool = False) -> dict:
    """Build pair rows whose repeated author numbers require insertion-aware indices."""
    features = _features(frame)
    count = 0 if empty else 1
    features["mutational_edge_index"] = np.array([[0], [1]], dtype=np.int64)[:, :count]
    for key, values in {
        "Res1": [42], "Res2": [42], "ChainRes1": ["A"], "ChainRes2": ["A"],
        "AA1": [0], "AA2": [1], "DensityRes1": [1.2], "DensityRes2": [2.3],
        "NativeEnergy": [-1.1], "DecoyEnergy": [0.2], "SDEnergy": [0.8],
        "FrstIndex": [1.625], "FrstState": [2], "Welltype": [0],
    }.items():
        features[f"mutational_{key}"] = np.asarray(values)[:count]
    return features


@pytest.mark.parametrize("fmt,dependency", [("parquet", "pyarrow"), ("hdf5", "tables")])
def test_binary_float32_output_identity_and_partial_shard(tmp_path, fmt, dependency):
    """Both backends store float32 results while retaining frame/time metadata types."""
    pytest.importorskip(dependency)
    committed = []
    writer = TrajectoryShardWriter(tmp_path, "test", fmt, 2,
                                   lambda frame, time: committed.append((frame, time)))
    writer.add("frame0", _features(0), 2)
    assert not committed
    writer.add("frame2", _features(2), 2)
    assert committed == [(0, 0.), (2, 5.)]
    writer.add("frame5", _features(5), 2)
    writer.finalize()
    assert len(committed_groups(tmp_path)) == 2
    table = _read_groups(tmp_path, fmt)
    assert table["Frame"].tolist() == [0, 0, 2, 2, 5, 5]
    assert table["Time_ps"].tolist() == [0., 0., 5., 5., 12.5, 12.5]
    assert table["InsCode"].tolist() == [".", "A"] * 3
    for column in ("DensityRes", "NativeEnergy", "DecoyEnergy", "SDEnergy", "FrstIndex"):
        assert table[column].dtype == np.float32
    assert table["Frame"].dtype == np.int64
    assert table["Time_ps"].dtype == np.float64
    np.testing.assert_array_equal(table["FrstIndex"].values,
                                  np.tile(_features(0)["FrstIndex"].astype(np.float32), 3))
    with pytest.raises(ValueError, match="twice"):
        writer.add("duplicate", _features(2), 2)
    with pytest.raises(ValueError, match="nonempty"):
        TrajectoryShardWriter(tmp_path, "test", fmt, 2, lambda *_: None)
    with pytest.raises(ValueError, match="nonempty"):
        TrajectoryShardWriter(tmp_path, "changed", fmt, 2, lambda *_: None)


def test_interrupted_group_requires_a_new_directory(tmp_path, monkeypatch):
    """Serialization failure leaves no committed data and cannot be silently resumed."""
    pytest.importorskip("pyarrow")
    original = ParquetShardWriter._write_shard

    def interrupt(self, df, path, mode):
        """Simulate interruption after a mode file has reached disk."""
        original(self, df, path, mode)
        raise OSError("simulated write interruption")

    committed = []
    monkeypatch.setattr(ParquetShardWriter, "_write_shard", interrupt)
    writer = TrajectoryShardWriter(tmp_path, "test", "parquet", 1, lambda *args: committed.append(args))
    with pytest.raises(OSError, match="interruption"):
        writer.add("frame0", _features(0), 2)
    assert committed == []
    assert committed_groups(tmp_path) == []
    assert list(tmp_path.glob(".pending_*"))
    monkeypatch.setattr(ParquetShardWriter, "_write_shard", original)
    with pytest.raises(ValueError, match="nonempty"):
        TrajectoryShardWriter(tmp_path, "test", "parquet", 1, lambda *_: None)
    fresh = tmp_path / "fresh"
    writer = TrajectoryShardWriter(fresh, "test", "parquet", 1, lambda *args: committed.append(args))
    writer.add("frame0", _features(0), 2)
    assert committed == [(0, 0.)]
    assert len(_read_groups(fresh, "parquet")) == 2


def test_missing_committed_table_is_an_error(tmp_path):
    """Readers reject published groups whose committed result file is missing."""
    pytest.importorskip("pyarrow")
    writer = TrajectoryShardWriter(tmp_path, "test", "parquet", 1, lambda *_: None)
    writer.add("frame0", _features(0), 2)
    directory, group = committed_groups(tmp_path)[0]
    (directory / group["Tables"][0]).unlink()
    with pytest.raises(ValueError, match="Missing committed"):
        committed_groups(tmp_path)


@pytest.mark.parametrize("fmt,dependency", [("parquet", "pyarrow"), ("hdf5", "tables")])
def test_mutation_scan_identity_and_static_precision(tmp_path, fmt, dependency):
    """Trajectory adapters expand scan identities; upstream conversion stays unchanged."""
    pytest.importorskip(dependency)
    features = _features(3)
    features.update(MutantEnergy=np.ones((2, 20), dtype=np.float64),
                    ScanFrstIndex=np.full((2, 20), 1.123456789123),
                    ScanFrstState=np.zeros((2, 20), dtype=np.int8))
    writer = TrajectoryShardWriter(tmp_path, "test", fmt, 1, lambda *_: None)
    writer.add("scan", features, 2)
    directory, group = committed_groups(tmp_path)[0]
    path = next(directory / name for name in group["Tables"] if "singleresidue_mutations" in name)
    rows = (pd.read_parquet(path) if fmt == "parquet"
            else pd.read_hdf(path, key="singleresidue_mutations"))
    assert rows["ResidueIndex"].tolist() == [0] * 20 + [1] * 20
    assert rows["InsCode"].tolist() == ["."] * 20 + ["A"] * 20
    assert rows["Frame"].tolist() == [3] * 40
    assert rows["ScanFrstIndex"].dtype == np.float32
    assert rows["ScanFrstIndex"].iloc[0] == np.float32(1.123456789123)
    static = {key: value for key, value in _features(0).items()
              if key not in ("Trajectory", "Frame", "Time_ps", "ResidueIndex", "InsCode")}
    result = _features_to_rows("static", static)["singleresidue"]
    assert "Frame" not in result
    assert result["FrstIndex"].dtype == np.float32


@pytest.mark.parametrize("fmt,dependency", [("parquet", "pyarrow"), ("hdf5", "tables")])
def test_pair_identity_and_repair_rows(tmp_path, fmt, dependency):
    """Pair endpoints retain distinct identities; repair rows carry only frame metadata."""
    pytest.importorskip(dependency)
    writer = TrajectoryShardWriter(tmp_path, "test", fmt, 2, lambda *_: None)
    for frame in (0, 3):
        features = _pair_features(frame, empty=frame == 3)
        features.update(repair_log="kept original backbone", repair_map="A:42")
        writer.add(str(frame), features, 2)
    directory, group = committed_groups(tmp_path)[0]
    for mode in ("mutational", "repair"):
        path = next(directory / name for name in group["Tables"] if name.startswith(f"shard_{mode}_"))
        table = pd.read_parquet(path) if fmt == "parquet" else pd.read_hdf(path, key=mode)
        if mode == "mutational":
            assert table["Frame"].tolist() == [0]
            assert table["ResidueIndex1"].tolist() == [0]
            assert table["ResidueIndex2"].tolist() == [1]
            assert table["InsCode1"].tolist() == ["."]
            assert table["InsCode2"].tolist() == ["A"]
        else:
            assert table["Frame"].tolist() == [0, 3]
            assert table["Time_ps"].tolist() == [0., 7.5]
            assert table["repair_log"].tolist() == ["kept original backbone"] * 2
            assert "ResidueIndex" not in table
    assert [frame["Frame"] for frame in group["Frames"]] == [0, 3]


@pytest.mark.parametrize("fmt,dependency", [("parquet", "pyarrow"), ("hdf5", "tables")])
def test_upstream_coefficients_are_embedded(tmp_path, fmt, dependency):
    """Delegated serialization retains upstream's per-file coefficient metadata."""
    pytest.importorskip(dependency)
    from pytorch_frustratometer.coefficients import Coefficients
    coefficients = Coefficients(k_burial=1.234)
    writer = TrajectoryShardWriter(tmp_path, "test", fmt, 1, lambda *_: None,
                                   coefficients=coefficients)
    writer.add("frame0", _features(0), 2)
    directory, group = committed_groups(tmp_path)[0]
    for name in group["Tables"]:
        if fmt == "parquet":
            import pyarrow.parquet as pq
            stored = json.loads(pq.read_schema(directory / name).metadata[b"coefficients"])
        else:
            import h5py
            with h5py.File(directory / name, "r") as handle:
                stored = json.loads(handle.attrs["coefficients"])
        assert stored == coefficients.to_dict()


def test_empty_parquet_pair_schema_is_preserved(tmp_path):
    """An empty table remains readable with typed identity columns after delegation."""
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq
    writer = TrajectoryShardWriter(tmp_path, "test", "parquet", 1, lambda *_: None)
    writer.add("empty", _pair_features(0, empty=True), 2)
    directory, group = committed_groups(tmp_path)[0]
    path = next(directory / name for name in group["Tables"] if name.startswith("shard_mutational_"))
    schema = pq.read_schema(path)
    for name in ("entry", "Trajectory", "ChainRes1", "ChainRes2", "InsCode1", "InsCode2"):
        assert pa.types.is_string(schema.field(name).type)
    assert pa.types.is_int64(schema.field("Frame").type)
    assert pa.types.is_float64(schema.field("Time_ps").type)
    assert pd.read_parquet(path).empty


@pytest.mark.parametrize("problem", ["missing_field", "row_count"])
def test_invalid_frame_records_are_not_published(tmp_path, problem):
    """The adapter rejects incomplete results instead of publishing upstream NaN defaults."""
    pytest.importorskip("pyarrow")
    features = _features(0)
    length = 2
    if problem == "missing_field":
        features.pop("NativeEnergy")
        expected = "Missing scientific field NativeEnergy"
    else:
        length = 3
        expected = "row count mismatch"
    writer = TrajectoryShardWriter(tmp_path, "test", "parquet", 1, lambda *_: None)
    with pytest.raises(ValueError, match=expected):
        writer.add("bad", features, length)
    assert committed_groups(tmp_path) == []


@pytest.mark.parametrize("fmt,dependency", [("parquet", "pyarrow"), ("hdf5", "tables")])
@pytest.mark.parametrize("recorded", ["shards", "/obsolete/results/shards"])
def test_cluster_reader_preserves_frame_gaps(tmp_path, fmt, dependency, recorded, monkeypatch):
    """Numeric frame ordering ignores manifest, shard and physical row order."""
    pytest.importorskip(dependency)
    from pytorch_frustratometer.analysis.dynamic_clusters import _load_trajectory_shards
    original = tmp_path / "original"
    original.mkdir()
    shards = original / "shards"
    writer = TrajectoryShardWriter(shards, "test", fmt, 2, lambda *_: None)
    for frame in (10, 2, 0):
        features = _features(frame)
        features["FrstIndex"] += frame
        writer.add(str(frame), features, 2)
    writer.finalize()
    (original / "trajectory.json").write_text(json.dumps({
        "Schema": 2, "Signature": "test", "ShardDirectory": recorded}))
    pd.DataFrame({"Frame": ["2", "1", "10", "0"],
                  "Status": ["calculated", "failed", "completed", "calculated"],
                  "Name": [f"frame_{frame:012d}" for frame in (2, 1, 10, 0)]}).to_csv(
                      original / "frames.tsv", sep="\t", index=False)
    relocated = tmp_path / "relocated"
    original.rename(relocated)
    monkeypatch.chdir(relocated.parent)
    matrix = _load_trajectory_shards(relocated, "singleresidue")
    assert matrix.columns.tolist() == [0, 2, 10]
    assert matrix.index.tolist() == ["A:42:0", "A:42A:1"]
    for frame in (0, 2, 10):
        np.testing.assert_array_equal(matrix[frame].to_numpy(),
                                      (_features(frame)["FrstIndex"] + frame).astype(np.float32))
