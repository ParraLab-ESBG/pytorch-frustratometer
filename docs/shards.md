# Large-scale dataset processing (shards)

For datasets with thousands to millions of structures, writing one `.done/` directory per protein is slow and creates too many small files. The `--shard-output` flag switches to a shard-based output: frustration results are batched and written as compact files to a single directory, which is far more efficient on parallel filesystems (Lustre, GPFS) and downstream ML pipelines.

```bash
# Run on a directory of PDBs, writing parquet shards
pytorch_frustratometer \
    --structure /path/to/pdbs/ \
    --mode singleresidue --mode mutational \
    --shard-output /scratch/shards/ \
    --shard-format parquet \
    --batch-size 8
```

## Shard formats

| Format | Extension | When to use |
|--------|-----------|-------------|
| `parquet` *(default)* | `.parquet` | Best for downstream analysis (pandas, Polars, DuckDB, PyArrow). zstd-compressed, column-oriented. |
| `hdf5` | `.h5` | HDF5 via pandas/PyTables. Requires `pip install tables`. Read with `pd.read_hdf(path, key=mode)`. |
| `h5native` | `.h5native` | Native HDF5 with one group per protein and multidimensional arrays at their native shapes. Read with h5py. |

## Output layout

Parquet and tabular HDF5 shards are split by mode and by a size bucket (proteins ≤ 500 residues go to `normal`; larger proteins go to `large`). A `metadata.json` summary is written on completion.

```
/scratch/shards/
├── shard_singleresidue_normal_0000.parquet   # proteins 1–200
├── shard_singleresidue_normal_0001.parquet   # proteins 201–400
├── shard_singleresidue_large_0000.parquet    # proteins > 500 residues
├── shard_mutational_normal_0000.parquet
├── shard_mutational_large_0000.parquet
├── shard_structure_normal_0000.parquet       # backbone coords (--shard-save-structure)
└── metadata.json
```

With multiple workers the rank is embedded in the filename:

```
shard_singleresidue_normal_rank0_0000.parquet
shard_singleresidue_normal_rank1_0000.parquet
```

## Schema

**`singleresidue`** — one row per residue:

| Column | Type | Description |
|--------|------|-------------|
| `entry` | str | Protein identifier (input filename stem) |
| `Res` | int32 | Residue index (0-based) |
| `ChainRes` | str | Chain + residue label |
| `AA` | int8 | Amino acid index (0–19) |
| `DensityRes` | float32 | Local residue density |
| `NativeEnergy` | float32 | Native sequence energy |
| `DecoyEnergy` | float32 | Mean decoy energy |
| `SDEnergy` | float32 | Standard deviation of decoy energies |
| `FrstIndex` | float32 | Frustration index |
| `FrstState` | int8 | Classification: −1 highly, 0 neutral, 1 minimally frustrated |

**`mutational` and `configurational`** — one row per contact pair:

| Column | Type | Description |
|--------|------|-------------|
| `entry` | str | Protein identifier |
| `Res1`, `Res2` | int32 | Residue indices of the contact pair |
| `ChainRes1`, `ChainRes2` | str | Chain + residue labels |
| `AA1`, `AA2` | int8 | Amino acid indices |
| `DensityRes1`, `DensityRes2` | float32 | Local densities |
| `NativeEnergy` | float32 | Native contact energy |
| `DecoyEnergy` | float32 | Mean decoy contact energy |
| `SDEnergy` | float32 | Std dev of decoy contact energies |
| `Welltype` | int8 | Well type index |
| `FrstIndex` | float32 | Frustration index |
| `FrstState` | int8 | Classification: −1 highly, 0 neutral, 1 minimally frustrated |

For mutation-scan tables and native HDF5 arrays, see the [DMFS schema](frustration-modes.md#dmfs-schema).

## Reading shards

```python
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

shard_dir = Path("/scratch/shards")

# Read all singleresidue shards into one DataFrame
sr = pd.concat(
    [pd.read_parquet(p) for p in sorted(shard_dir.glob("shard_singleresidue_normal_*.parquet"))],
    ignore_index=True,
)
# FrstState: -1 = highly frustrated, 0 = neutral, 1 = minimally frustrated
highly = sr[sr["FrstState"] == -1]
```

## Building a shard index

```bash
python -m pytorch_frustratometer index --shard-dir /scratch/shards/ --format auto --workers 4
```

The index maps entry IDs to relative shard paths. FrustraEvo uses it to open only the shards needed for each batch. `auto` writes `entries_index.h5` for HDF5/H5Native-only inputs and `entries_index.parquet` for Parquet or mixed inputs. If both files exist, FrustraEvo reads the most recently modified one. Rebuild the index after adding or replacing shards.

| Option | Description |
|--------|-------------|
| `--format` | Auto uses HDF5 for HDF5/H5Native shards and Parquet for mixed or Parquet shards. Choices `auto`, `parquet`, `hdf5`. Default `auto`. |
| `--workers`, `-w` | Number of processes to read shard entries. Default `1`. |

## Parallel runs (SLURM / multi-node)

Use `--shard-rank` and `--shard-world-size` to split a large dataset across multiple jobs. Each worker processes a disjoint slice of the input and writes its own shard stream. Rank is embedded in filenames so outputs from all workers coexist in the same directory and can be loaded together.

```bash
# Submit one job per rank
for RANK in 0 1 2 3; do
  sbatch --wrap "pytorch_frustratometer \
      --structure /path/to/pdbs/ \
      --shard-output /scratch/shards/ \
      --shard-rank $RANK --shard-world-size 4"
done
```

[Back to the README](../README.md)
