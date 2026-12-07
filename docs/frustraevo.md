# FrustraEvo — evolutionary frustration conservation

> **Experimental.** The PyTorch Frustratometer implementation of FrustraEvo is under active development and has had limited testing. Use the original FrustraEvo for research analyses and results you intend to rely on.

FrustraEvo computes per-residue frustration conservation across a protein family. Given a multiple sequence alignment (MSA) whose sequence IDs match the entry names in precomputed frustration shards, it calculates the frequency of each frustration state (MIN / NEU / MAX) across the alignment columns and reports a Shannon information content (FrustIC) measuring how strongly that frustration state is conserved.

> **Reference column**: Residue numbers in the output (`Num_Ref`) refer to a chosen reference sequence. Columns that are gaps in the reference are excluded from the output. Without `--ref`, columns are numbered by MSA position and no gap filtering is applied.

## Quick start — from PDB files

The simplest path: pass PDB files (or a directory) directly to `evo run` with `--structure`. Frustration is computed on the fly and the conservation analysis runs immediately.

```bash
# One MSA, structures computed on the fly
pytorch_frustratometer evo run \
    --msa family.fasta \
    --structure /path/to/pdbs/ \
    --ref native_id \
    --out-dir evo_out/
```

Sequence IDs in the MSA must match the stems of the PDB files (e.g. `1abc` matches `1abc.pdb`).

## From a PDB list to family conservation

Compute frustration once for all structures, then reuse the shards for any family whose members are in that dataset.

1. **Write a PDB list.** Put one structure path per line in `pdbs.txt`. Absolute paths let you run the same list from another working directory.

   ```text
   /scratch/pdbs/domain_001.pdb
   /scratch/pdbs/domain_002.pdb
   ```

2. **Compute single-residue frustration and save it as shards.**

   ```bash
   pytorch_frustratometer run \
       --structure pdbs.txt \
       --mode singleresidue \
       --shard-output /scratch/frustration_shards/ \
       --shard-format h5native
   ```

3. **Build the shard index after the shard run finishes.** FrustraEvo uses this entry-to-shard mapping to find the files it needs for each batch.

   ```bash
   pytorch_frustratometer index \
       --shard-dir /scratch/frustration_shards/ \
       --workers 4
   ```

4. **Compute conservation for the family alignments.** Pass a directory with one MSA per family, or pass a text file listing one MSA path per line.

   ```bash
   pytorch_frustratometer evo run \
       --msa /scratch/family_msas/ \
       --shard-dir /scratch/frustration_shards/ \
       --ref auto \
       --out-dir /scratch/evo_out/ \
       --format parquet
   ```

Each MSA sequence ID must match its PDB filename stem, and its ungapped sequence must match the sequence stored in the shards. Check `summary.tsv` for each family's `status`, `n_sequences`, and `n_used`. The combined conservation scores are written to `IC_SingleRes_all.parquet`.

## From precomputed shards

If you have already run `pytorch_frustratometer --shard-output ...` on your dataset, point `--shard-dir` at the shard directory instead:

```bash
pytorch_frustratometer evo run \
    --msa family.fasta \
    --shard-dir /scratch/shards/ \
    --ref native_id \
    --out-dir evo_out/
```

Multiple MSA files or a directory of MSAs (one file per family) are both accepted:

```bash
# Directory of per-family FASTA files
pytorch_frustratometer evo run \
    --msa /path/to/msas/ \
    --shard-dir /scratch/shards/ \
    --ref auto \
    --out-dir evo_out/ \
    --format parquet
```

`--ref auto` picks the sequence with the fewest gaps as the reference for each family.

## Output

Two formats are available with `--format`:

| Format | Files written | When to use |
|--------|--------------|-------------|
| `legacy` *(default)* | Per-family `IC_SingleRes.tsv`, `SeqIC.tsv`, `Equivalences.tsv.gz`, optional figures, and contact tables with `--cmaps` | Compatible with FrustratometeR downstream tools |
| `parquet` | `IC_SingleRes_all.parquet` with a `Family` column | Fast cross-family analysis with pandas / Polars |

Both formats write `summary.tsv`. Parquet output contains only the combined single-residue conservation table.

**Single-residue conservation columns** (Parquet also includes `Family`):

| Column | Description |
|--------|-------------|
| `Num_Ref` | Residue number in the reference sequence (1-based) |
| `pMin`, `pNeu`, `pMax` | Fraction of aligned sequences in each frustration state |
| `CantMin`, `CantNeu`, `CantMax` | Count of sequences in each state |
| `ICMin`, `ICNeu`, `ICMax` | Per-state Shannon information content |
| `ICTot` | Total information content — **FrustIC**; values > 0.5 indicate conserved frustration |
| `FrustrationState` | Majority state at this position (`MIN`, `NEU`, or `MAX`) |

A position is considered to have conserved frustration when `ICTot > 0.5`.

## Reading the parquet output

```python
import pandas as pd

ic = pd.read_parquet("evo_out/IC_SingleRes_all.parquet")

# Conserved positions (FrustIC > 0.5) for one family
fam = ic[ic["Family"] == "FrustraEvo_1abc"]
conserved = fam[fam["ICTot"] > 0.5]

# Fraction of conserved minimally-frustrated positions
frac_min = (conserved["FrustrationState"] == "MIN").mean()
```

## Multiple families in parallel (SLURM)

For large datasets with many families, split the work across a job array:

```bash
# 1. Pre-split families into per-task ID files
pytorch_frustratometer evo split \
    --msa /path/to/msas/ \
    --out-dir evo_tasks/ \
    --num-tasks 64

# 2. Submit a job array (each task reads its own slice)
sbatch --array=0-63 run_evo_task.sh
```

`run_evo_task.sh`:

```bash
#!/bin/bash
#SBATCH --array=0-63
pytorch_frustratometer evo run \
    --msa /path/to/msas/ \
    --shard-dir /scratch/shards/ \
    --ref auto \
    --out-dir evo_out/ \
    --format parquet \
    --task-index $SLURM_ARRAY_TASK_ID \
    --num-tasks 64
```

```bash
# 3. Merge per-task parquets into one file
pytorch_frustratometer evo merge --out-dir evo_out/
```

Alternatively, run parallel tasks on one machine with `--workers N`:

```bash
pytorch_frustratometer evo run \
    --msa /path/to/msas/ \
    --shard-dir /scratch/shards/ \
    --ref auto \
    --out-dir evo_out/ \
    --format parquet \
    --workers 8
```

[Back to the README](../README.md)
