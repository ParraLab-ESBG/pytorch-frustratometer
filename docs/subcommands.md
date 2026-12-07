# Subcommand options

Run a subcommand with `--help` for usage. Pass existing result paths to `plot` and a results directory to `clusters`.

## `index`

Build an entry-to-shard index for an existing shard directory.

```bash
pytorch_frustratometer index --shard-dir shards/ --workers 4
```

| Option | Description |
|--------|-------------|
| `--shard-dir`, `-s` | Required. Directory containing the shards. |
| `--format` | Index format. Choices are `auto` (default), `parquet`, and `hdf5`. |
| `--workers`, `-w` | Number of processes that read shard entries. Defaults to `1`. |

See [Building a shard index](shards.md#building-a-shard-index) for format selection and output filenames.

## `plot`

| Option | Description |
|--------|-------------|
| `--output-dir`, `-o` | Write figures to <output-dir>/<stem>.done/Visualizations. Default: each .done directory's own Visualizations/ (shards require --output-dir). |
| `--mode`, `-m` | Which figures to redraw. Repeatable. Default: all that exist. Mutation-scanning heatmaps are drawn with singleresidue when the _singleresidue_mutations table exists. 'contact-mutations' draws the all-residue summary of mutated contacts (needs .done dirs from run --DMFS). Repeatable. Choices `singleresidue`, `mutational`, `configurational`, `smooth`, `contact-mutations`, `all`. Default `Sentinel.UNSET`. |
| `--image-format` | Figure format(s); may be repeated. Default: png. Repeatable. Default `png`. |
| `--render-structure` | Add PyMOL 3-D structure panels (requires pymol in PATH). For shards, coordinates come from the structure tables written by `run --shard-save-structure`. |
| `--residue` | Draw the per-residue contact figure for this residue, e.g. --residue 45 --residue A:120. Repeatable. Needs DMFS data (run --DMFS). Drawn for every pairwise mode present — restrict with e.g. --mode configurational. The single-residue 20-variant plot is also drawn when a singleresidue scan exists. Repeatable. Default `Sentinel.UNSET`. |
| `--workers`, `-w` | Parallel processes for .done directories. Default `1`. |
| `--task-index` | 0-based job-array index. Default `0`. |
| `--num-tasks` | Total array tasks; splits the .done list. Default `1`. |
| `--verbose`, `-v` | Print each figure path as it is written. |

## `clusters`

| Option | Description |
|--------|-------------|
| `--plots`, `--no-plots` | Generate filter and community dynamics figures. Default `True`. |
| `--format` | Format for all cluster figures. Choices `svg`, `png`, `pdf`. By default the filter plot is PNG and the network and dynamics plots are PDF. |
| `--image-format` | Repeat to write every cluster figure in multiple formats. Use either this option or `--format`. |
| `--pymol-labels`, `--no-pymol-labels` | Label cluster residues in the PyMOL export with translucent backgrounds matching their cluster colors. Enabled by default. |
| `--plot-dir` | Directory for cluster figures. Defaults to the results directory. |
| `--pdb-order-list` | Required for individual-PDB results: one source PDB path/name per line, in frame order. Stems identify .done results under RESULTS_DIR. Not accepted for trajectory shards, which use numeric Frame order. |
| `--output`, `-o` | Output TSV for cluster assignments. Default: <results_dir>/clusters.tsv. |
| `--loess_span` | LOWESS bandwidth fraction. Default `0.05`. |
| `--min_frst_range` | Quantile threshold for per-residue frustration range filter. Default `0.7`. |
| `--filt_mean` | Drop residues with \|mean frustration\| ≤ this value. Default `0.15`. |
| `--n_components` | Number of PCA components to retain. Default `10`. |
| `--min_corr` | Strict correlation cutoff for a graph edge. Default `0.95`. |
| `--corr-mode` | Default `signed` keeps correlations above a nonnegative cutoff or below a negative cutoff. For example, `--min_corr -0.8` keeps correlations below `-0.8`. Use `--corr-mode absolute` to keep either sign when the magnitude exceeds the cutoff. |
| `--leiden_resolution` | Leiden generalized-modularity resolution parameter. Default `1.0`. |
| `--corr_type` | Correlation type for PCA-space similarity. Choices `spearman`, `pearson`. Default `spearman`. |
| `--p_threshold` | Maximum p-value for a graph edge. Default `0.05`. |
| `--device` | Compute device and Leiden backend: cuda uses cuGraph; cpu uses leidenalg. Auto-detects CUDA when omitted. |
| `--seed` | Random seed for PCA and Leiden. Default `42`. |

## `evo run`

| Option | Description |
|--------|-------------|
| `--msa`, `-m` | Aligned MSA (FASTA or Stockholm) or a directory of them (searched recursively), e.g. one file per FunFam. Sequence ids must match the shard entry names. Repeatable. Required. Repeatable. Default `Sentinel.UNSET`. |
| `--shard-dir`, `-s` | Directory of precomputed frustratometer shards (parquet, hdf5 or h5native). |
| `--done-dir`, `-d` | Directory of *.done sub-directories, or a text file listing .done paths (one per line). Repeatable. Used for proteins not found in --shard-dir. Repeatable. Default `Sentinel.UNSET`. |
| `--out-dir`, `-o` | Output directory; one sub-directory per family plus the summary. Default `frustraevo_out`. |
| `--ref`, `-r` | Reference protein: a sequence id, 'auto' (fewest gaps per family), or 'first' (first MSA entry per family). Default: no reference — Num_Ref is the MSA column index and no gap-column filtering is applied. --ref-map overrides per family. |
| `--ref-map` | TSV file with columns family<TAB>ref_id, one per line. Overrides --ref per family. |
| `--batch-size`, `-b` | Families read per pass over the shards. Default `50`. |
| `--max-cells` | Alignment cells (sequences x columns, no padding) per analysis pass; lower to save memory. Default `30000000`. |
| `--cmaps` | Also compute mutational/configurational contact maps. Default `Sentinel.UNSET`. |
| `--no-plots` | Only write the tables. Default `Sentinel.UNSET`. |
| `--overwrite` | Recompute families that already have results. Default `Sentinel.UNSET`. |
| `--format` | Output format: legacy (TSV per family) or parquet (no per-family dirs; writes IC_SingleRes_all.parquet with a Family column). Choices `legacy`, `parquet`. Default `legacy`. |
| `--workers`, `-w` | Run N tasks in parallel on this machine (no scheduler needed); merges at the end. |
| `--structure` | PDB/mmCIF files or directories. Frustration is computed and cached to --output-dir before the evo analysis. Same as `run --structure`. Repeatable. Default `Sentinel.UNSET`. |
| `--output-dir` | Directory for .done outputs from --structure. Defaults to <out-dir>/done/. Same as `run --output-dir`. |
| `--mode` | Frustration mode(s) for --structure inputs (default: singleresidue). Same as `run --mode`. Repeatable. Choices `singleresidue`, `mutational`, `configurational`, `all`. Default `Sentinel.UNSET`. |
| `--force` | Recompute frustration even if .done dirs already exist. Same as `run --force`. |
| `--chain` | Chain(s) to extract from --structure inputs. Same as `run --chain`. Repeatable. |
| `--decoys` | Number of sampled decoys. Same as `run --decoys`. |
| `--cutoff` | Contact distance cutoff in Å. Same as `run --cutoff`. |
| `--min-seq-sep` | Minimum sequence separation for contacts. Same as `run --min-seq-sep`. |
| `--devices` | GPUs to use for frustration computation. Same as `run --devices`. Default `auto`. |
| `--accelerator` | PyTorch Lightning accelerator. Same as `run --accelerator`. Default `auto`. |
| `--strategy` | PyTorch Lightning strategy. Same as `run --strategy`. Default `auto`. |
| `--dtype` | Floating-point precision. Same as `run --dtype`. Choices `float32`, `float64`. Default `float32`. |
| `--num-workers` | DataLoader worker processes. Same as `run --num-workers`. Default `4`. |
| `--config` | YAML coefficients config file. Same as `run --config`. |
| `--set` | Override any Coefficients field. Same as `run --set`. Repeatable. Default `Sentinel.UNSET`. |
| `--backbone-method` | Backbone completion method. Same as `run --backbone-method`. Default `auto`. |
| `--scratch-dir` | Scratch directory for intermediate files. Same as `run --scratch-dir`. |
| `--electrostatics` | Electrostatics control (true/false/K). Same as `run --electrostatics`. |
| `--decoy-distribution` | AA decoy sampling distribution. Same as `run --decoy-distribution`. Choices `sequence`, `sequence_exclude_native`, `pseudocount`, `pseudocount_exclude_native`. |
| `--task-index` | This task's index, 0-based (default: from the scheduler's array variable, else 0). |
| `--num-tasks` | Number of tasks the families are split into (default: from the scheduler, else 1). |

## `evo split`

| Option | Description |
|--------|-------------|
| `--msa`, `-m` | Aligned MSA (FASTA or Stockholm) or a directory of them (searched recursively), e.g. one file per FunFam. Sequence ids must match the shard entry names. Repeatable. Required. Repeatable. Default `Sentinel.UNSET`. |
| `--out-dir`, `-o` | Where to write task_NNNN.ids / task_NNNN.families. Required. Default `Sentinel.UNSET`. |
| `--num-tasks` | Number of tasks (the job-array size). Required. Default `Sentinel.UNSET`. |

## `evo merge`

| Option | Description |
|--------|-------------|
| `--out-dir`, `-o` | Directory with the summary_NNNN.tsv files (and IC_SingleRes_all_NNNN.parquet if --format parquet was used). Required. Default `Sentinel.UNSET`. |

[Back to the README](../README.md)
