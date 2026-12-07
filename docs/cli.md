# Command-line usage

```bash
pytorch_frustratometer --structure my_protein.pdb
```

This runs all three standard modes (singleresidue, mutational, configurational) by default.
To request specific modes, pass `--mode` one or more times:

```bash
pytorch_frustratometer -s my_protein.pdb -m configurational -o ./results/
pytorch_frustratometer -s my_protein.pdb -m singleresidue -m smooth -o ./results/
```

Multiple structures or a directory:

```bash
pytorch_frustratometer -s /path/to/pdbs/ -m mutational -m singleresidue -o ./results/
```

Tabular Parquet/HDF5 outputs use one-letter amino-acid codes in `AA`, `AA1`,
`AA2`, `AA_native`, and `AA_mutant` (`X` for unknown). Native HDF5 and PyTorch
tensor shards retain numeric indices. Existing numeric trajectory tables remain
readable for clustering. Cluster TSV output uses one-letter `AA` codes and
preserves chain, insertion code, and internal residue index when available.

## Run options

### Input / output

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--structure` | `-s` | *(required)* | PDB/mmCIF file(s), directory, or text file listing one path per line |
| `--output-dir` | `-o` | `frustratometer_YYYYMMDD_HHMMSS_<pid>/` in cwd | Directory for output files |
| `--mode` | `-m` | `all` | `singleresidue`, `mutational`, `configurational`, `smooth`, or `all`; repeatable; `all` = s+m+c |
| `--chain` | | all chains | Chain(s) to extract, e.g. `--chain A`; repeat to align with multiple `--structure` values |
| `--force` | | | Recompute even if a `<stem>.done/` output directory already exists |
| `--verbose` | `-v` | | Print each output file as it is written |

### Frustration parameters

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--decoys` / `--ndecoys` | `-n` | `100000` | Number of sampled decoys for configurational frustration and `--use-c-rand` runs. Single-residue and mutational frustration are exact. See [Exact single-residue and mutational frustration](frustration-modes.md#exact-single-residue-and-mutational-frustration) |
| `--cutoff` | | `9.5` | Contact distance cutoff in Å |
| `--min-seq-sep` | | `2` | Minimum sequence separation \|i−j\| >= value for a contact to be considered |
| `--burial-min-sep` | | `1` | Minimum sequence separation: a residue pair counts toward burial density when \|i-j\| > value |
| `--decoy-distribution` | | `sequence` | AA decoy sampling strategy — see [Decoy distributions](frustration-modes.md#decoy-distributions) |
| `--electrostatics` | | `true` | `true`/`false` to enable/disable; a single number sets all K values; `K_PP,K_MM,K_PM` sets them individually |

The deprecated `--reproduce-FrustratometeR` preset sets contact separation to 2
and `burial_min_sep` to 3. Explicit separation options and `--set` override this
preset; without it, the normal burial setting is unchanged.

`--min-seq-sep` filters same-chain frustration contacts, independently of density
calculation. Burial and water densities use the full distance matrix, with
same-chain separation strictly greater than `--burial-min-sep` and the existing
spatial cutoff. Cross-chain pairs are eligible regardless of sequence separation.
Thus the two filters are independent: `--min-seq-sep` (default 2) selects contacts
and `--burial-min-sep` (default 1) selects density pairs, so a separation-2 pair
contributes to the density whatever the contact filter is set to.
Correcting this separation of filters
can change densities, energies, and frustration compared with earlier results.

### Output files

| Option | Default | Description |
|--------|---------|-------------|
| `--DMFS` / `--deep-mutational-frustration-scanning` | | Write full per-residue / per-contact mutation energy tables (20 AA × L or 20×20 × E). `--save-mutations` is a backwards-compatible alias. |
| `--write-pymol` | | Write a PyMOL `.pml` colouring script alongside each output file |
| `--write-mvsj` | | Write a [MolViewSpec](https://molviewspec.org) `.mvsj` file for each output |
| `--no-pdb-write` | | Skip writing the per-protein PDB with frustration index in B-factors. Also suppresses the repair log and residue mapping files (see [Output structure](outputs.md#output-structure)) |
| `--shard-output` | | Write results as shards to this directory instead of per-protein `.done/` directories — see [Large-scale dataset processing](shards.md#large-scale-dataset-processing-shards) |
| `--shard-format` | `parquet` | Shard format: `parquet`, `hdf5`, or `h5native` |
| `--shard-rank` | `0` | Worker rank in a multi-process shard run |
| `--shard-world-size` | `1` | Total number of parallel shard workers |
| `--shard-size` | `200` | Proteins per shard for normal-length (≤ 500 residues) proteins |
| `--shard-size-large` | `16` | Proteins per shard for large (> 500 residues) proteins |
| `--shard-save-structure` | | Save backbone atom positions (N, CA, C, CB, O — columns `x_N`/`y_N`/`z_N` … `x_O`/`y_O`/`z_O`) in a `structure` table (parquet/hdf5) or `structure/atom_positions` dataset (h5native) — lets FrustrAI-Fold reload structures without the original PDB files |
| `--shard-save-sidechain-centroid` | | When `--shard-save-structure` is set, also save the sidechain centroid (average of non-backbone heavy atoms) as `x_SC`/`y_SC`/`z_SC` columns or a `sidechain_centroid` tensor |

### Visualization

| Option | Default | Description |
|--------|---------|-------------|
| `--draw-figure` | | Generate frustration plots and NxN contact maps per protein |
| `--image-format` | `png` | Figure format(s); repeat for multiple: `--image-format png --image-format svg` |
| `--render-structure` | | Add a PyMOL 3-D structure panel to figures (requires `pymol` in PATH) |

### Computation

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--dtype` | | `float32` | Floating-point precision (`float32` or `float64`) |
| `--batch-size` | `-b` | `1` | Structures per GPU batch — increase for throughput on large datasets |
| `--num-workers` | | `4` | DataLoader worker processes for parallel structure loading |
| `--devices` | | `auto` | GPUs to use: `auto`, an integer count, or comma-separated IDs (e.g. `0,1`) |
| `--accelerator` | | `auto` | PyTorch Lightning accelerator: `auto`, `gpu`, `cpu`, `tpu` |
| `--strategy` | | `auto` | PyTorch Lightning strategy: `auto`, `ddp`, `ddp_spawn`, `dp` |

### Configuration

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--config` | `-c` | | YAML file with `Coefficients` field overrides (applied before `--set`) |
| `--set` | | | Override any `Coefficients` field inline: `--set k_water=0.5 --set well_rmax="[6.5,9.5]"` |

### Additional run options

| Option | Description |
|--------|-------------|
| `--trajectory` | One XTC or DCD trajectory, inferred from extension; --structure supplies its matching topology. |
| `--trajectory-pbc` | Unwrap one connected protein, or use coordinates unchanged. Default: none. Choices `unwrap`, `none`. Default `none`. |
| `--min-seq-sep`, `--min_seq_dist` | Minimum sequence separation \|i-j\| >= value for a contact to be considered. Default: 3. |
| `--decoy-distribution`, `--decoy_distribution` | AA decoy sampling distribution. "sequence" (default): sample from the protein's own sequence composition. "pseudocount": adds 1 virtual count per AA type so AAs absent from the sequence can still appear as decoys. Append "_exclude_native" to either to reject the native AA at each position. Choices `sequence`, `sequence_exclude_native`, `pseudocount`, `pseudocount_exclude_native`. |
| `--extra-features-module` | h5native only. Dotted import path to a callable, "package.module:function_name", resolved via importlib and passed as shard_formats.make_shard_writer's extra_features_fn. Generic extension point: PTF never imports this itself, so this carries no dependency on whatever it points to (e.g. a downstream model's own feature computation, run inline instead of a separate later pass). See make_shard_writer's own docstring for the callable's signature. |
| `--backbone-method` | Backbone completion method: auto, modeller, or none. Default `auto`. |
| `--energy-function`, `-e` | Energy function. "mj" uses Miyazawa-Jernigan potentials (mutational only). Default: awsem. Choices `awsem`, `mj`. Default `awsem`. |
| `--compare-to-original` | Compare against FrustratometeR reference files and report R². |
| `--wandb` | Enable Weights & Biases logging. |
| `--wandb-project` | WandB project name. Default `frustratometer`. |
| `--wandb-run-name` | WandB run name. Default `frustratometer3_baseline`. |
| `--wandb-offline` | Run WandB in offline mode (sync later with wandb sync). |
| `--reproduce-FrustratometeR` | Sets `min_seq_distance=2` and `burial_min_sep=3`, which reproduces current frustratometeR at its `SeqDist=3` (measured: `DensityRes` and `NativeEnergy` to 5e-4 in all three modes). frustratometeR's `SeqDist` changes the burial density only — its contact filter is fixed at \|i-j\| >= 2 — and it uses `burial_min_sep = SeqDist`, so add `--burial-min-sep 12` to match `SeqDist=12` instead. Explicit separation options and `--set` override the preset. Coupling burial to the contact separation underestimates burial for short loops, so this is for comparison against the R package, not for new analyses. |
| `--burial-min-sep`, `--burial_min_sep` | Minimum sequence separation \|i-j\| > value for a residue pair to count toward the residue density (rho). Default: 1, the AWSEM definition — the local density excludes only the i±1 neighbours — and the right value for new analyses. Set it to 3 or 12 only to reproduce frustratometeR at the corresponding `SeqDist` (see `--reproduce-FrustratometeR`); those values couple burial to the contact separation and underestimate burial for short loops. |

[Back to the README](../README.md)
