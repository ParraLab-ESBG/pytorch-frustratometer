# XTC and DCD trajectories

## Run a trajectory

Supply one XTC or DCD trajectory and its matching PDB/mmCIF topology. The format is
inferred from the filename extension (case-insensitive). The topology must
contain exactly the trajectory atoms in the same order, including solvent and
hydrogens if present in the trajectory. Preprocessing of the trajectories to remove solvent
and hydrogens atoms is recommended.

```bash
pytorch_frustratometer -s topology.pdb --trajectory trajectory.xtc \
    --chain A --trajectory-pbc unwrap --mode singleresidue \
    --batch-size 4 --num-workers 0 --devices 1 -o results
```

## Run a directory of trajectories

`--trajectory` also accepts a directory containing XTC/DCD files:

```bash
pytorch_frustratometer run -s topology.pdb --trajectory trajectories/ -o results
```

Immediate files are processed sequentially in filename order (no recursion),
using exactly one shared PDB/mmCIF topology. Each trajectory writes to
`results/<trajectory-stem>/`, with independent frame numbering and optional
clustering. Frame-selection and calculation settings apply separately to every
file. Duplicate stems are rejected. Processing stops at the first error, keeping
earlier results. For multiple files, `--shard-output SHARDS` writes each file's
shards under `SHARDS/<trajectory-stem>/`; single-file behavior is unchanged.

## Select frames

By default every frame is analyzed. `--frame-start` (default 0), `--frame-stop`
(exclusive, default end of file), and `--frame-stride` (default 1) select original
zero-based frame indices. Simulation times are retained in picoseconds when supplied
by the reader; unavailable times (including DCD times) remain missing. DCD stride
selection is applied while streaming because Biotite's native DCD step is unsupported.

## Periodic boundaries and topology validation

`--trajectory-pbc unwrap` makes one connected protein whole using each
frame's simulation box. It requires one continuous selected chain and a valid box.
PDB `CONECT` bonds are retained and supplemented with bonds inferred from standard
residue/atom names. Atom filtering remaps bonds to the retained atoms, and bonds
across explicit segment boundaries are excluded. Disconnected topologies fail validation.
`--trajectory-pbc none` (default) applies no periodic-image correction and calculates using
the supplied coordinates. It also permits multichain inputs; correctly imaging
the complex is the user's responsibility. Intact individual chains do not prove
that their relative periodic images are correct.

After PBC handling, each N–CA, CA–C, and expected peptide C–N bond must lie within
**1.2–1.8 Å**, inclusive. Explicit chain/segment boundaries are not treated as
peptide bonds. A frame with any discontinuity or nonfinite protein coordinates is
reported as an error and the run stops immediately; frames are never discarded
to continue processing. The error identifies its original frame index, simulation
time, PBC mode, residues, atom pairs and distances on stderr and in
`results/trajectory/trajectory.pdb.frames.log`.

Discontinuities may be resolved by correcting the protein's periodic images, or
by using `--trajectory-pbc unwrap` for a single connected protein.
Use `--skip-bond-check` (alias `--trajectory-skip-bond-check`) to disable bond-length validation and calculate
all selected finite frames regardless of their backbone bond lengths. This flag
does not disable PBC handling, required-box checks, topology validation, 
or the connectivity requirements of `unwrap`.

Selected protein residues must have complete N/CA/C backbones. Trajectory input
does not perform backbone reconstruction: the default `--backbone-method auto`
and `none` use strict validation, while explicit `ideal`/`modeller` are rejected.
Existing missing-Cβ/O placement is retained and reported. 
Missing/ambiguous topology atoms, invalid boxes for `unwrap`, and decoding errors fail explicitly.
Frames with no residue contacts within the configured cutoff also raise an error.

Supported residue aliases use the existing standard amino-acid mapping for both
frustration and topology connectivity. For example, HID/HIE/HIP/HSD/HSE/HSP are
included as HIS, including the model's standard HIS charge and interaction
parameters. Protonation labels do not introduce separate energy parameters.
Normalization changes only the in-memory topology names, preserving coordinates,
atom order and residue identifiers; genuine chain/segment boundaries still apply.

## Trajectory output

Trajectory frustration results are written only as Parquet (default) or HDF5
(`--shard-format hdf5`). There are no per-frame PDBs, text result tables or combined
TSVs. Shards default to `results/trajectory/shards/`; `--shard-output DIR` overrides
this with a dedicated shard directory. Each mode has its own tables containing
multiple frames and `Trajectory`, original `Frame`, and `Time_ps` columns.
Scientific result columns are stored as float32, independently of the calculation
`--dtype`. Frame indices remain integers and simulation times use float64.
Residue identifiers include zero-based
`ResidueIndex` and `InsCode` (`.` means no insertion); pair tables have identifiers
for both residues. Contacts absent from a frame are absent rows, not zero values.
`frames.tsv` records calculated and failed frames;
`residues.tsv` describes the fixed residue mapping, and `trajectory.json` records
resolved settings and completion status.

`ShardDirectory` is relative to the directory containing `trajectory.json`
(default: `shards`). Move the complete results directory to run clustering and
dynamics plots elsewhere; original topology and trajectory files are not needed.
Custom `--shard-output` directories must retain their relative layout or the JSON
path must be updated. Legacy absolute shard paths select local `shards` instead.
Topology and trajectory paths remain absolute provenance; optional PyMOL output
requires an available topology or `--pymol-structure FILE`.

`--shard-size` controls calculated frames per shard (default 200 for selections
of ≤500 residues); `--shard-size-large` applies above 500 residues (default 16).
The selected residue count is fixed throughout the trajectory. Shard size is
independent of `--batch-size`.
`--shard-rank` and `--shard-world-size` must remain 0 and 1.
Trajectory task splitting is not supported: `--task-index` and `--num-tasks`
must remain 0 and 1. `--shard-save-structure`, `--shard-save-sidechain-centroid`,
and `h5native` output are rejected for trajectories; static inputs retain
the upstream writer capabilities.

All mode files in a shard group are published together under `group_00000000/`,
with a `complete.json` publication record. Runs do not resume: nonempty output or
shard directories require a new directory or `--force`. Force archives
the previous trajectory output directory as `<stem>.previous_<id>`; an external
shard directory is archived separately. Legacy per-frame text results also require
a new directory or `--force`. Failing frames are recorded with status `failed`
and its reason; `trajectory.json` records the failed run and counts.

Trajectory runs accept explicit shard sizes and supported formats without
`--shard-output`: shards default to `<output-dir>/<trajectory-stem>/shards/`.
For regular structure calculations, explicit shard options still require
`--shard-output`. `--shard-size` applies to structures with at most 500 residues;
`--shard-size-large` applies only above 500 residues.

## Read trajectory shards

Read all single-residue Parquet shards as one dataset, for example:

```python
from pathlib import Path
import pandas as pd

root = Path("results/trajectory/shards")
groups = sorted(root.glob("group_*/complete.json"))
results = pd.concat([
    pd.read_parquet(path)
    for marker in groups
    for path in marker.parent.glob("shard_singleresidue_*.parquet")
    if "_mutations_" not in path.name
], ignore_index=True)
```

For HDF5, use `pd.read_hdf(path, key="singleresidue")` on `.h5` shards.
Optional installation extras are also available as `.[parquet]` and `.[hdf5]`.

## Dynamic clustering

For CPU-only dynamic clustering, install the analysis dependencies with
`python -m pip install -e '.[analysis-cpu]'`, then run:

```bash
pytorch_frustratometer clusters TRAJECTORY_RESULTS --device cpu
```

CPU clustering uses `igraph` and `leidenalg`; CUDA clustering uses `nx-cugraph`
from the existing `[analysis]` extra. Backend selection follows `--device` and
backend errors are propagated. Both optimize resolution-controlled modularity,
although their optimizers can produce different partitions. CUDA dispatch is
explicit, so `NX_CUGRAPH_AUTOCONFIG` is not required by this command.
For trajectory results, supply the output directory containing `trajectory.json`,
`frames.tsv`, and committed Parquet/HDF5 shards. Valid frames are selected from
the manifest and ordered numerically by the `Frame` key, independently of shard
names or row order. No ordering file is required or accepted. Arbitrary standalone
Parquet files are not supported by this command.

### Cluster separately calculated PDB frames

For separately calculated PDB frames stored in `.done` directories, an explicit
ordering list is required:

```bash
pytorch_frustratometer clusters PDB_RESULTS --pdb-order-list pdb_order.txt --device cpu
```

Each nonblank line of `pdb_order.txt` names a source PDB path or filename, in the
desired frame order. Its stem identifies
`PDB_RESULTS/<stem>.done/FrustrationData/<stem>.pdb_singleresidue`.
Source PDB contents are not read. Empty lists, duplicate stems, and missing result
files are errors; `.done` folders are never automatically discovered or sorted.

Clustering also accepts individual-PDB Parquet shards from MD frames:
`pytorch_frustratometer clusters SHARD_DIR --pdb-order-list frames.txt`.
List the original PDB paths or filenames in frame order. Their filename stems
must match the shard `entry` stems exactly: missing, extra, duplicate or ambiguous
frames are errors. No original PDB files or `.done` directories are required.

### Visualize clusters

`pytorch_frustratometer clusters RESULTS_DIR` automatically writes the filter
diagnostic (`Filters_plot.png`), the residue network (`cluster_graph.pdf`), and
one dynamics PDF per community under `RESULTS_DIR/DynamicClusters/`. The network
shows the signed PCA-space correlations accepted by the clustering filters.
`cluster_edges.tsv` lists these correlations beside `clusters.tsv`.
For trajectory results, the recorded topology is used to write
`DynamicClusters/cluster_structure.pml`. Supply `--pymol-structure FILE` to use
another PDB/mmCIF or visualize clusters from individual-PDB results. Open the
combined view with `pymol RESULTS_DIR/DynamicClusters/cluster_structure.pml`.
The export copies the topology beside the script as `cluster_topology` with
its original extension. Keep both files together when moving the results.
The numbered selections use the same colors as the network plot.
Use `--no-plots` to save only the tables or `--plot-dir DIRECTORY` to relocate plots.
`run --cluster` also generates both plot types by default.

With `--cluster`, repeat `--image-format` to save each cluster figure in multiple formats.
The standalone `clusters` command accepts the same option, for example
`pytorch_frustratometer clusters RESULTS_DIR --image-format png --image-format svg`.
By default, the filter plot is PNG and the graph and community dynamics plots are PDF.

### Plot the residue filter diagnostic

Plot the dynamic-residue filter diagnostic (all residues, before clustering):

```bash
python -m pytorch_frustratometer.plots.plot_variable_res_filter results/trajectory_stem --output Filters_plot.png
python -m pytorch_frustratometer.plots.plot_variable_res_filter pdb_results --order-list pdb_order.txt --output Filters_plot.pdf
```

Use the trajectory directory containing `trajectory.json`. For individual-PDB
results, the order list contains source PDB paths/names, as for clustering.
Match `--loess-span`, `--min-frst-range`, and `--filt-mean` to the clustering
settings (defaults 0.05, 0.7, 0.15). Red points pass the strict range and inclusive
absolute-mean filters (`abs(mean) >= filt_mean`); zero disables mean exclusion. Gray
points do not. Labels use one-letter amino-acid codes. The plot recomputes the
project's LOWESS statistics; `clusters.tsv` alone is insufficient. By default it
writes `DynamicClusters/Filters_plot.png` inside the results directory.

## Runtime settings and restrictions

Trajectory execution uses a streaming DataLoader and Lightning `Trainer.predict()`
on a single CPU/GPU. Predictions are written incrementally rather than retained in memory.
The progress display counts batches and may show an unknown total; the XTC is not scanned to count frames.
`--batch-size` controls frame batching. Omitted `--num-workers` resolves to 0,
and explicit positive worker
counts or distributed device/strategy settings are rejected. Memory for distance
matrices still scales quadratically with protein length. `--dtype float64` does
not recover precision lost during XTC compression. Existing stochastic decoy
sampling is retained; decoy statistics can vary between runs/batch sizes unless
the applicable reproducible `--use-c-rand` path is used.

AWSEM supports singleresidue, mutational, configurational and all modes. Trajectories exclude smooth mode. `--save-mutations` is supported
only with AWSEM singleresidue mode and writes a binary mutation-scan table.
Pairwise mutation exports are unsupported. MJ supports mutational tables.
PDB exports are disabled unconditionally (`--no-pdb-write` is redundant).
`--draw-figure`, `--write-pymol`, `--write-mvsj`, and `--render-structure` are unsupported.

Shard publication uses temporary directories
on the destination filesystem; nonempty `--scratch-dir` values are rejected.
Reference comparison, `--use-completed-pdb`, `--save-bulk-stats`, and `max_len`
truncation/padding are not supported for trajectories. `--cluster` requires
singleresidue output and uses original frame spacing and chain/insertion-aware
identities, including gaps in the selected frame indices.

## Known issue

Trajectory topologies in PDB format with missing element annotations can fail with ValueError: assignment destination is read-only. This occurs during element inference with altloc="all", which trajectory loading uses to preserve atom indexing. It is unrelated to PBC handling or bond-length validation.

A local workaround is to patch Biotite’s PDBFile.get_structure() to update a writable copy:

```python
elements = atoms.element.copy()
elements[empty_element_mask] = struc.infer_elements(
    atoms.atom_name[empty_element_mask]
)
atoms.set_annotation("element", elements)
```

Replace the existing assignment to atoms.element[empty_element_mask] with this block. Installing this project does not apply the patch; whether newer Biotite releases resolve the issue has not been verified.
Reported in Biotite 1.7.1 and NumPy 1.26.4

[Back to the README](../README.md)
