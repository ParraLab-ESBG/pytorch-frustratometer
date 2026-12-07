"""``evo`` subcommand: frustration conservation for protein families.

Registered as a subcommand of the pytorch_frustratometer CLI:
    python -m pytorch_frustratometer evo run   --shards ... --msas ...
    python -m pytorch_frustratometer evo        --shards ... --msas ...   (run is the default)
    python -m pytorch_frustratometer evo split  --msas ... --num-tasks N --out-dir ...
    python -m pytorch_frustratometer evo merge  --out-dir ...

Also runnable standalone:
    python -m pytorch_frustratometer.evo ...
"""
import os
import sys
from pathlib import Path

import click

from .msa import find_msas, partition, read_msa

MSA_OPTION = click.option(
    "--msa", "-m", "msas", required=True, multiple=True, type=click.Path(exists=True),
    help="Aligned MSA (FASTA or Stockholm) or a directory of them (searched recursively), e.g. one file "
         "per FunFam. Sequence ids must match the shard entry names. Repeatable.")
TASKS_OPTIONS = (
    click.option("--task-index", type=int, default=None,
                 help="This task's index, 0-based (default: from the scheduler's array variable, else 0)."),
    click.option("--num-tasks", type=int, default=None,
                 help="Number of tasks the families are split into (default: from the scheduler, else 1)."),
)

# (variable, value of the first task) for common array-job schedulers
_INDEX_VARIABLES = (
    ("FRUSTRAEVO_TASK_INDEX", 0), ("SLURM_ARRAY_TASK_ID", None), ("PBS_ARRAY_INDEX", 0),
    ("SGE_TASK_ID", 1), ("LSB_JOBINDEX", 1), ("AWS_BATCH_JOB_ARRAY_INDEX", 0),
)
_COUNT_VARIABLES = ("FRUSTRAEVO_NUM_TASKS", "SLURM_ARRAY_TASK_COUNT")


def _with(options):
    def decorate(command):
        for option in reversed(options):
            command = option(command)
        return command
    return decorate


# Options mirroring `run` exactly (same long-form names) for on-the-fly frustration computation.
# Note: --batch-size and -s/-m/-o are already used by evo for different purposes, so those short
# forms are omitted here; --batch-size (GPU batch) is fixed at its run default (1).
_FRUST_MODES = ["singleresidue", "mutational", "configurational", "all"]
STRUCT_OPTIONS = (
    click.option("--structure", "structures", multiple=True, type=click.Path(exists=True),
                 help="PDB/mmCIF files or directories. Frustration is computed and cached to "
                      "--output-dir before the evo analysis. Same as `run --structure`."),
    click.option("--output-dir", default=None, type=click.Path(),
                 help="Directory for .done outputs from --structure. Defaults to <out-dir>/done/. "
                      "Same as `run --output-dir`."),
    click.option("--mode", "frust_mode", multiple=True,
                 type=click.Choice(_FRUST_MODES, case_sensitive=False),
                 help="Frustration mode(s) for --structure inputs (default: singleresidue). "
                      "Same as `run --mode`."),
    click.option("--force", is_flag=True, default=False,
                 help="Recompute frustration even if .done dirs already exist. Same as `run --force`."),
    click.option("--chain", "chain_id", multiple=True, default=(),
                 help="Chain(s) to extract from --structure inputs. Same as `run --chain`."),
    click.option("--decoys", default=None, type=int,
                 help="Number of sampled decoys. Same as `run --decoys`."),
    click.option("--cutoff", default=None, type=float,
                 help="Contact distance cutoff in Å. Same as `run --cutoff`."),
    click.option("--min-seq-sep", default=None, type=int,
                 help="Minimum sequence separation for contacts. Same as `run --min-seq-sep`."),
    click.option("--devices", default="auto",
                 help="GPUs to use for frustration computation. Same as `run --devices`."),
    click.option("--accelerator", default="auto",
                 help="PyTorch Lightning accelerator. Same as `run --accelerator`."),
    click.option("--strategy", default="auto",
                 help="PyTorch Lightning strategy. Same as `run --strategy`."),
    click.option("--dtype", default="float32", type=click.Choice(["float32", "float64"]),
                 help="Floating-point precision. Same as `run --dtype`."),
    click.option("--num-workers", default=4, type=int,
                 help="DataLoader worker processes. Same as `run --num-workers`."),
    click.option("--config", "frust_config", default=None, type=click.Path(exists=True),
                 help="YAML coefficients config file. Same as `run --config`."),
    click.option("--set", "frust_overrides", multiple=True, metavar="KEY=VALUE",
                 help="Override any Coefficients field. Same as `run --set`."),
    click.option("--backbone-method", default="auto",
                 help="Backbone completion method. Same as `run --backbone-method`."),
    click.option("--scratch-dir", default=None,
                 help="Scratch directory for intermediate files. Same as `run --scratch-dir`."),
    click.option("--electrostatics", default=None,
                 help="Electrostatics control (true/false/K). Same as `run --electrostatics`."),
    click.option("--decoy-distribution", default=None,
                 type=click.Choice(["sequence", "sequence_exclude_native",
                                    "pseudocount", "pseudocount_exclude_native"],
                                   case_sensitive=False),
                 help="AA decoy sampling distribution. Same as `run --decoy-distribution`."),
)


def _compute_structures(structures, output_dir, frust_mode, force, chain_id, decoys, cutoff,
                        min_seq_sep, devices, accelerator, strategy, dtype, num_workers,
                        frust_config, frust_overrides, backbone_method, scratch_dir,
                        electrostatics, decoy_distribution):
    """Invoke `run` as a subprocess for the given PDB files/dirs, writing .done dirs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pytorch_frustratometer", "run",
           "--output-dir", str(output_dir), "--no-pdb-write"]
    for s in structures:
        cmd += ["--structure", str(s)]
    for m in (frust_mode or ("singleresidue",)):
        cmd += ["--mode", m]
    if force:
        cmd.append("--force")
    for c in chain_id:
        cmd += ["--chain", c]
    if decoys is not None:
        cmd += ["--decoys", str(decoys)]
    if cutoff is not None:
        cmd += ["--cutoff", str(cutoff)]
    if min_seq_sep is not None:
        cmd += ["--min-seq-sep", str(min_seq_sep)]
    cmd += ["--devices", devices, "--accelerator", accelerator,
            "--strategy", strategy, "--dtype", dtype, "--num-workers", str(num_workers)]
    if frust_config:
        cmd += ["--config", frust_config]
    for kv in frust_overrides:
        cmd += ["--set", kv]
    if backbone_method != "auto":
        cmd += ["--backbone-method", backbone_method]
    if scratch_dir:
        cmd += ["--scratch-dir", scratch_dir]
    if electrostatics is not None:
        cmd += ["--electrostatics", electrostatics]
    if decoy_distribution:
        cmd += ["--decoy-distribution", decoy_distribution]
    import subprocess
    subprocess.run(cmd, check=True)


def _task(task_index, num_tasks):
    """Resolve (task index, number of tasks) from the options or the scheduler environment."""
    if num_tasks is None:
        num_tasks = next((int(os.environ[v]) for v in _COUNT_VARIABLES if v in os.environ), 1)
    if task_index is None:
        task_index = 0
        for variable, first in _INDEX_VARIABLES:
            if variable in os.environ:
                if first is None:  # Slurm: arrays may start anywhere
                    first = int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
                task_index = int(os.environ[variable]) - first
                break
    if not 0 <= task_index < num_tasks:
        raise click.UsageError("task index %d is outside 0..%d" % (task_index, num_tasks - 1))
    return task_index, num_tasks


def _named(msas):
    from .batch import unique_names

    paths = find_msas(msas)
    if not paths:
        raise click.UsageError("no alignment files found")
    return list(zip(unique_names(paths), paths))


class _DefaultRunGroup(click.Group):
    """Forward bare 'evo' invocations (no subcommand) to 'run'."""

    def parse_args(self, ctx, args):
        _help_flags = {"--help", "-h"}
        if args and args[0] not in self.commands and args[0] not in _help_flags:
            args.insert(0, "run")
        return super().parse_args(ctx, args)


@click.group(name="evo", cls=_DefaultRunGroup)
def evo():
    """Experimental frustration logos and conservation tables for protein families.

    This implementation is under active development and has had limited testing.
    Use the original FrustraEvo for research analyses.
    """


@evo.command()
@MSA_OPTION
@click.option("--shard-dir", "-s", default=None, type=click.Path(exists=True, file_okay=False),
              help="Directory of precomputed frustratometer shards (parquet, hdf5 or h5native).")
@click.option("--done-dir", "-d", "done_dirs", multiple=True, type=click.Path(exists=True),
              help="Directory of *.done sub-directories, or a text file listing .done paths "
                   "(one per line). Repeatable. Used for proteins not found in --shard-dir.")
@click.option("--out-dir", "-o", default="frustraevo_out", show_default=True,
              help="Output directory; one sub-directory per family plus the summary.")
@click.option("--ref", "-r", default=None,
              help="Reference protein: a sequence id, 'auto' (fewest gaps per family), or 'first' "
                   "(first MSA entry per family). Default: no reference — Num_Ref is the MSA column "
                   "index and no gap-column filtering is applied. --ref-map overrides per family.")
@click.option("--ref-map", default=None, type=click.Path(exists=True),
              help="TSV file with columns family<TAB>ref_id, one per line. Overrides --ref per family.")
@click.option("--batch-size", "-b", default=50, show_default=True, help="Families read per pass over the shards.")
@click.option("--max-cells", default=30_000_000, show_default=True,
              help="Alignment cells (sequences x columns, no padding) per analysis pass; lower to save memory.")
@click.option("--cmaps", is_flag=True, help="Also compute mutational/configurational contact maps.")
@click.option("--no-plots", is_flag=True, help="Only write the tables.")
@click.option("--overwrite", is_flag=True, help="Recompute families that already have results.")
@click.option("--format", "fmt", type=click.Choice(["legacy", "parquet"]), default="legacy", show_default=True,
              help="Output format: legacy (TSV per family) or parquet (no per-family dirs; "
                   "writes IC_SingleRes_all.parquet with a Family column).")
@click.option("--workers", "-w", type=int, default=None,
              help="Run N tasks in parallel on this machine (no scheduler needed); merges at the end.")
@_with(STRUCT_OPTIONS)
@_with(TASKS_OPTIONS)
def run(msas, shard_dir, done_dirs, out_dir, ref, ref_map, fmt, batch_size, max_cells, cmaps,
        no_plots, overwrite, workers, task_index, num_tasks,
        structures, output_dir, frust_mode, force, chain_id, decoys, cutoff, min_seq_sep,
        devices, accelerator, strategy, dtype, num_workers, frust_config, frust_overrides,
        backbone_method, scratch_dir, electrostatics, decoy_distribution):
    """Analyse the families of this task (all of them without a job array).

    This experimental implementation is under active development and has had
    limited testing. Use the original FrustraEvo for research analyses.

    Frustration data can come from shard files (--shard-dir), legacy FrustratometeR .done
    directories (--done-dir), PDB/mmCIF files (--structure), or any combination.

    Any scheduler works: run one process per task with ``--task-index I --num-tasks N`` (or let it
    read the array variable), then ``evo merge``.  Without a scheduler use ``--workers``.
    """
    if not shard_dir and not done_dirs and not structures:
        raise click.UsageError("at least one of --shard-dir, --done-dir, or --structure is required")
    parsed_ref_map = None
    if ref_map:
        parsed_ref_map = {}
        for line in open(ref_map):
            line = line.strip()
            if line and "\t" in line:
                fam, ref_id = line.split("\t", 1)
                parsed_ref_map[fam.strip()] = ref_id.strip()
    struct_kwargs = dict(frust_mode=frust_mode, force=force, chain_id=chain_id, decoys=decoys,
                         cutoff=cutoff, min_seq_sep=min_seq_sep, devices=devices,
                         accelerator=accelerator, strategy=strategy, dtype=dtype,
                         num_workers=num_workers, frust_config=frust_config,
                         frust_overrides=frust_overrides, backbone_method=backbone_method,
                         scratch_dir=scratch_dir, electrostatics=electrostatics,
                         decoy_distribution=decoy_distribution)
    options = dict(msas=msas, shard_dir=shard_dir, done_dirs=done_dirs, out_dir=out_dir, ref=ref,
                   ref_map=parsed_ref_map, fmt=fmt, batch_size=batch_size, max_cells=max_cells,
                   cmaps=cmaps, no_plots=no_plots, overwrite=overwrite,
                   structures=structures, output_dir=output_dir, **struct_kwargs)
    if workers and workers > 1:
        if task_index is not None:
            raise click.UsageError("--workers runs every task itself; do not combine it with --task-index")
        _run_local(options, workers, num_tasks or workers)
        return
    task_index, num_tasks = _task(task_index, num_tasks)
    run_task(task_index=task_index, num_tasks=num_tasks, **options)


def run_task(msas, shard_dir, done_dirs, out_dir, ref, ref_map, fmt, batch_size, max_cells,
             cmaps, no_plots, overwrite, task_index, num_tasks,
             structures=(), output_dir=None, frust_mode=(), force=False, chain_id=(),
             decoys=None, cutoff=None, min_seq_sep=None, devices="auto", accelerator="auto",
             strategy="auto", dtype="float32", num_workers=4, frust_config=None,
             frust_overrides=(), backbone_method="auto", scratch_dir=None,
             electrostatics=None, decoy_distribution=None):
    from .batch import run as run_batch

    if structures:
        pdb_done = Path(output_dir) if output_dir else Path(out_dir) / "done"
        click.echo("Computing frustration for %d structure source(s) -> %s" % (len(structures), pdb_done))
        _compute_structures(structures, pdb_done, frust_mode, force, chain_id, decoys, cutoff,
                            min_seq_sep, devices, accelerator, strategy, dtype, num_workers,
                            frust_config, frust_overrides, backbone_method, scratch_dir,
                            electrostatics, decoy_distribution)
        done_dirs = done_dirs + (str(pdb_done),)

    items = partition(_named(msas), num_tasks)[task_index]
    name = "summary.tsv" if num_tasks == 1 else "summary_%04d.tsv" % task_index
    click.echo("task %d/%d: %d families" % (task_index, num_tasks, len(items)))
    summary = run_batch(items, shard_dir, out_dir, ref, batch_size, cmaps, not no_plots, max_cells,
                        overwrite, name, log=click.echo, done_sources=done_dirs or None,
                        ref_map=ref_map, fmt=fmt)
    click.echo("%d ok, %d skipped, %d failed -> %s" % (
        (summary["status"] == "ok").sum(), (summary["status"] == "skipped").sum(),
        (summary["status"] == "failed").sum(), out_dir))


def _run_local(options, workers, num_tasks):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    os.environ.setdefault("OMP_NUM_THREADS", str(max((os.cpu_count() or workers) // workers, 1)))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for future in [pool.submit(run_task, task_index=i, num_tasks=num_tasks, **options) for i in range(num_tasks)]:
            future.result()
    if num_tasks > 1:
        merge_summaries(options["out_dir"])


@evo.command()
@MSA_OPTION
@click.option("--out-dir", "-o", required=True, help="Where to write task_NNNN.ids / task_NNNN.families.")
@click.option("--num-tasks", type=int, required=True, help="Number of tasks (the job-array size).")
def split(msas, out_dir, num_tasks):
    """Protein ids per task, with the partition ``run`` uses.

    Precompute each task's shards from ``task_NNNN.ids`` (one id per line, grouped by family) into its
    own directory; ``run`` task N then only needs that directory.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, items in enumerate(partition(_named(msas), num_tasks)):
        with open(out_dir / ("task_%04d.ids" % task), "w") as ids_file, \
                open(out_dir / ("task_%04d.families" % task), "w") as fam_file:
            for name, path in items:
                fam_file.write("%s\t%s\n" % (name, path))
                ids_file.writelines(seqid + "\n" for seqid in read_msa(path)[0])
    click.echo("wrote %d tasks to %s" % (num_tasks, out_dir))


@evo.command()
@click.option("--out-dir", "-o", required=True, type=click.Path(exists=True, file_okay=False),
              help="Directory with the summary_NNNN.tsv files (and IC_SingleRes_all_NNNN.parquet if --format parquet was used).")
def merge(out_dir):
    """Combine per-task summaries into summary.tsv and per-task parquets into IC_SingleRes_all.parquet."""
    merge_summaries(out_dir)
    merge_parquets(out_dir)


def merge_summaries(out_dir):
    import pandas as pd

    files = sorted(Path(out_dir).glob("summary_*.tsv"))
    if not files:
        raise click.UsageError("no summary_*.tsv in %s" % out_dir)
    summary = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    summary.to_csv(Path(out_dir) / "summary.tsv", sep="\t", index=False)
    click.echo("%d families: %s" % (len(summary), summary["status"].value_counts().to_dict()))


def merge_parquets(out_dir):
    """Merge IC_SingleRes_all_NNNN.parquet task files into IC_SingleRes_all.parquet."""
    files = sorted(Path(out_dir).glob("IC_SingleRes_all_*.parquet"))
    if not files:
        return
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    out_path = Path(out_dir) / "IC_SingleRes_all.parquet"
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    first = _pq.read_table(str(files[0]))
    writer = _pq.ParquetWriter(str(tmp_path), first.schema)
    writer.write_table(first)
    for f in files[1:]:
        writer.write_table(_pq.read_table(str(f)))
    writer.close()
    tmp_path.replace(out_path)
    click.echo("merged %d parquet task files -> %s" % (len(files), out_path))
