import os
import logging
from shutil import copyfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
from click_option_group import optgroup
import torch
from lightning.pytorch import Trainer
from torch.utils.data import DataLoader

from .frustratometer import Frustratometer3
from .coefficients import Coefficients
from .data.dataset import FrustratometerDataset, collate_frustratometer
from .evo.cli import evo


_VALID_MODES = ("singleresidue", "mutational", "configurational", "smooth", "all")


class _DefaultRunGroup(click.Group):
    """Click Group that forwards bare invocations (no subcommand) to 'run'.

    Preserves the original interface:
        pytorch_frustratometer --structure foo.pdb ...
    while also supporting explicit subcommands:
        pytorch_frustratometer run --structure foo.pdb ...
        pytorch_frustratometer clusters RESULTS_DIR ...
    """

    def parse_args(self, ctx, args):
        _help_flags = {"--help", "-h"}
        if args and args[0] not in self.commands and args[0] not in _help_flags:
            args.insert(0, "run")
        return super().parse_args(ctx, args)


@click.group(cls=_DefaultRunGroup)
def cli():
    """PyTorch Frustratometer — GPU-accelerated protein frustration analysis."""


cli.add_command(evo)


@cli.command()
@click.option("--shard-dir", "-s", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--format", "fmt", type=click.Choice(["auto", "parquet", "hdf5"]),
              default="auto", show_default=True,
              help="Auto uses HDF5 for HDF5/H5Native shards and Parquet for mixed or Parquet shards.")
@click.option("--workers", "-w", type=click.IntRange(min=1), default=1, show_default=True,
              help="Number of processes to read shard entries.")
def index(shard_dir, fmt, workers):
    """Write an entry-to-file index for a directory of frustration shards."""
    from .evo.shards import build_index

    table = build_index(shard_dir, fmt, workers=workers)
    click.echo("indexed %d entries in %d shard files" % (table["entry"].nunique(), table["file"].nunique()))


@cli.command("run")
@optgroup.group('Input / Output')
@optgroup.option('--structure', '-s', required=True, multiple=True,
                 help='Structure file(s), directory, or text file of paths [PDB/mmCIF].')
@optgroup.option('--output-dir', '-o', default=None,
                 help='Directory for output files. Defaults to each input file\'s directory.')
@optgroup.option('--mode', '-m', multiple=True,
                 type=click.Choice(_VALID_MODES, case_sensitive=False),
                 help='Frustration mode(s) to compute. Pass multiple times or use "all" '
                      '(singleresidue + mutational + configurational). '
                      'Add "smooth" explicitly for the derived pairwise mode. Default: all.')
@optgroup.option('--chain', 'chain_id', multiple=True, default=(),
                 help='Chain(s) to extract, e.g. --chain A. Repeat to align with multiple '
                      '--structure values. Omit for all chains.')
@optgroup.option('--force', is_flag=True, default=False,
                 help='Recompute frustration even if a <stem>.done/ directory already exists.')
@optgroup.option('--verbose', '-v', is_flag=True, default=False,
                 help='Print each output file as it is written.')
@optgroup.group('Trajectory Input')
@optgroup.option('--trajectory', type=click.Path(exists=True, path_type=Path),
                 default=None, help='One XTC/DCD file or a directory of trajectories sharing exactly one --structure topology.')
@optgroup.option('--frame-start', type=click.IntRange(min=0), default=0,
                 help='First original trajectory frame (zero-based). Default: 0.')
@optgroup.option('--frame-stop', type=click.IntRange(min=1), default=None,
                 help='Exclusive original trajectory frame limit. Default: end of file.')
@optgroup.option('--frame-stride', type=click.IntRange(min=1), default=1,
                 help='Read every Nth trajectory frame. Default: 1.')
@optgroup.option('--trajectory-pbc', type=click.Choice(['unwrap', 'none']), default='none',
                 help='Unwrap one connected protein, or use coordinates unchanged. Default: none.')
@optgroup.option('--skip-bond-check', '--trajectory-skip-bond-check', 'trajectory_skip_bond_check',
                 is_flag=True, default=False,
                 help='Skip trajectory backbone bond-length checks. Nonfinite coordinates still raise an error.')
@optgroup.group('Frustration Parameters')
@optgroup.option('--decoys', '--ndecoys', '-n', default=None, type=int,
                 help='Number of sampled decoys for configurational frustration and --use-c-rand '
                      'runs. Single-residue and mutational frustration are exact. Default: 100000.')
@optgroup.option('--cutoff', default=None, type=float,
                 help='Contact distance cutoff in Å. Default: 9.5.')
@optgroup.option('--min-seq-sep', '--min_seq_dist', default=None, type=int,
                 help='Minimum sequence separation |i-j| >= value for a contact to be considered. Default: 2.')
@optgroup.option('--decoy-distribution', '--decoy_distribution', default=None,
                 type=click.Choice(['sequence', 'sequence_exclude_native',
                                    'pseudocount', 'pseudocount_exclude_native'],
                                   case_sensitive=False),
                 help='AA decoy sampling distribution. "sequence" (default): sample from the '
                      'protein\'s own sequence composition. "pseudocount": adds 1 virtual count '
                      'per AA type so AAs absent from the sequence can still appear as decoys. '
                      'Append "_exclude_native" to either to reject the native AA at each position.')
@optgroup.option('--electrostatics', default=None, metavar='true|false|K|K_PP,K_MM,K_PM',
                 help='Control electrostatic terms. "false" disables all; "true" enables (default, 4.15 K); '
                      'a single number sets k_PlusPlus=k_MinusMinus=k_PlusMinus=K; '
                      'three comma-separated values set them individually.')
@optgroup.group('Output Files')
@optgroup.option('--DMFS', '--deep-mutational-frustration-scanning', '--save-mutations',
                 'run_dmfs', is_flag=True, default=False,
                 help='Write full per-residue / per-contact mutation energy tables '
                      '(20 AA × L for singleresidue; 20×20 × E for mutational). '
                      '--save-mutations is a backwards-compatible alias.')
@optgroup.option('--write-pymol', is_flag=True, default=False,
                 help='Write a PyMOL .pml colouring script alongside each output file.')
@optgroup.option('--write-mvsj', is_flag=True, default=False,
                 help='Write a MolViewSpec .mvsj file for each output.')
@optgroup.option('--no-pdb-write', is_flag=True, default=False,
                 help='Skip writing the per-protein PDB file with frustration in B-factors. '
                      'Also suppresses the repair log (<name>.pdb.repair.log) and residue '
                      'index mapping (<name>.pdb.repair_map.tsv) that record structural '
                      'modifications made during PDB parsing.')
@optgroup.option('--pdb-with-shards', is_flag=True, default=False,
                 help='Write the per-protein PDB with frustration in B-factors even '
                      'when --shard-output is given. Sharding otherwise suppresses it, '
                      'which leaves a caller that needs BOTH -- shards for `evo run`, '
                      'structures to colour -- reconstructing the B-factors from the '
                      'shard it was just handed. Off by default: a large sharded run '
                      'writes a lot of structures nobody asked for.')
@optgroup.option('--shard-output', default=None, type=click.Path(),
                 help='Write frustration results as shards to this directory instead of '
                      'per-protein .done/ directories. Format is controlled by --shard-format. '
                      'Trajectories default to <output-dir>/<trajectory-stem>/shards/.')
@optgroup.option('--shard-rank', default=0, type=int, show_default=True,
                 help='Rank of this worker in a sharded dataset run. Default: 0.')
@optgroup.option('--shard-world-size', default=1, type=int, show_default=True,
                 help='Total number of parallel shard workers. Default: 1.')
@optgroup.option('--shard-size', default=200, type=int, show_default=True,
                 help='Proteins (or trajectory frames) per shard for ≤500 residues. Default: 200.')
@optgroup.option('--shard-size-large', default=16, type=int, show_default=True,
                 help='Proteins (or trajectory frames) per shard for >500 residues. Default: 16.')
@optgroup.option('--shard-format', default='parquet', show_default=True,
                 type=click.Choice(['parquet', 'hdf5', 'h5native'], case_sensitive=False),
                 help='Output format for --shard-output or default trajectory shards. "parquet" (default) and "hdf5" write '
                      'tabular per-mode files; "h5native" writes native HDF5 (one group per '
                      'protein, N-D arrays at true shape, no flattening).')
@optgroup.option('--shard-save-structure', is_flag=True, default=False,
                 help='Save backbone atom positions (N, CA, C, O, CB) alongside frustration '
                      'data. Adds a "structure" table. Useful for reloading structures '
                      'without original PDB files.')
@optgroup.option('--shard-save-sidechain-centroid', is_flag=True, default=False,
                 help='When --shard-save-structure is set, also save the sidechain centroid '
                      '(average of non-backbone heavy atoms) as x_SC/y_SC/z_SC columns.')
@optgroup.option('--extra-features-module', default=None, metavar='MODULE:ATTR',
                 help='h5native only. Dotted import path to a callable, '
                      '"package.module:function_name", resolved via importlib and passed as '
                      'shard_formats.make_shard_writer\'s extra_features_fn. Generic extension '
                      'point: PTF never imports this itself, so this carries no dependency on '
                      'whatever it points to (e.g. a downstream model\'s own feature '
                      'computation, run inline instead of a separate later pass). '
                      'See make_shard_writer\'s own docstring for the callable\'s signature.')
@optgroup.group('Visualization')
@optgroup.option('--draw-figure', is_flag=True, default=False,
                 help='Generate frustration plots and NxN contact maps per protein.')
@optgroup.option('--image-format', 'image_formats', multiple=True, default=('png',),
                 help='Figure format(s); may be repeated. Default: png.')
@optgroup.option('--render-structure', is_flag=True, default=False,
                 help='Add a PyMOL 3-D structure panel to figures (requires pymol in PATH).')
@optgroup.group('Computation')
@optgroup.option('--dtype', default='float32',
                 type=click.Choice(['float32', 'float64'], case_sensitive=False),
                 help='Floating-point precision. Default: float32.')
@optgroup.option('--batch-size', '-b', default=1, type=int,
                 help='Number of structures per GPU batch. Default: 1.')
@optgroup.option('--num-workers', default=4, type=int,
                 help='DataLoader worker processes for parallel structure loading. Default: 4.')
@optgroup.option('--devices', default='auto',
                 help='GPUs to use: "auto", an integer count, or comma-separated IDs. Default: auto.')
@optgroup.option('--accelerator', default='auto',
                 help='PyTorch Lightning accelerator: "auto", "gpu", "cpu", "tpu". Default: auto.')
@optgroup.option('--strategy', default='auto',
                 help='PyTorch Lightning strategy: "auto", "ddp", "ddp_spawn", "dp". Default: auto.')
@optgroup.group('Configuration')
@optgroup.option('--config', '-c', default=None, type=click.Path(exists=True),
                 help='YAML file with Coefficients field overrides (applied before --set).')
@optgroup.option('--set', 'overrides', multiple=True, metavar='KEY=VALUE',
                 help='Override any Coefficients field. Parsed with ast.literal_eval, '
                      'e.g. --set k_water=0.5 --set well_rmax="[6.5,9.5]". Applied last.')
@optgroup.option('--backbone-method', default="auto",
                 help='Backbone completion method: auto, modeller, or none. Default: auto.')
@optgroup.option('--scratch-dir', default=None,
                 help='Scratch directory for intermediate files before copying to --output-dir. '
                      'Pass "" to write directly to --output-dir.')
@optgroup.group('Array Job')
@optgroup.option('--task-index', default=0, type=int,
                 help='0-based index of this task in a job array. '
                      'Splits the structure list so each task processes its own slice; '
                      'also auto-sets --shard-rank when not explicitly provided.')
@optgroup.option('--num-tasks', default=1, type=int,
                 help='Total number of array tasks (default: 1, i.e. no splitting). '
                      'Pass $SLURM_ARRAY_TASK_COUNT or equivalent from your scheduler script.')
@optgroup.group('Developer / Validation')
@optgroup.option('--energy-function', '-e', default='awsem',
                 type=click.Choice(['awsem', 'mj'], case_sensitive=False),
                 help='Energy function. "mj" uses Miyazawa-Jernigan potentials (mutational only). '
                      'Default: awsem.')
@optgroup.option('--use-c-rand', is_flag=True, default=False,
                 help='Reproduce C++ decoy sampling exactly using C rand() seed=1 (slow; forces float64).')
@optgroup.option('--use-completed-pdb', is_flag=True, default=False,
                 help='Load FrustratometeR-processed PDB from <stem>.done/FrustrationData/<stem>.pdb '
                      'instead of the original input file.')
@optgroup.option('--compare-to-original', is_flag=True, default=False,
                 help='Compare against FrustratometeR reference files and report R².')
@optgroup.option('--save-bulk-stats', is_flag=True, default=False,
                 help='Write per-protein bulk comparison stats during --compare-to-original runs.')
@optgroup.option('--cluster', 'run_cluster', is_flag=True, default=False,
                 help='Run dynamic cluster detection on --output-dir after frustration computation. '
                      'Requires --output-dir and pip install pytorch-frustratometer[analysis]. '
                      'WARNING: This has not been run or tested.')
@optgroup.option('--wandb', 'use_wandb', is_flag=True, default=False,
                 help='Enable Weights & Biases logging.')
@optgroup.option('--wandb-project', default='frustratometer',
                 help='WandB project name. Default: frustratometer.')
@optgroup.option('--wandb-run-name', default='frustratometer3_baseline',
                 help='WandB run name. Default: frustratometer3_baseline.')
@optgroup.option('--wandb-offline', is_flag=True, default=False,
                 help='Run WandB in offline mode (sync later with wandb sync).')
@optgroup.group('Deprecated')
@optgroup.option('--reproduce-FrustratometeR', 'reproduce_frustratometer', is_flag=True, default=False,
                 help='Use the legacy preset min_seq_distance=2 and burial_min_sep=3. '
                      'Explicit separation options and --set override this preset. '
                      'Do not use for new analyses.')
@optgroup.option('--burial-min-sep', '--burial_min_sep', default=None, type=int,
                 help='[Deprecated — do not change] Minimum sequence separation |i-j| > value for a '
                      'residue pair to count toward the residue density (rho). Default: 1. '
                      'The correct value is 1 (fixed in coefficients.py). Changing this produces '
                      'incorrect burial density and is strongly discouraged.')
def run_cmd(structure, output_dir, mode, energy_function, decoys, cutoff, min_seq_sep,
            burial_min_sep, reproduce_frustratometer, decoy_distribution,
            config, overrides, compare_to_original, use_completed_pdb, use_c_rand, dtype,
            electrostatics, run_dmfs, draw_figure, write_pymol, write_mvsj, no_pdb_write,
            pdb_with_shards, use_wandb,
            wandb_project, wandb_run_name, wandb_offline, batch_size, num_workers, devices,
            accelerator, strategy, render_structure, image_formats, verbose, force, run_cluster,
            save_bulk_stats, scratch_dir, backbone_method, chain_id,
            trajectory, frame_start, frame_stop, frame_stride, trajectory_pbc, trajectory_skip_bond_check,
            shard_output, shard_rank, shard_world_size, shard_size, shard_size_large, shard_format,
            shard_save_structure, shard_save_sidechain_centroid, extra_features_module,
            task_index, num_tasks):
    context = click.get_current_context()
    explicit_shard_options = [
        '--' + name.replace('_', '-')
        for name in context.params
        if (name.startswith('shard_') and name != 'shard_output' or name == 'extra_features_module')
        and context.get_parameter_source(name) != click.core.ParameterSource.DEFAULT
    ]
    if trajectory is None and shard_output is None and explicit_shard_options:
        raise click.UsageError(
            f"{', '.join(explicit_shard_options)} require --shard-output DIRECTORY"
        )

    # Default output dir: frustratometer_YYYYMMDD_HHMMSS/ in cwd.
    # Skipped for --shard-output runs: results go to the shard directory, so this dir
    # would be created only to hold the rank I/O log and would litter the cwd. The
    # trajectory path below needs a concrete directory, so it keeps the default.
    if output_dir is None and (shard_output is None or trajectory is not None):
        from datetime import datetime
        output_dir = f"frustratometer_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"

    # Build coefficients: defaults → YAML → named options → --set overrides
    cfg_dict = {}

    if config:
        import yaml
        with open(config) as fh:
            cfg_dict = yaml.safe_load(fh) or {}

    if mode:
        modes = list(mode)
        if "all" in modes:
            modes = ["singleresidue", "mutational", "configurational"]
        cfg_dict["mode"] = modes[0] if len(modes) == 1 else modes
    if decoys is not None:
        cfg_dict["tert_frust_ndecoys"] = decoys
    if cutoff is not None:
        cfg_dict["tert_frust_cutoff"] = cutoff
    if reproduce_frustratometer:
        cfg_dict.update(min_seq_distance=2, burial_min_sep=3)
    if min_seq_sep is not None:
        cfg_dict["min_seq_distance"] = min_seq_sep
    if burial_min_sep is not None:
        cfg_dict["burial_min_sep"] = burial_min_sep
    if decoy_distribution is not None:
        cfg_dict["tert_frust_decoy_distribution"] = decoy_distribution
    if run_dmfs:
        cfg_dict["run_dmfs"] = True
    if electrostatics is not None:
        val = electrostatics.strip().lower()
        if val in ('false', '0', 'off', 'no'):
            cfg_dict['use_electrostatics'] = False
        elif val in ('true', '1', 'on', 'yes'):
            cfg_dict['use_electrostatics'] = True
        else:
            parts = val.replace(',', ' ').split()
            if len(parts) == 1:
                k = float(parts[0])
                cfg_dict['k_PlusPlus'] = k
                cfg_dict['k_MinusMinus'] = k
                cfg_dict['k_PlusMinus'] = k
            elif len(parts) == 3:
                cfg_dict['k_PlusPlus'] = float(parts[0])
                cfg_dict['k_MinusMinus'] = float(parts[1])
                cfg_dict['k_PlusMinus'] = float(parts[2])
            else:
                raise click.BadParameter(
                    'expected true/false, a single number, or three comma-separated numbers',
                    param_hint='--electrostatics'
                )

    for kv in overrides:
        if '=' not in kv:
            raise click.BadParameter(f"--set values must be KEY=VALUE, got: {kv!r}")
        key, raw = kv.split('=', 1)
        cfg_dict[key] = Coefficients._parse_cli_value(raw)

    try:
        coefficients = Coefficients.from_dict(cfg_dict) if cfg_dict else Coefficients()
    except ValueError as error:
        raise click.UsageError(str(error)) from error

    if backbone_method is not None and backbone_method.lower() == "none":
        backbone_method = None

    if render_structure:
        draw_figure = True

    torch_dtype = torch.float64 if dtype == 'float64' else torch.float32

    if trajectory is not None:
        from .trajectory import run_trajectory, discover_trajectories, trajectory_destinations
        unsupported = dict(render_structure=render_structure, draw_figure=draw_figure,
                           write_pymol=write_pymol, write_mvsj=write_mvsj,
                           shard_save_structure=shard_save_structure,
                           shard_save_sidechain_centroid=shard_save_sidechain_centroid,
                           extra_features_module=extra_features_module)
        for name, enabled in unsupported.items():
            if enabled:
                raise click.UsageError(f"Trajectory input does not support --{name.replace('_', '-')}")
        if shard_format not in ('parquet', 'hdf5'):
            raise click.UsageError("Trajectory output requires --shard-format parquet or hdf5")
        if shard_rank != 0 or shard_world_size != 1:
            raise click.UsageError("Trajectory input requires --shard-rank 0 and --shard-world-size 1")
        if task_index != 0 or num_tasks != 1:
            raise click.UsageError("Trajectory input requires --task-index 0 and --num-tasks 1")
        if len(structure) != 1 or not Path(structure[0]).is_file() or Path(structure[0]).suffix.lower() not in ('.pdb', '.cif'):
            raise click.UsageError("--trajectory requires exactly one PDB/mmCIF topology via --structure")
        try:
            trajectories = discover_trajectories(trajectory)
            shard_destinations = trajectory_destinations(
                trajectories, Path(output_dir), Path(shard_output) if shard_output else None, force)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        if len(chain_id) > 1:
            raise click.UsageError("Use one --chain value (comma-separated for multiple chains)")
        if backbone_method not in ('auto', None):
            raise click.UsageError("Trajectory input requires complete N/CA/C backbones; ideal/MODELLER repair is not supported")
        if compare_to_original or use_completed_pdb or save_bulk_stats:
            raise click.UsageError("Trajectory input does not support reference/completed-PDB comparison flags")
        source = click.get_current_context().get_parameter_source('num_workers')
        if num_workers != 0 and source != click.core.ParameterSource.DEFAULT:
            raise click.UsageError("Trajectory input requires --num-workers 0")
        if run_cluster and (energy_function != 'awsem' or coefficients.mode not in ('all', 'singleresidue')
                            and 'singleresidue' not in coefficients.mode):
            raise click.UsageError("Trajectory --cluster requires singleresidue mode")
        cluster_formats = (image_formats if context.get_parameter_source("image_formats")
                           != click.core.ParameterSource.DEFAULT else ())

        def process_one(trajectory, selected_shards):
            """Execute one independent trajectory using the shared CLI settings."""
            return run_trajectory(
                trajectory=trajectory, topology_path=Path(structure[0]), coefficients=coefficients,
                output_dir=Path(output_dir), chain=chain_id[0] if chain_id else None,
                pbc=trajectory_pbc, start=frame_start, stop=frame_stop, stride=frame_stride,
                skip_bond_check=trajectory_skip_bond_check,
                dtype=torch_dtype, batch_size=batch_size, accelerator=accelerator,
                devices=devices, strategy=strategy, force=force, scratch_dir=scratch_dir,
                energy_function=energy_function, use_c_rand=use_c_rand, write_pdb=False,
                draw_figure=draw_figure, write_pymol=write_pymol, write_mvsj=write_mvsj,
                render_structure=render_structure, image_formats=image_formats, verbose=verbose,
                use_wandb=use_wandb, wandb_project=wandb_project, wandb_run_name=wandb_run_name,
                wandb_offline=wandb_offline,
                shard_output=selected_shards,
                shard_format=shard_format, shard_size=shard_size, shard_size_large=shard_size_large,
            )
        for index, (path, selected_shards) in enumerate(zip(trajectories, shard_destinations), 1):
            click.echo(f"[Trajectory {index}/{len(trajectories)}] {path}")
            try:
                trajectory_output = process_one(path, selected_shards)
                if run_cluster:
                    _run_clusters(results_dir=str(trajectory_output), image_formats=cluster_formats)
            except (ValueError, ImportError) as exc:
                raise click.ClickException(f"{path}: {exc}") from exc
        return

    context = click.get_current_context()
    if any(context.get_parameter_source(name) != click.core.ParameterSource.DEFAULT
           for name in ('frame_start', 'frame_stop', 'frame_stride', 'trajectory_pbc', 'trajectory_skip_bond_check')):
        raise click.UsageError("Frame-selection/PBC/bond-check flags require --trajectory")

    # Detect if this process was re-launched by Lightning's DDPStrategy subprocess launcher.
    _ddp_rank = int(os.environ.get("RANK", "0"))
    _is_print_rank = _ddp_rank == 0

    dataset = FrustratometerDataset(structure, coefficients, compare_to_original=compare_to_original,
                                    use_completed_pdb=use_completed_pdb, dtype=torch_dtype,
                                    backbone_method=backbone_method, chain_id=chain_id,
                                    write_repair_files=(not no_pdb_write
                                                          and (pdb_with_shards
                                                               or not shard_output)))

    # ── Skip already-completed structures (unless --force) ─────────────────
    if not force and not shard_output and dataset.data:
        _all_modes = {"singleresidue", "mutational", "configurational"}
        _mode_files = {
            "singleresidue":   ["singleresidue"],
            "mutational":      ["mutational"],
            "configurational": ["configurational"],
            "smooth":          ["smooth"],
            "all":             sorted(_all_modes),
        }
        _modes = set(mode) if mode else {"singleresidue"}
        if "all" in _modes:
            _modes = _all_modes
        expected_suffixes = sorted(
            {suf for m in _modes for suf in _mode_files.get(m, [m])}
        )

        _dmfs_modes = {"singleresidue", "mutational", "configurational"}

        def _is_done(sf):
            p = Path(sf)
            parent = Path(output_dir) if output_dir else p.parent
            stem = p.stem
            ext = p.suffix[1:] or "pdb"  # "pdb" or "cif"
            done_dir = parent / f"{stem}.done" / "FrustrationData"
            if not all((done_dir / f"{stem}.{ext}_{suf}").exists() for suf in expected_suffixes):
                return False
            if run_dmfs:
                for m in _modes & _dmfs_modes:
                    if not (done_dir / f"{stem}.{ext}_{m}_mutations").exists():
                        return False
            if draw_figure:
                vis_dir = parent / f"{stem}.done" / "Visualizations"
                if "singleresidue" in _modes and not (vis_dir / f"{stem}_per_protein.png").exists():
                    return False
            return True

        before = len(dataset.data)
        with ThreadPoolExecutor(max_workers=min(32, before)) as pool:
            done_flags = list(pool.map(_is_done, [sf for sf, _ in dataset.data]))
        dataset.data = [entry for entry, done in zip(dataset.data, done_flags) if not done]
        skipped = before - len(dataset.data)
        if skipped and _is_print_rank:
            _mode_str = ", ".join(expected_suffixes)
            print(f"[skip] {skipped}/{before} structure(s) already have {_mode_str} output "
                  f"— pass --force to recompute.", flush=True)
        if not dataset.data:
            if _is_print_rank:
                print("[skip] All structures already computed. Nothing to do.", flush=True)
            return

    # ── Task splitting for array jobs ─────────────────────────────────────
    if num_tasks > 1:
        dataset.data = dataset.data[task_index::num_tasks]
        # Auto-set shard rank from task index when the user left the defaults
        if shard_rank == 0 and shard_world_size == 1:
            shard_rank = task_index
            shard_world_size = num_tasks
        if _is_print_rank:
            print(f"[Task] {task_index}/{num_tasks}: {len(dataset.data)} structures", flush=True)
        if not dataset.data:
            if _is_print_rank:
                print("[Task] No structures assigned to this task. Exiting.", flush=True)
            return

    # ── Determine effective write directory and I/O strategy ──────────────
    from .base import _precreated_dirs
    import pytorch_frustratometer.base as _base_mod

    effective_output_dir = output_dir
    using_tmpdir = False

    if output_dir:
        force_no_scratch = scratch_dir is not None and scratch_dir.strip() == ""
        explicit_scratch  = scratch_dir.strip() if scratch_dir and scratch_dir.strip() else None

        cand_to_try = []
        if not force_no_scratch:
            if explicit_scratch:
                cand_to_try = [("--scratch-dir", explicit_scratch)]
            else:
                cand_to_try = [(env, os.environ.get(env))
                               for env in ("TMPDIR", "SCRATCH", "LOCAL_SCRATCH", "SLURM_TMPDIR")
                               if os.environ.get(env)]

        for env_var, cand in cand_to_try:
            try:
                cand_stat = os.stat(cand)
                out_stat  = os.stat(output_dir) if os.path.exists(output_dir) else None
                if (os.access(cand, os.W_OK) and
                        (explicit_scratch or out_stat is None or
                         cand_stat.st_dev != out_stat.st_dev)):
                    effective_output_dir = os.path.join(cand, "frustratometer_out")
                    # Wipe any stale content from a previous run so the copy
                    # step doesn't drag in leftover .in_progress directories.
                    import shutil as _shutil
                    if os.path.isdir(effective_output_dir):
                        _shutil.rmtree(effective_output_dir)
                    os.makedirs(effective_output_dir, exist_ok=True)
                    using_tmpdir = True
                    if _is_print_rank:
                        print(f"[I/O] Scratch: {env_var}={cand}"
                              f" → writing to {effective_output_dir},"
                              f" copying to {output_dir} after run.", flush=True)
                    break
            except OSError:
                continue

        if not using_tmpdir:
            _base_mod._use_in_progress = True
            if _is_print_rank:
                reason = "disabled via --scratch-dir=''" if force_no_scratch else "none found"
                print(f"[I/O] Scratch {reason} — writing directly to {output_dir}"
                      f" (.in_progress/ → .done/ per batch).", flush=True)

    # ── Pre-create all output directories in parallel ──────────────────────
    if _is_print_rank and effective_output_dir and dataset.data and not shard_output:
        suffix = ".in_progress" if _base_mod._use_in_progress else ".done"
        print(f"[I/O] Pre-creating {len(dataset.data)} output directories ...", flush=True)
        out_root = Path(effective_output_dir)

        def _mkdir(sf):
            d = out_root / f"{Path(sf).stem}{suffix}" / "FrustrationData"
            d.mkdir(parents=True, exist_ok=True)
            return str(d)

        with ThreadPoolExecutor(max_workers=min(32, len(dataset.data))) as pool:
            _precreated_dirs.update(pool.map(_mkdir, [sf for sf, _ in dataset.data]))
        print(f"[I/O] Directories ready.", flush=True)

    if energy_function == "mj":
        from .algorithm.mj import MJFrustratometer
        frustratometer = MJFrustratometer(coefficients, output_dir=effective_output_dir, dtype=torch_dtype)
    else:
        _scratch_arg   = str(effective_output_dir) if using_tmpdir and output_dir else None
        _final_dir_arg = str(output_dir)           if using_tmpdir and output_dir else None
        if _scratch_arg:
            os.environ["FRUST_SCRATCH_ROOT"]     = _scratch_arg
            os.environ["FRUST_FINAL_OUTPUT_DIR"] = _final_dir_arg
        frustratometer = Frustratometer3(
            coefficients, output_dir=effective_output_dir, dtype=torch_dtype,
            draw_figure=False if shard_output else draw_figure,
            write_pymol=False if shard_output else write_pymol,
            write_mvsj=False if shard_output else write_mvsj,
            render_structure=False if shard_output else render_structure,
            image_formats=image_formats,
            verbose=verbose,
              write_pdb=(not no_pdb_write if (pdb_with_shards or not shard_output)
                         else False),
            use_in_progress=not using_tmpdir and bool(output_dir) and not shard_output,
            save_bulk_stats=save_bulk_stats,
            scratch_root=_scratch_arg, final_output_dir=_final_dir_arg,
        )
    if hasattr(frustratometer, 'awsem'):
        frustratometer.awsem.use_c_rand = use_c_rand

    if shard_output:
        from .data.shard_formats import make_shard_writer

        resolved_extra_features_fn = None
        if extra_features_module:
            # Generic, tool-agnostic hook: PTF only ever imports whatever dotted
            # path the caller names here -- it has no idea what's on the other
            # end (e.g. FrustrAI-Fold's own frustrai_fold.data.ptf_hooks). See
            # make_shard_writer's own docstring for the callable's signature.
            import importlib
            if ':' not in extra_features_module:
                raise click.UsageError(
                    "--extra-features-module must be 'module.path:function_name', "
                    f"got {extra_features_module!r}")
            module_path, attr_name = extra_features_module.rsplit(':', 1)
            try:
                resolved_module = importlib.import_module(module_path)
            except ImportError as error:
                raise click.UsageError(
                    f"--extra-features-module: could not import {module_path!r}: {error}"
                ) from error
            try:
                resolved_extra_features_fn = getattr(resolved_module, attr_name)
            except AttributeError as error:
                raise click.UsageError(
                    f"--extra-features-module: {module_path!r} has no attribute {attr_name!r}"
                ) from error
            if not callable(resolved_extra_features_fn):
                raise click.UsageError(
                    f"--extra-features-module: {extra_features_module!r} is not callable")

        frustratometer._shard_writer = make_shard_writer(
            fmt=shard_format,
            output_dir=shard_output,
            shard_size=shard_size,
            shard_size_large=shard_size_large,
            rank=shard_rank,
            world_size=shard_world_size,
            coefficients=frustratometer.coefficients,
            save_structure=shard_save_structure,
            save_sidechain_centroid=shard_save_sidechain_centroid,
            extra_features_fn=resolved_extra_features_fn,
        )

    if devices == 'auto':
        n_devices = 'auto'
    elif ',' in devices:
        n_devices = [int(x) for x in devices.split(',')]
    else:
        n_devices = int(devices)

    effective_strategy = strategy
    if effective_strategy == "auto" and isinstance(n_devices, int) and n_devices > 1:
        effective_strategy = "ddp"

    if _is_print_rank:
        print(f"[Run] strategy={effective_strategy}  devices={n_devices}  accelerator={accelerator}", flush=True)

    if effective_strategy == "ddp_spawn" and isinstance(n_devices, int) and n_devices > 1:
        import socket as _socket
        with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _s:
            _s.bind(("127.0.0.1", 0))
            _free_port = _s.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port)

    logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)

    if use_wandb:
        from lightning.pytorch.loggers import WandbLogger
        if wandb_offline:
            os.environ.setdefault("WANDB_MODE", "offline")
        logger = WandbLogger(project=wandb_project, name=wandb_run_name, offline=wandb_offline)
    else:
        logger = False

    if _is_print_rank:
        n_gpus = torch.cuda.device_count()
        if n_gpus > 0:
            torch.set_float32_matmul_precision("high")
            print(f"[Device] {n_gpus} GPU(s) available: "
                  + ", ".join(f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(n_gpus)),
                  flush=True)
        else:
            print("[Device] No GPU found — running on CPU", flush=True)
    elif torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    trainer = Trainer(
        accelerator=accelerator, devices=n_devices, strategy=effective_strategy,
        logger=logger, enable_model_summary=False,
    )

    if _is_print_rank:
        print(f"[Run] {trainer.strategy.__class__.__name__}  ×{trainer.num_devices} device(s)", flush=True)

    dataloader = DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        collate_fn=collate_frustratometer,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )

    try:
        if compare_to_original:
            trainer.test(frustratometer, dataloader)
        else:
            trainer.predict(frustratometer, dataloader)
    finally:
        if getattr(frustratometer, '_shard_writer', None) is not None:
            frustratometer._shard_writer.finalize()
        if frustratometer._copy_executor is not None:
            frustratometer._copy_executor.shutdown(wait=True)

        # Copy everything from scratch to the final output_dir so results
        # survive scratch cleanup after the job ends.
        if using_tmpdir and output_dir and effective_output_dir != output_dir and _is_print_rank:
            import shutil
            import re as _re
            src_root = Path(effective_output_dir)
            dst_root = Path(output_dir)
            # Only materialise the destination when scratch holds actual results. A run
            # whose output went elsewhere leaves nothing but the rank I/O log, and
            # creating a timestamped dir for that alone litters the working directory.
            items = [p for p in src_root.iterdir()
                     if not _re.fullmatch(r"rank_\d+_io\.log", p.name)]
            if items:
                dst_root.mkdir(parents=True, exist_ok=True)
                for item in items:
                    dst = dst_root / item.name
                    if item.is_dir():
                        shutil.copytree(item, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(item, dst)
                print(f"[I/O] Copied all scratch results {src_root} → {dst_root}", flush=True)
            else:
                print(f"[I/O] No results in scratch — skipped creating {dst_root}", flush=True)

    if run_cluster:
        cluster_dir = output_dir or effective_output_dir
        if not cluster_dir:
            raise click.UsageError("--cluster requires --output_dir")
        _run_clusters(results_dir=cluster_dir)


def _run_clusters(
    results_dir,
    order_list=None,
    loess_span=0.05,
    min_frst_range=0.7,
    filt_mean=0.15,
    n_components=10,
    min_corr=0.95,
    leiden_resolution=1.0,
    corr_type="spearman",
    p_threshold=0.05,
    device=None,
    seed=42,
    output=None,
    plots=True,
    plot_dir=None,
    pymol_structure=None,
    image_formats=(),
    corr_mode="signed",
    plot_format: str | None = None,
    pymol_labels: bool = True,
):
    """Shared implementation for both --cluster flag and clusters subcommand.

    WARNING: This has not been run or tested.
    """
    try:
        from .analysis.dynamic_clusters import cluster_edges, detect_dynamic_clusters, get_clusters
    except ImportError as exc:
        raise click.ClickException(
            "The [analysis] optional dependencies are required for clustering.\n"
            "Install them with:  pip install pytorch-frustratometer[analysis]"
        ) from exc

    results_dir = Path(results_dir)
    try:
        result = detect_dynamic_clusters(
            results_dir=results_dir,
            order_list=order_list,
            loess_span=loess_span,
            min_frst_range=min_frst_range,
            filt_mean=filt_mean,
            n_components=n_components,
            min_corr=min_corr,
            corr_mode=corr_mode,
            leiden_resolution=leiden_resolution,
            corr_type=corr_type,
            p_threshold=p_threshold,
            device=device,
            random_state=seed,
            verbose=True,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc

    df = get_clusters(result)
    out_path = Path(output) if output else results_dir / "clusters.tsv"
    edge_path = out_path.with_name("cluster_edges.tsv")
    if edge_path.resolve() == out_path.resolve():
        raise click.UsageError("--output must differ from the cluster_edges.tsv edge table")
    df.to_csv(out_path, sep="\t", index=False)
    cluster_edges(result).to_csv(edge_path, sep="\t", index=False)
    click.echo(f"[Clusters] Edges → {edge_path}")
    print(f"[Clusters] {result['n_communities']} communities → {out_path}", flush=True)
    for i, comm in enumerate(result["communities"]):
        print(f"  Community {i}: {len(comm)} residues", flush=True)
    if plots:
        from .plots.plot_res_dynamics import plot_cluster_dynamics, save_figure
        from .plots.plot_variable_res_filter import plot_variable_res_filter
        directory = Path(plot_dir) if plot_dir else results_dir / "DynamicClusters"
        directory.mkdir(parents=True, exist_ok=True)
        targets = [("Filters_plot.png", lambda: plot_variable_res_filter(result))]
        if result["n_communities"]:
            from .plots.plot_cluster_graph import plot_cluster_graph
            targets.append(("cluster_graph.pdf", lambda: plot_cluster_graph(result)))
        targets += [(f"cluster_{i:03d}_dynamics.pdf",
                     lambda i=i: plot_cluster_dynamics(result, i))
                    for i in range(result["n_communities"])]
        for name, create in targets:
            if plot_format is not None:
                name = Path(name).with_suffix(f".{plot_format}").name
            try:
                paths = save_figure(create(), directory / name, dpi=300 if name.endswith(".png") else 200,
                                    image_formats=image_formats)
            except Exception as exc:
                raise click.ClickException(f"Failed to write plot {directory / name}: {exc}") from exc
            for target in paths:
                click.echo(f"[Clusters] Plot → {target}")
        if not result["n_communities"]:
            click.echo("[Clusters] No communities; no dynamics figures generated")
        else:
            from .plots.cluster_pymol import cluster_structure, write_cluster_pml

            structure = cluster_structure(results_dir, pymol_structure)
            if structure is None:
                click.echo("[Clusters] For PyMOL output, supply --pymol-structure FILE.")
            elif not structure.is_file():
                click.echo(f"[Clusters] Topology unavailable at {structure}. Use --pymol-structure FILE.")
            else:
                script = directory / "cluster_structure.pml"
                topology = directory / f"cluster_topology{structure.suffix}"
                try:
                    if not topology.exists() or not topology.samefile(structure):
                        copyfile(structure, topology)
                    write_cluster_pml(script, topology, df, labels=pymol_labels)
                except (OSError, ValueError) as exc:
                    raise click.ClickException(f"Failed to write {script}: {exc}") from exc
                click.echo(f"[Clusters] PyMOL → {script}")


@cli.command("clusters")
@click.option("--plots/--no-plots", default=True, help="Generate filter, network and community dynamics figures.")
@click.option("--format", "plot_format", type=click.Choice(["svg", "png", "pdf"]),
              help="Format for all cluster figures. Defaults to PNG for the filter plot "
                   "and PDF for the network and dynamics plots.")
@click.option("--plot-dir", type=click.Path(path_type=Path), default=None)
@click.option("--image-format", "image_formats", multiple=True,
              help="Figure format(s); repeat for multiple. Defaults to PNG for filters and PDF for other figures.")
@click.option("--pymol-structure", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="PDB or mmCIF for cluster visualization. Defaults to the recorded trajectory topology.")
@click.option("--pymol-labels/--no-pymol-labels", default=True, show_default=True,
              help="Label cluster residues in the exported PyMOL script.")
@click.argument("results_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--pdb-order-list", "order_list", default=None,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Required for individual-PDB .done or Parquet results: one source PDB path/name per line, "
                   "in frame order. Stems identify .done results under RESULTS_DIR. "
                   "Not accepted for trajectory shards, which use numeric Frame order.")
@click.option("--output", "-o", default=None, type=click.Path(),
              help="Output TSV for cluster assignments. Default: <results_dir>/clusters.tsv.")
@click.option("--loess_span", default=0.05, type=float, show_default=True,
              help="LOWESS bandwidth fraction.")
@click.option("--min_frst_range", default=0.7, type=float, show_default=True,
              help="Quantile threshold for per-residue frustration range filter.")
@click.option("--filt_mean", default=0.15, type=float, show_default=True,
              help="Keep residues with |mean frustration| >= this value; zero disables mean exclusion.")
@click.option("--n_components", default=10, type=int, show_default=True,
              help="Number of PCA components to retain.")
@click.option("--min_corr", default=0.95, type=float, show_default=True,
              help="Strict correlation cutoff for a graph edge.")
@click.option("--corr-mode", type=click.Choice(["signed", "absolute"]),
              default="signed", show_default=True,
              help="Signed keeps correlations above a nonnegative cutoff or below a negative "
                   "cutoff. Absolute keeps magnitudes above the cutoff.")
@click.option("--leiden_resolution", default=1.0, type=float, show_default=True,
              help="Leiden generalized-modularity resolution parameter.")
@click.option("--corr_type", default="spearman", show_default=True,
              type=click.Choice(["spearman", "pearson"], case_sensitive=False),
              help="Correlation type for PCA-space similarity.")
@click.option("--p_threshold", default=0.05, type=float, show_default=True,
              help="Maximum p-value for a graph edge.")
@click.option("--device", default=None,
              help="Compute device and Leiden backend: cuda uses cuGraph; cpu uses leidenalg. "
                   "Auto-detects CUDA when omitted.")
@click.option("--seed", default=42, type=int, show_default=True,
              help="Random seed for PCA and Leiden.")
def clusters_cmd(results_dir, order_list, output, loess_span, min_frst_range,
                 filt_mean, n_components, min_corr, leiden_resolution, corr_type,
                 p_threshold, device, seed, plots, plot_dir, pymol_structure, image_formats,
                 corr_mode, plot_format, pymol_labels):
    """Detect residue modules with correlated dynamic frustration.

    RESULTS_DIR is a trajectory output directory with committed Parquet/HDF5
    shards, or individual-PDB Parquet shards / .done results with a required --pdb-order-list.

    WARNING: This has not been run or tested.
    """
    if plot_format is not None and image_formats:
        raise click.UsageError("Choose either --format or --image-format.")
    if pymol_structure is not None and pymol_structure.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
        raise click.BadParameter("Expected a PDB or mmCIF file", param_hint="--pymol-structure")
    order = None
    if order_list:
        order = [line.strip() for line in order_list.read_text(encoding="utf-8").splitlines()
                 if line.strip()]

    _run_clusters(
        results_dir=results_dir,
        order_list=order,
        loess_span=loess_span,
        min_frst_range=min_frst_range,
        filt_mean=filt_mean,
        n_components=n_components,
        min_corr=min_corr,
        corr_mode=corr_mode,
        leiden_resolution=leiden_resolution,
        corr_type=corr_type,
        p_threshold=p_threshold,
        device=device,
        seed=seed,
        output=output,
        plots=plots,
        plot_format=plot_format,
        plot_dir=plot_dir,
        pymol_structure=pymol_structure,
        image_formats=image_formats,
        pymol_labels=pymol_labels,
    )


def _plot_worker_init(image_formats, render_structure, verbose):
    import matplotlib
    matplotlib.use("Agg")
    from .plots.replot import _configure
    _configure(image_formats, render_structure, verbose)


def _plot_one_done(args):
    from .plots.replot import replot_done_dir
    done_dir, modes, output_dir, residues = args
    try:
        return str(done_dir), replot_done_dir(Path(done_dir), modes, output_dir, residues), None
    except Exception as exc:
        return str(done_dir), 0, f"{type(exc).__name__}: {exc}"


@cli.command("plot")
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--output-dir", "-o", default=None, type=click.Path(),
              help="Write figures to <output-dir>/<stem>.done/Visualizations. Default: each "
                   ".done directory's own Visualizations/ (shards require --output-dir).")
@click.option("--mode", "-m", "modes", multiple=True,
              type=click.Choice(["singleresidue", "mutational", "configurational", "smooth", "contact-mutations", "all"],
                                case_sensitive=False),
              help="Which figures to redraw. Repeatable. Default: all that exist. "
                   "Mutation-scanning heatmaps are drawn with singleresidue when the "
                   "_singleresidue_mutations table exists. 'contact-mutations' draws the "
                   "all-residue summary of mutated contacts (needs .done dirs from run --DMFS).")
@click.option("--image-format", "image_formats", multiple=True, default=("png",),
              help="Figure format(s); may be repeated. Default: png.")
@click.option("--render-structure", is_flag=True, default=False,
              help="Add PyMOL 3-D structure panels (requires pymol in PATH). For shards, coordinates "
                   "come from the structure tables written by `run --shard-save-structure`.")
@click.option("--residue", "residues", multiple=True, metavar="[CHAIN:]NUM",
              help="Draw the per-residue contact figure for this residue, e.g. --residue 45 "
                   "--residue A:120. Repeatable. Needs DMFS data (run --DMFS). Drawn for "
                   "every pairwise mode present — restrict with e.g. "
                   "--mode configurational. The single-residue 20-variant plot is also "
                   "drawn when a singleresidue scan exists.")
@click.option("--workers", "-w", default=1, type=int, show_default=True,
              help="Parallel processes for .done directories.")
@click.option("--task-index", default=0, type=int, help="0-based job-array index.")
@click.option("--num-tasks", default=1, type=int, help="Total array tasks; splits the .done list.")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Print each figure path as it is written.")
def plot_cmd(inputs, output_dir, modes, image_formats, render_structure, residues, workers,
             task_index, num_tasks, verbose):
    """Re-draw all plots from existing results — no frustration is recomputed.

    INPUTS may be any mix of: a single <stem>.done directory; a directory containing many
    .done directories; a text file listing such paths (one per line); or a parquet / hdf5 /
    h5native shard directory from `run --shard-output`.

    \b
    pytorch_frustratometer plot results/1abc.done
    pytorch_frustratometer plot results/ -w 16
    pytorch_frustratometer plot done_list.txt --mode singleresidue --image-format svg
    pytorch_frustratometer plot shards/ -o replots/
    """
    from concurrent.futures import ProcessPoolExecutor
    from .plots.replot import discover, replot_shard_dir, _wanted_modes

    wanted = _wanted_modes(modes)
    try:
        done_dirs, shard_dirs = discover(inputs)
    except (FileNotFoundError, ValueError) as exc:
        raise click.UsageError(str(exc)) from exc
    if not done_dirs and not shard_dirs:
        raise click.UsageError("no .done directories or parquet/hdf5/h5native shards found in INPUTS")
    if shard_dirs and not output_dir:
        raise click.UsageError("--output-dir is required when plotting from shards")

    out = Path(output_dir) if output_dir else None
    if num_tasks > 1:
        done_dirs = done_dirs[task_index::num_tasks]
    total = 0
    failures = []

    if done_dirs:
        click.echo(f"[plot] {len(done_dirs)} .done director{'y' if len(done_dirs) == 1 else 'ies'}", err=True)
        jobs = [(d, wanted, out, tuple(residues)) for d in done_dirs]
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(
                    max_workers=min(workers, len(jobs)), initializer=_plot_worker_init,
                    initargs=(image_formats, render_structure, verbose)) as pool:
                results = pool.map(_plot_one_done, jobs)
                results = list(results)
        else:
            _plot_worker_init(image_formats, render_structure, verbose)
            results = [_plot_one_done(j) for j in jobs]
        for path, n, err in results:
            total += n
            if err:
                failures.append((path, err))

    if shard_dirs:
        _plot_worker_init(image_formats, render_structure, verbose)
        for sd in shard_dirs:
            click.echo(f"[plot] shards: {sd}", err=True)
            total += replot_shard_dir(sd, wanted, out, render_structure=render_structure,
                                       residues=tuple(residues))

    click.echo(f"[plot] drew {total} figure set(s)", err=True)
    for path, err in failures:
        click.echo(f"[plot] FAILED {path}: {err}", err=True)
    if failures:
        raise click.ClickException(f"{len(failures)} input(s) failed")


if __name__ == "__main__":
    cli()
