# pytorch-frustratometer

A PyTorch implementation of the [FrustratometeR](https://github.com/proteinphysiologylab/frustratometeR) for GPU-accelerated protein frustration analysis.

The Frustratometer quantifies local energetic frustration in protein structures by measuring how optimal each residue or contact is relative to the sequence and structural context. This package re-implements the algorithm in PyTorch, enabling batch processing and GPU acceleration across four frustration modes: single-residue, mutational, configurational, and smooth.

![Frustration modes overview](docs/fig1_latest_28oct2026.png)

## Installation

```bash
pip install pytorch-frustratometer
```

For a source install with uv:

```bash
git clone https://github.com/ParraLab-ESBG/pytorch-frustratometer.git
cd pytorch-frustratometer
uv sync
source .venv/bin/activate
```

See the [installation guide](docs/installation.md) for CPU-only and CUDA-specific setups.

## Command-line usage

`--mode all` runs `singleresidue`, `mutational`, and `configurational`. Select `smooth` for the fast, decoy-free pairwise mode. Repeat `--mode` to combine modes.

```bash
# Run single-residue, mutational, and configurational frustration
pytorch_frustratometer --structure my_protein.pdb

# Select modes and write results to a specific directory
pytorch_frustratometer -s my_protein.pdb -m singleresidue -m mutational -o results/

# Run configurational or smooth frustration on its own
pytorch_frustratometer -s my_protein.pdb -m configurational -o results_configurational/
pytorch_frustratometer -s my_protein.pdb -m smooth -o results_smooth/

# Process a directory of structures
pytorch_frustratometer -s /path/to/pdbs/ -m singleresidue -o results/
```

### Plotting

Use `--draw-figure` during calculation, or use `plot` to redraw figures from existing results. Repeat `--image-format` to save multiple formats, such as PNG, SVG, or PDF.

```bash
pytorch_frustratometer -s my_protein.pdb --draw-figure --image-format png -o plotted/
pytorch_frustratometer plot results/my_protein.done --image-format svg --image-format pdf
```

### Output formats

By default, each structure gets a `.done/` directory with text frustration tables and a PDB file. For larger datasets, write Parquet, tabular HDF5, or native HDF5 shards with `--shard-format parquet`, `hdf5`, or `h5native`.

```bash
pytorch_frustratometer -s /path/to/pdbs/ -m singleresidue \
  --shard-output shards/ --shard-format parquet
```

Run `pytorch_frustratometer --help` for available options.

## Documentation

- [Installation](docs/installation.md) covers source installs and CPU and CUDA environments.
- [Command-line usage and run options](docs/cli.md) and [subcommand options](docs/subcommands.md)
- [Frustration modes and DMFS](docs/frustration-modes.md)
- [Output files and figures](docs/outputs.md)
- [Trajectories and dynamic clustering](docs/trajectories.md)
- [Dataset processing, shards, and indexing](docs/shards.md)
- [FrustraEvo](docs/frustraevo.md) is **experimental** and needs further testing and validation before production use.
- [Python API](docs/python-api.md) and [package layout](docs/package-layout.md)

## Citation

If you use this package, please cite the PyTorch Frustratometer preprint:

> Draizen EJ, Jaafari H, Bueno C, Llaberia A, Clark F, Galpern EA, Simonetti FL, Freiberger MI, Wolynes PG, Ferreiro DU, Parra RG. "PyTorch Frustratometer: An Ultra-fast, Parallelized Tool for Proteome-Scale Local Energetic Frustration Analysis." *bioRxiv* (2026). https://doi.org/10.64898/2026.11.06.764892

Please also cite the original Frustratometer:

> Ferreiro DU, Hegler JA, Komives EA, Wolynes PG. "Localizing frustration in native proteins and protein assemblies." *PNAS* (2007). https://doi.org/10.1073/pnas.0709915104

> Parra RG et al. "Protein Frustratometer 2: a tool to localize energetic frustration in protein molecules, now with electrostatics." *Nucleic Acids Research* (2016). https://doi.org/10.1093/nar/gkw304

> Rausch AO et al. "FrustratometeR: an R-package to compute local frustration in protein structures, point mutants and MD simulations." *Bioinformatics* (2021). https://doi.org/10.1093/bioinformatics/btab176

If you use the `smooth` mode, please also cite:

> Guan X et al. "Predicting protein conformational motions using energetic frustration analysis and AlphaFold2." *PNAS* (2024). https://doi.org/10.1073/pnas.2410662121

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You are free to share and adapt this work, provided appropriate credit is given.
