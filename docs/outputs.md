# Output structure

Each structure produces a `<stem>.done/` directory:

```
<output_dir>/
└── <stem>.done/
    ├── FrustrationData/
    │   ├── <stem>.pdb                         # structure with frustration index in B-factors
    │   │                                      #   (skipped with --no-pdb-write)
    │   ├── <stem>.pdb.repair.log              # human-readable log of every structural modification
    │   │                                      #   made during PDB parsing (gaps inserted, backbone
    │   │                                      #   atoms reconstructed, CB/O placed, residues excluded)
    │   │                                      #   (skipped with --no-pdb-write)
    │   ├── <stem>.pdb.repair_map.tsv          # TSV mapping new_idx ↔ orig_idx for every residue,
    │   │                                      #   with chain, auth_seq, and status columns
    │   │                                      #   (skipped with --no-pdb-write)
    │   ├── <stem>.pdb_singleresidue            # per-residue frustration TSV
    │   ├── <stem>.pdb_mutational               # per-contact mutational frustration TSV
    │   ├── <stem>.pdb_configurational          # per-contact configurational frustration TSV
    │   ├── <stem>.pdb_smooth                   # per-contact smooth frustration TSV
    │   ├── <stem>.pdb_mutational_5adens        # residue density file (mutational)
    │   ├── <stem>.pdb_configurational_5adens   # residue density file (configurational)
    │   ├── <stem>.pdb_singleresidue_mutations  # 20-AA × L mutation energy table (--DMFS)
    │   ├── <stem>.pdb_mutational_mutations     # 20×20 × E pair mutation table (--DMFS)
    │   └── <stem>.pdb_configurational_mutations  # configurational mutation table (--DMFS)
    └── Visualizations/                        # created by --draw-figure, --write-pymol, or --write-mvsj
        ├── <stem>_singleresidue.<fmt>          # per-residue frustration line plot (--draw-figure)
        ├── <stem>_mutational.<fmt>             # NxN contact map (--draw-figure)
        ├── <stem>_configurational.<fmt>        # NxN contact map (--draw-figure)
        ├── <stem>.pdb_singleresidue.pml        # PyMOL colouring script (--write-pymol)
        ├── <stem>.pdb_mutational.pml
        ├── <stem>.pdb_configurational.pml
        ├── <stem>.pdb_singleresidue.mvsj       # MolViewSpec scene (--write-mvsj)
        ├── <stem>.pdb_mutational.mvsj
        └── <stem>.pdb_configurational.mvsj
```

Only the files for the requested modes are written. The `_5adens` density files are always produced alongside `_mutational` and `_configurational` outputs.

## Repair log and residue mapping

When PDB output is enabled (i.e. `--no-pdb-write` is **not** set), two additional files are written alongside the output PDB recording every structural modification made during parsing:

**`<stem>.pdb.repair.log`** — one entry per modification, e.g.:
```
GAP_INSERTED: chain_index=0 residue_index=45 (auth 47)
BACKBONE_RECONSTRUCTED: chain_index=0 residue_index=46 (auth 48) missing=N method=ideal
EXCLUDED_PARTIAL_BB: chain_index=0 residue_index=51 (auth 53) (C missing in original PDB; C zeroed, residue excluded)
CB_PLACED: chain_index=0 residue_index=12 (auth 14)
O_PLACED: chain_index=0 residue_index=12 (auth 14)
```

Entry types:

| Entry | Meaning |
|-------|---------|
| `GAP_INSERTED` | Entire residue absent from PDB (jump in residue numbering); placeholder added |
| `BACKBONE_RECONSTRUCTED` | N/CA/C atom(s) were missing and rebuilt from ideal geometry; `missing=` lists which |
| `EXCLUDED_PARTIAL_BB` | Residue had N or CA but no C — excluded from calculations, C coordinate zeroed |
| `CB_PLACED` | β-carbon placed using ideal geometry |
| `O_PLACED` | Backbone carbonyl O placed using ideal geometry |
| `MODELLER_ADDED` / `MODELLER_REMOVED` | Residues added or dropped by MODELLER reconstruction |
| `EXCLUDED_C_ZERO` | On a re-run with a completed PDB, residue skipped because C is at origin (marked missing in the prior run) |

**`<stem>.pdb.repair_map.tsv`** — one row per residue in the output array, with columns:

| Column | Meaning |
|--------|---------|
| `new_idx` | 0-based position in the repaired output array |
| `orig_idx` | 0-based position in the original PDB array; **blank** for inserted gap slots |
| `chain` | Chain letter |
| `res_idx` | Sequential residue index |
| `auth_seq` | Original PDB residue number |
| `ins_code` | Insertion code (blank if none) |
| `status` | `original` / `gap_inserted` / `excluded` |

Use this table to map frustration scores back to original PDB residue numbers, or to identify which output positions correspond to synthesised gap residues.

## Figures

When `--draw-figure` is set, one figure per mode is written into `Visualizations/`:

- **Singleresidue**: per-residue frustration index line plot
- **Mutational / configurational**: NxN contact map with per-residue mean on top

Adding `--render-structure` embeds a PyMOL cartoon coloured by frustration class alongside the plot (requires `pymol` in PATH):

```bash
uv sync --extra pymol
# or
pip install "pytorch-frustratometer[pymol]"
```

Multiple formats can be requested together:

```bash
pytorch_frustratometer -s proteins/ -m all --draw-figure --image-format png --image-format svg -o results/
```

Full option reference:

```bash
pytorch_frustratometer --help
```

[Back to the README](../README.md)
