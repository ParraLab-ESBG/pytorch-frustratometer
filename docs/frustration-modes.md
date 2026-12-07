# Frustration modes

## Exact single-residue and mutational frustration

Single-residue and mutational frustration use no random decoys. Single-residue frustration
evaluates all 20 amino acids at each position, and mutational frustration all 20 x 20 amino-acid
pairs at each contact. The decoy mean and standard deviation are the weighted moments over the
decoy distribution: the limit of infinitely many sampled decoys.

Configurational frustration samples `--decoys` decoys (100 000 by default), one decoy set per
protein. `--use-c-rand` samples `--decoys` decoys in every mode, to reproduce the C random stream
of the AWSEM LAMMPS code.

## Decoy distributions

The `--decoy-distribution` option controls how amino acid decoys are drawn when computing
the frustration index.  All modes (singleresidue, mutational, configurational) respect it.
For single-residue and mutational frustration it sets the weight of each decoy amino acid.

| Value | Description |
|-------|-------------|
| `sequence` *(default)* | Sample uniformly from the protein's own sequence composition. AA types absent from the sequence are never drawn as decoys. |
| `pseudocount` | Add 1 virtual count per AA type before normalising. Every one of the 20 standard AAs can appear as a decoy — useful when a protein has unusual or very short sequences. |
| `sequence_exclude_native` | Like `sequence`, but the native AA at each position is excluded (decoy ≠ native). |
| `pseudocount_exclude_native` | Like `pseudocount`, but the native AA at each position is excluded. |

```bash
# Pseudocount — all 20 AAs can appear even if absent from the sequence
pytorch_frustratometer -s my_protein.pdb --decoy-distribution pseudocount

# Exclude the native AA from the decoy distribution
pytorch_frustratometer -s my_protein.pdb --decoy-distribution sequence_exclude_native

# Via Python API
from pytorch_frustratometer import Frustratometer, Coefficients

coeff  = Coefficients.from_dict({"tert_frust_decoy_distribution": "pseudocount"})
model  = Frustratometer("all", coefficients=coeff)
result = model.from_pdb("my_protein.pdb")
```

## Deep Mutational Frustration Scanning (DMFS)

The increased computational efficiency of PyTorch Frustratometer enables ultra-fast Deep Mutational
Frustration Scanning (DMFS), named in analogy to Deep Mutational Scanning (DMS) experiments, in
which changes in local frustration are calculated for every position and all alternative amino acid
identities for a given structure.

DMFS writes the full exhaustive mutation energy tables — every amino acid substitution at every
position or contact — alongside the standard frustration output:

```bash
pytorch_frustratometer -s my_protein.pdb --DMFS
```

Three tables are written per protein (one per mode that was run):

| File | Contents |
|------|----------|
| `<stem>.pdb_singleresidue_mutations` | 20 AA × L rows — single-residue substitution energies |
| `<stem>.pdb_mutational_mutations` | 20×20 AA × E rows — pairwise contact substitution energies |
| `<stem>.pdb_configurational_mutations` | 20×20 AA × E rows — pair substitutions scored against the configurational decoy background |

```bash
# DMFS on a whole directory, sharded
pytorch_frustratometer -s /path/to/pdbs/ --DMFS --shard-output ./shards/

# Via Python API
from pytorch_frustratometer import Frustratometer, Coefficients

coeff = Coefficients.from_dict({"run_dmfs": True})
model = Frustratometer("all", coefficients=coeff)
result = model.from_pdb("my_protein.pdb")
```

### DMFS schema

All three modes report `NativeEnergy` and `MutantEnergy`. Single-residue scans identify one position and enumerate 20 amino acids. Mutational and configurational scans identify both contact endpoints and enumerate 400 amino-acid pairs. Here, `L` is the number of residues and `E` is the number of contacts.

| Field | Single-residue | Mutational and configurational |
|-------|----------------|--------------------------------|
| Residue identity | `Res`, `ChainRes` | `Res1`, `Res2`, `ChainRes1`, `ChainRes2` |
| Native amino acids | `AA_native` in text and tabular shards, `AA` in H5Native | `AA1_native`, `AA2_native` in text, `AA1`, `AA2` in shards |
| Substituted amino acids | `AA_mutant` in text and tabular shards, implicit on the 20-column H5Native axis | `AA1_mutant`, `AA2_mutant` in text and tabular shards, `all_aas` in H5Native |
| Frustration index | `ScanFrstIndex` in tabular shards, `FrstIndex` in text and H5Native | `FrstIndex` when available |
| Frustration state | `ScanFrstState` in tabular shards, `FrstState` in H5Native | `FrstState` when available |

Parquet and tabular HDF5 store one row per substitution with an `entry` identifier in `singleresidue_mutations`, `mutational_dmfs`, or `configurational_dmfs`. H5Native stores scans as arrays of shape `[L, 20]` or `[E, 400]` in the corresponding per-protein `*_dmfs` groups. Configurational shards can also include `DecoyMean` and `DecoyStd`, stored as columns in tabular shards and attributes in H5Native.

## Mode summary

| Mode | Output | Description |
|------|--------|-------------|
| `singleresidue` | Per-residue index | How optimal is this residue in its local context? |
| `mutational` | Per-contact index | Averaged over all amino acid substitutions at each contact |
| `configurational` | Per-contact index | Averaged over decoy backbone conformations |
| `smooth` | Per-contact index | F̃ᵢⱼ = −(Fᵢ + Fⱼ) derived from the single-residue index |

Each mode classifies contacts/residues as **highly frustrated**, **neutral**, or **minimally frustrated** using the standard Frustratometer thresholds.

The `smooth` mode ([Guan et al. 2024](https://doi.org/10.1073/pnas.2410662121)) is a fast, decoy-free pairwise index derived directly from single-residue scores. It runs singleresidue once and requires no additional sampling, making it much cheaper than mutational or configurational. It is not included in `all` and must be requested explicitly.

[Back to the README](../README.md)
