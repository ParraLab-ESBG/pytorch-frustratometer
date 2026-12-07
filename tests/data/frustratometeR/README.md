# Frustratometer reference outputs

Reference outputs for `tests/test_frustratometer_parity.py`, from the AWSEM Frustratometer. Its `SeqDist`
option (3 or 12) changes only which residue pairs count toward the residue density -- not the contacts.
The contacts are the same at both values: `|i-j| >= 2` within a chain, closer than 9.5 A. Pairs of
residues in different chains count toward the density at any separation.

**These files do not all come from the same era, and `SeqDist=3` means different things in each.**
Measured by running frustratometeR 0.1.0 directly (2026-11-26, `1l63.pdb`, electrostatics off):

- **Current frustratometeR** uses `burial_min_sep = SeqDist` for both values, with no exception:
  `SeqDist=3` reproduces at `burial_min_sep=3` and `SeqDist=12` at `burial_min_sep=12`, each to
  5e-4 -- the files' 3-decimal precision -- on `DensityRes` *and* `NativeEnergy`, in all three modes.
- **The AWSEM Frustratometer web server, and the R package's 2020 `lmp_serial_3` binary**, instead
  count same-chain pairs with `|i-j| >= 2` at `SeqDist=3`, which is `burial_min_sep=1`. That is the
  published AWSEM definition: the local density excludes only the i±1 sequence neighbours.

So the three `*_seqsep_3` directories below record AWSEM-era behaviour and **do not** match what
current frustratometeR produces at `SeqDist=3` -- a fresh run differs from `1l63_kelec_0_seqsep_3`
by 3.008 (`DensityRes`), 2.934 (`NativeEnergy`) and 3.253 (`FrstIndex`). The `*_seqsep_12`
directories do *agree* with the current release -- a fresh `SeqDist=12` run differs from
`1l63_kelec_0_seqsep_12` by **0.0000 on every column** -- but that says nothing about where they
came from: `SeqDist=12` agrees with either convention for free, because `|i-j| > 12` and
`|i-j| >= 13` are the same filter. The Source column below is the authority on provenance.

They are kept because the AWSEM density is a real behaviour worth a regression fixture, and PTF's
`burial_min_sep=1` default implements it deliberately. They are simply not frustratometeR parity
references, and the tests that use them are named accordingly. See
ParraLab-ESBG/pytorch-frustratometer#1.

| Directory | Source | Structure | Electrostatics K | `SeqDist` | reproduced at `burial_min_sep` | agrees with current FR? |
|---|---|---|---|---|---|---|
| `1r69_kelec_4.15_seqsep_3` | web server | `1r69.pdb` | 4.15 | 3 | 1 | no -- AWSEM-era |
| `1l63_kelec_0_seqsep_3` | web server | `1l63.pdb` | 0 (off) | 3 | 1 | no -- AWSEM-era |
| `1l63_kelec_0_seqsep_12` | web server | `1l63.pdb` | 0 (off) | 12 | 12 | yes, but `SeqDist=12` cannot discriminate |
| `1r69_split_kelec_0_seqsep_3` | R package, `SeqDist=3` binary of commit 11edd32 (2020) | `1r69_split.pdb` | off | 3 | 1 | no -- AWSEM-era |
| `1r69_split_kelec_0_seqsep_12` | R package | `1r69_split.pdb` | off | 12 | 12 | yes, same caveat |

The `burial_min_sep` column previously read 2 and 13, describing the separations as `>=`. The code
applies `|i-j| > burial_min_sep`, so the same filters are 1 and 12; the old values read as an
off-by-one and were reported as such in #1.

Note that `SeqDist=12` cannot distinguish the two conventions -- `|i-j| > 12` and `|i-j| >= 13` are
the same filter -- so the `*_seqsep_12` fixtures agree with both and only `SeqDist=3` separates them.

## Sources

- **Web server.** Outputs of the Frustratometer web server, copied without changes (directory and file
  names included) from the Python Frustratometer repository, `tests/data/` at commit 5f29641
  (github.com/cabb99/Frustratometer). The file names are server job IDs. The headers start with `#Res`.
- **R package.** frustratometeR 0.1.0 (github.com/proteinphysiologylab/frustratometeR, commit fe2d6aa), run
  with R 4.3.3. The headers start with `Res`. Each mode and `SeqDist` was a separate call:

  ```r
  frustratometeR::calculate_frustration(PdbFile = "1r69_split.pdb", Mode = <"singleresidue"|"mutational"|"configurational">,
                                        SeqDist = <3|12>, Electrostatics_K = NULL,
                                        Graphics = FALSE, Visualization = FALSE, ResultsDir = <one directory per call>)
  ```

- **The `SeqDist=3` split references** used the package's earlier `SeqDist=3` LAMMPS binary,
  `inst/Scripts/lmp_serial_3` at commit 11edd32 (2020-09-30).
  - The LAMMPS input template was the package's own, except for `atom_style peptide`, the atom style that
    binary reads. The template used it until commit c3df550.
  - That binary, run the same way on `1r69.pdb`, reproduces the web server's `1r69_kelec_0_seqsep_3` files
    exactly, frustration indices included.

## Structures

- `1r69.pdb` and `1l63.pdb` are copied from the same Python Frustratometer commit.
- `1r69_split.pdb` is `1r69.pdb` with residues 31-63 relabeled as chain B, and a TER record
  (`TER 228 SER A 30`) between the chains. Residue numbers, coordinates and every other record are
  unchanged. The two sides of the break, A30 and B31, are in contact. This script makes it:

  ```python
  out, last_chain_a_atom = [], None
  for line in open("1r69.pdb"):
      is_residue_record = line.startswith(("ATOM  ", "HETATM", "TER   "))
      residue = int(line[22:26]) if is_residue_record else None
      if is_residue_record and line[21] == "A" and 31 <= residue <= 63:
          if last_chain_a_atom is not None:
              serial = int(last_chain_a_atom[6:11]) + 1
              out.append(f"TER   {serial:5d}      {last_chain_a_atom[17:20]} A{last_chain_a_atom[22:26]}".ljust(80) + "\n")
              last_chain_a_atom = None
          line = line[:21] + "B" + line[22:]
      elif line.startswith("ATOM  ") and line[21] == "A" and residue < 31:
          last_chain_a_atom = line
      out.append(line)
  open("1r69_split.pdb", "w").writelines(out)
  ```
