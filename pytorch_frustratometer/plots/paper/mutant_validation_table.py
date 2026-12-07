#!/usr/bin/env python3
"""
Write burial-min-sep=1 versions of the mutant-validation CSV(s).

For every row, recompute from the burial1 xtal outputs
    fi_wt_pt      WT residue FI           (pytorch_burial1_wt  *.pdb_singleresidue)
    fi_mut_pt     mutant residue FI       (pytorch_burial1_mut *.pdb_singleresidue)
    fi_dms_wt_pt  DMS estimate of the mutation from the WT structure
                  (pytorch_burial1_wt *.pdb_singleresidue_mutations)
and save `<name>_burial1.csv` next to the input (all other columns unchanged).

Usage (default input: results/mutant_validation/mutant_validation.csv):
    python make_mutant_validation_burial1.py
    python make_mutant_validation_burial1.py path/to/mutants_a.csv path/to/mutants_b.csv
"""
import sys
import argparse
from pathlib import Path

import pandas as pd

# Repo root when running from a source checkout; override with --val-dir otherwise.
REPO            = Path(__file__).resolve().parents[3]
DEFAULT_VAL_DIR = REPO / "results" / "mutant_validation"


def get_frust_at_pos(path, pos):
    """Line-scan a singleresidue file for the FrstIndex at residue pos (None if absent)."""
    pos_s = str(int(pos))
    n = len(pos_s)
    try:
        with open(path) as f:
            next(f)
            for line in f:
                if len(line) > n and line[n] in (' ', '\t') and line[:n] == pos_s:
                    parts = line.split()
                    if parts[0] == pos_s:
                        return float(parts[-1])
    except FileNotFoundError:
        print(f"  missing file: {path}", flush=True)
    return None


_mut_cache = {}
def load_mutations_file(path):
    """All-string table of a *.pdb_singleresidue_mutations file (cached).
    dtype=str because insertion-code residues (e.g. '51A') make `Res` non-numeric."""
    if path not in _mut_cache:
        _mut_cache[path] = pd.read_csv(path, sep=r'\s+', dtype=str,
                                       usecols=['Res', 'AA_native', 'AA_mutant', 'FrstIndex'])
    return _mut_cache[path]


def dms_fi(path, res, wt_aa, mut_aa):
    mdf = load_mutations_file(path)
    m = mdf[(mdf['Res'] == str(int(res))) &
            (mdf['AA_native'] == wt_aa) & (mdf['AA_mutant'] == mut_aa)]
    return float(m.iloc[0]['FrstIndex']) if not m.empty else float("nan")


def convert(csv_in, val_dir):
    burial1_wt  = val_dir / "pytorch_burial1_wt"
    burial1_mut = val_dir / "pytorch_burial1_mut"

    df = pd.read_csv(csv_in)
    for col in ('fi_wt_pt', 'fi_mut_pt', 'fi_dms_wt_pt'):
        df[col] = float("nan")

    for i, row in df.iterrows():
        wt, mut = row['wt_pdb'].lower(), row['mut_pdb'].lower()
        wt_fd  = burial1_wt  / f"{wt}_A.done/FrustrationData"
        mut_fd = burial1_mut / f"{mut}_A.done/FrustrationData"

        fi_wt  = get_frust_at_pos(wt_fd  / f"{wt}_A.pdb_singleresidue",  row['wt_pdb_res'])
        fi_mut = get_frust_at_pos(mut_fd / f"{mut}_A.pdb_singleresidue", row['mut_pdb_res'])
        mut_file = wt_fd / f"{wt}_A.pdb_singleresidue_mutations"
        fi_dms = (dms_fi(mut_file, row['wt_pdb_res'], row['wt_aa'], row['mut_aa'])
                  if mut_file.exists() else float("nan"))

        df.at[i, 'fi_wt_pt']     = fi_wt  if fi_wt  is not None else float("nan")
        df.at[i, 'fi_mut_pt']    = fi_mut if fi_mut is not None else float("nan")
        df.at[i, 'fi_dms_wt_pt'] = fi_dms
        if fi_wt is None or fi_mut is None or pd.isna(fi_dms):
            print(f"  warning: incomplete values for {row.get('mutation', i)} "
                  f"(wt={fi_wt}, mut={fi_mut}, dms={fi_dms})", flush=True)

    # abbreviate organism names once, after the row loop
    for col in ('wt_organism', 'mut_organism'):
        df[col] = df[col].apply(
            lambda r: f"{r[0]}. {r.split()[1]}" if isinstance(r, str) and len(r.split()) > 1 else r)

    out = csv_in.with_name(f"{csv_in.stem}_burial1.csv")
    df.to_csv(out, index=False)
    n_ok = int(df[['fi_wt_pt', 'fi_mut_pt', 'fi_dms_wt_pt']].notna().all(axis=1).sum())
    print(f"Saved: {out}  ({n_ok}/{len(df)} rows complete)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csvs', nargs='*', type=Path,
                    help="mutant CSV(s) to convert "
                         "(default: <val-dir>/mutant_validation.csv)")
    ap.add_argument('--val-dir', type=Path, default=DEFAULT_VAL_DIR,
                    help="directory holding mutant_validation.csv and the "
                         "pytorch_burial1_{wt,mut} trees "
                         f"(default: {DEFAULT_VAL_DIR})")
    args = ap.parse_args()
    for csv_in in (args.csvs or [args.val_dir / "mutant_validation.csv"]):
        print(f"Converting {csv_in}", flush=True)
        convert(csv_in, args.val_dir)


if __name__ == '__main__':
    main()
