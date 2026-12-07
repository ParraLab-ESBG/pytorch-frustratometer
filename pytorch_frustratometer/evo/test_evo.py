#!/usr/bin/env python3
"""Test the evo pipeline against 100 random FunFams from CATH_EXPANSION_28K.

Samples N_SAMPLE FunFam directories that have all three expected sub-paths:
  Data/*.done          -- FrustratometeR .done trees
  MSA_Clean_aux.fasta  -- pre-aligned MSA
  OutPutFiles/         -- reference FrustratometeR evo output

Creates done_dirs.txt and msa_paths.txt in OUT_DIR, runs the evo pipeline,
then compares IC_SingleRes.tsv against the reference and writes comparison.tsv.

Usage (from repo root on the server):
    source .venv/bin/activate
    python results/evo_test/test_evo.py [--n 100] [--seed 42] [--plots] [--dry-run]
"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

BASE    = Path("/gpfs/scratch/cns133/mfernan3_2/CATH_EXPANSION_28K/results_seqdist3")
REPO    = Path("/gpfs/projects/bsc08/bsc504628/frustration/PytorchFrustratometer")
OUT_DIR = Path("/gpfs/scratch/bsc08/bsc504628/frustration/evo_test")
REF_LOG = Path("/gpfs/scratch/cns133/mfernan3_2/CATH_EXPANSION_28K/my_runs_cathed_expansion28K.txt")

# Reference IC file names to try (FrustratometeR may spell it differently)
_REF_IC_NAMES = (
    "IC_SingleRes.tsv",
    "IC_singleResidue.tsv",
    "IC_singleresidue.tsv",
    "IC_SingleResidue.tsv",
)


def _ref_ic(fam_dir: Path, ref_dir: Path):
    """Find the reference IC_SingleRes file, trying several naming conventions.

    The real data table has no extension; the .txt variant is a JSON visualization — skip it.
    """
    # FrustratometeR canonical name: IC_SingleRes_{FFID} (no extension)
    fam_suffix = fam_dir.name.removeprefix("FrustraEvo_")
    p = ref_dir / ("IC_SingleRes_%s" % fam_suffix)
    if p.exists():
        return p
    # Legacy tsv names (plain IC_SingleRes.tsv, etc.)
    for name in _REF_IC_NAMES:
        p = ref_dir / name
        if p.exists():
            return p
    # Glob — exclude .txt which is the JSON visualization file
    matches = [f for f in sorted(ref_dir.glob("IC_SingleRes*")) if f.suffix != ".txt"]
    return matches[0] if matches else None


# ── ref-protein map ───────────────────────────────────────────────────────────

def parse_ref_log(log_path: Path) -> dict:
    """Return {job_id: ref_protein} from my_runs_cathed_expansion28K.txt."""
    import re
    ref_map = {}
    pattern = re.compile(r"--JobId\s+(\S+).*?--ref\s+(\S+)")
    for line in log_path.read_text().splitlines():
        m = pattern.search(line)
        if m:
            ref_map[m.group(1)] = m.group(2)
    return ref_map


# ── sampling ──────────────────────────────────────────────────────────────────

def find_valid_fams(base: Path):
    valid = []
    for fam_dir in sorted(base.iterdir()):
        if not fam_dir.is_dir():
            continue
        data_dir = fam_dir / "Data"
        msa_file = fam_dir / "MSA_Clean_aux.fasta"
        ref_dir  = fam_dir / "OutPutFiles"
        if not data_dir.is_dir() or not msa_file.exists() or not ref_dir.is_dir():
            continue
        if not any(data_dir.glob("*.done")):
            continue
        valid.append(fam_dir)
    return valid


# ── comparison ────────────────────────────────────────────────────────────────

def compare(sampled, evo_out: Path):
    import numpy as np
    import pandas as pd

    rows = []
    for fam_dir in sampled:
        stem = fam_dir.name
        our_file = evo_out / stem / "IC_SingleRes.tsv"
        ref_dir  = fam_dir / "OutPutFiles"

        status = ""
        our_len = ref_len = 0
        state_agree = pmin_corr = float("nan")

        if not our_file.exists():
            status = "MISSING_OUTPUT"
        else:
            our = pd.read_csv(our_file, sep="\t")
            our_len = len(our)
            ref_ic = _ref_ic(fam_dir, ref_dir)

            if ref_ic is None:
                # show what's actually in OutPutFiles to help debug naming
                contents = [f.name for f in ref_dir.iterdir()] if ref_dir.is_dir() else []
                status = "NO_REF (%s)" % (", ".join(contents[:5]) or "empty")
            else:
                ref = pd.read_csv(ref_ic, sep="\t")
                ref_len = len(ref)

                def _col(df, *names):
                    for name in names:
                        c = next((c for c in df.columns if c.lower() == name.lower()), None)
                        if c:
                            return c
                    return None

                # Check reference proteins
                our_prot = our["Prot_Ref"].iloc[0] if "Prot_Ref" in our.columns and our_len else None
                ref_prot = ref["Prot_Ref"].iloc[0] if "Prot_Ref" in ref.columns and ref_len else None
                same_ref = our_prot == ref_prot

                if same_ref and "Num_Ref" in our.columns and "Num_Ref" in ref.columns:
                    # Same reference protein: join on Num_Ref for exact positional comparison
                    merged = our.merge(ref, on="Num_Ref", suffixes=("_our", "_ref"))
                    n = len(merged)
                    our_sc = _col(merged, "FrustrationState_our", "FrustrationState")
                    ref_sc = _col(merged, "FrustIC_ref", "FrustrationState_ref", "FrustIC")
                    if our_sc and ref_sc and n:
                        norm = lambda s: s.astype(str).str.upper().str[:3]
                        state_agree = (norm(merged[our_sc]).values == norm(merged[ref_sc]).values).mean()
                    for our_try, ref_try in (("pMin_our", "%Min_ref"), ("ICMin_our", "ICMin_ref")):
                        oc = _col(merged, our_try)
                        rc = _col(merged, ref_try)
                        if oc and rc and n > 1:
                            pmin_corr = float(np.corrcoef(merged[oc].fillna(0).values,
                                                          merged[rc].fillna(0).values)[0, 1])
                            break
                    status = "OK" if n == ref_len else "LEN_MISMATCH (%d vs %d, %d matched)" % (our_len, ref_len, n)
                else:
                    # Different reference protein: distribution comparison
                    our_sc = _col(our, "FrustrationState")
                    ref_sc = _col(ref, "FrustIC", "FrustrationState")
                    if our_sc and ref_sc:
                        norm = lambda s: s.astype(str).str.upper().str[:3]
                        our_states = norm(our[our_sc]).value_counts(normalize=True)
                        ref_states = norm(ref[ref_sc]).value_counts(normalize=True)
                        all_states = set(our_states.index) | set(ref_states.index)
                        state_agree = sum(min(our_states.get(s, 0), ref_states.get(s, 0)) for s in all_states)
                    for our_try, ref_try in (("ICMin", "ICMin"), ("pMin", "%Min")):
                        oc = _col(our, our_try)
                        rc = _col(ref, ref_try)
                        if oc and rc and our_len > 1 and ref_len > 1:
                            a = np.sort(our[oc].dropna().values)
                            b = np.sort(ref[rc].dropna().values)
                            min_n = min(len(a), len(b))
                            if min_n > 1:
                                pmin_corr = float(np.corrcoef(a[:min_n], b[:min_n])[0, 1])
                            break
                    status = "DIFF_REF (%s / %s)" % (our_prot, ref_prot)

        flag = "  " if status == "OK" else "!!"
        print(
            f"{flag} {stem:50s}  {status}  "
            f"state_agree={state_agree:.2%}  pMin_corr={pmin_corr:.3f}"
        )
        rows.append({
            "family":       stem,
            "status":       status,
            "our_len":      our_len,
            "ref_len":      ref_len,
            "state_agree":  state_agree,
            "pmin_corr":    pmin_corr,
        })

    summary = pd.DataFrame(rows)
    out_csv = evo_out / "comparison.tsv"
    summary.to_csv(out_csv, sep="\t", index=False)

    ok = (summary["status"] == "OK").sum()
    diff_ref = summary["status"].str.startswith("DIFF_REF").sum()
    print(f"\n{'─'*70}")
    print(f"Compared {len(sampled)} families — {ok} OK, {diff_ref} diff-ref, {len(sampled)-ok-diff_ref} issues")
    if ok:
        good = summary[summary["status"] == "OK"]
        print(f"Mean state_agree : {good['state_agree'].mean():.2%}")
        print(f"Mean pMin_corr   : {good['pmin_corr'].mean():.3f}")
    print(f"Saved: {out_csv}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n",       type=int, default=100, help="Number of FunFams to sample")
    ap.add_argument("--seed",    type=int, default=42)
    ap.add_argument("--plots",   action="store_true", help="Generate plots (slower)")
    ap.add_argument("--dry-run", action="store_true", help="Write input files but skip evo run")
    ap.add_argument("--skip-run", action="store_true",
                    help="Skip evo run, go straight to comparison (output must already exist)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── discover ──────────────────────────────────────────────────────────────
    print(f"Scanning {BASE} …", flush=True)
    all_fams = find_valid_fams(BASE)
    print(f"Found {len(all_fams)} valid FunFams")
    if not all_fams:
        sys.exit("No valid FunFam directories found — check BASE path")

    # ── sample ────────────────────────────────────────────────────────────────
    random.seed(args.seed)
    sampled = random.sample(all_fams, min(args.n, len(all_fams)))
    print(f"Sampled {len(sampled)} FunFams (seed={args.seed})")

    # ── write input files ─────────────────────────────────────────────────────
    done_txt = OUT_DIR / "done_dirs.txt"
    msa_txt  = OUT_DIR / "msa_paths.txt"
    fam_list = OUT_DIR / "funfam_list.txt"
    refs_txt = OUT_DIR / "refs_map.txt"

    done_txt.write_text("\n".join(str(f / "Data") for f in sampled) + "\n")
    msa_txt.write_text("\n".join(str(f / "MSA_Clean_aux.fasta") for f in sampled) + "\n")
    fam_list.write_text("\n".join(f.name for f in sampled) + "\n")

    # per-family reference proteins from the original FrustraEvo run log
    ref_log_map = parse_ref_log(REF_LOG) if REF_LOG.exists() else {}
    refs_lines = []
    for fam_dir in sampled:
        job_id = fam_dir.name.removeprefix("FrustraEvo_")
        # family name as known to the evo pipeline = parent dir name of the MSA
        fam_name = fam_dir.name   # e.g. FrustraEvo_3.80.10.10-FF-000098
        ref_id = ref_log_map.get(job_id, "")
        if ref_id:
            refs_lines.append("%s\t%s" % (fam_name, ref_id))
    refs_txt.write_text("\n".join(refs_lines) + ("\n" if refs_lines else ""))

    print(f"Wrote {done_txt}")
    print(f"Wrote {msa_txt}")
    print(f"Wrote {fam_list}")
    print(f"Wrote {refs_txt} ({len(refs_lines)}/{len(sampled)} refs found)")

    if args.dry_run:
        print("--dry-run: stopping before evo run")
        return

    # ── run evo ───────────────────────────────────────────────────────────────
    evo_out = OUT_DIR / "evo_output"
    if not args.skip_run:
        cmd = [
            sys.executable, "-m", "pytorch_frustratometer", "evo",
            "--done-dir", str(done_txt),
            "--msa",      str(msa_txt),
            "--out-dir",  str(evo_out),
        ] + (["--ref-map", str(refs_txt)] if refs_lines else []) \
          + ([] if args.plots else ["--no-plots"])
        print("\nRunning:", " ".join(str(c) for c in cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=REPO)

    # ── compare ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("Comparing results …")
    compare(sampled, evo_out)


if __name__ == "__main__":
    main()
