"""Run FrustraEvo over many families (e.g. FunFams) with minimal file writes.

Shards are read once per batch of families into flat tensors; every family of a pass is then
aligned and analysed together (see ``core``), and per family only the result tables and
figures are written, plus one ``summary.tsv``.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import core, plots
from .msa import read_msa
from .shards import PAIR_MODES, read_shards
from .FrustratometeR_legacy_parser import read_store

CONTACT_LABELS = {"mutational": "Mut", "configurational": "Conf"}
SUMMARY_COLUMNS = ["family", "status", "n_sequences", "n_used", "reference", "length", "dropped", "message", "seconds"]


def _bounds(sorted_family, n_families):
    """Slice boundaries of each family in an array sorted by family."""
    return torch.searchsorted(sorted_family, torch.arange(n_families + 1)).tolist()


def analyse(flat, store, pairs=None):
    """Align every family of ``flat`` and compute all statistics; returns one dict per family.

    A dict is either ``{"error": message}`` or the family's tables and plot inputs.
    """
    al = core.align(flat, store)
    F = len(flat.names)
    cells = torch.nonzero(al.active).squeeze(1)
    fi, res, aa, chain = core.cell_values(al, cells)
    state = core.single_state(fi)
    stats = core.column_stats(al, cells, state)

    # reference residue of every kept column
    kept = torch.nonzero(al.keep).squeeze(1)
    kept_fam = flat.fcol_fam[kept]
    ref_cell = flat.row_start[al.ref_row.clamp(min=0)][kept_fam] + (kept - flat.fam_col_start[kept_fam])
    _, ref_res, ref_aa, ref_chain = core.cell_values(al, ref_cell)
    kept_b = _bounds(kept_fam, F)

    cell_fam = flat.row_fam[flat.cell_row[cells]]
    cell_b = _bounds(cell_fam, F)
    cell_row = flat.cell_row[cells]
    cell_pos = al.pos[flat.cell_fcol[cells]]
    sym_fam = flat.fcol_fam[stats.sym_col]
    sym_b = _bounds(sym_fam, F)

    contacts = {}
    for mode, pair in (pairs or {}).items():
        contacts[mode] = _contact_tables(al, pair, mode)

    results = []
    for f in range(F):
        if not al.fam_ok[f]:
            results.append({"error": _failure(al, f)})
            continue
        s, e = kept_b[f], kept_b[f + 1]
        kc = kept[s:e]
        length = e - s
        pos = list(range(1, length + 1))
        has_ref = int(al.ref_row[f]) >= 0
        if has_ref:
            ref_name = flat.ids[int(al.ref_row[f])]
            num_ref = ref_res[s:e].numpy()
            aa_ref = core.amino_acid_names(ref_aa[s:e])
        else:
            ref_name = ""
            num_ref = np.arange(1, length + 1)
            aa_ref = ["-"] * length
        ic = pd.DataFrame({
            "Res": pos, "AA_Ref": aa_ref, "Num_Ref": num_ref,
            "Prot_Ref": ref_name,
            "pMin": stats.freq[kc, 0], "pNeu": stats.freq[kc, 1], "pMax": stats.freq[kc, 2],
            "CantMin": stats.counts[kc, 0], "CantNeu": stats.counts[kc, 1], "CantMax": stats.counts[kc, 2],
            "ICMin": stats.ic[kc, 0], "ICNeu": stats.ic[kc, 1], "ICMax": stats.ic[kc, 2],
            "ICTot": stats.h[kc], "FrustrationState": np.array(core.STATES)[stats.conserved[kc]],
        })
        cs, ce = cell_b[f], cell_b[f + 1]
        rows = cell_row[cs:ce]
        equivalences = pd.DataFrame({
            "Protein": flat.ids[rows.numpy()], "Position": cell_pos[cs:ce].numpy(),
            "Res": res[cs:ce].numpy(), "AA": core.amino_acid_names(aa[cs:ce]),
            "FrstIndex": fi[cs:ce].numpy(), "State": np.array(core.STATES)[state[cs:ce]],
            "Chain": chain[cs:ce],
        })
        # sequence-symbol counts of the kept columns as a dense [length, 128] table for the logo
        ss, se = sym_b[f], sym_b[f + 1]
        in_kept = al.keep[stats.sym_col[ss:se]]
        column_counts = np.zeros((length, 128))
        column_counts[(al.pos[stats.sym_col[ss:se]][in_kept] - 1).numpy(),
                      stats.sym_code[ss:se][in_kept].numpy()] = stats.sym_count[ss:se][in_kept].numpy()
        n_used = int(al.n_valid[f])
        result = {
            "ic": ic, "equivalences": equivalences, "column_counts": column_counts, "length": length,
            "seq_entropy": pd.DataFrame({"Position": pos, "Entropy": stats.entropy[kc]}),
            "ids": flat.ids[torch.nonzero(al.valid & (flat.row_fam == f)).squeeze(1).numpy()],
            "state": state[cs:ce].reshape(n_used, length).numpy(),
            "aa_names": core.amino_acid_names(aa[cs:ce]).reshape(n_used, length),
            "contacts": {}, "reference": ref_name, "n_used": n_used,
            "dropped": _dropped(al, f),
        }
        for mode, (missing, tables) in contacts.items():
            if missing[f]:
                result = {"error": "no %s shard data for %d proteins" % (mode, missing[f])}
                break
            result["contacts"][mode] = tables[f]
        results.append(result)
    return results


def _failure(al, f):
    if al.ref_row[f] < 0 and al.flat.require_ref:
        reasons = pd.Series(al.reason[(al.flat.row_fam == f).numpy()]).replace("", pd.NA).dropna().value_counts()
        detail = ", ".join("%d %s" % (n, why) for why, n in reasons.items())
        return "no usable reference sequence (%s)" % (detail or "no sequences")
    return "only %d of %d sequences match the shards" % (al.n_valid[f], al.flat.fam_n[f])


def _dropped(al, f):
    rows = torch.nonzero((al.flat.row_fam == f) & torch.from_numpy(al.reason != "")).squeeze(1).numpy()
    return "; ".join("%s (%s)" % (al.flat.ids[r], al.reason[r]) for r in rows)


def _contact_tables(al, pairs, mode):
    """Per-family contact tables of one mode, plus the number of proteins without shard data."""
    flat, F = al.flat, len(al.flat.names)
    no_data = al.valid & (pairs.of_res[flat.row_pid.clamp(min=0)] < 0)
    missing = torch.zeros(F, dtype=torch.long).index_add_(0, flat.row_fam, no_data.long()).tolist()
    stats = core.contact_stats(al, pairs)
    ref_start = flat.row_start[al.ref_row.clamp(min=0)][stats.fam]
    _, res1, aa1, chain1 = core.cell_values(al, ref_start + stats.c1)
    _, res2, aa2, chain2 = core.cell_values(al, ref_start + stats.c2)
    pos1 = al.pos[flat.fam_col_start[stats.fam] + stats.c1]
    pos2 = al.pos[flat.fam_col_start[stats.fam] + stats.c2]
    ref_names = flat.ids[al.ref_row.clamp(min=0)[stats.fam].numpy()]
    p, h, ic = stats.p, stats.h, stats.ic
    table = pd.DataFrame({
        "Res1": pos1.numpy(), "Res2": pos2.numpy(),
        "AA1": core.amino_acid_names(aa1), "AA2": core.amino_acid_names(aa2),
        "NumRes1_Ref": res1.numpy(), "Chain1_Ref": chain1, "NumRes2_Ref": res2.numpy(), "Chain2_Ref": chain2,
        "Prot_Ref": ref_names,
        "NoContacts": stats.conts.numpy(), "FreqConts": stats.freq.numpy(),
        "pNEU": p[:, 1], "pMIN": p[:, 0], "pMAX": p[:, 2],
        "HNEU": h[:, 1], "HMIN": h[:, 0], "HMAX": h[:, 2], "Htotal": stats.h_total.numpy(),
        "ICNEU": ic[:, 1], "ICMIN": ic[:, 0], "ICMAX": ic[:, 2], "ICtotal": stats.ic_total.numpy(),
        "FstConserved": np.array(core.STATES)[stats.state],
    })
    bounds = _bounds(stats.fam, F)
    return missing, [table.iloc[bounds[f]:bounds[f + 1]].reset_index(drop=True) for f in range(F)]


def write_family(result, directory, make_plots=True):
    """Write one family's tables (and figures) into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tsv = dict(sep="\t", index=False, float_format="%.6g")
    result["ic"].to_csv(directory / "IC_SingleRes.tsv", **tsv)
    result["seq_entropy"].to_csv(directory / "SeqIC.tsv", **tsv)
    result["equivalences"].to_csv(directory / "Equivalences.tsv.gz", **tsv)
    for mode, table in result["contacts"].items():
        table.to_csv(directory / ("IC_%s.tsv" % CONTACT_LABELS[mode]), **tsv)
    if not make_plots:
        return
    plots.plot_frustration_logo(result["ic"], result["column_counts"], directory / "FrustrationLogo.png")
    plots.plot_msfa(result["ids"], result["state"], result["aa_names"], directory / "MSFA.png")
    for mode, table in result["contacts"].items():
        if len(table):
            plots.plot_contact_ic(table, result["length"], mode.capitalize(),
                                  directory / ("CMaps_%s" % CONTACT_LABELS[mode]))


def run(items, shard_dir, out_dir, ref=None, batch_size=50, cmaps=False, make_plots=True,
        max_cells=30_000_000, overwrite=False, summary_file="summary.tsv", log=print,
        done_sources=None, ref_map=None, fmt="legacy"):
    """Analyse the families in ``items`` (``[(name, msa_path)]``); returns (and writes) the summary table.

    This experimental implementation is under active development and has had
    limited testing. Use the original FrustraEvo for research analyses.

    Families are read ``batch_size`` at a time (one scan of the shards per batch) and analysed in
    passes of at most ``max_cells`` alignment cells (sequences x columns, no padding).

    fmt='legacy'  — per-family TSV files (default)
    fmt='parquet' — no per-family dirs; writes IC_SingleRes_all.parquet with a Family column
    """
    # Derive parquet suffix from summary file: "summary_0042.tsv" -> "_0042"
    _stem = Path(summary_file).stem  # "summary" or "summary_0042"
    _sfx = _stem[len("summary"):]    # "" or "_0042"
    combined_path = Path(out_dir) / ("IC_SingleRes_all%s.parquet" % _sfx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    todo = []
    skipped_names = set()
    previous = pd.read_csv(out_dir / summary_file, sep="\t").set_index("family") \
        if (out_dir / summary_file).exists() else pd.DataFrame()
    for name, path in items:
        if fmt == "parquet":
            already_done = (not previous.empty and name in previous.index
                            and previous.loc[name, "status"] == "ok")
        else:
            already_done = (out_dir / name / "IC_SingleRes.tsv").exists()
        if not overwrite and already_done:
            skipped_names.add(name)
            rows.append({"family": name, **previous.loc[name].to_dict()} if name in previous.index
                        else _row(name, "ok", message="already done"))
        else:
            todo.append((name, path))
    # Load skipped-family rows from the existing combined file *before* opening the writer,
    # so we can prepend them without reading and writing the same file simultaneously.
    combined_skipped = None
    if fmt == "parquet" and skipped_names and combined_path.exists():
        import pyarrow.parquet as _pq
        combined_skipped = _pq.read_table(str(combined_path),
                                          filters=[("Family", "in", list(skipped_names))])

    combined_tmp = combined_path.with_name(combined_path.name + ".tmp")
    combined_writer = None  # opened lazily on first successful family; writes to .tmp

    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        loaded = []
        for name, path in chunk:
            try:
                ids, seqs = read_msa(path)
                loaded.append((name, ids, seqs))
            except Exception as exc:  # unreadable / ragged alignment
                rows.append(_row(name, "failed", message="cannot read MSA: %s" % exc))
        wanted = {seqid for _, ids, _ in loaded for seqid in ids}
        log("batch %d-%d: reading data for %d proteins" % (start + 1, start + len(chunk), len(wanted)))
        store = read_store(shard_dir, done_sources, wanted)
        pairs = {mode: core.prepare_pairs(store, read_store(shard_dir, done_sources, wanted, mode))
                 for mode in PAIR_MODES} if cmaps else None

        for group in _passes(loaded, max_cells // (10 if cmaps else 1)):
            tick = time.time()
            effective_ref = ref_map if ref_map is not None else ref
            flat = core.build_flat(group, store, effective_ref)
            for (name, ids, _), result in zip(group, analyse(flat, store, pairs)):
                if "error" in result:
                    rows.append(_row(name, "failed", len(ids), message=result["error"], tick=tick))
                    log("%s: failed (%s)" % (name, result["error"]))
                else:
                    if fmt == "parquet":
                        import pyarrow as _pa, pyarrow.parquet as _pq
                        ic = result["ic"].copy()
                        ic.insert(0, "Family", name)
                        table = _pa.Table.from_pandas(ic, preserve_index=False)
                        if combined_writer is None:
                            combined_writer = _pq.ParquetWriter(str(combined_tmp), table.schema)
                            if combined_skipped is not None and len(combined_skipped):
                                combined_writer.write_table(combined_skipped)
                                combined_skipped = None  # free memory
                        combined_writer.write_table(table)
                    else:
                        write_family(result, out_dir / name, make_plots)
                    rows.append(_row(name, "ok", len(ids), result=result, tick=tick))
                    log("%s: ok" % name)
        del store, pairs

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    summary.to_csv(out_dir / summary_file, sep="\t", index=False)
    if fmt == "parquet":
        if combined_writer:
            combined_writer.close()
            combined_tmp.replace(combined_path)
        elif combined_skipped is not None and len(combined_skipped):
            # all families were skipped — just write the recovered rows
            import pyarrow.parquet as _pq
            _pq.write_table(combined_skipped, str(combined_path))
    return summary


def _passes(families, max_cells):
    """Consecutive groups of families with at most ``max_cells`` cells in total (at least one family)."""
    group, cells = [], 0
    for family in families:
        size = len(family[1]) * len(family[2][0])
        if group and cells + size > max_cells:
            yield group
            group, cells = [], 0
        group.append(family)
        cells += size
    if group:
        yield group


def unique_names(paths):
    stems = [Path(p).stem for p in paths]
    if len(set(stems)) == len(stems):
        return stems
    # stems clash — try parent directory names (e.g. all files named MSA_Clean_aux.fasta)
    parents = [Path(p).parent.name for p in paths]
    if len(set(parents)) == len(parents):
        return parents
    # last resort: parent/stem with dedup suffix
    seen, names = {}, []
    for path in paths:
        key = "%s/%s" % (Path(path).parent.name, Path(path).stem)
        seen[key] = seen.get(key, 0) + 1
        names.append(key if seen[key] == 1 else "%s_%d" % (key, seen[key]))
    return names


def _row(name, status, n_sequences=0, result=None, tick=None, message=""):
    return {
        "family": name, "status": status, "n_sequences": n_sequences,
        "n_used": result["n_used"] if result else 0,
        "reference": result["reference"] if result else "",
        "length": result["length"] if result else 0,
        "dropped": result["dropped"] if result else "",
        "message": message, "seconds": round(time.time() - tick, 2) if tick else 0,
    }
