"""FrustraEvo computations on flat (ragged) tensors, with no padding and no per-protein loops.

All alignments of a pass are stored back to back: every cell (family, sequence, column) is one
element of a 1-D tensor, and ``cell_row`` / ``cell_fcol`` say which sequence and which
(family, column) it belongs to. Statistics are then ``bincount`` / ``unique`` over index keys and
contact counts are sparse ``(family, column_i, column_j)`` keys.

Nothing here touches the file system; ``batch.py`` writes the results.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .msa import GAP
from .shards import AA_ORDER, ONE_TO_THREE

STATES = ("MIN", "NEU", "MAX", "N/A")  # state index: 0 MIN, 1 NEU, 2 MAX, 3 not aligned
NA = 3
SINGLE_CUTOFFS = (0.55, -1.0)  # MIN above, MAX below
PAIR_CUTOFFS = (0.78, -1.0)
EXPECTED = torch.tensor([0.4, 0.5, 0.1], dtype=torch.float64)  # background MIN / NEU / MAX
BACKGROUND_ENTROPY = float(-(EXPECTED * EXPECTED.log2()).sum())
MIN_SEQUENCES = 3
_AA_CODES = torch.tensor([ord(c) for c in AA_ORDER] + [0], dtype=torch.uint8)  # index 20 = no residue
_AA_THREE = np.array([ONE_TO_THREE[c] for c in AA_ORDER] + ["-"], dtype=object)


def _segment_start(sizes):
    return torch.cumsum(sizes, 0) - sizes


def _first_per_group(group, mask, n_groups):
    """Smallest row index with ``mask`` in each group (``len(mask)`` where there is none)."""
    out = torch.full((n_groups,), len(mask), dtype=torch.long)
    rows = torch.arange(len(mask))[mask]
    return out.scatter_reduce(0, group[mask], rows, "amin")


@dataclass
class Flat:
    """Many families' alignments as flat tensors (cells = sequence x column)."""
    names: list
    ids: np.ndarray             # [R] sequence ids
    row_fam: torch.Tensor       # [R] family of each sequence
    row_start: torch.Tensor     # [R] first cell of each sequence
    row_pid: torch.Tensor       # [R] index into the shard store (-1 = not in shards)
    row_dup: torch.Tensor       # [R] id already used by an earlier sequence (each protein belongs to one family)
    row_isref: torch.Tensor     # [R] id equals the requested reference
    require_ref: bool           # False when ref=None: MSA column positions are used instead of residue numbers
    fam_n: torch.Tensor         # [F] sequences per family
    fam_len: torch.Tensor       # [F] alignment columns per family
    fam_col_start: torch.Tensor  # [F] first (family, column) index
    fam_cell_start: torch.Tensor  # [F] first cell of the family
    msa: torch.Tensor           # [C] uint8 ASCII
    cell_row: torch.Tensor      # [C]
    cell_col: torch.Tensor      # [C]
    cell_fcol: torch.Tensor     # [C]
    fcol_fam: torch.Tensor      # [sum L] family of each (family, column)


def build_flat(families, store, ref=None) -> Flat:
    """``families`` is ``[(name, ids, seqs)]`` with equal-length ``seqs`` inside a family.

    ref=None    — no reference; Num_Ref will be MSA column indices (default)
    ref='auto'  — pick the sequence with fewest gaps per family
    ref='first' — use the first MSA entry of each family as reference
    ref=<id>    — use the given protein id across all families
    ref=<dict>  — map of {family_name: protein_id} for per-family references
    """
    F = len(families)
    fam_n = torch.tensor([len(f[1]) for f in families])
    fam_len = torch.tensor([len(f[2][0]) for f in families])
    ids = np.array([i for f in families for i in f[1]], dtype=object)
    data = bytearray("".join(s for f in families for s in f[2]).encode("ascii"))
    msa = torch.frombuffer(data, dtype=torch.uint8)

    row_fam = torch.repeat_interleave(torch.arange(F), fam_n)
    row_len = fam_len[row_fam]
    row_start = _segment_start(row_len)
    cell_row = torch.repeat_interleave(torch.arange(len(ids)), row_len)
    cell_col = torch.arange(len(msa)) - row_start[cell_row]
    fam_col_start = _segment_start(fam_len)
    fam_names = [f[0] for f in families]

    require_ref = ref is not None  # None = no reference mode
    row_isref = torch.zeros(len(ids), dtype=torch.bool)
    if isinstance(ref, dict):
        ref_arr = np.array([ref.get(fam_names[fi]) for fi in row_fam.numpy()], dtype=object)
        row_isref = torch.from_numpy(ids == ref_arr)
        require_ref = any(v is not None for v in ref.values())
    elif ref == "first":
        row_isref[_segment_start(fam_n)] = True
    elif ref not in (None, "auto"):
        row_isref = torch.from_numpy(ids == ref)

    return Flat(
        names=fam_names, ids=ids, row_fam=row_fam, row_start=row_start,
        row_pid=store.index(ids),
        row_dup=torch.tensor(pd.Series(ids).duplicated().to_numpy()),
        row_isref=row_isref, require_ref=require_ref,
        fam_n=fam_n, fam_len=fam_len, fam_col_start=fam_col_start,
        fam_cell_start=_segment_start(fam_n * fam_len), msa=msa,
        cell_row=cell_row, cell_col=cell_col, cell_fcol=fam_col_start[row_fam][cell_row] + cell_col,
        fcol_fam=torch.repeat_interleave(torch.arange(F), fam_len),
    )


@dataclass
class Aligned:
    """Per-protein frustration mapped onto the reference columns of every family."""
    flat: Flat
    reason: np.ndarray          # [R] "" if the sequence is used, else why it was dropped
    valid: torch.Tensor         # [R] sequence used
    ref_row: torch.Tensor       # [F] reference sequence (-1 = family unusable)
    n_valid: torch.Tensor       # [F]
    fam_ok: torch.Tensor        # [F]
    keep: torch.Tensor          # [sum L] column is a reference column
    pos: torch.Tensor           # [sum L] 1-based rank of a kept column within its family
    is_res: torch.Tensor        # [C]
    ordinal: torch.Tensor       # [C] residue index within its sequence
    n_res: torch.Tensor         # [R]
    idx: torch.Tensor           # [C] row in the shard store (0 where there is no residue)
    inside: torch.Tensor        # [C] cell holds a residue present in the store
    active: torch.Tensor        # [C] cell in a used sequence and a reference column
    store: object


def align(flat: Flat, store) -> Aligned:
    """Sequence check against the shards, reference choice and column selection (all families at once)."""
    R, F = len(flat.ids), len(flat.names)
    is_res = flat.msa != GAP
    excl = is_res.long().cumsum(0) - is_res.long()
    ordinal = excl - excl[flat.row_start][flat.cell_row]
    n_res = torch.zeros(R, dtype=torch.long).index_add_(0, flat.cell_row, is_res.long())

    pid = flat.row_pid
    in_store = pid >= 0
    pid0 = pid.clamp(min=0)
    length = store.length[pid0]
    idx = store.offset[pid0][flat.cell_row] + ordinal
    inside = is_res & in_store[flat.cell_row] & (ordinal < length[flat.cell_row])
    idx = torch.where(inside, idx, 0)
    letter = _AA_CODES[store.cols["AA"][idx].long()]
    bad = is_res & ~(inside & (letter == flat.msa))
    n_bad = torch.zeros(R, dtype=torch.long).index_add_(0, flat.cell_row, bad.long())
    valid = in_store & (n_bad == 0) & (n_res == length) & ~flat.row_dup
    reason = np.where(valid.numpy(), "", np.where(~in_store.numpy(), "not in shards", np.where(
        flat.row_dup.numpy(), "duplicate id", "sequence mismatch")))

    if flat.row_isref.any():
        candidate = valid & flat.row_isref
    elif flat.require_ref:  # fewest gaps = most residues
        score = torch.where(valid, n_res, -1)
        best = torch.full((F,), -1).scatter_reduce(0, flat.row_fam, score, "amax")
        candidate = valid & (score == best[flat.row_fam])
    else:
        candidate = torch.zeros(R, dtype=torch.bool)  # no reference needed
    first = _first_per_group(flat.row_fam, candidate, F)
    ref_row = torch.where(first < R, first, -1)
    n_valid = torch.zeros(F, dtype=torch.long).index_add_(0, flat.row_fam, valid.long())
    fam_ok = (n_valid >= MIN_SEQUENCES)
    if flat.require_ref:
        fam_ok = fam_ok & (ref_row >= 0)

    fcol_col = torch.arange(len(flat.fcol_fam)) - flat.fam_col_start[flat.fcol_fam]
    if flat.require_ref:
        ref_start = flat.row_start[ref_row.clamp(min=0)]
        keep = is_res[ref_start[flat.fcol_fam] + fcol_col] & fam_ok[flat.fcol_fam]
    else:
        # keep every column that has at least one residue across any sequence
        has_res = torch.zeros(len(flat.fcol_fam), dtype=torch.long)
        has_res.index_add_(0, flat.cell_fcol, is_res.long())
        keep = (has_res > 0) & fam_ok[flat.fcol_fam]
    excl_keep = keep.long().cumsum(0) - keep.long()
    pos = excl_keep - excl_keep[flat.fam_col_start][flat.fcol_fam] + 1

    valid = valid & fam_ok[flat.row_fam]
    active = valid[flat.cell_row] & keep[flat.cell_fcol]
    return Aligned(flat, reason, valid, ref_row, n_valid, fam_ok, keep, pos, is_res, ordinal, n_res,
                   idx, inside, active, store)


def cell_values(al: Aligned, cells):
    """Frustration index, residue number, amino-acid index and chain at the given cells."""
    store, inside, idx = al.store, al.inside[cells], al.idx[cells]
    fi = torch.where(inside, store.cols["FrstIndex"][idx], float("nan"))
    res = torch.where(inside, store.cols["Res"][idx], -1)
    aa = torch.where(inside, store.cols["AA"][idx].long(), len(AA_ORDER))
    chain = np.where(inside.numpy(), store.cols["ChainRes"][idx.numpy()], "N/A")
    return fi, res, aa, chain


def single_state(fi):
    state = torch.ones(fi.shape, dtype=torch.long)
    state[fi > SINGLE_CUTOFFS[0]] = 0
    state[fi < SINGLE_CUTOFFS[1]] = 2
    state[torch.isnan(fi)] = NA
    return state


def _entropy(p):
    """-sum p log2 p over the last dimension, with 0 log 0 = 0."""
    return -(torch.special.xlogy(p, p) / math.log(2)).sum(-1) + 0.0


def frustration_ic(counts: torch.Tensor):
    """Information content from MIN/NEU/MAX counts ``[K, 3]`` (``Logo.R``).

    Returns ``freq [K, 3]``, ``ic [K, 3]``, ``h [K]`` (total IC after the small-sample
    correction) and ``conserved [K]`` (state index). Columns without observations are NaN.
    """
    counts = counts.double()
    total = counts.sum(-1)
    freq = counts / total[:, None]
    h = BACKGROUND_ENTROPY - _entropy(freq) - (3 - 1) / (2 * math.log(2) * total)
    n_min, n_neu, n_max = counts.unbind(-1)
    conserved = torch.where(
        n_max > n_neu,
        torch.where(n_max > n_min, 2, 0),
        torch.where(n_neu > n_min, 1, 0),
    )
    return freq, freq * h[:, None], h, conserved


@dataclass
class ColumnStats:
    counts: torch.Tensor        # [sum L, 3] MIN / NEU / MAX per (family, column)
    freq: torch.Tensor
    ic: torch.Tensor
    h: torch.Tensor
    conserved: torch.Tensor
    entropy: torch.Tensor       # [sum L] sequence entropy (bits)
    sym_col: torch.Tensor       # sparse symbol counts: (family, column) ...
    sym_code: torch.Tensor      # ... ASCII code ...
    sym_count: torch.Tensor     # ... and count


def column_stats(al: Aligned, cells: torch.Tensor, state: torch.Tensor) -> ColumnStats:
    """Frustration and sequence statistics of every (family, column) in one sparse pass.

    ``cells`` are the active cells and ``state`` their state index.
    """
    flat = al.flat
    n_cols = len(flat.fcol_fam)
    fcol = flat.cell_fcol[cells]
    counts = torch.bincount(fcol * 4 + state, minlength=n_cols * 4).view(n_cols, 4)[:, :3]
    freq, ic, h, conserved = frustration_ic(counts)

    key, count = torch.unique(fcol * 128 + flat.msa[cells].long(), return_counts=True)
    sym_col, sym_code = key // 128, key % 128
    p = count.double() / al.n_valid[flat.fcol_fam[sym_col]]
    entropy = torch.zeros(n_cols, dtype=torch.float64).index_add_(
        0, sym_col, -torch.special.xlogy(p, p) / math.log(2)) + 0.0
    return ColumnStats(counts.double(), freq, ic, h, conserved, entropy, sym_col, sym_code, count)


# ── pairwise contacts ─────────────────────────────────────────────────────────

@dataclass
class Pairs:
    store: object               # flat Store with Res1 / Res2 / FrstIndex
    ord1: torch.Tensor          # [records] residue ordinal of Res1 within its protein (-1 = unknown)
    ord2: torch.Tensor
    owner: torch.Tensor         # [records] single-residue store entry owning each record (-1 = none)
    of_res: torch.Tensor        # [S] pair-store entry of each single-residue store entry (-1 = none)


def prepare_pairs(res_store, pair_store) -> Pairs:
    """Resolve pairwise residue numbers to residue ordinals (searchsorted on (protein, residue) keys)."""
    S = len(res_store.ids)
    owner_entry = res_store.index(pair_store.ids)                       # [P]
    owner = torch.repeat_interleave(owner_entry, pair_store.length)     # [records]
    of_res = torch.full((S,), -1, dtype=torch.long)
    has = owner_entry >= 0
    of_res[owner_entry[has]] = torch.arange(len(owner_entry))[has]
    if not len(res_store.cols["Res"]) or not len(owner):
        empty = torch.full_like(owner, -1)
        return Pairs(pair_store, empty, empty.clone(), owner, of_res)

    res = res_store.cols["Res"].long()
    pair_res = torch.cat([pair_store.cols["Res1"], pair_store.cols["Res2"]]).long()
    low = min(int(res.min()), int(pair_res.min()))
    span = max(int(res.max()), int(pair_res.max())) - low + 1
    key = torch.repeat_interleave(torch.arange(S), res_store.length) * span + (res - low)
    order = torch.argsort(key)
    sorted_key = key[order]
    ords = []
    for column in ("Res1", "Res2"):
        want = owner.clamp(min=0) * span + (pair_store.cols[column].long() - low)
        at = torch.searchsorted(sorted_key, want).clamp(max=len(sorted_key) - 1)
        found = (owner >= 0) & (sorted_key[at] == want)
        ords.append(torch.where(found, order[at] - res_store.offset[owner.clamp(min=0)], -1))
    return Pairs(pair_store, ords[0], ords[1], owner, of_res)


@dataclass
class ContactStats:
    fam: torch.Tensor           # [K] family
    c1: torch.Tensor            # [K] alignment columns (0-based, within the family's MSA)
    c2: torch.Tensor
    counts: torch.Tensor        # [K, 3] MIN / NEU / MAX observations
    conts: torch.Tensor
    freq: torch.Tensor          # fraction of the family's proteins with the contact
    p: torch.Tensor
    h: torch.Tensor
    ic: torch.Tensor
    ic_total: torch.Tensor
    h_total: torch.Tensor
    state: torch.Tensor


def contact_stats(al: Aligned, pairs: Pairs) -> ContactStats:
    """Conservation of contact frustration, restricted to contacts of each family's reference."""
    flat = al.flat
    rows = torch.nonzero(al.valid).squeeze(1)

    # column of the o-th residue of every sequence, stored sparsely (one entry per residue)
    res_offset = _segment_start(al.n_res)
    rescol = torch.full((int(al.n_res.sum()),), -1, dtype=torch.long)
    cells = torch.nonzero(al.is_res & al.valid[flat.cell_row]).squeeze(1)
    rescol[res_offset[flat.cell_row[cells]] + al.ordinal[cells]] = flat.cell_col[cells]

    # each protein sits in exactly one alignment row, so every contact record maps straight to a row
    row_of_pid = torch.full((len(pairs.of_res),), -1, dtype=torch.long)
    row_of_pid[flat.row_pid[rows]] = rows
    owned = row_of_pid[pairs.owner.clamp(min=0)]
    record = torch.nonzero((pairs.owner >= 0) & (owned >= 0)).squeeze(1)
    row = owned[record]
    fam = flat.row_fam[row]

    def column(ordinal):
        col = torch.where(ordinal >= 0, rescol[res_offset[row] + ordinal.clamp(min=0)], -1)
        kept = al.keep[flat.fam_col_start[fam] + col.clamp(min=0)]
        return torch.where((col >= 0) & kept, col, -1)

    a, b = column(pairs.ord1[record]), column(pairs.ord2[record])
    c1, c2 = torch.minimum(a, b), torch.maximum(a, b)
    ok = (c1 >= 0) & (c1 < c2)
    width = int(flat.fam_len.max())
    key = (fam * width + c1) * width + c2
    is_ref = row == al.ref_row[fam]
    ok &= torch.isin(key, key[ok & is_ref])  # only contacts present in the reference

    fi = pairs.store.cols["FrstIndex"][record]
    state = torch.ones_like(key)
    state[fi >= PAIR_CUTOFFS[0]] = 0
    state[fi <= PAIR_CUTOFFS[1]] = 2
    cell, n = torch.unique(key[ok] * 3 + state[ok], return_counts=True)
    unique_key, inverse = torch.unique(cell // 3, return_inverse=True)
    counts = torch.zeros(len(unique_key), 3, dtype=torch.long)
    counts[inverse, cell % 3] = n

    conts = counts.sum(1)
    kept = conts > 1
    unique_key, counts, conts = unique_key[kept], counts[kept].double(), conts[kept].double()
    kfam = unique_key // (width * width)
    p = counts / conts[:, None]
    h = -torch.special.xlogy(p, p) / math.log(2) + 0.0
    h_total = h.sum(1)
    ic_total = BACKGROUND_ENTROPY - h_total
    return ContactStats(
        kfam, (unique_key % (width * width)) // width, unique_key % width, counts, conts,
        conts / al.n_valid[kfam], p, h, ic_total[:, None] * p, ic_total, h_total, counts.argmax(1))


def amino_acid_names(aa) -> np.ndarray:
    return _AA_THREE[np.asarray(aa)]
