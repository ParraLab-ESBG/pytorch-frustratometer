"""Contact-level FrustraEvo figures: which conserved contacts touch the catalytic site.

FrustraEvo's contacts mode gives, for each pair of ungapped MSA columns, the frequency
of a contact between them and the information content each frustration state
contributes, summed into a FrustIC. The single-residue mode cannot answer the question
these two figures are for -- whether a redesign preserved the *network* around the
catalytic residues, or only the per-position classes.

Both read the table evo writes as ``IC_Mut.tsv`` / ``IC_Conf.tsv`` (and which
run_evo_ic republishes as ``IC_Mut_all.parquet`` / ``IC_Conf_all.parquet``):

    Res1, Res2                 the two ungapped MSA columns, 1-based
    NumRes1_Ref, NumRes2_Ref   the same contact in the reference's PDB numbering
    AA1, AA2                   three-letter residues at those columns
    FstConserved               the conserved state, MAX / MIN / NEU
    ICtotal                    the contact's FrustIC
    FreqConts                  how often the contact occurs across the ensemble

Catalytic residues get quoted in PDB numbering, which is NOT the MSA column index --
on 4BLM chain A the alignment starts at residue 31, so the two differ by 30 and using
the wrong pair silently selects the wrong contacts. Both functions therefore key on
``NumRes1_Ref``/``NumRes2_Ref`` when present and fall back to ``Res1``/``Res2``.

``catalytic_contact_bars`` compares arms: how many conserved catalytic contacts each
holds, split by state, with the share also present in a reference arm hatched. A
design can match the native per-residue classes while rewiring which positions those
residues are frustrated *against*, and the hatching is what separates the two.

``catalytic_contact_network`` draws one arm's catalytic contact network on a circle,
edges coloured by conserved state and catalytic nodes ringed, so the rewiring is
visible rather than inferred from counts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from biotite.sequence import GeneralSequence, LetterAlphabet, SequenceProfile
from biotite.sequence.align import Alignment
from biotite.sequence.graphics import plot_sequence_logo

from pytorch_frustratometer.plots.common import MODE_THRESHOLDS, fi_class

STATE_COLORS = {"MAX": "#D62728", "MIN": "#2CA02C", "NEU": "#9A9A9A"}
KEPT_WIDTH, CHANGED_WIDTH = 2.0, 4.2
# The two renderers disagree about dash specs and both bit in turn. A LineCollection
# multiplies the spec by the line width, so a literal (4, 4) at width 4.2 came out
# 16.8pt long -- more than most chords in the ring, leaving each changed edge all
# native colour or all gap, reading as kept. A FancyArrowPatch, which is what
# connectionstyle forces, does NOT scale, so dividing through for the first renderer
# then produced 1pt dashes under a 4.2pt line: solid again. Keep both forms and use
# the one that matches what is being drawn.
CHANGED_DASH = (0, (5.5, 4.0))                                   # patches, points
CHANGED_DASH_LINE = (0, (5.5 / CHANGED_WIDTH, 4.0 / CHANGED_WIDTH))   # Line2D legend
LOST_DASH = (0, (2.6, 2.6))
# Contacts that change class or fail to conserve are overwhelmingly sequence-local --
# on 4BLM nearly all of them span two to five residues. On a ring those are tiny chords
# between neighbouring nodes, drawn underneath the node markers and effectively
# invisible however they are styled. Bowing them into the interior gets them out from
# under the circles; the kept edges stay straight so the two read apart at a glance.
# rad is a FRACTION of the chord, so one value gives a near-adjacent pair almost no
# bow -- exactly the contacts that need it most. Size each edge's rad to reach a fixed
# depth instead, so a two-residue contact arcs as far off the ring as a long-range one.
CHANGED_DEPTH, LOST_DEPTH = 0.22, 0.16


def _bow(pos, u, v, depth):
    """An arc3 rad that bows this edge INTO the ring by roughly `depth` layout units.

    rad is a fraction of the chord, so a single value leaves near-adjacent pairs almost
    straight -- and those are the ones that need the bow, being hidden under their own
    node markers. Dividing through by the chord gives every edge a comparable bow.

    The sign decides which side it bends to. arc3 offsets the control point along the
    chord's perpendicular, so comparing that perpendicular against the midpoint's
    direction from the centre says which way is outward, and the bow is sent the other
    way: an arc that leaves the circle reads as a stray loop rather than a contact.
    """
    a, b = np.asarray(pos[u], dtype=float), np.asarray(pos[v], dtype=float)
    delta = b - a
    chord = float(np.hypot(*delta))
    rad = float(np.clip(depth / max(chord, 1e-6), 0.10, 0.9))
    perpendicular = np.array([-delta[1], delta[0]])
    if float(perpendicular @ (a + b)) < 0:      # arc3 bends opposite this perpendicular
        rad = -rad
    return "arc3,rad=%.3f" % rad
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
# Three orderings exist in this codebase and two of them are indexed into, so
# say which is which once, here, rather than leaving it to be rediscovered:
#
#   evo.core.STATES  = ("MIN", "NEU", "MAX", "N/A")   FrustraEvo's own index
#   fi_class         ->  0 = MAX (highly), 1 = NEU, 2 = MIN (minimally)
#
# Those two are REVERSED at 0 and 2. evo/batch.py indexes core.STATES to write
# the FrustrationState STRING, which is correct; but comparing a raw FrustraEvo
# class index against an fi_class index silently swaps highly- and
# minimally-frustrated. Convert through the names, never through the integer.
#
# STATE_ORDER below is a membership set for .isin() and is NOT index-ordered.
# Use CLASS_STATES when you need to index by fi_class.
STATE_ORDER = ("MAX", "MIN", "NEU")

#: fi_class index -> FrustraEvo state name. Index-ordered, unlike STATE_ORDER.
CLASS_STATES = ("MAX", "NEU", "MIN")
STATE_TO_CLASS = {s: i for i, s in enumerate(CLASS_STATES)}
NO_CALL = "no_call"
#: natively extreme: a neutral column can be neither kept nor lost
EXTREME_STATES = ("MAX", "MIN")
CATALYTIC_RING = "#4C7BD9"
NONCATALYTIC_RING = "#111111"


def ic_column(ic: pd.DataFrame) -> str:
    """The FrustIC column, whichever spelling this table uses.

    evo/batch.py writes the single-residue table with "ICTot" and the pair
    tables with "ICtotal". Hardcoding either one means the function works on
    half the tables FrustraEvo produces -- which is what _conserved did, and
    it went unnoticed because every call site here passes a pair table.
    """
    for name in ("ICtotal", "ICTot", "ICTotal"):
        if name in ic.columns:
            return name
    raise KeyError(f"no FrustIC column in {list(ic.columns)}")


def state_column(ic: pd.DataFrame) -> str:
    """Pair tables call it FstConserved, the single-residue one FrustrationState."""
    for name in ("FstConserved", "FrustrationState"):
        if name in ic.columns:
            return name
    raise KeyError(f"no conserved-state column in {list(ic.columns)}")


def conserved_mask(ic: pd.DataFrame, ic_threshold: float | None = 0.5) -> np.ndarray:
    """Boolean mask of rows where a real class cleared the IC threshold.

    Not merely IC > threshold: a row whose state is not one of the three
    classes is not a call either.
    """
    keep = ic[state_column(ic)].isin(STATE_ORDER).to_numpy()
    if ic_threshold is not None:
        keep = keep & (pd.to_numeric(ic[ic_column(ic)], errors="coerce")
                       > ic_threshold).to_numpy()
    return keep


def conserved_calls(ic: pd.DataFrame, ic_threshold: float | None = 0.5) -> np.ndarray:
    """The conserved state per row, or NO_CALL below the threshold."""
    return np.where(conserved_mask(ic, ic_threshold),
                    ic[state_column(ic)].to_numpy(), NO_CALL)


def extremes_mask(native_cls) -> np.ndarray:
    """Natively MAX or MIN, by fi_class index. The denominator for any
    retention number: a neutral column can be neither kept nor lost."""
    native_cls = np.asarray(native_cls)
    return (native_cls != 1) & (native_cls >= 0)


def _conserved(ic: pd.DataFrame, ic_threshold: float) -> pd.DataFrame:
    """Rows whose FrustIC clears the threshold and whose state is a real class."""
    return ic.loc[conserved_mask(ic, ic_threshold)]


def residue_columns(ic: pd.DataFrame):
    """The pair of columns holding PDB residue numbers.

    Prefer NumRes*_Ref: those are PDB numbers, while Res1/Res2 in the same
    table are ungapped MSA columns. Matching the latter against a pair shard's
    PDB-numbered Res1/Res2 silently loses most of the contacts.
    """
    if {"NumRes1_Ref", "NumRes2_Ref"} <= set(ic.columns):
        return "NumRes1_Ref", "NumRes2_Ref"
    return "Res1", "Res2"


_residue_columns = residue_columns     # the private name callers already use


def _catalytic_rows(ic: pd.DataFrame, catalytic) -> pd.DataFrame:
    c1, c2 = _residue_columns(ic)
    catalytic = set(int(c) for c in catalytic)
    touches = ic[c1].astype(int).isin(catalytic) | ic[c2].astype(int).isin(catalytic)
    return ic.loc[touches]


def pair_key(a, b) -> tuple:
    """One contact, canonicalised: (i,j) and (j,i) are the same contact."""
    a, b = int(a), int(b)
    return (a, b) if a <= b else (b, a)


def contact_keys(ic: pd.DataFrame) -> set:
    """Unordered contact identity for every row."""
    c1, c2 = residue_columns(ic)
    return {pair_key(a, b) for a, b in zip(ic[c1], ic[c2])}


_contact_keys = contact_keys          # the private name callers already use


def _residue_letters(ic: pd.DataFrame) -> dict:
    """Residue number -> one-letter code, read off the table's own AA1/AA2."""
    c1, c2 = _residue_columns(ic)
    letters = {}
    if {"AA1", "AA2"} <= set(ic.columns):
        for col, aa in ((c1, "AA1"), (c2, "AA2")):
            for res, code in zip(ic[col], ic[aa]):
                letters[int(res)] = THREE_TO_ONE.get(str(code).upper(), "")
    return letters


def catalytic_contact_bars(ic, catalytic, output, *, ic_threshold=0.5,
                           shared_with=None, shared_label="Shared contacts",
                           title=None, ylabel=None, annotate=True,
                           native_states=None):
    """How many conserved contacts at the catalytic site hold each frustration state.

    Three bars -- MAX, MIN, NEU -- counting the contacts that touch a catalytic residue
    and whose FrustIC clears the threshold. Conserved contacts are what the retention
    argument is about, and splitting them by state is what says whether the active site
    stayed frustrated where the native is frustrated.

    ``shared_with`` hatches the part of each bar also conserved in a second table, so a
    second ensemble, or the other frustration mode, can be read against this one
    without a second figure. ``ic`` may also be a mapping of label to frame, which
    groups the three bars per entry for comparing arms side by side.
    """
    grouped = isinstance(ic, dict)
    tables = ic if grouped else {"": ic}
    labels = list(tables)

    shared_keys = {}
    if shared_with is not None:
        ref = _contact_keys(_catalytic_rows(_conserved(shared_with, ic_threshold), catalytic))
        shared_keys = {label: ref for label in labels}

    counts, shared_counts = {}, {}
    for label in labels:
        rows = _catalytic_rows(_conserved(tables[label], ic_threshold), catalytic)
        for state in STATE_ORDER:
            keys = _contact_keys(rows.loc[rows["FstConserved"] == state])
            counts[(label, state)] = len(keys)
            shared_counts[(label, state)] = len(keys & shared_keys.get(label, set()))

    # how many contacts the native HAS in each class, so a bar can be read as a
    # fraction rather than a count -- 85 kept means nothing without the 167 it is of
    native_total = None
    if native_states is not None:
        native_total = dict.fromkeys(STATE_ORDER, 0)
        c1, c2 = _residue_columns(tables[labels[0]])
        for key in _contact_keys(_catalytic_rows(tables[labels[0]], catalytic)):
            nat = native_states.get(key)
            if nat in native_total:
                native_total[nat] += 1

    sns.set_theme(style="ticks", context="notebook")
    width = 0.26 if grouped else 0.62
    fig, ax = plt.subplots(figsize=((2.1 * len(labels) + 2.6) if grouped else 5.2, 4.6))
    for s_i, state in enumerate(STATE_ORDER):
        xs = [(a_i + (s_i - 1) * width) if grouped else s_i for a_i in range(len(labels))]
        totals = [counts[(label, state)] for label in labels]
        shared = [shared_counts[(label, state)] for label in labels]
        if native_total is not None:
            # open bar behind: what the native has, i.e. the denominator
            ax.bar(xs, [native_total[state]] * len(xs), width=width * 0.92,
                   facecolor="none", edgecolor="#333333", linewidth=1.6,
                   linestyle="--", zorder=4)
        ax.bar(xs, totals, width=width * 0.92, color=STATE_COLORS[state],
               edgecolor="black", linewidth=0.8, zorder=2)
        # the hatch has to sit ABOVE the fill or the fill hides it, which is what
        # giving the fill a zorder did
        if shared_with is not None:
            ax.bar(xs, shared, width=width * 0.92, color=STATE_COLORS[state],
                   edgecolor="black", linewidth=0.8, hatch="///", zorder=3)
        if annotate:
            top = max(totals + ([native_total[state]] if native_total else []) + [1])
            for x, total in zip(xs, totals):
                label = (f"{total}/{native_total[state]}" if native_total
                         else str(total))
                ax.text(x, top + top * 0.015, label, ha="center", va="bottom",
                        fontsize=9)

    if grouped:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        handles = [mpatches.Patch(facecolor=STATE_COLORS[s], edgecolor="black", label=s)
                   for s in STATE_ORDER]
    else:
        ax.set_xticks(range(len(STATE_ORDER)))
        ax.set_xticklabels(STATE_ORDER)
        handles = []
    if shared_with is not None:
        handles.append(mpatches.Patch(facecolor="white", edgecolor="black",
                                      hatch="///", label=shared_label))
    if native_total is not None:
        handles.append(mpatches.Patch(facecolor="none", edgecolor="#333333",
                                      linestyle="--", label="native contacts in class"))
    ax.set_ylabel(ylabel or "N conserved contacts involving catalytic residues")
    if title:
        ax.set_title(title, loc="left")
    if handles:
        ax.legend(handles=handles, title="FrustIC" if grouped else None, frameon=False,
                  loc="upper left", bbox_to_anchor=(1.01, 1.0))
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {k[1] if not grouped else k: v for k, v in counts.items()}


def _two_tone_handle(under, over, label):
    """A legend line that is `under` solid with `over` dashed on top, as drawn."""
    from matplotlib.legend_handler import HandlerTuple
    a = plt.Line2D([], [], color=under, linewidth=CHANGED_WIDTH)
    b = plt.Line2D([], [], color=over, linewidth=CHANGED_WIDTH, linestyle=CHANGED_DASH_LINE)
    handle = (a, b)
    handle[0].set_label(label)
    return handle


def native_contact_states(shard, native_entry="native"):
    """The reference structure's own class per contact, as {(res1, res2): state}.

    The IC table says which class the ENSEMBLE conserved at a contact; it does not say
    what the native was, so "conserved" and "conserved as the native class" are not
    distinguishable from it alone. The pair shard carries every structure including the
    reference, so the native's own FrstState is one filter away.

    Keys use the shard's Res1/Res2, which are PDB residue numbers -- NOT the MSA
    columns. The IC table carries both and names them the other way round: its
    Res1/Res2 are the 1-based ungapped MSA columns and its NumRes1_Ref/NumRes2_Ref are
    the PDB numbers. Joining IC.Res1 to shard.Res1 therefore matches almost nothing
    except by coincidence, and the contacts that fail to match silently count as having
    no native class. Always join on the PDB pair.
    """
    frame = pd.read_parquet(shard) if not isinstance(shard, pd.DataFrame) else shard
    names = frame["entry"].map(lambda q: str(q).split("/")[-1].split(".")[0])
    rows = frame.loc[names == native_entry]
    if rows.empty:
        raise ValueError(f"no entry named {native_entry!r} in the shard")
    states = ["MAX", "NEU", "MIN"]   # FrstState 0/1/2, as fi_class encodes them
    return {tuple(sorted((int(a), int(b)))): states[int(c)]
            for a, b, c in zip(rows["Res1"], rows["Res2"], rows["FrstState"])}


def catalytic_contact_network(ic: pd.DataFrame, catalytic, output, *, ic_threshold=0.5,
                              residue_aa=None, title=None, seed=0, native_states=None,
                              show_unconserved=True):
    """One arm's catalytic contacts as a circular graph, by what happened to each.

    Nodes are the residues taking part, ringed blue when catalytic. Each contact falls
    into one of three outcomes, and the figure separates them rather than collapsing
    the first two into "conserved":

      kept      conserved AND in the native's class -- thick solid, that class's colour
      changed   conserved but in a DIFFERENT class -- thin solid in the NEW class's
                colour, over a wide halo in the native's, so both are readable
      lost      no class conserved -- hairline dotted grey

    Pass ``native_states`` (from native_contact_states) to get that split; without it
    every conserved contact is drawn as "kept", since there is nothing to compare to.
    Set ``show_unconserved`` False to drop the lost contacts when the graph is dense.
    """
    rows = _catalytic_rows(ic, catalytic) if (native_states is not None or show_unconserved) \
        else _catalytic_rows(_conserved(ic, ic_threshold), catalytic)
    conserved_keys = _contact_keys(_catalytic_rows(_conserved(ic, ic_threshold), catalytic))
    if rows.empty:
        raise ValueError("no conserved catalytic contacts to draw")
    catalytic = set(int(c) for c in catalytic)
    residue_aa = {int(k): v for k, v in (residue_aa or {}).items()}

    # labels come off the table unless the caller overrides them
    letters = _residue_letters(rows)
    letters.update(residue_aa)
    residue_aa = letters

    c1, c2 = _residue_columns(rows)
    m1, m2 = c1, c2                  # native_states is keyed on PDB numbers, as is c1/c2
    graph = nx.Graph()
    counts = {"kept": dict.fromkeys(STATE_ORDER, 0),
              "changed": dict.fromkeys(STATE_ORDER, 0), "lost": 0}
    transitions = {}
    for r1, r2, msa1, msa2, state in zip(
            rows[c1].astype(int), rows[c2].astype(int),
            rows[m1].astype(int), rows[m2].astype(int), rows["FstConserved"]):
        if graph.has_edge(r1, r2):
            continue
        key = tuple(sorted((int(r1), int(r2))))
        if key not in conserved_keys:
            if not show_unconserved:
                continue
            graph.add_edge(r1, r2, outcome="lost", state=None, native=None)
            counts["lost"] += 1
            continue
        native = (None if native_states is None
                  else native_states.get(tuple(sorted((int(msa1), int(msa2))))))
        if native_states is not None and native is None:
            # a contact the reference has no row for cannot be classified as kept or
            # changed; counting it as "kept" would quietly inflate the headline number
            continue
        outcome = "kept" if (native is None or native == state) else "changed"
        graph.add_edge(r1, r2, outcome=outcome, state=state, native=native)
        counts[outcome][state] += 1
        if native is not None:
            transitions[(native, state)] = transitions.get((native, state), 0) + 1

    # sort the circle by residue number so the layout is reproducible and readable
    order = sorted(graph.nodes)
    # circular_layout puts every node on a unit circle, so the arc between neighbours
    # shrinks as the set grows and forty-odd residues end up shoulder to shoulder.
    # Grow the radius with the node count instead, keeping the spacing per residue
    # roughly fixed, and grow the canvas to match so the ring is not just scaled down
    # again at save time.
    ring = nx.circular_layout(nx.path_graph(len(order)),
                              scale=max(1.0, len(order) / 24.0))
    pos = {res: ring[i] for i, res in enumerate(order)}

    # the ring's circumference is fixed, so markers shrink as nodes are added or they
    # overlap; the bowed edges also need this up front, since FancyArrowPatch shrinks
    # each end by the marker radius to stop short of the circle instead of under it
    n_nodes = max(graph.number_of_nodes(), 1)
    radius = max(1.0, n_nodes / 24.0)
    node_size = 620.0
    font_size = 7.5
    side = float(np.clip(9.0 * radius, 9.0, 20.0))

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(side, side))
    # without this the legend's width squashes the layout into an ellipse and the
    # labels collide where the ring is steepest
    ax.set_aspect("equal")
    ax.margins(0.12)
    # Every edge is drawn twice: solid in the class the NATIVE had, then dashed on top
    # in the class the ensemble CONSERVED. A contact that kept its class gets the same
    # colour both times and reads as one plain line; a contact that changed comes out
    # striped in the two colours, so the edge carries where it started and where it
    # ended without a width code or a halo to decode.
    lost = [(u, v) for u, v, d in graph.edges(data=True) if d["outcome"] == "lost"]
    if lost:
        for u, v in lost:
            nx.draw_networkx_edges(graph, pos, edgelist=[(u, v)], ax=ax,
                                   edge_color="#8C8C8C", width=1.5, alpha=0.95,
                                   style=LOST_DASH,
                                   connectionstyle=_bow(pos, u, v, LOST_DEPTH * radius),
                                   arrows=True, arrowstyle="-", node_size=node_size)

    # Kept contacts: one solid line. NEU recedes, since it is the bulk of any contact
    # set and the least informative part of it.
    for state in STATE_ORDER:
        kept = [(u, v) for u, v, d in graph.edges(data=True)
                if d["outcome"] == "kept" and d["state"] == state]
        if kept:
            nx.draw_networkx_edges(graph, pos, edgelist=kept, ax=ax,
                                   edge_color=STATE_COLORS[state], width=KEPT_WIDTH,
                                   alpha=0.45 if state == "NEU" else 0.95)

    # Changed contacts: the native's colour solid, the conserved colour dashed over it,
    # at IDENTICAL width and full opacity in both passes -- an earlier version let the
    # per-class widths differ, so a thin translucent dash over a thick solid line was
    # simply invisible and every changed contact read as kept. Drawn wider than kept
    # ones too: there are an order of magnitude fewer and they are the interesting ones.
    # one draw per edge, since each needs its own rad; there are only a dozen
    for u, v, d in graph.edges(data=True):
        if d["outcome"] != "changed":
            continue
        common = dict(edgelist=[(u, v)], ax=ax, arrows=True, arrowstyle="-",
                      node_size=node_size,
                      connectionstyle=_bow(pos, u, v, CHANGED_DEPTH * radius))
        # white casing, then the native's class solid, then the conserved one dashed
        nx.draw_networkx_edges(graph, pos, edge_color="white",
                               width=CHANGED_WIDTH + 3.0, alpha=1.0, **common)
        nx.draw_networkx_edges(graph, pos, edge_color=STATE_COLORS[d["native"]],
                               width=CHANGED_WIDTH, alpha=1.0, **common)
        nx.draw_networkx_edges(graph, pos, edge_color=STATE_COLORS[d["state"]],
                               width=CHANGED_WIDTH, style=CHANGED_DASH, alpha=1.0,
                               **common)

    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=node_size, node_color="white",
        edgecolors=[CATALYTIC_RING if n in catalytic else NONCATALYTIC_RING
                    for n in graph.nodes],
        linewidths=[2.4 if n in catalytic else 1.4 for n in graph.nodes])
    nx.draw_networkx_labels(
        graph, pos, ax=ax, font_size=font_size, font_weight="bold",
        labels={n: f"{n}{residue_aa.get(n, '')}" for n in graph.nodes})

    handles = [plt.Line2D([], [], color=STATE_COLORS[s], linewidth=KEPT_WIDTH,
                          alpha=0.45 if s == "NEU" else 0.95,
                          label=f"kept {s} ({counts['kept'][s]})") for s in STATE_ORDER]
    if native_states is not None:
        # one entry per transition that actually occurred, so the legend stays short
        for src in STATE_ORDER:
            for dst in STATE_ORDER:
                n = transitions.get((src, dst), 0)
                if src != dst and n:
                    handles.append(_two_tone_handle(STATE_COLORS[src], STATE_COLORS[dst],
                                                    f"{src} to {dst} ({n})"))
        handles.append(plt.Line2D([], [], color="#777777", linewidth=0,
                                  label="striped = solid is native, dashes conserved"))
    if show_unconserved and counts["lost"]:
        handles.append(plt.Line2D([], [], color="#8C8C8C", linewidth=1.5,
                                  linestyle=(0, (2, 2)),
                                  label=f"not conserved ({counts['lost']})"))
    handles += [
        plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                   markeredgecolor=NONCATALYTIC_RING, markersize=11, label="Non-catalytic"),
        plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                   markeredgecolor=CATALYTIC_RING, markersize=11, label="Catalytic"),
    ]
    # outside the axes: the circle fills its own box, and a legend inside it lands on
    # the nodes at the dense end of the ring
    from matplotlib.legend_handler import HandlerTuple
    labels = [h[0].get_label() if isinstance(h, tuple) else h.get_label()
              for h in handles]
    ax.legend(handles=handles, labels=labels, frameon=False, fontsize=9,
              loc="center left", bbox_to_anchor=(1.0, 0.5),
              handler_map={tuple: HandlerTuple(ndivide=None)})
    if title:
        ax.set_title(title, loc="left")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return counts


def conserved_contact_map(ic: pd.DataFrame, output, *, catalytic=(), ic_threshold=0.5,
                          compare=None, labels=("upper left", "lower right"), title=None,
                          size_by="ICtotal", length=None, show_lost=True):
    """Contact map of the conserved contacts, optionally two ensembles at once.

    plot_contact_ic already draws a map, with every contact on a grey frequency ramp
    and the conserved ones scattered over it. That answers "where are the contacts";
    this answers "where did a state actually survive", which is the quantity the
    retention argument runs on, so unconserved contacts are dropped rather than drawn
    underneath and marker area carries the FrustIC.

    Pass ``compare`` to show two ensembles at once: ``ic`` fills the UPPER-LEFT
    triangle (plotted at x = lower residue, y = higher) and ``compare`` the LOWER-RIGHT
    (axes swapped), the same triangle trick the HF/MF transition heatmaps use. Each is
    labelled in its own corner, since the convention is easy to state backwards. Two
    arms that reach the same per-state counts by wiring different contacts look
    identical in a bar chart and obviously different here.

    Catalytic positions, if given, are ruled across both axes so the contacts that
    touch the active site can be picked out without reading coordinates.
    """
    c1, c2 = _residue_columns(ic)

    def lost_points(frame):
        """Contacts that formed but conserved no class -- absent from the map before,
        which made a sparse region ambiguous between 'no contacts here' and 'contacts
        here that the ensemble could not agree on'."""
        keep = ~frame.index.isin(_conserved(frame, ic_threshold).index)
        rows = frame.loc[keep]
        a = rows[_residue_columns(frame)[0]].astype(int).to_numpy()
        b = rows[_residue_columns(frame)[1]].astype(int).to_numpy()
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        return lo, hi

    def points(frame):
        rows = _conserved(frame, ic_threshold)
        a = rows[_residue_columns(frame)[0]].astype(int).to_numpy()
        b = rows[_residue_columns(frame)[1]].astype(int).to_numpy()
        lo, hi = pd.Series(a).combine(pd.Series(b), min), pd.Series(a).combine(pd.Series(b), max)
        area = pd.to_numeric(rows[size_by], errors="coerce").fillna(0.0).clip(lower=0).to_numpy()
        return lo.to_numpy(), hi.to_numpy(), rows["FstConserved"].to_numpy(), area

    sns.set_theme(style="ticks", context="notebook")
    fig, ax = plt.subplots(figsize=(8.6, 8.4))
    scale = 46.0

    if show_lost:
        lo_l, hi_l = lost_points(ic)
        if len(lo_l):
            ax.scatter(lo_l, hi_l, s=10, marker="x", color="#C0C0C0", linewidths=0.6,
                       zorder=0)
        if compare is not None:
            lo_lc, hi_lc = lost_points(compare)
            if len(lo_lc):
                ax.scatter(hi_lc, lo_lc, s=10, marker="x", color="#C0C0C0",
                           linewidths=0.6, zorder=0)

    lo_a, hi_a, st_a, ar_a = points(ic)
    for state in STATE_ORDER:
        m = st_a == state
        if m.any():  # lower triangle: row = higher residue, col = lower
            ax.scatter(lo_a[m], hi_a[m], s=scale * (ar_a[m] + 0.08), marker="s",
                       color=STATE_COLORS[state], edgecolor="none", alpha=0.9)
    if compare is not None:
        lo_b, hi_b, st_b, ar_b = points(compare)
        for state in STATE_ORDER:
            m = st_b == state
            if m.any():  # upper triangle: axes swapped
                ax.scatter(hi_b[m], lo_b[m], s=scale * (ar_b[m] + 0.08), marker="s",
                           color=STATE_COLORS[state], edgecolor="none", alpha=0.9)

    allres = pd.concat([ic[c1], ic[c2]]).astype(int)
    lo_lim = int(allres.min()) if length is None else 1
    hi_lim = int(allres.max()) if length is None else int(length)
    ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color="black", linestyle="--", linewidth=1)
    for res in sorted(int(c) for c in catalytic):
        ax.axvline(res, color=CATALYTIC_RING, linewidth=0.8, alpha=0.45, zorder=0)
        ax.axhline(res, color=CATALYTIC_RING, linewidth=0.8, alpha=0.45, zorder=0)
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_ylim(lo_lim, hi_lim)
    ax.set_xlabel("Residue i")
    ax.set_ylabel("Residue j")
    if compare is not None:
        ax.text(0.02, 0.97, labels[0], transform=ax.transAxes, va="top", fontsize=10)
        ax.text(0.97, 0.03, labels[1], transform=ax.transAxes, ha="right", fontsize=10)
    if title:
        ax.set_title(title, loc="left")

    handles = [mpatches.Patch(color=STATE_COLORS[s], label=s) for s in STATE_ORDER]
    if show_lost:
        handles.append(plt.Line2D([], [], marker="x", linestyle="none",
                                  color="#C0C0C0", label="formed, no class conserved"))
    if len(catalytic):
        handles.append(plt.Line2D([], [], color=CATALYTIC_RING, linewidth=1.2,
                                  label="Catalytic residue"))
    handles.append(plt.Line2D([], [], marker="s", linestyle="none", color="#555555",
                              markersize=7, label=f"area scales with {size_by}"))
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Multiple sequence-and-frustration alignment (MSFA)
#
# The figures above summarise an ensemble; this one shows it. Every design on its own
# row, coloured by the frustration class the scan gave each position, with the native
# on top, a sequence logo over it and -- the part that makes it an evo figure rather
# than a pretty alignment -- a strip of which class FrustraEvo actually conserved per
# column, from the same IC_SingleRes table the retention numbers come from.
#
# Lifted from FrustrAI-Fold's build_msfa_from_shard.py, which keeps the CLI and calls
# in: the shards and the IC tables are PTF's own output, so the figure that reads them
# belongs beside the rest of the frustration plotting rather than in a consumer.
# ---------------------------------------------------------------------------
COLOR_HF, COLOR_NEU, COLOR_MF = "#CC2222", "#BBBBBB", "#22AA44"
# retention strip: not called by FrustraEvo / called but class changed / called and kept
COLOR_NOCALL, COLOR_LOST, COLOR_KEPT = "#111111", "#E08A2E", "#1B7F4B"
AA_NAMES = "ACDEFGHIKLMNPQRSTVWY"
# keep per-cell letters as real text in a PDF rather than outlined paths
matplotlib.rcParams["pdf.fonttype"] = 42


def native_classes(scan_path, chain):
    scan = pd.read_csv(scan_path, sep=r"\s+")
    scan = scan.loc[(scan.ChainRes == chain) & np.isfinite(scan.FrstIndex)].sort_values("Res")
    lo, hi = MODE_THRESHOLDS["singleresidue"]
    return (fi_class(scan.FrstIndex.to_numpy(), lo=lo, hi=hi),
            scan.Res.to_numpy(), scan.AA.to_numpy().astype(str))


def consensus_track(consensus_path, res_ids, ic_threshold):
    """The class FrustraEvo actually conserved per column: 0 HF, 1 NEU, 2 MF, or 3 where
    the column's IC never clears the threshold and no class is conserved at all."""
    ic = pd.read_parquet(consensus_path).drop_duplicates("Num_Ref").set_index("Num_Ref")
    state = ic.FrustrationState.reindex(res_ids).to_numpy()
    tot = pd.to_numeric(ic.ICTot.reindex(res_ids), errors="coerce").to_numpy()
    called = np.isfinite(tot) & (tot > ic_threshold)
    index = {"MAX": 0, "NEU": 1, "MIN": 2}
    track = np.full(len(res_ids), 3, dtype=int)
    for i, (ok, st) in enumerate(zip(called, state)):
        if ok and st in index:
            track[i] = index[st]
    return track


def read_single_shards(shard_path) -> pd.DataFrame:
    """Every single-residue shard under a directory, or one parquet.

    A thin wrapper over evo.shards.read_mode_shards so there is one reader,
    not one per consumer; this one raises rather than returning None, because
    its callers go straight on to build a matrix.
    """
    from ..evo.shards import read_mode_shards

    shard_path = Path(shard_path)
    if not shard_path.is_dir():
        return pd.read_parquet(shard_path)
    frame = read_mode_shards(shard_path, "singleresidue")
    if frame is None:
        raise ValueError(f"No single-residue shards found in {shard_path}")
    return frame


def design_matrix(shard_path, native_entry_hint="native"):
    """Read shards from disk and build the matrix."""
    return design_matrix_from_frame(read_single_shards(shard_path),
                                    native_entry_hint)


def design_matrix_from_frame(d, native_entry_hint="native"):
    """The matrix, from a frame already in memory.

    design_matrix() used to do the read inline, so every consumer that already
    held the shards re-parsed them to get this.
    """
    d = d.copy()
    d["name"] = d.entry.map(lambda p: Path(p).stem)
    # exact match, not a substring: arm names like pmi_lam1_native contain "native",
    # and a substring test dropped every design in them -- the figure then failed with
    # an empty width list rather than saying what it had excluded
    designs = sorted({n for n in d.name.unique() if n.lower() != native_entry_hint},
                     key=lambda n: int(n.rsplit("_", 1)[-1]) if n.rsplit("_", 1)[-1].isdigit() else 0)
    rows, letters = [], []
    for name in designs:
        sub = d.loc[d.name == name].sort_values("Res")
        rows.append(sub.FrstState.to_numpy())
        aa = sub.AA.to_numpy()
        if np.issubdtype(aa.dtype, np.integer):
            if ((aa < 0) | (aa > len(AA_NAMES))).any():
                raise ValueError(f"Invalid amino-acid code in {name}")
            aa = np.asarray(list(AA_NAMES + "X"))[aa]
        letters.append(aa.astype(str))
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"designs disagree on length: {sorted(widths)}")
    return np.vstack(rows), np.vstack(letters), designs


def render(output, keep, *, native_cls, design_cls, native_aa, design_aa, res_ids,
           ret_full, args, title, force_letters=False, highlight=(), fam_full=None,
           boxes=True):
    mat = np.vstack([native_cls[None, :], design_cls])[:, keep]
    seq = np.vstack([native_aa[None, :], design_aa])[:, keep]
    labels = res_ids[keep]
    ret = None if ret_full is None else ret_full[keep]
    # a second conserved-class strip, from OUTSIDE this design run: the family
    # pattern the arm was conditioned on. It sits directly above Native so the
    # three things a column can disagree about -- family, structure, designs --
    # read top to bottom in one glance.
    fam = None if fam_full is None else fam_full[keep]
    n_design, L = design_cls.shape[0], int(keep.sum())
    letters = force_letters or args.show_letters

    cmap = ListedColormap([COLOR_HF, COLOR_NEU, COLOR_MF])
    small = L <= 24
    per_col = 0.9 if small else (0.12 if letters else 0.045)
    fig_w = max(5, L * per_col)
    # a few columns with letters needs taller rows, or the glyphs collide vertically
    body = max(4.0, (n_design + 1) * (0.14 if small else 0.09))

    panels, ratios = [], []
    if not args.no_logo:
        panels.append("logo"); ratios.append(1.6)
    if ret is not None:
        panels.append("ret"); ratios.append(0.30)
    if fam is not None:
        panels.append("fam"); ratios.append(0.30)
    panels.append("main"); ratios.append(body)
    fig_h = sum(ratios)
    fig, axes = plt.subplots(len(panels), 1, figsize=(fig_w, fig_h), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": ratios},
                             layout="constrained")
    byname = dict(zip(panels, axes[:, 0]))
    ax = byname["main"]
    ax_ret = byname.get("ret")
    ax_fam = byname.get("fam")

    if ret is not None:
        ax_ret.imshow(ret[None, :], aspect="auto", vmin=0, vmax=3, interpolation="nearest",
                      extent=(0.5, L + 0.5, 0.5, -0.5),
                      cmap=ListedColormap([COLOR_HF, COLOR_NEU, COLOR_MF, COLOR_NOCALL]))
        ax_ret.set_yticks([0])
        ax_ret.set_yticklabels([f"conserved\nIC>{args.ic_threshold:g}"], fontsize=7)
        ax_ret.tick_params(axis="x", length=0)
    if fam is not None:
        ax_fam.imshow(fam[None, :], aspect="auto", vmin=0, vmax=3, interpolation="nearest",
                      extent=(0.5, L + 0.5, 0.5, -0.5),
                      cmap=ListedColormap([COLOR_HF, COLOR_NEU, COLOR_MF, COLOR_NOCALL]))
        ax_fam.set_yticks([0])
        ax_fam.set_yticklabels([f"{getattr(args, 'family_label', 'family')}\ntarget"],
                               fontsize=7)
        ax_fam.tick_params(axis="x", length=0)
    if not args.no_logo:
        ax_logo = byname["logo"]
        alphabet = LetterAlphabet(AA_NAMES)
        strings = ["".join(r).replace("X", "-") for r in design_aa[:, keep]]
        profile = SequenceProfile.from_alignment(
            Alignment.from_strings(strings, lambda t: GeneralSequence(alphabet, t)))
        plot_sequence_logo(ax_logo, profile, scheme="clustalx")
        ax_logo.set(xlim=(0.5, L + 0.5), xticks=[], ylabel="Bits")
        ax_logo.spines[["top", "right"]].set_visible(False)

    # biotite's logo puts column i at x=i+1; match it so the panels line up
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
              extent=(0.5, L + 0.5, mat.shape[0] - 0.5, -0.5))
    if letters:
        size = min(9.0, max(2.0, 900.0 / (L * (n_design + 1)) ** 0.5)) if L > 24 else 6.5
        fig.canvas.draw()
        cell = ax.get_window_extent().size * 72 / fig.dpi / [L, mat.shape[0]]
        size = min(size, 0.9 * cell[0] / 0.61, 0.72 * cell[1])
        for row in range(mat.shape[0]):
            for col in range(L):
                ax.text(col + 1, row, seq[row, col], ha="center", va="center",
                        fontsize=size, family="monospace", color="black")
    for col, res in enumerate(labels):
        if boxes and res in highlight:
            for a in (a for a in (ax, ax_ret, ax_fam) if a is not None):
                lo_y, hi_y = a.get_ylim()
                a.add_patch(Rectangle((col + 0.5, min(lo_y, hi_y)), 1.0, abs(hi_y - lo_y),
                                      fill=False, edgecolor="#1A1AFF", linewidth=1.8,
                                      zorder=5, clip_on=False))
    ax.axhline(0.5, color="black", linewidth=1.2)
    ax.set_yticks([0])
    ax.set_yticklabels(["Native"], fontsize=8, fontweight="bold")
    step = max(1, L // 32)
    ax.set_xticks([c + 1 for c in range(0, L, step)])
    ax.set_xticklabels(labels[::step], fontsize=7 if L > 24 else 9)
    ax.set_xlim(0.5, L + 0.5)
    ax.set_xlabel("Residue position", fontsize=9)
    ax.tick_params(axis="x", labelsize=7 if L > 24 else 9)

    agree = (design_cls[:, keep] == native_cls[keep][None, :]).mean()
    fig.suptitle(title, fontsize=11)
    handles = [mpatches.Patch(color=COLOR_HF, label="Highly frustrated"),
               mpatches.Patch(color=COLOR_NEU, label="Neutral"),
               mpatches.Patch(color=COLOR_MF, label="Minimally frustrated")]
    if ret is not None:
        handles.append(mpatches.Patch(color=COLOR_NOCALL,
                                      label=f"no class conserved, IC<={args.ic_threshold:g} "
                                            f"({int((ret == 3).sum())})"))
    if fam is not None:
        called = fam < 3
        hits = int((fam[called] == native_cls[keep][called]).sum())
        handles.append(mpatches.Patch(facecolor="none", edgecolor="none",
                                      label=f"family target matches native at "
                                            f"{hits}/{int(called.sum())} called columns"))
    if highlight and boxes:
        handles.append(mpatches.Patch(facecolor="none", edgecolor="#1A1AFF",
                                      label="highlighted column"))
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.05 if fig_h < 12 else -0.018),
              ncol=len(handles), fontsize=8, frameon=False)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved -> {output}  (shape {mat.shape}, agreement {agree:.1%})")
    plt.close(fig)


def render_msfa(output, *, native_cls, native_aa, res_ids, design_cls, design_aa,
                args, title, highlight=(), ret_full=None, fam_full=None,
                extremes_only=False, max_designs=None, boxes=True,
                also_selected=True):
    """An MSFA: the native row, a sequence logo, and one row per aligned
    sequence coloured by its own frustration class.

    render() above draws whatever column mask it is handed. This is the part
    every caller needs around it and was reimplementing: choose the columns
    (all, or natively extreme, plus any explicitly highlighted), cap the rows
    so separate figures come out comparable, and emit the selected-columns cut
    as a second figure.

    Highlighted columns are always kept, even where the extremes filter would
    drop them for being natively neutral -- a position is usually highlighted
    precisely because it is interesting despite its class.

    Returns the paths written.
    """
    if max_designs is not None and len(design_cls) > max_designs:
        print(f"capping {len(design_cls)} designs to the first {max_designs} so the "
              f"figure matches the others' height")
        design_cls, design_aa = design_cls[:max_designs], design_aa[:max_designs]

    res_ids = np.asarray(res_ids)
    keep = (native_cls != 1) if extremes_only else np.ones(len(native_cls), bool)
    highlight = set(highlight)
    if highlight:
        forced = np.isin(res_ids, sorted(highlight)) & ~keep
        if forced.any():
            print(f"keeping highlighted columns the extremes filter would have "
                  f"dropped (natively neutral): {sorted(res_ids[forced].tolist())}")
        keep = keep | np.isin(res_ids, sorted(highlight))

    render(str(output), keep, native_cls=native_cls, design_cls=design_cls,
           native_aa=native_aa, design_aa=design_aa, res_ids=res_ids,
           ret_full=ret_full, args=args, title=title, highlight=highlight,
           fam_full=fam_full, boxes=boxes)

    produced = [Path(output)]
    if highlight and also_selected:
        out = Path(output)
        second = out.with_name(out.stem + "_selected" + out.suffix)
        render(str(second), np.isin(res_ids, sorted(highlight)),
               native_cls=native_cls, design_cls=design_cls, native_aa=native_aa,
               design_aa=design_aa, res_ids=res_ids, ret_full=ret_full, args=args,
               title=f"{title} -- selected columns {sorted(highlight)}",
               force_letters=True, fam_full=fam_full)
        produced.append(second)
    return produced

