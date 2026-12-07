"""
Timing benchmark: PyTorch Frustratometer vs FrustratometeR.

Layout
------
A · Single-residue
B · Mutational
C · Configurational

D · Deep Mutational Scanning
E · End-to-end (SR + Mut + Conf.)
F · Legend

Only H100/server timings are shown.

Visual encoding
---------------
Color = mode
Line style = compute

    solid  = GPU / H100
    dashed = CPU / server

Mode colors match the other figures:

    Single-residue  = blue
    Mutational      = purple
    Configurational = pink
    DMS             = dark purple

FrustratometeR
--------------
FrustratometeR timings represent the complete process:
    reading + computation + I/O

They are therefore only shown in the end-to-end panel.

PyTorch end-to-end
------------------
SR + Mut + Conf.

The DMS timing is shown separately and is NOT included
in the end-to-end SR + Mut + Conf. total.

gpu_warmup is explicitly excluded.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from matplotlib.lines import Line2D

import argparse
from pathlib import Path
import json
import csv
from collections import defaultdict

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Nimbus Roman",
    "Liberation Serif",
    "DejaVu Serif",
]
plt.rcParams.update({
    "axes.linewidth": 1.3,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.width": 0.9,
    "ytick.minor.width": 0.9,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
})


# =============================================================================
# Paths
# =============================================================================

# Set from the command line in main(); see _parse_args().
BENCHMARK_DIR = None
OUTPUT        = None
OUTPUT_TABLE  = None
# Rendered structure images for panels E and F; set from --assets-dir.
ASSETS_DIR    = Path(__file__).parent



# =============================================================================
# Colors
# =============================================================================

PALETTE = {

    "singleresidue":
        "#1E88E5",

    "mutational":
        "#8E44AD",

    "configurational":
        "#FF4081",

    "dms":
        "#6A1B9A",

}

MAROON = "#800020"  # last valid FrustratometeR point marker


# =============================================================================
# FrustratometeR timing
# =============================================================================
#
# Complete wall-clock time:
#
#     reading + computation + I/O
#
# These are only shown in panel E.
# =============================================================================

# FRUSTRATOMETERR_TIMING = [

#     [50,   5.210],
#     [100,  6.825],
#     [201,  11.395],
#     [500,  39.420],
#     [788,  75.170],
#     [997,  114.960],
#     [1656, 287.468],
#     [4588, 1503.767],

# ]


# =============================================================================
# Shared y-axis
# =============================================================================

YMIN = 0.001
YMAX = 2000

YTICKS = [
    0.001,
    0.01,
    0.1,
    1,
    10,
    100,
    1000,
]


# =============================================================================
# Hardware classification
# =============================================================================

def classify_hardware(label):

    """
    Classify PyTorch benchmark.

    Since only H100/server timings are plotted, this is primarily
    used to determine GPU vs CPU.
    """

    lower = label.lower()

    if (
        "a100" in lower
        or "h100" in lower
        or "gpu" in lower
    ):

        compute_type = "gpu"

    else:

        compute_type = "cpu"

    return compute_type


# =============================================================================
# Time formatting
# =============================================================================

def _fmt_time(t):
    if t is None:
        return "—"
    if t < 1.0:
        return f"{t * 1000:.1f} ms"
    return f"{t:.2f} s"


# =============================================================================
# Load JSON benchmark files
# =============================================================================

def load_benchmark_files(directory):

    records = []

    json_files = sorted(
        directory.rglob("*.json")
    )

    print(
        f"Found {len(json_files)} JSON files"
    )

    for path in json_files:
        print(path)
        try:

            with open(path, "r") as f:

                data = json.load(f)

        except Exception as e:

            print(
                f"Could not read {path}: {e}"
            )

            continue

        required = [

            "protein",
            "session_times",
            "results",
            "hardware_label",

        ]

        if not all(
            key in data
            for key in required
        ):

            continue

        data["_file"] = path

        records.append(
            data
        )

    return records


# =============================================================================
# Extract PyTorch timings
# =============================================================================

def extract_pytorch_series(records):

    """
    Extract H100/server PyTorch timings.

    Returns
    -------
    dict

        {
            hardware_label: {
                "sr":   [[length, time], ...],
                "dms":  [[length, time], ...],
                "mut":  [[length, time], ...],
                "conf": [[length, time], ...],
                "total": [[length, time], ...],
            }
        }

    Total is:

        import
        + runtime_init
        + reading
        + distance_map
        + awsem_model
        + SR
        + Mut
        + Conf

    DMS is intentionally NOT included.

    gpu_warmup is intentionally NOT included.
    """

    series = defaultdict(
        lambda: defaultdict(list)
    )

    for record in records:

        label = record[
            "hardware_label"
        ]

        lower = label.lower()

        # ---------------------------------------------------------------------
        # Skip Mac
        # ---------------------------------------------------------------------

        if "mac" in lower:

            continue

        # ---------------------------------------------------------------------
        # Skip FrustratometeR
        # ---------------------------------------------------------------------

        if "frustratometer" in lower:

            continue

        # ---------------------------------------------------------------------
        # Only H100/server data
        # ---------------------------------------------------------------------

        compute_type = classify_hardware(
            label
        )

        length = record[
            "protein"
        ][
            "length"
        ]

        # Override lengths where the CIF on the server is a non-standard
        # biological assembly that inflates the residue count vs. RCSB.
        # 7CGO: server CIF has 335,722 residues (full assembly); RCSB
        # modeled count is 45,108 — use the canonical modeled count.
        _name = record["protein"].get("name", "")
        if "7CGO" in _name or "7cgo" in _name:
            length = 45108

        session = record[
            "session_times"
        ]

        results = record[
            "results"
        ]

        warmup_time = [
            # Session setup
            # session.get(
            #     "import", 0.
            # ),

            # session.get(
            #     "runtime_init", 0.
            # ),

            # Shared preprocessing
            results.get(
                "reading", 0.
            ),

            results.get(
                "distance_map", 0.
            ),

            results.get(
                "awsem_model", 0.
            )
        ]

        warmup_time = [t if t is not None else 0. for t in warmup_time]

        warmup_time = sum(warmup_time)

        # =====================================================================
        # Single-residue
        # =====================================================================

        sr = results.get(
            "frustration_singleresidue"
        )

        if sr is not None:

            series[label][
                "sr"
            ].append(

                [
                    length,
                    sr+warmup_time,
                ]

            )

        # =====================================================================
        # Deep Mutational Scanning
        # =====================================================================

        dms = results.get(
            "frustration_singleresidue_mut_scan"
        )

        if dms is not None:

            series[label][
                "dms"
            ].append(

                [
                    length,
                    dms+warmup_time ,
                ]

            )

        # =====================================================================
        # Mutational
        # =====================================================================

        mut = results.get(
            "frustration_mutational"
        )

        if mut is not None:

            series[label][
                "mut"
            ].append(

                [
                    length,
                    mut+warmup_time,
                ]

            )

        # =====================================================================
        # Configurational
        # =====================================================================

        conf = results.get(
            "frustration_configurational"
        )

        if conf is not None:

            series[label][
                "conf"
            ].append(

                [
                    length,
                    conf+warmup_time,
                ]

            )

        # Get FrustratometeR timings for comparison
        orig_results = record.get("orig_results", {})
        orig_results = orig_results if orig_results is not None else {}

        # Skip proteins where FrustratometeR was intentionally skipped (e.g. too many chains)
        if orig_results.get("orig_skipped"):
            continue

        def _orig_valid(v):
            """Return v if it is a finite positive number, else None."""
            import math
            return v if (
                isinstance(v, (int, float))
                and not math.isnan(v)
                and not math.isinf(v)
                and v > 0
            ) else None

        sr_val   = _orig_valid(orig_results.get("orig_singleresidue"))
        mut_val  = _orig_valid(orig_results.get("orig_mutational"))
        conf_val = _orig_valid(orig_results.get("orig_configurational"))
        dms_raw  = _orig_valid(orig_results.get("orig_singleresidue_mut_scan"))

        # All three main modes must have completed for the protein to appear in
        # any mode panel — a partially-completed run (e.g. only configurational
        # succeeded before the job was killed) gives an inconsistent picture.
        if not all([sr_val, mut_val, conf_val]):
            print(
                f"  [warn] discarding orig sr/mut/conf for L={length} ({record['protein']['name']}): "
                f"not all three main modes completed "
                f"(sr={sr_val}, mut={mut_val}, conf={conf_val})"
            )
            sr_val = mut_val = conf_val = None

        # DMS sanity check: the parallel pool wall-time must be meaningfully
        # larger than the bare singleresidue time (≥1.5×), otherwise the
        # mutate_res calls all failed silently (e.g. wrong chain ID) and the
        # stored time is just subprocess-launch overhead, not real computation.
        sr_for_dms = _orig_valid(orig_results.get("orig_singleresidue"))
        if dms_raw is not None and sr_for_dms is not None and dms_raw < 1.5 * sr_for_dms:
            print(
                f"  [warn] discarding orig DMS for L={length} ({record['protein']['name']}): "
                f"dms={dms_raw:.1f}s is < 1.5× singleresidue={sr_for_dms:.1f}s — likely all mutate_res calls failed"
            )
            dms_raw = None

        frust_label = label + " (FrustratometeR)"
        if sr_val   is not None: series[frust_label]["sr"  ].append([length, sr_val])
        if mut_val  is not None: series[frust_label]["mut" ].append([length, mut_val])
        if conf_val is not None: series[frust_label]["conf"].append([length, conf_val])
        if dms_raw  is not None: series[frust_label]["dms" ].append([length, dms_raw])

        # # =====================================================================
        # # End-to-end: SR + Mut + Conf.
        # # =====================================================================
        # #
        # # Setup / preprocessing is shared by all modes and therefore included.
        # #
        # # DMS is NOT included.
        # #
        # # gpu_warmup is NOT included.
        # # =====================================================================

        # total_components = [

        #     # Session setup
        #     session.get(
        #         "import"
        #     ),

        #     session.get(
        #         "runtime_init"
        #     ),

        #     # Shared preprocessing
        #     results.get(
        #         "reading"
        #     ),

        #     results.get(
        #         "distance_map"
        #     ),

        #     results.get(
        #         "awsem_model"
        #     ),

        #     # SR
        #     results.get(
        #         "frustration_singleresidue"
        #     ),

        #     # Mutational
        #     results.get(
        #         "frustration_mutational"
        #     ),

        #     # Configurational
        #     results.get(
        #         "frustration_configurational"
        #     ),

        # ]

        # total_components = [

        #     x
        #     for x in total_components
        #     if x is not None

        # ]

        # if total_components:

        #     total = sum(
        #         total_components
        #     )

        #     series[label][
        #         "total"
        #     ].append(

        #         [
        #             length,
        #             total,
        #         ]

        #     )

    # =========================================================================
    # Sort
    # =========================================================================

    for label in series:

        for key in series[label]:

            series[label][key].sort(
                key=lambda x: x[0]
            )

    # =========================================================================
    # Monotonicity filter for FrustratometeR DMS
    # =========================================================================
    # Each DMS point must be strictly larger than the previous one (sorted by L).
    # A value that drops compared to a smaller protein is spurious (e.g. silent
    # mutate_res failures finishing fast) and is discarded.
    for label in list(series.keys()):
        if "FrustratometeR" not in label:
            continue
        dms_pts = series[label].get("dms", [])
        if not dms_pts:
            continue
        filtered, prev_L, prev_t = [], None, None
        for L, t in dms_pts:
            if prev_t is not None and t <= prev_t:
                print(
                    f"  [warn] discarding orig DMS L={L} ({t:.1f}s): "
                    f"not larger than previous L={prev_L} ({prev_t:.1f}s)"
                )
            else:
                filtered.append([L, t])
                prev_L, prev_t = L, t
        series[label]["dms"] = filtered

    return series


# =============================================================================
# Plot a timing curve
# =============================================================================

def plot_series(
    ax,
    values,
    color,
    linestyle,
    linewidth=1.7,
    label=None,
):

    if not values:

        return

    xs, ys = zip(
        *values
    )

    ax.plot(

        xs,
        ys,

        color=color,

        linestyle=linestyle,

        linewidth=linewidth,

        marker="o",

        markersize=3.5,

        markevery=1,

        markeredgewidth=0.6,

    )


# =============================================================================
# Axis setup
# =============================================================================

def setup_axis(
    ax,
    letter,
    title,
    log=False
):

    ax.set_xscale(
        "log"
    )

    if log:
        ax.set_yscale(
            "log"
        )

    # ax.set_ylim(
    #     YMIN,
    #     YMAX,
    # )

    # ax.set_yticks(
    #     YTICKS
    # )

    ax.set_xlabel(
        "Protein length (residues)",
        fontsize=11,
        fontweight="bold",
    )

    ax.set_ylabel(
        "Time per structure (s)",
        fontsize=11,
        fontweight="bold",
    )

    ax.set_title(

        f"{letter}. {title}",

        fontsize=13,

        fontweight="bold",

        loc="left",

    )

    ax.tick_params(
        labelsize=10,
        width=1.3,
        length=5,
        which="major",
    )
    ax.tick_params(
        width=0.9,
        length=3,
        which="minor",
    )

    ax.grid(

        True,

        which="both",

        linestyle=":",

        linewidth=0.5,

        alpha=0.5,

    )

    ax.xaxis.set_major_formatter(
        ticker.ScalarFormatter()
    )


# =============================================================================
# Main figure
# =============================================================================

def make_plot(series):

    # =========================================================================
    # 2 × 3 layout
    # =========================================================================

    fig = plt.figure(

        figsize=(13, 7),

    )

    gs = fig.add_gridspec(

        2,
        3,

        hspace=0.45,

        wspace=0.1,

    )

    ax_a = fig.add_subplot(
        gs[0, 0]
    )

    ax_b = fig.add_subplot(
        gs[0, 1], sharey=ax_a
    )

    ax_c = fig.add_subplot(
        gs[0, 2], sharey=ax_a
    )

    ax_d = fig.add_subplot(
        gs[1, 0], sharey=ax_a
    )

    ax_e = fig.add_subplot(
        gs[1, 1], sharey=ax_a
    )

    ax_f = fig.add_subplot(
        gs[1, 2]
    )

    # =========================================================================
    # Panel definitions
    # =========================================================================

    panels = [

        (
            ax_a,
            "A",
            "Single-residue",
            "sr",
            "singleresidue",
        ),

        (
            ax_b,
            "B",
            "Mutational",
            "mut",
            "mutational",
        ),

        (
            ax_c,
            "C",
            "Configurational",
            "conf",
            "configurational",
        ),

        (
            ax_d,
            "D",
            "Deep Mutational Frustration Scanning",
            "dms",
            "dms",
        ),

    ]

    # =========================================================================
    # A-D
    # =========================================================================

    for (

        ax,
        letter,
        title,
        key,
        palette_key,

    ) in panels:
        for label, data in series.items():

            values = data.get(
                key,
                []
            )

            if not values:

                continue

            compute_type = classify_hardware(
                label
            )

            # ---------------------------------------------------------------
            # GPU = solid
            # CPU = dashed
            # ---------------------------------------------------------------

            if compute_type == "gpu":

                linestyle = "-"

            else:

                linestyle = "--"

            plot_series(

                ax,

                values,

                color=PALETTE[
                    palette_key
                ] if "FrustratometeR" not in label else "#555555",

                linestyle=linestyle,

                label=label

            )

            # Mark the last FrustratometeR point in maroon — indicates the
            # largest structure measured before timeout / OOM / too many chains
            if "FrustratometeR" in label and values:
                lx, ly = values[-1]
                ax.scatter(
                    [lx], [ly],
                    color=MAROON,
                    zorder=5,
                    s=36,
                    marker="D",
                    linewidths=0,
                )

        setup_axis(

            ax,

            letter,

            title,

            log=True

        )

    # =========================================================================
    # Panel E: End-to-end
    # =========================================================================

    ax = ax_e

    # -------------------------------------------------------------------------
    # PyTorch total
    # -------------------------------------------------------------------------

    for label, data in series.items():

        values = data.get(
            "total",
            []
        )

        if not values:

            continue

        compute_type = classify_hardware(
            label
        )

        if compute_type == "gpu":

            linestyle = "-"

        else:

            linestyle = "--"

        print("LABEL", label)

        plot_series(

            ax,

            values,

            color="#2166AC",

            linestyle=linestyle,

            linewidth=1.9,

            label=label

        )

    # -------------------------------------------------------------------------
    # FrustratometeR
    # -------------------------------------------------------------------------

    # plot_series(

    #     ax,

    #     FRUSTRATOMETERR_TIMING,

    #     color="#555555",

    #     linestyle="--",

    #     linewidth=1.9,

    # )

    # setup_axis(

    #     ax,

    #     "E",

    #     "End-to-end (SR + Mut + Conf)",

    #     log=True

    # )

    # =========================================================================
    # Helper: look up GPU single-residue time for a given protein length
    # =========================================================================

    def _gpu_sr_time(length):
        for lbl, data in series.items():
            if classify_hardware(lbl) != "gpu":
                continue
            for L, t in data.get("sr", []):
                if L == length:
                    return t
        return None

    # =========================================================================
    # Helper: main structure (moved left) + a zoomed inset box on the right,
    # with a dashed rectangle on the main image marking the cropped region.
    # zoom_box = (x0, y0, x1, y1) as FRACTIONS of the image (origin top-left),
    # i.e. the same convention as transAxes but for pixel-array coordinates.
    # =========================================================================

    def _add_structure_with_external_zoom(
        ax, main_img_path, zoom_img_path,
        zoom_box=None,
        main_rect=(0.0, 0.0, 0.58, 1.02),
        inset_rect=(0.60, 0.10, 0.40, 0.68),
        crop=True
    ):
        """Like _add_structure_with_zoom but shows a separately-rendered zoom image.

        If zoom_box is None, it is derived from the non-white bounding box of
        zoom_img_path (fractions are scale-invariant across both images).

        Crop the zoom image to its non-white content if crop=True, else show the full zoom image.
        """
        import numpy as np
        from matplotlib.patches import ConnectionPatch
        try:
            main_img = plt.imread(main_img_path)
            zoom_img = plt.imread(zoom_img_path)
        except Exception:
            return None, None

        # Compute zoom_box from zoom_img non-white content if not provided
        zH, zW = zoom_img.shape[0], zoom_img.shape[1]
        nw = (zoom_img[:, :, :3] < 0.94).any(axis=2)
        zrows = np.where(nw.any(axis=1))[0]
        zcols = np.where(nw.any(axis=0))[0]
        pad_px = max(8, int(min(zH, zW) * 0.008))
        zy0 = max(0, zrows.min() - pad_px)
        zy1 = min(zH, zrows.max() + pad_px)
        zx0 = max(0, zcols.min() - pad_px)
        zx1 = min(zW, zcols.max() + pad_px)
        auto_box = (zx0 / zW, zy0 / zH, zx1 / zW, zy1 / zH)
        if zoom_box is None:
            zoom_box = auto_box
        print(f"  [info] zoom_box = {zoom_box}")
        # Crop zoom image to its non-white content for the inset
        if crop:
            zoom_img = zoom_img[zy0:zy1, zx0:zx1]

        H, W = main_img.shape[0], main_img.shape[1]
        x0f, y0f, x1f, y1f = zoom_box
        x0, x1 = int(x0f * W), int(x1f * W)
        y0, y1 = int(y0f * H), int(y1f * H)

        ax_main = ax.inset_axes(main_rect)
        ax_main.imshow(main_img)
        ax_main.axis("off")
        ax_main.add_patch(plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor="#333333", linewidth=1.1, linestyle="--",
        ))

        ax_zoom = ax.inset_axes(inset_rect)
        ax_zoom.imshow(zoom_img)
        ax_zoom.set_xticks([])
        ax_zoom.set_yticks([])
        for spine in ax_zoom.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.3)

        connector_kw = dict(
            color="#555555", linewidth=1.2, linestyle="-", arrowstyle="-",
            zorder=1000, clip_on=False,
        )
        for (xa, ya), (xb, yb) in [
            ((x1 - 0.5, y0 - 0.5), (0, 1)),
            ((x1 - 0.5, y1 - 0.5), (0, 0)),
        ]:
            con = ConnectionPatch(
                xyA=(xa, ya), coordsA="data", axesA=ax_main,
                xyB=(xb, yb), coordsB="axes fraction", axesB=ax_zoom,
                **connector_kw,
            )
            fig.add_artist(con)
        return ax_main, ax_zoom

    def _add_structure_with_zoom(
        ax, img_path, zoom_box,
        main_rect=(0.0, 0.0, 0.58, 1.02),
        inset_rect=(0.60, 0.18, 0.40, 0.68),
    ):
        from matplotlib.patches import ConnectionPatch

        try:
            img = plt.imread(img_path)
        except Exception:
            return None, None

        H, W = img.shape[0], img.shape[1]
        x0f, y0f, x1f, y1f = zoom_box
        x0, x1 = int(x0f * W), int(x1f * W)
        y0, y1 = int(y0f * H), int(y1f * H)
        crop = img[y0:y1, x0:x1]
        ch, cw = crop.shape[0], crop.shape[1]

        ax_main = ax.inset_axes(main_rect)
        ax_main.imshow(img)
        ax_main.axis("off")
        ax_main.add_patch(plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor="#333333", linewidth=1.1, linestyle="--",
        ))

        ax_zoom = ax.inset_axes(inset_rect)
        ax_zoom.imshow(crop)
        ax_zoom.set_xticks([])
        ax_zoom.set_yticks([])
        for spine in ax_zoom.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.3)

        # Connect two corners of the zoom rectangle to the inset box.
        # The inset is to the right of the main image, so connect the right
        # side of the rectangle to the left side of the inset.
        connector_kw = dict(
            color="#555555",
            linewidth=1.2,
            linestyle="-",
            arrowstyle="-",
            zorder=1000,
            clip_on=False,
        )
        # top-right corner of rect  →  top-left corner of inset
        # fig.add_artist(ConnectionPatch(
        #     xyA=(x1, y0), coordsA="data", axesA=ax_main,
        #     xyB=(0,  0),  coordsB="data", axesB=ax_zoom,
        #     **connector_kw,
        # ))
        # # bottom-right corner of rect  →  bottom-left corner of inset
        # fig.add_artist(ConnectionPatch(
        #     xyA=(x1, y1),  coordsA="data", axesA=ax_main,
        #     xyB=(0,  ch),  coordsB="data", axesB=ax_zoom,
        #     **connector_kw,
        # ))

        # conn1 = ConnectionPatch(
        #     xyA=(x1, y0), coordsA="data", axesA=ax_main,
        #     xyB=(0, 0), coordsB="data", axesB=ax_zoom,
        #     **connector_kw,
        # )
        # conn1.set_clip_on(False)
        # ax.figure.add_artist(conn1)

        # conn2 = ConnectionPatch(
        #     xyA=(x1, y1), coordsA="data", axesA=ax_main,
        #     xyB=(0, ch), coordsB="data", axesB=ax_zoom,
        #     **connector_kw,
        # )
        # conn2.set_clip_on(False)
        # ax.figure.add_artist(conn2)

        # Image pixel coordinates: account for imshow's half-pixel extent.
        # Connect the right edge of the selected region to the left
        # edge of the inset, using axes fractions for inset endpoints.
        connections = [
            # Top-right of selected region -> top-left of inset
            ((x1 - 0.5, y0 - 0.5), (0, 1)),
            # Bottom-right of selected region -> bottom-left of inset
            ((x1 - 0.5, y1 - 0.5), (0, 0)),
        ]

        for (xa, ya), (xb, yb) in connections:
            con = ConnectionPatch(
                xyA=(xa, ya),
                coordsA="data",
                axesA=ax_main,
                xyB=(xb, yb),
                coordsB="axes fraction",
                axesB=ax_zoom,
                **connector_kw,
            )
            fig.add_artist(con)

        return ax_main, ax_zoom

    # =========================================================================
    # Panel E: 8WHT – LP Ring CryoEM Structure
    # =========================================================================

    ax_e.axis("off")

    ax_e.text(
        0.0, 1.02,
        "E. LP Ring (8WHT)",
        transform=ax_e.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
    )

    # Zoom: top-right arc — 2-3 subunits of the LP ring.
    _, ax_zoom_e = _add_structure_with_zoom(
        ax_e,
        ASSETS_DIR / "8wht_frustration.png",
        zoom_box=(0.8, 0.18, 0.915, 0.275),
    )
    if ax_zoom_e is not None:
        ax_zoom_e.text(
            0.5, -0.04,
            "Chain J",
            transform=ax_zoom_e.transAxes,
            fontsize=9,
            fontweight="bold",
            fontfamily="Times New Roman",
            ha="center",
            va="top",
            clip_on=False,
        )

    ax_e.text(
        0.5, -0.05,
        "13,364 residues · 52 chains",
        transform=ax_e.transAxes,
        fontsize=9,
        ha="center",
        va="top",
        clip_on=False,
    )

    ax_e.text(
        0.5, -0.13,
        f"GPU timing: 0.976 s (single-residue)",
        transform=ax_e.transAxes,
        fontsize=9,
        ha="center",
        va="top",
        color="#1565C0",
        clip_on=False,
    )

    # =========================================================================
    # Panel F: 7CGO – Flagellar Motor-Hook CryoEM Structure
    # =========================================================================

    ax_f.axis("off")

    ax_f.text(
        0.0, 1.02,
        "F. Flagellar Motor-Hook (7CGO)",
        transform=ax_f.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
    )

    # Full SR structure; zoom inset = separately-rendered DK D2 domain (mut frustration).
    _, ax_zoom_f = _add_structure_with_external_zoom(
        ax_f,
        main_img_path = ASSETS_DIR / "7cgo_dk_sr_frustration.png",
        zoom_img_path = ASSETS_DIR / "7cgo_render" / "7cgo_dk_d2.cif_mutational_best_orientation3.png",
        #zoom_img_path = Path(__file__).parent / "7cgo_dk_d2_frustration.png",
        zoom_box = (0.5861111111111111, 0.6938888888888889, 0.6533333333333333, 0.7908333333333334),
        crop=False
    )

    #        

    if ax_zoom_f is not None:
        ax_zoom_f.text(
            0.5, -0.04,
            "Chain DK, domain 2",
            transform=ax_zoom_f.transAxes,
            fontsize=9,
            fontweight="bold",
            fontfamily="Times New Roman",
            ha="center",
            va="top",
            clip_on=False,
        )

    ax_f.text(
        0.5, -0.05,
        "45,108 residues · 219 chains",
        transform=ax_f.transAxes,
        fontsize=9,
        ha="center",
        va="top",
        clip_on=False,
    )

    ax_f.text(
        0.5, -0.13,
        "GPU timing: 4.951 s (mutational)",
        transform=ax_f.transAxes,
        fontsize=9,
        ha="center",
        va="top",
        color="#1565C0",
        clip_on=False,
    )


    for ax in [ax_b, ax_c]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)


    # # -------------------------------------------------------------------------
    # # Geometry
    # # -------------------------------------------------------------------------

    # x0 = 0.18
    # x1 = 0.80

    # y_top = 0.82
    # y_bottom = 0.18

    # ys = [
    #     y_top - i * (y_top - y_bottom) / (len(benchmark_structures) - 1)
    #     for i in range(len(benchmark_structures))
    # ]

    # max_length = max(
    #     length
    #     for length, _ in benchmark_structures
    # )


    # # -------------------------------------------------------------------------
    # # Draw bars
    # # -------------------------------------------------------------------------

    # for y, (length, pdb) in zip(
    #     ys,
    #     benchmark_structures,
    # ):

    #     # Label: length
    #     ax_f.text(
    #         0.0,
    #         y,
    #         f"{length:,}",
    #         transform=ax_f.transAxes,
    #         fontsize=6.5,
    #         va="center",
    #         ha="left",
    #     )

    #     # PDB ID
    #     ax_f.text(
    #         0.97,
    #         y,
    #         pdb,
    #         transform=ax_f.transAxes,
    #         fontsize=6.5,
    #         va="center",
    #         ha="right",
    #     )

    #     # Proportional bar
    #     bar_width = (
    #         (x1 - x0)
    #         * length
    #         / max_length
    #     )

    #     ax_f.plot(
    #         [x0, x0 + bar_width],
    #         [y, y],
    #         linewidth=4,
    #         solid_capstyle="round",
    #         color="#777777",
    #         transform=ax_f.transAxes,
    #         clip_on=False,
    #     )


    # # -------------------------------------------------------------------------
    # # Column headers
    # # -------------------------------------------------------------------------

    # ax_f.text(
    #     0.0,
    #     y_top + 0.055,
    #     "Length",
    #     transform=ax_f.transAxes,
    #     fontsize=6.5,
    #     fontweight="bold",
    #     va="bottom",
    # )

    # ax_f.text(
    #     0.97,
    #     y_top + 0.055,
    #     "PDB",
    #     transform=ax_f.transAxes,
    #     fontsize=6.5,
    #     fontweight="bold",
    #     va="bottom",
    #     ha="right",
    # )


    # # -------------------------------------------------------------------------
    # # Length axis annotation
    # # -------------------------------------------------------------------------

    # ax_f.text(
    #     x0,
    #     0.08,
    #     "0",
    #     transform=ax_f.transAxes,
    #     fontsize=5.5,
    #     ha="center",
    #     va="top",
    # )

    # ax_f.text(
    #     x0 + (x1 - x0) * 1000 / max_length,
    #     0.08,
    #     "1,000",
    #     transform=ax_f.transAxes,
    #     fontsize=5.5,
    #     ha="center",
    #     va="top",
    # )

    # ax_f.text(
    #     x1,
    #     0.08,
    #     f"{max_length:,}",
    #     transform=ax_f.transAxes,
    #     fontsize=5.5,
    #     ha="center",
    #     va="top",
    # )

    # ax_f.text(
    #     (x0 + x1) / 2,
    #     0.01,
    #     "Protein length (residues)",
    #     transform=ax_f.transAxes,
    #     fontsize=6,
    #     ha="center",
    #     va="bottom",
    # )

    # -------------------------------------------------------------------------
    # Mode legend
    # -------------------------------------------------------------------------

    # mode_handles = [

    #     Line2D(

    #         [0],
    #         [0],

    #         color=PALETTE[
    #             "singleresidue"
    #         ],

    #         linewidth=2,

    #     ),

    #     Line2D(

    #         [0],
    #         [0],

    #         color=PALETTE[
    #             "dms"
    #         ],

    #         linewidth=2,

    #     ),

    #     Line2D(

    #         [0],
    #         [0],

    #         color=PALETTE[
    #             "mutational"
    #         ],

    #         linewidth=2,

    #     ),

    #     Line2D(

    #         [0],
    #         [0],

    #         color=PALETTE[
    #             "configurational"
    #         ],

    #         linewidth=2,

    #     ),

    # ]

    # mode_labels = [

    #     "Single-residue",

    #     "Deep Mutational Scanning",

    #     "Mutational",

    #     "Configurational",

    # ]

    # mode_legend = ax_f.legend(

    #     mode_handles,

    #     mode_labels,

    #     title="Mode",

    #     title_fontsize=7,

    #     fontsize=6.2,

    #     loc="upper left",

    #     frameon=True,

    #     handlelength=1.7,

    #     borderpad=0.4,

    #     labelspacing=0.35,

    #     handletextpad=0.4,

    # )

    # ax_f.add_artist(
    #     mode_legend
    # )

    # -------------------------------------------------------------------------
    # Compute legend
    # -------------------------------------------------------------------------

    PYTORCH_BLUE = "#1565C0"

    compute_handles = [

        Line2D(

            [0],
            [0],

            color=PYTORCH_BLUE,

            linestyle="-",

            linewidth=1.8,

        ),

        Line2D(

            [0],
            [0],

            color=PYTORCH_BLUE,

            linestyle="--",

            linewidth=1.8,

        ),

        Line2D(

            [0],
            [0],

            color="#555555",

            linestyle="--",

            linewidth=1.8,

        ),

        Line2D(

            [0],
            [0],

            color=MAROON,

            linestyle="",

            marker="D",

            markersize=6,

        ),

    ]

    ax_a.legend(

        compute_handles,

        [

            "PyTorch Frustratometer (H100 GPU)",

            "PyTorch Frustratometer (Xeon 8480+ CPU)",

            "FrustratometeR (Xeon 8480+ CPU)",

            "FrustratometeR: last valid point",

        ],

        title_fontsize=9,

        fontsize=7,

        loc="upper left",

        frameon=True,

        handlelength=1.8,

        borderpad=0.5,

        labelspacing=0.3,

        handletextpad=0.5,

    )

    ax_d.text(
        0.97,
        0.04,
        "FrustratometeR: 112 CPU cores (parallelized)",
        transform=ax_d.transAxes,
        fontsize=8,
        ha="right",
        va="bottom",
        color="#555555",
        style="italic",
    )

    # =========================================================================
    # Figure title
    # =========================================================================

    # fig.suptitle(

    #     "Frustratometer timing benchmark",

    #     fontsize=11,

    #     fontweight="bold",

    #     y=0.98,

    # )

    # =========================================================================
    # Save
    # =========================================================================


    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(

        OUTPUT,

        dpi=300,

        bbox_inches="tight",

    )

    plt.close(fig)

    print(
        f"\nSaved: {OUTPUT}"
    )


# =============================================================================
# Per-protein table data
# =============================================================================

def build_table_data(records):
    """Collect per-protein timings for GPU, CPU, and FrustratometeR.

    Rows include two extra flags that drive * annotations in the table:
      fr_modes_discarded  – FR sr/mut/conf data existed but was filtered out
      fr_dms_discarded    – FR DMS data existed but was filtered out
    """
    import math

    proteins = {}

    for record in records:
        label = record["hardware_label"]
        lower = label.lower()

        if "mac" in lower or "frustratometer" in lower:
            continue

        compute_type = classify_hardware(label)

        name = record["protein"].get("name", "?")
        length = record["protein"]["length"]
        if "7CGO" in name or "7cgo" in name:
            length = 45108

        results = record["results"]
        orig_results = record.get("orig_results") or {}

        warmup_time = sum(
            t for t in [
                results.get("reading") or 0.,
                results.get("distance_map") or 0.,
                results.get("awsem_model") or 0.,
            ]
        )

        def _get(key):
            v = results.get(key)
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                return None
            return v + warmup_time

        def _orig_valid(v):
            return v if (
                isinstance(v, (int, float))
                and not math.isnan(v)
                and not math.isinf(v)
                and v > 0
            ) else None

        key = (name, length)
        if key not in proteins:
            proteins[key] = {
                "name": name,
                "length": length,
                "gpu": {},
                "cpu": {},
                "fr":  {},
                "fr_modes_discarded": False,
                "fr_dms_discarded":   False,
            }

        hw = proteins[key][compute_type]
        for mode_key, result_key in [
            ("sr",   "frustration_singleresidue"),
            ("mut",  "frustration_mutational"),
            ("conf", "frustration_configurational"),
            ("dms",  "frustration_singleresidue_mut_scan"),
        ]:
            v = _get(result_key)
            if v is not None and mode_key not in hw:
                hw[mode_key] = v

        # FrustratometeR — apply the same validity / sanity filters as the plot
        fr = proteins[key]["fr"]
        skipped = orig_results.get("orig_skipped", False)

        orig_sr   = _orig_valid(orig_results.get("orig_singleresidue"))
        orig_mut  = _orig_valid(orig_results.get("orig_mutational"))
        orig_conf = _orig_valid(orig_results.get("orig_configurational"))
        orig_dms  = _orig_valid(orig_results.get("orig_singleresidue_mut_scan"))

        if not skipped and all([orig_sr, orig_mut, orig_conf]):
            for k, v in [("sr", orig_sr), ("mut", orig_mut), ("conf", orig_conf)]:
                if k not in fr:
                    fr[k] = v
        elif any([orig_sr, orig_mut, orig_conf]):
            # Data existed but was filtered (incomplete run or skipped)
            proteins[key]["fr_modes_discarded"] = True

        if orig_dms is not None and orig_sr is not None:
            if orig_dms >= 1.5 * orig_sr and "dms" not in fr:
                fr["dms"] = orig_dms
            elif "dms" not in fr:
                # DMS data existed but failed sanity check
                proteins[key]["fr_dms_discarded"] = True

    rows = sorted(proteins.values(), key=lambda x: x["length"])

    # Monotonicity filter for FR DMS (same logic as extract_pytorch_series)
    prev_dms = None
    for row in rows:
        v = row["fr"].get("dms")
        if v is not None:
            if prev_dms is not None and v <= prev_dms:
                del row["fr"]["dms"]
                row["fr_dms_discarded"] = True
            else:
                prev_dms = v

    return rows


# =============================================================================
# Table figure
# =============================================================================

def _pdb_label(name):
    """Extract 'PDBID Chain' from a filename-derived protein name.

    Handles two observed formats (after dropping the extension):
      {length}_{PDB}_{chain}   e.g. "50_1A92_C"   → "1A92 C"
      {length}_{PDB}           e.g. "13364_8WHT"   → "8WHT"
    When the second-to-last segment is purely numeric it is a length prefix,
    not a PDB ID, so the last segment is taken as the PDB (no chain label).
    """
    import re
    s = re.sub(r'\.[^.]+$', '', str(name)).strip()   # drop extension
    parts = s.split('_')
    if len(parts) >= 3 and parts[-2].isdigit():
        # Unlikely but guard: two consecutive numeric segments
        return parts[-1].upper()
    if len(parts) >= 3:
        # Normal: {prefix(es)}_{PDB}_{chain}
        pdb   = parts[-2].upper()
        chain = parts[-1].upper()
        return f"{pdb} {chain}"
    if len(parts) == 2 and parts[0].isdigit():
        # {length}_{PDB}  — no chain
        return parts[1].upper()
    if len(parts) >= 2:
        pdb   = parts[-2].upper()
        chain = parts[-1].upper()
        return f"{pdb} {chain}"
    return s.upper()[:8]


def _lighten(hex_color, amount=0.75):
    """Blend hex_color toward white by `amount` (0=original, 1=white)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hex_color)
    return (1 - (1 - r) * (1 - amount),
            1 - (1 - g) * (1 - amount),
            1 - (1 - b) * (1 - amount))


def make_table_figure(table_data):
    """Render per-protein timing table as a matplotlib figure."""
    if not table_data:
        print("No table data — skipping table figure.")
        return

    MODES = [("sr", "SR"), ("mut", "Mut"), ("conf", "Conf"), ("dms", "DMS")]
    HW    = [("gpu", "GPU"), ("cpu", "CPU"), ("fr",  "FR")]

    # (mode_key, hw_key, column_label)
    col_defs = [
        (mk, hk, f"{ml}\n({hl})")
        for mk, ml in MODES
        for hk, hl in HW
    ]

    col_headers = ["PDB", "n"] + [c[2] for c in col_defs]
    n_cols = len(col_headers)

    # Build cell text — use "—*" for data that existed but was filtered from the figure
    FR_MODES = {"sr", "mut", "conf"}

    cell_data = []
    for row in table_data:
        cells = [_pdb_label(row["name"]), f"{row['length']:,}"]
        for mode_key, hw_key, _ in col_defs:
            v = row.get(hw_key, {}).get(mode_key)
            if v is not None:
                cells.append(_fmt_time(v))
            elif hw_key == "fr":
                if mode_key in FR_MODES and row.get("fr_modes_discarded"):
                    cells.append("—*")
                elif mode_key == "dms" and row.get("fr_dms_discarded"):
                    cells.append("—*")
                else:
                    cells.append("—")
            else:
                cells.append("—")
        cell_data.append(cells)

    n_rows = len(cell_data)

    # Match fig1 mode colors from PALETTE; DMS → grayscale
    mode_color = {
        "sr":   PALETTE["singleresidue"],   # "#1E88E5"
        "mut":  PALETTE["mutational"],      # "#8E44AD"
        "conf": PALETTE["configurational"], # "#FF4081"
        "dms":  "#666666",                  # grayscale
    }
    mode_bg      = {mk: _lighten(c, 0.82) for mk, c in mode_color.items()}
    mode_bg_alt  = {mk: _lighten(c, 0.65) for mk, c in mode_color.items()}
    mode_hdr_bg  = {mk: _lighten(c, 0.35) for mk, c in mode_color.items()}

    # Tall header row to avoid clipping two-line labels
    ROW_H    = 0.42
    HDR_H    = 0.80   # inches for header row
    fig_h    = HDR_H + n_rows * ROW_H + 1.4
    fig_w    = max(16, n_cols * 1.05)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_data,
        colLabels=col_headers,
        cellLoc="center",
        loc="upper left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)

    # Force center alignment on every cell
    for cell in tbl.get_celld().values():
        cell.set_text_props(ha="center", va="center")

    # Scale header row height so two-line labels fit
    hdr_scale = HDR_H / ROW_H
    for j in range(n_cols):
        tbl[0, j].set_height(tbl[0, j].get_height() * hdr_scale)

    # Header row — mode-colored background matching fig1 palette
    for j in range(n_cols):
        cell = tbl[0, j]
        cell.set_text_props(color="white", fontweight="bold", fontsize=9)
        if j < 2:
            cell.set_facecolor("#2C3E50")
        else:
            mk = col_defs[j - 2][0]
            cell.set_facecolor(mode_hdr_bg[mk])

    # Data rows
    for i in range(n_rows):
        alt = (i % 2 == 1)
        for j in range(n_cols):
            cell = tbl[i + 1, j]
            if j < 2:
                cell.set_facecolor("#D5D8DC" if alt else "#ECF0F1")
                if j == 0:
                    cell.set_text_props(fontweight="bold")
            else:
                mk = col_defs[j - 2][0]
                cell.set_facecolor(mode_bg_alt[mk] if alt else mode_bg[mk])
            if cell.get_text().get_text() == "—":
                cell.set_text_props(color="#AAAAAA")

    tbl.auto_set_column_width(range(n_cols))

    ax.text(
        0.5, 1.01,
        "SR = single-residue  ·  Mut = mutational  ·  Conf = configurational  "
        "·  DMS = deep mutational scanning  ·  FR = FrustratometeR  "
        "·  —* = data measured but removed from figure (failed validity filter)",
        transform=ax.transAxes,
        fontsize=8.5, ha="center", va="bottom", color="#555555",
    )

    fig.suptitle(
        "PyTorch Frustratometer  ·  Timing benchmark  ·  per-protein table",
        fontsize=12, fontweight="bold", y=1.02,
    )

    OUTPUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUTPUT_TABLE), dpi=200, bbox_inches="tight")
    fig.savefig(str(OUTPUT_TABLE).replace(".png", ".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {OUTPUT_TABLE}")

def write_table_csv(table_data, path):
    MODES = [("sr", "SR"), ("mut", "Mut"), ("conf", "Conf"), ("dms", "DMFS")]
    HW    = [("gpu", "GPU"), ("cpu", "CPU"), ("fr", "FR")]

    def fmt(v):
        return "" if v is None else f"{v:.4g}"   # blank = no data

    rows = [
        ["PDB"]         + [_pdb_label(r["name"]) for r in table_data],
        ["n (residues)"] + [r["length"] for r in table_data],
    ]
    for mk, ml in MODES:
        for hk, hl in HW:
            rows.append(
                [f"{ml} {hl} (s)"]
                + [fmt(r.get(hk, {}).get(mk)) for r in table_data]
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved: {path}")


# =============================================================================
# Main
# =============================================================================

def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs-dir", type=Path, required=True,
                    help="directory of benchmark *.json files")
    ap.add_argument("--out-dir", type=Path, default=Path("timing_figures"),
                    help="where to write the figure and table (default: timing_figures)")
    ap.add_argument("--assets-dir", type=Path, default=ASSETS_DIR,
                    help="directory holding the rendered structure images for "
                         "panels E and F (8wht_frustration.png, "
                         "7cgo_dk_sr_frustration.png, 7cgo_render/)")
    return ap.parse_args()


def main():
    global BENCHMARK_DIR, OUTPUT, OUTPUT_TABLE, ASSETS_DIR
    args = _parse_args()
    ASSETS_DIR = args.assets_dir
    for _asset in ("8wht_frustration.png", "7cgo_dk_sr_frustration.png",
                   "7cgo_render/7cgo_dk_d2.cif_mutational_best_orientation3.png"):
        if not (ASSETS_DIR / _asset).exists():
            print(f"  warning: missing structure render {ASSETS_DIR / _asset}; "
                  "that panel will be blank")
    BENCHMARK_DIR = args.logs_dir
    if not BENCHMARK_DIR.is_dir() or not any(BENCHMARK_DIR.glob("*.json")):
        raise SystemExit(f"No benchmark JSON files found in {BENCHMARK_DIR}")
    OUTPUT       = args.out_dir / "fig_timing_benchmark.png"
    OUTPUT_TABLE = args.out_dir / "fig_timing_table.csv"

    records = load_benchmark_files(

        BENCHMARK_DIR

    )

    if not records:

        raise RuntimeError(

            "No benchmark JSON files found in "
            f"{BENCHMARK_DIR}"

        )

    series = extract_pytorch_series(
        records
    )

    print(
        "\nH100/server PyTorch benchmark data"
    )

    print(
        "=" * 80
    )

    for label, data in series.items():

        print(
            f"\n{label}"
        )

        for key, values in data.items():

            if not values:

                continue

            lengths = [

                x
                for x, _ in values

            ]

            print(

                f"  {key:>6}: "
                f"{len(values):3d} points "
                f"({min(lengths)}–{max(lengths)})"

            )

    print(
        "\nFrustratometeR H100/server:"
    )

    print("\nGPU single-residue timing per structure:")
    print(f"  {'L':>8}  {'time (s)':>12}")
    print(f"  {'-'*8}  {'-'*12}")
    for label, data in series.items():
        if classify_hardware(label) != "gpu":
            continue
        for length, t in data.get("sr", []):
            print(f"  {length:>8}  {t:>12.4f}")

    make_plot(
        series
    )

    table = build_table_data(records)
    write_table_csv(table, OUTPUT_TABLE)


if __name__ == "__main__":

    main()