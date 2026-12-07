"""Draw the residue correlation network used for community detection."""
from math import ceil, sqrt

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from ..analysis.dynamic_clusters import cluster_node_labels


def _component_positions(graph: nx.Graph) -> dict:
    """Arrange each connected component on a circle and pack them on a grid."""
    components = sorted((sorted(nodes) for nodes in nx.connected_components(graph)),
                        key=lambda nodes: (-len(nodes), nodes))
    columns = ceil(sqrt(len(components)))
    positions = {}
    for i, nodes in enumerate(components):
        row, column = divmod(i, columns)
        row_size = min(columns, len(components) - row * columns)
        center_x = 2.4 * (column - (row_size - 1) / 2)
        for node, (x, y) in nx.circular_layout(nodes).items():
            positions[node] = (x + center_x, y - 2.4 * row)
    return positions


def plot_cluster_graph(result: dict):
    """Draw cluster membership and accepted correlations with uniform edges."""
    graph = result["graph"]
    positions = _component_positions(graph)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    try:
        nx.draw_networkx_edges(graph, positions, ax=ax, alpha=0.65,
                               edge_color="#667085", width=1.5)
        palette = cluster_palette(len(result["communities"]))
        for cid, community in enumerate(result["communities"]):
            nx.draw_networkx_nodes(graph, positions, nodelist=sorted(community), ax=ax,
                                   node_color=[palette(cid)], node_size=850, label=f"Cluster {cid}")
        nx.draw_networkx_labels(graph, positions, labels=cluster_node_labels(result),
                                font_size=8, bbox=dict(facecolor="white", alpha=0.8,
                                                       edgecolor="none", pad=0.5), ax=ax)
        handles = [Line2D([], [], marker="o", markersize=7, linestyle="none",
                          color=palette(cid), label=f"Cluster {cid}")
                   for cid in range(len(result["communities"]))]
        fig.legend(handles=handles, loc="outside lower center", ncols=min(4, max(1, len(handles))),
                   fontsize=9, labelspacing=0.8, columnspacing=1.5, borderaxespad=0.8,
                   frameon=False)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.12)
        ax.set_title(f"Residue communities in PCA space ({result['corr_type'].capitalize()})")
        ax.set_axis_off()
    except BaseException:
        plt.close(fig)
        raise
    return fig
def cluster_palette(count: int):
    """Return the shared color map for numbered clusters."""
    return plt.get_cmap("tab10" if count <= 10 else "hsv", count)


