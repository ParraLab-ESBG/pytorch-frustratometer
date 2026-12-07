"""Export numbered cluster selections as a standalone PyMOL command file."""
import json
from pathlib import Path
from textwrap import dedent

import pandas as pd

from ..structure.residue_constants import restype_3to1
from .plot_cluster_graph import cluster_palette


def cluster_structure(results_dir: Path, override: Path | None) -> Path | None:
    """Resolve an explicit structure or the original trajectory topology."""
    if override is not None:
        return override
    metadata = results_dir / "trajectory.json"
    if metadata.is_file():
        return Path(json.loads(metadata.read_text(encoding="utf-8"))["Topology"]["Path"])
    return None


def _member_identity(row) -> tuple[str | None, str, str]:
    """Convert a cluster row to the author identifiers expected by PyMOL."""
    chain = getattr(row, "ChainRes", None)
    if hasattr(row, "ChainRes"):
        chain = "" if pd.isna(chain) else str(chain)
    insertion = getattr(row, "InsCode", "")
    insertion = "" if pd.isna(insertion) else str(insertion).strip()
    return chain, f"{int(row.Res)}{'' if insertion == '.' else insertion}", str(row.AA)


def write_cluster_pml(
    output: Path, structure: Path, members: pd.DataFrame, *, labels: bool = True,
) -> None:
    """Write a PyMOL script for a sibling topology that validates author identities."""
    palette = cluster_palette(members["Cluster"].nunique())
    selections = {}
    colors = {}
    label_texts = {}
    for cid, group in members.groupby("Cluster", sort=True):
        name = f"cluster_{cid:03d}"
        colors[name] = tuple(float(value) for value in palette(int(cid))[:3])
        selections[name] = [_member_identity(row) for row in group.itertuples(index=False)]
        label_texts[name] = [f"{row.AA}{row.Res}" for row in group.itertuples(index=False)]
    body = dedent("""\
        obj = cmd.get_unused_name("cluster_topology")
        cmd.set("cif_use_auth", 1)
        cmd.load(structure, obj, format=structure_format)
        residues = {}
        alpha_carbons = {}
        for atom in cmd.get_model(f"{obj} and polymer.protein", state=1).atom:
            key = (atom.chain, atom.resi, atom.segi, atom.resn)
            residues.setdefault(key, []).append(atom.index)
            if atom.name == "CA":
                alpha_carbons.setdefault(key, atom.index)
        resolved = {}
        assigned = set()
        for selection, members in selections.items():
            indices = []
            anchors = []
            for chain, resi, aa in members:
                matches = [key for key in residues if key[1] == resi
                           and (key[0] == chain if chain is not None
                                else aa == "X" or aa_by_resn.get(key[3]) == aa)]
                if len(matches) != 1 or matches[0] in assigned:
                    raise ValueError(f"{selection}: missing, ambiguous or repeated residue "
                                     f"{chain!r}:{resi} ({aa})")
                assigned.add(matches[0])
                indices.extend(residues[matches[0]])
                anchors.append(alpha_carbons.get(matches[0], residues[matches[0]][0]))
            resolved[selection] = indices, anchors
        cmd.hide("everything", obj)
        cmd.show("cartoon", f"{obj} and polymer.protein")
        cmd.color("gray80", obj)
        for selection, (indices, anchors) in resolved.items():
            cmd.select_list(selection, obj, indices, mode="index", state=1)
            color = f"{selection}_color"
            cmd.set_color(color, colors[selection])
            cmd.color(color, selection)
            cmd.show("sticks", selection)
            if label_residues:
                anchor_selection = cmd.get_unused_name("cluster_label_atoms")
                cmd.select_list(anchor_selection, obj, anchors, mode="index", state=1)
                cmd.set("label_bg_color", color, anchor_selection)
                cmd.set("label_bg_transparency", 0.15, anchor_selection)
                cmd.set("label_color", "black", anchor_selection)
                for index, text in zip(anchors, label_texts[selection]):
                    cmd.label(f"{anchor_selection} and index {index}", repr(text))
                cmd.delete(anchor_selection)
        cmd.orient(obj)
        """)
    output.write_text(
        "python\nfrom pathlib import Path\nfrom pymol import cmd\n"
        f"structure = str(Path(cmd._pymol.__script__).resolve().with_name({structure.name!r}))\n"
        f"structure_format = {'pdb' if structure.suffix.lower() == '.pdb' else 'cif'!r}\n"
        f"label_residues = {labels!r}\n"
        f"label_texts = {label_texts!r}\n"
        f"selections = {selections!r}\ncolors = {colors!r}\naa_by_resn = {restype_3to1!r}\n"
        f"{body}python end\n",
        encoding="utf-8",
    )
