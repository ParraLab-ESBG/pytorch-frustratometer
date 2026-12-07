"""Topology mapping and coordinate validation for XTC frames."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from . import protein, residue_constants
from .geometry import calculate_distance_matrix
from .load_structure import _compute_sidechain_centroid
from .place_ideal_atoms import place_missing_cb, place_missing_o


@dataclass(frozen=True)
class BackbonePair:
    """An expected covalent backbone connection in trajectory atom order."""

    first: int
    second: int
    label: str


@dataclass(frozen=True)
class TrajectoryTopology:
    """Immutable topology metadata and the cached XTC-to-residue scatter map."""

    atoms: object
    prot: protein.Protein
    atom_count: int
    atom_indices: np.ndarray
    residue_indices: np.ndarray
    atom_slots: np.ndarray
    pairs: tuple[BackbonePair, ...]
    breaks: tuple[str, ...]
    residues: tuple[dict, ...]


def _atom_label(atoms, index: int) -> str:
    """Format an atom identity without dropping chain or insertion code."""
    return (f"{atoms.chain_id[index]}:{atoms.res_id[index]}"
            f"{str(atoms.ins_code[index]).strip()}:{atoms.atom_name[index]}")


def _validate_atom_identities(atoms, path: Path, indices: Iterable[int]) -> None:
    """Reject ambiguous identities, showing original source records for the first group."""
    groups: dict[tuple, list[int]] = {}
    for index in indices:
        key = (str(atoms.chain_id[index]), int(atoms.res_id[index]),
               str(atoms.ins_code[index]).strip(), str(atoms.atom_name[index]))
        groups.setdefault(key, []).append(int(index))
    duplicates = [(key, rows) for key, rows in groups.items() if len(rows) > 1]
    if not duplicates:
        return
    (chain, residue, insertion, atom), rows = duplicates[0]
    messages = [
        f"Selected topology has duplicate atom identities or alternate locations: {path}",
        f"Found {len(duplicates)} ambiguous atom identities. First: chain {chain!r}, "
        f"residue {residue}, insertion code {insertion or '.'!r}, atom {atom!r}.",
    ]
    annotations = atoms.get_annotation_categories()
    for index in rows:
        segment = str(atoms.trajectory_segment[index])
        if "trajectory_source_line" in annotations:
            record = str(atoms.trajectory_source_record[index])
            altloc = record[16:17].strip() or "."
            messages.append(f"  PDB line {atoms.trajectory_source_line[index]} "
                            f"(altloc={altloc!r}, segment={segment!r}):\n    {record}")
        else:
            altloc = (str(atoms.altloc_id[index]) if "altloc_id" in annotations else ".")
            messages.append(f"  mmCIF model-one atom row {atoms.trajectory_source_row[index]} "
                            f"(residue={atoms.res_name[index]!r}, altloc={altloc!r}, "
                            f"segment={segment!r})")
    raise ValueError("\n".join(messages))


def _read_topology_array(path: Path):
    """Read model one, preserving atom order, author IDs and diagnostic source records."""
    if path.suffix.lower() == ".pdb":
        from biotite.structure.io.pdb import PDBFile
        file = PDBFile.read(str(path))
        # Bond loading resolves PDB serials, which may be duplicated in the
        # records we need to validate and report first.
        atoms = file.get_structure(model=1, altloc="all")
        segments = []
        source_lines = []
        source_records = []
        segment = 0
        for number, line in enumerate(file.lines, 1):
            record = line[:6].strip()
            if record == "ENDMDL":
                break
            if record == "TER":
                segment += 1
            if record in ("ATOM", "HETATM"):
                segments.append(segment)
                source_lines.append(number)
                source_records.append(line)
        if len(segments) != len(atoms):
            raise ValueError("Cannot map PDB model-one segment boundaries to its atoms")
        atoms.set_annotation("trajectory_segment", np.asarray(segments))
        atoms.set_annotation("trajectory_source_line", np.asarray(source_lines))
        atoms.set_annotation("trajectory_source_record", np.asarray(source_records))
        return atoms, file
    if path.suffix.lower() == ".cif":
        from biotite.structure.io.pdbx import CIFFile, get_structure
        file = CIFFile.read(str(path))
        atoms = get_structure(file, model=1, altloc="all", use_author_fields=True)
        labels = get_structure(file, model=1, altloc="all", use_author_fields=False)
        atoms.set_annotation("trajectory_segment", labels.chain_id.copy())
        atoms.set_annotation("trajectory_source_row", np.arange(1, len(atoms) + 1))
        return atoms, None
    raise ValueError("Trajectory topology must be a PDB or mmCIF file")


def load_trajectory_topology(path: Path, chain: str | None, pbc: str) -> TrajectoryTopology:
    """Prepare topology mappings before filtering coordinates or decoding frames.

    Only recognized protein heavy atoms participate in unwrapping.  XTC atom
    indices always refer to the original, unfiltered topology atom ordering.
    Supported residue aliases use their standard amino-acid names for bond
    inference, after filtering has preserved the original inclusion rules.
    Explicit PDB connectivity survives atom selection and is supplemented with
    name-based bonds before enforcing segment boundaries and connectivity.
    """
    import biotite.structure as struc

    raw, pdb_file = _read_topology_array(path)
    atom_count = len(raw)
    selected = np.arange(atom_count)
    if chain:
        chains = chain.split(",")
        absent = set(chains) - set(raw.chain_id)
        if absent:
            raise ValueError(f"Topology does not contain chains {sorted(absent)}")
        selected = selected[np.isin(raw.chain_id, chains)]
    atoms = raw[selected].copy()
    recognized = set(residue_constants.restype_3to1) - {"UNK"}
    recognized.update(residue_constants.standardize_aa_mapping)
    # Mirror the converter's residue/atom filters before checking identities.
    # Unused atoms (including hydrogens) still occupy their original XTC indices,
    # but cannot make the model's retained atom assignments ambiguous.
    retained_residues = np.isin(atoms.res_name, list(recognized)) & (
        ~atoms.hetero | np.isin(atoms.res_name, list(residue_constants.standardize_aa_mapping))
    )
    retained_names = np.isin(atoms.atom_name, list(residue_constants.atom_order)) | (
        (atoms.res_name == "MSE") & (atoms.atom_name == "SE")
    )
    _validate_atom_identities(atoms, path, np.flatnonzero(retained_residues & retained_names))
    prot, (kept, residue_indices, slots) = protein._from_biotite_array(
        atoms, return_atom_mapping=True,
    )
    atoms = atoms[kept].copy()
    atom_indices = selected[kept]
    identities = [(_atom_label(atoms, i)) for i in range(len(atoms))]
    _validate_atom_identities(atoms, path, range(len(atoms)))
    if pdb_file is not None:
        bonded = pdb_file.get_structure(model=1, altloc="all", include_bonds=True)
        atoms.bonds = bonded[atom_indices].bonds

    residues = []
    for i in range(len(prot.aatype)):
        residues.append({
            "ResidueIndex": i, "ChainRes": str(prot.chain_id_map[prot.chain_index[i]]),
            "Res": int(prot.auth_seq_id[i]), "InsCode": str(prot.ins_code[i]).strip() or ".",
        })
    incomplete = np.flatnonzero(~prot.atom_mask[:, :3].astype(bool).all(axis=1))
    if len(incomplete):
        descriptions = []
        for i in incomplete:
            missing = [name for j, name in enumerate(("N", "CA", "C")) if not prot.atom_mask[i, j]]
            descriptions.append(f"{residues[i]} missing {','.join(missing)}")
        raise ValueError("Trajectory requires complete N/CA/C backbones: " + "; ".join(descriptions))

    # Match the amino-acid identities already used by Protein and the energy
    # model. Normalize only this filtered copy: doing so before conversion could
    # change which HETATM aliases are retained. Coordinates and order stay fixed.
    atoms.res_name = np.array([
        residue_constants.standardize_aa_mapping.get(name, name) for name in atoms.res_name
    ])
    # Supplement explicit bonds without relying on distances in a wrapped frame.
    inferred_bonds = struc.connect_via_residue_names(atoms)
    atoms.bonds = (inferred_bonds if atoms.bonds is None
                   else atoms.bonds.merge(inferred_bonds))
    bonds = atoms.bonds.as_array()
    same_segment = atoms.trajectory_segment[bonds[:, 0]] == atoms.trajectory_segment[bonds[:, 1]]
    atoms.bonds = struc.BondList(len(atoms), bonds[same_segment])
    pairs = []
    lookup = {(int(r), int(s)): k for k, (r, s) in enumerate(zip(residue_indices, slots))}
    bond_pairs = {tuple(sorted((int(a), int(b)))) for a, b, _ in atoms.bonds.as_array()}
    breaks = []
    for r in range(len(residues)):
        for first, second in ((lookup[r, 0], lookup[r, 1]), (lookup[r, 1], lookup[r, 2])):
            pairs.append(BackbonePair(first, second, f"{identities[first]}--{identities[second]}"))
        if r + 1 < len(residues) and prot.chain_index[r] == prot.chain_index[r + 1]:
            first, second = lookup[r, 2], lookup[r + 1, 0]
            if tuple(sorted((first, second))) in bond_pairs:
                pairs.append(BackbonePair(first, second, f"{identities[first]}--{identities[second]}"))
            else:
                breaks.append(f"Declared topology break: {identities[first]}--{identities[second]}")
    if pbc == "unwrap":
        if len(prot.chain_id_map) != 1 or breaks:
            raise ValueError("unwrap requires one continuous chain; use --trajectory-pbc none for prepared coordinates")
        if len(struc.find_connected(atoms.bonds, 0)) != len(atoms):
            raise ValueError("unwrap requires one connected protein; selected topology has disconnected atoms")
    return TrajectoryTopology(atoms, prot, atom_count, atom_indices, residue_indices,
                              slots, tuple(pairs), tuple(breaks), tuple(residues))


def frame_discontinuities(coords: np.ndarray, pairs: tuple[BackbonePair, ...], *,
                          check_bond_lengths: bool = True) -> list[str]:
    """Always check coordinate finiteness; optionally check bonds within 1.2–1.8 Å."""
    issues = []
    if not np.isfinite(coords).all():
        issues.append("Nonfinite selected protein coordinates")
    if not check_bond_lengths:
        return issues
    for pair in pairs:
        distance = float(np.linalg.norm(coords[pair.first] - coords[pair.second]))
        if not np.isfinite(distance) or distance < 1.2 or distance > 1.8:
            issues.append(f"{pair.label} distance={distance:.6f} Angstrom (allowed 1.2–1.8)")
    return issues


def prepare_frame_coordinates(topology: TrajectoryTopology, coords: np.ndarray,
                              box: np.ndarray | None, pbc: str) -> np.ndarray:
    """Apply explicitly selected PBC handling without changing the caller's frame."""
    if pbc == "none":
        return coords.copy()
    if pbc != "unwrap":
        raise ValueError(f"Unsupported trajectory PBC mode: {pbc}")
    if box is None or box.shape != (3, 3) or not np.isfinite(box).all() or abs(np.linalg.det(box)) < 1e-8:
        raise ValueError("unwrap requires a finite, nonsingular simulation box in every frame")
    # Nonfinite coordinates cannot be unwrapped; validation will report the frame error.
    if not np.isfinite(coords).all():
        return coords.copy()
    import biotite.structure as struc
    atoms = topology.atoms.copy()
    atoms.coord = coords.copy()
    atoms.box = box.copy()
    return struc.remove_pbc(atoms).coord.copy()


def prepare_frame(topology: TrajectoryTopology, coords: np.ndarray, coefficients,
                  dtype: torch.dtype) -> dict:
    """Prepare one validated trajectory frame as a calculation batch item.

    Reuse upstream geometry and centroid calculations without parsing a PDB or
    constructing the unused ideal-coordinate stream. Explicit topology masks
    distinguish missing CB/O atoms from present atoms at the coordinate origin.
    As in the upstream loader, raw geometry and distances use float64, while
    missing-atom placement and packed atom positions use the requested dtype.
    """
    prot = topology.prot
    raw = np.zeros_like(prot.atom_positions)
    raw[topology.residue_indices, topology.atom_slots] = coords
    raw_tensor = torch.from_numpy(raw).double()

    aa = torch.from_numpy(prot.aatype).long()
    mask = torch.ones(len(aa), dtype=torch.bool)
    hetatm = torch.from_numpy(prot.hetatm)
    chains = torch.from_numpy(prot.chain_index).long()
    cb_missing = torch.from_numpy(prot.atom_mask[:, 3] == 0) & (aa != 5)
    o_missing = torch.from_numpy(prot.atom_mask[:, 4] == 0)
    if cb_missing.any() or o_missing.any():
        completed = raw_tensor.clone().to(dtype)
        if cb_missing.any():
            completed = place_missing_cb(completed, mode="correct")
            raw_tensor[cb_missing, 3] = completed[cb_missing, 3].to(raw_tensor.dtype)
        if o_missing.any():
            completed = place_missing_o(completed, mode="correct")
            raw_tensor[o_missing, 4] = completed[o_missing, 4].to(raw_tensor.dtype)

    # Internal upstream helper keeps the six-slot representation identical to
    # the PDB loader without changing that loader's public interface.
    centroid = _compute_sidechain_centroid(raw_tensor).to(dtype)
    positions = torch.cat([raw_tensor[:, :5].to(dtype), centroid.unsqueeze(1)], dim=1)
    distance, _, edges = calculate_distance_matrix(
        raw_tensor[None], aa[None], (mask & ~hetatm.bool())[None],
        min_seq_distance=int(coefficients.min_seq_distance),
        max_distance=coefficients.tert_frust_cutoff, chain_index=chains,
        gly_hbeta=getattr(coefficients, "gly_hbeta", False),
    )
    indices = torch.tensor([row["Res"] for row in topology.residues], dtype=torch.long)
    labels = [f"{row['Res']}{'' if row['InsCode'] == '.' else row['InsCode']}"
              for row in topology.residues]
    return {"atom_positions": positions, "aa_type": aa, "seq_mask": mask,
            "distance": distance[0], "edge_index": edges[0], "residue_index": indices,
            "hetatm": hetatm, "chain_index": chains, "chain_id_map": prot.chain_id_map.tolist(),
            "res_labels": labels, "backbone_method": "none"}
