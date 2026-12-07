"""Density selection must be independent of frustration-contact selection."""
from __future__ import annotations

import math

import pytest
import torch

from pytorch_frustratometer.coefficients import Coefficients
from pytorch_frustratometer.utils.density import compute_residue_densities


def density_inputs(distance, cfg, seq_mask=None, hetatm=None):
    """Build minimal density inputs with author numbering unrelated to position."""
    batch, length, _ = distance.shape
    return (
        torch.zeros(batch, length, 6, 3, dtype=distance.dtype),
        torch.zeros(batch, length, dtype=torch.long),
        torch.ones(batch, length, dtype=torch.bool) if seq_mask is None else seq_mask,
        torch.zeros(batch, length, dtype=torch.bool) if hetatm is None else hetatm,
        torch.arange(length).mul(10).add(100).expand(batch, -1),
        distance, cfg,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_density_includes_neighbors_absent_from_contact_edges(dtype):
    """Separation-2 density contributions survive every supplied contact selection."""
    distance = torch.full((1, 4, 4), 10., dtype=torch.float64)
    distance[:, torch.arange(4), torch.arange(4)] = 0
    distance[0, 0, 2] = distance[0, 2, 0] = 5.5
    expected_theta = 0.25 * (1 + math.tanh(5.0)) ** 2
    expected = torch.tensor([[expected_theta, 0, expected_theta, 0]], dtype=dtype)
    selections = (None, torch.empty(1, 2, 0, dtype=torch.long),
                  torch.tensor([[[0], [3]]]), torch.tensor([[[0], [2]]]))
    for separation in (2, 3, 4):
        cfg = Coefficients(min_seq_distance=separation, burial_min_sep=1)
        for edges in selections:
            water, burial, returned_distance = compute_residue_densities(
                *density_inputs(distance, cfg), edge_index=edges, dtype=dtype)
            assert water.dtype == burial.dtype == dtype
            assert returned_distance is distance
            torch.testing.assert_close(water, expected)
            torch.testing.assert_close(burial, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("burial_min_sep", [1, 2])
def test_density_applies_its_own_pair_masks(dtype, burial_min_sep):
    """Density honors burial separation, chains, residue masks, and cutoff boundaries."""
    cfg = Coefficients(burial_min_sep=burial_min_sep)
    distance = torch.full((1, 6, 6), 5.5, dtype=dtype)
    distance[:, torch.arange(6), torch.arange(6)] = 0
    distance[0, 0, 3] = distance[0, 3, 0] = cfg.tert_frust_cutoff
    distance[0, 1, 3] = distance[0, 3, 1] = cfg.tert_frust_cutoff + 0.01
    chains = torch.tensor([[0, 0, 0, 1, 1, 1]])
    seq_mask = torch.tensor([[True, True, True, True, False, True]])
    hetatm = torch.tensor([[False, False, False, False, False, True]])
    expected = torch.zeros(1, 6, dtype=dtype)
    for i in range(6):
        for j in range(i + 1, 6):
            if not (seq_mask[0, i] and seq_mask[0, j]) or hetatm[0, i] or hetatm[0, j]:
                continue
            if chains[0, i] == chains[0, j] and j - i <= burial_min_sep:
                continue
            d = float(distance[0, i, j])
            if d > cfg.tert_frust_cutoff:
                continue
            theta = 0.25 * (1 + math.tanh(cfg.eta * (d - float(cfg.well_rmin[0]))))
            theta *= 1 + math.tanh(cfg.eta * (float(cfg.well_rmax[0]) - d))
            expected[0, i] += theta
            expected[0, j] += theta
    water, burial, _ = compute_residue_densities(
        *density_inputs(distance, cfg, seq_mask, hetatm), chain_index=chains, dtype=dtype)
    torch.testing.assert_close(water, expected)
    torch.testing.assert_close(burial, expected)
