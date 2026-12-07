"""Filter statistics and figure checks without executing the script entrypoint."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def plotting():
    """Load plotting helpers without calling main."""
    spec = importlib.util.spec_from_file_location(
        "variable_filter", Path(__file__).resolve().parents[1] / "pytorch_frustratometer/plots/plot_variable_res_filter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constant_residues_fail_strict_range_filter(plotting):
    """Equal ranges do not pass, and an empty selection still plots."""
    matrix = pd.DataFrame(np.ones((2, 10)), index=["ALA_1", "GLY_2"])
    stats, threshold = plotting.filter_statistics(matrix, span=1, quantile=1)
    assert not stats.Variable.any()
    fig, ax = plotting.plot_filter(stats, threshold, 0.15)
    assert len(ax.lines) == 3
    assert ax.get_xlabel() == "Mean frustration"
    plotting.plt.close(fig)


def test_filter_matches_clustering_formula(plotting):
    """Use original frame indices and the same LOWESS and strict predicates."""
    matrix = pd.DataFrame([[0, 1, 2, 3], [1, 1, 1, 1]], columns=[0, 2, 4, 6])
    stats, threshold = plotting.filter_statistics(matrix, span=1, quantile=0.5)
    fitted = plotting._lowess_torch(plotting.torch.tensor(matrix.values, dtype=plotting.torch.float32),
                                    frac=1, frame_indices=plotting.torch.tensor([0, 2, 4, 6]))
    np.testing.assert_allclose(stats.Mean, fitted.mean(dim=1))
    np.testing.assert_allclose(stats.FrstRange, fitted.max(dim=1).values - fitted.min(dim=1).values)
    assert stats.Variable.tolist() == [True, False]
    assert threshold > 0


@pytest.mark.parametrize("mean,threshold", [(0.0, 0.0), (0.5, 0.5), (-0.5, 0.5)])
def test_mean_filter_includes_threshold_equality(plotting, monkeypatch, mean, threshold):
    """Zero means and both signs pass when absolute mean equals the threshold."""
    fitted = plotting.torch.tensor([[mean - 1, mean + 1], [0, 0]],
                                    dtype=plotting.torch.float32)
    monkeypatch.setattr(plotting, "_lowess_torch", lambda *args, **kwargs: fitted)
    stats, _ = plotting.filter_statistics(pd.DataFrame(fitted.numpy()), quantile=0.5,
                                          mean_threshold=threshold)
    assert stats.Variable.tolist() == [True, False]


@pytest.mark.parametrize("kwargs", [{"span": 0}, {"quantile": 2}, {"mean_threshold": -1}])
def test_invalid_filters(plotting, kwargs):
    """Invalid filter arguments must fail explicitly."""
    with pytest.raises(ValueError):
        plotting.filter_statistics(pd.DataFrame([[1, 2]]), **kwargs)


def test_crowded_labels_remain_inside_axes(plotting):
    """Adjust nearby residue labels without losing their point identities."""
    stats = pd.DataFrame({"Mean": [0.50, 0.51, 0.52],
                          "FrstRange": [0.80, 0.81, 0.82], "Variable": [True] * 3},
                         index=["ALA_1", "GLY_2", "LYS_3"])
    fig, ax = plotting.plot_filter(stats, 0.4, 0.15)
    fig.canvas.draw()
    labels = [text for text in ax.texts if text.get_text()]
    assert {text.get_text() for text in labels} == {"A_1", "G_2", "K_3"}
    bounds = ax.get_window_extent()
    for text in labels:
        box = text.get_window_extent(fig.canvas.get_renderer())
        assert bounds.x0 - 1 <= box.x0 <= box.x1 <= bounds.x1 + 1
        assert bounds.y0 - 1 <= box.y0 <= box.y1 <= bounds.y1 + 1
    plotting.plt.close(fig)


def test_integrated_plots_use_cached_analysis(monkeypatch):
    """Both integrated plots consume cached tensors rather than fitting again."""
    import torch
    from pytorch_frustratometer.plots import plot_res_dynamics as dynamics
    from pytorch_frustratometer.plots import plot_variable_res_filter as filters

    def reject(*args, **kwargs):
        """Reject any second smoothing pass."""
        pytest.fail("Integrated plotting must not refit")

    monkeypatch.setattr(dynamics, "_lowess_torch", reject)
    monkeypatch.setattr(filters, "_lowess_torch", reject)
    data = pd.DataFrame([[0.1, 0.2, 0.3]], index=["ALA_1"])
    data.attrs["frame_indices"] = [0, 2, 4]
    result = dict(frustra_data=data, fitted=torch.tensor(data.values),
                  means=torch.tensor([0.2]), frst_range=torch.tensor([0.2]),
                  communities=[["ALA_1"]], min_frst_range=0.7, filt_mean=0.15,
                  loess_span=0.05)
    first = filters.plot_variable_res_filter(result)
    second = dynamics.plot_cluster_dynamics(result, 0)
    np.testing.assert_array_equal(second.axes[0].lines[0].get_xdata(), [0, 2, 4])
    filters.plt.close(first)
    dynamics.plt.close(second)
