from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from ohisama.calibration import skycal


def _calibration_dataset():
    spectrum = np.array(
        [
            [[[1.0, 10.0], [2.0, 20.0]]],
            [[[3.0, 30.0], [4.0, 40.0]]],
        ]
    )
    return xr.Dataset(
        {
            "SPECTRUM": (
                ("time", "antenna_name", "frequency", "polarization"),
                spectrum,
            ),
            "FLAG": (
                ("time", "antenna_name", "frequency", "polarization"),
                np.zeros(spectrum.shape, dtype=bool),
            ),
            "EFFECTIVE_INTEGRATION_TIME": (
                ("time", "antenna_name", "frequency", "polarization"),
                np.ones(spectrum.shape),
            ),
        },
        coords={
            "time": [0.0, 0.02],
            "antenna_name": ["ea01"],
            "frequency": [100.0, 200.0],
            "polarization": ["XX", "YY"],
        },
    )


def test_frequency_polarization_array_orders_axes_and_rejects_extra_dimensions():
    values = xr.DataArray(
        np.arange(6).reshape(2, 1, 3),
        dims=("polarization", "antenna_name", "frequency"),
    )

    result = skycal._frequency_polarization_array(values)

    np.testing.assert_array_equal(result, np.arange(6).reshape(2, 3).T)
    np.testing.assert_array_equal(
        skycal._frequency_polarization_array(xr.DataArray([7], dims="time")),
        np.array([[7]]),
    )
    with pytest.raises(ValueError, match="Unexpected reduced dimensions"):
        skycal._frequency_polarization_array(xr.DataArray([1, 2], dims="time"))


def test_calibration_metadata_and_integration_helpers_handle_fallbacks():
    metadata = SimpleNamespace(field_name=SimpleNamespace(values=np.array(["metadata"])))
    assert skycal._field_name(SimpleNamespace(field_and_source_base_xds=metadata), {}) == "metadata"
    assert skycal._field_name(SimpleNamespace(), {"field_name": "selected"}) == "selected"
    assert skycal._field_name(SimpleNamespace(), {}) == ""
    assert skycal._integration_for_frequency(2.5, 3) == 2.5
    assert skycal._integration_for_frequency(np.array([4.0]), 3) == 4.0
    assert skycal._integration_for_frequency(np.array([1.0, 2.0]), 1) == 2.0


def test_weighted_time_average_returns_weighted_values_and_centroid():
    block = xr.Dataset(
        {
            "SPECTRUM": (
                ("time", "frequency", "polarization"),
                [[[1.0, 10.0]], [[3.0, 30.0]]],
            ),
            "FLAG": (
                ("time", "frequency", "polarization"),
                np.zeros((2, 1, 2), dtype=bool),
            ),
            "EFFECTIVE_INTEGRATION_TIME": (
                ("time", "frequency", "polarization"),
                [[[1.0, 2.0]], [[3.0, 2.0]]],
            ),
        },
        coords={"time": [0.0, 0.02], "frequency": [100.0], "polarization": ["XX", "YY"]},
    )

    solution, centroid, integration, weight, flag = skycal._weighted_time_average(block)

    np.testing.assert_allclose(solution, [[2.5, 20.0]])
    assert centroid == pytest.approx(0.01)
    np.testing.assert_array_equal(integration, [[4.0, 4.0]])
    np.testing.assert_array_equal(weight, [[4.0, 4.0]])
    np.testing.assert_array_equal(flag, [[False, False]])


def test_solve_dataset_engine_returns_array_record_for_each_time_block(monkeypatch):
    monkeypatch.setattr(skycal, "_open_processing_set", lambda _: {"ms0": _calibration_dataset()})
    node = {
        "processing_set_name": "synthetic.ps.zarr",
        "data_selection": {"ms0": {}},
        "task_coords": {
            "antenna_name": {"data": np.array(["ea01"])},
            "frequency": {"data": np.array([100.0, 200.0])},
        },
        "engine": "dataset",
    }

    result = skycal.solve(node)

    assert result is node
    assert len(result["map_output"]) == 1
    output = result["map_output"][0]
    assert output["block_index"] == 0
    assert output["start_time"] == 0.0
    assert output["stop_time"] == 0.02
    assert output["calibration_solution"].shape == (2, 2)


def test_sky_calibration_builds_and_computes_the_workflow(monkeypatch, tmp_path):
    calls = {}
    processing_set = SimpleNamespace(
        xr_ps=SimpleNamespace(query=lambda **kwargs: calls.update(query=kwargs) or "datatree")
    )
    monkeypatch.setattr(
        skycal,
        "open_processing_set",
        lambda path: calls.update(opened=path) or processing_set,
    )
    monkeypatch.setattr(
        skycal.ohisama.utilities.tools,
        "make_coordinates",
        lambda **kwargs: calls.update(coordinates=kwargs) or {"frequency": "coords"},
    )
    fake_graph_tools = SimpleNamespace(
        coordinate_utils=SimpleNamespace(
            interpolate_data_coords_onto_parallel_coords=lambda **kwargs: "mapping"
        ),
        map=lambda **kwargs: calls.update(map=kwargs) or "mapped",
        reduce=lambda **kwargs: calls.update(reduce=kwargs) or "reduced",
    )
    monkeypatch.setattr(skycal, "graph_tools", fake_graph_tools)
    monkeypatch.setattr(skycal, "generate_dask_workflow", lambda graph: "workflow")
    monkeypatch.setattr(skycal.dask, "compute", lambda workflow: ("computed",))

    result = skycal.sky_calibration(Path(tmp_path / "sample.ps.zarr"), backend="dataframe")

    assert result == "computed"
    assert calls["opened"] == str(tmp_path / "sample.ps.zarr")
    assert calls["query"] == {"scan_intents": "OBSERVE_TARGET#OFF_SOURCE"}
    assert calls["map"]["node_task"] is skycal.solve
    assert calls["reduce"]["mode"] == "single_node"