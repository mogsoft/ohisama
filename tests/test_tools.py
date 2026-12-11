import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from ohisama.utilities import tools


def test_time_helpers_cover_empty_and_single_sample_inputs():
    empty = xr.Dataset(coords={"time": np.array([], dtype=float)})
    single = xr.Dataset(coords={"time": [1.0]})

    assert tools.find_integrations(empty) == []
    assert tools.get_block_indices(empty) == ([], [None, None])
    assert tools.find_integrations(single) == []
    assert tools.get_block_indices(single) == ([slice(0, 1)], [1.0, 1.0])


def test_subselect_uses_supported_task_coordinates_only():
    selection = {
        "task_coords": {
            "antenna_name": {"data": np.array(["ea02", "ea01"])},
            "frequency": {"data": np.array([100.0, 200.0])},
            "field_name": {"data": np.array(["target", "other"])},
            "unknown": {"data": ["ignored"]},
        }
    }

    result = tools.get_subselect(selection)

    assert result["antenna_name"] == "ea01"
    np.testing.assert_array_equal(result["frequency"], [100.0, 200.0])
    assert result["field_name"] == "target"
    assert "unknown" not in result


def test_convert_calibration_output_flattens_iterables_and_can_make_table():
    pl = pytest.importorskip("polars")
    batches = ([{"antenna": "ea01"}], [{"antenna": "ea02"}])

    assert tools.convert_calibration_output(batches) == [
        {"antenna": "ea01"},
        {"antenna": "ea02"},
    ]
    table = tools.convert_calibration_output(batches, table=True)
    assert isinstance(table, pl.DataFrame)
    assert table.get_column("antenna").to_list() == ["ea01", "ea02"]


def test_make_coordinates_handles_all_supported_coordinate_types(monkeypatch):
    calls = []
    graphviper_module = types.ModuleType("graphviper")
    graph_tools_module = types.ModuleType("graphviper.graph_tools")
    graph_tools_module.coordinate_utils = SimpleNamespace(
        make_parallel_coord=lambda coord, n_chunks: calls.append((coord.name, n_chunks))
        or (coord.name, n_chunks)
    )
    graphviper_module.graph_tools = graph_tools_module
    monkeypatch.setitem(sys.modules, "graphviper", graphviper_module)
    monkeypatch.setitem(sys.modules, "graphviper.graph_tools", graph_tools_module)

    class ProcessingSet:
        def get_combined_antenna_xds(self):
            return xr.Dataset(
                coords={"antenna_name": ["ea01", "ea02"], "frequency": np.arange(5)}
            )

        def get_combined_field_and_source_xds(self):
            return xr.Dataset(
                coords={"field_name": ["target"], "polarization": ["XX", "YY"]}
            )

    result = tools.make_coordinates(
        ["antenna_name", "field_name", "polarization", "frequency", "unknown"],
        SimpleNamespace(xr_ps=ProcessingSet()),
        frequency_batch_size=2,
    )

    assert result["antenna_name"] == ("antenna_name", 2)
    assert result["field_name"] == ("field_name", 1)
    assert result["polarization"] == ("polarization", 2)
    assert result["frequency"] == ("frequency", 3)
    assert result["unknown"] is None
    assert [chunks for _, chunks in calls] == [2, 1, 2, 3]


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_make_coordinates_rejects_nonpositive_or_boolean_batch_sizes(batch_size):
    with pytest.raises(ValueError, match="positive integer"):
        tools.make_coordinates([], SimpleNamespace(), frequency_batch_size=batch_size)


def test_make_coordinates_rejects_noninteger_batch_sizes():
    with pytest.raises(TypeError, match="positive integer"):
        tools.make_coordinates([], SimpleNamespace(), frequency_batch_size=1.5)