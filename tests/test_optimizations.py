import sys
import types

import dask.array as da
import numpy as np
import pytest
import xarray as xr

# The package initializer imports the legacy solver, whose Measurement Set
# adapter requires casacore even though these tests only use synthetic data.
xradio_measurement_set = types.ModuleType("xradio.measurement_set")
xradio_measurement_set.open_processing_set = lambda _: None
sys.modules.setdefault("xradio.measurement_set", xradio_measurement_set)

graphviper = types.ModuleType("graphviper")
graph_tools = types.ModuleType("graphviper.graph_tools")
graph_tools.coordinate_utils = types.SimpleNamespace()
sys.modules.setdefault("graphviper", graphviper)
sys.modules.setdefault("graphviper.graph_tools", graph_tools)
graphviper.graph_tools = sys.modules["graphviper.graph_tools"]
generate_workflow = types.ModuleType("graphviper.graph_tools.generate_dask_workflow")
generate_workflow.generate_dask_workflow = lambda *args, **kwargs: None
sys.modules.setdefault("graphviper.graph_tools.generate_dask_workflow", generate_workflow)
_optional_module_stubs = {
    "xradio.measurement_set": xradio_measurement_set,
    "graphviper": graphviper,
    "graphviper.graph_tools": sys.modules["graphviper.graph_tools"],
    "graphviper.graph_tools.generate_dask_workflow": generate_workflow,
}

from ohisama.backend import dataset  # noqa: E402
from ohisama.calibration import skycal  # noqa: E402
from ohisama.utilities import tools  # noqa: E402

for _module_name, _module_stub in _optional_module_stubs.items():
    if sys.modules.get(_module_name) is _module_stub:
        sys.modules.pop(_module_name)
if getattr(sys.modules.get("xradio"), "measurement_set", None) is xradio_measurement_set:
    del sys.modules["xradio"].measurement_set


def _calibration_data():
    time = np.array([0.0, 0.02, 0.04, 0.5, 0.52])
    frequencies = np.array([100.0, 200.0])
    antennas = np.array(["ea01"])
    polarizations = np.array(["XX", "YY"])
    spectrum = np.array(
        [
            [[[1.0, 10.0], [2.0, np.nan]]],
            [[[3.0, 30.0], [4.0, np.nan]]],
            [[[5.0, 50.0], [6.0, np.nan]]],
            [[[7.0, 70.0], [8.0, 80.0]]],
            [[[9.0, 90.0], [10.0, 100.0]]],
        ]
    )
    flags = np.zeros(spectrum.shape, dtype=bool)
    flags[:3, 0, 1, 1] = True
    integration = np.ones((time.size, antennas.size, frequencies.size, polarizations.size))
    integration[:, 0, 1, 1] = 0
    dataset = xr.Dataset(
        {
            "SPECTRUM": (("time", "antenna_name", "frequency", "polarization"), da.from_array(spectrum, chunks=(2, 1, 1, 2))),
            "FLAG": (("time", "antenna_name", "frequency", "polarization"), da.from_array(flags, chunks=(2, 1, 1, 2))),
            "EFFECTIVE_INTEGRATION_TIME": (("time", "antenna_name", "frequency", "polarization"), da.from_array(integration, chunks=(2, 1, 1, 2))),
        },
        coords={
            "time": time,
            "antenna_name": antennas,
            "frequency": frequencies,
            "polarization": polarizations,
        },
    )
    return dataset


def test_time_gap_detection_returns_slices_and_keeps_all_samples():
    dataset = xr.Dataset(coords={"time": [0.0, 0.02, 0.1, 0.12]})

    blocks, bounds = tools.get_block_indices(dataset)

    assert tools.find_integrations(dataset) == [2]
    assert blocks == [slice(0, 2), slice(2, 4)]
    assert bounds == [0.0, 0.12]


def test_time_gap_detection_supports_datetime_coordinates():
    times = np.array(
        ["2025-01-01T00:00:00.000", "2025-01-01T00:00:00.020", "2025-01-01T00:00:00.100"],
        dtype="datetime64[ms]",
    )
    dataset = xr.Dataset(coords={"time": times})

    assert tools.find_integrations(dataset) == [2]


def test_weighted_average_centroid_supports_datetime_coordinates():
    dataset = _calibration_data().assign_coords(
        time=np.array(
            [
                "2025-01-01T00:00:00.000",
                "2025-01-01T00:00:00.020",
                "2025-01-01T00:00:00.040",
                "2025-01-01T00:00:00.500",
                "2025-01-01T00:00:00.520",
            ],
            dtype="datetime64[ms]",
        )
    )

    _, time_centroid, _, _, _ = skycal._weighted_time_average(dataset)

    assert time_centroid == np.datetime64("2025-01-01T00:00:00.216", "ms")


def test_subselect_preserves_all_frequency_values():
    selection = {
        "task_coords": {
            "frequency": {"data": np.array([100.0, 200.0])},
            "antenna_name": {"data": np.array(["ea01"])},
        }
    }

    subselect = tools.get_subselect(selection)

    np.testing.assert_array_equal(subselect["frequency"], [100.0, 200.0])
    assert subselect["antenna_name"] == "ea01"


def test_solver_processes_each_block_and_frequency_with_nan_safe_flags(monkeypatch):
    dataset = _calibration_data()
    monkeypatch.setattr(skycal, "_open_processing_set", lambda _: {"ms0": dataset})
    node = {
        "processing_set_name": "synthetic.ps.zarr",
        "data_selection": {"ms0": {}},
        "task_coords": {
            "antenna_name": {"data": np.array(["ea01"])},
            "frequency": {"data": np.array([100.0, 200.0])},
        },
    }

    output = skycal.solve(node)["map_output"]

    assert len(output) == 8
    assert {(row["start_time"], row["stop_time"]) for row in output} == {(0.0, 0.04), (0.5, 0.52)}
    first_block = [row for row in output if row["block_index"] == 0]
    xx100 = next(row for row in first_block if row["frequency"] == 100.0 and row["polarization"] == "XX")
    assert xx100["calibration_solution"] == pytest.approx(3.0)
    fully_flagged = next(row for row in first_block if row["frequency"] == 200.0 and row["polarization"] == "YY")
    assert fully_flagged["effective_flag"] is True
    assert np.isnan(fully_flagged["calibration_solution"])
    assert "processing_set" not in node


def test_dataset_backend_preserves_shape_and_uses_views_when_possible():
    solution = np.arange(4, dtype=np.complex128).reshape(2, 2)
    weights = np.arange(4, dtype=np.float64).reshape(2, 2)
    flags = np.zeros((2, 2), dtype=bool)
    struct = {
        "ms": "ms0",
        "antenna_name": "ea01",
        "frequency": np.array([100.0, 200.0]),
        "polarization": np.array(["XX", "YY"]),
        "calibration_solution": solution,
        "total_weight": weights,
        "effective_flag": flags,
    }

    result = dataset.process(struct)

    assert result.CALIBRATION_SOLUTION.dims == ("ms", "antenna_name", "frequency", "polarization")
    assert result.CALIBRATION_SOLUTION.shape == (1, 1, 2, 2)
    assert np.shares_memory(result.CALIBRATION_SOLUTION.data, solution)


def test_processing_set_cache_is_bounded_and_clearable(monkeypatch):
    opened = []

    def fake_open(path):
        opened.append(path)
        return object()

    monkeypatch.setitem(sys.modules, "xradio.measurement_set", xradio_measurement_set)
    monkeypatch.setattr(xradio_measurement_set, "open_processing_set", fake_open)
    skycal._open_processing_set.cache_clear()

    for path in ("one", "two", "three"):
        skycal._open_processing_set(path)

    assert opened == ["one", "two", "three"]
    assert skycal._open_processing_set.cache_info().currsize == 2
    skycal._open_processing_set.cache_clear()


def test_frequency_batch_coordinate_count(monkeypatch):
    calls = []
    graphviper = types.ModuleType("graphviper")
    graph_tools = types.ModuleType("graphviper.graph_tools")
    graph_tools.coordinate_utils = types.SimpleNamespace(
        make_parallel_coord=lambda coord, n_chunks: calls.append(n_chunks) or (coord, n_chunks)
    )
    graphviper.graph_tools = graph_tools
    monkeypatch.setitem(sys.modules, "graphviper", graphviper)
    monkeypatch.setitem(sys.modules, "graphviper.graph_tools", graph_tools)

    class ProcessingSet:
        def get_combined_antenna_xds(self):
            return xr.Dataset(coords={"frequency": np.arange(10)})

    coordinates = tools.make_coordinates(
        ["frequency"], types.SimpleNamespace(xr_ps=ProcessingSet()), frequency_batch_size=4
    )

    assert calls == [3]
    assert coordinates["frequency"][1] == 3


def test_dataframe_reducer_does_not_write_dataframe_as_zarr(monkeypatch):
    from ohisama.backend import engine

    class Backend:
        @staticmethod
        def process(struct):
            return {"result": struct["value"]}

    monkeypatch.setattr(engine, "get_processing_backend", lambda _: Backend)

    result = skycal.write_calibration_table(
        [{"map_output": [{"value": 4}]}], {"engine": "junie_dataframe"}
    )

    assert result == [{"result": 4}]


def test_zarr_output_path_distinguishes_time_blocks(tmp_path):
    paths = []

    class Dataset:
        def to_zarr(self, path):
            paths.append(path)

    skycal._write_output_zarr_file(
        Dataset(),
        {
            "ms": "ms0",
            "antenna_name": "ea01",
            "frequency": np.array([100.0, 200.0]),
            "block_index": 1,
        },
        str(tmp_path / "synthetic.ps.zarr"),
    )

    assert len(paths) == 1
    assert paths[0].name == "block_1"


def test_dataframe_backend_uses_columnar_polars_constructor():
    pl = pytest.importorskip("polars")

    result = __import__("ohisama.backend.junie_dataframe", fromlist=["process"]).process(
        {"antenna": ["ea01", "ea02"], "gain": [1.0, 2.0]}
    )

    assert isinstance(result, pl.DataFrame)
    assert result.height == 2