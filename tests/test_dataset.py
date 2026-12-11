from pathlib import Path

import numpy as np

from ohisama.backend import dataset


def _output_record():
    return {
        "ms": "ms0",
        "antenna_name": "ea01",
        "frequency": np.array([100.0, 200.0]),
        "polarization": np.array(["XX", "YY"]),
        "calibration_solution": np.arange(4).reshape(2, 2),
        "total_weight": 2.0,
        "effective_flag": False,
    }


def test_dataset_backend_processes_multiple_nodes_without_writing(monkeypatch):
    monkeypatch.setattr(dataset, "_write_output_zarr_file", lambda **kwargs: None)
    graph = [
        {"processing_set_name": "first.ps.zarr", "map_output": [_output_record(), _output_record()]},
        {"processing_set_name": "second.ps.zarr", "map_output": _output_record()},
    ]

    results = dataset.process(graph, args=None)

    assert len(results) == 3
    assert all(result.CALIBRATION_SOLUTION.shape == (1, 1, 2, 2) for result in results)
    np.testing.assert_array_equal(results[0].TOTAL_WEIGHT, np.full((1, 1, 2, 2), 2.0))
    np.testing.assert_array_equal(results[0].EFFECTIVE_FLAG, np.zeros((1, 1, 2, 2), dtype=bool))
    assert results[0].frequency.values.tolist() == [100.0, 200.0]


def test_dataset_zarr_writer_uses_identifying_path_and_skips_existing_output(tmp_path):
    paths = []

    class Dataset:
        def to_zarr(self, path):
            paths.append(Path(path))

    base_name = tmp_path / "observation.ps.zarr"
    output_path = tmp_path / "observation.ps.skycal.zarr" / "ms0" / "ea01" / "100p0-200p0"
    dataset._write_output_zarr_file(Dataset(), _output_record(), str(base_name))

    assert paths == [output_path]
    output_path.mkdir(parents=True)
    dataset._write_output_zarr_file(Dataset(), _output_record(), str(base_name))
    assert paths == [output_path]