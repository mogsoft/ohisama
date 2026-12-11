"""Reduce calibration results to xarray datasets and optional Zarr output."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import pathlib
from typing import Any

import numpy as np
import xarray as xr

import toolviper.utils.logger as logger


def _frequency_polarization_shape(
    value: Any, n_frequency: int, n_polarization: int
) -> np.ndarray:
    """Reshape or broadcast values to the dataset's four-dimensional layout.

    Args:
        value: Values to arrange along frequency and polarization axes.
        n_frequency: Number of frequency channels.
        n_polarization: Number of polarization products.

    Returns:
        An array shaped as ``(1, 1, n_frequency, n_polarization)``.
    """
    array = np.asarray(value)
    target_shape = (n_frequency, n_polarization)
    if array.size == n_frequency * n_polarization:
        array = array.reshape(target_shape)
    else:
        array = np.broadcast_to(array, target_shape)

    return array.reshape((1, 1, n_frequency, n_polarization))


def _create_dataset(struct: Mapping[str, Any]) -> xr.Dataset:
    """Build a calibration dataset from one map-output record.

    Args:
        struct: A record containing measurement-set identifiers, coordinates,
            calibration values, weights, and flags.

    Returns:
        An xarray dataset with calibration variables and named coordinates.
    """
    frequencies = np.asarray(struct["frequency"]).reshape(-1)
    polarizations = np.asarray(struct["polarization"]).reshape(-1)
    n_frequency = frequencies.size
    n_polarization = polarizations.size

    coords = {
        "ms": (["ms"], [struct["ms"]]),
        "antenna": (["antenna_name"], [struct["antenna_name"]]),
        "frequency": (["frequency"], frequencies),
        "polarization": (["polarization"], polarizations),
        "state_id": (["state"], ["start", "stop"]),
    }
    dims = ("ms", "antenna_name", "frequency", "polarization")
    data_vars = {
        "CALIBRATION_SOLUTION": (
            dims,
            _frequency_polarization_shape(
                struct["calibration_solution"], n_frequency, n_polarization
            ),
        ),
        "TOTAL_WEIGHT": (
            dims,
            _frequency_polarization_shape(struct["total_weight"], n_frequency, n_polarization),
        ),
        "EFFECTIVE_FLAG": (
            dims,
            _frequency_polarization_shape(struct["effective_flag"], n_frequency, n_polarization),
        ),
    }

    attributes = {
        "time_centroid": struct["time_centroid"],
        "effective_integration": struct["effective_integration"],
    }
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attributes)

def process(
    graph: Iterable[Mapping[str, Any]], args: Any, **kwargs: Any
) -> list[xr.Dataset]:
    """Convert graph nodes to datasets and write available Zarr outputs.

    Args:
        graph: Reduced graph nodes containing map outputs and processing-set names.
        args: Unused positional processor arguments, retained for backend API compatibility.
        **kwargs: Unused keyword processor arguments, retained for backend API compatibility.

    Returns:
        Datasets created from each map-output record.
    """
    final: list[xr.Dataset] = []

    # processing_backend = backend.engine.get_processing_backend(parameters["engine"])
    # if processing_backend is None:
    #     return final

    for node in graph:
        map_output = node["map_output"]
        output_structures = map_output if isinstance(map_output, list) else [map_output]
        for output_structure in output_structures:
            dataset = _create_dataset(output_structure)
            final.append(dataset)
            if callable(getattr(dataset, "to_zarr", None)):
                _write_output_zarr_file(
                    dataset=dataset,
                    parameters=output_structure,
                    base_name=node["processing_set_name"],
                )

    return final


def _write_output_zarr_file(
    dataset: xr.Dataset, parameters: Mapping[str, Any], base_name: str
) -> None:
    """Write a dataset to its calibration-specific Zarr path if absent.

    Args:
        dataset: Dataset to persist.
        parameters: Map-output record providing measurement-set, antenna, and
            frequency identifiers.
        base_name: Processing-set path used to derive the output directory and name.
    """
    ms = parameters["ms"]
    antenna = parameters["antenna_name"]
    frequencies = np.asarray(parameters["frequency"]).reshape(-1)
    frequency_path = "-".join(str(value).replace(".", "p").replace("/", "_") for value in frequencies)

    base_path = pathlib.Path(base_name).parent.absolute()
    output_name = pathlib.Path(base_name).stem + ".skycal.zarr"
    file_name = (
        base_path.joinpath(output_name)
        .joinpath(str(ms))
        .joinpath(str(antenna))
        .joinpath(frequency_path)
    )

    logger.info(f"Writing output to {file_name}")

    if not file_name.exists():
        dataset.to_zarr(file_name)