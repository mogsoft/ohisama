"""Reduce calibration results to xarray datasets and optional Zarr output."""

from __future__ import annotations

import pathlib
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr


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
    field_name = np.asarray(struct["field_name"]).reshape(-1)
    n_frequency = frequencies.size
    n_polarization = polarizations.size
    n_field_name = field_name.size

    coords = {
        "ms": (["ms"], [struct["ms"]]),
        "antenna": (["antenna_name"], [struct["antenna_name"]]),
        "frequency": (["frequency"], frequencies),
        "field_name": (["field_name"], field_name),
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
    tree = None
    output_name = None

    for i, node in enumerate(graph):
        map_output = node["map_output"]
        output_name = pathlib.Path(node["output_basename"]).stem + ".skycal.zarr"

        # Let's make the output datatree
        tree = _make_output_file(output_name)

        output_structures = map_output if isinstance(map_output, list) else [map_output]
        for output_structure in output_structures:
            dataset = _create_dataset(output_structure)
            final.append(dataset)
            if callable(getattr(dataset, "to_zarr", None)):
                tree = _update_datatree(
                    dataset=dataset,
                    parameters=output_structure,
                    output_name=output_name,
                    datatree=tree
                )

    if tree and output_name:
        tree.to_zarr(output_name, mode="w")

    else:
        logger.error(f"There was an uncaught error creating the datatree, filename: {output_name}")

    return final

@lru_cache
def _make_output_file(output_name)->xr.DataTree:

    if not pathlib.Path(output_name).exists():
        tree = xr.DataTree()
        return tree

    return xr.open_datatree(output_name, engine="zarr")

def _update_datatree(
    dataset: xr.Dataset, parameters: Mapping[str, Any], output_name: str, datatree: xr.DataTree
) -> xr.DataTree:
    """Update datatree to its calibration-specific Zarr path.

    Args:
        dataset: Dataset to write.
        parameters: Map-output record providing measurement-set, antenna, and
            frequency identifiers.
        ouput_name: Preprocessed output filename.
        datatree: xarray.DataTree to be updated.
    """
    ms = parameters["ms"]
    antenna = parameters["antenna_name"]
    frequencies = np.asarray(parameters["frequency"]).reshape(-1)
    frequency_path = "-".join(str(value).replace(".", "p").replace("/", "_") for value in frequencies)

    file_path = (
        pathlib.Path(str(ms))
        .joinpath(str(antenna))
        .joinpath(frequency_path)
    )

    logger.info(f"Writing output to {file_path}")

    datatree[str(file_path)] = dataset

    return datatree
