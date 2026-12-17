"""Build and execute off-source sky calibration workflows."""

import pathlib
from functools import lru_cache
from typing import Any

import dask
import graphviper.graph_tools as graph_tools
import numpy as np
import toolviper
import toolviper.utils.logger as logger
import xarray as xr
from graphviper.graph_tools.generate_dask_workflow import generate_dask_workflow
from xradio.measurement_set import open_processing_set

import ohisama
from ohisama.utilities import tools as tools


@lru_cache(maxsize=2)
def _open_processing_set(processing_set_name: str) -> Any:
    """Open a processing set, caching up to two names per process.

    Args:
        processing_set_name: Path or identifier accepted by xradio.

    Returns:
        The opened processing set.
    """
    from xradio.measurement_set import open_processing_set

    return open_processing_set(processing_set_name)

@toolviper.utils.parameter.validate(add_data_type=pathlib.Path)
def sky_calibration(
        file_path: pathlib.Path | str,
        backend: str = "dataset",
        intents: dict | None = None,
        output_name: str | pathlib.Path | None = None
) -> Any:
    """Compute an off-source calibration workflow for a processing set.

    The backend selects the graph reduction processor and output format. The
    result is the first value returned by computing the generated workflow.

    Args:
        file_path: Processing-set path to calibrate.
        backend: Name of the backend used to reduce workflow results.
        intents: A dictionary of intent names and values in the form of:
            ex. intents = {
                    scan_intent="SOME_INTENT",
                    field_name="some_field_name,
                    .....,
                    some_coordinate="some_coordinate_selection"
                }
        output_name: The basename of the desired output name.

    Returns:
        Computed results from the generated workflow.
    """

    if isinstance(file_path, str):
        file_path = pathlib.Path(file_path)

    ps_xdt = open_processing_set(str(file_path))

    datatree = ps_xdt
    if intents is not None:
        datatree = ps_xdt.xr_ps.query(**intents)

    coordinates = ohisama.utilities.tools.make_coordinates(coords=["antenna_name", "frequency"], datatree=datatree)

    node_mapping = graph_tools.coordinate_utils.interpolate_data_coords_onto_parallel_coords(
        parallel_coords=coordinates, input_data=datatree, ps_partition=None
    )

    graph = graph_tools.map(
        input_data=datatree,
        node_task=ohisama.calibration.skycal.solve,
        node_task_data_mapping=node_mapping,
        input_params={
            "processing_set_name": str(file_path),
            "output_basename": output_name if output_name else str(file_path),
            "engine": backend
        })

    # Get the backend processing function
    processing_function = ohisama.backend.engine.get_processing_backend(backend)
    if not hasattr(processing_function, "process"):
        logger.error("Backend function doesn't have a processing method.")
        return None


    graph = graph_tools.reduce(
        graph=graph,
        reduce_node_task=processing_function.process,
        input_params={
            "engine": backend,
        },
        mode="single_node"
    )

    workflow = generate_dask_workflow(graph)

    output = dask.compute(workflow)

    return output[0]


def solve_(node_structure: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    # DEPRECATED FOR NOW BECAUSE OF GRAPHVIPER NODE CREATION ODDITY
    """Solve time blocks for the first selected measurement set in a node.

    Store records in ``node_structure['map_output']``. Dataset records hold
    arrays per block; other engines produce a record per frequency and
    polarization. Return the records for the dataframe engine and the mutated
    node structure otherwise.

    Args:
        node_structure: Graph node with data selections, task coordinates,
            processing-set name, and optional backend engine.

    Returns:
        Result records for the dataframe backend, or the updated node structure.
    """
    ps_xdt = _open_processing_set(str(node_structure["processing_set_name"]))

    # Grabs the first value of the list without allocating a full list.
    ms = next(iter(node_structure["data_selection"]))

    frequency_values = np.asarray(node_structure["task_coords"]["frequency"]["data"]).reshape(-1)
    subselect = tools.get_subselect(node_structure)
    data = ps_xdt[ms].sel(subselect)

    block_slices, _ = tools.get_block_indices(data)
    field_name = _field_name(data, subselect)
    polarization = np.asarray(data.polarization.values)
    antenna_name = subselect["antenna_name"]
    engine = node_structure.get("engine")

    results = []
    for block_index, block_slice in enumerate(block_slices):
        block = data.isel(time=block_slice)
        (
            calibration_solution,
            time_centroid,
            effective_integration,
            total_weight,
            effective_flag
        ) = _weighted_time_average(block)

        block_times = np.asarray(block.time.data)

        common = {
            "field_name": field_name,
            "ms": ms,
            "time_centroid": time_centroid,
            "start_time": block_times[0],
            "stop_time": block_times[-1],
            "block_index": block_index,
        }

        if engine == "dataset":
            results.append({
                **common,
                "antenna_name": antenna_name,
                "frequency": frequency_values,
                "polarization": polarization,
                "effective_integration": effective_integration,
                "calibration_solution": calibration_solution,
                "total_weight": total_weight,
                "effective_flag": effective_flag,
            })
            continue

        for frequency_index, frequency in enumerate(frequency_values):
            integration = _integration_for_frequency(effective_integration, frequency_index)
            for polarization_index, polarization_name in enumerate(polarization):
                results.append({
                    **common,
                    "antenna_name": antenna_name,
                    "frequency": frequency,
                    "polarization": polarization_name,
                    "effective_integration": integration,
                    "calibration_solution": calibration_solution[frequency_index, polarization_index],
                    "total_weight": total_weight[frequency_index, polarization_index],
                    "effective_flag": bool(effective_flag[frequency_index, polarization_index]),
                })

    node_structure["map_output"] = results

    # If we want a dataframe there is no need to mave the rest of the data.
    if engine == "dataframe":
        return results

    return node_structure


def solve(node_structure: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    """Solve time blocks for the first selected measurement set in a node.

    Store records in ``node_structure['map_output']``. Dataset records hold
    arrays per block; other engines produce a record per frequency and
    polarization. Return the records for the dataframe engine and the mutated
    node structure otherwise.

    Args:
        node_structure: Graph node with data selections, task coordinates,
            processing-set name, and optional backend engine.

    Returns:
        Result records for the dataframe backend, or the updated node structure.
    """
    ps_xdt = _open_processing_set(str(node_structure["processing_set_name"]))
    results = []

    frequency_values = np.asarray(node_structure["task_coords"]["frequency"]["data"]).reshape(-1)
    subselect = tools.get_subselect(node_structure)

    antenna_name = subselect["antenna_name"]
    engine = node_structure.get("engine")

    for ms in node_structure["data_selection"]:
        # Grabs the first value of the list without allocating a full list.
        # ms = next(iter(node_structure["data_selection"]))

        data = ps_xdt[ms].sel(subselect)

        block_slices, _ = tools.get_block_indices(data)
        field_name = _field_name(data, subselect)
        polarization = np.asarray(data.polarization.values)

        # For some reason the node_mapping doesn't break things up the way I would expect so we will loop[ over fields for now.
        for block_index, block_slice in enumerate(block_slices):
            block = data.isel(time=block_slice)
            (
                calibration_solution,
                time_centroid,
                effective_integration,
                total_weight,
                effective_flag
            ) = _weighted_time_average(block)

            block_times = np.asarray(block.time.data)

            common = {
                "field_name": field_name,
                "ms": ms,
                "time_centroid": time_centroid,
                "start_time": block_times[0],
                "stop_time": block_times[-1],
                "block_index": block_index,
            }

            if engine == "dataset":
                results.append({
                    **common,
                    "antenna_name": antenna_name,
                    "frequency": frequency_values,
                    "polarization": polarization,
                    "effective_integration": effective_integration,
                    "calibration_solution": calibration_solution,
                    "total_weight": total_weight,
                    "effective_flag": effective_flag,
                })
                continue

            for frequency_index, frequency in enumerate(frequency_values):
                integration = _integration_for_frequency(effective_integration, frequency_index)
                for polarization_index, polarization_name in enumerate(polarization):
                    results.append({
                        **common,
                        "antenna_name": antenna_name,
                        "frequency": frequency,
                        "polarization": polarization_name,
                        "effective_integration": integration,
                        "calibration_solution": calibration_solution[frequency_index, polarization_index],
                        "total_weight": total_weight[frequency_index, polarization_index],
                        "effective_flag": bool(effective_flag[frequency_index, polarization_index]),
                    })

        node_structure["map_output"] = results

    # If we want a dataframe there is no need to mave the rest of the data.
    if engine == "dataframe":
        return results

    return node_structure


def _field_name(data: xr.Dataset, subselect: dict[str, Any]) -> Any:
    """Get the first field name from metadata, selection, or an empty string.

    Args:
        data: Selected dataset, which may contain field-and-source metadata.
        subselect: Applied coordinate selection.

    Returns:
        The resolved field name, or an empty string when unavailable.
    """
    field_and_source = getattr(data, "field_and_source_base_xds", None)

    if field_and_source is not None and hasattr(field_and_source, "field_name"):
        return np.asarray(field_and_source.field_name.values)[0]

    if "field_name" in subselect:
        return subselect["field_name"]

    return ""


def _frequency_polarization_array(value: Any) -> np.ndarray:
    """Convert a value to an array, ordering DataArray dimensions when present.

    Missing frequency or polarization dimensions are added; other singleton
    dimensions are removed. Extra non-singleton dimensions raise ValueError.
    Non-DataArray inputs are converted without dimension normalization.

    Args:
        value: DataArray or array-like value to convert.

    Returns:
        A NumPy array, with DataArray frequency and polarization axes ordered.

    Raises:
        ValueError: If a DataArray has unexpected non-singleton dimensions.
    """
    if isinstance(value, xr.DataArray):
        if "frequency" not in value.dims:
            value = value.expand_dims(frequency=[0])

        if "polarization" not in value.dims:
            value = value.expand_dims(polarization=[0])

        singleton_dims = [
            dim for dim in value.dims
            if dim not in {"frequency", "polarization"} and value.sizes[dim] == 1
        ]

        if singleton_dims:
            value = value.squeeze(dim=singleton_dims, drop=True)

        extra_dims = set(value.dims) - {"frequency", "polarization"}

        if extra_dims:
            raise ValueError(f"Unexpected reduced dimensions: {sorted(extra_dims)}")

        value = value.transpose("frequency", "polarization").data

    return np.asarray(value)


def _integration_for_frequency(value: Any, index: int) -> Any:
    """Extract a scalar integration, broadcasting a single value if needed.

    Args:
        value: Scalar or array of effective integration values.
        index: Frequency index to extract when multiple values are present.

    Returns:
        The selected integration value as a Python scalar.
    """
    values = np.asarray(value)
    if values.ndim == 0 or values.size == 1:
        return values.reshape(-1)[0].item()

    return values.reshape(-1)[index].item()


def _weighted_time_average(
    block: xr.Dataset,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a nonempty time block to calibration values and metadata.

    Unflagged finite spectrum samples with finite positive integration are
    used in the weighted sum and total weight. The sum multiplies the masked
    spectrum by the original integration, so non-finite integrations can still
    affect it. Zero total weight yields NaN and a true effective flag. Effective
    integration is the separate, unmasked sum over time. The centroid is the
    unweighted mean of times, with datetime offsets averaged in nanoseconds.

    Return solution, centroid, effective integration, total weight, and flag.
    Solution, weight, and flag arrays have frequency and polarization axes.

    Args:
        block: Nonempty time slice containing spectrum, flags, integration,
            frequency, polarization, and time coordinates.

    Returns:
        A tuple of calibration solution, time centroid, effective integration,
        total weight, and effective flag arrays.
    """
    spectrum = block.SPECTRUM
    integration = block.EFFECTIVE_INTEGRATION_TIME
    valid = (
        np.logical_not(block.FLAG)
        & np.isfinite(spectrum)
        & np.isfinite(integration)
        & (integration > 0)
    )

    weighted_sum = (xr.where(valid, spectrum, 0) * integration).sum(dim="time")
    weight_total = xr.where(valid, integration, 0).sum(dim="time")
    effective_integration = integration.sum(dim="time")

    weighted_sum, weight_total, effective_integration = dask.compute(
        weighted_sum, weight_total, effective_integration
    )

    positive_weight = weight_total > 0
    safe_weight = xr.where(positive_weight, weight_total, 1)
    calibration_solution = xr.where(positive_weight, weighted_sum / safe_weight, np.nan)

    time_values = np.asarray(block.time.data)
    if time_values.dtype.kind == "M":
        offsets = (time_values - time_values[0]).astype("timedelta64[ns]").astype(np.int64)
        time_centroid = time_values[0] + np.timedelta64(int(offsets.mean()), "ns")

    else:
        time_centroid = time_values.mean(axis=0)

    return (
        _frequency_polarization_array(calibration_solution),
        time_centroid,
        np.asarray(effective_integration.data),
        _frequency_polarization_array(weight_total),
        _frequency_polarization_array(~positive_weight),
    )
