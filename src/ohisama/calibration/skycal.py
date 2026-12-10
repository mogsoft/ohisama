from functools import lru_cache

import pathlib
import ohisama
import dask
import numpy as np
import xarray as xr
import toolviper.utils.logger as logger

from ohisama.utilities import tools as tools
import graphviper.graph_tools as graph_tools

from graphviper.graph_tools.generate_dask_workflow import generate_dask_workflow
from xradio.measurement_set import open_processing_set

@lru_cache(maxsize=2)
def _open_processing_set(processing_set_name: str):
    from xradio.measurement_set import open_processing_set

    return open_processing_set(processing_set_name)

def sky_calibration(ms_file: pathlib.Path | str, backend: str = "dataset"):
    # directory = pathlib.Path.cwd()
    if isinstance(ms_file, str):
        ms_file = pathlib.Path(ms_file)

    # ms_file = directory.parent.joinpath("ohisama/data/uid___A002_X117bb05_Xac00.ms")
    ps_file = ms_file.parent.joinpath(ms_file.name + ".ps.zarr")

    ps_xdt = open_processing_set(str(ps_file))

    datatree = ps_xdt.xr_ps.query(scan_intents="OBSERVE_TARGET#OFF_SOURCE")

    coordinates = ohisama.utilities.tools.make_coordinates(coords=["antenna_name", "frequency"], datatree=datatree)

    node_mapping = graph_tools.coordinate_utils.interpolate_data_coords_onto_parallel_coords(
        parallel_coords=coordinates, input_data=datatree, ps_partition=None
    )

    graph = graph_tools.map(
        input_data=datatree,
        node_task=ohisama.calibration.skycal.solve,
        node_task_data_mapping=node_mapping,
        input_params={
            "processing_set_name": str(ps_file),
            "engine": backend
        })

    graph = graph_tools.reduce(
        graph=graph,
        reduce_node_task=ohisama.backend.engine.get_processing_backend(backend).process,
        input_params={
            "engine": backend
        },
        mode="single_node"
    )

    workflow = generate_dask_workflow(graph)

    output = dask.compute(workflow)

    return output[0]


def solve(node_structure):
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


def _field_name(data, subselect):
    field_and_source = getattr(data, "field_and_source_base_xds", None)

    if field_and_source is not None and hasattr(field_and_source, "field_name"):
        return np.asarray(field_and_source.field_name.values)[0]

    if "field_name" in subselect:
        return subselect["field_name"]

    return ""


def _frequency_polarization_array(value):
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


def _integration_for_frequency(value, index):
    values = np.asarray(value)
    if values.ndim == 0 or values.size == 1:
        return values.reshape(-1)[0].item()

    return values.reshape(-1)[index].item()


def _weighted_time_average(block: xr.Dataset) -> tuple[object, object, object, object, np.ndarray]:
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