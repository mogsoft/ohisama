from typing import Any

import dougu
import numpy as np
import xarray as xr
from xradio.measurement_set import open_processing_set

from ohisama.utilities import tools


def solve(node_structure):
    ps_xdt = open_processing_set(node_structure["processing_set_name"])
    node_structure["processing_set"] = ps_xdt

    # Get subset data
    ms = list(node_structure["data_selection"].keys())[0]
    frequency = node_structure["task_coords"]["frequency"]["data"]
    subselect = tools.get_subselect(node_structure)
    data = ps_xdt[ms].sel(subselect)

    # Get scan time indices
    block_indices, time_indices = tools.get_block_indices(data)

    block = data.isel(time=block_indices[0][:-1])
    (calibration_solution,
     time_centroid,
     effective_integration,
     total_weight,
     effective_flag) = _weighted_time_average(block=block)

    results = {
        "field_name": data.field_and_source_base_xds.field_name.values[0],
        "ms": ms,
        "time_centroid": time_centroid,
        "effective_integration": effective_integration,
        "start_time": time_indices[0],
        "stop_time": time_indices[-1],
    }
    # if we are writing a dataset to zarr we need more information to opass to the processing
    # function. Subselect seems like an acceptable place to add it.
    if node_structure.get("engine") == "dataset":
        subselect["data"] = data
        subselect["total_weight"] = total_weight
        subselect["calibration_solution"] = calibration_solution
        subselect["effective_flag"] = effective_flag
        output = {
            **results,
            **subselect,
            "polarization": data.polarization.values,
            "frequency": frequency,
            "calibration_solution": np.squeeze(calibration_solution),
            "total_weight": np.squeeze(total_weight),
            "effective_flag": effective_flag,
        }

    # Either process as a dataset or choose a different backend. The 'other' backends will be flattened
    else:
        # TODO: Make sure the entries all have a default value
        output = [ {
            **subselect,
            # I think this should be fine. We are doing a time average and if the field name is changing during that we
            # have bigger problems.
            **results,
            "polarization": data.polarization.values[i],
            "frequency": frequency[j],
            "calibration_solution": np.squeeze(calibration_solution[i]),
            "total_weight": np.squeeze(total_weight[i]),
            "effective_flag": effective_flag[i],
        } for i in np.arange(data.polarization.values.shape[0]) for j in np.arange(frequency.shape[0])]

    node_structure["map_output"] = output
    return node_structure


def write_calibration_table(graph, parameters):
    # This will allow us to export the total calibration solutions to a dataframe; currently this is done with polars
    # This needs to be moved to a gather functions however to be useful.
    final = []

    if parameters["engine"] is not None:
        import ohisama.backend as backend
        _backend = backend.engine.get_processing_backend(parameters["engine"])

        if _backend is not None:
            for node in graph:
                final.append(_backend.process(node["map_output"]))

    return final
    # _solutions = solutions[0]
    # total_solution = []
    #
    # for solution in _solutions:
    #     total_solution.append(solution)
    #
    # return total_solution


def _weighted_time_average(block: xr.DataArray) -> tuple[Any, Any, Any, Any, list[bool]]:
    n_time, n_polarization = block.SPECTRUM.data.shape

    time_centroid = block.time.data.mean(axis=0)

    effective_integration = np.squeeze(block.EFFECTIVE_INTEGRATION_TIME.data.sum(axis=0).compute())

    valid_data = np.logical_not(block.FLAG.data) * block.SPECTRUM.data
    weight = np.tile(block.EFFECTIVE_INTEGRATION_TIME.data[..., np.newaxis], [1, n_polarization])

    weighted_sum = (valid_data * weight).sum(axis=0).compute()
    weight_total = (np.logical_not(block.FLAG.data) * weight).sum(axis=0).compute()

    effective_flag = [True if _total == 0 else False for _total in weight_total]

    return (weighted_sum / weight_total), time_centroid, effective_integration, weight_total, effective_flag
