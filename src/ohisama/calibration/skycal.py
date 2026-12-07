from typing import Any

import dougu
import numpy as np
import xarray as xr
from xradio.measurement_set import open_processing_set

import ohisama
from ohisama.table.table import SkyCalibrationTable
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

    # =====
    # _dims = {
    #     "ms": 1,
    #     "antenna_name": 1,
    #     "polarization": data.dims["polarization"],
    #     "frequency": 1,
    #     "state": 1
    # }
    #
    # _coords = dict(
    #     ms=(["ms"], [ms]),
    #     antenna=(["antenna_name"], [subselect["antenna_name"]]),
    #     frequency=(["frequency"], [subselect["frequency"]]),
    #     polarization=(["polarization"], data.polarization.values),
    #     state_id=(["state"], ["start", "stop"]),
    # )
    #
    # xds = xr.Dataset()
    #
    # xds["CALIBRATION_SOLUTION"] = xr.DataArray(
    #     np.tile(calibration_solution, [1, 1, 1, 1]),
    #     dims={
    #         "ms": 1,
    #         "antenna_name": 1,
    #         "frequency": 1,
    #         "polarization": data.dims["polarization"],
    #     })
    #
    # xds["TOTAL_WEIGHT"] = xr.DataArray(
    #     np.tile(total_weight, [1, 1, 1, 1]),
    #     dims={
    #         "ms": 1,
    #         "antenna_name": 1,
    #         "frequency": 1,
    #         "polarization": data.dims["polarization"],
    #     })
    #
    # xds["EFFECTIVE_FLAG"] = xr.DataArray(
    #     np.tile(effective_flag, [1, 1, 1, 1]),
    #     dims={
    #         "ms": 1,
    #         "antenna_name": 1,
    #         "frequency": 1,
    #         "state": 2
    #     })
    #
    # # xds.attrs["calibration_type"] = effective_integration
    # # xds.attrs["time_centroid"] = time_centroid
    #
    # xds = xds.assign_coords(_coords)

    #return xds
    # =====
    # TODO: Make sure the entries all have a default value
    output = [ {
        **subselect,
        # I think this should be fine. We are doing a time average and if the field name is changing during that we
        # have bigger problems.
        "field_name": data.field_and_source_base_xds.field_name.values[0],
        "polarization": data.polarization.values[i],
        #"dims": data.dims,
        "ms": ms,
        "frequency": frequency[j],
        "calibration_solution": np.squeeze(calibration_solution[i]),
        "total_weight": np.squeeze(total_weight[i]),
        "time_centroid": time_centroid,
        "effective_integration": effective_integration,
        "effective_flag": effective_flag[i],
        "start_time": time_indices[0],
        "stop_time": time_indices[-1],
    } for i in np.arange(data.polarization.values.shape[0]) for j in np.arange(frequency.shape[0])]

    # This will allow us to export the total calibration solutions to a dataframe; currently this is done with polars
    # This needs to be moved to a gather functions however to be useful.
    if node_structure["engine"] is not None:
        import ohisama.backend as backend
        backend = backend.engine.get_processing_backend(node_structure["engine"])

        if backend is not None:
            return backend.process(output)

    return output


def write_calibration_table(solutions: list[list[dict]]):
    _solutions = tools.convert_calibration_output(solutions[0])

    table = ohisama.table.table.SkyCalibrationTable.empty_like()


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
