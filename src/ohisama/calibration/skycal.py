import ohisama
import dougu
import numpy as np
import xarray as xr

from xradio.measurement_set import open_processing_set
from typing import Any
from ohisama.table.table import SkyCalibrationTable
from ohisama.utilities import tools


def solve(node_structure):
    ps_xdt = open_processing_set(node_structure["processing_set_name"])
    node_structure["processing_set"] = ps_xdt

    # Get subset data
    ms = list(node_structure["data_selection"].keys())[0]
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
    _dims = {
        "ms": 1,
        "antenna_name": 1,
        "polarization": data.dims["polarization"],
        "frequency": 1,
        "state": 1
    }

    _coords = dict(
        time=(["ms"], ms),
        antenna=(["antenna_name"], subselect["antenna_name"]),
        frequency=(["frequency"], subselect["frequency"]),
        polarization=(["polarization"], data.polarization.values),
        scan_id=(["state"], ["start", "stop"]),
    )

    xds = xr.Dataset()

    xds["CALIBRATION_SOLUTION"] = xr.DataArray(
        calibration_solution,
        dims={
            "ms": 1,
            "antenna_name": 1,
            "polarization": data.dims["polarization"],
            "frequency": 1,
        })

    xds["TOTAL_WEIGHT"] = xr.DataArray(
        total_weight,
        dims={
            "ms": 1,
            "antenna_name": 1,
            "polarization": data.dims["polarization"],
            "frequency": 1,
        })

    #xds["EFFECTIVE_FLAG"] = xr.DataArray(effective_flag, dims=dims)

    xds.attrs["calibration_type"] = effective_integration
    xds.attrs["time_centroid"] = time_centroid

    xds = xds.assign_coords(_coords)
    # =====
    output = {
        **subselect,
        # I think this should be fine. We are doing a time average and if the field name is changing during that we
        # have bigger problems.
        "field_name": data.field_and_source_base_xds.field_name.values[0],
        "polarization": data.polarization.values,
        "dims": data.dims,
        "ms": ms,
        "calibration_solution": np.squeeze(calibration_solution),
        "total_weight": np.squeeze(total_weight),
        "time_centroid": time_centroid,
        "effective_integration": effective_integration,
        "effective_flag": effective_flag,
        "time_indices": time_indices
    }

    return output


def write_calibration_table(solutions: list[list[dict]]):
    _solutions = tools.convert_calibration_output(solutions[0])

    table = ohisama.table.table.SkyCalibrationTable.empty_like()


def _weighted_time_average(block: xarray.DataArray) -> tuple[Any, Any, Any, Any, list[bool]]:
    n_time, n_polarization = block.SPECTRUM.data.shape

    time_centroid = block.time.data.mean(axis=0)

    effective_integration = np.squeeze(block.EFFECTIVE_INTEGRATION_TIME.data.sum(axis=0).compute())

    valid_data = np.logical_not(block.FLAG.data) * block.SPECTRUM.data
    weight = np.tile(block.EFFECTIVE_INTEGRATION_TIME.data[..., np.newaxis], [1, n_polarization])

    weighted_sum = (valid_data * weight).sum(axis=0).compute()
    weight_total = (np.logical_not(block.FLAG.data) * weight).sum(axis=0).compute()

    effective_flag = [True if _total == 0 else False for _total in weight_total]

    return (weighted_sum / weight_total), time_centroid, effective_integration, weight_total, effective_flag
