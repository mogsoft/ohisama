from typing import Any

import ohisama
import xarray
import dougu
import numpy as np
from ohisama.table.table import SkyCalibrationTable

from ohisama.utilities import tools
from xradio.measurement_set import open_processing_set

import toolviper.utils.logger as logger

def solve(node_structure):
    ps_xdt = open_processing_set(node_structure["processing_set_name"])
    node_structure["processing_set"] = ps_xdt

    # Get subset data
    data = tools.select_data(node_structure)

    # Get scan time indices
    block_indices, time_indices = tools.get_block_indices(data)

    # solutions = []
    # time_centroids = []
    # effective_integrations = []

    # for integration in block_indices:
    # block = data.isel(time=integration[:-1])
    block = data.isel(time=block_indices[0][:-1])
    (calibration_solution,
     time_centroid,
     effective_integration,
     total_weight,
     effective_flag) = _weighted_time_average(block=block)
    # solutions.append(solution)
    # time_centroids.append(time_centroid)
    # effective_integrations.append(effective_integration)
    ms = list(node_structure["data_selection"].keys())[0]

    return {
        "ms": ms,
        "calibration_solution": calibration_solution,
        "total_weight": total_weight,
        "time_centroid": time_centroid,
        "effective_integration": effective_integration,
        "effective_flag": effective_flag,
        "time_indices": time_indices
    }

def write_calibration_table(solutions: list[list[dict]]):
    _solutions = tools.convert_calibration_output(solutions[0])

    table = ohisama.table.table.SkyCalibrationTable.empty_like()



def _weighted_time_average(block: xarray.Dataset) -> tuple[Any, Any, Any, Any, list[bool]]:
    n_time, n_baseline, n_polarization = block.SPECTRUM.data.shape

    #time_centroid = block.time.mean(axis=0).compute()
    time_centroid = block.time.data.mean(axis=0)

    #effective_integration = block.EFFECTIVE_INTEGRATION_TIME.data.sum(axis=0).compute()
    effective_integration = block.EFFECTIVE_INTEGRATION_TIME.data.sum(axis=0)

    valid_data = np.logical_not(block.FLAG.data) * block.SPECTRUM.data
    valid_data = np.logical_not(block.FLAG.data) * block.SPECTRUM.data
    weight = np.tile(block.EFFECTIVE_INTEGRATION_TIME.data[..., np.newaxis], [1, 1, n_polarization])

    weighted_sum = (valid_data * weight).sum(axis=0).compute()
    weight_total = (np.logical_not(block.FLAG.data) * weight).sum(axis=0).compute()

    effective_flag = [True if _total == 0 else False for _total in weight_total[0]]


    return (weighted_sum / weight_total), time_centroid, effective_integration.compute(), weight_total, effective_flag