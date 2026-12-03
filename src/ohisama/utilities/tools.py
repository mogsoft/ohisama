from typing import Any

import numpy as np
import xarray
import toolviper.utils.logger as logger
from numpy import dtype, ndarray, signedinteger
from numpy._typing import _32Bit, _64Bit

SCAN_START = 0
SCAN_STOP = 1

def find_integrations(ms):
    previous=0
    gap_index = []
    for index, value in enumerate(ms.time.data):

        if index == 0:
            previous = value
            continue

        delta = value - previous
        if delta > 0.05:
            gap_index.append(index)

        previous = value

    return gap_index

def get_block_indices(ms: xarray.Dataset) -> tuple[
    list[ndarray[tuple[int], dtype[signedinteger[_32Bit | _64Bit]]]], list[Any]]:
    gaps = find_integrations(ms)

    indices = np.arange(ms.time.data.shape[0])
    block_indices = np.split(indices, gaps)

    return block_indices, [ms.time.data[0], ms.time.data[-1]]

def _antenna_name_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
    # This may not be needed
    subselect["antenna_name"] = np.unique(select_dict["data"])[0]
    return subselect

def _frequency_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
    # This may not be needed
    subselect["frequency"] = select_dict["data"][0]
    return subselect

def _field_name_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
    # This may not be needed
    subselect["field_name"] = select_dict["data"][0]
    return subselect

def get_subselect(selection):
    _globals = globals()

    subselect = {}
    for key, value in selection["task_coords"].items():
        function_key = f"_{key}_process"
        selection_function = _globals.get(function_key)

        if selection_function is not None:
            subselect = selection_function(select_dict=value, subselect=subselect)

    return subselect


def convert_calibration_output(output):
    # Make sure output is an iterator
    if not isinstance(output, list):
        output = list(output)

    # keys = output[0].keys()

    converted = {
        "antenna_name": [],
        "field_name": [],
        "time_centroid": [],
        "polarization": [],
        "calibration_solution": [],
        "total_weight": [],
        "effective_flag": [],
        "frequency": [],
        "ms": [],
        "effective_integration": [],
        "scan_start": [],
        "scan_stop": [],
    }

    for entry in output:
        for index in np.arange(entry["polarization"].shape[0]):
            converted["antenna_name"].append(entry["antenna_name"])
            converted["field_name"].append(entry["field_name"])
            converted["frequency"].append(entry["frequency"])
            converted["ms"].append(entry["ms"])
            converted["time_centroid"].append(entry["time_centroid"])
            converted["effective_integration"].append(entry["effective_integration"])

            converted["polarization"].append(entry["polarization"][index])
            converted["calibration_solution"].append(entry["calibration_solution"][index])
            converted["total_weight"].append(entry["total_weight"][index])
            converted["effective_flag"].append(entry["effective_flag"][index])
            converted["scan_start"].append(entry["time_indices"][SCAN_START])
            converted["scan_stop"].append(entry["time_indices"][SCAN_STOP])

    return converted

