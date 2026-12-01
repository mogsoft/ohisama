from typing import Any

import numpy as np
import xarray
import toolviper.utils.logger as logger
from numpy import dtype, ndarray, signedinteger
from numpy._typing import _32Bit, _64Bit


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
    subselect["antenna_name"] = np.unique(select_dict["data"])
    return subselect

def _frequency_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
    # This may not be needed
    subselect["frequency"] = select_dict["data"][0]
    return subselect

def select_data(selection):
    _globals = globals()
    ms = list(selection["data_selection"].keys())[0]
    data = selection["processing_set"][ms]

    subselect = {}
    for key, value in selection["task_coords"].items():
        function_key = f"_{key}_process"
        selection_function = _globals.get(function_key)

        if selection_function is not None:
            subselect = selection_function(select_dict=value, subselect=subselect)

    subdata = data.sel(subselect)

    return subdata


def convert_calibration_output(output):
    solution = {
        "ms": [],
        "weight": [],
        "time_centroid": [],
        "effective_integration": []
    }

    for entry in output:
        solution["ms"].append(entry["ms"])
        solution["weight"].append(entry["weight"])
        solution["time_centroid"].append(entry["time_centroid"])
        solution["effective_integration"].append(entry["effective_integration"])

    return solution

