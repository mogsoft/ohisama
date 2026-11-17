from typing import Any

import numpy as np
import xarray

def find_integrations(ms):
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

def get_block_indices(ms: xarray.Dataset) -> list[np.ndarray]:
    gaps = find_integrations(ms)

    indices = np.arange(ms.time.data.shape[0])
    block_indices = np.split(indices, gaps)

    return block_indices

def _antenna_name_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
    # This is actually just the number of antenna since single dish doesn't have baselines
    n_baseline = np.unique(select_dict["data"]).shape[0]
    subselect["baseline_id"] = np.arange(n_baseline)
    return subselect

def _frequency_process(select_dict: dict[str, list[str]], subselect: dict) -> dict[Any, Any]:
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

