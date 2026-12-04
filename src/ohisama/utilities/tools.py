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


def convert_calibration_output(output, table=False):
    import itertools

    # Make sure output is an iterator
    if not isinstance(output, list):
        output = list(output)

    output = list(itertools.chain.from_iterable(output))

    if table:
        import polars as pl
        return pl.DataFrame(output)

    return output

