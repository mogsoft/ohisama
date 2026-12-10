from datetime import timedelta
from math import ceil
from typing import Any

import numpy as np
import toolviper.utils.logger as logger


SCAN_START = 0
SCAN_STOP = 1


def find_integrations(ms):
    times = np.asarray(ms.time.data)
    if times.size < 2:
        return []

    differences = np.diff(times)
    threshold = np.timedelta64(50, "ms") if times.dtype.kind in {"M", "m"} else 0.05
    try:
        gaps = np.flatnonzero(differences > threshold)

    except TypeError:
        gaps = np.flatnonzero(differences > timedelta(milliseconds=50))

    return (gaps + 1).tolist()


def get_block_indices(ms) -> tuple[list[slice], list[Any]]:
    times = np.asarray(ms.time.data)
    if not times.size:
        return [], [None, None]

    gaps = find_integrations(ms)
    boundaries = [0, *gaps, times.size]
    blocks = [slice(start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])]
    time_bounds = [times[0], times[-1]] if times.size else [None, None]
    return blocks, time_bounds


def _antenna_name_process(select_dict: dict[str, list[str]], subselect: dict) -> dict:
    subselect["antenna_name"] = np.unique(select_dict["data"])[0]
    return subselect


def _frequency_process(select_dict: dict[str, list[str]], subselect: dict) -> dict:
    subselect["frequency"] = select_dict["data"]
    return subselect


def _field_name_process(select_dict: dict[str, list[str]], subselect: dict) -> dict:
    subselect["field_name"] = select_dict["data"][0]
    return subselect


def get_subselect(selection):
    subselect = {}
    for key, value in selection["task_coords"].items():
        selection_function = globals().get(f"_{key}_process")
        if selection_function is not None:
            subselect = selection_function(select_dict=value, subselect=subselect)
    return subselect


def convert_calibration_output(output, table=False):
    import itertools

    if not isinstance(output, list):
        output = list(output)

    output = list(itertools.chain.from_iterable(output))

    if table:
        import polars as pl

        return pl.DataFrame(output)

    return output


def make_coordinates(coords, datatree, frequency_batch_size: int = 1) -> dict[Any, Any]:
    if not isinstance(frequency_batch_size, int):
        raise TypeError("frequency_batch_size must be a positive integer")
    if isinstance(frequency_batch_size, bool) or frequency_batch_size < 1:
        raise ValueError("frequency_batch_size must be a positive integer")

    import graphviper.graph_tools as graph_tools

    coordinates = dict.fromkeys(coords)
    for coord in coords:
        if coord == "antenna_name":
            logger.info("Making antenna coordinate ...")
            xds = datatree.xr_ps.get_combined_antenna_xds()
            coordinates[coord] = graph_tools.coordinate_utils.make_parallel_coord(
                coord=xds.antenna_name, n_chunks=xds.antenna_name.shape[0]
            )
        elif coord == "field_name":
            logger.info("Making field coordinate ...")
            xds = datatree.xr_ps.get_combined_field_and_source_xds()
            coordinates[coord] = graph_tools.coordinate_utils.make_parallel_coord(
                coord=xds.field_name, n_chunks=xds.field_name.shape[0]
            )
        elif coord == "polarization":
            logger.info("Making polarization coordinate ...")
            xds = datatree.xr_ps.get_combined_field_and_source_xds()
            coordinates[coord] = graph_tools.coordinate_utils.make_parallel_coord(
                coord=xds.polarization, n_chunks=xds.polarization.values.shape[0]
            )
        elif coord == "frequency":
            logger.info("Making frequency coordinate ...")
            xds = datatree.xr_ps.get_combined_antenna_xds()
            frequency_count = xds.frequency.values.shape[0]
            coordinates[coord] = graph_tools.coordinate_utils.make_parallel_coord(
                coord=xds.frequency,
                n_chunks=max(1, ceil(frequency_count / frequency_batch_size)),
            )
        else:
            logger.error(f"Coordinate {coord} not found in dataset.")

    return coordinates