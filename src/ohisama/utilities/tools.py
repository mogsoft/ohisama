"""Helpers for calibration time blocks, selections, coordinates, and output."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import timedelta
from math import ceil
from typing import TYPE_CHECKING, Any

import numpy as np
import toolviper.utils.logger as logger

if TYPE_CHECKING:
    import polars as pl


SCAN_START: int = 0
SCAN_STOP: int = 1

def _check_results(caltable):
    import toolviper.utils.console as console
    color = console.Colorize()

    for entry in caltable.children.keys():
        for ant in caltable[entry].children.keys():
            for freq in caltable[entry][ant].children.keys():
                print(f"{entry}::{ant}::{freq}::{color.blue(caltable[entry][ant][freq].field_name.values[0])}: {color.orange(np.squeeze(caltable[entry][ant][freq].CALIBRATION_SOLUTION.values))}")

def find_integrations(ms: Any) -> list[int]:
    """Return indices after consecutive time gaps strictly greater than 50 ms.

    Numeric times are treated as seconds; datetime and timedelta coordinates
    are compared in time units. Fewer than two samples yield no indices.

    Args:
        ms: Dataset-like object with a ``time`` coordinate.

    Returns:
        Indices of the samples immediately following qualifying time gaps.
    """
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


def get_block_indices(ms: Any) -> tuple[list[slice], list[Any]]:
    """Return contiguous time slices split at gaps and the first/last times.

    An empty time coordinate yields no slices and two None bounds. Bounds
    preserve the values and types from the NumPy time array.

    Args:
        ms: Dataset-like object with a ``time`` coordinate.

    Returns:
        A pair containing the time-block slices and first/last time bounds.
    """
    times = np.asarray(ms.time.data)
    if not times.size:
        return [], [None, None]

    gaps = find_integrations(ms)
    boundaries = [0, *gaps, times.size]
    blocks = [slice(start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])]
    time_bounds = [times[0], times[-1]] if times.size else [None, None]
    return blocks, time_bounds


def _antenna_name_process(select_dict: dict[str, Any], subselect: dict[str, Any]) -> dict[str, Any]:
    """Set the antenna selection to the first sorted unique data value in place.

    Args:
        select_dict: Selection entry whose ``data`` contains antenna values.
        subselect: Selection mapping to update.

    Returns:
        The updated ``subselect`` mapping.
    """
    subselect["antenna_name"] = np.unique(select_dict["data"])[0]
    return subselect


def _frequency_process(select_dict: dict[str, Any], subselect: dict[str, Any]) -> dict[str, Any]:
    """Set the frequency selection to the supplied data in place.

    Args:
        select_dict: Selection entry whose ``data`` contains frequency values.
        subselect: Selection mapping to update.

    Returns:
        The updated ``subselect`` mapping.
    """
    subselect["frequency"] = select_dict["data"]
    return subselect


def _field_name_process(select_dict: dict[str, Any], subselect: dict[str, Any]) -> dict[str, Any]:
    """Set the field selection to the first data value in place.

    Args:
        select_dict: Selection entry whose ``data`` contains field names.
        subselect: Selection mapping to update.

    Returns:
        The updated ``subselect`` mapping.
    """
    subselect["field_name"] = select_dict["data"][0]
    return subselect


def get_subselect(selection: dict[str, Any]) -> dict[str, Any]:
    """Build a dataset selection from recognized task coordinate entries.

    Entries without a matching coordinate processor are ignored.

    Args:
        selection: Node selection containing a ``task_coords`` mapping.

    Returns:
        A mapping of supported coordinate names to selected values.
    """
    subselect: dict[str, Any] = {}
    for key, value in selection["task_coords"].items():
        selection_function = globals().get(f"_{key}_process")
        if selection_function is not None:
            subselect = selection_function(select_dict=value, subselect=subselect)
    return subselect


def convert_calibration_output(
    output: Iterable[Iterable[Any]], table: bool = False
) -> list[Any] | pl.DataFrame:
    """Flatten one level of output batches, optionally creating a Polars DataFrame.

    Args:
        output: Iterable of batches whose values are calibration result records.
        table: Whether to return the records as a Polars dataframe.

    Returns:
        The flattened records, or a dataframe when ``table`` is true.
    """
    import itertools

    if not isinstance(output, list):
        output = list(output)

    output = list(itertools.chain.from_iterable(output))

    if table:
        import polars as pl

        return pl.DataFrame(output)

    return output


def make_coordinates(
    coords: Collection[str], datatree: Any, frequency_batch_size: int = 1
) -> dict[str, Any]:
    """Create parallel coordinates from a processing set's combined datasets.

    ``coords`` should be re-iterable. Supported names are antenna_name,
    field_name, polarization, and frequency; unknown names are logged and
    retain a None value. Frequency chunks use the ceiling of the channel
    count divided by the positive integer batch size, with at least one chunk.
    Other coordinates use one chunk per coordinate value.

    Args:
        coords: Re-iterable collection of coordinate names to generate.
        datatree: Processing set tree providing combined coordinate datasets.
        frequency_batch_size: Positive number of frequency channels per chunk.

    Returns:
        A mapping from requested coordinate names to parallel coordinate data.

    Raises:
        TypeError: If frequency_batch_size is not an integer.
        ValueError: If frequency_batch_size is a bool or less than one.
    """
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
            xds = datatree.xr_ps.get_combined_field_and_source_xds_ephemeris()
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