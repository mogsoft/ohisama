"""Reduce calibration workflow results to Polars dataframes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import toolviper.utils.logger as logger

if TYPE_CHECKING:
    import polars as pl


def _flatten_data(struct: Any) -> Any:
    """Flatten one level of nested result lists.

    Args:
        struct: A list of result batches or an unexpected value to pass through.

    Returns:
        A flattened list when ``struct`` is a list; otherwise, ``struct`` itself.
    """
    if isinstance(struct, list):
        return [_graph for _sub in struct for _graph in _sub]

    logger.error(f"Unexpected type {type(struct)}. Returning data structure.")

    return struct


def process(graph: Any, args: Any, **kwargs: Any) -> pl.DataFrame:
    """Convert reduced graph results to a Polars dataframe.

    Args:
        graph: Graph reduction output containing calibration result records.
        args: Unused positional processor arguments, retained for backend API compatibility.
        **kwargs: Unused keyword processor arguments, retained for backend API compatibility.

    Returns:
        A dataframe built from the flattened records.
    """
    import polars as pl

    data = _flatten_data(graph)

    # Super simple for the moment.
    df = pl.from_dicts(data)

    if kwargs["save"]:
        df.write_parquet(kwargs["save"])

    return df
