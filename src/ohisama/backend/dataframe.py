from collections.abc import Mapping
import ohisama.backend.engine as engine
import toolviper.utils.logger as logger


def _flatten_data(struct):
    if isinstance(struct, list):
        return [_graph for _sub in struct for _graph in _sub]

    logger.error(f"Unexpected type {type(struct)}. Returning data structure.")

    return struct

def process(graph, args, **kwargs):
    import polars as pl

    data = _flatten_data(graph)

    # Super simple for the moment.
    return pl.from_dicts(data)
