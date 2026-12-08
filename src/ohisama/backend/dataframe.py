import toolviper.utils.logger as logger


def process(struct):
    logger.debug(f"Processing dataframe backend")

    if isinstance(struct, list):
        import polars as pl
        return pl.from_dicts(struct)

    logger.error(f"Unexpected type {type(struct)}. Returning data structure.")
    return struct