import importlib
import pathlib

import toolviper.utils.logger as logger

def get_processing_backend(backend_name):
    try:
        processing_module = importlib.import_module(f"ohisama.backend.{backend_name}")
        return processing_module

    except ImportError:
        logger.error(f"Unable to import backend {backend_name}. "
                     f"The available backends are:\n")

        for backend in pathlib.Path(__file__).resolve().parent.iterdir():
            if not str(backend.name).startswith("__"):
                logger.info(f"\t{backend.stem}")