import numpy as np
import xarray as xr

import toolviper.utils.logger as logger

import pathlib

def _frequency_polarization_shape(value, n_frequency, n_polarization):
    array = np.asarray(value)
    target_shape = (n_frequency, n_polarization)
    if array.size == n_frequency * n_polarization:
        array = array.reshape(target_shape)
    else:
        array = np.broadcast_to(array, target_shape)

    return array.reshape((1, 1, n_frequency, n_polarization))


def _create_dataset(struct):
    frequencies = np.asarray(struct["frequency"]).reshape(-1)
    polarizations = np.asarray(struct["polarization"]).reshape(-1)
    n_frequency = frequencies.size
    n_polarization = polarizations.size

    coords = {
        "ms": (["ms"], [struct["ms"]]),
        "antenna": (["antenna_name"], [struct["antenna_name"]]),
        "frequency": (["frequency"], frequencies),
        "polarization": (["polarization"], polarizations),
        "state_id": (["state"], ["start", "stop"]),
    }
    dims = ("ms", "antenna_name", "frequency", "polarization")
    data_vars = {
        "CALIBRATION_SOLUTION": (
            dims,
            _frequency_polarization_shape(
                struct["calibration_solution"], n_frequency, n_polarization
            ),
        ),
        "TOTAL_WEIGHT": (
            dims,
            _frequency_polarization_shape(struct["total_weight"], n_frequency, n_polarization),
        ),
        "EFFECTIVE_FLAG": (
            dims,
            _frequency_polarization_shape(struct["effective_flag"], n_frequency, n_polarization),
        ),
    }
    return xr.Dataset(data_vars=data_vars, coords=coords)

def process(graph, args, **kwargs):
    final = []

    # processing_backend = backend.engine.get_processing_backend(parameters["engine"])
    # if processing_backend is None:
    #     return final

    for node in graph:
        map_output = node["map_output"]
        output_structures = map_output if isinstance(map_output, list) else [map_output]
        for output_structure in output_structures:
            dataset = _create_dataset(output_structure)
            final.append(dataset)
            if callable(getattr(dataset, "to_zarr", None)):
                _write_output_zarr_file(
                    dataset=dataset,
                    parameters=output_structure,
                    base_name=node["processing_set_name"],
                )

    return final


def _write_output_zarr_file(dataset, parameters, base_name):
    ms = parameters["ms"]
    antenna = parameters["antenna_name"]
    frequencies = np.asarray(parameters["frequency"]).reshape(-1)
    frequency_path = "-".join(str(value).replace(".", "p").replace("/", "_") for value in frequencies)

    base_path = pathlib.Path(base_name).parent.absolute()
    output_name = pathlib.Path(base_name).stem + ".skycal.zarr"
    file_name = (
        base_path.joinpath(output_name)
        .joinpath(str(ms))
        .joinpath(str(antenna))
        .joinpath(frequency_path)
    )

    logger.info(f"Writing output to {file_name}")

    if not file_name.exists():
        dataset.to_zarr(file_name)