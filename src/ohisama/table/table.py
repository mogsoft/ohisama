import numpy as np
import xarray as xr

import toolviper.utils.logger as logger

from abc import ABC
from abc import abstractmethod

from typing import Union

class BaseCalibrationTable(ABC):

    # Base calibration table abstract class
    @abstractmethod
    def generate(self, coords: dict)->xr.Dataset | None:
        pass

class CalibrationFactory(ABC):
    # Base factory class for table factory
    @abstractmethod
    def create_table(self, factory: None | str):
        pass

class SkyCalibrationTable(BaseCalibrationTable):

    def create(solutions: dict):
        dims = {
            "ms": len(solutions["solution"]["ms"]),

        }

    # This is intended to be an implementation of the sky calibration table. It is
    # currently very rough.
    def generate(self, coords: dict)-> xr.Dataset:
        shape = tuple(value.shape[0] for value in coords.values())

        dims = {}
        for key, value in coords.items():
            dims[key] = value.shape[0]

        parameter = np.random.uniform(-np.pi, np.pi, shape)
        amplitude = np.random.normal(1.0, 0.1, shape)
        parameter = np.vectorize(complex)(
            np.cos(parameter),
            np.sin(parameter)
        )

        xds = xr.Dataset()

        xds["PARAMETER"] = xr.DataArray(amplitude * parameter, dims=dims)
        xds = xds.assign_coords(coords)

        return xds


    @staticmethod
    def empty_like(dataset: xr.Dataset)->xr.Dataset:
        antenna = dataset.antenna_xds.antenna_name.values
        polarizations = np.unique([p for value in dataset.polarization.values for p in list(value)])

        dims = dict(
            time=dataset.sizes["time"],
            antenna=antenna.shape[0],
            frequency=dataset.sizes["frequency"],
            polarization=polarizations.shape[0],
            parameter=None
        )

        coords = dict(
            time=(["time"], dataset.time.values),
            antenna=(["antenna"], antenna),
            frequency=(["frequency"], dataset.frequency.values),
            polarization=(["polarization"], polarizations),
            scan_id=(["scan_id"], dataset.scan_number.values),
            gain=(["gain"], np.empty(1))
        )

        weight = np.empty(list(dims.values()))

        xds = xr.Dataset()

        xds["WEIGHT"] = xr.DataArray(weight, dims=dims)
        xds["TIME_CENTROID"] = xr.DataArray(weight, dims=dims)
        xds["EFFECTIVE_INTEGRATION"] = xr.DataArray(weight, dims=dims)

        xds.attrs["effective_integration"] = "sky"
        xds = xds.assign_coords(coords)

        return xds


class CalibrationTable(CalibrationFactory):

    def __init__(self):
        self.factory_list = {
            "gain": SkyCalibrationTable,
        }

    def create_table(self, factory: Union[None, str])->Union[BaseCalibrationTable, None]:
        try:
            return self.factory_list[factory]()

        except KeyError:
            logger.error(f"Factory method, {factory} not implemented.")
            return None
