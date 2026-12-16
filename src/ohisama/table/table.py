from abc import ABC, abstractmethod

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr


def _get_unique_coordinates(
    datatree: xr.DataTree, coordinate: str
) -> list | None:

    try:
        coordinate_values = list(
            dict.fromkeys(
                p
                for tree in datatree.children.values()
                for p in tree.coords[coordinate].values.tolist()
                if p is not None and p != ""
            )
        )

        return coordinate_values
    except KeyError:
        logger.error(f"coordinate key not found in tree, {coordinate}")
        return None

class BaseCalibrationTable(ABC):
    # Base calibration table abstract class
    @abstractmethod
    def generate(self, coords: dict) -> xr.Dataset | None:
        pass


class CalibrationFactory(ABC):
    # Base factory class for table factory
    @abstractmethod
    def create_table(self, factory: None | str):
        pass


class SkyCalibrationTable(BaseCalibrationTable):
    @staticmethod
    def empty_like(dataset: xr.Dataset) -> xr.Dataset:
        antenna = dataset.antenna_xds.antenna_name.values
        polarizations = np.unique(
            [p for value in dataset.polarization.values for p in list(value)]
        )

        dims = dict(
            time=dataset.sizes["time"],
            antenna=antenna.shape[0],
            frequency=dataset.sizes["frequency"],
            polarization=polarizations.shape[0],
            parameter=None,
        )

        coords = dict(
            time=(["time"], dataset.time.values),
            antenna=(["antenna"], antenna),
            frequency=(["frequency"], dataset.frequency.values),
            polarization=(["polarization"], polarizations),
            scan_id=(["scan_id"], dataset.scan_number.values),
            gain=(["gain"], np.empty(1)),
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

    def create_table(
        self, factory: None | str
    ) -> BaseCalibrationTable | None:
        try:
            return self.factory_list[factory]()

        except KeyError:
            logger.error(f"Factory method, {factory} not implemented.")
            return None
