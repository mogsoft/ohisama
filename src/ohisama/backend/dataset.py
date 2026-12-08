import xarray as xr
import numpy as np

def process(struct):

    default_dims = {
        "ms": 1,
        "antenna_name": 1,
        "frequency": 1,
    }
    # =====

    xds = xr.Dataset()

    _dims = {
        **default_dims,
        "polarization": struct["data"].dims["polarization"],
        "state": 2
    }

    _coords = dict(
        ms=(["ms"], [struct["ms"]]),
        antenna=(["antenna_name"], [struct["antenna_name"]]),
        frequency=(["frequency"], struct["frequency"]),
        polarization=(["polarization"], struct["data"].polarization.values),
        state_id=(["state"], ["start", "stop"]),
    )

    xds["CALIBRATION_SOLUTION"] = xr.DataArray(
        np.tile(struct["calibration_solution"], [1, 1, 1, 1]),
        dims={
            **default_dims,
            "polarization": struct["data"].dims["polarization"],
        })

    xds["TOTAL_WEIGHT"] = xr.DataArray(
        np.tile(struct["total_weight"], [1, 1, 1, 1]),
        dims={
            **default_dims,
            "polarization": struct["data"].dims["polarization"],
        })

    xds["EFFECTIVE_FLAG"] = xr.DataArray(
        np.tile(struct["effective_flag"], [1, 1, 1, 1]),
        dims={
            **default_dims,
            "state": 2
        })

    # xds.attrs["calibration_type"] = effective_integration
    # xds.attrs["time_centroid"] = time_centroid

    xds = xds.assign_coords(_coords)

    return xds
    # =====