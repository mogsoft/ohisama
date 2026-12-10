# ohisama
Prototyping SD Sky Calibration with RADPS

## Opt-in optimized modules

The original modules remain unchanged. The `junie_` copies provide an opt-in
path for calibration workflows that need vectorized time-gap detection,
frequency batching, reduced Dask computation, and lower task serialization
overhead:

```python
from ohisama.calibration import skycal
from ohisama.utilities import tools

coordinates = tools.make_coordinates(
    coords=["antenna_name", "frequency"],
    datatree=datatree,
    frequency_batch_size=8,
)
# Use junie_skycal.solve as the map task and
# junie_skycal.write_calibration_table as the reducer.
# Select "junie_dataframe" or "junie_dataset" as the processing backend.
```

The solver processes every contiguous time block and all frequencies in each
frequency chunk. Flagged or non-finite samples are excluded from weighted
averaging; results with no positive valid weight are `NaN` and flagged. Its
processing-set cache holds at most two opened sets per worker; call
`junie_skycal._open_processing_set.cache_clear()` after replacing a set at the
same path. The dataset backend's shaped arrays are views where possible and
can therefore share storage with their input arrays. Dataset output paths
include the time-block index to avoid overwriting separate blocks; dataframe
results are not written as Zarr.
