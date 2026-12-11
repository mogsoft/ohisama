![Alt text](graphics/ohisama_banner.jpeg "Ohisama (お日様)")

`ohisama` is a prototype for off-source, single-dish radio-astronomy sky
calibration. It opens an xradio processing set, partitions work by antenna and
frequency, averages calibration spectra over contiguous time blocks, and
reduces the results to either xarray datasets or a Polars DataFrame.

This guide covers the `calibration`, `backend`, and `utilities` packages. It
does not document the separate `ohisama.table` package.

## Workflow at a glance

The main entry point is `ohisama.calibration.skycal.sky_calibration`:

1. Open a processing set using xradio.
2. Select data with scan intent `OBSERVE_TARGET#OFF_SOURCE`.
3. Build parallel coordinates for antenna and frequency work and map the
   calibration solver across them.
4. Split each selection into contiguous time blocks. A gap strictly greater
   than 50 ms starts a new block.
5. Average `SPECTRUM` over time using `EFFECTIVE_INTEGRATION_TIME` as the
   weight, then reduce the graph using the selected output backend.

The workflow is designed for processing sets whose measurement-set datasets
provide `SPECTRUM`, `FLAG`, and `EFFECTIVE_INTEGRATION_TIME`, with `time`,
`antenna_name`, `frequency`, and `polarization` coordinates. Field-name
metadata is used when available. The implementation uses xradio, GraphViper,
and Dask to open and execute the workflow.

## Requirements and installation

- Python `>=3.13,<3.15`.
- The base dependencies declared in `pyproject.toml` are `xarray`, `toolviper`,
  `graphviper`, and `polars`.
- Importing `ohisama` loads its calibration package, which imports `dask` and
  `xradio.measurement_set`. These are not declared as direct project
  dependencies in the current `pyproject.toml`; install them using the
  instructions for the environment and xradio distribution you use.

Install the project in editable mode:

```bash
python -m pip install -e .
```

The project also declares optional dependency groups. Install an extra only
when its dependencies are needed:

```bash
python -m pip install -e ".[zarr]"
python -m pip install -e ".[asdm]"
python -m pip install -e ".[interactive]"
```

The `zarr` extra includes packages for Zarr output and related I/O; `asdm`
includes ASDM-related packages; and `interactive` includes notebook and
plotting tools. The dataset backend writes Zarr output as part of processing,
so Zarr support must be installed when using that backend. These extras do not
replace the separately required xradio and Dask runtime integrations noted
above.

## Run a calibration

Pass the path to an xradio processing set. The default backend is `dataset`;
`dataframe` selects the Polars backend.

```python
from ohisama.calibration.skycal import sky_calibration

results = sky_calibration(
    "/data/observation.ps.zarr",
    backend="dataset",
)
```

The call opens the processing set, selects off-source scans, runs the
distributed graph workflow, and returns the computed reducer result. With the
`dataset` backend this is a list of xarray datasets. The `dataframe` backend
returns a Polars DataFrame:

```python
results = sky_calibration("/data/observation.ps.zarr", backend="dataframe")
print(results.head())
```

Valid backend names are `dataset` and `dataframe`. Backend modules are loaded
by `ohisama.backend.engine.get_processing_backend(name)`; unknown names are
logged and return `None`, so pass a valid name to the workflow.

## Calibration and result details

The solver reduces each antenna/frequency selection independently. A time gap
starts a new block only when the interval is greater than 50 ms (numeric time
coordinates are treated as seconds; datetime-like coordinates are compared in
their time units). For every frequency and polarization, samples are
considered valid when they are unflagged, the spectrum and integration are
finite, and integration is positive. Valid integration values contribute to
the total weight; a zero total weight produces a `NaN` solution and a true
effective flag. The time centroid is the unweighted mean of the block's times.

Each result record includes `field_name`, `ms`, `antenna_name`,
`time_centroid`, `start_time`, `stop_time`, and `block_index`, together with
calibration values, weights, flags, and frequency/polarization identifiers.
The two backends organize those values differently:

### DataFrame backend

`ohisama.backend.dataframe.process` flattens the graph's result records into a
Polars DataFrame. It emits one row per time block, antenna, frequency, and
polarization, with the fields `field_name`, `ms`, `time_centroid`,
`start_time`, `stop_time`, `block_index`, `antenna_name`, `frequency`,
`polarization`, `effective_integration`, `calibration_solution`,
`total_weight`, and `effective_flag`.

### Dataset backend

`ohisama.backend.dataset.process` converts map results into xarray datasets.
The calibration variables are `CALIBRATION_SOLUTION`, `TOTAL_WEIGHT`, and
`EFFECTIVE_FLAG`, with dimensions `(ms, antenna_name, frequency,
polarization)`; coordinates identify the measurement set, antenna, frequency,
and polarization. A map result may contain arrays spanning multiple
frequencies and polarizations.

The dataset backend also attempts to write each dataset to Zarr. For an input
processing-set path such as `/data/observation.ps.zarr`, outputs are written
under `/data/observation.ps.skycal.zarr/<ms>/<antenna>/<frequencies>/`. The
frequency directory name joins the selected frequency values with hyphens
(decimal points are written as `p`). If an output path already exists, it is
left unchanged rather than overwritten. The `dataframe` backend does not
write Zarr output.

**Data handling note:** the validity mask excludes flagged, non-finite, and
non-positive samples from the accumulated weight. The current weighted-sum
expression still multiplies the masked spectrum by the original integration
array, so non-finite integration values may propagate into a solution; the
reported `effective_integration` is also summed separately without applying
the validity mask.

## Utilities

The helpers in `ohisama.utilities.tools` support workflow preparation and
result handling:

- `find_integrations(dataset)` returns indices immediately after time gaps
  greater than 50 ms.
- `get_block_indices(dataset)` returns contiguous time slices and the first
  and last time values.
- `get_subselect(selection)` converts recognized task coordinates into an
  xarray selection. It supports `antenna_name`, `frequency`, and `field_name`;
  the antenna and field selections use the first sorted antenna and first
  field values, respectively.
- `make_coordinates(coords, datatree, frequency_batch_size=1)` creates
  GraphViper parallel coordinates for `antenna_name`, `field_name`,
  `polarization`, and `frequency`. The positive integer
  `frequency_batch_size` is used to calculate the number of frequency chunks
  as `ceil(channel_count / frequency_batch_size)`; the other supported
  coordinates are chunked by coordinate value.
- `convert_calibration_output(output, table=False)` flattens one level of
  batches into a list. Set `table=True` to return a Polars DataFrame.

## Package layout

```text
src/ohisama/
├── backend/       # Graph result reducers and backend loader
├── calibration/   # Off-source calibration workflow and solver
└── utilities/     # Time, selection, coordinate, and output helpers
```

## Tests

Run the test suite from the repository root with:

```bash
python -m pytest
```

The focused tests cover time-block handling, result conversion, backend
processing, and the calibration solver using synthetic datasets.
