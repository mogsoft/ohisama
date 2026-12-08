import ohisama
import pathlib
import dougu

from xradio.measurement_set import open_processing_set

directory = pathlib.Path.cwd()
ms_file = directory.parent.joinpath("ohisama/data/uid___A002_X117bb05_Xac00.ms")

ps_file = ms_file.parent.joinpath(ms_file.name + ".ps.zarr")

ps_xdt = open_processing_set(str(ps_file))

job = dougu.graph.Graph.from_dataset(ps_xdt)
job.datatree = job.datatree.xr_ps.query(scan_intents="OBSERVE_TARGET#OFF_SOURCE")

job.make_coordinates(coords=["antenna_name", "frequency"])
job.build_node()

solutions = job.map(
    function=ohisama.calibration.skycal.solve,
    parameters={
        "processing_set_name": str(ps_file),
        "engine": "dataset"
    },
    make_workflow=False
)

job.reduce(
    function=ohisama.calibration.skycal.write_calibration_table,
    parameters={
        "engine": "dataset"
    }
)

job.compute()

# print(ohisama.calibration.skycal.write_calibration_table(solutions))

# converted = ohisama.utilities.tools.convert_calibration_output(solutions, table=True)
# print(converted)
