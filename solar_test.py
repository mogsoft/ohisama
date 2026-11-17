import ohisama
import pathlib
import dougu
import toolviper.dask.client as client
from xradio.measurement_set import open_processing_set


directory = pathlib.Path.cwd()
#asdm_file = directory.parent.joinpath("data/uid___A002_X117bb05_Xa2d1")
#
asdm_file = directory.parent.joinpath("ohisama/notebooks/uid___A002_Xc1469f_X1c33")
ps_file = asdm_file.parent.joinpath(asdm_file.name + ".ps.zarr")

ps_xdt = open_processing_set(str(ps_file))
#
job = dougu.graph.Graph.from_dataset(ps_xdt)
job.filter(leaves=["uid___A002_Xc1469f_X1c33_00"])
job.make_coordinates(coords=["antenna_name", "frequency"])
job.build_node()

job.map(
    function=ohisama.calibration.skycal.solve,
    parameters={"processing_set": ps_xdt},
    make_workflow=True,
)

solutions = job.compute()
print(solutions)