import ohisama
import pathlib
import dask

import graphviper.graph_tools as graph_tools

from xradio.measurement_set import open_processing_set

directory = pathlib.Path.cwd()
ms_file = pathlib.Path("/home/lilith/Development/ohisama/Antennae_North.cal.lsrk.split")

# ms_file = directory.parent.joinpath("ohisama/data/uid___A002_X117bb05_Xac00.ms")

ps_file = ms_file.parent.joinpath(ms_file.name + ".ps.zarr")

ps_xdt = open_processing_set(str(ps_file))

datatree = ps_xdt.xr_ps.query(scan_intents="OBSERVE_TARGET#OFF_SOURCE")

coordinates = ohisama.utilities.tools.make_coordinates(coords=["antenna_name", "frequency"], datatree=datatree)

node_mapping = graph_tools.coordinate_utils.interpolate_data_coords_onto_parallel_coords(
            parallel_coords=coordinates, input_data=datatree, ps_partition=None
        )

graph = graph_tools.map(
    input_data=datatree,
    node_task=ohisama.calibration.skycal.solve,
    node_task_data_mapping=node_mapping,
    input_params={
        "processing_set_name": str(ps_file),
        "engine": "dataset"
    })

graph = graph_tools.reduce(
    graph=graph,
    reduce_node_task=ohisama.calibration.skycal.write_calibration_table,
    input_params={
        "engine": "dataset"
    }
)

dask.compute(graph)

# print(ohisama.calibration.skycal.write_calibration_table(solutions))

# converted = ohisama.utilities.tools.convert_calibration_output(solutions, table=True)
# print(converted)
