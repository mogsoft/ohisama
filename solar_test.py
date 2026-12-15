import ohisama
import pathlib

from xradio.measurement_set import open_processing_set

# directory = pathlib.Path.cwd()
#
# ms_file = directory.parent.joinpath("ohisama/data/uid___A002_X117bb05_Xac00.ms")
# ps_file = ms_file.parent.joinpath(ms_file.name + ".ps.zarr")
#
# ps_xdt = open_processing_set(str(ps_file))
#
# datatree = ps_xdt.xr_ps.query(scan_intents="OBSERVE_TARGET#OFF_SOURCE")
#
# coordinates = ohisama.utilities.tools.make_coordinates(coords=["antenna_name", "frequency", "field_name"], datatree=datatree)

# node_mapping = graph_tools.coordinate_utils.interpolate_data_coords_onto_parallel_coords(
#             parallel_coords=coordinates, input_data=datatree, ps_partition=None
#         )
#
# graph = graph_tools.map(
#     input_data=datatree,
#     node_task=ohisama.calibration.skycal.solve,
#     node_task_data_mapping=node_mapping,
#     input_params={
#         "processing_set_name": str(ps_file),
#         "engine": "dataset"
#     })
#
# graph = graph_tools.reduce(
#     graph=graph,
#     reduce_node_task=ohisama.backend.engine.get_processing_backend("dataframe").process,
#     input_params={
#         "engine": "dataset"
#     },
#     mode="single_node"
# )
#
# workflow = generate_dask_workflow(graph)
#
# output = dask.compute(workflow)
# print(output[0])
if __name__ == "__main__":
    result = ohisama.calibration.skycal.sky_calibration(
        file_path="/Users/joshua/Development/ohisama/data/uid___A002_X117bb05_Xac00.ms.ps.zarr",
        backend="dataset",
        intents={
            "scan_intents": "OBSERVE_TARGET#OFF_SOURCE",
            #"field_name": ["Sun_Regional_2", "Sun_1"]
        }
    )