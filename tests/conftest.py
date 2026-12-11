import sys
import types
from types import SimpleNamespace

# The package initializer imports optional workflow integrations that are not
# needed by these synthetic-data tests.
xradio_measurement_set = types.ModuleType("xradio.measurement_set")
xradio_measurement_set.open_processing_set = lambda _: None
sys.modules.setdefault("xradio.measurement_set", xradio_measurement_set)

graphviper = types.ModuleType("graphviper")
graph_tools = types.ModuleType("graphviper.graph_tools")
graph_tools.coordinate_utils = SimpleNamespace()
sys.modules.setdefault("graphviper", graphviper)
sys.modules.setdefault("graphviper.graph_tools", graph_tools)
graphviper.graph_tools = sys.modules["graphviper.graph_tools"]
generate_workflow = types.ModuleType("graphviper.graph_tools.generate_dask_workflow")
generate_workflow.generate_dask_workflow = lambda *args, **kwargs: None
sys.modules.setdefault("graphviper.graph_tools.generate_dask_workflow", generate_workflow)
_optional_module_stubs = {
    "xradio.measurement_set": xradio_measurement_set,
    "graphviper": graphviper,
    "graphviper.graph_tools": sys.modules["graphviper.graph_tools"],
    "graphviper.graph_tools.generate_dask_workflow": generate_workflow,
}

from ohisama.backend import dataframe, dataset, engine  # noqa: E402,F401
from ohisama.calibration import skycal  # noqa: E402,F401
from ohisama.utilities import tools  # noqa: E402,F401

for _module_name, _module_stub in _optional_module_stubs.items():
    if sys.modules.get(_module_name) is _module_stub:
        sys.modules.pop(_module_name)
if getattr(sys.modules.get("xradio"), "measurement_set", None) is xradio_measurement_set:
    del sys.modules["xradio"].measurement_set