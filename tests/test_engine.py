from ohisama.backend import dataframe, engine


def test_backend_engine_loads_available_backend_and_handles_unknown_name():
    assert engine.get_processing_backend("dataframe") is dataframe
    assert engine.get_processing_backend("backend_that_does_not_exist") is None