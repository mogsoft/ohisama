import pytest

from ohisama.backend import dataframe


def test_dataframe_backend_flattens_records_into_polars():
    pl = pytest.importorskip("polars")

    result = dataframe.process([[{"antenna": "ea01"}], [{"antenna": "ea02"}]], args=None)

    assert isinstance(result, pl.DataFrame)
    assert result.get_column("antenna").to_list() == ["ea01", "ea02"]