import pandas as pd
import pandera.errors
import pytest

from churn import data


def test_loads_and_validates():
    df = data.load()
    assert len(df) == 7043 and df["Churn"].isin([0, 1]).all()
    assert df["TotalCharges"].dtype == float and (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_rejects_bad_rows():
    df = data.clean(pd.read_csv(data.RAW).head(20))
    df.loc[0, "Contract"] = "Weekly"
    df.loc[1, "MonthlyCharges"] = -5
    with pytest.raises(pandera.errors.SchemaErrors):
        data.validate(df)
