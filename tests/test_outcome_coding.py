import pandas as pd
import pytest

from eegtda.stats.outcome import encode_outcome


@pytest.fixture
def cpc() -> pd.Series:
    return pd.Series([1, 2, 3, 4, 5, None])


def test_grouped_3(cpc):
    out = encode_outcome(cpc, "grouped_3")
    assert out.tolist()[:5] == [0, 0, 1, 2, 2]
    assert pd.isna(out.iloc[5])


def test_survivors(cpc):
    out = encode_outcome(cpc, "1-2_vs_3")
    assert out.tolist()[:3] == [0, 0, 1] and out.iloc[3:].isna().all()


def test_1_2_vs_3_5(cpc):
    out = encode_outcome(cpc, "1-2_vs_3-5")
    assert out.tolist()[:5] == [0, 0, 1, 1, 1]


def test_1_2_vs_4_5_drops_cpc3(cpc):
    out = encode_outcome(cpc, "1-2_vs_4-5")
    assert out.iloc[:5].tolist()[:2] == [0, 0]
    assert pd.isna(out.iloc[2])
    assert out.iloc[3:5].tolist() == [1, 1]


def test_invalid(cpc):
    with pytest.raises(ValueError):
        encode_outcome(cpc, "nope")
    with pytest.raises(ValueError):
        encode_outcome(pd.Series([1, 6]), "grouped_3")
