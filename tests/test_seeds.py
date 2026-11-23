from eegtda.utils.seeds import make_rng


def test_deterministic():
    a = make_rng(1, "pid-001", "subsample", 3).random(5)
    b = make_rng(1, "pid-001", "subsample", 3).random(5)
    assert (a == b).all()


def test_keys_matter():
    base = make_rng(1, "pid-001", "subsample", 3).random(5)
    assert (base != make_rng(1, "pid-001", "subsample", 4).random(5)).any()
    assert (base != make_rng(1, "pid-002", "subsample", 3).random(5)).any()
    assert (base != make_rng(2, "pid-001", "subsample", 3).random(5)).any()
