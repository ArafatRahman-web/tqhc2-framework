import numpy as np
import pytest

from tqhc2 import splits


def _cells(df, idx):
    return set(zip(df.loc[idx, "testbed"], df.loc[idx, "cell"]))


@pytest.mark.parametrize("regime", ["loto", "cell_grouped", "jitter_heldout", "transport_transfer"])
def test_no_cell_on_both_sides(binary, regime):
    out = list(splits.make(binary, [regime], k=3))
    assert out
    for s in out:
        assert not _cells(binary, s.train) & _cells(binary, s.test)


def test_loto_holds_out_whole_testbed(binary):
    for s in splits.loto(binary):
        assert s.test_id not in set(binary.loc[s.train, "testbed"])
        assert set(binary.loc[s.test, "testbed"]) == {s.test_id}


def test_cell_grouped_covers_every_cell_once(binary):
    for tb in ("B", "D"):
        folds = [s for s in splits.cell_grouped(binary, k=3) if s.test_id.startswith(tb)]
        tested = [c for s in folds for c in _cells(binary, s.test)]
        assert sorted(tested) == sorted({(tb, c) for c in binary[binary.testbed == tb].cell})


def test_jitter_heldout_trains_on_zero_jitter_only(binary):
    for s in splits.jitter_heldout(binary):
        assert set(binary.loc[s.train, "jitter_pct"]) == {0}
        assert 0 not in set(binary.loc[s.test, "jitter_pct"])


def test_check_rejects_a_leaky_split(binary):
    idx = binary.index.to_numpy()
    with pytest.raises(AssertionError, match="cells in both"):
        splits.check(binary, splits.Split("cell_grouped", "bad", idx[::2], idx[1::2]))


def test_validation_split_is_cell_disjoint_and_inside_train(binary):
    s = next(splits.loto(binary))
    fit, val = splits.validation_split(binary, s.train, seed=0)
    assert set(fit) | set(val) == set(s.train) and not set(fit) & set(val)
    assert not _cells(binary, fit) & _cells(binary, val)
    again = splits.validation_split(binary, s.train, seed=0)
    assert np.array_equal(val, again[1])                   # same seed, same split
