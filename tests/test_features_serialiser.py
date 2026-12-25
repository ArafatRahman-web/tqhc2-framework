import pytest

from tqhc2 import features, serialiser


def test_core_matrix_is_identity_free_and_ordered(flows):
    X = features.matrix(flows, "core")
    assert list(X.columns) == features.CORE
    assert not set(X.columns) & set(features.IDENTITY)


def test_identity_column_is_refused(flows):
    X = features.matrix(flows, "core")
    X["resp_p"] = flows.resp_p
    with pytest.raises(features.LeakError):
        features.assert_no_identity(X)


def test_ja4_codes_come_from_training_only(flows):
    train, test = flows[flows.testbed == "B"], flows[flows.testbed == "D"]
    vocab = features.fingerprint_vocab(train)
    X = features.matrix(test, "core+ja4", vocab)
    assert (X["ja4"] == -1).all()                       # D's fingerprints were never seen in training
    with pytest.raises(ValueError):
        features.matrix(test, "core+ja4")


def test_serialiser_is_fixed_and_identity_free(flows):
    row = flows.iloc[0]
    text = serialiser.to_text(row)
    assert text == serialiser.to_text(row)
    assert [part.split("=")[0] for part in text.split("; ")] == features.CORE
    for leak in (row.orig_h, row.resp_h, str(row.resp_p), str(row.orig_p)):
        assert leak not in text


def test_prompt_zero_and_few_shot(flows):
    row = flows.iloc[0]
    zero = serialiser.prompt(row)
    few = serialiser.prompt(row, [(flows.iloc[1], 0), (flows.iloc[2], 1)])
    assert zero.endswith("Answer:") and few.endswith("Answer:")
    assert few.count("Answer: benign") == 1 and few.count("Answer: c2") == 1
    assert zero.startswith(serialiser.INSTRUCTION)
