from cookstate.datasets import decode_labels, encode_labels


def test_label_mapping_round_trip():
    labels = ["whole", "peeled", "sliced"]
    values = ["sliced", "whole", "peeled", "whole"]
    assert decode_labels(encode_labels(values, labels), labels) == values

