import pytest

from cookstate.data import hamming_distance


def test_hamming_distance():
    assert hamming_distance("0000000000000000", "000000000000000f") == 4


def test_hamming_distance_rejects_different_widths():
    with pytest.raises(ValueError, match="widths differ"):
        hamming_distance("00", "0000")

