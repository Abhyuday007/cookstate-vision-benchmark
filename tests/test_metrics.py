import numpy as np

from cookstate.metrics import bootstrap_macro_f1, classification_metrics


def test_metrics_on_toy_case():
    targets = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])
    result = classification_metrics(targets, predictions, ["whole", "sliced"])
    assert result["accuracy"] == 0.75
    assert np.isclose(result["macro_f1"], (2 / 3 + 0.8) / 2)


def test_bootstrap_interval_is_ordered_and_bounded():
    interval = bootstrap_macro_f1(
        np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2, resamples=50, seed=7
    )
    assert 0 <= interval[0] <= interval[1] <= 1

