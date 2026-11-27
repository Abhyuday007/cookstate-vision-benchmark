import pandas as pd
import pytest

from cookstate.explain import sample_error_audit, validate_audit_categories


def test_error_audit_is_reproducible():
    frame = pd.DataFrame(
        {
            "image_id": [str(index) for index in range(10)],
            "target": [0] * 10,
            "prediction": [1] * 10,
        }
    )
    first = sample_error_audit(frame, count=5, seed=42)
    second = sample_error_audit(frame, count=5, seed=42)
    assert first["image_id"].tolist() == second["image_id"].tolist()


def test_audit_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unknown audit"):
        validate_audit_categories(["model_error", "not-a-category"])

