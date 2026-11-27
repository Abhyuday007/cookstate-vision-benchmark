import pandas as pd
import pytest

from cookstate.splits import (
    choose_held_out_objects,
    make_standard_split,
    make_unseen_object_split,
    validate_split,
)


def _manifest():
    rows = []
    states = ["whole", "sliced", "diced"]
    objects = ["apple", "onion", "potato", "tomato", "carrot", "bread"]
    for index in range(60):
        rows.append(
            {
                "image_id": f"image-{index}",
                "path": f"image-{index}.jpg",
                "state": states[index % len(states)],
                "object": objects[index % len(objects)],
                "duplicate_group": f"group-{index // 2}",
            }
        )
    return pd.DataFrame(rows)


def test_standard_split_has_no_duplicate_group_leakage():
    split = make_standard_split(_manifest(), seed=42)
    validate_split(split)
    assert set(split["split"]) == {"train", "val", "test"}


def test_unseen_objects_do_not_occur_in_development():
    manifest = _manifest()
    held_out = choose_held_out_objects(manifest, min_objects=3, min_fraction=0.15, seed=42)
    split = make_unseen_object_split(manifest, held_out, seed=42)
    validate_split(split)
    assert not set(split[split["split"] != "test"]["object"]) & set(held_out)
    assert set(split[split["split"] == "test"]["object"]) <= set(held_out)


def test_split_validation_detects_duplicate_leakage():
    invalid = pd.DataFrame(
        {
            "image_id": ["one", "two"],
            "duplicate_group": ["same", "same"],
            "split": ["train", "test"],
        }
    )
    with pytest.raises(ValueError, match="duplicate group"):
        validate_split(invalid)

