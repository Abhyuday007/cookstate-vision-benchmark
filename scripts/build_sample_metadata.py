from __future__ import annotations

import csv
from pathlib import Path

ALIASES = {"creamy_paste": "creamy", "jullienne": "julienne", "juiced": "juice"}


def main() -> None:
    root = Path("data/raw/usf_sample/sample_dataset1.2")
    output = root.parent / "metadata.csv"
    rows = []
    for path in sorted(root.glob("*/*/*.jpg")):
        source_split, source_label, filename = path.relative_to(root).parts
        state = ALIASES.get(source_label, source_label)
        rows.append(
            {
                "image_id": f"{source_split}-{source_label}-{filename}",
                "path": str(path.relative_to(root)),
                "state": state,
                "object": "",
                "source_split": source_split,
            }
        )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
