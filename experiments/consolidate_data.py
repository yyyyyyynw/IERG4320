"""One-off: consolidate data/laion_singing into data/singing.

- drops metadata rows whose audio file is missing
- drops duplicate rows
- deletes clips that no metadata row references
- rewrites metadata.csv with a stable column order and sorted rows
"""

from __future__ import annotations

import csv
from pathlib import Path

SRC = Path("data/laion_singing")
DST = Path("data/singing")

FIELDS = ["file_name", "sentence", "target_seconds", "genre", "gender", "description"]


def main() -> None:
    if SRC.exists():
        import shutil

        print(f"merging leftover {SRC} into {DST}")
        shutil.copytree(SRC / "clips", DST / "clips", dirs_exist_ok=True)
        shutil.rmtree(SRC, ignore_errors=True)

    clips = DST / "clips"
    meta_path = DST / "metadata.csv"

    rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
    print(f"before: {len(rows)} rows, {len(list(clips.iterdir()))} files")

    seen, kept, missing = set(), [], 0
    for row in rows:
        name = row["file_name"]
        if name in seen:
            continue
        if not (DST / name).exists():
            missing += 1
            continue
        seen.add(name)
        kept.append({k: row.get(k, "") for k in FIELDS})

    kept.sort(key=lambda r: r["file_name"])

    with open(meta_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(kept)

    referenced = {Path(r["file_name"]).name for r in kept}
    orphans = [p for p in clips.iterdir() if p.name not in referenced]
    for p in orphans:
        p.unlink()

    total_seconds = sum(float(r["target_seconds"] or 0) for r in kept)
    print(f"after:  {len(kept)} rows, {len(list(clips.iterdir()))} files")
    print(f"dropped: {missing} missing-file rows, {len(orphans)} unreferenced clips")
    print(f"audio:  {total_seconds / 3600:.2f} h")


if __name__ == "__main__":
    main()
