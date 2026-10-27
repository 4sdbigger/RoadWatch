"""Replace mirror labels with the four target classes from official RDD2022 XML."""

import argparse
import csv
import json
import os
from pathlib import Path

from rdd2022_official import OfficialAnnotations, target_labels


FIELDS = ("image", "scene", "source", "labels")
AUDIT_FIELDS = ("image", "mirror_labels", "official_classes", "official_objects", "corrected_labels")


def correction_rows(rows, annotations):
    corrected = []
    audit = []
    for row in rows:
        image = row["image"]
        country = row["scene"]
        if Path(image).name != image or not image.lower().endswith(".jpg"):
            raise ValueError(f"Invalid RDD2022 image name: {image}")
        if not image.startswith(country + "_"):
            raise ValueError(f"Scene does not match image country: {image}")
        objects = annotations.get(country, image)
        labels = ";".join(sorted(target_labels(objects))) or "normal"
        audit.append({
            "image": image,
            "mirror_labels": row["labels"],
            "official_classes": ";".join(sorted({obj["class"] for obj in objects})),
            "official_objects": json.dumps(objects, separators=(",", ":")),
            "corrected_labels": labels,
        })
        corrected.append({
            "image": image,
            "scene": country,
            "source": "RDD2022 official VOC XML (Figshare)",
            "labels": labels,
        })
        print(f"{image}: {row['labels']} -> {labels}", flush=True)
    return corrected, audit


def write_csv(path, fields, rows):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("test_images/labels.csv"))
    parser.add_argument("--apply", action="store_true", help="Write corrected labels and audit CSV")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    audit_path = manifest.with_name("official_annotations.csv")
    if args.apply and audit_path.exists():
        parser.error(f"Refusing to overwrite existing audit: {audit_path}")
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            parser.error(f"Manifest needs columns: {', '.join(FIELDS)}")
        rows = list(reader)
    if not rows:
        parser.error("Manifest has no images")

    corrected, audit = correction_rows(rows, OfficialAnnotations())
    changes = sum(row["mirror_labels"] != row["corrected_labels"] for row in audit)
    print(f"Changed labels: {changes}/{len(rows)}")
    print(f"Images with target damage: {sum(row['labels'] != 'normal' for row in corrected)}")
    if args.apply:
        write_csv(audit_path, AUDIT_FIELDS, audit)
        write_csv(manifest, FIELDS, corrected)
        print(f"Updated {manifest} and wrote {audit_path}")
    else:
        print("Dry run only; pass --apply to update files")


if __name__ == "__main__":
    main()
