"""Download the fixed evaluation selection and its official RDD2022 labels."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from correct_rdd2022_labels import AUDIT_FIELDS, FIELDS, correction_rows, write_csv
from rdd2022_official import OfficialAnnotations
from sample_rdd2022 import fetch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore_image(sample, selection, output_dir):
    from PIL import Image

    name = sample["image"]
    if Path(name).name != name or not name.endswith(".jpg"):
        raise ValueError(f"Invalid sample filename: {name}")
    destination = output_dir / name
    if not destination.exists():
        import urllib.error

        for shard in range(2):
            url = (f"https://huggingface.co/datasets/{selection['dataset']}/resolve/"
                   f"{selection['revision']}/data/images/{selection['split']}/"
                   f"shard_{shard:03d}/{name}")
            try:
                data = fetch(url)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            with Image.open(BytesIO(data)) as image:
                image.verify()
            destination.write_bytes(data)
            break
        else:
            raise FileNotFoundError(f"Image missing from pinned dataset: {name}")
    actual = sha256(destination)
    if sample.get("sha256") and sample["sha256"] != actual:
        raise ValueError(f"Image checksum mismatch: {name}")
    return actual


def prepare(selection_path, output_dir, workers=4, record_checksums=False):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    samples = selection["samples"]
    if not samples or len({s['image'] for s in samples}) != len(samples):
        raise ValueError("Selection must contain distinct images")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "labels.csv"
    audit_path = output_dir / "official_annotations.csv"
    if manifest.exists() or audit_path.exists():
        raise FileExistsError("Annotations already exist; use a new --output-dir to restore again")
    print(f"Restoring {len(samples)} fixed images from {selection['revision']}...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(pool.map(lambda sample: restore_image(sample, selection, output_dir), samples))
    # The file ID fixes the archive version.
    url = f"https://ndownloader.figshare.com/files/{selection['official_archive_file_id']}"
    annotations = OfficialAnnotations(url=url, size=selection["official_archive_size"])
    rows = [{"image": s["image"], "scene": s["scene"], "source": selection["dataset"],
             "labels": s["mirror_labels"]} for s in samples]
    print("Restoring official VOC annotations (HTTP ranges, not the full archive)...", flush=True)
    try:
        corrected, audit = correction_rows(rows, annotations)
    finally:
        annotations.close()
    write_csv(audit_path, AUDIT_FIELDS, audit)
    write_csv(manifest, FIELDS, corrected)
    if record_checksums:
        for sample, digest in zip(samples, hashes):
            sample["sha256"] = digest
        selection["official_annotations_sha256"] = sha256(audit_path)
        selection_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    elif selection.get("official_annotations_sha256") != sha256(audit_path):
        raise ValueError("Official annotation checksum differs from the fixed evaluation snapshot")
    provenance = {key: value for key, value in selection.items() if key != "samples"}
    provenance.update(selection_sha256=sha256(selection_path),
                      manifest_sha256=sha256(manifest), annotations_sha256=sha256(audit_path))
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Ready: {manifest}; target-positive images: {sum(r['labels'] != 'normal' for r in corrected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("evaluation/sample.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("test_images"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--record-checksums", action="store_true",
                        help="Maintainer only: record checksums when creating a new snapshot")
    args = parser.parse_args()
    prepare(args.selection, args.output_dir, args.workers, args.record_checksums)


if __name__ == "__main__":
    main()
