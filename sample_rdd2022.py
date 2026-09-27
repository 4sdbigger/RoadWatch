"""Download a small, labelled RDD2022 sample from its public four-class mirror."""

import argparse
import csv
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evaluate_images import CLASSES


DATASET = "dronefreak/RDD2022"
SPLIT = "test"
COUNTRIES = (
    "China_Drone", "China_MotorBike", "Czech", "India", "Japan", "Norway",
    "United_States",
)


def fetch(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "roadwatch-evaluation/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch_rows(offset, length):
    query = urllib.parse.urlencode({
        "dataset": DATASET, "config": "default", "split": SPLIT,
        "offset": offset, "length": length,
    })
    response = json.loads(fetch(f"https://datasets-server.huggingface.co/rows?{query}"))
    return response["rows"]


def country_of(filename):
    for country in COUNTRIES:
        if filename.startswith(country + "_"):
            return country
    raise ValueError(f"Unrecognized RDD2022 country prefix: {filename}")


def collect_metadata(workers):
    first = json.loads(fetch(
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config=default"
        f"&split={SPLIT}&offset=0&length=1"
    ))
    total = first["num_rows_total"]
    offsets = range(0, total, 100)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(lambda offset: fetch_rows(offset, min(100, total - offset)), offsets))
    rows = [row for chunk in chunks for row in chunk]
    if len(rows) != total:
        raise ValueError(f"Expected {total} rows, got {len(rows)}")
    return rows


def select_samples(rows, count, seed):
    rng = random.Random(seed)
    candidates = []
    for item in rows:
        row = item["row"]
        filename = row["file_name"]
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpg":
            raise ValueError(f"Unsafe or unsupported filename: {filename}")
        categories = row["objects"]["categories"]
        if any(not isinstance(value, int) or value not in range(len(CLASSES)) for value in categories):
            raise ValueError(f"Unexpected class ID in {filename}: {categories}")
        candidates.append({
            "row_idx": item["row_idx"], "filename": filename,
            "country": country_of(filename),
            "labels": {CLASSES[value] for value in categories},
        })

    selected = []
    selected_names = set()
    country_counts = Counter()

    def take(label, amount):
        eligible = [item for item in candidates if item["filename"] not in selected_names
                    and (not item["labels"] if label is None else label in item["labels"])]
        rng.shuffle(eligible)
        for _ in range(amount):
            if not eligible:
                raise ValueError(f"Not enough images for {label or 'normal'}")
            item = min(eligible, key=lambda candidate: country_counts[candidate["country"]])
            eligible.remove(item)
            selected.append(item)
            selected_names.add(item["filename"])
            country_counts[item["country"]] += 1

    normal_count = count // 2
    take(None, normal_count)
    damage_count = count - normal_count
    for index in range(damage_count):
        take(CLASSES[index % len(CLASSES)], 1)
    rng.shuffle(selected)
    return selected


def download_image(item, output_dir):
    filename = item["filename"]
    destination = output_dir / filename
    if destination.is_file():
        return filename
    # The mirror's test split has two image shards, each holding about 3,000 files.
    preferred = item["row_idx"] // 3000
    for shard in (preferred, 1 - preferred):
        path = f"data/images/{SPLIT}/shard_{shard:03d}/{filename}"
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/{path}"
        try:
            data = fetch(url)
            from PIL import Image
            from io import BytesIO
            with Image.open(BytesIO(data)) as image:
                image.verify()
            destination.write_bytes(data)
            return filename
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
    raise FileNotFoundError(f"Image missing from both test shards: {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--output-dir", type=Path, default=Path("test_images"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.count < 8 or args.count % 2:
        parser.error("--count must be even and at least 8")
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    output_dir = args.output_dir.resolve()
    manifest = output_dir / "labels.csv"
    if manifest.exists():
        parser.error(f"Refusing to overwrite existing annotations: {manifest}")

    print("Loading RDD2022 test-split labels...", flush=True)
    rows = collect_metadata(args.workers)
    selected = select_samples(rows, args.count, args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(selected)} images...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_image, item, output_dir): item for item in selected}
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index % 10 == 0 or index == len(futures):
                print(f"  {index}/{len(futures)}", flush=True)

    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "scene", "source", "labels"])
        writer.writeheader()
        for item in selected:
            writer.writerow({
                "image": item["filename"], "scene": item["country"],
                "source": f"RDD2022 four-class mirror ({SPLIT} split)",
                "labels": ";".join(sorted(item["labels"])) or "normal",
            })
    print(f"Manifest: {manifest}")
    print(f"Countries: {dict(sorted(Counter(item['country'] for item in selected).items()))}")
    print(f"No target labels: {sum(not item['labels'] for item in selected)}")


if __name__ == "__main__":
    main()
