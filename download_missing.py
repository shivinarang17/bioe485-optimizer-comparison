
import pandas as pd
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import time

root = Path("data/raw/targeted_images")

df = pd.read_csv(
    "data/processed/targeted_medium_splits.csv"
)

missing = [
    name for name in df["Image Index"].unique()
    if not (root / name).is_file()
]

BASE_URL = (
    "https://nih-chest-x-rays.s3.us-east-2.amazonaws.com/"
    "images_1024x1024/"
)

print(f"Missing images: {len(missing)}")

def download(name):
    destination = root / name
    temp = root / (name + ".tmp")

    if destination.exists():
        return True

    for attempt in range(3):
        try:
            with urlopen(BASE_URL + name, timeout=60) as response:
                temp.write_bytes(response.read())

            with Image.open(temp) as image:
                image.verify()

            temp.replace(destination)
            return True

        except Exception as e:
            temp.unlink(missing_ok=True)
            time.sleep(2)

    print(f"FAILED: {name}", flush=True)
    return False

if missing:
    print("Testing download source...")

    if not download(missing[0]):
        raise SystemExit("Download source unavailable.")

    print("Test successful! Downloading remaining images.")

    with ThreadPoolExecutor(max_workers=8) as executor:
        for i, result in enumerate(
            executor.map(download, missing[1:]), start=2
        ):
            if i % 10 == 0 or i == len(missing):
                print(f"Processed {i}/{len(missing)}", flush=True)

remaining = [
    name for name in df["Image Index"].unique()
    if not (root / name).is_file()
]

print(f"Remaining missing images: {len(remaining)}")
