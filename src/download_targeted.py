"""Build a storage-conscious cardiomegaly subset from NIH image archives."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd


ARCHIVE_URLS = [
    "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz",
    "https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz",
    "https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz",
    "https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz",
    "https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz",
    "https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz",
    "https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz",
    "https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz",
    "https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz",
    "https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz",
    "https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz",
    "https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz",
]


def build_manifest(metadata_path, manifest_path, finding="Cardiomegaly", negative_ratio=3, seed=485):
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[["Image Index", "Finding Labels", "Patient ID"]].drop_duplicates("Image Index")
    metadata["patient_id"] = metadata["Patient ID"].astype(str)
    metadata["label"] = metadata["Finding Labels"].map(lambda labels: int(finding in str(labels).split("|")))
    positive_patients = set(metadata.loc[metadata["label"] == 1, "patient_id"])
    positives = metadata[metadata["label"] == 1].copy()
    negative_candidates = metadata[(metadata["label"] == 0) & (~metadata["patient_id"].isin(positive_patients))].copy()
    negative_count = min(len(negative_candidates), negative_ratio * len(positives))
    negatives = negative_candidates.sample(n=negative_count, random_state=seed)
    selected = pd.concat([
        positives.assign(target_reason="cardiomegaly_positive"),
        negatives.assign(target_reason="patient_negative_sample"),
    ], ignore_index=True)
    selected = selected[["Image Index", "patient_id", "label", "target_reason"]].sort_values("Image Index")
    output = Path(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output, index=False)
    print(json.dumps({"images": len(selected), "positive_images": int(selected.label.sum()), "negative_images": int((selected.label == 0).sum()), "positive_patients": len(positive_patients), "negative_patients": selected.loc[selected.label == 0, "patient_id"].nunique()}, indent=2))
    return selected


def extract_archive(archive_path, image_root, selected_names):
    image_root = Path(image_root)
    image_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    wanted = set(selected_names)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name not in wanted:
                continue
            destination = image_root / name
            if destination.exists():
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            with destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted += 1
    return extracted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--manifest", default="data/processed/targeted_manifest.csv")
    parser.add_argument("--image-root", default="data/raw/targeted_images")
    parser.add_argument("--archive-dir", default="data/raw/archives")
    parser.add_argument("--negative-ratio", type=int, default=3)
    parser.add_argument("--seed", type=int, default=485)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=len(ARCHIVE_URLS))
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest(args.metadata, args.manifest, negative_ratio=args.negative_ratio, seed=args.seed)
    archive_dir = Path(args.archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    selected_names = manifest["Image Index"].tolist()
    for index in range(args.start, args.end + 1):
        archive_path = archive_dir / f"images_{index:02d}.tar.gz"
        if not archive_path.exists():
            url = ARCHIVE_URLS[index - 1]
            print(f"Downloading archive {index}/{len(ARCHIVE_URLS)}", flush=True)
            subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-o", str(archive_path), url], check=True)
        extracted = extract_archive(archive_path, args.image_root, selected_names)
        print(f"Archive {index}: extracted {extracted} targeted images", flush=True)
        if not args.keep_archives:
            archive_path.unlink()
    print(f"Targeted images are in {args.image_root}")


if __name__ == "__main__":
    main()
