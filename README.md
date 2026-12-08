# bioe485-optimizer-comparison
BIOE 485 Final Project by Shivi Narang, Divya Thumu, and Sophia Korobov. Comparing SGD, momentum, and Adam for chest X-ray cardiomegaly classification.

## Targeted cardiomegaly dataset

The targeted download contains all 2,776 cardiomegaly-positive images plus a deterministic 2:1 sample of 5,556 negative images. The images are stored locally in `data/raw/targeted_images/`; the manifest is `data/processed/targeted_manifest.csv`; and the patient-disjoint train/validation/test assignments are in `data/processed/targeted_splits.csv`.

To rebuild the targeted set from the downloaded NIH metadata and Box archive URLs:

```bash
bioe485/bin/python -m src.download_targeted \
  --metadata data/raw/Data_Entry_2017.csv \
  --manifest data/processed/targeted_manifest.csv \
  --image-root data/raw/targeted_images \
  --archive-dir data/raw/archives \
  --negative-ratio 2
```

The training configuration for this set is `configs/targeted.json`.
