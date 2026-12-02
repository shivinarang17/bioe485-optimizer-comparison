"""PyTorch dataset for prepared ChestX-ray14 split files."""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ChestXrayDataset(Dataset):
    def __init__(self, split_csv: str | Path, image_root: str | Path, split: str, image_size: int = 224):
        frame = pd.read_csv(split_csv)
        self.frame = frame[frame["split"] == split].reset_index(drop=True)
        self.image_root = Path(image_root)
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = Image.open(self.image_root / row["Image Index"]).convert("L")
        return self.transform(image), int(row["label"])
