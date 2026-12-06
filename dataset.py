from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class UnlabeledImageDataset(Dataset):
    def __init__(self, img_dir, transform=None, cache_file="paths.npy"):
        cache = Path(cache_file)
        if cache.exists():
            self.img_paths = np.load(cache)
        else:
            paths = [
                str(p).encode()
                for p in Path(img_dir).iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg"}
            ]
            self.img_paths = np.array(paths)
            np.save(cache, self.img_paths)
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        with Image.open(self.img_paths[idx].decode()) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image

