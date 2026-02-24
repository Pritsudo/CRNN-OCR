import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from config.config import char2idx

class CustomDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self.samples = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.samples)
    
    def encode_label(self, text):
        encoded = [char2idx[c] for c in str(text) if c in char2idx]
        return encoded


    def __getitem__(self, idx):
        sample = self.samples.iloc[idx]
        img_path = os.path.join(self.root_dir, sample["image_name"])
        text = sample["labels"]

        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)

        label = torch.tensor(self.encode_label(text), dtype=torch.long)
        return img, label, str(text)

def ctc_collate(batch):
    imgs = []
    labels = []
    texts = []

    for img, label, text in batch:
        imgs.append(img)
        labels.append(label)
        texts.append(text)
    imgs = torch.stack(imgs, 0)
    
    return imgs, labels, texts