import os, json, random
from typing import Tuple
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class Food101Split(Dataset):
    def __init__(self, root_food101: str, split: str = "train", img_size: int = 224):
        assert split in {"train", "test"}
        self.root = root_food101
        self.img_dir = os.path.join(root_food101, "images")
        meta_dir = os.path.join(root_food101, "meta")
        self.list_file = os.path.join(meta_dir, f"{split}.txt")
        with open(self.list_file, "r") as f:
            self.rels = [ln.strip() for ln in f if ln.strip()]

        # classes
        classes_file = os.path.join(meta_dir, "classes.txt")
        with open(classes_file, "r") as f:
            self.classes = [ln.strip() for ln in f if ln.strip]
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}

        if split == "train":
            self.tf = T.Compose([
                T.RandomResizedCrop(img_size, scale=(0.6, 1,0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.2,0.2,0.2,0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])
        else:
            self.tf = T.Compose([
                T.Resize(256),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])

    def __len__(self):
        return len(self.rels)
    
    def __getitem__(self, idx: int) -> Tuple:
        rel = self.rels[idx]
        cls = rel.split("/")[0]
        y = self.class_to_idx[cls]
        img_path = os.path.join(self.img_dir, rel + ".jpg")
        img = Image.open(img_path).convert("RGB")
        x = self.tf(img)
        return x, y