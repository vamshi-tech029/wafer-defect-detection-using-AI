import torch
import numpy as np
import cv2
import random
from torch.utils.data import Dataset


class WaferDataset(Dataset):
    def __init__(self, wafer_maps, labels, augment=False):
        self.wafer_maps = wafer_maps
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, idx):
        img = np.array(self.wafer_maps[idx]).astype(np.float32)
        label = self.labels[idx]

        # =====================
        # RESIZE
        # =====================
        img = cv2.resize(img, (128, 128))

        # =====================
        # NORMALIZE IMAGE
        # =====================
        img = img / np.max(img) if np.max(img) > 0 else img

        # =====================
        # AUGMENTATION
        # =====================
        if self.augment:

            if random.random() > 0.5:
                img = np.fliplr(img).copy()

            if random.random() > 0.5:
                img = np.rot90(img).copy()

            if random.random() > 0.5:
                img = img * random.uniform(0.8, 1.2)
                img = np.clip(img, 0, 1)

            if random.random() > 0.5:
                noise = np.random.normal(0, 0.03, img.shape)
                img = img + noise
                img = np.clip(img, 0, 1)

        # =====================
        # 🔥 DISTANCE CHANNEL
        # =====================
        h, w = img.shape
        y, x = np.ogrid[:h, :w]

        y = (y - h / 2) / (h / 2)
        x = (x - w / 2) / (w / 2)

        dist = np.sqrt(x**2 + y**2)
        dist = dist / np.max(dist)  # normalize 0→1

        # =====================
        # 🔥 DENSITY CHANNEL (NEW)
        # =====================
        blur = cv2.GaussianBlur(img, (9, 9), 0)
        blur = blur / np.max(blur) if np.max(blur) > 0 else blur

        # =====================
        # STACK CHANNELS (3 CHANNELS)
        # =====================
        img = np.stack([img, dist, blur], axis=0)

        # =====================
        # FIX MEMORY ISSUE
        # =====================
        img = np.ascontiguousarray(img)

        # =====================
        # TO TENSOR
        # =====================
        img = torch.tensor(img).float()
        label = torch.tensor(label).long()

        return img, label