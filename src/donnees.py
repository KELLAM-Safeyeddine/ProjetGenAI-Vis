"""Paires RGB et extraction à la volée de patchs HR, sans cache d'images."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()) / 255


def image(value):
    array = value.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return Image.fromarray(np.rint(array * 255).astype(np.uint8))


def pair(hr, scale):
    if scale not in (2, 4):
        raise ValueError("Le facteur doit être 2 ou 4.")
    width, height = hr.size
    hr = hr.crop((0, 0, width - width % scale, height - height % scale))
    if min(hr.size) < scale:
        raise ValueError("Image trop petite pour ce facteur.")
    lr = hr.resize((hr.width // scale, hr.height // scale), Image.Resampling.BICUBIC)
    return tensor(lr), tensor(hr)


class Patches(Dataset):
    def __init__(self, folder, scale=2, patch=128, repeats=8, training=True):
        self.files = sorted(Path(folder).glob("*.png"))
        if not self.files:
            raise FileNotFoundError(f"Aucune image dans {folder}. Lancer data/telecharger.py.")
        if patch not in (128, 192) or scale not in (2, 4):
            raise ValueError("Patch HR de 128 ou 192 pixels ; facteur 2 ou 4.")
        if repeats < 1:
            raise ValueError("repeats doit être positif.")
        self.scale, self.patch, self.repeats, self.training = scale, patch, repeats, training

    def __len__(self):
        return len(self.files) * self.repeats

    def __getitem__(self, index):
        with Image.open(self.files[index % len(self.files)]) as source:
            hr = source.convert("RGB")
        if min(hr.size) < self.patch:
            raise ValueError(f"Image trop petite : {self.files[index % len(self.files)]}")
        if self.training:
            left = random.randint(0, hr.width - self.patch)
            top = random.randint(0, hr.height - self.patch)
        else:
            # 5 crops déterministes par image pour le choix du checkpoint.
            positions = [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.5)]
            x, y = positions[(index // len(self.files)) % len(positions)]
            left, top = round(x * (hr.width - self.patch)), round(y * (hr.height - self.patch))
        hr = hr.crop((left, top, left + self.patch, top + self.patch))
        if self.training:
            if random.random() < 0.5:
                hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            hr = hr.rotate(random.choice((0, 90, 180, 270)))
        return pair(hr, self.scale)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
