"""Chargement des expériences et inférence par tuiles pour limiter la VRAM."""
import hashlib
import random
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.modeles import build

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config["method"] not in ("bicubique", "cnn", "gan", "diffusion"):
        raise ValueError("Méthode inconnue.")
    if config["scale"] not in (2, 4) or config["patch"] not in (128, 192):
        raise ValueError("Facteur 2/4 et patch HR 128/192 requis.")
    if config["tile_lr"] < 1 or config["tile_overlap"] < 0:
        raise ValueError("Taille de tuile positive et marge non négative requises.")
    return config


def setup(seed=42, requested="auto"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible. Installer PyTorch CUDA et vérifier le pilote NVIDIA.")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else
                          "cpu" if requested == "auto" else requested)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        # Plafond de l'allocateur PyTorch, avec une marge pour le contexte CUDA.
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.85, 11 * 1024**3 / total), device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device


class GPUMemoryMonitor:
    """Pic échantillonné du GPU entier, contexte et autres processus inclus."""

    def __init__(self, device):
        self.device = device
        self.peak_mib = None
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--id={self.device.index or 0}",
                 "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
            value = float(result.stdout.strip())
            self.peak_mib = max(self.peak_mib or 0, value)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    def loop(self):
        while not self.stop_event.wait(0.5):
            self.sample()

    def __enter__(self):
        if self.device.type == "cuda" and shutil.which("nvidia-smi"):
            self.sample()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join(timeout=6)
            self.sample()


def load(config, device):
    if config["method"] == "bicubique":
        return None, "sans poids"
    path = ROOT / config["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Poids absents : {path}. Entraîner la méthode avant de l'utiliser.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    for key in ("method", "scale", "channels", "patch"):
        if saved[key] != config[key]:
            raise ValueError(f"Le checkpoint et la configuration diffèrent : {key}.")
    for key in (("timesteps",) if config["method"] == "diffusion" else ("blocks",)):
        if saved[key] != config[key]:
            raise ValueError(f"Architecture différente : {key}.")
    model = build(config).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, file_hash(path)


@torch.inference_mode()
def predict(model, lr, config):
    scale = config["scale"]
    if model is None:
        return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0, 1)
    tile, margin = config["tile_lr"], config["tile_overlap"]
    _, _, height, width = lr.shape
    # Une image à la fois, sortie assemblée sur CPU ; seule une tuile occupe le GPU.
    if lr.shape[0] != 1:
        raise ValueError("L'inférence par tuiles attend une seule image.")
    output = torch.empty((1, 3, height * scale, width * scale), device="cpu")
    generator = torch.Generator(device=lr.device).manual_seed(config["seed"])
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            bottom, right = min(top + tile, height), min(left + tile, width)
            y0, x0 = max(0, top - margin), max(0, left - margin)
            y1, x1 = min(height, bottom + margin), min(width, right + margin)
            patch = lr[:, :, y0:y1, x0:x1]
            if config["method"] == "diffusion":
                restored = model.sample(patch, config["sampling_steps"], generator)
            else:
                restored = model(patch).clamp(0, 1)
            y, x = (top - y0) * scale, (left - x0) * scale
            output[:, :, top * scale:bottom * scale, left * scale:right * scale] = restored[
                :, :, y:y + (bottom - top) * scale, x:x + (right - left) * scale].cpu()
    return output
