"""Entraînement sur DIV2K uniquement et sélection sur les 50 images de validation."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.donnees import Patches, seed_worker
from src.inference import ROOT, GPUMemoryMonitor, file_hash, read_config, setup
from src.modeles import Discriminator, build


def loader(dataset, config, training, device):
    generator = torch.Generator().manual_seed(config["seed"])
    return DataLoader(dataset, batch_size=config["batch_size"] if training else 1,
                      shuffle=training, num_workers=config["workers"],
                      pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
                      generator=generator, drop_last=False,
                      persistent_workers=config["workers"] > 0)


@torch.inference_mode()
def validate(model, batches, config, device):
    model.eval()
    values = []
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    for lr, hr in batches:
        lr, hr = lr.to(device), hr.to(device)
        prediction = (model.sample(lr, config["sampling_steps"], generator)
                      if config["method"] == "diffusion" else model(lr).clamp(0, 1))
        border = config["scale"]
        mse = (prediction[:, :, border:-border, border:-border] -
               hr[:, :, border:-border, border:-border]).square().mean()
        values.append(float(-10 * torch.log10(mse.clamp_min(1e-12))))
    return sum(values) / len(values)


def train(config, requested="auto"):
    device = setup(config["seed"], requested)
    with GPUMemoryMonitor(device) as monitor:
        return _train(config, requested, monitor)


def _train(config, requested, monitor):
    if config["method"] == "bicubique":
        raise ValueError("La référence bicubique ne nécessite pas d'entraînement.")
    device = setup(config["seed"], requested)
    data_root = ROOT / config["data_root"]
    training = Patches(data_root / "DIV2K/train/HR", config["scale"], config["patch"], config["repeats"])
    validation = Patches(data_root / "DIV2K/valid/HR", config["scale"], config["patch"], 5, False)
    if not 200 <= len(training.files) <= 400 or len(validation.files) != 50:
        raise ValueError("Il faut 200 à 400 images DIV2K train et exactement 50 valid.")
    manifest = json.loads((data_root / "selection_div2k.json").read_text(encoding="utf-8"))
    if ({p.stem for p in training.files} != {f"{i:04d}" for i in manifest["train"]} or
            {p.stem for p in validation.files} != {f"{i:04d}" for i in manifest["valid"]}):
        raise ValueError("Les images présentes ne correspondent pas au manifeste DIV2K.")
    for path in training.files + validation.files:
        relative = path.relative_to(data_root).as_posix()
        if manifest["sha256"].get(relative) != file_hash(path):
            raise ValueError(f"Image modifiée depuis le téléchargement : {relative}")
    train_batches = loader(training, config, True, device)
    valid_batches = loader(validation, config, False, device)
    model = build(config).to(device)
    if config["method"] == "gan" and config.get("initialize_from"):
        initial = torch.load(ROOT / config["initialize_from"], map_location="cpu", weights_only=True)
        if initial["config"]["method"] != "cnn" or initial["config"]["scale"] != config["scale"]:
            raise ValueError("Le GAN doit être initialisé par le CNN du même facteur.")
        model.load_state_dict(initial["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    discriminator = Discriminator(config.get("discriminator_channels", 24)).to(device) if config["method"] == "gan" else None
    disc_optimizer = (torch.optim.Adam(discriminator.parameters(), lr=config["learning_rate"])
                      if discriminator is not None else None)
    adversarial = nn.BCEWithLogitsLoss()
    mixed = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    path = ROOT / config["checkpoint"]
    path.parent.mkdir(parents=True, exist_ok=True)
    history = ROOT / "logs" / f"{config['method']}_x{config['scale']}.csv"
    history.parent.mkdir(parents=True, exist_ok=True)
    best = float("-inf")
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with history.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "loss", "validation_psnr_rgb", "elapsed_s", "vram_peak_mib", "gpu_device_peak_mib"])
        writer.writeheader()
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            total, seen = 0.0, 0
            for lr, hr in train_batches:
                lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if discriminator is not None:
                    disc_optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=mixed):
                        fake = model(lr)
                        real_logits, fake_logits = discriminator(hr), discriminator(fake.detach())
                        disc_loss = 0.5 * (adversarial(real_logits, torch.ones_like(real_logits)) +
                                           adversarial(fake_logits, torch.zeros_like(fake_logits)))
                    scaler.scale(disc_loss).backward()
                    scaler.step(disc_optimizer)
                    discriminator.requires_grad_(False)
                    with torch.autocast(device_type=device.type, enabled=mixed):
                        logits = discriminator(fake)
                        loss = F.l1_loss(fake, hr) + config["adversarial_weight"] * adversarial(logits, torch.ones_like(logits))
                else:
                    with torch.autocast(device_type=device.type, enabled=mixed):
                        loss = (model.loss(lr, hr) if config["method"] == "diffusion" else F.l1_loss(model(lr), hr))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                if discriminator is not None:
                    discriminator.requires_grad_(True)
                total += float(loss.detach()) * len(lr)
                seen += len(lr)
            score = validate(model, valid_batches, config, device)
            peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
            row = {"epoch": epoch, "loss": total / seen, "validation_psnr_rgb": score,
                   "elapsed_s": time.perf_counter() - started, "vram_peak_mib": peak,
                   "gpu_device_peak_mib": monitor.peak_mib}
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
            if score > best:
                best = score
                checkpoint = {"model": model.state_dict(), "config": config, "epoch": epoch,
                              "validation_psnr_rgb": score, "training": row, "data": manifest,
                              "torch": str(torch.__version__), "python": platform.python_version(),
                              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
                partial = path.with_suffix(".tmp")
                torch.save(checkpoint, partial)
                partial.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    train(read_config(args.config), args.device)


if __name__ == "__main__":
    main()
