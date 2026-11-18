"""Évaluation finale Set5/Set14 et figures ; aucune mesure de test pour sélectionner les poids."""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import statistics
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import psutil
import torch
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from src.donnees import image, pair
from src.inference import (
    ROOT,
    GPUMemoryMonitor,
    file_hash,
    load,
    predict,
    read_config,
    setup,
)
from src.metriques import Metrics

matplotlib.use("Agg")


@contextmanager
def rss_peak():
    process = psutil.Process()
    result = {"mib": process.memory_info().rss / 1024**2}
    stop = threading.Event()

    def sample():
        while not stop.wait(0.002):
            result["mib"] = max(result["mib"], process.memory_info().rss / 1024**2)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()
        result["mib"] = max(result["mib"], process.memory_info().rss / 1024**2)


def benchmark(model, lr, config, device):
    with GPUMemoryMonitor(device) as monitor:
        measured = _benchmark(model, lr, config, device)
    return (*measured, monitor.peak_mib)


def _benchmark(model, lr, config, device):
    if config["warmup"] < 1 or config["timing_repeats"] < 1:
        raise ValueError("Préchauffage et répétitions doivent être positifs.")
    for _ in range(config["warmup"]):
        predict(model, lr, config)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    with rss_peak() as memory:
        for _ in range(config["timing_repeats"]):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            restored = predict(model, lr, config)
            restored = restored.cpu()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append((time.perf_counter() - start) * 1000)
    allocated = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    reserved = torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None
    return restored[0], statistics.median(durations), memory["mib"], allocated, reserved


def comparison(lr, restored, hr, title, destination, box=None):
    reference = image(hr)
    bicubic = image(torch.nn.functional.interpolate(lr[None], size=hr.shape[-2:],
                          mode="bicubic", align_corners=False)[0])
    predicted = image(restored)
    if box is None:
        size = min(128, reference.width, reference.height)
        x, y = (reference.width - size) // 2, (reference.height - size) // 2
        box = [x, y, x + size, y + size]
    if (len(box) != 4 or box[0] < 0 or box[1] < 0 or box[2] > reference.width or
            box[3] > reference.height or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError("Coordonnées du zoom invalides.")
    figure, axes = plt.subplots(2, 3, figsize=(10, 7))
    for column, (content, label) in enumerate(zip((bicubic, predicted, reference),
                                                ("Bicubique", "Méthode évaluée", "Référence HR"))):
        axes[0, column].imshow(content)
        axes[0, column].set_title(label, fontsize=11)
        axes[1, column].imshow(content.crop(box), interpolation="nearest")
        axes[1, column].set_title("Zoom", fontsize=10)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle(title, wrap=True, fontsize=11, y=0.98)
    # Marges fixes : les titres restent séparés des images, y compris en PDF.
    figure.subplots_adjust(left=0.04, right=0.98, bottom=0.07, top=0.84,
                           wspace=0.18, hspace=0.32)
    figure.text(0.5, 0.02, f"Zone agrandie en pixels HR : {tuple(box)}",
                ha="center", fontsize=9)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
        plt.close(figure)
    return figure


def save_table(rows, path):
    # Remplacer uniquement les lignes correspondant aux expériences relancées.
    keys = {(r["method"], r["scale"], r["dataset"], r["device"]) for r in rows}
    old = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            old = [r for r in csv.DictReader(stream) if
                   (r["method"], int(r["scale"]), r["dataset"], r["device"]) not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(old + rows)
    partial.replace(path)


def evaluate(config_paths, requested):
    # Échouer avant toute écriture si un modèle demandé n'est pas disponible.
    configs = [read_config(p) for p in config_paths]
    for config in configs:
        if config["method"] != "bicubique" and not (ROOT / config["checkpoint"]).is_file():
            raise FileNotFoundError(f"Entraînement manquant : {config['checkpoint']}")
    metrics = Metrics()
    rows = []
    for config in configs:
        device = setup(config["seed"], requested)
        model, checkpoint_hash = load(config, device)
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        data_root = ROOT / config["data_root"]
        manifest = json.loads((data_root / "selection_test.json").read_text(encoding="utf-8"))
        for dataset, count in (("Set5", 5), ("Set14", 14)):
            files = sorted((data_root / dataset / "HR").glob("*.png"))
            if len(files) != count:
                raise ValueError(f"{dataset} : {count} images attendues, {len(files)} trouvées.")
            records = []
            for path in files:
                relative = path.relative_to(data_root).as_posix()
                digest = file_hash(path)
                if manifest["sha256"].get(relative) != digest:
                    raise ValueError(f"Image modifiée depuis le téléchargement : {relative}")
                with Image.open(path) as source:
                    lr, hr = pair(source.convert("RGB"), config["scale"])
                restored, duration, rss, allocated, reserved, gpu_total = benchmark(model, lr[None].to(device), config, device)
                values = metrics(restored, hr, config["scale"])
                values.update({"inference_ms": duration, "rss_peak_mib": rss,
                               "vram_peak_mib": allocated, "vram_reserved_mib": reserved,
                               "gpu_device_peak_mib": gpu_total})
                records.append(values)
                print(config["method"], dataset, path.name, values, flush=True)
                if f"{dataset}/{path.name}" in config["example_images"]:
                    stem = f"{config['method']}_{dataset}_{path.stem}_x{config['scale']}"
                    comparison(lr, restored, hr, stem, ROOT / "results/figures" / f"{stem}.png")
                    example = ROOT / "results/exemples" / f"{stem}.png"
                    example.parent.mkdir(parents=True, exist_ok=True)
                    image(restored).save(example)
            result = {"method": config["method"], "scale": config["scale"], "dataset": dataset, "images": count,
                      "psnr_db": statistics.mean(r["psnr_db"] for r in records),
                      "ssim": statistics.mean(r["ssim"] for r in records),
                      "lpips": statistics.mean(r["lpips"] for r in records),
                      "inference_ms": statistics.mean(r["inference_ms"] for r in records),
                      "rss_peak_mib": max(r["rss_peak_mib"] for r in records),
                      "vram_peak_mib": max(r["vram_peak_mib"] for r in records) if device.type == "cuda" else "",
                      "vram_reserved_mib": max(r["vram_reserved_mib"] for r in records) if device.type == "cuda" else "",
                      "gpu_device_peak_mib": max((r["gpu_device_peak_mib"] for r in records if r["gpu_device_peak_mib"] is not None), default=""),
                      "device": torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU {platform.machine()}",
                      "platform": platform.platform(), "torch": str(torch.__version__),
                      "cpu_model": platform.processor(),
                      "packages": json.dumps({p: importlib.metadata.version(p) for p in
                                   ("torchvision", "numpy", "Pillow", "scikit-image", "lpips")}, sort_keys=True),
                      "cpu_threads": torch.get_num_threads(), "seed": config["seed"],
                      "sampling_steps": config.get("sampling_steps", ""),
                      "warmup": config["warmup"], "timing_repeats": config["timing_repeats"],
                      "config_sha256": config_hash, "checkpoint_sha256": checkpoint_hash,
                      "test_source_revision": manifest["source_revision"],
                      "protocol": "RGB float32 [0,1]; shave=scale; SSIM gaussian 11 sigma1.5; LPIPS alex CPU; ms=mean(image medians); RSS=sampled process peak; VRAM=PyTorch peak; GPU=device total sampled 500ms + before/after; transfers output included"}
            rows.append(result)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_table(rows, ROOT / "results/metriques.csv")
    return rows


def catalogue(config_paths, requested):
    configs = [read_config(p) for p in config_paths]
    if not any(c["catalogue_cases"] for c in configs):
        raise ValueError("Aucun cas annoté. Inspecter les exemples puis renseigner catalogue_cases dans les configs.")
    destination = ROOT / "results/catalogue_hallucinations.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".tmp")
    try:
        with PdfPages(partial) as pdf:
            for config in configs:
                if not config["catalogue_cases"]:
                    continue
                device = setup(config["seed"], requested)
                model, _ = load(config, device)
                for case in config["catalogue_cases"]:
                    dataset, name = case["image"].split("/")
                    if dataset not in ("Set5", "Set14") or Path(name).name != name:
                        raise ValueError("Les cas doivent provenir de Set5 ou Set14.")
                    with Image.open(ROOT / config["data_root"] / dataset / "HR" / name) as source:
                        lr, hr = pair(source.convert("RGB"), config["scale"])
                    restored = predict(model, lr[None].to(device), config)[0].cpu()
                    title = f"{config['method']} x{config['scale']} - {case['image']}\n{case['category']} : {case['observation']}"
                    figure = comparison(lr, restored, hr, title, None, case["box"])
                    pdf.savefig(figure)
                    plt.close(figure)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--catalogue", action="store_true")
    args = parser.parse_args()
    if args.catalogue:
        catalogue(args.configs, args.device)
    else:
        evaluate(args.configs, args.device)


if __name__ == "__main__":
    main()
