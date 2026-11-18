"""Télécharge les HR sur disque, sans charger DIV2K en mémoire."""
import argparse
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
REVISION = "8f6dd8c1d20cb7e8792a7177b4f6fd677633f598"
BENCHMARK = f"https://raw.githubusercontent.com/jbhuang0604/SelfExSR/{REVISION}/data"


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ProjetGenAI-Vis/1.0"})
    print(f"Téléchargement : {url}", flush=True)
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def div2k(root, split, ids):
    target = root / "DIV2K" / split / "HR"
    target.mkdir(parents=True, exist_ok=True)
    expected = {f"{i:04d}.png" for i in ids}
    extras = {p.name for p in target.iterdir()} - expected
    if extras:
        raise ValueError(f"Sélection différente dans {target}. Utiliser un dossier de données vide.")
    missing = [name for name in sorted(expected) if not (target / name).is_file()]
    if not missing:
        return
    archive_name = f"DIV2K_{'train' if split == 'train' else 'valid'}_HR.zip"
    archive_path = root / ".cache" / archive_name
    download(BASE + archive_name, archive_path)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for name in missing:
                member = f"{archive_name[:-4]}/{name}"
                partial = target / (name + ".part")
                try:
                    with archive.open(member) as source, partial.open("wb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    partial.replace(target / name)
                finally:
                    partial.unlink(missing_ok=True)
    finally:
        archive_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--train-images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=["all", "div2k", "test"], default="all")
    args = parser.parse_args()
    if not 200 <= args.train_images <= 400:
        parser.error("--train-images doit être compris entre 200 et 400.")
    rng = random.Random(args.seed)
    train = sorted(rng.sample(range(1, 801), args.train_images))
    valid = sorted(rng.sample(range(801, 901), 50))
    if args.only in ("all", "div2k"):
        div2k(args.root, "train", train)
        div2k(args.root, "valid", valid)
        files = sorted((args.root / "DIV2K").glob("*/HR/*.png"))
        manifest = {"seed": args.seed, "train": train, "valid": valid,
                    "source": BASE, "sha256": {p.relative_to(args.root).as_posix(): sha256(p) for p in files}}
        (args.root / "selection_div2k.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
    if args.only in ("all", "test"):
        for dataset, count in (("Set5", 5), ("Set14", 14)):
            for index in range(1, count + 1):
                # HR du facteur 2 : même référence pour comparer x2 et x4 après modcrop.
                name = f"img_{index:03d}_SRF_2_HR.png"
                destination = args.root / dataset / "HR" / f"{index:03d}.png"
                if not destination.exists():
                    download(f"{BENCHMARK}/{dataset}/image_SRF_2/{name}", destination)
        files = sorted(args.root.glob("Set*/HR/*.png"))
        (args.root / "selection_test.json").write_text(json.dumps({
            "source_revision": REVISION,
            "sha256": {p.relative_to(args.root).as_posix(): sha256(p) for p in files}}, indent=2), encoding="utf-8")
    print("Téléchargement terminé. Images et manifestes locaux exclus de Git.")


if __name__ == "__main__":
    main()
