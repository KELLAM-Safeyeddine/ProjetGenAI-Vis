"""Télécharge les HR sur disque, sans charger DIV2K en mémoire."""
import argparse
import hashlib
import io
import json
import random
import shutil
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
MIRROR_REVISION = "7c7ec3ce2d21e61e9791b4756920d08f8fd8ea46"
MIRROR = f"https://huggingface.co/datasets/deepinv/DIV2K/resolve/{MIRROR_REVISION}/"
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


class RemoteZip(io.RawIOBase):
    """Lecture seekable par plages HTTP, tamponnée à 1 Mio par worker."""

    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("Position négative dans l'archive.")
        self.position = position
        return position

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.position)
        if length <= 0:
            return 0
        start, end = self.position, self.position + length - 1
        for attempt in range(3):
            try:
                request = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={start}-{end}", "User-Agent": "ProjetGenAI-Vis/1.0"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                        raise ValueError("Le serveur ne respecte pas la plage HTTP demandée.")
                    content = response.read(length)
                if len(content) != length:
                    raise OSError("Plage HTTP incomplète.")
                buffer[:length] = content
                self.position += length
                return length
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)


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
    url = BASE + archive_name
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        size = int(response.headers["Content-Length"])
    with (io.BufferedReader(RemoteZip(url, size), buffer_size=1024 * 1024) as reader,
          zipfile.ZipFile(reader) as archive):
        authoritative = {name: (archive.getinfo(f"{archive_name[:-4]}/{name}").CRC,
                                archive.getinfo(f"{archive_name[:-4]}/{name}").file_size)
                         for name in expected}
    # Vérifier aussi les images déjà présentes après une interruption.
    for name in sorted(expected - set(missing)):
        crc = 0
        with (target / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
        if (crc, (target / name).stat().st_size) != authoritative[name]:
            raise ValueError(f"Image locale différente de l'archive officielle : {target / name}")
    url = MIRROR + archive_name
    local = threading.local()
    archives = []
    lock = threading.Lock()

    def extract(name):
        if not hasattr(local, "archive"):
            reader = io.BufferedReader(RemoteZip(url, size), buffer_size=1024 * 1024)
            local.archive = zipfile.ZipFile(reader)
            with lock:
                archives.append((local.archive, reader))
        partial = target / (name + ".part")
        try:
            member = f"{archive_name[:-4]}/{name}"
            info = local.archive.getinfo(member)
            if (info.CRC, info.file_size) != authoritative[name]:
                raise ValueError(f"Le miroir diffère de l'archive officielle pour {name}.")
            with local.archive.open(member) as source, partial.open("wb") as output:
                # ZipExtFile vérifie également le CRC de chaque image extraite.
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.replace(target / name)
            return name
        finally:
            partial.unlink(missing_ok=True)

    print(f"{split} : lecture HTTP des {len(missing)} images sélectionnées, 4 workers.", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            for index, _ in enumerate(executor.map(extract, missing), start=1):
                if index % 25 == 0 or index == len(missing):
                    print(f"{split} : {index}/{len(missing)} images extraites.", flush=True)
    finally:
        for archive, reader in archives:
            archive.close()
            reader.close()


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
                    "source": BASE, "mirror": MIRROR,
                    "sha256": {p.relative_to(args.root).as_posix(): sha256(p) for p in files}}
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
