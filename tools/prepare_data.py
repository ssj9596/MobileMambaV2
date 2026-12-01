"""Download and prepare the datasets used by MobileMambaV2. Run from the release root."""

import argparse
import fcntl
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
ARCHIVES = {
    "coco": [
        (f"{COCO}/zips/train2017.zip", 19336861798),
        (f"{COCO}/zips/val2017.zip", 815585330),
        (f"{COCO}/annotations/annotations_trainval2017.zip", 252907541),
    ],
    "ade20k": [
        (
            "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip",
            967382037,
        ),
    ],
    "metaworld": [
        (
            "https://dl.fbaipublicfiles.com/eai-vc/mujoco_vil_datasets/metaworld-expert-v1.0.zip",
            9553187836,
        ),
    ],
}
FOLDERS = {
    "coco": "coco",
    "ade20k": "ade/ADEChallengeData2016",
    "metaworld": "metaworld-expert-v1.0",
    "imagenet": "imagenet",
}
# Uncompressed sizes of the five canonical pickle members in the CortexBench ZIP.
DEMO_SIZES = {
    "assembly-v2-goal-observable.pickle": 2463025103,
    "bin-picking-v2-goal-observable.pickle": 2463112535,
    "button-press-topdown-v2-goal-observable.pickle": 2463112535,
    "drawer-open-v2-goal-observable.pickle": 2463112535,
    "hammer-v2-goal-observable.pickle": 2463025103,
}
IMAGENET_SIZES = {"train": 1281167, "val": 50000}


def download(url, path):
    result = subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--show-error",
            "--retry",
            "3",
            "--continue-at",
            "-",
            "--output",
            str(path),
            url,
        ],
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Download failed for {path.name} (curl {result.returncode}). Rerun to resume."
        )


def archive(url, size, cache):
    path = cache / url.rsplit("/", 1)[-1]

    def valid(candidate):
        return candidate.stat().st_size == size and is_zipfile(candidate)

    if path.exists():
        if not valid(path):
            raise ValueError(f"Incomplete or unexpected archive: {path}")
        return path
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and valid(path):
            return path
        partial = path.with_suffix(".zip.part")
        if not partial.exists() or partial.stat().st_size < size:
            download(url, partial)
        if not valid(partial):
            raise ValueError(
                f"Invalid download: {partial}. Remove the damaged partial file and rerun."
            )
        partial.replace(path)
    return path


def extract(dataset, path, dest):
    # Select the release layout explicitly. CortexBench's archive also contains
    # a duplicate tree with the publisher's original directory prefix.
    with ZipFile(path) as bundle:
        for entry in bundle.infolist():
            parts = Path(entry.filename).parts
            if (
                entry.is_dir()
                or not parts
                or ".." in parts
                or Path(entry.filename).is_absolute()
            ):
                continue
            if dataset == "coco":
                if len(parts) != 2:
                    continue
                group, name = parts
                if not (
                    (group in ("train2017", "val2017") and name.endswith(".jpg"))
                    or (
                        group == "annotations"
                        and name
                        in ("instances_train2017.json", "instances_val2017.json")
                    )
                ):
                    continue
                relative = parts
            elif dataset == "ade20k":
                if parts[0] != "ADEChallengeData2016" or len(parts) < 2:
                    continue
                relative = parts[1:]
            else:
                if (
                    len(parts) != 2
                    or parts[0] != FOLDERS["metaworld"]
                    or parts[1] not in DEMO_SIZES
                ):
                    continue
                relative = parts[1:]
            target = dest.joinpath(*relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)


def check_zip_dataset(dataset, dest):
    if dataset == "coco":
        for split, count in (("train2017", 118287), ("val2017", 5000)):
            with (dest / "annotations" / f"instances_{split}.json").open() as source:
                annotations = json.load(source)
            names = {x["file_name"] for x in annotations["images"]}
            files = {p.name for p in (dest / split).glob("*.jpg")}
            if len(names) != count or names != files or not annotations["annotations"]:
                raise ValueError(
                    f"Images and instance annotations disagree in {dest / split}"
                )
            del annotations
    elif dataset == "ade20k":
        for split, count in (("training", 20210), ("validation", 2000)):
            images = {p.stem for p in (dest / "images" / split).glob("*.jpg")}
            masks = {p.stem for p in (dest / "annotations" / split).glob("*.png")}
            if len(images) != count or images != masks:
                raise ValueError(f"Images and masks disagree in {dest}, split {split}")
    else:
        for name, size in DEMO_SIZES.items():
            if (dest / name).stat().st_size != size:
                raise ValueError(
                    f"Unexpected size for CortexBench demonstration: {dest / name}"
                )


def check_lmdb(path, expected):
    import lmdb
    from PIL import Image

    if not path.exists():
        raise FileNotFoundError(path)
    with (
        lmdb.open(
            str(path), subdir=path.is_dir(), readonly=True, lock=False, readahead=False
        ) as db,
        db.begin() as txn,
    ):
        count = pickle.loads(txn.get(b"__len__"))
        keys = pickle.loads(txn.get(b"__keys__"))
        if count != expected or len(keys) != count:
            raise ValueError(f"{path}: expected {expected} records, found {count}")
        for index in (0, count // 2, count - 1):
            image, label = pickle.loads(txn.get(keys[index]))
            if not 0 <= int(label) < 1000:
                raise ValueError(f"Invalid ImageNet label {label} in {path}")
            with Image.open(io.BytesIO(image)) as sample:
                sample.verify()


def imagenet_archive(cache, filename, variable, md5):
    from torchvision.datasets.utils import check_md5

    path = cache / filename
    if path.is_file():
        return path
    url = os.environ.get(variable)
    if not url:
        raise FileNotFoundError(
            f"Missing {path}. Obtain the official ILSVRC 2012 files from "
            "https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php "
            f"and supply --archives DIR, or set {variable} to your authorized HTTPS URL."
        )
    if not url.startswith("https://"):
        raise ValueError(f"{variable} must be an authorized HTTPS URL.")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f".{filename}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.is_file():
            partial = cache / f"{filename}.part"
            if not partial.is_file() or not check_md5(partial, md5):
                download(url, partial)
            if not check_md5(partial, md5):
                raise ValueError(
                    f"Checksum mismatch: {partial}. Remove the damaged partial file and rerun."
                )
            partial.replace(path)
    return path


def prepare_imagenet(dest, cache):
    from torchvision.datasets import ImageFolder, ImageNet
    from torchvision.datasets.imagenet import ARCHIVE_META

    sys.path.insert(0, str(ROOT))
    from data.lmdb_dataset import folder2lmdb

    dest.mkdir(parents=True, exist_ok=True)
    for split, count in IMAGENET_SIZES.items():
        db = dest / f"{split}.lmdb"
        if db.exists():
            check_lmdb(db, count)
            continue
        raw = dest / split
        with TemporaryDirectory(prefix=f".{split}-", dir=dest) as temp:
            stage = Path(temp)
            if raw.is_dir():
                images = ImageFolder(raw)
                (stage / split).symlink_to(raw.resolve(), target_is_directory=True)
            else:
                for item in ("devkit", split):
                    filename, md5 = ARCHIVE_META[item]
                    source = imagenet_archive(
                        cache, filename, f"IMAGENET_{item.upper()}_URL", md5
                    )
                    (stage / filename).symlink_to(source.resolve())
                images = ImageNet(str(stage), split=split)
            if len(images) != count or len(images.classes) != 1000:
                raise ValueError(
                    f"ImageNet {split}: expected {count} images in 1,000 classes"
                )
            del images
            folder2lmdb(str(stage), split)
            staged_db = stage / db.name
            check_lmdb(staged_db, count)
            staged_db.rename(db)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=FOLDERS)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "data",
        help="Parent of the dataset directories",
    )
    parser.add_argument(
        "--archives",
        type=Path,
        help="ZIP cache or directory containing licensed ImageNet tar files",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify a prepared dataset without downloading or writing",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    dest = root / FOLDERS[args.dataset]
    cache = args.archives.resolve() if args.archives else root / ".downloads"
    if args.check:
        if args.dataset == "imagenet":
            for split, count in IMAGENET_SIZES.items():
                check_lmdb(dest / f"{split}.lmdb", count)
        else:
            check_zip_dataset(args.dataset, dest)
    else:
        root.mkdir(parents=True, exist_ok=True)
        with (root / f".prepare-{args.dataset}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.dataset == "imagenet":
                prepare_imagenet(dest, cache)
            elif dest.exists():
                check_zip_dataset(args.dataset, dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(
                    prefix=f".{dest.name}-", dir=dest.parent
                ) as temp:
                    staging = Path(temp) / "contents"
                    staging.mkdir()
                    for url, size in ARCHIVES[args.dataset]:
                        extract(args.dataset, archive(url, size, cache), staging)
                    check_zip_dataset(args.dataset, staging)
                    staging.rename(dest)
    print(f"Ready: {dest}")


if __name__ == "__main__":
    main()
