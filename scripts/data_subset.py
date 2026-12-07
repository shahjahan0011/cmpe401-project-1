"""Build a fixed train-only subset while preserving the official evaluation splits."""
from pathlib import Path
from random import Random

import yaml


def training_subset(dataset: str, count: int, seed: int) -> tuple[Path, list[str]]:
    from ultralytics.data.utils import check_det_dataset

    source = check_det_dataset(dataset)
    root = source["path"]
    train = Path(source["train"])
    filenames = sorted(path.relative_to(root).as_posix() for path in train.glob("*.jpg"))
    if count < 1 or count > len(filenames):
        raise ValueError(f"Requested {count} training images from {len(filenames)} available in {train}")

    selected = sorted(Random(seed).sample(filenames, count))
    stem = f"train_subset_{count}_seed{seed}"
    manifest = root / f"{stem}.txt"
    manifest.write_text("".join(f"./{name}\n" for name in selected))
    descriptor = root / f"{stem}.yaml"
    descriptor.write_text(yaml.safe_dump({
        "path": str(root),
        "train": manifest.name,
        "val": source["val"],
        "test": source["test"],
        "names": source["names"],
    }))
    return descriptor, selected
