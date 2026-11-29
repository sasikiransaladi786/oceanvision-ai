
import argparse
import shutil
import yaml

from pathlib import Path
from collections import Counter


FISH_CLASSES = set(range(11))
REMOVE_CLASSES = {11}
SPLITS = ["train", "valid", "test"]


def prepare_dataset(source: Path, target: Path):

    source = source.resolve()
    target = target.resolve()

    if not source.is_dir():
        raise FileNotFoundError(
            f"Source dataset not found: {source}"
        )

    if target == source or source in target.parents:
        raise ValueError(
            "Target must be outside the source dataset."
        )

    if target.exists():
        raise FileExistsError(
            f"Target already exists: {target}. "
            "Choose a new output directory."
        )

    # Validate source directory structure
    for split in SPLITS:
        for folder in ["images", "labels"]:
            required_path = source / split / folder

            if not required_path.is_dir():
                raise FileNotFoundError(
                    f"Missing directory: {required_path}"
                )

    total_stats = Counter()

    print("=" * 55)
    print("OceanVision AI - Dataset Preparation")
    print("=" * 55)
    print(f"Source: {source}")
    print(f"Target: {target}")

    for split in SPLITS:

        src_images = source / split / "images"
        src_labels = source / split / "labels"

        dst_images = target / split / "images"
        dst_labels = target / split / "labels"

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        stats = Counter()

        # Copy original images
        for image in src_images.iterdir():

            if image.is_file():
                shutil.copy2(
                    image,
                    dst_images / image.name
                )

                stats["images"] += 1

        # Remap segmentation annotations
        for label_file in src_labels.glob("*.txt"):

            new_lines = []

            for line in label_file.read_text(
                encoding="utf-8"
            ).splitlines():

                if not line.strip():
                    continue

                parts = line.split()
                class_id = int(float(parts[0]))

                # Remove artifact annotations
                if class_id in REMOVE_CLASSES:

                    stats["removed"] += 1
                    continue

                # Consolidate fish classes
                if class_id in FISH_CLASSES:

                    # Preserve polygon coordinates
                    parts[0] = "0"

                    new_lines.append(
                        " ".join(parts)
                    )

                    stats["fish"] += 1

                else:
                    raise ValueError(
                        f"Unexpected class {class_id} "
                        f"in {label_file}"
                    )

            output_file = (
                dst_labels / label_file.name
            )

            output_file.write_text(
                "\n".join(new_lines),
                encoding="utf-8"
            )

            if not new_lines:
                stats["empty_labels"] += 1

        total_stats.update(stats)

        print(f"\n{split.upper()}")
        print("-" * 30)

        for key, value in stats.items():
            print(f"{key}: {value}")

    # Generate YOLO dataset configuration
    config = {
        "path": target.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["fish"]
    }

    config_path = target / "data.yaml"

    with config_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    print("\n" + "=" * 55)
    print("TOTAL DATASET STATISTICS")
    print("=" * 55)

    for key, value in total_stats.items():
        print(f"{key}: {value}")

    print("\nDataset successfully created!")
    print(f"Configuration: {config_path}")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Prepare the OceanVision AI "
            "fish segmentation dataset"
        )
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the original Peixos Fish dataset"
    )

    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Output path for the cleaned dataset"
    )

    args = parser.parse_args()

    prepare_dataset(
        args.source,
        args.target
    )


if __name__ == "__main__":
    main()
