"""Extract the canonical 3-class Alzheimer_Split tree from a downloaded archive."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
PREFERRED_PREFIXES = (
    "Alzheimer_Split/Alzheimer_Split/",
    "Alzheimer_Split/",
    "",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_canonical_prefix(names: list[str]) -> str:
    images = [name for name in names if Path(name).suffix.lower() in IMAGE_SUFFIXES]
    for prefix in PREFERRED_PREFIXES:
        if all(any(name.startswith(f"{prefix}{split}/") for name in images) for split in SPLITS):
            return prefix
    raise SystemExit(
        "无法在压缩包中定位 train/val/test；请检查目录结构或手动解压到 data/raw/alzheimer_mri"
    )


def prepare_raw(archive: Path, output: Path, *, force: bool) -> None:
    if not archive.is_file():
        raise SystemExit(f"压缩包不存在：{archive}")
    if output.exists() and any(output.iterdir()):
        if not force:
            raise SystemExit(f"输出目录非空：{output}；确认后使用 --force")
        for name in SPLITS:
            shutil.rmtree(output / name, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    archive_hash = sha256_file(archive)
    print(f"archive_sha256={archive_hash}")
    extracted = 0
    csv_written = False
    with zipfile.ZipFile(archive) as zip_file:
        names = zip_file.namelist()
        prefix = find_canonical_prefix(names)
        print(f"canonical_prefix={prefix!r}")
        for info in zip_file.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            if name.lower().endswith(tuple(IMAGE_SUFFIXES)) and any(
                name.startswith(f"{prefix}{split}/") for split in SPLITS
            ):
                relative = name[len(prefix) :]
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(info) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                extracted += 1
            if name == "Alzheimer_Dataset_Details.csv":
                csv_name = "Alzheimer_Dataset_Details.csv"
                (output / csv_name).write_bytes(zip_file.read(info))
                csv_written = True
    for split in SPLITS:
        count = (
            sum(
                1
                for path in (output / split).rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if (output / split).exists()
            else 0
        )
        print(f"{split}={count}")
    print(f"images={extracted}")
    print(f"details_csv={csv_written}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="下载的 archive.zip")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/alzheimer_mri"),
        help="解压目标目录",
    )
    parser.add_argument(
        "--expected-sha256",
        help="可选：核对压缩包 SHA-256",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="允许替换输出目录中已有的 train/val/test",
    )
    args = parser.parse_args()
    if args.expected_sha256:
        actual = sha256_file(args.archive)
        if actual.lower() != args.expected_sha256.lower():
            raise SystemExit(f"SHA-256 不匹配：期望 {args.expected_sha256}，实际 {actual}")
    prepare_raw(args.archive.resolve(), args.output.resolve(), force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
