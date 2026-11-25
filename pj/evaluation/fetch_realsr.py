"""Download the author's RealSR V3 archive in resumable, checked HTTP ranges."""

import gzip
import hashlib
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath


URL = "https://drive.usercontent.google.com/download?id=17ZMjo-zwFouxnm_aFM6CUHBwgRrLZqIM&export=download&confirm=t"
SIZE = 3955657064
CHUNK = 2 * 1024 * 1024
WORKERS = 12


def fetch_part(directory: Path, start: int) -> Path:
    end = min(start + CHUNK, SIZE) - 1
    path = directory / f"{start:012d}.bin"
    if path.is_file() and path.stat().st_size == end - start + 1:
        return path
    temporary = path.with_suffix(".part")
    for attempt in range(4):
        try:
            result = subprocess.run(
                ["curl.exe", "--silent", "--show-error", "--fail", "--location",
                 "--connect-timeout", "12", "--max-time", "75", "--range", f"{start}-{end}",
                 "--max-filesize", str(end - start + 1), "--output", str(temporary),
                 "--write-out", "%{http_code}|%header{content-range}", URL],
                capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode or result.stdout.strip() != f"206|bytes {start}-{end}/{SIZE}":
                raise ValueError(f"Range {start}-{end} failed: {result.stderr.strip() or result.stdout.strip()}")
            if temporary.stat().st_size != end - start + 1:
                raise ValueError(f"Incomplete HTTP range at offset {start}")
            temporary.replace(path)
            return path
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable retry state")


def download(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "RealSR(V3).tar.gz"
    if archive.exists():
        with archive.open("rb") as handle:
            valid_header = handle.read(2) == b"\x1f\x8b"
        if archive.stat().st_size != SIZE or not valid_header:
            raise ValueError(f"Existing archive failed length or header check: {archive}")
        print(f"Archive already present: {archive}", flush=True)
        return archive
    parts = directory / "download_parts_2m"
    parts.mkdir(exist_ok=True)
    starts = range(0, SIZE, CHUNK)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_part, parts, start) for start in starts]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count == 1 or count % 12 == 0 or count == len(futures):
                print(f"Verified ranges: {count}/{len(futures)} ({count / len(futures):.1%})", flush=True)
    digest = hashlib.sha256()
    partial = directory / "RealSR(V3).assembled.part"
    with partial.open("wb") as handle:
        for start in starts:
            with (parts / f"{start:012d}.bin").open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    handle.write(block)
                    digest.update(block)
    with partial.open("rb") as handle:
        valid_header = handle.read(2) == b"\x1f\x8b"
    if partial.stat().st_size != SIZE or not valid_header:
        raise ValueError("Assembled archive failed length or gzip header check")
    partial.rename(archive)
    (directory / "RealSR_V3.sha256").write_text(f"{digest.hexdigest()}  {archive.name}\n", encoding="utf-8")
    print(f"Archive ready: {archive}", flush=True)
    return archive


def extract_x2(archive: Path, destination: Path) -> None:
    if destination.is_dir():
        print(f"Extracted dataset already present: {destination}", flush=True)
        return
    staging = destination.with_name(f"{destination.name}.extracting-{time.time_ns()}")
    staging.mkdir()
    counts = {split: {camera: 0 for camera in ("canon", "nikon")} for split in ("train", "test")}
    with gzip.open(archive, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.suffix.lower() != ".png" or path.parent.name.lower() not in {"x2", "2"}:
                    continue
                parents = {part.lower() for part in path.parts[:-1]}
                splits = parents & counts.keys()
                cameras = parents & {"canon", "nikon"}
                if len(splits) != 1 or len(cameras) != 1:
                    continue
                tar.extract(member, path=staging, filter="data")
                counts[splits.pop()][cameras.pop()] += 1
        # Reach gzip EOF so Python checks the archive's CRC and uncompressed length.
        while stream.read(1024 * 1024):
            pass
    if not all(all(cameras.values()) for cameras in counts.values()):
        raise ValueError(f"Missing expected train or test images: {counts}")
    staging.rename(destination)
    print(f"Extracted x2 PNG files: {counts}", flush=True)


def main() -> None:
    directory = Path(__file__).resolve().parent / "data"
    archive = download(directory)
    extract_x2(archive, directory / "RealSR_V3_x2")


if __name__ == "__main__":
    main()
