"""
Download the Kaggle phishing email dataset into Data/ (no Kaggle account needed).

Usage (from the repo root): python3 src/download_data.py
Works on macOS, Linux and Windows; standard library only.
"""

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/naserabdullahalam/phishing-email-dataset"
DATA_DIR = Path(__file__).resolve().parent.parent / "Data"
FILES = ["CEAS_08.csv", "Nazario.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv", "Enron.csv", "Ling.csv"]


def missing_files() -> list[str]:
    return [f for f in FILES if not (DATA_DIR / f).is_file()]


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request) as response, dest.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def main() -> None:
    if not missing_files():
        print(f"All dataset files already in {DATA_DIR}, nothing to do.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "dataset.zip"
        print("Downloading dataset (~80 MB)...")
        download(URL, zip_path)

        print(f"Extracting to {DATA_DIR}...")
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                name = Path(member.filename).name  # flatten; ignore any directories
                if member.is_dir() or not name.endswith(".csv"):
                    continue
                with archive.open(member) as src, (DATA_DIR / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    if missing := missing_files():
        sys.exit(f"Missing after extraction: {', '.join(missing)}")
    print("Done. Next: python3 src/prepare_data.py")


if __name__ == "__main__":
    main()
