"""Download the BrowseSafe-Bench dataset"""

import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


DATASET_URL = "https://huggingface.co/datasets/perplexity-ai/browsesafe-bench/resolve/main"
DATASET_FILES = ("train.parquet", "test.parquet")
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" 

# download parquet dataset from huggingface
def download_dataset(output_dir: Path = RAW_DATA_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_files = []

    for filename in DATASET_FILES:
        destination = output_dir / filename
        url = f"{DATASET_URL}/{filename}?download=true"
        temporary_path: Path | None = None

        try:
            with urlopen(url, timeout=60) as response:
                with tempfile.NamedTemporaryFile(
                    dir=output_dir,
                    prefix=f".{filename}.",
                    suffix=".part",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    shutil.copyfileobj(response, temporary_file)

            temporary_path.replace(destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        downloaded_files.append(destination)
        print(f"Saved {destination}")

    return downloaded_files


if __name__ == "__main__":
    download_dataset()