"""Build build/collector.zip containing only src/lambda_function.py.

Usage (from the repo root):  python scripts/package.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "lambda_function.py"
TARGET = ROOT / "build" / "collector.zip"


def main() -> None:
    TARGET.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(TARGET, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SOURCE, arcname="lambda_function.py")
    print(f"Built {TARGET} ({TARGET.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
