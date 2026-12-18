"""Step 1 runner: download official Sitadel docs and Bronze CSVs for the target department."""

import argparse
from pathlib import Path
import sys

import pandas as pd

# Allow running directly as: .\.venv\Scripts\python.exe scripts/01_download_bronze.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProjectPaths, load_settings
from src.download import download_docs, download_sitadel_bronze


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Sitadel Bronze CSVs and docs.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    paths.ensure_dirs()
    settings = load_settings(paths.config_file)

    dep = settings.scope.department
    print(f"Target scope: department {dep} ({settings.scope.department_name})")

    print("\n1. Downloading official Ministry documentation -> docs/")
    for item in download_docs(settings, paths, force=args.force):
        status = "cached" if item.skipped else "downloaded"
        print(f"   - {item.name}: {item.size_bytes / 1024:.1f} KB ({status})")

    print(f"\n2. Downloading raw Sitadel CSVs (DEP_CODE={dep}) -> data/bronze/")
    bronze_files = download_sitadel_bronze(settings, paths, force=args.force)
    for item in bronze_files:
        status = "cached" if item.skipped else "downloaded"
        df = pd.read_csv(item.path, sep=";", dtype=str, low_memory=False)
        deps_found = sorted(df["DEP_CODE"].dropna().unique().tolist())
        print(
            f"   - {item.name}: {item.size_bytes / (1024 * 1024):.2f} MB | "
            f"{len(df):,} rows x {len(df.columns)} cols | DEP_CODE={deps_found} ({status})"
        )


if __name__ == "__main__":
    main()
