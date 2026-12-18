"""Bronze-layer downloaders for official Sitadel data and Ministry documentation."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import httpx

from src.config import ProjectPaths, Settings

USER_AGENT = "buddimm-sitadel-case-study/0.1 (public open-data analysis)"
REQUEST_DELAY_SECONDS = 0.5


@dataclass(frozen=True)
class DownloadResult:
    """Summary of a single downloaded (or cached) artifact."""

    name: str
    url: str
    path: Path
    size_bytes: int
    skipped: bool


def download_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    params: dict[str, str] | None = None,
    force: bool = False,
) -> DownloadResult:
    """Stream a remote file to disk, skipping if already cached unless force=True."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    full_url = str(httpx.URL(url, params=params))

    if dest.exists() and dest.stat().st_size > 0 and not force:
        return DownloadResult(
            name=dest.name,
            url=full_url,
            path=dest,
            size_bytes=dest.stat().st_size,
            skipped=True,
        )

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, params=params) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=65_536):
                handle.write(chunk)

    tmp_path.replace(dest)
    time.sleep(REQUEST_DELAY_SECONDS)

    return DownloadResult(
        name=dest.name,
        url=full_url,
        path=dest,
        size_bytes=dest.stat().st_size,
        skipped=False,
    )


def download_docs(
    settings: Settings,
    paths: ProjectPaths,
    force: bool = False,
) -> list[DownloadResult]:
    """Download the official Ministry presentation note and column dictionaries."""
    targets = [
        (str(settings.sources.ministry_note_pdf), paths.docs_dir / "note_presentation_sitadel.pdf"),
        (str(settings.sources.dict_logements_xls), paths.docs_dir / "dictionnaire_logements.xls"),
        (str(settings.sources.dict_locaux_xls), paths.docs_dir / "dictionnaire_locaux.xls"),
    ]
    results: list[DownloadResult] = []
    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(60.0),
    ) as client:
        for url, dest in targets:
            results.append(download_file(client, url, dest, force=force))
    return results


def download_sitadel_bronze(
    settings: Settings,
    paths: ProjectPaths,
    force: bool = False,
) -> list[DownloadResult]:
    """Download raw Sitadel CSVs filtered server-side by DEP_CODE into data/bronze/."""
    dep = settings.scope.department
    params = {"DEP_CODE": f"eq:{dep}"}

    targets = [
        (str(settings.sources.sitadel_logements_csv), paths.bronze_dir / f"sitadel_{dep}_logements.csv"),
        (str(settings.sources.sitadel_locaux_csv), paths.bronze_dir / f"sitadel_{dep}_locaux.csv"),
    ]

    results: list[DownloadResult] = []
    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(120.0),
    ) as client:
        for url, dest in targets:
            results.append(download_file(client, url, dest, params=params, force=force))

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "department": dep,
        "department_name": settings.scope.department_name,
        "dataset_page": str(settings.sources.dataset_page),
        "files": [
            {
                "name": item.name,
                "url": item.url,
                "size_bytes": item.size_bytes,
                "skipped_cached": item.skipped,
            }
            for item in results
        ],
    }
    manifest_path = paths.bronze_dir / f"bronze_manifest_{dep}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return results
