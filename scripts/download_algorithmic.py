#!/usr/bin/env python3
"""Download Frontier-CS algorithmic problems on demand.

The repository intentionally does not carry the multi-gigabyte problem set. This
script downloads a GitHub source archive and extracts only algorithmic/problems.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from arex_eval.data import download, extract_tar, extract_zip, sha256 as file_sha256  # noqa: E402

DEFAULT_REPO = "FrontierCS/Frontier-CS"
# Parent of the v1.1 scoring change (FrontierCS/Frontier-CS#197).
DEFAULT_REF = "e6ef46eb4848d99c3c88505d0084284b291bba76"


def download_algorithmic(
    *,
    repo: str = DEFAULT_REPO,
    ref: str = DEFAULT_REF,
    url: str = "",
    archive: Path | None = None,
    sha256: str = "",
    destination: Path = ROOT / "data" / "algorithmic",
) -> Path:
    url = url or f"https://github.com/{repo}/archive/{ref}.tar.gz"
    if archive is None:
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        archive = ROOT / ".cache" / f"frontier-cs-{key}.tar.gz"
    if archive.exists():
        if sha256 and file_sha256(archive) != sha256.lower():
            raise ValueError(f"sha256 mismatch for {archive}")
    else:
        print(f"downloading {url}")
        partial = archive.with_name(archive.name + ".part")
        download(url, partial, sha256)
        partial.replace(archive)
    prefix = f"{repo.split('/')[-1]}-{ref.replace('/', '-')}/algorithmic/problems/"
    destination = destination / "problems"
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if "/algorithmic/problems/" in n]
            if not names:
                raise ValueError("archive does not contain algorithmic/problems")
            first = names[0].split("/algorithmic/problems/")[0] + "/algorithmic/problems/"
            extract_zip(archive, destination, prefix=first)
    else:
        extract_tar(archive, destination, prefix=prefix)
    print(f"algorithmic problems ready at {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--url", default="")
    parser.add_argument("--archive", type=Path, help="Local archive (default: cache by URL)")
    parser.add_argument("--sha256", default="")
    parser.add_argument("--destination", type=Path, default=ROOT / "data" / "algorithmic")
    ns = parser.parse_args()
    download_algorithmic(
        repo=ns.repo,
        ref=ns.ref,
        url=ns.url,
        archive=ns.archive,
        sha256=ns.sha256,
        destination=ns.destination,
    )


if __name__ == "__main__":
    main()
