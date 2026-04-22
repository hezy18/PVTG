#!/usr/bin/env python3
"""Download specific subdirectories from a Hugging Face repo into a local tree."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download selected Hugging Face repo subdirectories recursively.",
    )
    parser.add_argument("repo_id")
    parser.add_argument("subdirs", nargs="+", help="Repo-relative subdirectories to download recursively")
    parser.add_argument("--repo-type", default="dataset", choices=("model", "dataset", "space"))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir", type=Path, default=Path("."))
    parser.add_argument("--max-workers", type=int, default=4)
    return parser.parse_args()


def _entry_path(entry) -> str | None:
    if hasattr(entry, "path"):
        return entry.path
    if isinstance(entry, dict):
        return entry.get("path")
    return None


def _entry_type(entry) -> str | None:
    if hasattr(entry, "type"):
        return entry.type
    if isinstance(entry, dict):
        return entry.get("type")
    return None


def _is_repo_file(entry) -> bool:
    entry_type = _entry_type(entry)
    if entry_type is not None:
        return entry_type == "file"
    return entry.__class__.__name__ == "RepoFile"


def _is_repo_folder(entry) -> bool:
    entry_type = _entry_type(entry)
    if entry_type is not None:
        return entry_type == "folder"
    return entry.__class__.__name__ == "RepoFolder"


def collect_files(api: HfApi, repo_id: str, repo_type: str, revision: str, subdirs: list[str]) -> list[str]:
    files: list[str] = []
    for subdir in subdirs:
        print(f"[list] {subdir}")
        pending = [subdir]
        while pending:
            current = pending.pop()
            for entry in api.list_repo_tree(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=revision,
                path_in_repo=current,
                recursive=False,
                token=True,
            ):
                path = _entry_path(entry)
                if not path:
                    continue
                if _is_repo_file(entry):
                    files.append(path)
                elif _is_repo_folder(entry):
                    pending.append(path)
    return sorted(set(files))


def download_one(repo_id: str, repo_type: str, revision: str, local_dir: Path, path: str) -> str:
    hf_hub_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        filename=path,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=True,
    )
    return path


def main() -> None:
    args = parse_args()
    api = HfApi()
    files = collect_files(api, args.repo_id, args.repo_type, args.revision, args.subdirs)
    if not files:
        raise SystemExit("No files matched the requested subdirectories.")

    print(f"[download] files={len(files)}")
    args.local_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        for index, path in enumerate(
            executor.map(
                lambda file_path: download_one(
                    args.repo_id,
                    args.repo_type,
                    args.revision,
                    args.local_dir,
                    file_path,
                ),
                files,
            ),
            start=1,
        ):
            print(f"[{index}/{len(files)}] {path}")


if __name__ == "__main__":
    main()
