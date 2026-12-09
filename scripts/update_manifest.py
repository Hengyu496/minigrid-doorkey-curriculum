"""Regenerate or check SHA256SUMS.txt for every Git-tracked project file."""

import argparse
import hashlib
import subprocess

from project_paths import ARTIFACTS, REPOSITORY


def manifest_contents():
    tracked = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-files", "-z"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    manifest = (ARTIFACTS / "SHA256SUMS.txt").relative_to(REPOSITORY).as_posix()
    paths = sorted(path.decode("utf-8") for path in tracked.split(b"\0") if path)
    records = []
    for name in paths:
        if name == manifest:
            continue
        if "\n" in name or "\r" in name:
            raise ValueError(f"A manifest path contains a line break: {name!r}")
        path = REPOSITORY / name
        if not path.is_file():
            raise ValueError(f"Tracked file is missing: {name}. Stage intentional deletions first.")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        records.append(f"{digest.hexdigest()}  {name}\n")
    if not records:
        raise ValueError("No tracked project files were found.")
    return "".join(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without changing the manifest")
    args = parser.parse_args()
    manifest = ARTIFACTS / "SHA256SUMS.txt"
    expected = manifest_contents().encode("utf-8")
    if args.check:
        if not manifest.is_file() or manifest.read_bytes() != expected:
            raise SystemExit("Manifest is out of date. Review and stage changes, then run python scripts/update_manifest.py.")
        print("Manifest covers every tracked project file and matches its current bytes.")
        return
    temporary = manifest.with_suffix(".txt.tmp")
    temporary.write_bytes(expected)
    temporary.replace(manifest)
    count = len(expected.splitlines())
    print(f"Updated {manifest.relative_to(REPOSITORY).as_posix()} ({count} files).")


if __name__ == "__main__":
    main()
