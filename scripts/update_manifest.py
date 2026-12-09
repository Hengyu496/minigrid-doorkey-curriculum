"""Generate SHA256SUMS.txt from staged Git blobs or verify the staged manifest."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from project_paths import ARTIFACTS, REPOSITORY


def staged_files():
    tracked = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-files", "--stage", "-z"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    files = {}
    for entry in tracked.split(b"\0")[:-1]:
        metadata, path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.split()
        name = path.decode("utf-8")
        if stage != b"0":
            raise ValueError(f"Resolve the merge conflict before updating the manifest: {name}")
        if mode not in (b"100644", b"100755"):
            raise ValueError(f"Expected a regular project file in the index: {name}")
        if "\n" in name or "\r" in name:
            raise ValueError(f"A manifest path contains a line break: {name!r}")
        files[name] = oid
    return files


def blob_digest(batch, oid):
    batch.stdin.write(oid + b"\n")
    batch.stdin.flush()
    header = batch.stdout.readline().split()
    if len(header) != 3 or header[:2] != [oid, b"blob"]:
        raise ValueError(f"Git could not read the staged blob {oid.decode()}")
    remaining = int(header[2])
    digest = hashlib.sha256()
    while remaining:
        block = batch.stdout.read(min(remaining, 1024 * 1024))
        if not block:
            raise EOFError("Unexpected end of Git blob data")
        digest.update(block)
        remaining -= len(block)
    if batch.stdout.read(1) != b"\n":
        raise ValueError("Expected a newline after Git blob data")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the manifest in the Git index")
    args = parser.parse_args()
    manifest = ARTIFACTS / "SHA256SUMS.txt"
    files = staged_files()
    manifest_oid = files.pop(manifest.relative_to(REPOSITORY).as_posix(), None)
    if not files:
        raise SystemExit("No staged project files were found.")
    with subprocess.Popen(["git", "-C", str(REPOSITORY), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
        records = [f"{blob_digest(batch, files[name])}  {name}\n" for name in sorted(files)]
    expected = "".join(records).encode("utf-8")
    if args.check:
        if manifest_oid is None:
            raise SystemExit("The manifest is missing from the Git index.")
        staged = subprocess.check_output(["git", "-C", str(REPOSITORY), "cat-file", "blob", manifest_oid.decode()])
        if staged != expected:
            raise SystemExit("Staged manifest is out of date. Regenerate it and stage artifacts/SHA256SUMS.txt.")
        print("Staged manifest matches every staged project file.")
        return
    handle = NamedTemporaryFile(dir=manifest.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(expected)
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Updated {manifest.relative_to(REPOSITORY).as_posix()} ({len(records)} files).")


if __name__ == "__main__":
    main()
