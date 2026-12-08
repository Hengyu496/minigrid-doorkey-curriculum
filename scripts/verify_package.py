"""Verify the distributed experiment against SHA256SUMS.txt, without installing dependencies."""
import hashlib

from project_paths import ARTIFACTS, REPOSITORY


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify():
    records = (ARTIFACTS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    if not records:
        raise SystemExit("Empty checksum manifest")
    for record in records:
        expected, name = record.split("  ", maxsplit=1)
        path = REPOSITORY / name
        if not path.is_file() or file_digest(path) != expected:
            raise SystemExit(f"Missing or changed file: {name}")
    print(f"Verified {len(records)} project files.")


if __name__ == "__main__":
    verify()
