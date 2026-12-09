# Maintaining the repository

The repository separates documentation (`docs/`), executable experiment scripts (`scripts/`), archived evidence (`artifacts/`) and demonstration videos (`videos/`). Keep generated verification outputs and additional runs in the ignored `reproduced/` directory. [Reproduction commands](reproduction.md)

## Updating documentation or scripts

Use a branch and review the change before committing. Commands below run from the repository root with Python 3.10 and Git installed. No experiment packages are needed for these checks.

```powershell
git switch -c chore/your-change
# Edit the intended files, then stage only those paths.
git add README.md docs/repository-guide.zh-CN.md
git diff --cached --stat
python scripts/update_manifest.py
git add artifacts/SHA256SUMS.txt
python scripts/update_manifest.py --check
python scripts/verify_package.py
python scripts/verify_results.py
git diff --cached --check
git commit -m "Describe the final change"
git push -u origin HEAD
```

Replace the example staging paths with the files you actually changed. Stage new files, edits and intentional deletions before generating the manifest. `update_manifest.py` hashes the file contents in the Git index and writes the new manifest to the working directory. Stage that manifest before running `--check`. The manifest itself is excluded from its own entries.

`update_manifest.py --check` compares the staged manifest with the file paths and contents in the index. `verify_package.py` reads the manifest and files from the working directory without requiring Git. It reports a mismatch if a listed file has further unstaged edits that change its hash. `verify_results.py` recomputes the reported paired gains from the original final-test CSVs. GitHub Actions runs all three checks on pushes and pull requests.

Regenerate checksums only after reviewing why files changed. A new checksum identifies a file's bytes; it does not establish that an experimental change is correct. Changes to training, evaluation or analysis logic need the corresponding experiment verification described in the reproduction guide.

## Preserving experiment provenance

The reported study consists of two methods × three training seeds, each with a one-million-transition budget. Keep its configuration, metadata, raw results and model checkpoints together. Additional experiments should use a fresh output directory and be described separately from the reported study.

The original training revision is preserved in `artifacts/source/minigrid-training.bundle`. Repository helper scripts have paths adapted to the public layout. The released checkpoints have a serialized metadata adaptation while retaining byte-identical policy and optimizer files. Preserve the existing public fingerprints and explain any later artifact change; avoid silently replacing checkpoints with newly trained models. [Checkpoint provenance](reproduction.md#public-checkpoint-provenance)

The course report and presentation are submitted separately and are not included in this public repository. Repository maintenance does not require restoring or editing them. An update to a course submission should be an explicit, separately reviewed change.
