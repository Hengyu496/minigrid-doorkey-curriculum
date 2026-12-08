"""Paths shared by the reproduction scripts, independent of the working directory."""

from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
ARTIFACTS = REPOSITORY / "artifacts"
REPRODUCED = REPOSITORY / "reproduced"
CONFIG = Path(__file__).with_name("config.json")
