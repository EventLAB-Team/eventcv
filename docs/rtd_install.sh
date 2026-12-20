#!/bin/sh
# Read the Docs install step (called from .readthedocs.yaml). Lives in a script because RTD
# wraps each `build.jobs` command in `/bin/sh -c '…'` and re-splits it, so any single quote in
# the YAML command breaks it — that silently failed every docs build from 2026-11-23 to 12-01.
set -eu

V=$(python -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')

# A release reaches RTD (merge to main, then the tag) before its wheels reach PyPI, so fall back
# to the newest published wheel rather than fail. `--only-binary` keeps pip from ever picking the
# sdist and compiling (~580 crates blows RTD's 15-minute limit).
python -m pip install --only-binary=eventcv "eventcv==$V" || {
    echo "WARNING: eventcv $V is not on PyPI yet; documenting the newest published wheel"
    python -m pip install --only-binary=eventcv eventcv
}
python -m pip install -r docs/requirements.txt
