#!/usr/bin/env python3
"""Read the Docs checks for a release, run by the Publish workflow once `publish` has put the wheel
on PyPI. RTD documents the *published* wheel (docs/rtd_install.sh), so neither check can run on the
release PR beside the other package checks.

Usage:
    python scripts/rtd.py build     # reproduce RTD's build here, from the PyPI wheel
    python scripts/rtd.py publish   # have RTD rebuild `latest` + `stable`; needs RTD_TOKEN

Both fail loudly (exit 1) — a docs build that breaks must not go unnoticed again.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib.metadata import version as installed_version

import tomllib

API = "https://readthedocs.org/api/v3/projects/eventcv"


def release():
    with open("Cargo.toml", "rb") as f:
        return tomllib.load(f)["workspace"]["package"]["version"]


def poll(what, check, timeout, every=15):
    """Call `check` until it returns non-None, or fail after `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while (result := check()) is None:
        if time.monotonic() > deadline:
            sys.exit(f"::error::Timed out after {timeout}s waiting for {what}")
        time.sleep(every)
    return result


def wait_for_pypi(v):
    # PyPI's index lags the upload by a minute or so; without this the pinned install in
    # rtd_install.sh would fall back to the previous release and the check would prove nothing.
    def available():
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(
                [sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--no-cache-dir",
                 "--only-binary=:all:", "--dest", d, f"eventcv=={v}"],
                capture_output=True,
            )  # fmt: skip
        return True if r.returncode == 0 else None

    poll(f"eventcv {v} on PyPI", available, timeout=900, every=30)


def build(v):
    import yaml

    wait_for_pypi(v)
    with open(".readthedocs.yaml") as f:
        cfg = yaml.safe_load(f)
    for cmd in cfg["build"]["jobs"]["install"]:
        # Exactly how RTD runs a job command: wrapped in /bin/sh -c '…' and re-split, which is
        # why a single quote in .readthedocs.yaml breaks the build there but not in a shell.
        print(f"$ {cmd}", flush=True)
        subprocess.run(shlex.split(f"/bin/sh -c '{cmd}'"), check=True)
    if (got := installed_version("eventcv")) != v:
        sys.exit(f"::error::Docs installed eventcv {got}, expected {v}")
    docs = os.path.dirname(cfg["sphinx"]["configuration"])
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-T", "-b", "html", "-d", "_build/doctrees",
         "-D", "language=en", docs, "_build/html"],
        check=True,
    )  # fmt: skip


def publish(v):
    token = os.environ.get("RTD_TOKEN")
    if not token:
        sys.exit("::error::RTD_TOKEN secret is not set (readthedocs.org → Settings → API tokens)")

    def api(method, path):
        req = urllib.request.Request(
            API + path, method=method, headers={"Authorization": f"Token {token}"}
        )
        with urllib.request.urlopen(req) as r:
            body = r.read()
        return json.loads(body) if body else None

    # RTD only moves `stable` to a new tag when it syncs versions, which otherwise waits for the
    # next push to main — so the release would document the previous tag until then.
    api("POST", "/sync-versions/")
    poll(
        f"RTD stable -> v{v}",
        lambda: True if api("GET", "/versions/stable/")["ref"] == f"v{v}" else None,
        timeout=600,
    )

    builds = {}
    for slug in ("latest", "stable"):
        b = api("POST", f"/versions/{slug}/builds/")["build"]
        builds[slug] = b["id"] if isinstance(b, dict) else int(b)

    failed = []
    for slug, bid in builds.items():
        url = f"https://app.readthedocs.org/projects/eventcv/builds/{bid}/"
        print(f"{slug}: {url}", flush=True)

        def finished(bid=bid):
            b = api("GET", f"/builds/{bid}/")
            return b if b["state"]["code"] in ("finished", "cancelled") else None

        b = poll(f"RTD {slug} build {bid}", finished, timeout=1500)
        if not b["success"]:
            failed.append(f"{slug} ({url}): {b.get('error') or b['state']['code']}")
    if failed:
        sys.exit("::error::Read the Docs build failed: " + "; ".join(failed))
    print(f"Read the Docs: latest and stable built eventcv {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["build", "publish"])
    {"build": build, "publish": publish}[parser.parse_args().action](release())
