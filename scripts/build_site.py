"""Build the public site: the in-browser bench at the root, the docs beside it.

    pip install -e ".[docs]" build
    python scripts/build_site.py            # writes site/
    python -m http.server -d site 8000

The bench runs this repository's wetware wheel in the browser with Pyodide.
Pyodide and its NumPy and h5py builds are downloaded once, checked against
their SHA-256 and served from the site itself.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

from wetware import Culture
from wetware.bench import Bench

ROOT = Path(__file__).resolve().parents[1]
PYODIDE = "314.0.8"
NPM = f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE}.tgz"
NPM_SHA256 = "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"]
PACKAGES = ["numpy", "h5py", "pkgconfig"]


def fetch(url: str, sha256: str, cache: Path) -> bytes:
    """Download ``url`` (or reuse the cached copy) and verify its hash."""
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "wetware-site-build"})
        with urllib.request.urlopen(req) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        path.unlink()
        raise SystemExit(f"checksum mismatch for {url}")
    return data


def add_pyodide(out: Path, cache: Path) -> None:
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(fetch(NPM, NPM_SHA256, cache))) as tar:
        read = {
            n: tar.extractfile(f"package/{n}").read()  # type: ignore[union-attr]
            for n in [*CORE, "pyodide-lock.json"]
        }
    for name in CORE:
        (out / name).write_bytes(read[name])
    lock = json.loads(read["pyodide-lock.json"])
    lock["packages"] = {k: lock["packages"][k] for k in PACKAGES}
    (out / "pyodide-lock.json").write_text(json.dumps(lock))
    for pkg in lock["packages"].values():
        (out / pkg["file_name"]).write_bytes(fetch(CDN + pkg["file_name"], pkg["sha256"], cache))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "site")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache" / "site")
    ap.add_argument("--no-docs", action="store_true", help="skip mkdocs, for a quick rebuild")
    a = ap.parse_args()
    out = a.out.resolve()
    a.cache.mkdir(parents=True, exist_ok=True)

    if out.exists():
        shutil.rmtree(out)
    if a.no_docs:
        out.mkdir(parents=True)
    else:
        subprocess.run(
            [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(out)],
            cwd=ROOT,
            check=True,
        )
    shutil.copytree(ROOT / "web", out, dirs_exist_ok=True)
    static = ROOT / "src" / "wetware" / "static"
    for name in ("bench.css", "bench.js"):
        shutil.copy(static / name, out)
    shutil.copytree(static / "fonts", out / "fonts")

    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(ROOT)], check=True
    )
    wheel = next(out.glob("wetware-*.whl"))
    (out / "manifest.json").write_text(json.dumps({"wheel": wheel.name}))

    # A few seconds recorded by the same code, shown while the browser loads Python.
    bench = Bench(Culture(n_neurons=1000, seed=42))
    bench.listen(LISTEN)
    (out / "intro.json").write_text(json.dumps([bench.step() for _ in range(40)]))
    add_pyodide(out / "pyodide", a.cache)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {out} ({size:.0f} MB)")


#: Electrode shown on the screen first; matches `listen` in bench.js.
LISTEN = 19

if __name__ == "__main__":
    main()
