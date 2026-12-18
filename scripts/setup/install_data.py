"""
PokéScanner — Download + install the data bundles

Reads configs/data_sources.json, downloads each bundle (after asking), verifies
its SHA-256, extracts it into data/ and removes the zip. Re-running is safe:
installed bundles are skipped unless the published checksum changed.

Sources: any direct HTTPS link (Hugging Face, GitHub Releases, Dropbox ?dl=1, S3, …)
with resume support, or a Google Drive share link (via gdown).

Usage:
  py scripts/setup/install_data.py                  # core bundle (asks before downloading)
  py scripts/setup/install_data.py --training       # core + optional training bundle
  py scripts/setup/install_data.py --test           # core + unseen-stream test set
  py scripts/setup/install_data.py --yes            # no prompt (CI / scripted installs)
  py scripts/setup/install_data.py --force          # reinstall even if up to date
  py scripts/setup/install_data.py path/to/bundle.zip [...]   # install local zip(s), no download
"""
import os
import sys
import json
import shutil
import getpass
import hashlib
import argparse
import zipfile
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "data_sources.json"
DATA_DIR = PROJECT_ROOT / "data"
DIST_DIR = PROJECT_ROOT / "dist"
LOCAL_SEARCH = [DIST_DIR, PROJECT_ROOT, Path.home() / "Downloads"]
CHUNK = 1 << 20
HF_HOSTS = ("huggingface.co", "hf.co")


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def _marker(name: str) -> Path:
    return DATA_DIR / f".bundle-{name}.json"


def _installed_sha(name: str):
    try:
        return json.loads(_marker(name).read_text())["sha256"]
    except (OSError, ValueError, KeyError):
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK * 8):
            h.update(chunk)
            done += len(chunk)
            print(f"\r    verifying… {done * 100 // max(total, 1):3d}%", end="", flush=True)
    print()
    return h.hexdigest()


def _confirm(question: str) -> bool:
    try:
        return input(f"  {question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


class _AuthRequired(Exception):
    pass


def _is_hf(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return any(host == h or host.endswith("." + h) for h in HF_HOSTS)


def _hf_token():
    """Saved Hugging Face token (HF_TOKEN env var or `hf auth login`), if any."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
        return get_token()
    except ImportError:
        return None


def _hf_login(interactive: bool):
    """Ask for a token once, save it like `hf auth login` does, and return it."""
    if not interactive:
        return None
    print("\n  This data is in a private Hugging Face dataset.")
    print("  1. Make sure the maintainer added your Hugging Face account to the organization.")
    print("  2. Create a token (type: Read) at https://huggingface.co/settings/tokens")
    token = getpass.getpass("  3. Paste the token here (input is hidden): ").strip()
    if not token:
        return None
    try:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
        print("  ✓ Logged in; the token is saved for future runs.")
    except ImportError:
        pass  # still usable for this run
    except Exception as e:
        print(f"  ✗ Token rejected: {e}")
        return None
    return token


def _download_http(url: str, dest: Path, expected_size: int, token=None) -> None:
    import requests
    from tqdm import tqdm

    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    if token:
        # requests drops this header on redirects to other hosts (HF's signed CDN URLs)
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
        if r.status_code == 416:  # already complete
            part.replace(dest)
            return
        if r.status_code in (401, 403):
            raise _AuthRequired(r.status_code)
        r.raise_for_status()
        if have and r.status_code != 206:  # server ignored Range → restart
            have = 0
        total = int(r.headers.get("Content-Length", 0)) + have or expected_size or None
        ctype = r.headers.get("Content-Type", "")
        if "text/html" in ctype:
            raise RuntimeError(
                "Server returned a web page, not a file. Use a direct-download link "
                "(Hugging Face '/resolve/main/…', GitHub release asset, Dropbox '?dl=1')."
            )
        with open(part, "ab" if have else "wb") as f, tqdm(
            total=total, initial=have, unit="B", unit_scale=True, unit_divisor=1024,
            desc=f"    {dest.name}", ncols=90,
        ) as bar:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                bar.update(len(chunk))
    part.replace(dest)


def _download_gdrive(url: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        raise SystemExit("  ✗ Google Drive links need gdown: pip install gdown")
    out = gdown.download(url, str(dest), quiet=False, fuzzy=True, resume=True)
    if not out:
        raise RuntimeError(
            "Google Drive refused the download (often a 24 h quota on popular large files). "
            "Retry later, or host the bundle on Hugging Face / GitHub Releases."
        )


def download(url: str, dest: Path, expected_size: int, interactive: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "drive.google.com" in url or "docs.google.com" in url:
        _download_gdrive(url, dest)
        return
    if not _is_hf(url):
        try:
            _download_http(url, dest, expected_size)
        except _AuthRequired as e:
            raise RuntimeError(f"The server refused the download (HTTP {e}). Is the link public?")
        return
    try:
        _download_http(url, dest, expected_size, _hf_token())
        return
    except _AuthRequired:
        pass
    token = _hf_login(interactive)
    try:
        if token:
            _download_http(url, dest, expected_size, token)
            return
    except _AuthRequired:
        pass
    raise RuntimeError(
        "No access to this private Hugging Face dataset. Ask the maintainer to add your account "
        "to the organization, then log in with:  hf auth login   (or re-run setup and paste a token)."
    )


def extract(zip_path: Path) -> int:
    root = PROJECT_ROOT.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for m in members:
            target = (root / m.filename).resolve()
            if not m.filename.startswith("data/") or root not in target.parents:
                raise SystemExit(f"  ✗ Refusing unexpected archive entry: {m.filename}")
        for i, m in enumerate(members, 1):
            zf.extract(m, root)
            if i % 2000 == 0 or i == len(members):
                print(f"\r    extracting… {i:,}/{len(members):,}", end="", flush=True)
    print()
    return len(members)


def _find_local(filename: str):
    for d in LOCAL_SEARCH:
        p = d / filename
        if p.is_file():
            return p
    return None


def install_bundle(name: str, spec: dict, args) -> bool:
    filename = spec["file"]
    sha = spec.get("sha256") or ""
    size = int(spec.get("size_bytes") or 0)
    label = f"{name} bundle ({spec.get('description', filename)})"

    if not args.force and sha and _installed_sha(name) == sha:
        print(f"  ✓ {label}: already installed and up to date")
        return True
    if not args.force and not sha and _marker(name).exists():
        print(f"  ✓ {label}: already installed")
        return True
    check = spec.get("check")
    if not args.force and not _marker(name).exists() and check and (PROJECT_ROOT / check).exists():
        print(f"  ✓ {label}: data already present ({check}); use --force to reinstall")
        return True
    if _installed_sha(name) and sha and _installed_sha(name) != sha:
        print(f"  ↻ {label}: a newer version is published")

    zip_path = _find_local(filename)
    downloaded = False
    if zip_path:
        print(f"  • Using local {zip_path}")
    else:
        url = (spec.get("url") or "").strip()
        if not url:
            print(f"  ✗ {label}: no download URL configured in {CONFIG_PATH.relative_to(PROJECT_ROOT)}")
            print(f"    Ask the maintainer for {filename} and put it in dist/, then re-run.")
            return False

        need = int(size * 2.1) if size else 0  # zip + extracted copy
        free = shutil.disk_usage(PROJECT_ROOT).free
        print(f"\n  Setup will download the {label}: {_gb(size) if size else 'unknown size'}"
              f"  (needs ~{_gb(need)} free during install, you have {_gb(free)})")
        if need and free < need:
            print("  ✗ Not enough disk space.")
            return False
        if not (args.yes or _confirm("Download now?")):
            print("  Skipped.")
            return False

        zip_path = DIST_DIR / filename
        try:
            download(url, zip_path, size, interactive=not args.yes)
        except Exception as e:  # network errors, auth, HTML pages: report, don't traceback
            print(f"\n  ✗ Download failed: {e}")
            print("    Re-run setup to retry; finished parts of the download are kept.")
            return False
        downloaded = True

    if size and zip_path.stat().st_size != size:
        print(f"  ✗ Size mismatch: got {zip_path.stat().st_size:,} bytes, expected {size:,}.")
        if downloaded:
            print("    Re-run to resume / retry the download.")
        return False
    actual = _sha256(zip_path) if sha else ""
    if sha and actual != sha:
        print("  ✗ Checksum mismatch: the file is corrupt or a different version.")
        if downloaded:
            zip_path.unlink(missing_ok=True)
            print("    Deleted it; re-run to download again.")
        return False

    n = extract(zip_path)
    _marker(name).write_text(json.dumps({"file": filename, "sha256": sha or actual}, indent=2))
    print(f"  ✓ {label}: {n:,} files installed")

    if downloaded and not args.keep_zip:
        zip_path.unlink(missing_ok=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and install PokéScanner data bundles")
    parser.add_argument("zips", nargs="*", help="Install these local zip files instead of downloading")
    parser.add_argument("--training", action="store_true", help="Also install the optional training bundle")
    parser.add_argument("--test", action="store_true", help="Also install the unseen-stream test set (data/test_unseen)")
    parser.add_argument("--yes", "-y", action="store_true", help="Don't ask before downloading")
    parser.add_argument("--force", action="store_true", help="Reinstall even if already up to date")
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded zips in dist/")
    args = parser.parse_args()

    if args.zips:
        for z in map(Path, args.zips):
            if not z.is_file():
                print(f"  ✗ Not found: {z}")
                return 1
            print(f"  Extracting {z.name}")
            print(f"  ✓ {extract(z):,} files installed")
        return 0

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for name, spec in config["bundles"].items():
        if spec.get("required"):
            if not install_bundle(name, spec, args):
                print("\n  ✗ Required data is not installed; the scanner cannot run without it.")
                return 1
        elif getattr(args, name, False):
            install_bundle(name, spec, args)

    print("\n  Next: py scripts/setup/check_setup.py")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
