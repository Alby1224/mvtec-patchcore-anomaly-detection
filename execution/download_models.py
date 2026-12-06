"""Download pre-built FP16 PatchCore Coreset memory banks from GitHub Releases.

Downloads `coreset_banks_fp16.zip` into `models/` when serialized `.pt` banks
are absent after a fresh repository clone.
"""

from pathlib import Path
import argparse
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_RELEASE_URL = (
    "https://github.com/Alby1224/mvtec-patchcore-anomaly-detection/"
    "releases/download/v1.0.0/coreset_banks_fp16.zip"
)

EXPECTED_BANKS = (
    "coreset_resnet_metal_nut.pt",
    "coreset_resnet_tile.pt",
    "coreset_resnet_transistor.pt",
    "coreset_swin_metal_nut.pt",
    "coreset_swin_tile.pt",
    "coreset_swin_transistor.pt",
)


def all_banks_present(models_dir: Path = MODELS_DIR) -> bool:
    """Return True if all six serialized Coreset banks exist locally."""
    return all((models_dir / name).is_file() for name in EXPECTED_BANKS)


def download_release_banks(
    url: str = DEFAULT_RELEASE_URL,
    models_dir: Path = MODELS_DIR,
    timeout: int = 120,
) -> bool:
    """Download and safely extract FP16 Coreset banks into `models_dir`.

    Returns True on success, False if the remote asset is unreachable.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "PatchCore-MVTec-Inspector/1.0"})

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_f:
        tmp_zip = Path(tmp_f.name)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_zip, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                safe_name = Path(member.filename).name
                if not safe_name.startswith("coreset_") or not safe_name.endswith(".pt"):
                    continue
                target_path = models_dir / safe_name
                with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 256)
                        if not chunk:
                            break
                        dst.write(chunk)

        return all_banks_present(models_dir)
    except (urllib.error.URLError, urllib.error.HTTPError, zipfile.BadZipFile, OSError):
        return False
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Download FP16 PatchCore Coreset memory banks.")
    parser.add_argument("--url", default=DEFAULT_RELEASE_URL, help="GitHub Release asset URL.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = parser.parse_args()

    if all_banks_present() and not args.force:
        print(f"All 6 Coreset banks already present in {MODELS_DIR}.")
        return 0

    print(f"Downloading FP16 Coreset bundle from {args.url} ...")
    ok = download_release_banks(url=args.url)
    if ok:
        print(f"Successfully extracted Coreset banks into {MODELS_DIR}.")
        return 0

    print(
        "Could not download Release bundle. You can rebuild local banks from MVTec AD images via:\n"
        "  python execution/build_coreset_banks.py",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
