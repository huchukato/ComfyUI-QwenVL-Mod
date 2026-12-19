"""Install the right prebuilt llama-cpp-python wheel from JamePeng's releases.

Detects OS, Python version and CUDA level, then pip-installs the matching
wheel from https://github.com/JamePeng/llama-cpp-python/releases — the fork
that ships the Qwen-VL chat handlers this pack's GGUF nodes need. No source
build required.

Usage:
    python install_gguf_backend.py            # auto-detect and install
    python install_gguf_backend.py --cuda cu128   # force a CUDA tag
    python install_gguf_backend.py --dry-run      # print the pick, install nothing
"""

import argparse
import json
import platform
import re
import subprocess
import sys
import urllib.request

RELEASES_API = "https://api.github.com/repos/JamePeng/llama-cpp-python/releases?per_page=100"
# Highest tag first; a wheel needs driver/runtime >= its CUDA level.
CUDA_TAGS = ["cu132", "cu131", "cu130", "cu128", "cu126", "cu124"]


def python_tag():
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def detect_os():
    system = platform.system()
    if system == "Darwin":
        if platform.machine() != "arm64":
            return None, "macOS Intel is not covered by JamePeng wheels (Apple Silicon only)"
        return "macos", None
    if system == "Windows":
        return "win", None
    if system == "Linux":
        return "linux", None
    return None, f"unsupported OS: {system}"


def detect_cuda_major_minor():
    """Return (major, minor) from torch, falling back to nvidia-smi driver max."""
    try:
        import torch
        if torch.version.cuda:
            return tuple(int(x) for x in torch.version.cuda.split(".")[:2]), "torch"
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi"], text=True, stderr=subprocess.DEVNULL
        )
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2))), "nvidia-smi (driver max)"
    except Exception:
        pass
    return None, None


def pick_cuda_tag(major_minor):
    if not major_minor:
        return None
    want = f"cu{major_minor[0]}{major_minor[1]}"
    if want in CUDA_TAGS:
        return want
    # Wheel CUDA must be <= runtime CUDA; pick the highest tag not above it.
    target = major_minor[0] * 100 + major_minor[1]
    candidates = sorted(
        (int(t[2:]) for t in CUDA_TAGS), reverse=True
    )
    for c in candidates:
        if c <= target:
            return f"cu{c}"
    return None


def fetch_releases():
    req = urllib.request.Request(RELEASES_API, headers={"User-Agent": "qwenvl-mod"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def find_wheel(releases, os_key, py_tag, cuda_tag):
    """Return (tag_name, asset) for the newest release matching os+cuda+python."""
    platform_suffix = {
        "linux": "linux_x86_64",
        "win": "win_amd64",
        "macos": "arm64",
    }[os_key]
    for rel in releases:  # API returns newest first
        tag = rel["tag_name"]
        if "Metal" not in tag and cuda_tag:
            if f"-{cuda_tag}-{os_key}-" not in tag:
                continue
        elif "Metal" in tag:
            if os_key != "macos" or "Metal-macos" not in tag:
                continue
        else:
            continue
        for a in rel["assets"]:
            if py_tag in a["name"] and platform_suffix in a["name"]:
                return tag, a
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cuda", help="force a CUDA tag, e.g. cu128")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py_tag = python_tag()
    os_key, os_err = detect_os()
    if os_err:
        print(f"[GGUF install] {os_err} — falling back to PyPI (source build).")
        os_key = None

    cuda_tag = args.cuda
    if not cuda_tag and os_key in ("linux", "win"):
        mm, src = detect_cuda_major_minor()
        cuda_tag = pick_cuda_tag(mm)
        if cuda_tag:
            print(f"[GGUF install] CUDA detected via {src}: {mm} -> {cuda_tag}")
        else:
            print("[GGUF install] no CUDA detected — PyPI llama-cpp-python will build from source.")
            cuda_tag = None

    if os_key and (os_key == "macos" or cuda_tag):
        print(f"[GGUF install] fetching JamePeng releases for {os_key} / {py_tag} / {cuda_tag or 'Metal'}...")
        tag, asset = find_wheel(fetch_releases(), os_key, py_tag, cuda_tag)
        if not asset:
            print(f"[GGUF install] no prebuilt wheel for {os_key}/{py_tag}/{cuda_tag or 'Metal'}.")
            print("  -> pip install llama-cpp-python  (source build, needs cmake+compiler)")
            sys.exit(1)
        url = asset["browser_download_url"]
        print(f"[GGUF install] {tag} -> {asset['name']}")
        if args.dry_run:
            print(f"[GGUF install] dry run: pip install {url}")
            return
        subprocess.check_call([sys.executable, "-m", "pip", "install", url])
    else:
        print("[GGUF install] installing CPU wheel from PyPI (may build from source)...")
        if not args.dry_run:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "llama-cpp-python"])

    try:
        import llama_cpp
        print(f"[GGUF install] OK — llama_cpp {getattr(llama_cpp, '__version__', '?')} installed.")
    except ImportError:
        print("[GGUF install] installed but `import llama_cpp` still fails — check CUDA/driver match.")


if __name__ == "__main__":
    main()
