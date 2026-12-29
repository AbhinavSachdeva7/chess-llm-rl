"""Unified GPU dependency installer for Google Colab and terminal GPU hosts (Lightning/RunPod/etc.).

Preserves the host's preinstalled Python, PyTorch, and CUDA stack via base-version host
constraints while resolving Unsloth, Gemma 4, Qwen3, TRL, flash-linear-attention, and Kev
into one verified compatible environment. Run from repo root: `python scripts/setup_gpu_env.py`.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

# Verified mutually compatible bounds (live PyPI Dec 2026):
# - unsloth 2026.12.17 / unsloth_zoo 2026.12.14: transformers<=5.27.1, trl<=1.20.0, datasets<=5.2.0
# - kev (jaredpalmer/kev): transformers>=5.17,<6, peft>=0.21, accelerate>=1.15
# - trl 1.20.0: transformers!=5.25.0, datasets>=4.7.0
# - flash-linear-attention 0.6.2: transformers>=5.6.2,<6 (pure-Python Triton wheel)
# Unsloth & unsloth_zoo are installed --no-deps after these deps so xformers cannot overwrite host torch.
RESOLVED_CORE_PACKAGES: list[str] = [
    "transformers>=5.17.0,<=5.27.1,!=5.25.0",
    "trl>=0.28.0,<=1.20.0",
    "datasets>=4.7.0,<=5.2.0",
    "peft>=0.21.0",
    "accelerate>=1.15.0",
    "bitsandbytes>=0.45.5",
    "timm>=1.0.0",
    "torchao>=0.13.0",
    "cut-cross-entropy",
    "einops",
    "sentencepiece>=0.2.0",
    "protobuf",
    "hf_transfer",
    "diffusers",
    "typer>=0.19.0,<0.29",
    "rich",
    "json5>=0.9.25",
    "nest-asyncio",
    "structlog>=24.1.0",
    "click>=8.0",
    "flash-linear-attention>=0.6.2",
    "python-chess>=1.11",
    "wandb>=0.18",
    "pyyaml>=6.0",
    "pydantic>=2.0",
    "pytest>=8.0",
]

UNSLOTH_PACKAGES: list[str] = [
    "unsloth>=2026.12.0",
    "unsloth_zoo>=2026.12.0",
]

CUDA_HOST_PINS: tuple[str, ...] = ("torch", "torchvision", "torchaudio", "triton")
COLAB_EXTRA_PINS: tuple[str, ...] = ("numpy", "pillow")


def default_host_pins() -> tuple[str, ...]:
    """Always pin CUDA/Torch binaries; also pin numpy/pillow inside Colab's live kernel."""
    if any(k.startswith("COLAB_") for k in os.environ):
        return CUDA_HOST_PINS + COLAB_EXTRA_PINS
    return CUDA_HOST_PINS


def strip_local_version(ver: str) -> str:
    """Strip PEP 440 local build tags (e.g. '2.10.0+cu128' -> '2.10.0') for PyPI constraints."""
    return ver.split("+", 1)[0]


def torchcodec_spec_for_torch(torch_version: str) -> str:
    """Return the torchcodec version spec matching the host's torch major.minor version.
    https://github.com/unslothai/notebooks/blob/main/nb/Gemma4_(E4B)-Text.ipynb
    """
    parts = strip_local_version(torch_version).split(".")
    try:
        major_minor = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        return "torchcodec"
    mapping = {
        (2, 7): "torchcodec==0.5.*",
        (2, 8): "torchcodec==0.7.*",
        (2, 9): "torchcodec==0.9.*",
        (2, 10): "torchcodec==0.10.*",
        (2, 11): "torchcodec>=0.11.0,<0.12.0",
    }
    if major_minor in mapping:
        return mapping[major_minor]
    return "torchcodec>=0.12.0" if major_minor >= (2, 12) else "torchcodec"


def installed_version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def write_host_constraints(path: Path, packages: tuple[str, ...] | None = None) -> dict[str, str]:
    """Pin preinstalled host packages (base version) so uv/pip never overwrites CUDA binaries."""
    pkgs = default_host_pins() if packages is None else packages
    pinned: dict[str, str] = {}
    lines: list[str] = []
    for pkg in pkgs:
        ver = installed_version(pkg)
        if ver is not None:
            base = strip_local_version(ver)
            pinned[pkg] = base
            lines.append(f"{pkg}=={base}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return pinned


def in_virtualenv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))


def _run(cmd: list[str], check: bool = True) -> int:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def _uv_install_base() -> list[str]:
    if shutil.which("uv") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"])
    base = ["uv", "pip", "install"]
    if in_virtualenv():
        base.extend(["--python", sys.executable])
    else:
        base.append("--system")
    return base


def verify_environment(expected_torch: str | None = None) -> dict[str, str]:
    """Import every required library in order and verify host torch was not overwritten."""
    if expected_torch is not None:
        now_torch = installed_version("torch")
        if now_torch != expected_torch:
            raise RuntimeError(
                f"Host torch changed from {expected_torch} to {now_torch}! "
                "Restart runtime and re-run with host constraints."
            )

    # Unsloth must be imported before transformers/trl/peft for clean patching.
    required_modules = [
        "torch",
        "unsloth",
        "transformers",
        "tokenizers",
        "huggingface_hub",
        "trl",
        "peft",
        "accelerate",
        "bitsandbytes",
        "timm",
        "fla",
        "kev.checkpoint",
        "chess",
        "chess_rl",
    ]
    versions: dict[str, str] = {}
    for mod in required_modules:
        importlib.import_module(mod)
        dist = mod.split(".")[0]
        versions[mod] = installed_version(dist) or "imported"

    from kev.checkpoint import Checkpoint  # noqa: F401
    from trl import GRPOConfig, GRPOTrainer  # noqa: F401
    from unsloth import FastLanguageModel, FastModel  # noqa: F401

    print("\n=== Verified GPU Environment ===")
    print(f"Python: {sys.version.split()[0]} ({'venv' if in_virtualenv() else 'system'})")
    for k, v in versions.items():
        print(f"  {k:<18} {v}")
    return versions


def install_all(repo_root: Path, skip_verify: bool = False) -> None:
    torch_before = installed_version("torch")
    if torch_before is None:
        raise RuntimeError(
            "PyTorch is not preinstalled in this environment. Install a CUDA-matched PyTorch "
            "wheel for your host first, then re-run scripts/setup_gpu_env.py."
        )

    uv_base = _uv_install_base()
    with tempfile.TemporaryDirectory() as tmpdir:
        constraints = Path(tmpdir) / "host_constraints.txt"
        pinned = write_host_constraints(constraints)
        print("Pinned host binaries:", pinned)

        # 1) Resolve all core + Unsloth runtime deps together without touching host torch.
        pkgs = [*RESOLVED_CORE_PACKAGES, torchcodec_spec_for_torch(torch_before)]
        _run(uv_base + ["-c", str(constraints), *pkgs])

    # 2) Install Unsloth & Unsloth-Zoo --no-deps so xformers cannot force a torch upgrade.
    _run(uv_base + ["--no-deps", *UNSLOTH_PACKAGES])

    # 3) Optional Unsloth kernel helper (best-effort; installs host-matched kernels).
    if shutil.which("unsloth"):
        _run(["unsloth", "install-kernels"], check=False)

    # 4) Optional prebuilt-only causal-conv1d wheel if unsloth install-kernels didn't install it.
    if installed_version("causal-conv1d") is None:
        rc = _run(
            [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "causal-conv1d"],
            check=False,
        )
        if rc != 0:
            print("[info] No prebuilt causal-conv1d wheel on PyPI; flash-linear-attention Triton kernels remain active.")

    # 5) Install Kev --no-deps so its pyproject pins (torch<2.9, numpy>=2.5.3, py>=3.12)
    # do not conflict with host PyTorch/Python; all real runtime deps are installed in step 1.
    kev_cmd = [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "kev @ git+https://github.com/jaredpalmer/kev.git",
    ]
    if sys.version_info < (3, 12):
        kev_cmd.insert(5, "--ignore-requires-python")
    _run(kev_cmd)

    # 6) Editable install of chess_rl itself.
    _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root), "--no-deps"])

    if not skip_verify:
        # Verify in a fresh subprocess so newly written editable .pth hooks are loaded.
        _run([
            sys.executable,
            str(Path(__file__).resolve()),
            "--verify-only",
            "--expected-torch",
            torch_before,
        ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Install verified chess-llm-rl GPU dependencies.")
    ap.add_argument("--repo-root", default=".", help="Repository root containing setup.py")
    ap.add_argument("--verify-only", action="store_true", help="Only verify imports without installing")
    ap.add_argument("--expected-torch", default=None, help="Verify host torch version remained unchanged")
    args = ap.parse_args()

    if args.verify_only:
        verify_environment(expected_torch=args.expected_torch)
    else:
        install_all(Path(args.repo_root).resolve())


if __name__ == "__main__":
    main()
