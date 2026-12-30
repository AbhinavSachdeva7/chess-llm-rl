"""Publish complete checkpoints locally, on mounted Drive, and on the HF Hub."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

log = logging.getLogger(__name__)
_NAME = re.compile(r"ckpt_games_([0-9]+)")


@dataclass
class CheckpointMetadata:
    model_type: Literal["kev", "llm"]
    model_name: str
    arm: str
    games_seen: int = 0
    elo: int = 400
    window: list[str] = field(default_factory=list)
    global_step: int = 0
    wandb_run_id: str | None = None
    config_hash: str = ""
    extra: dict = field(default_factory=dict)
    schema_version: int = 2


def compute_config_hash(cfg: dict) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_checkpoint_state(
    ckpt_dir: str | Path,
    expected_arm: str | None = None,
    expected_model: str | None = None,
    expected_model_type: str | None = None,
    strict: bool = True,
) -> dict:
    path = Path(ckpt_dir) / "state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if strict:
            raise
        return {}
    if not isinstance(state, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for key, expected in (("arm", expected_arm), ("model_name", expected_model),
                          ("model_type", expected_model_type)):
        if expected is not None and state.get(key) != expected:
            raise ValueError(f"{path}: {key} mismatch, expected {expected!r}, got {state.get(key)!r}")
    match = _NAME.fullmatch(path.parent.name)
    if match and "games_seen" in state and state["games_seen"] != int(match[1]):
        raise ValueError(f"{path}: games_seen disagrees with the checkpoint directory")
    return state


def _publish(staged: Path, target: Path) -> None:
    load_checkpoint_state(staged)
    if not target.exists():
        staged.rename(target)
        return
    # Windows os.replace cannot overwrite a non-empty directory; stage backup + rollback.
    # https://docs.python.org/3/library/os.html#os.replace
    backup = target.with_name(f"{target.name}.old_{os.getpid()}")
    target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        backup.rename(target)
        raise
    shutil.rmtree(backup)


def _stage(target: Path, write: Callable[[Path], None]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp_{os.getpid()}")
    tmp.mkdir()
    try:
        write(tmp)
        _publish(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def _resolve_hf_repo_id(api, hf_repo: str) -> str:
    if "/" in hf_repo:
        return hf_repo
    who = api.whoami()
    name = who.get("name") if isinstance(who, dict) else None
    return f"{name}/{hf_repo}" if name else hf_repo


def save_checkpoint_atomic(
    base_dir: str | Path,
    games_seen: int,
    save_fn: Callable[[Path], None],
    state: dict | CheckpointMetadata,
    drive_dir: str | Path | None = None,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    *,
    strict_upload: bool = False,
) -> Path:
    target = Path(base_dir) / f"ckpt_games_{games_seen:06d}"
    metadata = asdict(state) if isinstance(state, CheckpointMetadata) else dict(state)
    if games_seen < 0 or metadata.setdefault("games_seen", games_seen) != games_seen:
        raise ValueError("games_seen must be nonnegative and match state")
    metadata.setdefault("schema_version", 2)

    def write(tmp: Path) -> None:
        save_fn(tmp)
        (tmp / "state.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
        )

    _stage(target, write)
    if drive_dir and Path(drive_dir).resolve() != target.parent.resolve():
        mirror = Path(drive_dir) / target.name
        _stage(mirror, lambda tmp: shutil.copytree(target, tmp, dirs_exist_ok=True))
        log.info("Mirrored checkpoint to %s", mirror)
    if hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            repo_url = api.create_repo(hf_repo, exist_ok=True, private=True)
            resolved_repo = getattr(repo_url, "repo_id", None) or _resolve_hf_repo_id(api, hf_repo)
            api.upload_folder(repo_id=resolved_repo, folder_path=str(target), path_in_repo=target.name)
            log.info("Uploaded checkpoint to %s/%s", resolved_repo, target.name)
        except Exception:
            log.exception("HF upload to %s failed. Local checkpoint saved at %s", hf_repo, target)
            if strict_upload:
                raise
    return target


def resolve_latest_checkpoint(
    local_dir: str | Path | None = None,
    drive_dir: str | Path | None = None,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    download_dir: str | Path = "./checkpoints",
) -> Path | None:
    """Prefer local files on ties. Never interpret inaccessible storage as an empty run."""
    best, latest = -1, None
    for root in (local_dir, drive_dir):
        if root is None:
            continue
        try:
            entries = list(Path(root).iterdir())
        except FileNotFoundError:
            continue
        for entry in entries:
            match = _NAME.fullmatch(entry.name)
            if match and entry.is_dir() and int(match[1]) > best:
                best, latest = int(match[1]), entry

    if hf_repo:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import RepositoryNotFoundError

        api = HfApi(token=hf_token)
        resolved_repo = _resolve_hf_repo_id(api, hf_repo)
        try:
            files = api.list_repo_files(resolved_repo)
        except RepositoryNotFoundError as exc:
            # HF Hub also raises RepositoryNotFoundError on 401/403 for private repos:
            # https://huggingface.co/docs/huggingface_hub/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError
            if getattr(exc.response, "status_code", None) != 404:
                raise
            files = []
        remote = None
        for file in files:
            name, _, _ = file.partition("/")
            match = _NAME.fullmatch(name)
            if match and int(match[1]) > best:
                best, remote = int(match[1]), name
        if remote:
            root = Path(download_dir)
            root.mkdir(parents=True, exist_ok=True)
            latest = root / remote
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                snapshot_download(repo_id=resolved_repo, token=hf_token, local_dir=tmp,
                                  allow_patterns=[f"{remote}/*"])
                _publish(Path(tmp) / remote, latest)
    if latest is not None:
        load_checkpoint_state(latest)
    return latest
