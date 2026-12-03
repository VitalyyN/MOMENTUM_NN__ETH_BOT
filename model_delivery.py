"""Доставка проверенных моделей из существующего Git-репозитория."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from models import ASSETS, ModelBundle, asset_digest, release_policy

BRANCH = "main"
MODEL_FOLDER = "models/current"
FILE_NAMES = ("manifest.json", *ASSETS)


def git(repo, *args, timeout=30):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], env=env, capture_output=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Истекло время ожидания Git {args[0]}") from error
    if result.returncode:
        raise RuntimeError(f"Git {args[0]} завершился кодом {result.returncode} в {repo}")
    return result.stdout


def fetch_head(repo):
    remote = f"refs/remotes/origin/{BRANCH}"
    git(repo, "fetch", "--quiet", "--no-tags", "origin", f"refs/heads/{BRANCH}:{remote}", timeout=60)
    return git(repo, "rev-parse", remote).decode("ascii").strip()


def blob(repo, commit, name):
    return git(repo, "show", f"{commit}:{MODEL_FOLDER}/{name}")


def has_release(repo, commit):
    return bool(git(repo, "ls-tree", commit, "--", f"{MODEL_FOLDER}/release.json").strip())


def copy_snapshot(repo, commit, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILE_NAMES:
        (folder / name).write_bytes(blob(repo, commit, name))
    if has_release(repo, commit):
        (folder / "release.json").write_bytes(blob(repo, commit, "release.json"))
    bundle = ModelBundle(folder, (folder / "manifest.json").read_bytes())
    return bundle, release_policy(folder, bundle)


def sync_models(repo, store):
    commit = fetch_head(repo)
    if not has_release(repo, commit):
        return None
    raw = blob(repo, commit, "manifest.json")
    release = blob(repo, commit, "release.json")
    version = asset_digest(raw + b"\x00" + release)
    pointer = store / "selected.txt"
    if pointer.exists() and pointer.read_text(encoding="ascii").strip() == version:
        return None
    store.mkdir(parents=True, exist_ok=True)
    folder = store / version
    if folder.exists():
        if (folder / "manifest.json").read_bytes() != raw:
            raise ValueError("Локальная копия манифеста не совпадает с Git")
        bundle = ModelBundle(folder, raw)
        if (folder / "release.json").read_bytes() != release:
            raise ValueError("Локальная копия решения о публикации не совпадает с Git")
        policy = release_policy(folder, bundle)
    else:
        with TemporaryDirectory(prefix="incoming-", dir=store) as temporary:
            pending = Path(temporary) / "bundle"
            bundle, policy = copy_snapshot(repo, commit, pending)
            pending.rename(folder)
    pending_pointer = store / "selected.tmp"
    pending_pointer.write_text(version + "\n", encoding="ascii")
    pending_pointer.replace(pointer)
    return policy
