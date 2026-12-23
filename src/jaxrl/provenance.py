"""Record of what a run ran on, so that its results can be reported and its checkpoints scored later."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import jax
import torch

CONFIG_FILENAME = "config.json"
PROVENANCE_FILENAME = "provenance.json"
WANDB_RUN_FILENAME = "wandb_run.json"

# Repository name -> an importable module inside it. Those that are not installed are recorded as None.
REPOS = {"reppo": "src", "dexmachina": "dexmachina", "genesis": "genesis", "dexhand_bench": "dexhand_bench",
         "dexjoco_env": "dexjoco_env"}
PACKAGES = (
    "jax", "jaxlib", "flax", "optax", "distrax", "orbax-checkpoint", "numpy", "taichi", "genesis-world",
    "hydra-core", "wandb",
)  # fmt: skip
# Those whose arithmetic a score depends on, beyond the checked-out code: the policy's and the simulator's.
SCORE_PACKAGES = ("jax", "jaxlib", "flax", "torch", "taichi")
POLICY_CODE = "src/"  # in this repository


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def git_state(name: str, module: str, diff_dir: Path | None) -> dict | None:
    """Commit and uncommitted changes of the repository `module` is imported from; the diff goes into diff_dir."""
    spec = importlib.util.find_spec(module)  # does not import it: Genesis is slow to import
    if spec is None or spec.origin is None:
        return None
    directory = Path(spec.origin).resolve().parent
    try:
        root = Path(_git(directory, "rev-parse", "--show-toplevel").strip())
        commit = _git(root, "rev-parse", "HEAD").strip()
        diff = _git(root, "diff", "HEAD", "--binary")
        untracked = _git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        # Recorded, not raised: a run from an installed package without git history is still a valid run.
        return {"root": str(directory), "commit": None, "error": str(error)}
    state = {"root": str(root), "commit": commit, "dirty": bool(diff or untracked), "untracked": untracked}
    if diff and diff_dir is not None:
        # Named by its content: a later evaluation in the same directory must not replace the diff of an earlier one.
        diff_file = diff_dir / f"git_diff_{name}_{hashlib.sha256(diff.encode()).hexdigest()[:12]}.patch"
        diff_file.write_text(diff)
        state["diff_file"] = diff_file.name
    return state


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def process_record(diff_dir: Path | None) -> dict:
    """What this process runs on; the diffs of modified repositories go into diff_dir, or nowhere if it is None.

    Call it after the env is built: an import during the build could set a precision.
    """
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "cwd": os.getcwd(),
        "repos": {name: git_state(name, module, diff_dir) for name, module in REPOS.items()},
        # torch's own version names its CUDA build, which the package metadata leaves out
        "packages": {**{package: _version(package) for package in PACKAGES}, "torch": str(torch.__version__)},
        "hardware": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "jax_devices": [device.device_kind for device in jax.devices()],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda": torch.version.cuda,
        },
        # Trained policies' scores depend on it.
        "precision": {
            "jax_default_matmul_precision": jax.config.jax_default_matmul_precision,
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch_cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "torch_cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        },
        "env_vars": {
            name: os.environ.get(name)
            for name in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "UV_PROJECT_ENVIRONMENT", "WANDB_MODE", "XLA_FLAGS")
        },
    }


def _policy_code_reasons(trained_commit: str, now: dict) -> list[str]:
    if trained_commit == now["commit"]:
        return []
    diff = subprocess.run(
        ["git", "-C", now["root"], "diff", "--quiet", trained_commit, now["commit"], "--", POLICY_CODE],
        capture_output=True, check=False,
    )  # fmt: skip
    if diff.returncode == 0:
        return []
    if diff.returncode == 1:
        return [f"reppo's {POLICY_CODE} changed since the training commit {trained_commit[:12]}: the policy may "
                "compute something else from the same weights; evaluate at the training commit"]  # fmt: skip
    return [f"the training commit {trained_commit[:12]} of reppo is not in this checkout, so the policy code cannot be "
            "compared"]  # fmt: skip


def changes_since_training(trained: dict, now: dict, repos: tuple[str, ...]) -> list[str]:
    """What differs between two process records in a way that can change a score; empty when nothing does.

    Other commits of the simulator's repositories are not judged here.
    """
    reasons = []
    for name in repos:
        for when, record in (("at training", trained), ("now", now)):
            state = record["repos"][name]
            if state is None or state["commit"] is None:
                reasons.append(f"the {name} commit {when} is unknown")
            elif state["dirty"]:
                reasons.append(f"the {name} checkout had uncommitted changes {when}: its commit does not say what ran")
    trained_reppo, now_reppo = trained["repos"]["reppo"], now["repos"]["reppo"]
    if trained_reppo and now_reppo and trained_reppo["commit"] and now_reppo["commit"]:
        reasons += _policy_code_reasons(trained_reppo["commit"], now_reppo)
    pairs = [("the GPU", trained["hardware"]["gpu"], now["hardware"]["gpu"])]
    pairs += [(package, trained["packages"][package], now["packages"][package]) for package in SCORE_PACKAGES]
    pairs += [(name, value, now["precision"][name]) for name, value in trained["precision"].items()]
    reasons += [f"{what} is {after!r} here but was {before!r} at training"
                for what, before, after in pairs if before != after]  # fmt: skip
    return reasons


def write_provenance(run_dir: Path, resolved_cfg: dict, extra: dict | None = None) -> dict:
    """Writes config.json (the config as the run uses it) and provenance.json; returns the provenance record.

    `extra`: further entries of the record, e.g. what an env reports about itself.
    """
    if (run_dir / CONFIG_FILENAME).exists():
        raise FileExistsError(
            f"{run_dir / CONFIG_FILENAME} exists already: another run trained in this run dir, and its checkpoints "
            "would be read with this run's config. Start the run in a new run dir."
        )
    record = {**process_record(run_dir), **(extra or {})}
    (run_dir / CONFIG_FILENAME).write_text(json.dumps(resolved_cfg, indent=1) + "\n")
    (run_dir / PROVENANCE_FILENAME).write_text(json.dumps(record, indent=1) + "\n")
    return record


def write_wandb_run(run_dir: Path, run) -> None:
    """Records which W&B run the scores belong to. An offline or disabled run has none that could be resumed online."""
    if run.offline or run.disabled:
        return
    path = run_dir / WANDB_RUN_FILENAME
    if path.exists():
        raise FileExistsError(
            f"{path} exists already: the run dir belongs to another W&B run. Start the run in a new run dir."
        )
    # W&B reports an unset entity as "", which wandb.init would not read as the account's default.
    path.write_text(json.dumps({"id": run.id, "project": run.project, "entity": run.entity or None}) + "\n")


def read_wandb_run(run_dir: Path) -> dict:
    path = run_dir / WANDB_RUN_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: the run trained without W&B or offline, so there is no run to log the scores "
            "into. Evaluate without --wandb; the scores are written next to the checkpoints anyway."
        )
    return json.loads(path.read_text())
