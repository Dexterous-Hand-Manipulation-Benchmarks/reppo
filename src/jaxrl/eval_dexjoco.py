"""Scores a DexJoCo run's checkpoints on upstream's scenes, from what the run saved.

    python -m src.jaxrl.eval_dexjoco --run-dir RUN_DIR [--wandb | --diagnostic] [--worker-python PATH] [--no-curve]

The final checkpoint plays the 150 test scenes: that is the run's reported score. The learning curve (the earlier
checkpoints and the final one) is played on validation scenes, so that no choice between checkpoints or settings is
made on the test scenes. Every scene is played once with the deterministic policy, to its first success or the horizon.

A score is reportable only for the end of the run's planned env steps, evaluated with the clean code, GPU, versions and
precision the run trained with, including dexjoco_env and its simulator, where the success rule lives. Other runs are
refused, or with --diagnostic scored into diagnostic_* files. Every score is written next to the checkpoints at once;
the test episodes' poses are saved too, for dexjoco_env's scripts/render_episodes.py. With --wandb the final score goes
into the run's W&B run at once and the curve after the last episode.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import wandb
from dexjoco_env.eval_protocol import eval_scenes, validation_scenes
from dexjoco_env.evaluation import evaluate as play_scenes, evaluate_with_poses
from dexjoco_env.pose_file import save_poses

from src.env_utils.dexjoco_env import build_pool, dexjoco_checkout, to_jsonable, worker_mujoco_version
from src.jaxrl.checkpoints import (
    CURVE,
    DIAGNOSTIC,
    FINAL_CHECKPOINT,
    REPORTED,
    RESULT_FILENAME,
    SHORT_SHA_LENGTH,
    checkpoint_dir,
)
from src.jaxrl.provenance import (
    CONFIG_FILENAME,
    PROVENANCE_FILENAME,
    changes_since_training,
    process_record,
    read_wandb_run,
)
from src.jaxrl.trained_policy import Checkpoint, deterministic_policy, earlier_checkpoints, load_checkpoint

POSES_FILENAME = "{kind}_poses_{checkpoint}_{sha}.npz"
# What the policy sees and does and how an episode ends. The discount, the training seeds and the progress measures may
# differ from training.
TASK_INTERFACE = ("task", "hand", "horizon", "control_dt", "end_semantics", "action", "observation")
# The checkout fields that fix the env code the score depends on.
CODE_FIELDS = ("head", "simulator_head")
# The other methods' names for the final test score, so that the W&B runs line up.
FINAL_NAMES = {
    "eval/success": "eval/dexjoco_success",
    "eval/success_ci_low": "eval/dexjoco_success_ci_low",
    "eval/success_ci_high": "eval/dexjoco_success_ci_high",
    "eval/length": "eval/ep_length",
}
FINAL_SUFFIX = "_final"
ENV_STEP = "global/env_step"


def _nan_to_none(value):
    """NaN as null, so that the file is strict JSON (a progress measure is NaN when no episode has a value)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _nan_to_none(item) for key, item in value.items()}
    return [_nan_to_none(item) for item in value] if isinstance(value, list) else value


def evaluation_metrics(result) -> dict[str, float]:
    episodes = result.episodes
    ci_low, ci_high = result.success_interval
    metrics = {
        "eval/success": result.success_rate,
        "eval/success_ci_low": ci_low,
        "eval/success_ci_high": ci_high,
        "eval/return": sum(e.episode_return for e in episodes) / len(episodes),
        "eval/length": sum(e.steps for e in episodes) / len(episodes),
        "eval/diverged": float(result.diverged),
        "eval/episodes": float(len(episodes)),
    }
    if result.mean_time_to_success_s is not None:
        metrics["eval/time_to_success_s"] = result.mean_time_to_success_s
    for name in episodes[0].progress:
        # An episode that diverged in its first step has no progress.
        values = [e.progress[name] for e in episodes if not math.isnan(e.progress[name])]
        metrics[f"eval/progress/{name}"] = float(np.mean(values)) if values else math.nan
    return metrics


def _final_metrics(result, checkpoint: Checkpoint) -> dict[str, float]:
    metrics = {f"{FINAL_NAMES.get(k, k)}{FINAL_SUFFIX}": v for k, v in evaluation_metrics(result).items()}
    metrics[f"eval/checkpoint_iteration{FINAL_SUFFIX}"] = checkpoint.iteration
    metrics[f"eval/env_step{FINAL_SUFFIX}"] = checkpoint.env_steps
    return metrics


def _reasons(cfg: dict, final: Checkpoint, trained: dict, now: dict, checkout: dict, worker_mujoco) -> list[str]:
    """Why the final checkpoint's score would not be reportable."""
    hyper = cfg["hyperparameters"]
    batch = hyper["num_envs"] * hyper["num_steps"]
    planned = hyper["total_time_steps"] // batch * batch
    reasons = []
    if final.env_steps != planned:
        reasons.append(f"the final checkpoint holds {final.env_steps} env steps, the run's plan is {planned}")
    trained_checkout = trained["env"]["dexjoco_env"]
    for when, state in (("at training", trained_checkout), ("now", checkout)):
        reasons += [f"the dexjoco_env checkout {when}: {problem}" for problem in state["problems"]]
    reasons += [
        f"dexjoco_env's {field} is {checkout[field][:12]} here but was {trained_checkout[field][:12]} at training"
        for field in CODE_FIELDS
        if checkout[field] != trained_checkout[field]
    ]
    if cfg["diagnostic"]:
        # The planned env steps are the run's own choice here, so nothing else tells a smoke run from a reported one.
        reasons.append("the run trained with diagnostic=true")
    mujoco_versions = trained["env"]["worker_mujoco"], worker_mujoco
    if mujoco_versions[0] != mujoco_versions[1]:
        reasons.append(f"the workers' mujoco is {mujoco_versions[1]} here but was {mujoco_versions[0]} at training")
    return reasons + changes_since_training(trained, now, repos=("reppo",))


def _check_test_scenes_unseen(scenes, trained_spec: dict) -> None:
    start, width = trained_spec["seeds"]["train_start"], trained_spec["seeds"]["train_width"]
    seen = [scene.scene_seed for scene in scenes if start <= scene.scene_seed < start + width]
    if seen:
        raise ValueError(
            f"{len(seen)} evaluation scenes, e.g. {seen[0]}, lie in the run's training seed range [{start}, "
            f"{start + width}): it may have trained on them. The protocol or the seed ranges changed since training; "
            "evaluate at the run's dexjoco_env commit."
        )


def _check_task_interface(trained_spec: dict, evaluated_spec: dict) -> None:
    differing = [name for name in TASK_INTERFACE if trained_spec[name] != evaluated_spec[name]]
    if differing:
        raise ValueError(
            f"the task's {', '.join(differing)} differ from the ones the run trained on, so its policy would be scored "
            "on a different task. Evaluate at the run's dexjoco_env commit."
        )


def evaluate_run(
    run_dir: Path,
    *,
    diagnostic: bool = False,
    wandb_run: dict | None = None,
    worker_python: str | None = None,
    curve: bool = True,
) -> list[dict]:
    """Scores the run's checkpoints, writes one json per score and returns the written records.

    The final checkpoint on the test scenes comes first, then the learning curve in ascending env steps.
    `wandb_run`: the recorded W&B run to log into.
    """
    if wandb_run is not None and diagnostic:
        raise ValueError("--wandb logs the scores of a reportable run; drop --diagnostic.")
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / CONFIG_FILENAME).read_text())
    if cfg["env"]["type"] != "dexjoco":
        raise ValueError(f"{run_dir} is a run on env.type={cfg['env']['type']!r}, not dexjoco.")
    trained = json.loads((run_dir / PROVENANCE_FILENAME).read_text())
    hyper, cfg_env = cfg["hyperparameters"], dict(cfg["env"])
    cfg_env["worker_python"] = worker_python or cfg_env["worker_python"]
    directory = checkpoint_dir(run_dir, cfg["checkpoint_dir"])
    final = FINAL_CHECKPOINT.format(seed=cfg["seed"])
    checkpoints = {final: load_checkpoint(directory / final, hyper)}

    checkout = dexjoco_checkout(cfg_env["worker_python"])
    worker_mujoco = worker_mujoco_version(cfg_env["worker_python"])
    reasons = _reasons(cfg, checkpoints[final], trained, process_record(None), checkout, worker_mujoco)
    if reasons and not diagnostic:
        raise RuntimeError(
            "this run's score could not be reported:\n  "
            + "\n  ".join(reasons)
            + "\nUse --diagnostic (without --wandb) "
            "to score it anyway into diagnostic_* files."
        )
    test = (final, eval_scenes(cfg_env["task"]), DIAGNOSTIC if diagnostic else REPORTED)
    plan = [test]
    if curve:
        scenes = validation_scenes(cfg_env["task"], cfg_env["num_curve_scenes"])
        kind = f"{DIAGNOSTIC}_{CURVE}" if diagnostic else CURVE
        plan += [
            (name, scenes, kind) for name in [*earlier_checkpoints(directory, checkpoints[final].env_steps), final]
        ]
    for name, _, _ in plan:
        if name not in checkpoints:
            checkpoints[name] = load_checkpoint(directory / name, hyper)

    def output(template: str, name: str, kind: str) -> Path:
        return directory / template.format(kind=kind, checkpoint=name, sha=checkout["head"][:SHORT_SHA_LENGTH])

    poses_file = output(POSES_FILENAME, final, test[2])
    existing = [p for p in [poses_file, *(output(RESULT_FILENAME, name, kind) for name, _, kind in plan)] if p.exists()]
    if existing:
        raise FileExistsError(
            f"{', '.join(map(str, existing))} exist already: the run was evaluated at this dexjoco_env commit. Delete "
            "them to evaluate it again."
        )
    trained_spec = trained["env"]["spec"]
    for _, scenes, _ in plan:
        _check_test_scenes_unseen(scenes, trained_spec)

    pool = build_pool(cfg_env, cfg_env["num_eval_envs"], cfg["seed"], cfg_env["device"], record_poses=True)
    run = None
    try:
        evaluated_spec = to_jsonable(pool.spec)
        _check_task_interface(trained_spec, evaluated_spec)
        provenance = {
            "method": "reppo",
            "seed": cfg["seed"],
            "num_eval_envs": cfg_env["num_eval_envs"],
            "worker_mujoco": worker_mujoco,
            "reward": trained["env"]["reward"],
            "trained_dexjoco_env": trained["env"]["dexjoco_env"],
            "evaluated_dexjoco_env": checkout,
            "trained_spec": trained_spec,
            "evaluated_spec": evaluated_spec,
        }
        process = process_record(directory)
        # Resumed before the episodes, so that a W&B failure stops the evaluation before it writes its files.
        if wandb_run is not None:
            run = wandb.init(
                id=wandb_run["id"], project=wandb_run["project"], entity=wandb_run["entity"], resume="must"
            )
            wandb.define_metric("eval/*", step_metric=ENV_STEP)
        records = []
        for index, (name, scenes, kind) in enumerate(plan):
            checkpoint, is_test = checkpoints[name], index == 0
            policy = deterministic_policy(checkpoint)
            answer = lambda obs, scenes, policy=policy: policy(obs)
            not_reportable = [*reasons, "scored with --diagnostic"] if diagnostic else []
            if is_test:
                result, poses = evaluate_with_poses(pool, answer, scenes)
                metrics = _final_metrics(result, checkpoint)
            else:
                result = play_scenes(pool, answer, scenes)
                metrics = evaluation_metrics(result)
                not_reportable = [*reasons, "a point of the learning curve, on validation scenes"]
            record = _nan_to_none({
                "checkpoint": name,
                "scenes": "test" if is_test else "validation",
                "env_steps": checkpoint.env_steps,
                "reportable": not not_reportable,
                "not_reportable_because": not_reportable,
                "metrics": metrics,
                "episodes": [to_jsonable(episode) for episode in result.episodes],
                "provenance": provenance,
                "evaluation": process,
            })  # fmt: skip
            path = output(RESULT_FILENAME, name, kind)
            path.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n")
            if is_test:
                save_poses(poses_file, result, poses)  # after the score, which a full disk must not lose
            print(
                f"[INFO] {name} on {len(scenes)} {record['scenes']} scenes: success {result.success_rate:.3f} -> {path}"
            )
            records.append(record)
            if run is not None and is_test:
                # At once: a job that ends during the learning curve must not lose the reported score.
                run.log({**metrics, ENV_STEP: checkpoint.env_steps})
                run.summary.update({**metrics, "eval/provenance_final": provenance})
        if run is not None:
            for record in records[1:]:
                run.log(
                    {**{k: v for k, v in record["metrics"].items() if v is not None}, ENV_STEP: record["env_steps"]}
                )
    finally:
        pool.close()
        if run is not None:
            run.finish()
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="the training run's (Hydra) output directory")
    parser.add_argument("--wandb", action="store_true", help="also log the scores into the run's W&B run")
    parser.add_argument("--diagnostic", action="store_true", help="score a run that cannot be reported into "
                        "diagnostic_* files")  # fmt: skip
    parser.add_argument("--worker-python", default=None, help="interpreter of the simulator's environment here; "
                        "default: the run's env.worker_python")  # fmt: skip
    parser.add_argument("--no-curve", action="store_true", help="only the final checkpoint on the test scenes")
    args = parser.parse_args(argv)
    if args.wandb and args.diagnostic:
        parser.error("--wandb logs the scores of a reportable run; drop --diagnostic")
    evaluate_run(
        args.run_dir,
        diagnostic=args.diagnostic,
        wandb_run=read_wandb_run(args.run_dir) if args.wandb else None,
        worker_python=args.worker_python,
        curve=not args.no_curve,
    )


if __name__ == "__main__":
    main()
