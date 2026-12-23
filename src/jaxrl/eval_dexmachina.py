"""Scores a DexMachina run's checkpoints on dexmachina's shared evaluation protocol, from what the run saved.

    python -m src.jaxrl.eval_dexmachina --run-dir RUN_DIR [--wandb | --diagnostic] [--checkpoint NAME]

One env (`make_eval_env`: one unassisted, full-length episode), in this order: the zero-action floor, the final
checkpoint, then the earlier ones as a learning curve. Only the final checkpoint's score is reported, and only if it
holds the task's whole budget and is evaluated with the clean code, GPU, versions and precision the run trained with;
other runs are refused, or with --diagnostic scored into diagnostic_* files. The final checkpoint comes first because the
solver's warm start survives an env reset: its score must not depend on how many checkpoints were scored before it.

Every score is written next to the checkpoints at once. With --wandb the final checkpoint's goes into the run's W&B
run at once as benchmark/*, and the learning curve after the last episode as benchmark_curve/*.
"""
import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax  # before Genesis: importing jaxlib after taichi can crash the interpreter
import jax.numpy as jnp
import torch
import wandb
from dexmachina.envs.evaluation import (
    BENCHMARK_PREFIX,
    EVAL_SEED,
    BenchmarkEvaluation,
    checked_dexmachina_state,
    rollout_episode,
    save_trajectory,
    score,
    zero_action_floor,
)
from dexmachina.envs.factory import make_eval_env, task_hash
from dexmachina.envs.run_spec import load_run_spec
from flax import nnx
from genesis.utils import set_random_seed

from src.env_utils.dexmachina_env import init_genesis, iterations_to_reach, jax_to_torch, synchronize, torch_to_jax
from src.env_utils.jax_wrappers import MAX_ACTION, normalize
from src.jaxrl.checkpoints import FINAL_CHECKPOINT, checkpoint_dir, make_checkpointer
from src.jaxrl.provenance import (
    CONFIG_FILENAME,
    PROVENANCE_FILENAME,
    changes_since_training,
    process_record,
    read_wandb_run,
)
from src.networks.jax_models import SACActorNetworks

SHORT_SHA_LENGTH = 12
RESULT_FILENAME = "{kind}_{checkpoint}_{sha}.json"
TRAJECTORY_FILENAME = "{kind}_trajectory_{checkpoint}_{sha}.npz"
# File name prefixes: the reported score, points of the learning curve, scores of a run that cannot be reported, and
# scores taken while the run was still training.
REPORTED, CURVE, DIAGNOSTIC, MIDRUN = "benchmark", "curve", "diagnostic", "midrun"
# The learning curve's keys in W&B: under the benchmark's own keys, the best of its points could be read as the score.
CURVE_PREFIX = f"{BENCHMARK_PREFIX}_curve"


class Checkpoint(NamedTuple):
    actor: SACActorNetworks
    obs_mean: jax.Array | None  # None: the run did not normalise observations
    obs_var: jax.Array | None
    env_steps: int
    iteration: int


def _without_value_leaves(tree: dict) -> dict:
    """Orbax stores an nnx.Param as {"value": array}; nnx's pure dicts have the array itself."""
    return tree["value"] if set(tree) == {"value"} else {key: _without_value_leaves(sub) for key, sub in tree.items()}


def load_checkpoint(path: Path, hyperparameters: dict) -> Checkpoint:
    """The actor and its observation statistics, without the leading num_seeds=1 axis of the training state."""
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint {path} does not exist.")
    state = jax.tree.map(lambda x: x[0], make_checkpointer().restore(path))
    weights = _without_value_leaves(state["actor"]["params"])
    kernel = weights["actor_module"]["input_layer"]["layers"]["0"]["kernel"]
    outputs = weights["actor_module"]["output_layer"]["layers"]["0"]["kernel"].shape[1]
    actor = SACActorNetworks(
        obs_dim=kernel.shape[0],
        action_dim=outputs // 2,  # mean and log std
        hidden_dim=hyperparameters["actor_hidden_dim"],
        ent_start=hyperparameters["ent_start"],
        kl_start=hyperparameters["kl_start"],
        use_norm=hyperparameters["use_actor_norm"],
        layers=hyperparameters["num_actor_layers"],
        use_skip=hyperparameters["use_actor_skip"],
        rngs=nnx.Rngs(0),
    )
    graphdef, params = nnx.split(actor)
    expected, saved = (jax.tree.map(jnp.shape, tree) for tree in (params.to_pure_dict(), weights))
    if _string_keys(expected) != saved:
        raise ValueError(
            f"{path} does not hold the actor that the run's {CONFIG_FILENAME} describes: the weights' names or shapes "
            "differ, so some of them would keep their random initial values. The checkpoint belongs to another run."
        )
    params.replace_by_pure_dict(weights)
    statistics = state["last_env_state"] if hyperparameters["normalize_env"] else {"mean": None, "var": None}
    return Checkpoint(
        actor=nnx.merge(graphdef, params),
        obs_mean=statistics["mean"],
        obs_var=statistics["var"],
        env_steps=int(state["time_steps"]),
        iteration=int(state["iteration"]),
    )


def _string_keys(tree):
    return {str(key): _string_keys(sub) for key, sub in tree.items()} if isinstance(tree, dict) else tree


def deterministic_policy(checkpoint: Checkpoint) -> Callable[[torch.Tensor], torch.Tensor]:
    """The tanh of the mean action on observations normalised with the checkpoint's frozen statistics."""
    graphdef, params = nnx.split(checkpoint.actor)

    @jax.jit
    def act(params, obs):
        if checkpoint.obs_mean is not None:
            obs = normalize(obs, checkpoint.obs_mean, checkpoint.obs_var)
        return jnp.clip(nnx.merge(graphdef, params).det_action(obs), -MAX_ACTION, MAX_ACTION)

    def policy(obs: torch.Tensor) -> torch.Tensor:
        synchronize(obs.device)
        return jax_to_torch(act(params, torch_to_jax(obs)).block_until_ready())

    return policy


def _earlier_checkpoints(directory: Path, env_steps: int) -> list[str]:
    """The step checkpoints before `env_steps`, ascending; the one at the end of training is the final checkpoint."""
    matches = [re.fullmatch(r"checkpoint_seed_\d+_step_(\d+)", path.name) for path in directory.iterdir()]
    earlier = [(int(match[1]), match[0]) for match in matches if match and int(match[1]) < env_steps]
    return [name for _, name in sorted(earlier)]


def _reasons(cfg: dict, spec, final: Checkpoint, trained: dict, now: dict) -> list[str]:
    """Why the final checkpoint's score would not be the protocol's, besides dexmachina's own check."""
    hyper = cfg["hyperparameters"]
    iterations = iterations_to_reach(spec.budget_env_steps, hyper["num_envs"], hyper["num_steps"])
    planned = iterations * hyper["num_envs"] * hyper["num_steps"]
    reasons = []
    if final.env_steps != planned:
        reasons.append(
            f"the final checkpoint holds {final.env_steps} env steps, the task's budget of {spec.budget_env_steps} is "
            f"{planned} in whole iterations"
        )
    return reasons + changes_since_training(trained, now, repos=("reppo", "genesis"))


def _checked_dexmachina_state(saved_state, diagnostic: bool):
    try:
        # Raises for uncommitted changes, at training or now, and warns about another commit.
        return checked_dexmachina_state(saved_state, allow_dirty_dexmachina=diagnostic)
    except RuntimeError as error:
        raise RuntimeError(f"{error} In this script that option is --diagnostic.") from error


def _refuse(reasons: list[str]) -> RuntimeError:
    return RuntimeError(
        "this run's score could not be reported:\n  " + "\n  ".join(reasons) + "\nUse --diagnostic (without --wandb) "
        "to score it anyway into diagnostic_* files."
    )


def evaluate_run(
    run_dir: Path, *, diagnostic: bool = False, wandb_run: dict | None = None, only: str | None = None
) -> list[dict]:
    """Scores the run's checkpoints (or `only` this one), writes one json and one trajectory per score and returns the
    written records, final checkpoint first. `wandb_run`: the recorded W&B run to log them into."""
    if wandb_run is not None and (diagnostic or only is not None):
        raise ValueError("--wandb logs the scores of a finished, reportable run; drop --diagnostic and --checkpoint.")
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / CONFIG_FILENAME).read_text())
    hyper = cfg["hyperparameters"]
    directory = checkpoint_dir(run_dir, cfg["checkpoint_dir"])
    saved_run = load_run_spec(directory)
    spec = saved_run.spec
    not_reported = diagnostic or only is not None
    evaluated_state = _checked_dexmachina_state(saved_run.dexmachina_state, not_reported)
    trained = json.loads((run_dir / PROVENANCE_FILENAME).read_text())

    final = FINAL_CHECKPOINT.format(seed=cfg["seed"])
    if only is None and not (directory / final).is_dir():
        raise FileNotFoundError(
            f"{directory / final} does not exist: the run is still training or stopped early, so it has no score. Use "
            "--checkpoint to score one checkpoint of an unfinished run."
        )
    first = final if only is None else only
    checkpoints = {first: load_checkpoint(directory / first, hyper)}
    names = [first]
    if only is None:
        names += _earlier_checkpoints(directory, checkpoints[final].env_steps)
        checkpoints.update({name: load_checkpoint(directory / name, hyper) for name in names[1:]})
    if only is not None:
        kinds = {only: MIDRUN}
        reasons = {only: ["scored on its own with --checkpoint"]}
    else:
        run_reasons = _reasons(cfg, spec, checkpoints[final], trained, process_record(None))
        if saved_run.dexmachina_state.dirty or evaluated_state.dirty:
            run_reasons.append("dexmachina had uncommitted changes")
        if run_reasons and not diagnostic:
            raise _refuse(run_reasons)
        kinds = {name: DIAGNOSTIC if diagnostic else CURVE for name in names}
        reasons = {name: [*run_reasons, "a point of the learning curve, not the final checkpoint"] for name in names}
        reasons[final] = [*run_reasons, "scored with --diagnostic"] if diagnostic else []
        if not diagnostic:
            kinds[final] = REPORTED

    def output(template: str, name: str) -> Path:
        sha = evaluated_state.sha[:SHORT_SHA_LENGTH]
        return directory / template.format(kind=kinds[name], checkpoint=name, sha=sha)

    existing = [path for name in names for template in (RESULT_FILENAME, TRAJECTORY_FILENAME)
                if (path := output(template, name)).exists()]  # fmt: skip
    if existing:
        raise FileExistsError(
            f"{', '.join(map(str, existing))} exist already: the run was evaluated at this dexmachina commit. Delete "
            "them to evaluate it again."
        )

    device = cfg["env"]["device"]
    init_genesis(EVAL_SEED, device)
    env = make_eval_env(spec, device)
    if not not_reported:
        # Again: the env's imports could have set another precision.
        late_reasons = _reasons(cfg, spec, checkpoints[final], trained, process_record(None))
        if late_reasons:
            raise _refuse(late_reasons)
    evaluation_record = {"device": device, **process_record(directory)}
    # Resumed before the episodes, so that a W&B failure stops the evaluation before it writes its files.
    run = None
    if wandb_run is not None:
        run = wandb.init(id=wandb_run["id"], project=wandb_run["project"], entity=wandb_run["entity"], resume="must")
        for prefix in (BENCHMARK_PREFIX, CURVE_PREFIX):
            wandb.define_metric(f"{prefix}/*", step_metric=f"{prefix}/env_step")
    try:
        # After the build, so that nothing the build draws can shift the evaluation's random stream.
        set_random_seed(EVAL_SEED)
        floor = zero_action_floor(env, spec.hand, spec.clip)
        task = task_hash(spec)
        records = []
        for name in names:
            checkpoint = checkpoints[name]
            trajectory = rollout_episode(
                env, deterministic_policy(checkpoint), spec.hand, spec.clip, task, evaluated_state.sha
            )
            save_trajectory(output(TRAJECTORY_FILENAME, name), trajectory)
            evaluation = BenchmarkEvaluation(
                eval_score=score(trajectory),
                task_hash=task,
                saved_state=saved_run.dexmachina_state,
                evaluated_state=evaluated_state,
                floor=floor,
                checkpoint_step=checkpoint.iteration,
                env_step=checkpoint.env_steps,
                eval_seed=EVAL_SEED,
            )
            record = {
                "checkpoint": name,
                "reportable": not reasons[name],
                "not_reportable_because": reasons[name],
                "metrics": evaluation.metrics(),
                "provenance": evaluation.provenance(),
                "evaluation": evaluation_record,
            }
            path = output(RESULT_FILENAME, name)
            path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            print(f"[INFO] {name}: auc_add {evaluation.eval_score.auc_add:.4f} (floor {floor.auc_add:.4f}) -> {path}")
            records.append(record)
            if run is not None and name == final:
                # At once: a job that ends during the learning curve must not lose the reported score.
                run.log(record["metrics"])
                run.summary.update({**record["provenance"], f"{BENCHMARK_PREFIX}/reportable": True})
        if run is not None:
            for record in [*records[1:], records[0]]:  # ascending env steps
                run.log({name.replace(BENCHMARK_PREFIX, CURVE_PREFIX, 1): v for name, v in record["metrics"].items()})
    finally:
        if run is not None:
            run.finish()
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="the training run's (Hydra) output directory")
    parser.add_argument("--wandb", action="store_true", help="also log the scores into the run's W&B run")
    parser.add_argument("--diagnostic", action="store_true", help="score a run that cannot be reported into "
                        "diagnostic_* files")  # fmt: skip
    parser.add_argument("--checkpoint", default=None, help="score only this checkpoint, also while the run is still "
                        "training; never reportable")  # fmt: skip
    args = parser.parse_args(argv)
    if args.wandb and (args.diagnostic or args.checkpoint is not None):
        parser.error("--wandb logs the scores of a finished, reportable run; drop --diagnostic and --checkpoint")
    wandb_run = read_wandb_run(args.run_dir) if args.wandb else None
    evaluate_run(args.run_dir, diagnostic=args.diagnostic, wandb_run=wandb_run, only=args.checkpoint)


if __name__ == "__main__":
    main()
