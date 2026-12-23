"""DexJoCo-X tasks (dexjoco_env) as an env for the JAX trainer.

Every env is a simulator in its own worker process, which runs in the simulator's Python environment
(`env.worker_python`). Success ends an episode as terminated, and so does a diverged simulation (reward 0). The horizon
is a time limit that the observation does not show, so it is truncated: the trainer leaves that row out of the critic
loss, and the row before it bootstraps from the critic.
"""

import atexit
import json
import subprocess
from dataclasses import asdict
from enum import Enum

import torch
from dexjoco_env.pool import DEFAULT_REWARD, DexJocoVecEnv
from dexjoco_env.simulation import UpstreamFactory
from dexjoco_env.spec import EndSemantics
from dexjoco_env.staged_reward import STAGED_POTENTIALS, SUCCESS_SCALE
from dexjoco_env.version import CheckoutState, checkout_state
from vecenv_contract.shaping import PotentialShaping

from src.env_utils.torch_vec_env import TorchVecEnvWrapper

ENV_CONFIG_KEYS = frozenset({
    "type", "name", "task", "hand", "worker_python", "reward", "num_eval_envs", "num_curve_scenes", "device",
    "online_eval", "reward_scaling", "vmin", "vmax",
})  # fmt: skip
SUCCESS, STAGED = "success", "staged"


def to_jsonable(value):
    """A dataclass of dexjoco_env (spec, checkout, episode) as plain JSON types, enums by name."""

    def plain(item):
        if isinstance(item, Enum):
            return item.name
        if isinstance(item, dict):
            return {key: plain(sub) for key, sub in item.items()}
        return [plain(sub) for sub in item] if isinstance(item, (list, tuple)) else item

    return json.loads(json.dumps(plain(asdict(value))))


class DexJocoWrapper(TorchVecEnvWrapper):
    """Adapts a `DexJocoVecEnv`, or a reward layer around it."""

    def __init__(self, vec_env, spec, gamma: float, description: dict):
        super().__init__(vec_env, spec.observation.dim, spec.action.dim, spec.horizon)
        self.spec = spec
        self.gamma = gamma
        self._description = description
        # The pool reports an episode's log values in the step it ends and NaN elsewhere. Keep each env's last ones.
        self._last_episode: dict[str, torch.Tensor] = {}
        # Not its `episode_length`, which the trainer reports itself.
        self.extra_log_keys = ("nan", "success", *(measure.name for measure in spec.progress))

    def describe(self) -> dict:
        """For the run's provenance; the evaluation checks the task and the code against it."""
        return self._description

    def _host_reset(self):
        self._last_episode = {
            name: torch.full((self.num_envs,), torch.nan, device=self.device) for name in self.extra_log_keys
        }
        return super()._host_reset()

    def _log_columns(self, info) -> list[torch.Tensor]:
        """The mean over the envs' last finished episodes, repeated for every env; NaN until the first one ends."""
        columns = []
        for name in self.extra_log_keys:
            values = info["log"][name]
            self._last_episode[name] = torch.where(values.isnan(), self._last_episode[name], values)
            columns.append(self._last_episode[name].nanmean().expand(self.num_envs).contiguous())
        return columns


def build_pool(cfg_env, num_envs: int, run_seed: int, device: str, record_poses: bool = False) -> DexJocoVecEnv:
    factory = UpstreamFactory(cfg_env["task"], cfg_env["hand"])
    return DexJocoVecEnv(factory, cfg_env["worker_python"], num_envs, run_seed, device, record_poses=record_poses)


def dexjoco_checkout(worker_python: str) -> dict:
    """The dexjoco_env checkout of this process; raises unless the workers' interpreter has the same one."""
    client = checkout_state()
    reported = subprocess.run([worker_python, "-m", "dexjoco_env.version"], capture_output=True, text=True, check=False)
    if reported.returncode != 0:
        raise RuntimeError(
            f"{worker_python} cannot report its dexjoco_env checkout ({reported.stderr.strip()}). env.worker_python "
            "must be the interpreter of the environment where dexjoco_env is installed with its sim extra."
        )
    worker = CheckoutState.from_json(reported.stdout)
    if worker != client:
        raise RuntimeError(
            f"this process runs dexjoco_env {asdict(client)} but the workers run {asdict(worker)}. Factory and "
            "messages are pickled between them, so use one checkout for both environments."
        )
    return {**to_jsonable(client), "problems": client.problems()}


def worker_mujoco_version(worker_python: str) -> str | None:
    """The mujoco version of the workers' environment (this process does not import it); None if not installed."""
    probe = (
        "import importlib.metadata as m, json\n"
        "try: print(json.dumps(m.version('mujoco')))\n"
        "except m.PackageNotFoundError: print('null')"
    )
    reported = subprocess.run([worker_python, "-c", probe], capture_output=True, text=True, check=False)
    if reported.returncode != 0:
        raise RuntimeError(f"{worker_python} cannot report its mujoco version ({reported.stderr.strip()}).")
    return json.loads(reported.stdout)


def check_run_settings(cfg):
    """Refuses, before any worker starts, settings that would be ignored or cannot work."""
    unknown = sorted(set(cfg.env) - ENV_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"env.{', env.'.join(unknown)}: not read for DexJoCo, so it would be ignored. Remove it; the settings are "
            f"{sorted(ENV_CONFIG_KEYS)}."
        )
    if cfg.env.reward_scaling != 1.0:
        raise ValueError(
            f"env.reward_scaling={cfg.env.reward_scaling}: not applied to DexJoCo's rewards. Set it to 1.0."
        )
    if cfg.env.online_eval:
        raise ValueError(
            "env.online_eval=true: DexJoCo is not evaluated during training. Set it to false and score the checkpoints "
            "after the run with src.jaxrl.eval_dexjoco."
        )
    for name in ("num_trials", "num_seeds"):
        if cfg[name] != 1:
            raise ValueError(
                f"{name}={cfg[name]}: a DexJoCo run is one trial with one seed, because one pool of simulators cannot "
                f"serve several. Set {name}=1 and start one run per seed."
            )
    if cfg.env.reward not in (SUCCESS, STAGED):
        raise ValueError(f"env.reward={cfg.env.reward!r}: use {SUCCESS!r} or {STAGED!r}.")
    if cfg.env.reward == STAGED:
        if cfg.env.task not in STAGED_POTENTIALS:
            raise ValueError(
                f"env.reward={STAGED!r}: dexjoco_env has no staged potential for {cfg.env.task!r}, only for "
                f"{sorted(STAGED_POTENTIALS)}. Use env.reward={SUCCESS!r}."
            )
        # Shaping shifts every value by minus the state's potential, whose maximum is half of SUCCESS_SCALE.
        lowest, highest = -SUCCESS_SCALE / 2, SUCCESS_SCALE
        if cfg.hyperparameters.vmin > lowest or cfg.hyperparameters.vmax < highest:
            raise ValueError(
                f"env.reward={STAGED!r} has values from {lowest} to {highest}, before the entropy term, but the "
                f"critic's range is vmin={cfg.hyperparameters.vmin} to vmax={cfg.hyperparameters.vmax}: it would clip them. Set "
                "env.vmin and env.vmax for this reward, with some room for the entropy term."
            )


def _run_gamma(configured: float | None, task_gamma: float) -> float:
    if configured is not None and configured != task_gamma:
        raise ValueError(
            f"hyperparameters.gamma={configured}, but the task defines {task_gamma} and every method trains with the "
            "task's discount. Set it to null."
        )
    return task_gamma


def make_dexjoco_env(cfg) -> DexJocoWrapper:
    check_run_settings(cfg)
    checkout = dexjoco_checkout(cfg.env.worker_python)
    if checkout["problems"] and not cfg.diagnostic:
        raise RuntimeError(
            "the dexjoco_env checkout is not what its commit says, so this run's score could not be reported:\n  "
            + "\n  ".join(checkout["problems"])
            + "\nCommit or stash the changes in dexjoco_env, and run dexjoco-env-setup for the simulator. Or set "
            "diagnostic=true for a run that is not meant to be reported."
        )
    pool = build_pool(cfg.env, cfg.hyperparameters.num_envs, cfg.seed, cfg.env.device)
    atexit.register(pool.close)  # the workers must not outlive a run that fails
    try:
        spec = pool.spec
        if spec.end_semantics is not EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES:
            raise ValueError(
                f"task {spec.task!r} ends its episodes as {spec.end_semantics.name}; REPPO's targets are tested only "
                "for SUCCESS_TERMINATES_HORIZON_TRUNCATES. Another rule needs its own test first."
            )
        gamma = _run_gamma(cfg.hyperparameters.gamma, spec.gamma)
        env = pool
        if cfg.env.reward == STAGED:
            # Shaping leaves the best policy unchanged only with the discount the method itself trains with.
            env = PotentialShaping(pool, STAGED_POTENTIALS[spec.task], gamma, SUCCESS_SCALE)
        description = {
            "kind": "dexjoco",
            "spec": to_jsonable(spec),
            "dexjoco_env": checkout,
            "worker_mujoco": worker_mujoco_version(cfg.env.worker_python),
            "reward": repr(DEFAULT_REWARD) if env is pool else f"{STAGED} (gamma {gamma}, success {SUCCESS_SCALE})",
        }
        return DexJocoWrapper(env, spec, gamma, description)
    except BaseException:
        pool.close()
        raise
