"""DexMachina's benchmark task (Genesis, PyTorch) as an env for the JAX trainer.

The task is dexmachina's own (`dexmachina.envs.benchmark_task`): a run chooses hand, clip, seed and the number of envs,
every other env setting is fixed there. Training steps go through dexmachina's `DexMachinaVecEnv`; the trained policy is
scored afterwards by `src.jaxrl.eval_dexmachina`.
"""
import random

import jax  # before Genesis: importing jaxlib after taichi can crash the interpreter

import genesis as gs
import numpy as np
import torch
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec
from dexmachina.envs.spec import EnvSpec
from dexmachina.envs.vec_env import DexMachinaVecEnv

from src.env_utils.torch_vec_env import TorchVecEnvWrapper, synchronize

# Genesis' GPU backend runs on the first visible GPU; pick another GPU with CUDA_VISIBLE_DEVICES.
DEXMACHINA_DEVICES = ("cpu", "cuda", "cuda:0")

# Published only on steps where an env reset, with one row per reset env: no fixed shape to hand to JAX.
DEX_LOG_KEY_BLOCKLIST = frozenset({"episode_rew"})

# What this route reads of the env config. Every other env setting belongs to the task.
ENV_CONFIG_KEYS = frozenset({"type", "name", "device", "hand", "clip", "online_eval", "reward_scaling", "vmin", "vmax"})

_GENESIS_INITIALIZED = False


def _log_shape(value) -> tuple[int, ...] | None:
    """() for a scalar; None for something that is neither a tensor nor a number."""
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    return () if isinstance(value, (int, float)) else None


def _per_env_column(value, num_envs: int, device: torch.device) -> torch.Tensor:
    """One float per env: trailing dims are averaged, a scalar is repeated."""
    if isinstance(value, torch.Tensor) and value.ndim > 0:
        return value.to(torch.float32).reshape(num_envs, -1).mean(dim=-1)
    return torch.full((num_envs,), float(value), dtype=torch.float32, device=device)


class DexmachinaGymnaxWrapper(TorchVecEnvWrapper):
    """Adapts a `DexMachinaVecEnv` for JAX/Gymnax pipelines. The object's assistive gains follow the env's own clock."""

    def __init__(self, vec_env: DexMachinaVecEnv, seed: int):
        base_env = vec_env.env
        super().__init__(vec_env, base_env.obs_dim, base_env.action_dim, base_env.max_episode_length)
        self.spec = vec_env.spec

        # Force Genesis to compile its physics kernels on the main thread
        # before JAX takes over and locks the GPU context.
        print("Warming up Genesis and PyTorch kernels...")
        # The warm-up is no training: the curriculum must not count it.
        base_env.record_curriculum = False
        try:
            base_env.reset()
            base_env.step(torch.zeros((self.num_envs, self.action_dim), device=self.device))
        finally:
            base_env.record_curriculum = True
        synchronize(self.device)
        print("Genesis warmup complete!")

        # Read off a real step, because the reward config decides which keys exist, and before JAX traces anything,
        # because they fix the io_callback's output width. LogWrapper.reset() needs them for its carried state.
        shapes = {key: _log_shape(value) for key, value in base_env.extras["log"].items()}
        self._log_shapes = {
            key: shapes[key]
            for key in sorted(shapes.keys() - DEX_LOG_KEY_BLOCKLIST)
            if shapes[key] is not None and shapes[key][:1] in ((), (self.num_envs,))  # a scalar or one row per env
        }
        self.extra_log_keys = tuple(self._log_shapes)
        skipped = sorted(shapes.keys() - self._log_shapes.keys() - DEX_LOG_KEY_BLOCKLIST)
        if skipped:
            print(f"[ENV] not logged, neither a scalar nor one row per env: {skipped}")
        # The warm-up drew from the global RNGs, and the env draws its random start frames from them: training starts
        # from the run seed. REPPO's own randomness comes from JAX keys.
        seed_global_rngs(seed)

    def _host_step(self, actions_jax):
        # The env only ever updates this dict, so an entry it stopped writing would keep its last value.
        self.env.env.extras["log"] = {}
        return super()._host_step(actions_jax)

    def _log_columns(self, info) -> list[torch.Tensor]:
        log = info["log"]
        changed = [key for key, shape in self._log_shapes.items() if _log_shape(log.get(key)) != shape]
        if changed:
            found = ", ".join(f"{key}: {self._log_shapes[key]} -> {_log_shape(log.get(key))}" for key in changed)
            raise ValueError(
                f"DexMachina's log no longer has the shapes of the warm-up step ({found}; None: missing or not a "
                "number). Logging zeros instead would look like a measurement. Find out why dexmachina's log changed."
            )
        return [_per_env_column(log[key], self.num_envs, self.device) for key in self.extra_log_keys]


def init_genesis(seed: int, device: str):
    """gs.init() is process-global and raises if called twice. It also seeds random / numpy / torch."""
    if device not in DEXMACHINA_DEVICES:
        raise ValueError(
            f"env.device={device!r} is not supported for DexMachina; use one of {DEXMACHINA_DEVICES}. "
            "Genesis' GPU backend always runs on the first visible GPU: select another one with CUDA_VISIBLE_DEVICES."
        )
    global _GENESIS_INITIALIZED
    if _GENESIS_INITIALIZED:
        return
    gs.init(backend=gs.cpu if device == "cpu" else gs.gpu, logging_level="warning", seed=seed)
    _GENESIS_INITIALIZED = True


def seed_global_rngs(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_spec(cfg) -> EnvSpec:
    """The benchmark task for this run's hand, clip, seed and number of envs."""
    return benchmark_spec(
        RunChoices(hand=cfg.env.hand, clip=cfg.env.clip, seed=cfg.seed, num_envs=cfg.hyperparameters.num_envs)
    )


def iterations_to_reach(env_steps: int, num_envs: int, num_steps: int) -> int:
    """Rounded up: a run must not stop short of its budget."""
    return -(-env_steps // (num_envs * num_steps))


def check_run_settings(cfg):
    """Refuses, before Genesis starts, a run whose settings the task would ignore or contradict."""
    unknown = sorted(set(cfg.env) - ENV_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"env.{', env.'.join(unknown)}: dexmachina's benchmark task fixes its env settings, so these would be "
            f"ignored. Remove them; a run chooses {sorted(ENV_CONFIG_KEYS)}."
        )
    if cfg.env.reward_scaling != 1.0:
        raise ValueError(
            f"env.reward_scaling={cfg.env.reward_scaling}: the benchmark task fixes the rewards, so it would be "
            "ignored. Set it to 1.0."
        )
    if cfg.env.online_eval:
        raise ValueError(
            "env.online_eval=true: DexMachina is not evaluated during training. Set it to false and score the "
            "checkpoints after the run with src.jaxrl.eval_dexmachina."
        )
    for name in ("num_trials", "num_seeds"):
        if cfg[name] != 1:
            raise ValueError(
                f"{name}={cfg[name]}: a DexMachina run is one trial with one seed, because the simulator's curriculum "
                f"clock runs once through the budget and one simulator cannot serve several seeds. Set {name}=1 and "
                "start one run per seed."
            )
    hyper = cfg.hyperparameters
    batch = hyper.num_envs * hyper.num_steps
    iterations = hyper.total_time_steps // batch
    budget = run_spec(cfg).budget_env_steps
    budget_iterations = iterations_to_reach(budget, hyper.num_envs, hyper.num_steps)
    if iterations != budget_iterations and not cfg.diagnostic:
        raise ValueError(
            f"this run would train {iterations * batch} env steps ({iterations} iterations of {batch}), but the "
            f"benchmark task's budget of {budget} is {budget_iterations * batch} ({budget_iterations} iterations), so "
            f"its score could not be reported. Set hyperparameters.total_time_steps={budget_iterations * batch}, or "
            "diagnostic=true for a run that is not meant to be reported."
        )


def make_dexmachina_env(cfg) -> DexmachinaGymnaxWrapper:
    # JAX must find its devices before Genesis starts.
    jax.devices()
    init_genesis(cfg.seed, cfg.env.device)
    # The benchmark task sets every reward weight, so there are no reward overrides.
    vec_env = DexMachinaVecEnv.from_spec(run_spec(cfg), cfg.env.device, {})
    return DexmachinaGymnaxWrapper(vec_env, cfg.seed)
