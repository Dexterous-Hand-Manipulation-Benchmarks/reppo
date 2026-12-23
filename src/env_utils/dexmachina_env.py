"""DexMachina's benchmark task (Genesis, PyTorch) as an env for the JAX trainer.

The task is dexmachina's own (`dexmachina.envs.benchmark_task`): a run chooses hand, clip, seed and the number of envs,
every other env setting is fixed there. Training steps go through dexmachina's `DexMachinaVecEnv`; the trained policy is
scored afterwards by `src.jaxrl.eval_dexmachina`.
"""
import random
from typing import Dict

import jax  # before Genesis: importing jaxlib after taichi can crash the interpreter

import genesis as gs
import gymnax
import jax.numpy as jnp
import numpy as np
import torch
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec
from dexmachina.envs.spec import EnvSpec
from dexmachina.envs.vec_env import DexMachinaVecEnv
from flax import struct
from gymnax.environments.environment import Environment
from gymnax.environments.spaces import Box
from jax.dlpack import from_dlpack as jax_from_dlpack, to_dlpack as jax_to_dlpack
from torch.utils.dlpack import from_dlpack as pt_from_dlpack, to_dlpack as pt_to_dlpack

# Genesis' GPU backend runs on the first visible GPU; pick another GPU with CUDA_VISIBLE_DEVICES.
DEXMACHINA_DEVICES = ("cpu", "cuda", "cuda:0")

# Published only on steps where an env reset, with one row per reset env: no fixed shape to hand to JAX.
DEX_LOG_KEY_BLOCKLIST = frozenset({"episode_rew"})

# What this route reads of the env config. Every other env setting belongs to the task.
ENV_CONFIG_KEYS = frozenset({"type", "name", "device", "hand", "clip", "online_eval", "reward_scaling", "vmin", "vmax"})

_GENESIS_INITIALIZED = False


# --- Zero-Copy DLPack Memory Converters ---
def torch_to_jax(pt_tensor: torch.Tensor) -> jax.Array:
    """Converts a PyTorch GPU Tensor to a JAX GPU Array without copying memory."""
    if not pt_tensor.is_contiguous():
        pt_tensor = pt_tensor.contiguous()
    return jax_from_dlpack(pt_to_dlpack(pt_tensor))


def jax_to_torch(jax_array: jax.Array) -> torch.Tensor:
    """Converts a JAX GPU Array to a PyTorch GPU Tensor without copying memory."""
    return pt_from_dlpack(jax_to_dlpack(jax_array))


def synchronize(device: torch.device):
    # JAX reads the tensors through DLPack without a copy, so the CUDA kernels writing them must have finished.
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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


@struct.dataclass
class DexmachinaState:
    time: jnp.ndarray
    truncated: jnp.ndarray  # Added for NormalizeVec wrapper
    info: Dict[str, jnp.ndarray]


class DexmachinaGymnaxWrapper(Environment):
    """Adapts a `DexMachinaVecEnv` for JAX/Gymnax pipelines. The object's assistive gains follow the env's own clock."""

    def __init__(self, vec_env: DexMachinaVecEnv, seed: int):
        super().__init__()
        self.env = vec_env
        self.spec = vec_env.spec
        self.num_envs = vec_env.num_envs
        self.device = torch.device(vec_env.device)
        base_env = vec_env.env
        self.obs_dim = base_env.obs_dim
        self.action_dim = base_env.action_dim
        self.max_episode_steps = int(base_env.max_episode_length)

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

    # ---------------------------------------------------------
    # HOST FUNCTIONS (Run standard PyTorch + DLPack outside JIT)
    # ---------------------------------------------------------
    def _host_reset(self):
        obs, _ = self.env.reset()
        synchronize(self.device)
        return torch_to_jax(obs)

    def _host_step(self, actions_jax):
        # The env only ever updates this dict, so an entry it stopped writing would keep its last value.
        self.env.env.extras["log"] = {}
        obs, reward, terminated, truncated, info = self.env.step(jax_to_torch(actions_jax))
        if not torch.isfinite(reward).all():
            bad = (~torch.isfinite(reward)).nonzero().flatten().tolist()
            raise ValueError(
                f"DexMachina returned a non-finite reward for envs {bad[:10]} ({len(bad)} in total). It replaces the "
                "reward of an env with NaN physics by -1, so this is a new failure: check the reward terms."
            )
        log = info["log"]
        changed = [key for key, shape in self._log_shapes.items() if _log_shape(log.get(key)) != shape]
        if changed:
            found = ", ".join(f"{key}: {self._log_shapes[key]} -> {_log_shape(log.get(key))}" for key in changed)
            raise ValueError(
                f"DexMachina's log no longer has the shapes of the warm-up step ({found}; None: missing or not a "
                "number). Logging zeros instead would look like a measurement. Find out why dexmachina's log changed."
            )
        columns = [_per_env_column(log[key], self.num_envs, self.device) for key in self.extra_log_keys]
        done = terminated | truncated
        # A time limit that is not part of the task. The benchmark task has none: the clip end is its real end.
        truncation = (truncated & ~terminated).to(torch.float32)
        metrics = torch.stack(columns, dim=-1)
        synchronize(self.device)
        return tuple(torch_to_jax(x) for x in (obs, reward, done, truncation, metrics))

    # ---------------------------------------------------------
    # JAX FUNCTIONS (JIT-Safe Callbacks)
    # ---------------------------------------------------------
    def reset(self, key, params=None):
        """JIT-safe reset using io_callback."""
        obs = jax.experimental.io_callback(
            self._host_reset, jax.ShapeDtypeStruct((self.num_envs, self.obs_dim), jnp.float32)
        )
        state = DexmachinaState(
            time=jnp.zeros(self.num_envs, dtype=jnp.float32),
            truncated=jnp.zeros(self.num_envs, dtype=jnp.float32),
            info={
                "steps": jnp.zeros(self.num_envs, dtype=jnp.int32),
                "truncation": jnp.zeros(self.num_envs, dtype=jnp.float32),
            },
        )
        return obs, obs, state  # the critic sees the policy's observation

    def step(self, key, state, action):
        """JIT-safe step using io_callback."""
        result_shapes = (
            jax.ShapeDtypeStruct((self.num_envs, self.obs_dim), jnp.float32),  # obs
            jax.ShapeDtypeStruct((self.num_envs,), jnp.float32),  # reward
            jax.ShapeDtypeStruct((self.num_envs,), jnp.bool_),  # done
            jax.ShapeDtypeStruct((self.num_envs,), jnp.float32),  # truncation
            jax.ShapeDtypeStruct((self.num_envs, len(self.extra_log_keys)), jnp.float32),  # log metrics
        )
        obs, reward, done, truncation, metrics = jax.experimental.io_callback(self._host_step, result_shapes, action)
        new_state = DexmachinaState(
            time=state.time + 1.0,
            truncated=truncation,
            info={"steps": state.info["steps"] + 1, "truncation": truncation},
        )
        info = {key: metrics[:, i] for i, key in enumerate(self.extra_log_keys)}
        return obs, obs, new_state, reward, done, info

    @property
    def default_params(self):
        return gymnax.EnvParams()

    @property
    def num_actions(self):
        return self.action_dim

    @property
    def num_obs(self):
        return self.obs_dim

    def action_space(self, params=None):
        return Box(low=-1.0, high=1.0, shape=(self.action_dim,))

    def observation_space(self, params=None):
        box = Box(low=-float("inf"), high=float("inf"), shape=(self.obs_dim,))
        return box, box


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
