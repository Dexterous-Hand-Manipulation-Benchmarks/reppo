"""A vector env on PyTorch tensors (Gymnasium's vector API with same-step autoreset) as an env for the JAX trainer."""

import gymnax
import jax
import jax.numpy as jnp
import torch
from flax import struct
from gymnax.environments.environment import Environment
from gymnax.environments.spaces import Box
from jax.dlpack import from_dlpack as jax_from_dlpack, to_dlpack as jax_to_dlpack
from torch.utils.dlpack import from_dlpack as pt_from_dlpack, to_dlpack as pt_to_dlpack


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


@struct.dataclass
class TorchVecEnvState:
    time: jnp.ndarray
    truncated: jnp.ndarray  # Added for NormalizeVec wrapper
    info: dict[str, jnp.ndarray]


class TorchVecEnvWrapper(Environment):
    """Runs the vec env in host callbacks and hands its tensors over through DLPack.

    A subclass sets `extra_log_keys` before JAX traces anything (they fix the callback's output width, and
    LogWrapper.reset() needs them for its carried state) and returns one column per key from `_log_columns`.
    """

    extra_log_keys: tuple[str, ...] = ()

    def __init__(self, vec_env, obs_dim: int, action_dim: int, max_episode_steps: int):
        super().__init__()
        self.env = vec_env
        self.num_envs = vec_env.num_envs
        self.device = torch.device(vec_env.device)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.max_episode_steps = int(max_episode_steps)

    def _log_columns(self, info) -> list[torch.Tensor]:
        """One float32 tensor of shape (num_envs,) per entry of `extra_log_keys`, from the step's info."""
        raise NotImplementedError

    # ---------------------------------------------------------
    # HOST FUNCTIONS (Run standard PyTorch + DLPack outside JIT)
    # ---------------------------------------------------------
    @staticmethod
    def _check_observation(obs):
        if not torch.isfinite(obs).all():
            raise ValueError(
                "The env returned a non-finite observation, which would corrupt the observation statistics of every "
                "env. It replaces diverged states itself, so this is a new failure."
            )

    def _host_reset(self):
        obs, _ = self.env.reset()
        self._check_observation(obs)
        synchronize(self.device)
        return torch_to_jax(obs)

    def _host_step(self, actions_jax):
        obs, reward, terminated, truncated, info = self.env.step(jax_to_torch(actions_jax))
        self._check_observation(obs)
        if not torch.isfinite(reward).all():
            bad = (~torch.isfinite(reward)).nonzero().flatten().tolist()
            raise ValueError(
                f"The env returned a non-finite reward for envs {bad[:10]} ({len(bad)} in total). It ends an episode "
                "with diverged physics with a finite reward, so this is a new failure: check the reward terms."
            )
        columns = self._log_columns(info)
        done = terminated | truncated
        # A time limit that is not part of the task: the trainer leaves such a row out of the critic loss.
        truncation = (truncated & ~terminated).to(torch.float32)
        metrics = torch.stack(columns, dim=-1) if columns else torch.zeros((self.num_envs, 0), device=self.device)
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
        state = TorchVecEnvState(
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
        new_state = TorchVecEnvState(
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
