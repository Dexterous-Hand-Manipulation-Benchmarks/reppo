"""The deterministic policy of a saved training state, for the evaluation scripts."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import torch
from flax import nnx

from src.env_utils.jax_wrappers import MAX_ACTION, normalize
from src.env_utils.torch_vec_env import jax_to_torch, synchronize, torch_to_jax
from src.jaxrl.checkpoints import make_checkpointer
from src.jaxrl.provenance import CONFIG_FILENAME
from src.networks.jax_models import SACActorNetworks


class Checkpoint(NamedTuple):
    actor: SACActorNetworks
    obs_mean: jax.Array | None  # None: the run did not normalise observations
    obs_var: jax.Array | None
    obs_norm_eps: float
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
        obs_norm_eps=hyperparameters["obs_norm_eps"],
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
            obs = normalize(obs, checkpoint.obs_mean, checkpoint.obs_var, checkpoint.obs_norm_eps)
        return jnp.clip(nnx.merge(graphdef, params).det_action(obs), -MAX_ACTION, MAX_ACTION)

    def policy(obs: torch.Tensor) -> torch.Tensor:
        synchronize(obs.device)
        return jax_to_torch(act(params, torch_to_jax(obs)).block_until_ready())

    return policy


def earlier_checkpoints(directory: Path, env_steps: int) -> list[str]:
    """The step checkpoints before `env_steps`, ascending; the one at the end of training is the final checkpoint."""
    matches = [re.fullmatch(r"checkpoint_seed_\d+_step_(\d+)", path.name) for path in directory.iterdir()]
    earlier = [(int(match[1]), match[0]) for match in matches if match and int(match[1]) < env_steps]
    return [name for _, name in sorted(earlier)]
