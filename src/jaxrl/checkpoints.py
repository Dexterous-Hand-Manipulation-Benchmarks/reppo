"""Names of the trainer's Orbax checkpoints, shared by training and evaluation."""
from pathlib import Path

import jax
import orbax.checkpoint as ocp

DEFAULT_CHECKPOINT_DIR = "checkpoints"
STEP_CHECKPOINT = "checkpoint_seed_{seed}_step_{step}"
FINAL_CHECKPOINT = "checkpoint_seed_{seed}_final"


def checkpoint_dir(run_dir: Path, configured: str | None) -> Path:
    """The run's checkpoint dir: relative to the run dir unless configured as an absolute path."""
    return Path(run_dir).resolve() / (configured or DEFAULT_CHECKPOINT_DIR)


def make_checkpointer() -> ocp.StandardCheckpointer:
    # Compatibility patch: this Orbax version reports to monitoring hooks that this JAX version lacks.
    for name in ("record_scalar", "record_event_duration_secs"):
        if not hasattr(jax.monitoring, name):
            setattr(jax.monitoring, name, lambda *args, **kwargs: None)
    return ocp.StandardCheckpointer()
