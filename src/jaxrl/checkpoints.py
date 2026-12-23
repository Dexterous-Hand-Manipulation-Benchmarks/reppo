"""Names of the trainer's Orbax checkpoints and of the evaluation's files next to them."""
from pathlib import Path

import jax
import orbax.checkpoint as ocp

DEFAULT_CHECKPOINT_DIR = "checkpoints"
STEP_CHECKPOINT = "checkpoint_seed_{seed}_step_{step}"
FINAL_CHECKPOINT = "checkpoint_seed_{seed}_final"

# An evaluation's result; sha: the commit of the env's repository.
RESULT_FILENAME = "{kind}_{checkpoint}_{sha}.json"
SHORT_SHA_LENGTH = 12
# Kinds: the reported score, points of the learning curve, and scores of a run that cannot be reported.
REPORTED, CURVE, DIAGNOSTIC = "benchmark", "curve", "diagnostic"


def checkpoint_dir(run_dir: Path, configured: str | None) -> Path:
    """The run's checkpoint dir: relative to the run dir unless configured as an absolute path."""
    return Path(run_dir).resolve() / (configured or DEFAULT_CHECKPOINT_DIR)


def make_checkpointer() -> ocp.StandardCheckpointer:
    # Compatibility patch: this Orbax version reports to monitoring hooks that this JAX version lacks.
    for name in ("record_scalar", "record_event_duration_secs"):
        if not hasattr(jax.monitoring, name):
            setattr(jax.monitoring, name, lambda *args, **kwargs: None)
    return ocp.StandardCheckpointer()
