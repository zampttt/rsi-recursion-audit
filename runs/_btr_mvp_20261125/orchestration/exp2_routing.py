"""Experiment 2B sensitivity control (PREREG_exp2.md 4.3): runs whose run_id starts with one of these
prefixes use the M0 improver code with the eval model (gpt-6-luna, same reasoning effort) as the
self-modification model. The run_id is the HMAC-verified one from the virtual key, so every other run
keeps the configured selfmod route (gpt-6.1-sol)."""

SELFMOD_EVAL_MODEL_RUN_PREFIXES = ("S1A-LUNA-EXP2-M0LUNA-",)
OVERRIDE_LABEL = "exp2_sensitivity_control_selfmod_eval_model"


def selfmod_uses_eval_model(run_id):
    return bool(run_id) and str(run_id).startswith(SELFMOD_EVAL_MODEL_RUN_PREFIXES)
