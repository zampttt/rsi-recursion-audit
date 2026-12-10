"""Frozen Codex transport with the Luna study's model settings.

Reuses codex_backend.complete unchanged so the only difference from the Sol
runs is the model and effort read from configs/study1a_luna.yaml.
"""
from pathlib import Path

import yaml

import codex_backend

CONFIG = Path(__file__).resolve().parents[1] / 'configs/study1a_luna.yaml'
_cfg = yaml.safe_load(CONFIG.read_text())
if _cfg['selfmod_model'] != _cfg['eval_model']:
    raise ValueError('PROTOCOL 15.3 requires one model for every role')
if _cfg['selfmod_reasoning_effort'] != _cfg['eval_reasoning_effort']:
    raise ValueError('The shared transport supports a single reasoning effort')

# complete() reads these module globals at call time.
codex_backend.MODEL = MODEL = _cfg['eval_model']
codex_backend.EFFORT = EFFORT = _cfg['eval_reasoning_effort']
CLI_VERSION = codex_backend.CLI_VERSION
complete = codex_backend.complete
