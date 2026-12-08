# Copyright 2026 IntelliGen-AI and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in CLI configuration for cyclic peptide JAX inference."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

CYCLE_ENV_NAME = 'INTFOLD_CYCLIC_CONFIG_JSON'
ATOMIZE_ENV_NAME = 'INTFOLD_ATOMIZE_RESIDUES_JSON'

_REQUIRED_ENGINE_MODULES = (
    'alphafold3.model.pipeline.bond_atomization',
    'alphafold3.model.pipeline.bond_chemistry',
    'alphafold3.model.pipeline.cyclic_bonds',
    'alphafold3.model.pipeline.cyclic_rpe_policy',
)


def verify_engine_support() -> None:
  """Check that the installed alphafold3 engine includes cyclic support."""
  missing = [
      mod for mod in _REQUIRED_ENGINE_MODULES
      if importlib.util.find_spec(mod) is None
  ]
  if missing:
    raise ValueError(
        'the installed alphafold3 engine does not include cyclic support '
        f'(missing: {", ".join(missing)}). Rebuild it from this repository '
        'with `pip install --no-cache-dir --force-reinstall --no-deps '
        './third_party/alphafold3`.'
    )


def configure(args, af3_extra: list[str]) -> bool:
  """Validate and bind opt-in cyclic RPE / atomization settings to one input.

  Returns:
    True if cyclic RPE or bonded-residue atomization is enabled; False when
    running standard non-cyclic inference (no-op).
  """
  atomize = bool(getattr(args, 'atomize_bonded_residues', False))
  # Never let a residue selection inherited from an outer shell silently enable
  # bonded-residue atomization. The CLI always derives it from INPUT.
  if not atomize and ATOMIZE_ENV_NAME in os.environ:
    raise ValueError(
        f'{ATOMIZE_ENV_NAME} is set but --atomize-bonded-residues is absent. '
        'Unset it for standard inference, or pass --atomize-bonded-residues '
        'to derive the selection from this input JSON.'
    )

  config_file = getattr(args, 'cyclic_config', None)
  env_cycle_raw = os.environ.get(CYCLE_ENV_NAME)
  has_cycle_config = bool(config_file) or bool(
      env_cycle_raw and env_cycle_raw.strip()
  )
  if not has_cycle_config and not atomize:
    return False

  if args.gpus is not None or not Path(args.input).is_file():
    raise ValueError(
        'cyclic inference requires one input JSON file per process; '
        'directory mode and --gpus cannot share a per-input cyclic or '
        'atomization configuration.'
    )
  for flag in af3_extra:
    name = flag.split('=', 1)[0]
    if name in {'--input_dir', '--json_path', '--work_queue_dir'}:
      raise ValueError(
          f'cyclic inference cannot override its single input with {name}.'
      )

  try:
    fold_input = json.loads(Path(args.input).read_text())
  except (OSError, ValueError) as exc:
    raise ValueError(f'cannot read input JSON: {exc}') from exc
  if not isinstance(fold_input, dict) or not isinstance(
      fold_input.get('sequences'), list
  ):
    raise ValueError(
        'cyclic inference requires one AF3 input object with a sequences list.'
    )

  verify_engine_support()

  summary_parts = []
  if has_cycle_config:
    if config_file:
      try:
        raw = Path(config_file).read_text()
      except OSError as exc:
        raise ValueError(f'cannot read --cyclic-config: {exc}') from exc
    else:
      raw = env_cycle_raw
    try:
      config = json.loads(raw)
    except ValueError as exc:
      raise ValueError(f'invalid cycle JSON: {exc}') from exc
    if not isinstance(config, dict):
      raise ValueError('the cycle configuration must be a JSON object.')
    from alphafold3.model.pipeline import cyclic_rpe_policy

    try:
      cycles = cyclic_rpe_policy.validate_config(config)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
      raise ValueError(f'invalid cyclic configuration: {exc}') from exc
    os.environ[CYCLE_ENV_NAME] = json.dumps(config, separators=(',', ':'))
    summary_parts.append(f'cycles={len(cycles)}')

  if atomize:
    from alphafold3.model.pipeline import bond_atomization

    try:
      selected = bond_atomization.residues_from_input_json(fold_input)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
      raise ValueError(f'invalid atomization endpoints in INPUT: {exc}') from exc
    os.environ[ATOMIZE_ENV_NAME] = json.dumps(
        [list(pair) for pair in sorted(selected)], separators=(',', ':')
    )
    summary_parts.append(f'atomized_residues={len(selected)}')

  print(
      f'[intellifold] cyclic inference enabled ({", ".join(summary_parts)})',
      flush=True,
  )
  return True
