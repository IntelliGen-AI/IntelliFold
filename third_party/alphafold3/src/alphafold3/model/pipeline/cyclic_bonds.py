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

"""Opt-in polymer-polymer bond features and cyclic relative positional encoding.

All helpers are no-ops by default unless cyclic configuration
(`INTFOLD_CYCLIC_CONFIG_JSON`), bonded-residue atomization
(`INTFOLD_ATOMIZE_RESIDUES_JSON`), or explicit polymer-polymer bond retention
(`INTFOLD_RETAIN_POLYMER_BONDS=1`) is enabled.
"""

from __future__ import annotations

import copy
import dataclasses
from functools import lru_cache
import json
import os

from alphafold3.model.pipeline import bond_atomization
from alphafold3.model.pipeline import cyclic_rpe_policy

CYCLE_ENV_NAME = 'INTFOLD_CYCLIC_CONFIG_JSON'
RETAIN_PP_ENV_NAME = 'INTFOLD_RETAIN_POLYMER_BONDS'


@lru_cache(maxsize=8)
def _parse_cycle_config(raw: str) -> dict:
  config = json.loads(raw)
  cyclic_rpe_policy.validate_config(config)
  return config


def active_cycle_config() -> dict | None:
  """Return the validated cyclic RPE config from env, or None when disabled."""
  raw = os.environ.get(CYCLE_ENV_NAME)
  if raw is None or not raw.strip():
    return None
  return copy.deepcopy(_parse_cycle_config(raw))


def retain_polymer_bonds() -> bool:
  """Whether polymer-polymer covalent bonds and terminal updates are active."""
  if active_cycle_config() is not None:
    return True
  if bond_atomization.selected_residues():
    return True
  flag = os.environ.get(RETAIN_PP_ENV_NAME, '').strip().lower()
  return flag in {'1', 'true', 'yes'}


def polymer_bonds(struct):
  """Extract inter-residue polymer-polymer covalent bonds as an AtomLayout."""
  if not struct.bonds:
    return None
  import numpy as np
  from alphafold3.constants import mmcif_names
  from alphafold3.model.atom_layout import atom_layout

  a, b = struct.bonds.get_atom_indices(struct.atom_key)
  mask = (
      np.isin(struct.chain_type[a], list(mmcif_names.POLYMER_CHAIN_TYPES))
      & np.isin(struct.chain_type[b], list(mmcif_names.POLYMER_CHAIN_TYPES))
      & (
          (struct.chain_id[a] != struct.chain_id[b])
          | (struct.res_id[a] != struct.res_id[b])
      )
  )
  bond_types = getattr(struct.bonds, 'type', None)
  if bond_types is not None:
    mask = mask & (bond_types == mmcif_names.COVALENT_BOND)
  if not mask.any():
    return None
  a, b = a[mask], b[mask]
  layout = atom_layout.AtomLayout(
      atom_name=np.stack(
          [struct.atom_name[a], struct.atom_name[b]], axis=1
      ).astype(object),
      res_id=np.stack([struct.res_id[a], struct.res_id[b]], axis=1),
      chain_id=np.stack(
          [struct.chain_id[a], struct.chain_id[b]], axis=1
      ).astype(object),
  )
  return atom_layout.fill_in_optional_fields(
      layout, reference_atoms=atom_layout.atom_layout_from_structure(struct)
  )


def append_bonds(existing, extra):
  """Concatenate two bond AtomLayouts, handling None/empty existing layouts."""
  if extra is None or not extra.atom_name.size:
    return existing
  if existing is None or not existing.atom_name.size:
    return extra
  import numpy as np
  from alphafold3.model.atom_layout import atom_layout

  return atom_layout.AtomLayout(**{
      f.name: (
          np.concatenate(
              [getattr(existing, f.name), getattr(extra, f.name)], axis=0
          )
          if getattr(existing, f.name) is not None
          and getattr(extra, f.name) is not None
          else None
      )
      for f in dataclasses.fields(existing)
  })


def token_endpoint_names(all_tokens, bond_layout, renamed):
  """Resolve polymer-polymer bond endpoints to representative or atom tokens."""
  import numpy as np
  from alphafold3.constants import mmcif_names

  # Return a copy (never mutate caller's array in place) and preserve standard
  # ligand/polymer endpoint handling outside polymer-polymer rows.
  result = renamed.copy()
  pp = np.isin(
      bond_layout.chain_type, list(mmcif_names.POLYMER_CHAIN_TYPES)
  ).all(axis=1)
  for row in np.flatnonzero(pp):
    for end in range(2):
      same = (
          (all_tokens.chain_id == bond_layout.chain_id[row, end])
          & (all_tokens.res_id == bond_layout.res_id[row, end])
      )
      candidates = np.flatnonzero(same)
      if len(candidates) == 0:
        # Leave out-of-crop endpoints unchanged so downstream bond_is_in_crop
        # drops the bond cleanly.
        continue
      if len(candidates) == 1:
        result[row, end] = all_tokens.atom_name[candidates[0]]
      else:
        exact = np.flatnonzero(
            same & (all_tokens.atom_name == bond_layout.atom_name[row, end])
        )
        if len(exact) != 1:
          raise ValueError(
              'Polymer-polymer bond endpoint has no unique representative or'
              ' atomized token'
          )
        result[row, end] = all_tokens.atom_name[exact[0]]
  return result


def verify_token_features(all_tokens, chain_to_asym_id, residue_index, asym_id):
  """Cross-check active cycle intervals against actual TokenFeatures tensors."""
  config = active_cycle_config()
  if config is None:
    return
  import numpy as np

  for cycle in config['cycles']:
    expected_asym = cycle['asym_id']
    chain_id = cycle.get('chain_id')
    if chain_id is not None:
      actual_asym = chain_to_asym_id.get(chain_id)
      if actual_asym != expected_asym:
        raise ValueError(
            f'Cyclic config chain {chain_id!r} resolved to asym_id='
            f'{actual_asym}, expected {expected_asym}'
        )
    chain_res = set(
        int(r) for r in np.asarray(residue_index)[np.asarray(asym_id) == expected_asym]
    )
    if not chain_res:
      raise ValueError(
          f'Cyclic config asym_id={expected_asym} is absent from TokenFeatures'
      )
    start = cycle['start_residue_index']
    end = cycle['end_residue_index']
    if start not in chain_res or end not in chain_res:
      raise ValueError(
          f'Cyclic interval [{start}, {end}] on asym_id={expected_asym} '
          f'does not match present 1-based residue indices '
          f'[{min(chain_res)}..{max(chain_res)}]'
      )


def circular_offset(offset, residue_index, asym_id):
  """Apply cyclic RPE wrapping when configured, else return offset unchanged."""
  config = active_cycle_config()
  if config is None:
    return offset
  import jax.numpy as jnp

  return cyclic_rpe_policy.circular_offset(
      offset, residue_index, asym_id, config, jnp
  )
