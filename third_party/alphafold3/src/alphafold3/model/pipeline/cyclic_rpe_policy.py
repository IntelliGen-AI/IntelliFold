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

"""Declared residue-interval policy for cyclic relative positional encoding.

Intervals use 1-based residue indices (`1 <= start_residue_index < end_residue_index`)
matching `TokenFeatures.residue_index` (where `0` is padding) and AlphaFold 3
JSON `bondedAtomPairs`. Every candidate wraps the original linear residue
offset. Overlapping intervals select the strictly shorter wrapped offset, so a
residue pair is never wrapped repeatedly. Exactly opposite residues on an
even-length ring retain their original sign.
"""

POLICY = 'residue_interval_minabs_v2'
SCHEMA = 'declared_cycles_v2'


def validate_config(config):
  """Validate a declared_cycles_v2 mapping and return sorted unique intervals."""
  if (
      not isinstance(config, dict)
      or config.get('policy') != POLICY
      or not isinstance(config.get('cycles'), list)
  ):
    raise ValueError(
        'Cyclic RPE requires an explicit declared_cycles_v2 configuration'
    )
  cycles = []
  seen = set()
  for cycle in config['cycles']:
    if not isinstance(cycle, dict):
      raise ValueError('Each cycle entry must be a JSON object')
    key = tuple(
        cycle[name]
        for name in ('asym_id', 'start_residue_index', 'end_residue_index')
    )
    if any(isinstance(x, bool) or not isinstance(x, int) for x in key):
      raise ValueError('Native asym and residue indices must be integers')
    if key[0] < 1 or key[1] < 1 or key[2] <= key[1]:
      raise ValueError(
          'Invalid 1-based residue interval: expected asym_id >= 1 and '
          '1 <= start_residue_index < end_residue_index'
      )
    if key not in seen:
      seen.add(key)
      cycles.append(key)
  if (
      not cycles
      and config.get('empty_interval_reason')
      != 'cross_chain_native_RPE_by_policy'
  ):
    raise ValueError(
        'An empty cycle list needs an explicit cross-chain policy'
    )
  return tuple(sorted(cycles))


def circular_offset(offset, residue_index, asym_id, config, xp):
  """Wrap pairwise residue offsets inside declared cyclic residue intervals."""
  cycles = validate_config(config)
  result = offset
  for chain, start, end in cycles:
    length = end - start + 1
    inside = (
        (asym_id == chain)
        & (residue_index >= start)
        & (residue_index <= end)
    )
    ring_pairs = inside[:, None] & inside[None, :]
    wrapped = xp.where(
        offset > length / 2,
        offset - length,
        xp.where(offset < -length / 2, offset + length, offset),
    )
    result = xp.where(
        ring_pairs & (xp.abs(wrapped) < xp.abs(result)),
        wrapped,
        result,
    )
  return result
