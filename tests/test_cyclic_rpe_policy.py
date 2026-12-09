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

"""Unit tests for 1-based cyclic RPE interval policy and opt-in defaults."""

import json
import os
import unittest
from unittest import mock

import numpy as np

from alphafold3.model.pipeline import bond_atomization
from alphafold3.model.pipeline import cyclic_bonds
from alphafold3.model.pipeline.cyclic_rpe_policy import POLICY
from alphafold3.model.pipeline.cyclic_rpe_policy import circular_offset
from alphafold3.model.pipeline.cyclic_rpe_policy import validate_config


class CyclicRpePolicyTests(unittest.TestCase):

  def run_policy(self, cycles, residues, chains):
    r = np.array(residues)
    c = np.array(chains)
    offset = r[:, None] - r[None, :]
    config = {
        'policy': POLICY,
        'cycles': [
            dict(asym_id=a, start_residue_index=s, end_residue_index=e)
            for a, s, e in cycles
        ],
    }
    return offset, circular_offset(offset, r, c, config, np)

  def test_single_interval_1based_even_odd_atomized_and_padding(self):
    for length in [7, 8, 16]:
      # 1-based residue_index (1..length), atomized residue 1, another chain, and 0 padding.
      r_ring = np.repeat(np.arange(1, length + 1), [2] + [1] * (length - 1))
      r = list(r_ring) + [1, 2, 0, 0]
      c = [2] * len(r_ring) + [3, 3, 0, 0]
      original, actual = self.run_policy([(2, 1, length)], r, c)
      inside = np.array([True] * len(r_ring) + [False, False, False, False])
      wrapped = np.where(
          original > length / 2,
          original - length,
          np.where(original < -length / 2, original + length, original),
      )
      expected = np.where(inside[:, None] & inside[None, :], wrapped, original)
      np.testing.assert_array_equal(actual, expected)
      # Closure pair (residue 1, residue L) wraps to +1 / -1.
      self.assertEqual(actual[0, len(r_ring) - 1], 1)
      self.assertEqual(actual[len(r_ring) - 1, 0], -1)

  def test_nested_overlap_order_duplicates_and_antisymmetry(self):
    cycles = [(1, 1, 16), (1, 3, 10), (1, 8, 15), (2, 1, 8)]
    r = list(range(1, 19)) + list(range(1, 10))
    c = [1] * 18 + [2] * 9
    original, actual = self.run_policy(cycles, r, c)
    _, reverse = self.run_policy(list(reversed(cycles)) + cycles, r, c)
    np.testing.assert_array_equal(actual, reverse)
    np.testing.assert_array_equal(actual, -actual.T)
    np.testing.assert_array_equal(actual[:18, 18:], original[:18, 18:])
    self.assertEqual(actual[0, 17], original[0, 17])
    self.assertEqual(actual[2, 9], 1)

  def test_even_half_tie_preserves_original_direction(self):
    _, actual = self.run_policy([(1, 1, 8)], range(1, 9), [1] * 8)
    self.assertEqual(actual[0, 4], -4)
    self.assertEqual(actual[4, 0], 4)

  def test_cross_chain_empty_cycles_allowed_with_explicit_reason(self):
    cfg = {
        'policy': POLICY,
        'cycles': [],
        'empty_interval_reason': 'cross_chain_native_RPE_by_policy',
    }
    self.assertEqual(validate_config(cfg), ())

  def test_zero_based_and_invalid_cycles_rejected(self):
    invalid = [
        None,
        [],
        {},
        {'policy': POLICY, 'cycles': []},
        {'policy': 'wrong', 'cycles': [dict(asym_id=1, start_residue_index=1, end_residue_index=5)]},
        # 0-based start_residue_index=0 must be rejected (TokenFeatures.residue_index is 1-based, 0 is pad).
        {'policy': POLICY, 'cycles': [dict(asym_id=1, start_residue_index=0, end_residue_index=7)]},
        {'policy': POLICY, 'cycles': [dict(asym_id=1, start_residue_index=3, end_residue_index=3)]},
        {'policy': POLICY, 'cycles': [dict(asym_id=0, start_residue_index=1, end_residue_index=5)]},
        {'policy': POLICY, 'cycles': [dict(asym_id=True, start_residue_index=1, end_residue_index=5)]},
    ]
    for cfg in invalid:
      with self.subTest(cfg=cfg):
        with self.assertRaises(ValueError):
          validate_config(cfg)


class CyclicBondsOptInDefaultsTests(unittest.TestCase):

  def setUp(self):
    self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
    self._env_patch.start()
    for key in (
        cyclic_bonds.CYCLE_ENV_NAME,
        cyclic_bonds.RETAIN_PP_ENV_NAME,
        bond_atomization.ENV_NAME,
    ):
      os.environ.pop(key, None)

  def tearDown(self):
    self._env_patch.stop()

  def test_disabled_by_default_and_circular_offset_is_noop(self):
    self.assertIsNone(cyclic_bonds.active_cycle_config())
    self.assertFalse(cyclic_bonds.retain_polymer_bonds())
    r = np.arange(1, 9)
    offset = r[:, None] - r[None, :]
    out = cyclic_bonds.circular_offset(offset, r, np.ones(8, dtype=int))
    self.assertIs(out, offset)

  def test_enabled_when_cycle_config_or_atomization_or_retain_flag_set(self):
    cfg = {
        'policy': POLICY,
        'cycles': [dict(asym_id=1, start_residue_index=1, end_residue_index=8)],
    }
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps(cfg)
    self.assertEqual(cyclic_bonds.active_cycle_config(), cfg)
    self.assertTrue(cyclic_bonds.retain_polymer_bonds())

    os.environ.pop(cyclic_bonds.CYCLE_ENV_NAME)
    self.assertFalse(cyclic_bonds.retain_polymer_bonds())

    os.environ[bond_atomization.ENV_NAME] = '[["A", 1]]'
    self.assertTrue(cyclic_bonds.retain_polymer_bonds())

    os.environ.pop(bond_atomization.ENV_NAME)
    os.environ[cyclic_bonds.RETAIN_PP_ENV_NAME] = '1'
    self.assertTrue(cyclic_bonds.retain_polymer_bonds())


if __name__ == '__main__':
  unittest.main()
