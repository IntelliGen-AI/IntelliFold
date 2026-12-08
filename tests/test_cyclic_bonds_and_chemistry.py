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

"""Unit tests for polymer-polymer bond features, terminal chemistry, and RPE."""

import dataclasses
import json
import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from alphafold3.constants import mmcif_names
from alphafold3.model.pipeline import bond_chemistry
from alphafold3.model.pipeline import cyclic_bonds

try:
  import jax
  import jax.numpy as jnp
  from alphafold3.model.network import featurization
  _HAS_JAX = True
except ImportError:
  _HAS_JAX = False


@dataclasses.dataclass
class _Termini:
  chain_id: np.ndarray
  res_id: np.ndarray
  is_start_terminus: np.ndarray
  is_end_terminus: np.ndarray


@dataclasses.dataclass
class _SimpleLayout:
  atom_name: np.ndarray
  chain_id: np.ndarray
  res_id: np.ndarray
  chain_type: np.ndarray | None = None


class CyclicBondsAndChemistryTests(unittest.TestCase):

  def setUp(self):
    self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
    self._env_patch.start()
    os.environ.pop(cyclic_bonds.CYCLE_ENV_NAME, None)

  def tearDown(self):
    self._env_patch.stop()

  def test_backbone_link_removes_only_consumed_terminal_flags(self):
    residues = _Termini(
        chain_id=np.array(['A', 'A'], dtype=object),
        res_id=np.array([1, 8]),
        is_start_terminus=np.array([True, False]),
        is_end_terminus=np.array([False, True]),
    )
    struct = SimpleNamespace(
        atom_key=np.array([0, 1]),
        atom_name=np.array(['C', 'N'], dtype=object),
        chain_id=np.array(['A', 'A'], dtype=object),
        res_id=np.array([8, 1]),
        chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * 2, dtype=object),
        bonds=SimpleNamespace(
            get_atom_indices=lambda _: (np.array([0]), np.array([1]))
        ),
    )
    linked, changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(linked.is_start_terminus, [False, False])
    np.testing.assert_array_equal(linked.is_end_terminus, [False, False])
    np.testing.assert_array_equal(residues.is_start_terminus, [True, False])
    np.testing.assert_array_equal(residues.is_end_terminus, [False, True])
    self.assertEqual(len(changes), 2)

    struct.atom_name[:] = ['SG', 'SG']
    disulfide, changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(
        disulfide.is_start_terminus, residues.is_start_terminus
    )
    np.testing.assert_array_equal(
        disulfide.is_end_terminus, residues.is_end_terminus
    )
    self.assertEqual(changes, [])

  def test_pp_endpoints_resolve_canonical_and_atomized_residues(self):
    tokens = _SimpleLayout(
        atom_name=np.array(['CA', 'N', 'C', 'O'], dtype=object),
        chain_id=np.array(['A'] * 4, dtype=object),
        res_id=np.array([1, 8, 8, 8]),
    )
    bonds = _SimpleLayout(
        atom_name=np.array([['C', 'N']], dtype=object),
        chain_id=np.array([['A', 'A']], dtype=object),
        res_id=np.array([[1, 8]]),
        chain_type=np.array([[mmcif_names.PROTEIN_CHAIN] * 2], dtype=object),
    )
    names = cyclic_bonds.token_endpoint_names(
        tokens, bonds, np.array([['CA', 'CA']], dtype=object)
    )
    np.testing.assert_array_equal(names, [['CA', 'N']])

  def test_ambiguous_atomized_endpoint_is_rejected(self):
    tokens = _SimpleLayout(
        atom_name=np.array(['CA', 'C', 'O'], dtype=object),
        chain_id=np.array(['A'] * 3, dtype=object),
        res_id=np.array([1, 8, 8]),
    )
    bonds = _SimpleLayout(
        atom_name=np.array([['C', 'N']], dtype=object),
        chain_id=np.array([['A', 'A']], dtype=object),
        res_id=np.array([[1, 8]]),
        chain_type=np.array([[mmcif_names.PROTEIN_CHAIN] * 2], dtype=object),
    )
    with self.assertRaisesRegex(ValueError, 'no unique'):
      cyclic_bonds.token_endpoint_names(
          tokens, bonds, np.array([['CA', 'CA']], dtype=object)
      )

  def test_circular_offset_wraps_when_env_configured(self):
    cfg = {
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {'asym_id': 1, 'start_residue_index': 0, 'end_residue_index': 7}
        ],
    }
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps(cfg)
    r = np.array([*range(8), 0, 1])
    asym = np.array([1] * 8 + [2, 2])
    offset = r[:, None] - r[None, :]
    jax_pkg = ModuleType('jax')
    jax_pkg.numpy = np
    with mock.patch.dict(sys.modules, {'jax': jax_pkg, 'jax.numpy': np}):
      wrapped = cyclic_bonds.circular_offset(offset, r, asym)
    self.assertEqual(wrapped[0, 7], 1)
    self.assertEqual(wrapped[7, 0], -1)
    self.assertEqual(wrapped[0, 4], -4)
    self.assertEqual(wrapped[8, 9], -1)

  def test_append_bonds_handles_none_and_concatenation(self):
    b1 = _SimpleLayout(
        atom_name=np.array([['C', 'N']], dtype=object),
        chain_id=np.array([['A', 'A']], dtype=object),
        res_id=np.array([[8, 1]]),
        chain_type=np.array([[mmcif_names.PROTEIN_CHAIN] * 2], dtype=object),
    )
    b2 = _SimpleLayout(
        atom_name=np.array([['SG', 'SG']], dtype=object),
        chain_id=np.array([['A', 'A']], dtype=object),
        res_id=np.array([[2, 6]]),
        chain_type=np.array([[mmcif_names.PROTEIN_CHAIN] * 2], dtype=object),
    )
    self.assertIs(cyclic_bonds.append_bonds(None, b1), b1)
    self.assertIs(cyclic_bonds.append_bonds(b1, None), b1)
    stub = SimpleNamespace(AtomLayout=_SimpleLayout)
    pkg = ModuleType('alphafold3.model.atom_layout')
    pkg.atom_layout = stub
    with mock.patch.dict(
        sys.modules,
        {
            'alphafold3.model.atom_layout': pkg,
            'alphafold3.model.atom_layout.atom_layout': stub,
        },
    ):
      combined = cyclic_bonds.append_bonds(b1, b2)
    np.testing.assert_array_equal(
        combined.atom_name, [['C', 'N'], ['SG', 'SG']]
    )
    np.testing.assert_array_equal(combined.res_id, [[8, 1], [2, 6]])

  @unittest.skipUnless(_HAS_JAX, 'requires jax and alphafold3.model.network')
  def test_native_relative_encoding_noop_by_default_and_wraps_when_enabled(self):
    seq = SimpleNamespace(
        token_index=jnp.arange(10),
        residue_index=jnp.array([*range(8), 0, 1]),
        asym_id=jnp.array([1] * 8 + [2, 2]),
        entity_id=jnp.array([1] * 8 + [2, 2]),
        sym_id=jnp.ones(10, dtype=jnp.int32),
    )
    # Disabled by default -> standard linear offsets.
    linear = jax.jit(lambda: featurization.create_relative_encoding(seq, 32, 2))()
    linear_bins = np.asarray(linear)[..., :66].argmax(axis=-1)
    self.assertEqual(linear_bins[0, 7], 25)  # -7 + 32 = 25 (unwrapped)
    self.assertEqual(linear_bins[7, 0], 39)  # +7 + 32 = 39 (unwrapped)

    # Enabled -> wraps only the declared ring.
    config = {
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {'asym_id': 1, 'start_residue_index': 0, 'end_residue_index': 7}
        ],
    }
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps(config)
    actual = jax.jit(lambda: featurization.create_relative_encoding(seq, 32, 2))()
    offset_bins = np.asarray(actual)[..., :66].argmax(axis=-1)
    self.assertEqual(offset_bins[0, 7], 33)  # -7 wraps to +1
    self.assertEqual(offset_bins[7, 0], 31)  # +7 wraps to -1
    self.assertEqual(offset_bins[0, 4], 28)  # half-ring keeps -4
    self.assertEqual(offset_bins[0, 8], 65)  # cross-chain sentinel
    self.assertEqual(offset_bins[8, 9], 31)  # other chain stays linear


if __name__ == '__main__':
  unittest.main()
