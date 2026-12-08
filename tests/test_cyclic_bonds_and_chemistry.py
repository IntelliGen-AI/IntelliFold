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
  from alphafold3.model import features as af3_features
  from alphafold3.model.atom_layout import atom_layout as af3_atom_layout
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

  def test_backbone_link_removes_only_consumed_covalent_terminal_flags(self):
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
            type=np.array([mmcif_names.COVALENT_BOND], dtype=object),
            get_atom_indices=lambda _: (np.array([0]), np.array([1])),
        ),
    )
    linked, changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(linked.is_start_terminus, [False, False])
    np.testing.assert_array_equal(linked.is_end_terminus, [False, False])
    np.testing.assert_array_equal(residues.is_start_terminus, [True, False])
    np.testing.assert_array_equal(residues.is_end_terminus, [False, True])
    self.assertEqual(len(changes), 2)

    # Non-covalent bonds are ignored even if C and N atoms match.
    struct.bonds.type[:] = ['hydrog']
    non_cov, changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(
        non_cov.is_start_terminus, residues.is_start_terminus
    )
    np.testing.assert_array_equal(
        non_cov.is_end_terminus, residues.is_end_terminus
    )
    self.assertEqual(changes, [])

    # D-peptide chains are also supported.
    struct.bonds.type[:] = [mmcif_names.COVALENT_BOND]
    struct.chain_type[:] = [mmcif_names.POLYPEPTIDE_D_CHAIN] * 2
    d_linked, d_changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(d_linked.is_start_terminus, [False, False])
    np.testing.assert_array_equal(d_linked.is_end_terminus, [False, False])
    self.assertEqual(len(d_changes), 2)

    # Disulfide bonds leave termini untouched.
    struct.chain_type[:] = [mmcif_names.PROTEIN_CHAIN] * 2
    struct.atom_name[:] = ['SG', 'SG']
    disulfide, changes = bond_chemistry.terminal_updates(residues, struct)
    np.testing.assert_array_equal(
        disulfide.is_start_terminus, residues.is_start_terminus
    )
    np.testing.assert_array_equal(
        disulfide.is_end_terminus, residues.is_end_terminus
    )
    self.assertEqual(changes, [])

  def test_pp_endpoints_resolve_without_mutating_and_skip_out_of_crop(self):
    tokens = _SimpleLayout(
        atom_name=np.array(['CA', 'N', 'C', 'O'], dtype=object),
        chain_id=np.array(['A'] * 4, dtype=object),
        res_id=np.array([1, 8, 8, 8]),
    )
    bonds = _SimpleLayout(
        atom_name=np.array([['C', 'N'], ['SG', 'SG']], dtype=object),
        chain_id=np.array([['A', 'A'], ['A', 'A']], dtype=object),
        res_id=np.array([[1, 8], [1, 99]]),  # residue 99 absent (cropped out)
        chain_type=np.array(
            [[mmcif_names.PROTEIN_CHAIN] * 2, [mmcif_names.PROTEIN_CHAIN] * 2],
            dtype=object,
        ),
    )
    renamed = np.array([['CA', 'CA'], ['CA', 'CA']], dtype=object)
    names = cyclic_bonds.token_endpoint_names(tokens, bonds, renamed)
    np.testing.assert_array_equal(names, [['CA', 'N'], ['CA', 'CA']])
    # Caller's array is not mutated in place.
    np.testing.assert_array_equal(renamed, [['CA', 'CA'], ['CA', 'CA']])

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

  def test_polymer_bonds_filters_non_covalent_when_type_present(self):
    struct = SimpleNamespace(
        atom_key=np.array([0, 1, 2, 3]),
        atom_name=np.array(['C', 'N', 'O', 'N'], dtype=object),
        chain_id=np.array(['A', 'A', 'A', 'A'], dtype=object),
        res_id=np.array([8, 1, 2, 5]),
        chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * 4, dtype=object),
        bonds=SimpleNamespace(
            type=np.array([mmcif_names.COVALENT_BOND, 'hydrog'], dtype=object),
            get_atom_indices=lambda _: (np.array([0, 2]), np.array([1, 3])),
        ),
    )
    stub = SimpleNamespace(
        AtomLayout=_SimpleLayout,
        atom_layout_from_structure=lambda s: s,
        fill_in_optional_fields=lambda layout, reference_atoms: layout,
    )
    pkg = ModuleType('alphafold3.model.atom_layout')
    pkg.atom_layout = stub
    with mock.patch.dict(
        sys.modules,
        {
            'alphafold3.model.atom_layout': pkg,
            'alphafold3.model.atom_layout.atom_layout': stub,
        },
    ):
      out = cyclic_bonds.polymer_bonds(struct)
    np.testing.assert_array_equal(out.atom_name, [['C', 'N']])
    np.testing.assert_array_equal(out.res_id, [[8, 1]])

  def test_circular_offset_wraps_1based_ring_when_env_configured(self):
    cfg = {
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {'asym_id': 1, 'start_residue_index': 1, 'end_residue_index': 8}
        ],
    }
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps(cfg)
    r = np.array([*range(1, 9), 1, 2, 0, 0])
    asym = np.array([1] * 8 + [2, 2, 0, 0])
    offset = r[:, None] - r[None, :]
    jax_pkg = ModuleType('jax')
    jax_pkg.numpy = np
    with mock.patch.dict(sys.modules, {'jax': jax_pkg, 'jax.numpy': np}):
      wrapped = cyclic_bonds.circular_offset(offset, r, asym)
    self.assertEqual(wrapped[0, 7], 1)   # (1, 8): -7 -> +1
    self.assertEqual(wrapped[7, 0], -1)  # (8, 1): +7 -> -1
    self.assertEqual(wrapped[0, 4], -4)  # half-ring keeps -4
    self.assertEqual(wrapped[8, 9], -1)  # chain 2 linear
    self.assertEqual(wrapped[0, 10], offset[0, 10])  # padding untouched

  def test_verify_token_features_catches_mismatch_and_out_of_range(self):
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps({
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {
                'chain_id': 'A',
                'asym_id': 1,
                'start_residue_index': 1,
                'end_residue_index': 8,
            }
        ],
    })
    # Valid 1..8 on A -> asym_id 1.
    cyclic_bonds.verify_token_features(
        None,
        {'A': 1, 'R': 2},
        np.array([*range(1, 9), 1, 2, 0]),
        np.array([1] * 8 + [2, 2, 0]),
    )
    # Wrong chain_id -> asym_id mapping caught.
    with self.assertRaisesRegex(ValueError, 'resolved to asym_id'):
      cyclic_bonds.verify_token_features(
          None,
          {'A': 2, 'R': 1},
          np.array([*range(1, 9), 1, 2, 0]),
          np.array([2] * 8 + [1, 1, 0]),
      )
    # Missing end residue 8 caught.
    with self.assertRaisesRegex(ValueError, 'does not match present 1-based'):
      cyclic_bonds.verify_token_features(
          None,
          {'A': 1},
          np.array([*range(1, 8), 0]),
          np.array([1] * 7 + [0]),
      )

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
  def test_token_features_compute_features_and_relative_encoding_end_to_end(self):
    # Build real TokenFeatures via TokenFeatures.compute_features with 1-based
    # res_id (1..8 for cyclic peptide 'A', 1..2 for receptor 'R') plus padding.
    all_tokens = af3_atom_layout.AtomLayout(
        atom_name=np.array(['CA'] * 10, dtype=object),
        atom_element=np.array(['C'] * 10, dtype=object),
        res_name=np.array(['ALA'] * 10, dtype=object),
        res_id=np.array([*range(1, 9), 1, 2], dtype=np.int32),
        chain_id=np.array(['A'] * 8 + ['R', 'R'], dtype=object),
        chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * 10, dtype=object),
    )
    padding_shapes = SimpleNamespace(num_tokens=12)

    # Disabled by default -> standard linear offsets.
    seq_linear = af3_features.TokenFeatures.compute_features(
        all_tokens, padding_shapes
    )
    np.testing.assert_array_equal(
        seq_linear.residue_index, [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 0, 0]
    )
    linear = jax.jit(
        lambda: featurization.create_relative_encoding(seq_linear, 32, 2)
    )()
    linear_bins = np.asarray(linear)[..., :66].argmax(axis=-1)
    self.assertEqual(linear_bins[0, 7], 25)  # 1 - 8 = -7 -> bin 25
    self.assertEqual(linear_bins[7, 0], 39)  # 8 - 1 = +7 -> bin 39

    # Enabled with 1-based interval [1, 8] on chain A (asym_id=1).
    config = {
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {
                'chain_id': 'A',
                'asym_id': 1,
                'start_residue_index': 1,
                'end_residue_index': 8,
            }
        ],
    }
    os.environ[cyclic_bonds.CYCLE_ENV_NAME] = json.dumps(config)
    seq_cyclic = af3_features.TokenFeatures.compute_features(
        all_tokens, padding_shapes
    )
    actual = jax.jit(
        lambda: featurization.create_relative_encoding(seq_cyclic, 32, 2)
    )()
    offset_bins = np.asarray(actual)[..., :66].argmax(axis=-1)
    self.assertEqual(offset_bins[0, 7], 33)  # (1, 8): -7 wraps to +1 -> bin 33
    self.assertEqual(offset_bins[7, 0], 31)  # (8, 1): +7 wraps to -1 -> bin 31
    self.assertEqual(offset_bins[0, 4], 28)  # (1, 5): half-ring keeps -4 -> bin 28
    self.assertEqual(offset_bins[0, 8], 65)  # cross-chain sentinel
    self.assertEqual(offset_bins[8, 9], 31)  # chain R stays linear (-1)


if __name__ == '__main__':
  unittest.main()
