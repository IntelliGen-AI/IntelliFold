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

"""CPU unit tests for optional bonded-residue atomization (no JAX or weights)."""

import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from alphafold3.model.pipeline import bond_atomization as atomization

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / 'third_party/alphafold3/src'
PROTEIN = 'polypeptide(L)'
LIGAND = 'non-polymer'


@dataclasses.dataclass(frozen=True)
class _Layout:
  atom_name: np.ndarray
  res_id: np.ndarray
  chain_id: np.ndarray
  atom_element: np.ndarray | None = None
  res_name: np.ndarray | None = None
  chain_type: np.ndarray | None = None


def _layout(names, residues, chains=None, kinds=None, residue_names=None):
  names = np.asarray(names, dtype=object)
  return _Layout(
      atom_name=names,
      res_id=np.asarray(residues, dtype=np.int32),
      chain_id=np.asarray(
          chains if chains is not None else ['A'] * len(names), dtype=object
      ),
      atom_element=np.asarray([str(name)[0] for name in names], dtype=object),
      res_name=np.asarray(
          residue_names if residue_names is not None else ['CYS'] * len(names),
          dtype=object,
      ),
      chain_type=np.asarray(
          kinds if kinds is not None else [PROTEIN] * len(names), dtype=object
      ),
  )


def _bond_layout(atom_pairs, residue_pairs, chain_pairs, kind_pairs=None):
  return _Layout(
      atom_name=np.asarray(atom_pairs, dtype=object),
      res_id=np.asarray(residue_pairs, dtype=np.int32),
      chain_id=np.asarray(chain_pairs, dtype=object),
      atom_element=np.asarray(
          [[str(name)[0] for name in pair] for pair in atom_pairs], dtype=object
      ),
      res_name=np.asarray([['CYS', 'CYS'] for _ in atom_pairs], dtype=object),
      chain_type=np.asarray(
          kind_pairs
          if kind_pairs is not None
          else [[PROTEIN, PROTEIN] for _ in atom_pairs],
          dtype=object,
      ),
  )


def _source_ids(value):
  return [
      tuple(row)
      for row in zip(value.chain_id, value.res_id, value.atom_name, strict=True)
  ]


def _bond_ids(value):
  return {
      tuple(
          sorted((
              (
                  str(value.chain_id[i, 0]),
                  int(value.res_id[i, 0]),
                  str(value.atom_name[i, 0]),
              ),
              (
                  str(value.chain_id[i, 1]),
                  int(value.res_id[i, 1]),
                  str(value.atom_name[i, 1]),
              ),
          ))
      )
      for i in range(len(value.atom_name))
  }


def _fold_input():
  return {
      'sequences': [
          {'protein': {'id': ['A', 'B'], 'sequence': 'CAGGC'}},
          {'ligand': {'id': 'L', 'ccdCodes': ['ACE']}},
          {'rna': {'id': 'R', 'sequence': 'AC'}},
      ],
      'bondedAtomPairs': [
          [['A', 1, 'N'], ['A', 5, 'C']],
          [['B', 1, 'SG'], ['L', 1, 'C']],
          [['A', 1, 'N'], ['R', 1, 'P']],
      ],
  }


def _atomic_layouts():
  flat = _layout(
      ['N', 'CA', 'C', 'O', 'CB', 'SG', 'N', 'CA', 'C'], [1] * 6 + [2] * 3
  )
  tokens = _layout(['N', 'CA', 'C', 'O', 'CB', 'SG', 'CA'], [1] * 6 + [2])
  dense = _Layout(
      atom_name=np.asarray(
          [[name, '', ''] for name in flat.atom_name[:6]] + [['N', 'CA', 'C']],
          dtype=object,
      ),
      chain_id=np.full((7, 3), 'A', dtype=object),
      res_id=np.asarray([[1] * 3] * 6 + [[2] * 3]),
  )
  return flat, tokens, dense, np.asarray([0] * 6 + [1], dtype=np.int32)


class _EmptyStructure:

  def __init__(self, bonds=()):
    self.bonds = tuple(bonds)

  def add_bonds(self, edges, *, bond_type):
    assert bond_type == 'covale'
    return _EmptyStructure(self.bonds + tuple(edges))


def _atom_layout_stub_context():
  def fill_optional_fields(value, reference_atoms):
    reference = {
        source_id: i for i, source_id in enumerate(_source_ids(reference_atoms))
    }
    extra = {}
    for field in ('atom_element', 'res_name', 'chain_type'):
      source = getattr(reference_atoms, field)
      extra[field] = np.asarray(
          [
              [
                  source[reference[(str(c), int(r), str(a))]]
                  for c, r, a in zip(cs, rs, atoms, strict=True)
              ]
              for cs, rs, atoms in zip(
                  value.chain_id, value.res_id, value.atom_name, strict=True
              )
          ],
          dtype=object,
      )
    return dataclasses.replace(value, **extra)

  stub = SimpleNamespace(
      AtomLayout=_Layout, fill_in_optional_fields=fill_optional_fields
  )
  package = ModuleType('alphafold3.model.atom_layout')
  package.atom_layout = stub
  return mock.patch.dict(
      sys.modules,
      {
          'alphafold3.model.atom_layout': package,
          'alphafold3.model.atom_layout.atom_layout': stub,
      },
  )


class BondAtomizationTests(unittest.TestCase):

  def setUp(self):
    self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
    self._env_patch.start()
    os.environ.pop(atomization.ENV_NAME, None)

  def tearDown(self):
    self._env_patch.stop()

  def _enable(self, rows):
    os.environ[atomization.ENV_NAME] = json.dumps(rows)

  def test_helper_import_needs_no_numpy_jax_or_native_extensions(self):
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from alphafold3.model.pipeline import bond_atomization
assert bond_atomization.parse_residue_selection('[["A", 1]]') == frozenset({('A', 1)})
assert 'numpy' not in sys.modules
assert 'jax' not in sys.modules
assert not any(name.startswith('alphafold3.cpp') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, '-S', '-c', code, str(ENGINE_SRC)],
        env={k: v for k, v in os.environ.items() if k != atomization.ENV_NAME},
        capture_output=True,
        text=True,
    )
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_unselected_default_does_not_touch_layouts_or_add_bonds(self):
    sentinel = object()
    renamed = np.asarray([['CA', 'CA']], dtype=object)
    self.assertEqual(atomization.selected_residues(), frozenset())
    self.assertFalse(atomization.is_forced_residue('A', 1))
    np.testing.assert_array_equal(
        atomization.remap_bond_token_endpoints(None, None, renamed), renamed
    )
    atomization.validate_atomized_layout(None, None, None, None)
    bonds, structure = atomization.add_adjacent_backbone_bonds(
        sentinel, None, sentinel
    )
    self.assertIs(bonds, sentinel)
    self.assertIs(structure, sentinel)
    self.assertEqual(atomization.get_added_adjacent_bonds(), [])

  def test_default_preserves_legacy_entity_sequence_and_only_dedups_forced_residues(self):
    # Non-forced multi-atom modified residue ('A', 2) and multi-atom ligand chains
    # (14-atom linked NAG vs 15-atom free NAG) must keep exact baseline token counts
    # so chemically distinct ligands never collapse to the same entity_id.
    tokens = _layout(
        ['CA', 'N', 'C', 'CA'] + [f'A{i}' for i in range(14)] + [f'B{i}' for i in range(15)],
        [1, 2, 2, 1] + [1] * 14 + [1] * 15,
        chains=['A', 'A', 'A', 'B'] + ['G'] * 14 + ['H'] * 15,
        kinds=[PROTEIN] * 4 + [LIGAND] * 29,
        residue_names=['ALA', 'PTR', 'PTR', 'GLY'] + ['NAG'] * 14 + ['NAG'] * 15,
    )
    self.assertEqual(atomization.chain_sequence(tokens, 'A'), 'ALA,PTR,PTR')
    self.assertNotEqual(
        atomization.chain_sequence(tokens, 'G'),
        atomization.chain_sequence(tokens, 'H'),
    )
    self._enable([['A', 1]])
    # Non-forced ('A', 2) PTR and ligand chains G/H remain uncollapsed.
    self.assertEqual(atomization.chain_sequence(tokens, 'A'), 'ALA,PTR,PTR')
    self.assertEqual(atomization.chain_sequence(tokens, 'G'), ','.join(['NAG'] * 14))
    self.assertEqual(atomization.chain_sequence(tokens, 'H'), ','.join(['NAG'] * 15))
    self.assertNotEqual(
        atomization.chain_sequence(tokens, 'G'),
        atomization.chain_sequence(tokens, 'H'),
    )

  def test_selection_deduplicates_and_tracks_current_environment(self):
    expected = frozenset({('A', 1), ('B', 4)})
    self.assertEqual(
        atomization.parse_residue_selection([['B', 4], ['A', 1], ['B', 4]]),
        expected,
    )
    self._enable([['A', 1]])
    self.assertEqual(atomization.selected_residues(), frozenset({('A', 1)}))
    self._enable([['B', 4]])
    self.assertEqual(atomization.selected_residues(), frozenset({('B', 4)}))
    self.assertFalse(atomization.is_forced_residue('A', 1))

  def test_cached_selections_do_not_survive_changed_invalid_or_disabled_env(self):
    for residue in range(1, 14):
      self._enable([['A', residue]])
      self.assertEqual(
          atomization.selected_residues(), frozenset({('A', residue)})
      )
    self._enable([['A', 1]])
    self.assertEqual(atomization.selected_residues(), frozenset({('A', 1)}))
    os.environ[atomization.ENV_NAME] = '[["A", false]]'
    with self.assertRaises(ValueError):
      atomization.selected_residues()
    os.environ.pop(atomization.ENV_NAME)
    self.assertEqual(atomization.selected_residues(), frozenset())

  def test_selection_rejects_ambiguous_source_residue_ids(self):
    bad_values = [
        None, False, [], {}, ['A', 1], [['A', 0]], [['A', -1]], [['A', True]],
        [['A', 1.0]], [['A', '1']], [['', 1]], [['  ', 1]], [[None, 1]],
        [['A', 1, 'CA']], 'not-json',
    ]
    for value in bad_values:
      with self.subTest(value=value):
        with self.assertRaises(ValueError):
          atomization.parse_residue_selection(value)

  def test_input_selector_uses_all_protein_endpoints_and_preserves_source_ids(self):
    data = _fold_input()
    before = json.dumps(data, sort_keys=True)
    self.assertEqual(
        atomization.residues_from_input_json(data),
        frozenset({('A', 1), ('A', 5), ('B', 1)}),
    )
    self.assertEqual(json.dumps(data, sort_keys=True), before)

  def test_input_selector_rejects_malformed_dangling_or_empty_endpoints(self):
    bad_bonds = [
        None, False, 0, '', {}, [], [['A', 1, 'N']],
        [[['A', True, 'N'], ['A', 5, 'C']]],
        [[['A', 1.5, 'N'], ['A', 5, 'C']]],
        [[['A', '1', 'N'], ['A', 5, 'C']]],
        [[['A', 0, 'N'], ['A', 5, 'C']]],
        [[['A', 6, 'N'], ['A', 5, 'C']]],
        [[['A', 1, ''], ['A', 5, 'C']]],
        [[['A', 1, True], ['A', 5, 'C']]],
        [[['UNKNOWN', 1, 'N'], ['A', 5, 'C']]],
        [[['L', 1, 'C'], ['R', 1, 'P']]],
    ]
    for value in bad_bonds:
      with self.subTest(value=value):
        data = _fold_input()
        data['bondedAtomPairs'] = value
        with self.assertRaises(ValueError):
          atomization.residues_from_input_json(data)

  def test_input_selector_rejects_duplicate_chain_ids(self):
    data = _fold_input()
    data['sequences'].append({'protein': {'id': 'A', 'sequence': 'C'}})
    with self.assertRaises(ValueError):
      atomization.residues_from_input_json(data)

  def test_full_residue_atomization_retains_inventory_and_repeats_msa_column(self):
    self._enable([['A', 1]])
    flat, tokens, dense, msa = _atomic_layouts()
    audit = atomization.validate_atomized_layout(flat, tokens, dense, msa)
    self.assertTrue(audit['flat_dense_atom_inventory_equal'])
    self.assertEqual(audit['forced_residues'][0]['atom_count'], 6)
    self.assertEqual(
        set(audit['forced_residues'][0]['atom_names']),
        {'N', 'CA', 'C', 'O', 'CB', 'SG'},
    )
    self.assertEqual(audit['forced_residues'][0]['standard_token_index'], 0)
    self.assertEqual(audit['flat_atom_count'], 9)

  def test_layout_validation_rejects_corruptions(self):
    corruptions = [
        'missing_atom', 'duplicated_token', 'swapped_dense_identity',
        'wrong_chain_type', 'msa_disagreement', 'msa_fraction',
        'msa_integral_float', 'msa_boolean', 'msa_negative',
        'absent_forced_residue',
    ]
    for corruption in corruptions:
      with self.subTest(corruption=corruption):
        self._enable([['A', 1]])
        flat, tokens, dense, msa = _atomic_layouts()
        if corruption == 'missing_atom':
          dense.atom_name[5, 0] = ''
        elif corruption == 'duplicated_token':
          tokens.atom_name[5] = 'CB'
        elif corruption == 'swapped_dense_identity':
          dense.atom_name[0, 0], dense.atom_name[5, 0] = (
              dense.atom_name[5, 0],
              dense.atom_name[0, 0],
          )
        elif corruption == 'wrong_chain_type':
          tokens.chain_type[5] = LIGAND
        elif corruption == 'msa_disagreement':
          msa[5] = 1
        elif corruption == 'msa_fraction':
          msa = np.asarray([0.5] * 6 + [1.0])
        elif corruption == 'msa_integral_float':
          msa = np.asarray([0.0] * 6 + [1.0])
        elif corruption == 'msa_boolean':
          msa = np.asarray([False] * 6 + [True])
        elif corruption == 'msa_negative':
          msa[:6] = -1
        elif corruption == 'absent_forced_residue':
          self._enable([['A', 3]])
        with self.assertRaises(ValueError):
          atomization.validate_atomized_layout(flat, tokens, dense, msa)

  def test_symmetry_identity_ignores_atom_token_multiplicity_when_enabled(self):
    self._enable([['A', 1]])
    tokens = _layout(
        ['N', 'CA', 'C', 'SG', 'CA', 'CA', 'CA'],
        [1, 1, 1, 1, 2, 1, 2],
        chains=['A'] * 5 + ['B', 'B'],
        residue_names=['CYS'] * 4 + ['GLY', 'CYS', 'GLY'],
    )
    self.assertEqual(atomization.chain_sequence(tokens, 'A'), 'CYS,GLY')
    self.assertEqual(atomization.chain_sequence(tokens, 'B'), 'CYS,GLY')
    tokens.res_name[3] = 'ALA'
    with self.assertRaises(ValueError):
      atomization.chain_sequence(tokens, 'A')

  def test_endpoint_remap_uses_actual_forced_atom(self):
    self._enable([['A', 1]])
    tokens = _layout(['N', 'CA', 'C', 'SG', 'CA'], [1, 1, 1, 1, 5])
    bonds = _bond_layout(
        [['SG', 'C'], ['N', 'C1']],
        [[1, 5], [1, 1]],
        [['A', 'A'], ['A', 'L']],
        [[PROTEIN, PROTEIN], [PROTEIN, LIGAND]],
    )
    renamed = np.asarray([['CA', 'CA'], ['CA', 'C1']], dtype=object)
    actual = atomization.remap_bond_token_endpoints(tokens, bonds, renamed)
    np.testing.assert_array_equal(actual, [['SG', 'CA'], ['N', 'C1']])
    np.testing.assert_array_equal(renamed, [['CA', 'CA'], ['CA', 'C1']])

  def test_forced_endpoint_never_falls_back_to_ca_if_missing_or_ambiguous(self):
    for names in (['CA', 'C'], ['N', 'N', 'CA', 'C']):
      with self.subTest(names=names):
        self._enable([['A', 1]])
        tokens = _layout(names, [1] * len(names))
        bonds = _bond_layout([['N', 'C']], [[1, 5]], [['A', 'A']])
        with self.assertRaises(ValueError):
          atomization.remap_bond_token_endpoints(
              tokens, bonds, np.asarray([['CA', 'CA']], dtype=object)
          )

  def test_neighbor_bonds_are_source_adjacent_and_deduplicated(self):
    self._enable([['A', 2], ['A', 5], ['B', 1]])
    flat = _layout(
        ['C', 'N', 'CA', 'C', 'N', 'C', 'CA', 'NX', 'C', 'N', 'C', 'N'],
        [1, 2, 2, 2, 3, 3, 5, 6, 1, 3, 4, 5],
        chains=['A'] * 8 + ['B'] * 4,
    )
    existing = _bond_layout([['N', 'C']], [[2, 1]], [['A', 'A']])
    structure = _EmptyStructure()
    with _atom_layout_stub_context():
      result, output = atomization.add_adjacent_backbone_bonds(
          existing, flat, structure
      )
      self.assertEqual(
          _bond_ids(result),
          {
              (('A', 1, 'C'), ('A', 2, 'N')),
              (('A', 2, 'C'), ('A', 3, 'N')),
          },
      )
      self.assertEqual(len(output.bonds), 1)
      self.assertFalse(structure.bonds)
      self.assertEqual(
          atomization.get_added_adjacent_bonds(),
          [[['A', 2, 'C'], ['A', 3, 'N']]],
      )
      second, unchanged = atomization.add_adjacent_backbone_bonds(
          result, flat, output
      )
      self.assertIs(second, result)
      self.assertIs(unchanged, output)
      self.assertEqual(atomization.get_added_adjacent_bonds(), [])

  def test_missing_selected_residue_is_not_silently_ignored(self):
    self._enable([['A', 9]])
    with _atom_layout_stub_context():
      with self.assertRaises(ValueError):
        atomization.add_adjacent_backbone_bonds(
            None, _layout(['C', 'N'], [1, 2]), _EmptyStructure()
        )

  def test_neighbor_bond_audit_is_cleared_when_disabled(self):
    self._enable([['A', 1]])
    flat = _layout(['C', 'N'], [1, 2])
    with _atom_layout_stub_context():
      atomization.add_adjacent_backbone_bonds(None, flat, _EmptyStructure())
      self.assertTrue(atomization.get_added_adjacent_bonds())
      os.environ.pop(atomization.ENV_NAME)
      existing, structure = atomization.add_adjacent_backbone_bonds(
          None, None, _EmptyStructure()
      )
      self.assertIsNone(existing)
      self.assertEqual(atomization.get_added_adjacent_bonds(), [])


if __name__ == '__main__':
  unittest.main()
