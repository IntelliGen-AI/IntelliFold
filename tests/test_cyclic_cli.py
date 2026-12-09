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

"""CLI configuration tests for opt-in cyclic RPE, auto-derivation, and atomization."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from intellifold import cli
from intellifold import cyclic


def _args_for(input_path, *extra):
  return cli._build_parser().parse_args(['predict', str(input_path), *extra])


def _sample_fold_input():
  # Intentionally list receptor 'R' before cyclic peptide 'A' so reverse-spreadsheet
  # sorting puts 'A' at asym_id=1 and 'R' at asym_id=2.
  return {
      'sequences': [
          {'protein': {'id': 'R', 'sequence': 'M' * 20}},
          {'protein': {'id': 'A', 'sequence': 'ACGGGGGC'}},
          {'ligand': {'id': 'L', 'ccdCodes': ['ACE']}},
      ],
      'bondedAtomPairs': [
          [['A', 1, 'N'], ['A', 8, 'C']],
          [['A', 8, 'SG'], ['L', 1, 'C']],
      ],
  }


def _sample_cycle_json(chain_id='A', asym_id=None, start=1, end=8):
  entry = {'start_residue_index': start, 'end_residue_index': end}
  if chain_id is not None:
    entry['chain_id'] = chain_id
  if asym_id is not None:
    entry['asym_id'] = asym_id
  return {
      'schema': 'declared_cycles_v2',
      'policy': 'residue_interval_minabs_v2',
      'cycles': [entry],
  }


class CyclicCliTests(unittest.TestCase):

  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.tmp_path = Path(self._tmp.name)
    self.input_json = self.tmp_path / 'input.json'
    self.input_json.write_text(json.dumps(_sample_fold_input()))
    self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
    self._env_patch.start()
    for key in (cyclic.CYCLE_ENV_NAME, cyclic.ATOMIZE_ENV_NAME):
      os.environ.pop(key, None)

  def tearDown(self):
    self._env_patch.stop()
    self._tmp.cleanup()

  def test_standard_non_cyclic_mode_is_noop_including_dir_and_gpus(self):
    self.assertFalse(cyclic.configure(_args_for(self.input_json), []))
    self.assertFalse(
        cyclic.configure(_args_for(self.tmp_path, '--gpus', 'all'), [])
    )
    self.assertNotIn(cyclic.CYCLE_ENV_NAME, os.environ)
    self.assertNotIn(cyclic.ATOMIZE_ENV_NAME, os.environ)

  def test_cyclic_flags_default_off(self):
    args = _args_for(self.input_json)
    self.assertFalse(args.cyclic)
    self.assertIsNone(args.cyclic_config)
    self.assertFalse(args.atomize_bonded_residues)

  def test_auto_cyclic_derives_1based_cycle_and_reverse_spreadsheet_asym_id(self):
    enabled = cyclic.configure(_args_for(self.input_json, '--cyclic'), [])
    self.assertTrue(enabled)
    resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])
    # 'A' sorts before 'L' and 'R' -> asym_id=1 despite 'R' appearing first in JSON.
    self.assertEqual(
        resolved['cycles'],
        [{'chain_id': 'A', 'asym_id': 1, 'start_residue_index': 1, 'end_residue_index': 8}],
    )

  def test_auto_cyclic_skips_adjacent_backbone_bonds_and_retains_hoh_ligand_order(self):
    data = {
        'sequences': [
            {'ligand': {'id': 'W', 'ccdCodes': ['HOH']}},
            {'protein': {'id': 'AB', 'sequence': 'A' * 12}},
            {'protein': {'id': 'BA', 'sequence': 'A' * 9}},
        ],
        'bondedAtomPairs': [
            # In AF3 JSON inputs, ligand HOH gets chain_type='non-polymer' and
            # survives clean_structure, so reverse-spreadsheet order is
            # ['W', 'BA', 'AB'] (W=23, BA=28, AB=53) -> W=1, BA=2, AB=3.
            [['BA', 1, 'N'], ['BA', 8, 'C40']],
            # Adjacent linear links (|r1 - r2| == 1) are skipped when deriving cycles.
            [['BA', 4, 'C'], ['BA', 5, 'NAB']],
            [['BA', 5, 'CAH'], ['BA', 6, 'N']],
        ],
    }
    self.input_json.write_text(json.dumps(data))
    self.assertTrue(cyclic.configure(_args_for(self.input_json, '--cyclic'), []))
    resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])
    self.assertEqual(
        resolved['cycles'],
        [{'chain_id': 'BA', 'asym_id': 2, 'start_residue_index': 1, 'end_residue_index': 8}],
    )

  def test_auto_cyclic_cross_chain_only_uses_cross_chain_policy(self):
    data = {
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'ACDEF'}},
            {'protein': {'id': 'B', 'sequence': 'ACDEF'}},
        ],
        'bondedAtomPairs': [[['A', 2, 'SG'], ['B', 2, 'SG']]],
    }
    self.input_json.write_text(json.dumps(data))
    self.assertTrue(cyclic.configure(_args_for(self.input_json, '--cyclic'), []))
    resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])
    self.assertEqual(resolved['cycles'], [])
    self.assertEqual(
        resolved['empty_interval_reason'], 'cross_chain_native_RPE_by_policy'
    )

  def test_auto_cyclic_rejects_input_without_polymer_polymer_bonds(self):
    data = {
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'ACDEF'}},
            {'ligand': {'id': 'L', 'ccdCodes': ['ACE']}},
        ],
        'bondedAtomPairs': [[['A', 1, 'N'], ['L', 1, 'C']]],
    }
    self.input_json.write_text(json.dumps(data))
    with self.assertRaisesRegex(ValueError, 'at least one polymer-polymer'):
      cyclic.configure(_args_for(self.input_json, '--cyclic'), [])

  def test_cannot_combine_cyclic_and_cyclic_config(self):
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(json.dumps(_sample_cycle_json()))
    with self.assertRaisesRegex(ValueError, 'cannot combine --cyclic'):
      cyclic.configure(
          _args_for(self.input_json, '--cyclic', '--cyclic-config', str(cfg_path)),
          [],
      )

  def test_cyclic_config_resolves_chain_id_and_overrides_stale_env(self):
    cfg = _sample_cycle_json(chain_id='A', start=1, end=8)
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(json.dumps(cfg))
    os.environ[cyclic.CYCLE_ENV_NAME] = 'stale-json'
    enabled = cyclic.configure(
        _args_for(self.input_json, '--cyclic-config', str(cfg_path)), []
    )
    self.assertTrue(enabled)
    resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])
    self.assertEqual(
        resolved['cycles'],
        [{'chain_id': 'A', 'asym_id': 1, 'start_residue_index': 1, 'end_residue_index': 8}],
    )
    self.assertNotIn(cyclic.ATOMIZE_ENV_NAME, os.environ)

  def test_cyclic_config_accepts_post_cleaning_asym_id_and_validates_bounds(self):
    # In reverse-spreadsheet order: A=1 (len 8), L=2 (ligand), R=3 (len 20).
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(
        json.dumps(_sample_cycle_json(chain_id=None, asym_id=1, start=1, end=8))
    )
    self.assertTrue(
        cyclic.configure(
            _args_for(self.input_json, '--cyclic-config', str(cfg_path)), []
        )
    )
    resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])
    self.assertEqual(resolved['cycles'][0]['chain_id'], 'A')

    # Reject out-of-range end, 0-based start, ligand target, and conflicting chain_id/asym_id.
    bad_configs = [
        _sample_cycle_json(chain_id='A', start=0, end=7),
        _sample_cycle_json(chain_id='A', start=1, end=9),
        _sample_cycle_json(chain_id='L', start=1, end=2),
        _sample_cycle_json(chain_id='A', asym_id=2, start=1, end=8),
        _sample_cycle_json(chain_id=None, asym_id=2, start=1, end=2),  # L is ligand
        _sample_cycle_json(chain_id=None, asym_id=4, start=1, end=5),  # out of range
    ]
    for bad in bad_configs:
      with self.subTest(bad=bad):
        cfg_path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
          cyclic.configure(
              _args_for(self.input_json, '--cyclic-config', str(cfg_path)), []
          )

  def test_env_cycle_config_remains_supported(self):
    os.environ[cyclic.CYCLE_ENV_NAME] = json.dumps(
        _sample_cycle_json(chain_id='A', start=1, end=8)
    )
    self.assertTrue(cyclic.configure(_args_for(self.input_json), []))

  def test_cyclic_mode_rejects_directory_gpus_and_single_or_double_dash_overrides(self):
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(json.dumps(_sample_cycle_json()))
    with self.assertRaisesRegex(ValueError, 'one input JSON file'):
      cyclic.configure(
          _args_for(self.tmp_path, '--cyclic-config', str(cfg_path)), []
      )
    with self.assertRaisesRegex(ValueError, 'one input JSON file'):
      cyclic.configure(
          _args_for(
              self.input_json, '--gpus', '0', '--cyclic-config', str(cfg_path)
          ),
          [],
      )
    for flag in (
        '--input_dir=x',
        '-input_dir=x',
        '--input_dir',
        '-input_dir',
        '--json_path=x',
        '-json_path=x',
        '--work_queue_dir=x',
        '-work_queue_dir=x',
        '--flagfile=flags.txt',
        '-flagfile=flags.txt',
        '--flagfile',
        '-flagfile',
    ):
      with self.subTest(flag=flag):
        with self.assertRaisesRegex(ValueError, 'override'):
          cyclic.configure(_args_for(self.input_json, '--cyclic'), [flag])

  def test_list_of_inputs_rejected_in_cyclic_mode(self):
    self.input_json.write_text('[{"sequences": []}, {"sequences": []}]')
    with self.assertRaisesRegex(ValueError, 'one AF3 input object'):
      cyclic.configure(_args_for(self.input_json, '--cyclic'), [])

  def test_stale_atomization_env_rejected_when_flag_absent(self):
    os.environ[cyclic.ATOMIZE_ENV_NAME] = '[["OTHER", 99]]'
    with self.assertRaisesRegex(ValueError, '--atomize-bonded-residues is absent'):
      cyclic.configure(_args_for(self.input_json), [])

  def test_atomization_selection_derived_from_current_input(self):
    os.environ[cyclic.ATOMIZE_ENV_NAME] = '[["OTHER", 99]]'
    self.assertTrue(
        cyclic.configure(
            _args_for(self.input_json, '--cyclic', '--atomize-bonded-residues'),
            [],
        )
    )
    self.assertEqual(
        json.loads(os.environ[cyclic.ATOMIZE_ENV_NAME]), [['A', 1], ['A', 8]]
    )

  def test_atomization_works_standalone_without_cyclic_config(self):
    self.assertTrue(
        cyclic.configure(
            _args_for(self.input_json, '--atomize-bonded-residues'), []
        )
    )
    self.assertNotIn(cyclic.CYCLE_ENV_NAME, os.environ)
    self.assertEqual(
        json.loads(os.environ[cyclic.ATOMIZE_ENV_NAME]), [['A', 1], ['A', 8]]
    )

  def test_atomization_requires_explicit_protein_endpoints(self):
    self.input_json.write_text(
        json.dumps({'sequences': [{'protein': {'id': 'A', 'sequence': 'ACGGGGGC'}}]})
    )
    with self.assertRaisesRegex(ValueError, 'invalid atomization endpoints'):
      cyclic.configure(
          _args_for(self.input_json, '--atomize-bonded-residues'), []
      )

  def test_missing_engine_modules_raise_actionable_error(self):
    with mock.patch('importlib.util.find_spec', return_value=None):
      with self.assertRaisesRegex(ValueError, 'does not include cyclic support'):
        cyclic.verify_engine_support()

  def test_shipped_9cdu_example_and_cycle_config_match(self):
    repo_root = Path(__file__).resolve().parents[1]
    example_input = (
        repo_root / 'examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json'
    )
    example_config = repo_root / 'examples/cyclic/cycle_config.json'
    self.assertTrue(example_input.is_file())
    self.assertTrue(example_config.is_file())

    self.assertTrue(cyclic.configure(_args_for(example_input, '--cyclic'), []))
    auto_resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])

    os.environ.pop(cyclic.CYCLE_ENV_NAME, None)
    self.assertTrue(
        cyclic.configure(
            _args_for(example_input, '--cyclic-config', str(example_config)), []
        )
    )
    cfg_resolved = json.loads(os.environ[cyclic.CYCLE_ENV_NAME])

    self.assertEqual(auto_resolved, cfg_resolved)
    self.assertEqual(
        auto_resolved['cycles'],
        [{'chain_id': 'B', 'asym_id': 2, 'start_residue_index': 1, 'end_residue_index': 14}],
    )


if __name__ == '__main__':
  unittest.main()
