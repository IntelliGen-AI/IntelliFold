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

"""CLI configuration tests for opt-in cyclic RPE and bonded-residue atomization."""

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


def _sample_cycle_json():
  return {
      'schema': 'declared_cycles_v2',
      'policy': 'residue_interval_minabs_v2',
      'cycles': [
          {'asym_id': 1, 'start_residue_index': 0, 'end_residue_index': 7}
      ],
  }


def _sample_fold_input_with_bonds():
  return {
      'sequences': [
          {'protein': {'id': ['A', 'B'], 'sequence': 'ACGGGGGC'}},
          {'ligand': {'id': 'L', 'ccdCodes': ['ACE']}},
      ],
      'bondedAtomPairs': [
          [['A', 1, 'N'], ['A', 8, 'C']],
          [['A', 8, 'SG'], ['L', 1, 'C']],
      ],
  }


class CyclicCliTests(unittest.TestCase):

  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.tmp_path = Path(self._tmp.name)
    self.input_json = self.tmp_path / 'input.json'
    self.input_json.write_text('{"sequences": []}')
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

  def test_atomization_flag_defaults_off(self):
    args = _args_for(self.input_json)
    self.assertIsNone(args.cyclic_config)
    self.assertFalse(args.atomize_bonded_residues)

  def test_cyclic_config_sets_env_and_overrides_stale_value(self):
    cfg = _sample_cycle_json()
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(json.dumps(cfg))
    os.environ[cyclic.CYCLE_ENV_NAME] = 'stale-json'
    enabled = cyclic.configure(
        _args_for(self.input_json, '--cyclic-config', str(cfg_path)), []
    )
    self.assertTrue(enabled)
    self.assertEqual(json.loads(os.environ[cyclic.CYCLE_ENV_NAME]), cfg)
    self.assertNotIn(cyclic.ATOMIZE_ENV_NAME, os.environ)

  def test_env_cycle_config_remains_supported(self):
    cfg = _sample_cycle_json()
    os.environ[cyclic.CYCLE_ENV_NAME] = json.dumps(cfg)
    self.assertTrue(cyclic.configure(_args_for(self.input_json), []))

  def test_cyclic_mode_rejects_directory_gpus_and_af3_overrides(self):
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
    for flag in ('--input_dir=x', '--json_path=x', '--work_queue_dir=x'):
      with self.assertRaisesRegex(ValueError, 'override'):
        cyclic.configure(
            _args_for(self.input_json, '--cyclic-config', str(cfg_path)),
            [flag],
        )

  def test_list_of_inputs_rejected_in_cyclic_mode(self):
    self.input_json.write_text('[{"sequences": []}, {"sequences": []}]')
    cfg_path = self.tmp_path / 'cycles.json'
    cfg_path.write_text(json.dumps(_sample_cycle_json()))
    with self.assertRaisesRegex(ValueError, 'one AF3 input object'):
      cyclic.configure(
          _args_for(self.input_json, '--cyclic-config', str(cfg_path)), []
      )

  def test_invalid_cycle_declarations_fail_early(self):
    for bad in ([], {'cycles': []}, {'policy': 'residue_interval_minabs_v2', 'cycles': []}):
      os.environ[cyclic.CYCLE_ENV_NAME] = json.dumps(bad)
      with self.assertRaisesRegex(ValueError, 'cycl'):
        cyclic.configure(_args_for(self.input_json), [])

  def test_stale_atomization_env_rejected_when_flag_absent(self):
    os.environ[cyclic.ATOMIZE_ENV_NAME] = '[["OTHER", 99]]'
    with self.assertRaisesRegex(ValueError, '--atomize-bonded-residues is absent'):
      cyclic.configure(_args_for(self.input_json), [])

  def test_atomization_selection_derived_from_current_input(self):
    self.input_json.write_text(json.dumps(_sample_fold_input_with_bonds()))
    cfg = _sample_cycle_json()
    os.environ[cyclic.CYCLE_ENV_NAME] = json.dumps(cfg)
    os.environ[cyclic.ATOMIZE_ENV_NAME] = '[["OTHER", 99]]'
    self.assertTrue(
        cyclic.configure(
            _args_for(self.input_json, '--atomize-bonded-residues'), []
        )
    )
    self.assertEqual(
        json.loads(os.environ[cyclic.ATOMIZE_ENV_NAME]), [['A', 1], ['A', 8]]
    )
    self.assertEqual(json.loads(os.environ[cyclic.CYCLE_ENV_NAME]), cfg)

  def test_atomization_works_standalone_without_cyclic_config(self):
    self.input_json.write_text(json.dumps(_sample_fold_input_with_bonds()))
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
    os.environ[cyclic.CYCLE_ENV_NAME] = json.dumps(_sample_cycle_json())
    with self.assertRaisesRegex(ValueError, 'invalid atomization endpoints'):
      cyclic.configure(
          _args_for(self.input_json, '--atomize-bonded-residues'), []
      )

  def test_missing_engine_modules_raise_actionable_error(self):
    with mock.patch('importlib.util.find_spec', return_value=None):
      with self.assertRaisesRegex(ValueError, 'does not include cyclic support'):
        cyclic.verify_engine_support()


if __name__ == '__main__':
  unittest.main()
