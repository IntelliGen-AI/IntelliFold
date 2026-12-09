"""Verify that IntelliFold preserves O1 on standalone saccharides by default."""

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_JAX_INFERENCE = REPO_ROOT / 'intellifold' / 'run_jax_inference.py'


def _parse_run_jax_inference() -> ast.Module:
  return ast.parse(RUN_JAX_INFERENCE.read_text(encoding='utf-8'))


def _kwarg_default(fn: ast.FunctionDef, name: str):
  for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
    if arg.arg == name:
      assert isinstance(default, ast.Constant), f'Non-constant default for {name}'
      return default.value
  raise AssertionError(f'{fn.name} has no keyword-only argument {name!r}')


class TestStandaloneGlycansDefault(unittest.TestCase):

  def test_flag_default_is_true(self):
    tree = _parse_run_jax_inference()
    flag_default = None
    for node in tree.body:
      if (
          isinstance(node, ast.Assign)
          and len(node.targets) == 1
          and isinstance(node.targets[0], ast.Name)
          and node.targets[0].id == '_FIX_STANDALONE_GLYCANS'
      ):
        call = node.value
        assert isinstance(call, ast.Call)
        assert isinstance(call.args[0], ast.Constant)
        assert call.args[0].value == 'fix_standalone_glycans'
        assert isinstance(call.args[1], ast.Constant)
        flag_default = call.args[1].value
        break
    self.assertIs(flag_default, True)

  def test_function_defaults_are_true(self):
    tree = _parse_run_jax_inference()
    checked = []
    for node in tree.body:
      if isinstance(node, ast.FunctionDef) and node.name in {
          'predict_structure',
          'process_fold_input',
      }:
        self.assertIs(_kwarg_default(node, 'fix_standalone_glycans'), True)
        checked.append(node.name)
    self.assertEqual(checked.count('predict_structure'), 1)
    self.assertEqual(checked.count('process_fold_input'), 3)

  def test_atom_layout_preserves_standalone_o1_when_installed(self):
    try:
      from alphafold3.constants import mmcif_names
      from alphafold3.model.atom_layout import atom_layout
    except (ImportError, FileNotFoundError):
      self.skipTest(
          'alphafold3 engine or built CCD data not available in this environment'
      )

    # Standalone saccharides (both linking and non-linking) keep O1 with fix=True
    for ccd in ('BGC', 'BOG'):
      self.assertEqual(
          atom_layout.get_link_drop_atoms(
              res_name=ccd,
              chain_type=mmcif_names.NON_POLYMER_CHAIN,
              is_start_terminus=False,
              is_end_terminus=False,
              bonded_atoms=set(),
              drop_ligand_leaving_atoms=True,
              fix_standalone_glycans=True,
          ),
          set(),
      )
      self.assertEqual(
          atom_layout.get_link_drop_atoms(
              res_name=ccd,
              chain_type=mmcif_names.NON_POLYMER_CHAIN,
              is_start_terminus=False,
              is_end_terminus=False,
              bonded_atoms=set(),
              drop_ligand_leaving_atoms=True,
              fix_standalone_glycans=False,
          ),
          {'O1'},
      )

    # Covalently linked saccharide still drops O1 when bonded via another atom
    self.assertEqual(
        atom_layout.get_link_drop_atoms(
            res_name='BGC',
            chain_type=mmcif_names.NON_POLYMER_CHAIN,
            is_start_terminus=False,
            is_end_terminus=False,
            bonded_atoms={'C1'},
            drop_ligand_leaving_atoms=True,
            fix_standalone_glycans=True,
        ),
        {'O1'},
    )


if __name__ == '__main__':
  unittest.main()
