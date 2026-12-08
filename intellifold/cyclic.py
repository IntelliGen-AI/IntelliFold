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
import re

CYCLE_ENV_NAME = 'INTFOLD_CYCLIC_CONFIG_JSON'
ATOMIZE_ENV_NAME = 'INTFOLD_ATOMIZE_RESIDUES_JSON'

_POLYMER_KINDS = frozenset({'protein', 'rna', 'dna'})
_WATER_CCDS = frozenset({'HOH', 'DOD'})

_DISALLOWED_AF3_FLAGS = frozenset({
    'input_dir',
    'json_path',
    'work_queue_dir',
    'flagfile',
})

_REQUIRED_ENGINE_MODULES = (
    'alphafold3.model.pipeline.bond_atomization',
    'alphafold3.model.pipeline.bond_chemistry',
    'alphafold3.model.pipeline.cyclic_bonds',
    'alphafold3.model.pipeline.cyclic_rpe_policy',
)


def _str_id_to_int_id(str_id: str) -> int:
  """Match alphafold3.structure.mmcif.str_id_to_int_id reverse-spreadsheet order."""
  if not isinstance(str_id, str) or not re.fullmatch(r'[A-Z]+', str_id):
    raise ValueError(
        f'AF3 chain ID must consist of uppercase letters A-Z, got {str_id!r}.'
    )
  offset = ord('A') - 1
  out = 0
  for i, ch in enumerate(str_id):
    out += (ord(ch) - offset) * (26**i)
  return out


def _is_water_only_ligand(entity: dict) -> bool:
  ccds = entity.get('ccdCodes')
  return isinstance(ccds, list) and bool(ccds) and all(
      c in _WATER_CCDS for c in ccds
  )


def parse_input_chains(fold_input: dict) -> tuple[list[dict], dict[str, dict]]:
  """Return surviving chains sorted in AF3 post-cleaning reverse-spreadsheet order.

  Matches `structure_cleaning.clean_structure` (`struc.with_sorted_chains`,
  `filter_waters=True`) so 1-based `asym_id` aligns with `TokenFeatures.asym_id`.
  """
  if not isinstance(fold_input, dict) or not isinstance(
      fold_input.get('sequences'), list
  ):
    raise ValueError(
        'cyclic inference requires one AF3 input object with a sequences list.'
    )
  seen: set[str] = set()
  raw_chains: list[dict] = []
  for entry in fold_input['sequences']:
    if not isinstance(entry, dict) or len(entry) != 1:
      raise ValueError('invalid input sequence entity in AF3 JSON.')
    kind, entity = next(iter(entry.items()))
    if kind not in {'protein', 'rna', 'dna', 'ligand'} or not isinstance(
        entity, dict
    ):
      raise ValueError(f'unsupported input sequence entity kind: {kind!r}.')
    ids = entity.get('id')
    ids = [ids] if isinstance(ids, str) else ids
    if not isinstance(ids, list) or not ids:
      raise ValueError('every sequence entity must declare one or more chain IDs.')
    seq_len: int | None = None
    if kind in _POLYMER_KINDS:
      seq = entity.get('sequence')
      if not isinstance(seq, str) or not seq:
        raise ValueError(f'{kind} chain requires a non-empty sequence.')
      seq_len = len(seq)
    is_water = kind == 'ligand' and _is_water_only_ligand(entity)
    for cid in ids:
      _str_id_to_int_id(cid)
      if cid in seen:
        raise ValueError(f'duplicate chain ID in AF3 input JSON: {cid!r}.')
      seen.add(cid)
      if not is_water:
        raw_chains.append({
            'chain_id': cid,
            'kind': kind,
            'seq_len': seq_len,
        })
  sorted_chains = sorted(
      raw_chains, key=lambda item: _str_id_to_int_id(item['chain_id'])
  )
  by_id: dict[str, dict] = {}
  for idx, info in enumerate(sorted_chains, start=1):
    info['asym_id'] = idx
    by_id[info['chain_id']] = info
  return sorted_chains, by_id


def derive_cycles_from_input(fold_input: dict) -> dict:
  """Auto-derive 1-based declared_cycles_v2 config from AF3 JSON bondedAtomPairs.

  Intra-chain polymer covalent bonds spanning at least 2 residues (`|r1 - r2| >= 2`)
  become cyclic RPE intervals; adjacent-residue backbone links (`|r1 - r2| == 1`,
  e.g. bonds connecting modified residues along the linear backbone) are skipped.
  If only cross-chain polymer-polymer bonds exist, returns an explicit
  `cross_chain_native_RPE_by_policy` empty-cycles declaration so polymer-polymer
  bonds are retained without wrapping linear RPE.
  """
  _, by_id = parse_input_chains(fold_input)
  bonds = fold_input.get('bondedAtomPairs')
  if bonds is None:
    bonds = []
  if not isinstance(bonds, list):
    raise ValueError('bondedAtomPairs must be a list when present.')

  has_pp_bond = False
  intervals: set[tuple[int, str, int, int]] = set()
  for bond in bonds:
    if not isinstance(bond, (list, tuple)) or len(bond) != 2:
      raise ValueError('each entry in bondedAtomPairs must be a pair of atoms.')
    parsed = []
    for atom in bond:
      if (
          not isinstance(atom, (list, tuple))
          or len(atom) != 3
          or not isinstance(atom[0], str)
          or type(atom[1]) is not int
          or atom[1] < 1
          or not isinstance(atom[2], str)
          or not atom[2].strip()
      ):
        raise ValueError(f'invalid bondedAtomPairs endpoint: {atom!r}.')
      cid, res_id, _ = atom
      if cid not in by_id:
        raise ValueError(f'unknown chain ID in bondedAtomPairs: {cid!r}.')
      info = by_id[cid]
      if info['kind'] in _POLYMER_KINDS and res_id > info['seq_len']:
        raise ValueError(
            f'bondedAtomPairs residue {(cid, res_id)} exceeds chain length '
            f'{info["seq_len"]}.'
        )
      parsed.append((cid, res_id, info))
    (c1, r1, info1), (c2, r2, info2) = parsed
    if info1['kind'] in _POLYMER_KINDS and info2['kind'] in _POLYMER_KINDS:
      has_pp_bond = True
      if c1 == c2 and abs(r1 - r2) >= 2:
        intervals.add((info1['asym_id'], c1, min(r1, r2), max(r1, r2)))

  if intervals:
    return {
        'schema': 'declared_cycles_v2',
        'policy': 'residue_interval_minabs_v2',
        'cycles': [
            {
                'chain_id': cid,
                'asym_id': aid,
                'start_residue_index': start,
                'end_residue_index': end,
            }
            for aid, cid, start, end in sorted(intervals)
        ],
    }
  if has_pp_bond:
    return {
        'schema': 'declared_cycles_v2',
        'policy': 'residue_interval_minabs_v2',
        'cycles': [],
        'empty_interval_reason': 'cross_chain_native_RPE_by_policy',
    }
  raise ValueError(
      '--cyclic requires at least one polymer-polymer covalent bond in '
      'bondedAtomPairs (or pass --cyclic-config explicitly).'
  )


def resolve_and_validate_cycle_config(
    config: dict, fold_input: dict
) -> tuple[dict, tuple]:
  """Resolve chain_id -> post-cleaning asym_id and cross-validate against INPUT."""
  if not isinstance(config, dict):
    raise ValueError('the cycle configuration must be a JSON object.')
  sorted_chains, by_id = parse_input_chains(fold_input)
  raw_cycles = config.get('cycles')
  if not isinstance(raw_cycles, list):
    raise ValueError(
        'invalid cyclic configuration: expected a cycles list.'
    )

  resolved_cycles = []
  for entry in raw_cycles:
    if not isinstance(entry, dict):
      raise ValueError('each cycle entry must be a JSON object.')
    has_chain_id = 'chain_id' in entry and entry['chain_id'] is not None
    has_asym_id = 'asym_id' in entry and entry['asym_id'] is not None
    if not has_chain_id and not has_asym_id:
      raise ValueError(
          'each cycle entry must specify "chain_id" (recommended) or "asym_id".'
      )

    info = None
    if has_chain_id:
      cid = entry['chain_id']
      if not isinstance(cid, str) or cid not in by_id:
        raise ValueError(
            f'cycle chain_id {cid!r} not found in input JSON chains '
            f'{[c["chain_id"] for c in sorted_chains]}.'
        )
      info = by_id[cid]
      if has_asym_id:
        aid = entry['asym_id']
        if type(aid) is not int or aid != info['asym_id']:
          raise ValueError(
              f'cycle entry specifies chain_id={cid!r} (post-cleaning '
              f'asym_id={info["asym_id"]}) which conflicts with asym_id={aid!r}.'
          )
    else:
      aid = entry['asym_id']
      if type(aid) is not int or aid < 1 or aid > len(sorted_chains):
        raise ValueError(
            f'cycle asym_id={aid!r} out of range for input JSON '
            f'(1..{len(sorted_chains)} in reverse-spreadsheet chain order: '
            f'{[c["chain_id"] for c in sorted_chains]}).'
        )
      info = sorted_chains[aid - 1]

    if info['kind'] not in _POLYMER_KINDS:
      raise ValueError(
          f'cycle target chain {info["chain_id"]!r} (asym_id={info["asym_id"]}) '
          f'is {info["kind"]!r}, not a polymer chain.'
      )

    start = entry.get('start_residue_index')
    end = entry.get('end_residue_index')
    if type(start) is not int or type(end) is not int:
      raise ValueError(
          'start_residue_index and end_residue_index must be 1-based integers.'
      )
    if start < 1 or end <= start or end > info['seq_len']:
      raise ValueError(
          f'cycle interval [{start}, {end}] on chain {info["chain_id"]!r} '
          f'(asym_id={info["asym_id"]}) is out of 1-based bounds '
          f'[1, {info["seq_len"]}].'
      )

    resolved_cycles.append({
        'chain_id': info['chain_id'],
        'asym_id': info['asym_id'],
        'start_residue_index': start,
        'end_residue_index': end,
    })

  resolved = dict(config)
  resolved['cycles'] = resolved_cycles

  from alphafold3.model.pipeline import cyclic_rpe_policy

  try:
    validated = cyclic_rpe_policy.validate_config(resolved)
  except (ValueError, KeyError, TypeError, AttributeError) as exc:
    raise ValueError(f'invalid cyclic configuration: {exc}') from exc
  return resolved, validated


def verify_engine_support() -> None:
  """Check that the installed alphafold3 engine includes cyclic support."""
  missing = [
      mod
      for mod in _REQUIRED_ENGINE_MODULES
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

  auto_cyclic = bool(getattr(args, 'cyclic', False))
  config_file = getattr(args, 'cyclic_config', None)
  if auto_cyclic and config_file:
    raise ValueError(
        'cannot combine --cyclic with --cyclic-config; use --cyclic to '
        'auto-derive cycles from bondedAtomPairs or --cyclic-config to pass '
        'explicit intervals.'
    )

  env_cycle_raw = os.environ.get(CYCLE_ENV_NAME)
  has_cycle_mode = auto_cyclic or bool(config_file) or bool(
      env_cycle_raw and env_cycle_raw.strip()
  )
  if not has_cycle_mode and not atomize:
    return False

  if args.gpus is not None or not Path(args.input).is_file():
    raise ValueError(
        'cyclic inference requires one input JSON file per process; '
        'directory mode and --gpus cannot share a per-input cyclic or '
        'atomization configuration.'
    )
  for flag in af3_extra:
    if flag.startswith('-'):
      name = flag.lstrip('-').split('=', 1)[0]
      if name in _DISALLOWED_AF3_FLAGS:
        raise ValueError(
            f'cyclic inference cannot override its single input with {flag}.'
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
  if has_cycle_mode:
    if auto_cyclic:
      config = derive_cycles_from_input(fold_input)
      resolved, cycles = resolve_and_validate_cycle_config(config, fold_input)
    else:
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
      resolved, cycles = resolve_and_validate_cycle_config(config, fold_input)
    os.environ[CYCLE_ENV_NAME] = json.dumps(resolved, separators=(',', ':'))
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
