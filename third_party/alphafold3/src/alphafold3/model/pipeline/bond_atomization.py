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

"""Optional full-residue atomization at explicit protein bond endpoints.

When `INTFOLD_ATOMIZE_RESIDUES_JSON` is unset, atomization is disabled and
every helper leaves baseline layouts, sequences, and bonds unchanged. When
enabled, a launch binds one input and its derived endpoint selection before
engine imports and uses a fresh process for each input. Parsed selections are
cached by their explicit content, never independently of the current
environment value. Numerical/native dependencies are imported only by layout
helpers.
"""

from __future__ import annotations

from collections import Counter
import dataclasses
from functools import lru_cache
import json
import numbers
import os

ENV_NAME = 'INTFOLD_ATOMIZE_RESIDUES_JSON'
_LAST_AUDIT = None
_LAST_ADJACENT_BONDS = []


def _chain_id(value):
  return isinstance(value, str) and bool(value.strip())


def _residue_id(value):
  # JSON integer source IDs only; never coerce True, "1" or 1.5 to residue 1.
  return type(value) is int and value > 0


def parse_residue_selection(value):
  """Read nonempty [source chain ID, positive 1-based residue ID] rows."""
  rows = json.loads(value) if isinstance(value, str) else value
  if not isinstance(rows, list) or not rows:
    raise ValueError('Explicit nonempty residue selection required')
  result = set()
  for row in rows:
    if (
        not isinstance(row, (list, tuple))
        or len(row) != 2
        or not _chain_id(row[0])
        or not _residue_id(row[1])
    ):
      raise ValueError('Expected [source_chain_id, positive_source_residue_id]')
    result.add((row[0], row[1]))
  return frozenset(result)


def selected_residues():
  """Return the current launch selection, or empty when atomization is off."""
  raw = os.environ.get(ENV_NAME)
  return frozenset() if raw is None else _parse_cached(raw)


@lru_cache(maxsize=8)
def _parse_cached(raw):
  """Cache by explicit content, so a changed environment never reuses IDs."""
  return parse_residue_selection(raw)


def is_forced_residue(chain_id, residue_id):
  return (str(chain_id), int(residue_id)) in selected_residues()


def residues_from_input_json(data):
  """Validate explicit bonds and select only their protein residue endpoints.

  IDs are source JSON chain/residue identities, including grouped chain IDs.
  Bonds involving ligand/RNA/DNA endpoints are valid, but those residues are
  not forced. At least one explicit protein endpoint is required to opt in.
  """
  if not isinstance(data, dict) or not isinstance(data.get('sequences'), list):
    raise ValueError('Expected one AF3 input object with sequences')
  chains = {}
  for entry in data['sequences']:
    if not isinstance(entry, dict) or len(entry) != 1:
      raise ValueError('Invalid input sequence entity')
    kind, entity = next(iter(entry.items()))
    if kind not in {'protein', 'rna', 'dna', 'ligand'} or not isinstance(
        entity, dict
    ):
      raise ValueError('Invalid input sequence entity')
    ids = entity.get('id')
    ids = [ids] if isinstance(ids, str) else ids
    if not isinstance(ids, list) or not ids or not all(_chain_id(c) for c in ids):
      raise ValueError('Invalid input chain ID group')
    sequence = entity.get('sequence')
    if kind == 'protein' and (not isinstance(sequence, str) or not sequence):
      raise ValueError('Protein endpoint selection requires a nonempty sequence')
    for chain in ids:
      if chain in chains:
        raise ValueError(f'Duplicate input chain ID: {chain}')
      chains[chain] = (kind, len(sequence) if kind == 'protein' else None)
  bonds = data.get('bondedAtomPairs')
  bonds = [] if bonds is None else bonds
  if not isinstance(bonds, list):
    raise ValueError('Invalid explicit bondedAtomPairs list')
  selected = set()
  for bond in bonds:
    if not isinstance(bond, (list, tuple)) or len(bond) != 2:
      raise ValueError('Invalid explicit bond')
    for atom in bond:
      if (
          not isinstance(atom, (list, tuple))
          or len(atom) != 3
          or not _chain_id(atom[0])
          or not _residue_id(atom[1])
          or not _chain_id(atom[2])
      ):
        raise ValueError('Invalid source bond endpoint')
      chain, residue, _ = atom
      if chain not in chains:
        raise ValueError(f'Unknown source bond endpoint chain: {chain}')
      kind, length = chains[chain]
      if kind == 'protein':
        if residue > length:
          raise ValueError(
              f'Protein bond endpoint outside source sequence: {(chain, residue)}'
          )
        selected.add((chain, residue))
  return parse_residue_selection([list(row) for row in sorted(selected)])


def chain_sequence(all_tokens, chain_id):
  """Preserve baseline entity IDs; collapse multi-atom tokens only for forced residues."""
  forced = selected_residues()
  if not forced:
    return ','.join(all_tokens.res_name[all_tokens.chain_id == chain_id])
  names, seen = [], {}
  for chain, residue, name in zip(
      all_tokens.chain_id,
      all_tokens.res_id,
      all_tokens.res_name,
      strict=True,
  ):
    if chain != chain_id:
      continue
    key = (str(chain), int(residue))
    if key in forced:
      if key in seen:
        if seen[key] != str(name):
          raise ValueError('Conflicting source residue names')
      else:
        seen[key] = str(name)
        names.append(str(name))
    else:
      names.append(str(name))
  return ','.join(names)


def remap_bond_token_endpoints(all_tokens, bond_layout, renamed):
  """Use the actual forced endpoint atom token, never its CA fallback."""
  forced = selected_residues()
  if not forced:
    return renamed
  import numpy as np
  from alphafold3.constants import mmcif_names

  result = renamed.copy()
  for row in range(len(bond_layout.atom_name)):
    for side in range(2):
      chain = str(bond_layout.chain_id[row, side])
      residue = int(bond_layout.res_id[row, side])
      if (chain, residue) not in forced:
        continue
      if bond_layout.chain_type[row, side] not in mmcif_names.PEPTIDE_CHAIN_TYPES:
        raise ValueError('Forced endpoint is not in a peptide chain')
      name = str(bond_layout.atom_name[row, side])
      matches = np.flatnonzero(
          (all_tokens.chain_id == chain)
          & (all_tokens.res_id == residue)
          & (all_tokens.atom_name == name)
      )
      if len(matches) != 1:
        raise ValueError(
            f'No unique forced atom token: {(chain, residue, name)}'
        )
      result[row, side] = name
  return result


def _atom_id(layout, index):
  return (
      str(layout.chain_id[index]),
      int(layout.res_id[index]),
      str(layout.atom_name[index]),
  )


def validate_atomized_layout(flat, tokens, dense, standard_token_idxs):
  """Require unchanged atom inventory, exact one-atom tokens and MSA mapping."""
  global _LAST_AUDIT
  _LAST_AUDIT = None
  forced = selected_residues()
  if not forced:
    return None
  import numpy as np
  from alphafold3.constants import mmcif_names

  flat_ids = [_atom_id(flat, i) for i in range(len(flat.atom_name))]
  dense_ids = [
      (str(c), int(r), str(a))
      for c, r, a in zip(
          dense.chain_id.ravel(),
          dense.res_id.ravel(),
          dense.atom_name.ravel(),
          strict=True,
      )
      if a
  ]
  if len(set(flat_ids)) != len(flat_ids):
    raise ValueError('Duplicate source atom in flat layout')
  if Counter(flat_ids) != Counter(dense_ids):
    raise ValueError('Flat/dense atom inventory differs')
  if len(standard_token_idxs) != len(tokens.atom_name):
    raise ValueError('MSA/token index count differs')
  audit = []
  for chain, residue in sorted(forced):
    expected = {key for key in flat_ids if key[:2] == (chain, residue)}
    if not expected:
      raise ValueError(f'Forced residue absent: {(chain, residue)}')
    indices = np.flatnonzero(
        (tokens.chain_id == chain) & (tokens.res_id == residue)
    )
    observed = [_atom_id(tokens, i) for i in indices]
    if len(observed) != len(expected) or set(observed) != expected:
      raise ValueError(f'Incomplete forced atom tokens: {(chain, residue)}')
    if any(
        tokens.chain_type[i] not in mmcif_names.PEPTIDE_CHAIN_TYPES
        for i in indices
    ):
      raise ValueError('Forced residue lost peptide type')
    for index, representative in zip(indices, observed, strict=True):
      atoms = [
          (str(c), int(r), str(a))
          for c, r, a in zip(
              dense.chain_id[index],
              dense.res_id[index],
              dense.atom_name[index],
              strict=True,
          )
          if a
      ]
      if atoms != [representative]:
        raise ValueError(
            'Forced token dense atom identity differs from representative token'
        )
    msa_values = [standard_token_idxs[i] for i in indices]
    if any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, numbers.Integral)
        or v < 0
        for v in msa_values
    ):
      raise ValueError('Invalid atomized residue MSA/template column index')
    msa_indices = {int(v) for v in msa_values}
    if len(msa_indices) != 1:
      raise ValueError('Atomized residue MSA/template columns disagree')
    audit.append({
        'source_residue': [chain, residue],
        'atom_count': len(expected),
        'token_indices': indices.tolist(),
        'standard_token_index': next(iter(msa_indices)),
        'atom_names': [key[2] for key in observed],
    })
  _LAST_AUDIT = {
      'status': 'PASS',
      'token_count': len(tokens.atom_name),
      'flat_atom_count': len(flat_ids),
      'forced_residues': audit,
      'flat_dense_atom_inventory_equal': True,
  }
  return _LAST_AUDIT


def get_last_layout_audit():
  return _LAST_AUDIT


def get_added_adjacent_bonds():
  return list(_LAST_ADJACENT_BONDS)


def _edge_key(left, right):
  return tuple(sorted((tuple(left), tuple(right))))


def add_adjacent_backbone_bonds(existing, flat, empty_structure):
  """Add canonical source-adjacent C--N bonds touching forced residues only.

  Both atoms must already exist. Never add an atom, guess an alias, cross a
  chain boundary or bridge missing source residue IDs. The returned layout
  and output metadata describe the same additional edges.
  """
  global _LAST_ADJACENT_BONDS
  forced = selected_residues()
  _LAST_ADJACENT_BONDS = []
  if not forced:
    return existing, empty_structure
  import numpy as np
  from alphafold3.constants import mmcif_names
  from alphafold3.model.atom_layout import atom_layout

  known, peptide_residues = {}, set()
  for index in range(len(flat.atom_name)):
    key = _atom_id(flat, index)
    if key in known:
      raise ValueError('Duplicate source atom in flat layout')
    known[key] = index
    if flat.chain_type[index] in mmcif_names.PEPTIDE_CHAIN_TYPES:
      peptide_residues.add(key[:2])
  if not forced <= peptide_residues:
    raise ValueError(
        f'Forced peptide residues absent: {sorted(forced - peptide_residues)}'
    )
  seen = set()
  if existing is not None:
    for index in range(len(existing.atom_name)):
      left = (
          str(existing.chain_id[index, 0]),
          int(existing.res_id[index, 0]),
          str(existing.atom_name[index, 0]),
      )
      right = (
          str(existing.chain_id[index, 1]),
          int(existing.res_id[index, 1]),
          str(existing.atom_name[index, 1]),
      )
      seen.add(_edge_key(left, right))
  edges = []
  for chain, residue in sorted(peptide_residues):
    adjacent = (chain, residue + 1)
    if adjacent not in peptide_residues or not (
        {(chain, residue), adjacent} & forced
    ):
      continue
    left, right = (chain, residue, 'C'), (chain, residue + 1, 'N')
    if left not in known or right not in known or _edge_key(left, right) in seen:
      continue
    edges.append((left, right))
    seen.add(_edge_key(left, right))
  _LAST_ADJACENT_BONDS = [[list(left), list(right)] for left, right in edges]
  if not edges:
    return existing, empty_structure
  extra = atom_layout.AtomLayout(
      atom_name=np.asarray([[a[2], b[2]] for a, b in edges], dtype=object),
      res_id=np.asarray([[a[1], b[1]] for a, b in edges], dtype=int),
      chain_id=np.asarray([[a[0], b[0]] for a, b in edges], dtype=object),
  )
  extra = atom_layout.fill_in_optional_fields(extra, reference_atoms=flat)
  if existing is None or not existing.atom_name.size:
    combined = extra
  else:
    combined = atom_layout.AtomLayout(**{
        field.name: (
            np.concatenate(
                [getattr(existing, field.name), getattr(extra, field.name)],
                axis=0,
            )
            if getattr(existing, field.name) is not None
            and getattr(extra, field.name) is not None
            else None
        )
        for field in dataclasses.fields(existing)
    })
  output = empty_structure.add_bonds(edges, bond_type=mmcif_names.COVALENT_BOND)
  return combined, output
