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

"""Backbone-bond-aware terminal flags for covalently cyclized peptides.

Currently handles explicit covalent peptide C-N backbone closures (head-to-tail
cyclizations); C-terminus-to-sidechain lactam/lactone closures are not modified.
"""

import dataclasses
import numpy as np

from alphafold3.constants import mmcif_names


def terminal_updates(residues, struct):
  """Clear consumed N/C terminus flags for inter-residue peptide C-N bonds."""
  start = residues.is_start_terminus.copy()
  end = residues.is_end_terminus.copy()
  updates = []
  if not struct.bonds:
    return residues, updates
  indices = {
      (str(c), int(r)): i
      for i, (c, r) in enumerate(
          zip(residues.chain_id, residues.res_id, strict=True)
      )
  }
  a, b = struct.bonds.get_atom_indices(struct.atom_key)
  bond_types = getattr(struct.bonds, 'type', None)
  peptide_types = {mmcif_names.PROTEIN_CHAIN, mmcif_names.POLYPEPTIDE_D_CHAIN}
  for idx, (first, second) in enumerate(zip(a, b, strict=True)):
    if bond_types is not None and bond_types[idx] != mmcif_names.COVALENT_BOND:
      continue
    if (
        struct.chain_type[first] not in peptide_types
        or struct.chain_type[second] not in peptide_types
    ):
      continue
    atoms = {str(struct.atom_name[first]), str(struct.atom_name[second])}
    if atoms != {'C', 'N'}:
      continue
    carbon, nitrogen = (
        (first, second) if struct.atom_name[first] == 'C' else (second, first)
    )
    carbon_id = (str(struct.chain_id[carbon]), int(struct.res_id[carbon]))
    nitrogen_id = (str(struct.chain_id[nitrogen]), int(struct.res_id[nitrogen]))
    if carbon_id == nitrogen_id:
      continue
    ci, ni = indices[carbon_id], indices[nitrogen_id]
    if bool(end[ci]):
      updates.append({
          'source_residue_id': list(carbon_id),
          'flag': 'is_end_terminus',
          'before': True,
          'after': False,
          'bond_atom_ids': [
              list(carbon_id) + ['C'],
              list(nitrogen_id) + ['N'],
          ],
      })
      end[ci] = False
    if bool(start[ni]):
      updates.append({
          'source_residue_id': list(nitrogen_id),
          'flag': 'is_start_terminus',
          'before': True,
          'after': False,
          'bond_atom_ids': [
              list(carbon_id) + ['C'],
              list(nitrogen_id) + ['N'],
          ],
      })
      start[ni] = False
  # Return new arrays without mutating the input residue layout.
  return (
      dataclasses.replace(
          residues, is_start_terminus=start, is_end_terminus=end
      ),
      updates,
  )


def linked_termini(residues, struct):
  """Return updated residue terminal flags for backbone C-N covalent links."""
  return terminal_updates(residues, struct)[0]
