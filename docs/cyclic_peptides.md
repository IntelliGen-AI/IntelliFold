# Cyclic Peptide Inference (JAX)

IntelliFold's JAX inference engine includes opt-in support for covalently cyclized
peptides using the standard IntelliFold-v2 weights:

- **Cyclic relative positional encoding (RPE)** (`residue_interval_minabs_v2`):
  wraps pairwise residue offsets circularly inside declared 1-based residue
  intervals (`1 <= start_residue_index < end_residue_index`), choosing the
  strictly shorter offset when multiple intervals overlap and preserving the
  original sign for exact half-ring opposites.
- **Explicit polymer–polymer bond & terminal chemistry features**: retains
  explicit inter-residue polymer–polymer covalent bonds declared in
  `bondedAtomPairs`, resolves polymer–polymer token endpoints, and clears
  consumed `is_start_terminus` / `is_end_terminus` flags on head-to-tail
  peptide `C`–`N` backbone closures (note: C-terminus-to-sidechain
  lactam/lactone closures are not currently modified).
- **Optional bonded-residue atomization (`--atomize-bonded-residues`)**:
  expands protein residues at explicit `bondedAtomPairs` endpoints into
  per-atom tokens with canonical adjacent backbone `C`–`N` edges, while
  repeating the source residue's MSA/template column across its atom tokens.

When none of `--cyclic`, `--cyclic-config`, or `--atomize-bonded-residues` is
passed, all cyclic hooks are disabled and standard inference (including
directory batches and `--gpus`) is unchanged.

## Installation

Install the vendored AlphaFold 3 engine from this repository so the cyclic
pipeline modules are present, then install the `intellifold` wrapper:

```bash
pip install --no-cache-dir --force-reinstall --no-deps ./third_party/alphafold3
build_data
pip install .
```

## Preparing Inputs

1. **AF3 input JSON**: declare the covalent closure bond(s) in
   `bondedAtomPairs` using standard 1-based residue IDs (for example, a
   head-to-tail `C`–`N` bond `[["A", 1, "N"], ["A", 8, "C"]]` or disulfide
   `SG`–`SG` bond). The cycle config only controls RPE wrapping; it does not
   add chemical bonds by itself.

2. **Automatic mode (`--cyclic`, recommended)**: automatically derives 1-based
   cyclic intervals from intra-chain polymer covalent bonds spanning at least
   two residues (`|r1 - r2| >= 2`) in `bondedAtomPairs`, and resolves chain IDs
   to AlphaFold 3's post-cleaning chain order automatically. Adjacent-residue
   links (`|r1 - r2| == 1`, such as bonds to modified residues along a linear
   backbone) are ignored when deriving cycles. If an input only contains
   cross-chain polymer–polymer bonds, linear RPE is preserved while still
   retaining those covalent bonds.

3. **Explicit override (`--cyclic-config`)**: if you want to specify intervals
   manually, start from
   [`examples/cyclic/cycle_config.json`](../examples/cyclic/cycle_config.json):
   - `chain_id` (recommended): uppercase string chain ID from your AF3 input
     JSON (e.g. `"A"`). The CLI resolves it to AlphaFold 3's post-cleaning
     integer `asym_id` automatically.
   - `asym_id` (optional alternative to `chain_id`): 1-based integer chain ID
     **after** `clean_structure` sorts surviving non-water chains in
     reverse-spreadsheet mmCIF order (`A < B < ... < Z < AA < BA ...`,
     *not* JSON input order).
   - `start_residue_index`, `end_residue_index`: **1-based** residue indices
     (`1 <= start < end <= chain_length`), matching `bondedAtomPairs` and
     `TokenFeatures.residue_index` (where `0` is padding).
   - `policy`: must be `"residue_interval_minabs_v2"`.

```json
{
  "schema": "declared_cycles_v2",
  "policy": "residue_interval_minabs_v2",
  "cycles": [
    {
      "chain_id": "A",
      "start_residue_index": 1,
      "end_residue_index": 8
    }
  ]
}
```

If an explicit config has only cross-chain closures where standard linear RPE
should be preserved while retaining polymer–polymer bonds, supply an empty
`cycles` list with `"empty_interval_reason": "cross_chain_native_RPE_by_policy"`.

## Running

```bash
# Recommended: auto-derive 1-based cyclic RPE intervals from bondedAtomPairs
intellifold predict input.json \
  --cyclic \
  --model-dir model_v2 \
  --output-dir out_cyclic \
  -- --norun_data_pipeline

# Explicit cycle config override:
intellifold predict input.json \
  --cyclic-config cycle_config.json \
  --model-dir model_v2 \
  --output-dir out_cyclic \
  -- --norun_data_pipeline

# Also atomize protein residues at explicit bondedAtomPairs endpoints:
intellifold predict input.json \
  --cyclic \
  --atomize-bonded-residues \
  --model-dir model_v2 \
  --output-dir out_cyclic_atomized \
  -- --norun_data_pipeline
```

## Process Isolation Note

Because cyclic RPE intervals are applied during JAX model tracing and
bonded-residue atomization selections are bound to a single input JSON, runs
that pass `--cyclic`, `--cyclic-config`, or `--atomize-bonded-residues` require
**one input JSON file per process** (directory inputs, `--gpus` queue mode, and
AF3 input-override flags are rejected only when these flags are active). Launch
separate processes with separate `--output-dir` directories when running
multiple cyclic targets.
