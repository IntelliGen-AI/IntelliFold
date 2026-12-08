# Cyclic Peptide Inference (JAX)

IntelliFold's JAX inference engine includes opt-in support for covalently cyclized
peptides using the standard IntelliFold-v2 weights:

- **Cyclic relative positional encoding (RPE)** (`residue_interval_minabs_v2`):
  wraps pairwise residue offsets circularly inside declared native residue
  intervals, choosing the strictly shorter offset when multiple intervals
  overlap and preserving the original sign for exact half-ring opposites.
- **Explicit polymer–polymer bond & terminal chemistry features**: retains
  explicit inter-residue polymer–polymer covalent bonds declared in
  `bondedAtomPairs`, resolves polymer–polymer token endpoints, and clears
  consumed `is_start_terminus` / `is_end_terminus` flags on peptide `C`–`N`
  backbone closures.
- **Optional bonded-residue atomization (`--atomize-bonded-residues`)**:
  expands protein residues at explicit `bondedAtomPairs` endpoints into
  per-atom tokens with canonical adjacent backbone `C`–`N` edges, while
  repeating the source residue's MSA/template column across its atom tokens.

When neither `--cyclic-config` nor `--atomize-bonded-residues` is passed, all
cyclic hooks are disabled and standard inference (including directory batches
and `--gpus`) is unchanged.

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
   `bondedAtomPairs` (for example, a head-to-tail `C`–`N` bond or disulfide
   `SG`–`SG` bond). The cycle config only controls RPE wrapping; it does not
   add chemical bonds by itself.
2. **Cycle configuration JSON (`declared_cycles_v2`)**: start from
   [`examples/cyclic/cycle_config.json`](../examples/cyclic/cycle_config.json)
   and set each cyclic interval using **native** indices after structure
   cleaning and tokenization:
   - `asym_id`: 1-based integer chain ID assigned in input order (not the
     string chain name).
   - `start_residue_index`, `end_residue_index`: 0-based native residue indices
     for the closed ring interval (`0 <= start < end`).
   - `policy`: must be `"residue_interval_minabs_v2"`.

```json
{
  "schema": "declared_cycles_v2",
  "policy": "residue_interval_minabs_v2",
  "cycles": [
    {
      "asym_id": 1,
      "start_residue_index": 0,
      "end_residue_index": 7
    }
  ]
}
```

If an input only contains cross-chain covalent closures where standard linear
RPE should be preserved while retaining polymer–polymer bonds, supply an empty
`cycles` list with `"empty_interval_reason": "cross_chain_native_RPE_by_policy"`.

## Running

```bash
# Cyclic RPE + explicit polymer-polymer bonds and terminal chemistry:
intellifold predict input.json \
  --cyclic-config cycle_config.json \
  --model-dir model_v2 \
  --output-dir out_cyclic \
  -- --norun_data_pipeline

# Also atomize protein residues at explicit bondedAtomPairs endpoints:
intellifold predict input.json \
  --cyclic-config cycle_config.json \
  --atomize-bonded-residues \
  --model-dir model_v2 \
  --output-dir out_cyclic_atomized \
  -- --norun_data_pipeline
```

## Process Isolation Note

Because cyclic RPE intervals are applied during JAX model tracing and
bonded-residue atomization selections are bound to a single input JSON, runs
that pass `--cyclic-config` or `--atomize-bonded-residues` require **one input
JSON file per process** (directory inputs and `--gpus` queue mode are rejected
only when these flags are active). Launch separate processes with separate
`--output-dir` directories when running multiple cyclic targets.
