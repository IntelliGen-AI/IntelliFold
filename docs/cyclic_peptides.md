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
      "chain_id": "B",
      "start_residue_index": 1,
      "end_residue_index": 14
    }
  ]
}
```

If an explicit config has only cross-chain closures where standard linear RPE
should be preserved while retaining polymer–polymer bonds, supply an empty
`cycles` list with `"empty_interval_reason": "cross_chain_native_RPE_by_policy"`.

## Worked Example: PDB 9CDU (Rhombotarget A + 14-aa Cyclic Peptide)

[`examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json`](../examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json)
is a minimal, self-contained AlphaFold 3 JSON for
[PDB 9CDU](https://www.rcsb.org/structure/9CDU) (2.61 Å X-ray structure of
Rhombotarget A chain `A`, 465 aa, bound to a 14-residue all-standard
head-to-tail backbone-cyclized peptide `KLFGPDPYLPENVQ` chain `B`, with
experimental `B:1 N`–`B:14 C` amide bond length 1.350 Å — no custom `userCCD`
needed). It uses single-sequence placeholder MSAs so it can be run directly
with `--norun_data_pipeline`; for full-accuracy prediction, remove the
placeholder MSA fields and run the data pipeline with `--db_dir=...`.

```bash
# Recommended: auto-derive B:1..14 cyclic RPE + polymer-polymer bond from bondedAtomPairs
intellifold predict examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json \
  --cyclic \
  --model-dir model_v2 \
  --output-dir out_9cdu_cyclic \
  -- --norun_data_pipeline

# Equivalent explicit cycle config override:
intellifold predict examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json \
  --cyclic-config examples/cyclic/cycle_config.json \
  --model-dir model_v2 \
  --output-dir out_9cdu_cyclic \
  -- --norun_data_pipeline

# Optional: also atomize B:1 (LYS) and B:14 (GLN) bond endpoints:
intellifold predict examples/cyclic/9cdu_rhombotarget_cyclic_peptide.json \
  --cyclic \
  --atomize-bonded-residues \
  --model-dir model_v2 \
  --output-dir out_9cdu_cyclic_atomized \
  -- --norun_data_pipeline
```

Observed feature-pipeline behavior on `9cdu_rhombotarget_cyclic_peptide.json`:

| Mode | Tokens | Active polymer–polymer bond edges | `B:14` (GLN) heavy atoms | RPE offset `B:1→B:14` / `B:14→B:1` | Half-ring `B:1→B:8` |
|---|---:|---:|---:|---|---|
| Baseline (no flags) | 479 | 0 (dropped) | 10 (retains `OXT`) | `-13` / `+13` (linear) | `-7` |
| `--cyclic` (or `--cyclic-config`) | 479 | 1 (`B:1`–`B:14`, tokens `[465, 478]`) | 9 (`OXT` removed) | `+1` / `-1` (wrapped) | `-7` |
| `--cyclic --atomize-bonded-residues` | 495 | 3 (`B:1 N`–`B:14 C` + adjacent `B:1`–`B:2`, `B:13`–`B:14`) | 9 (`OXT` removed) | `+1` / `-1` (wrapped) | `-7` |

Receptor chain `A` (465 aa) and cross-chain `B`↔`A` relative position encodings
remain unchanged across all modes.

On public IntelliFold-v2 weights with full MSA/templates (5 seeds × 5 samples =
25 candidates), enabling cyclic RPE and polymer–polymer bond handling on
**PDB 9CDU** (`A`/`B` interface) raises `DockQ@1` from **0.257 → 0.872**
(25-sample mean **0.233 → 0.889**, best-of-25 **0.443 → 0.912**).

## Process Isolation Note

Because cyclic RPE intervals are applied during JAX model tracing and
bonded-residue atomization selections are bound to a single input JSON, runs
that pass `--cyclic`, `--cyclic-config`, or `--atomize-bonded-residues` require
**one input JSON file per process** (directory inputs, `--gpus` queue mode, and
AF3 input-override flags are rejected only when these flags are active). Launch
separate processes with separate `--output-dir` directories when running
multiple cyclic targets.
