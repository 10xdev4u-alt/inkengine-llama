# M52 Real-Weight Expert w2 (Down-Projection) Dequant Gate

Offline, fail-closed bit-exactness gate for the fork converter's expert w2
dequant math, using two bounded real weight slices from the HF checkpoint. M49
covered NVFP4 w13 and M51 covered MXFP8 w13; this gate covers the w2
(down-projection) path on both native precisions.

## Honest pre-pin correction

The first probe used the raw safetensors `data_offsets` values as if they were
absolute file offsets. Because `data_offsets` are relative to `data_base =
148416`, that first probe captured bytes 148416 too early: the tail of w13, not
real w2 weights. This was detected before any pin was frozen. The offsets were
corrected by adding `data_base 148416`, the six slices were re-fetched from the
corrected absolute ranges, and the corrected bytes were re-verified byte-for-byte
against the real converter and both independent references. No bytes, digests,
or values from the first probe are used by this gate, and none are claimed to be
real w2 weights.

## Scope, stated plainly

- `real_weight_slice = true`: two corrected bounded slices were fetched out of
  band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is **8 contiguous rows x 1152 output values (36864 output bytes)**
  for each of two slices, selected by `w2_weight` rows `slice(0, 8, 1)`:
  - NVFP4 w2: expert 0 of layer 0, E2M1 packed weight with E4M3 block scale and
    an F32 amax / outer-scale-denominator pair.
  - MXFP8 w2: expert 0 of layer 20, E4M3 weight with UE8M0 block scale,
    `amax=None`, `denominator=None`.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only a dequant-math
  sub-check; no independent ModelOpt reference exists for these slices.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` is mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1245 tensors in the header.

Six corrected header entries and their embedded slices. The contract stores the
header-relative `data_offset` and derives the true absolute file offset as
`data_base_offset + data_offset`, matching the M49/M51 convention:

| Item | Shape / dtype | Header data_offsets | data_offset | Absolute slice offset | Slice bytes | Slice sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| layer 0 `w2_weight` | [128, 2304, 576] U8 | [9546048672, 9715917984] | 9546048672 | 9546197088 | 4608 | `f97516aba06e7d9528e25395b3eade0ea451106d4dae0920ba45a20c37f49a9d` |
| layer 0 `w2_weight_scale` | [128, 2304, 72] F8_E4M3 | [3897894048, 3919127712] | 3897894048 | 3898042464 | 576 | `a41c95429167a9b2c061ce9c0c3c70021bed585a8ff152d28a6b8dd38c4bc588` |
| layer 0 `w2_weight_amax` | [128] F32 | [516612, 517124] | 516612 | 665028 | 4 | `5982aa60db55b4d189a62ddc3fd6e64abff8744084a53d092ccc1e2c194270b9` |
| layer 0 `w2_weight_outer_scale_denominator` | [1] F32 | [517124, 517128] | 517124 | 665540 | 4 | `0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa` |
| layer 20 `w2_weight` | [128, 2304, 1152] F8_E4M3 | [5363016864, 5702755488] | 5363016864 | 5363165280 | 9216 | `561ceb522547fce4f353fe37c37090138398db9c4ebbb8ee2fe54b19efc6c5d3` |
| layer 20 `w2_weight_scale` | [128, 2304, 36] U8 | [15852446880, 15863063712] | 15852446880 | 15852595296 | 288 | `a13a526447a37504effc53ee15f397354607663bec2bb9f6cf0d0655f21dcf38` |

The corrected NVFP4 amax is 0.2416560798883438 and the denominator is
2688.0. The corrected MXFP8 scale bytes have min 114, max 116, and no UE8M0
NaN byte 255. All six corrected blobs are embedded as base64 in
`EXPERT_W2_DEQUANT.json`. The checker decodes only those embedded bytes: it
makes no network calls and opens no cached checkpoint or probe file.

## What is checked

The checker loads the real `conversion/inkling2.py` as a package module and
calls `_dequant_expert_chunk` twice with eager fake tensors:

- NVFP4 w2: uint8 weight shaped `(1, 8, 576)` (rows 0:8:1 of a zero buffer),
  F8_E4M3 scale shaped `(1, 8, 72)`, F32 amax and denominator each shaped `(1)`,
  `name="w2_weight"`, `expert=0`, `rows=slice(0, 8, 1)`.
- MXFP8 w2: weight viewed as `torch.float8_e4m3fn` shaped `(1, 8, 1152)`, U8
  scale shaped `(1, 8, 36)`, `amax=None`, `denominator=None`,
  `name="w2_weight"`, `expert=0`, `rows=slice(0, 8, 1)`.

Live converter source is pinned by sha256
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7` plus
anchored needles from both branches of the real dequant body: the `amax is not
None` branch (E2M1 nibble decode, E4M3 block scale, 16-element block multiply,
`amax / denominator`) and the UE8M0 else branch (byte-255 rejection, E4M3 weight
decode, `2^(b-127)` block scale, 32-element block multiply), plus the final
finite check.

Independent references are built in the checker with no converter table import:

- NVFP4: an E4M3 byte table derived from sign/exponent/mantissa bits, E2M1
  nibble levels, a 16-element block multiply, then multiplication by
  `float32(amax) / float32(denominator)`.
- MXFP8: the same E4M3 table, `values = table[packed]`, a 32-element block
  reshape multiplied by `2^(scale_byte-127)` via `np.ldexp`, byte 255 rejected.

Each converter path and its matching corrected reference produce shape `(8,
1152)` float32, 9216 finite values, and identical bytes:

- NVFP4 w2: sha256
  `ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c`, 0
  differing bytes out of 36864.
- MXFP8 w2: sha256
  `a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32`, 0
  differing bytes out of 36864.

That byte equality against rules stated from the format definitions is the
correctness evidence here.

Source pins are live hashes: `conversion/inkling2.py`
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`,
`conversion/base.py`
`614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef`, and
`gguf-py/gguf/lazy.py`
`dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1`.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It verifies exact contract and summary key sets, its own pinned
sha256, embedded blob digests and lengths, header provenance, per-slice tensor
metadata, data offsets and byte ranges, per-slice identity, live source pins and
anchored needles of both dequant branches, all computation checks, scope flags,
static no-network and no-probe-read self-checks, and the sha256 of the committed
canonical summary. The expected summary digest is pinned as a literal in the
checker and in the tests, not in the contract. If every write primitive in the
audit directory fails (temp file creation, unlink and direct write), the startup
sentinel cannot be placed and a stale PASS summary may remain readable on disk;
in that case the checker still exits nonzero and the in-memory verdict is NO_GO,
so only the exit status (and not a pre-existing summary file) is authoritative.
The same scope limit applies to `--out`: the sentinel and final verdict are
written to the explicitly requested output path, not to the canonical summary,
so a failed run with `--out` can leave the canonical PASS file untouched. For
`--out` runs too, only the exit status and the written output are authoritative.

The committed canonical summary is required by default: if it is absent or does
not match the pin, `committed_summary_authentic` fails and the verdict is NO_GO.
Only the explicit `--bootstrap` opt-in permits first-time generation into
`--out`; the bootstrap output reports the canonical `summary_path` and its bytes
are identical to the canonical file, which is created by copying that output.
Default runs never need or use the flag.

Negative controls live in isolated temp trees only. They cover tampered weight
bytes and digests for both slices, seeded scale NaN bytes, wrong
shape/offset/tensor identity, changed layer/expert/name/amax flag, missing or
drifted converter needles and hash, tampered or missing dependency files,
tampered or missing committed summary, seeded stale PASS overwrite, bootstrap
bypass of a tampered summary, all-writes-fail and final-write-fail paths,
sentinel ordering, malformed and extra-key contracts, converter-table and
reference-table independence, non-finite output, and atomic write failure. The
one real-tree test restores the summary bytes it writes.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_expert_w2_dequant.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_expert_w2_dequant.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_expert_w2_dequant.py --root . --bootstrap --out /tmp/m52-bootstrap2/summary.json
cp /tmp/m52-bootstrap2/summary.json tools/audit/M52_EXPERT_W2_DEQUANT_SUMMARY.json
```

The generated summary is `tools/audit/M52_EXPERT_W2_DEQUANT_SUMMARY.json`.
Reruns are byte-identical. It records `verdict = PASS`, 32 of 32 checks passed,
`differing_bytes = 0`, per-slice output digests and finite-value counts of 9216
each, the pre-pin correction note, `speed_claim = null`, `full_checkpoint =
false`, `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
and `item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits
parity, or speedup is implied.
