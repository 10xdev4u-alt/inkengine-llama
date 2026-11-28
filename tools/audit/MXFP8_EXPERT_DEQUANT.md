# M51 Real-Weight MXFP8 Expert Dequant Gate

Offline, fail-closed bit-exactness gate for the fork converter's MXFP8
(E4M3 weight / UE8M0 scale) expert dequant math, using one bounded real weight
slice from the HF checkpoint.

## Scope, stated plainly

- `real_weight_slice = true`: one bounded slice was fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is **8 contiguous rows x 2304 values** from expert 0 of layer 20
  only, selected by `w13_weight` rows `slice(0, 8, 1)`. That is 18432 float32
  values and 73728 output bytes.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only a dequant-math
  sub-check.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` is mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1245 tensors in the header.

The two header entries and embedded slices:

| Item | Shape / dtype | Header data_offsets | Absolute slice offset | Slice bytes | Slice sha256 |
| --- | --- | --- | --- | --- | --- |
| `model.llm.layers.20.mlp.experts.w13_weight` | [128, 2304, 2304] F8_E4M3 | [4683539616, 5363016864] | 4683688032 | 18432 | `65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf` |
| `model.llm.layers.20.mlp.experts.w13_weight_scale` | [128, 2304, 72] U8 | [15831213216, 15852446880] | 15831361632 | 576 | `337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba` |

Each absolute offset is `data_base_offset + header data_offsets[0]`. The slice
blobs are embedded as base64 in `MXFP8_EXPERT_DEQUANT.json`. The scale bytes
have min 113, max 115, and no UE8M0 NaN byte 255. The checker decodes only the
embedded bytes: it makes no network calls and opens no cached checkpoint or
probe file.

## What is checked

The checker loads the real `conversion/inkling2.py` as a package module and
calls `_dequant_expert_chunk` with eager fake tensors: weight bytes reshaped
`(8, 2304)`, viewed as `torch.float8_e4m3fn` and shaped `(1, 8, 2304)` so the
converter's `.view(torch.uint8)` sees the exact real bytes; scales shaped
`(1, 8, 72)`; `amax=None`, `denominator=None`, `name="w13_weight"`, `expert=0`,
`rows=slice(0, 8, 1)`. Live converter source is pinned by sha256
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7` plus
anchored MXFP8 else-branch needles, including the rejection of scale byte 255.

An independent reference is built in the checker: an E4M3 byte table derived
from sign/exponent/mantissa bits (no converter table import), `values =
table[packed]`, a 32-element block reshape multiplied by
`2^(scale_byte-127)` via `np.ldexp`, with byte 255 rejected. Both paths produce
shape `(8, 2304)` float32, 18432 finite values, sha256
`5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4`, with
0 differing bytes out of 73728. That byte equality against a rule stated from
the format definition is the correctness evidence here.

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
sha256, embedded blob digests and lengths, header provenance, tensor metadata,
absolute offsets and byte ranges, slice identity, live source pins and needles,
all computation checks, scope flags, static no-network and no-probe-read
self-checks, and the sha256 of the committed canonical summary. The expected
summary digest is pinned as a literal in the checker and in the tests, not in
the contract. If every write primitive in the audit directory fails (temp
file creation, unlink and direct write), the startup sentinel cannot be placed
and a stale PASS summary may remain readable on disk; in that case the checker
still exits nonzero and the in-memory verdict is NO_GO, so only the exit status
(and not a pre-existing summary file) is authoritative.

The committed canonical summary is required by default: if it is absent or
does not match the pin, `committed_summary_authentic` fails and the verdict is
NO_GO. Only the explicit `--bootstrap` opt-in permits first-time generation
into `--out`; the bootstrap output reports the canonical `summary_path` and its
bytes are identical to the canonical file, which is created by copying that
output. Default runs never need or use the flag.

Negative controls live in isolated temp trees only. They cover tampered weight
bytes and digests, a seeded scale byte 255, wrong shape/offset/tensor identity,
non-null amax, missing or drifted converter needles and hash, tampered or
missing dependency files, tampered or missing committed summary, seeded stale
PASS overwrite, bootstrap bypass of a tampered summary, all-writes-fail and
final-write-fail paths, sentinel ordering, malformed and extra-key contracts,
converter-table and reference-table independence, non-finite output, and atomic
write failure. The one real-tree test restores the summary bytes it writes.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_mxfp8_expert_dequant.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_mxfp8_expert_dequant.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_mxfp8_expert_dequant.py --root . --bootstrap --out /tmp/m51-summary.json
cp /tmp/m51-summary.json tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json
```

The generated summary is `tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json`.
Reruns are byte-identical. It records `verdict = PASS`, 28 of 28 checks passed,
`differing_bytes = 0`, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
