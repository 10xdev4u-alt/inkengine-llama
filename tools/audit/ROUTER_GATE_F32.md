# M53 Real-Weight MoE Router Gate Bit-Exact Gate

Offline, fail-closed precision and name-routing gate for the layer-0 MoE router
tensors of the fork converter, using two bounded real slices from the HF
checkpoint. This closes the next bounded, weight-bearing slice of section-3 item
(b) of `loopkit/docs/INKLING_INTEGRATION.md` after M49/M50/M51/M52: the router
`gate.weight` (BF16 to F32) and `gate.bias` (F32 to
`e_score_correction_bias` to `exp_probs_b.bias`), which are directly relevant to
union-resident MoE routing. Full section-3 item (b) remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: two bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is 8 contiguous rows x 2304 BF16 values of layer-0 `gate.weight`
  (36864 raw bytes, 73728 F32 bytes, 18432 values) and all 128 F32 values of
  layer-0 `gate.bias` (512 bytes). The checker decodes only the embedded base64;
  it makes no network calls and opens no cached checkpoint or probe file.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- No tensor parity, logits parity, model output parity, routing-output parity,
  engine run, graph execution, timing, or speedup is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only the bounded router
  storage-precision and name-routing sub-check.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors in the header.

| Tensor | Dtype / shape | Header data_offsets | Absolute start | Slice bytes | Slice sha256 |
| --- | --- | --- | --- | --- | --- |
| `model.llm.layers.0.mlp.gate.weight` | BF16 [128, 2304] | [981178272, 981768096] | 981326688 | 36864 | `322f95a13ba9e3eb1ebd5583879df4ab016d661bf74e7d87e90992287b346474` |
| `model.llm.layers.0.mlp.gate.bias` | F32 [128] | [517128, 517640] | 665544 | 512 | `e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814` |

Absolute byte ranges are `bytes=981326688-981363551` and
`bytes=665544-666055`. Both blobs are embedded as base64 in
`ROUTER_GATE_F32.json`.

## What is checked

The checker loads the real `conversion/inkling2.py` as a package module and
builds a minimal live instance with `object.__new__(Inkling2LoopModel)`. It sets
`_fp8_e4m3_preserved = set()`, `_fp8_as_q8 = False`, `_fp8_dequantized = set()`,
`_packed_experts = {}`, `fuse_gate_up_exps = False`, `fuse_qkv = False`, and a
`TensorNameMap` for `INKLING2_LOOP` with 24 blocks. No model is loaded and no
checkpoint file is read. It then calls the real paths:

- `filter_tensors` gives `model.layers.0.mlp.gate.weight` and
  `model.layers.0.mlp.gate.e_score_correction_bias`.
- For `gate.weight`, `TensorNameMap.get_name` is `None`, and the base
  `map_tensor_name` gives `blk.0.ffn_gate_inp.weight`.
- For `gate.bias`, `TensorNameMap.get_name` gives `blk.0.exp_probs_b`, and the
  converter `modify_tensors` appends `.bias` to give `blk.0.exp_probs_b.bias`.
- `_tensor_requires_f32` returns `True` for both: via `FFN_GATE_INP` for
  `gate.weight` (n_dims 2) and via `n_dims <= 1` for `gate.bias` (n_dims 1).

Live source is pinned by sha256 plus five anchored needles: three in
`conversion/inkling2.py` (the `model.llm.` prefix normalization, the
`mlp.gate.bias` to `e_score_correction_bias` rewrite, and the `.bias` suffix
rule) and two in `conversion/base.py` (the `FFN_GATE_INP` F32 list entry and the
`n_dims <= 1` F32 condition). Dependency pins cover four files:
`conversion/base.py`, `gguf-py/gguf/constants.py`,
`gguf-py/gguf/tensor_mapping.py`, and `gguf-py/gguf/lazy.py`;
`conversion/inkling2.py` is pinned under `converter` and is checked live
alongside them.

Independent references are computed in the checker:

- `gate.weight`: torch `bfloat16.float()` and a pure-python decoder that shifts
  each 16-bit BF16 code left by 16 into the IEEE754 F32 bit pattern. Both give
  73728 bytes, 18432 finite values, sha256
  `a033519a5c9d5f9076dd717ba8c70225979ffbd92e930f27ea6438c10401a3fc`, with 0
  differing bytes out of 73728.
- `gate.bias`: the F32 bytes are unchanged (identity), 512 bytes, 128 finite
  values, sha256
  `e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814`, with 0
  differing bytes out of 512.
- The BF16 cast-back roundtrip is an internal regression invariant only, not an
  independent correctness proof.

That byte equality against a rule stated from the format definition, together
with the live converter name and F32 paths, is the correctness evidence here.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It verifies exact contract and summary key sets, its own pinned
sha256, embedded blob digests and lengths, header and provenance facts, slice
identity and byte ranges, live source pins and all five anchored needles, live
mapped names and F32 requirements, all computation checks, scope flags, static
no-network and no-probe-read self-checks, and the sha256 of the committed
canonical summary. The expected summary digest is pinned as a literal in the
checker and the tests, not in the contract.

If every write primitive in the audit directory fails, the startup sentinel
cannot be placed and a stale PASS summary may remain readable on disk; the
checker still exits nonzero and the in-memory verdict is `NO_GO`, so only the
exit status is authoritative in that case. The same caveat applies to `--out`
runs: the sentinel and the final verdict go only to the requested output path.
The committed canonical summary is required by default; `--bootstrap` is an
explicit opt-in for first-time generation, and the canonical bytes are then
required on every later run. A bootstrap run with a non-canonical `--out` writes
an explicitly labeled `BOOTSTRAP PASS (uncommitted)` summary whose `summary_path`
is the real output path; exit 0 there is generation-only and verifies no
committed digest. To regenerate the committed bytes, delete the canonical
summary and run `--bootstrap` with no `--out`, then confirm a default run passes.

The canonical summary is both the authenticity pin and the sentinel target. If
the checker is killed between the sentinel write and the final atomic write,
the canonical file holds `NO_GO`; recovery is the deletion plus canonical
`--bootstrap` regeneration described above. Fail-closed, never silently
repaired.

Negative controls live in isolated temp trees only. They cover tampered slice
bytes and digests, wrong mapped names and source tensors, missing needles,
drifted hash pins, tampered dependencies, stale PASS overwrite, sentinel
ordering, bootstrap scope, malformed and extra-key contracts, bit-exact and
identity failures, mapping and F32-requirement failures, all-writes-fail and
final-write-fail paths, and atomic write failure. The one real-tree test saves
and restores the canonical summary bytes exactly; the canonical file is never
left as `NO_GO` or a sentinel.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_router_gate_f32.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_router_gate_f32.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_router_gate_f32.py --root . --bootstrap --out /tmp/m53-bootstrap/summary.json
cp /tmp/m53-bootstrap/summary.json tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json
```

The generated summary is `tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json`. Reruns
are byte-identical. It records `verdict = PASS`, 33 of 33 checks passed,
`differing_bytes` of 0 for both slices, 18432 and 128 finite values,
`speed_claim = null`, `full_checkpoint = false`, `no_engine_run = true`,
`no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
