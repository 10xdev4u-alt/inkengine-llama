# M54 Real-Weight Cross-Pass Message Query Export Bit-Exact Gate

Offline, fail-closed bit-exact gate for the `LOOP_MSG_QUERY` export of the real
3-pass looped graph. It closes the next bounded, weight-bearing slice of
section-3 item (b) of `loopkit/docs/INKLING_INTEGRATION.md` after M49/M50/M51/M52
and M53: the converter's cross-pass message query export for loop core layers
6 through 17. Full section-3 item (b) remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: two bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is rows 0:2 (2 rows x 2304 F32 values = 18432 bytes each) of
  `model.llm.middle_cycle_cross_pass_queries` (q) and
  `model.llm.middle_cycle_cross_pass_kv_queries` (kv). The checker decodes only
  the embedded base64; it makes no network calls and opens no cached checkpoint
  or probe file.
- The converter's whole-tensor shape validator requires q and kv with shape
  [24, 2304]. Only rows 0:2 come from the real checkpoint; rows 2:24 are ZERO
  PADDING, are not claimed as real weights, and are not verified. They exist
  only so the real validator accepts the tensor and the real export path runs.
- The gate verifies only the i=0 export (block 6) against real bytes. It also
  checks all 12 emitted names, shapes and dtypes for the real topology
  (blocks 6 through 17), and that the live shape validator rejects a mismatched
  tensor. No claim is made that blocks 7 through 17 were checked against real
  weights.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed. No tensor parity, logits parity, model output
  parity, engine run, graph execution, timing, or speedup is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors. The header JSON
  has 1245 keys, one of which is `__metadata__`, so the JSON key count is 1245
  but the actual tensor count is 1244.

| Tensor | Dtype / shape | Header data_offsets | Absolute start | Slice bytes | Slice sha256 |
| --- | --- | --- | --- | --- | --- |
| `model.llm.middle_cycle_cross_pass_queries` | F32 [24, 2304] | [770208, 991392] | 918624 | 18432 | `da3070b3c2795d39aaa57ae07f6b306663b3696c3176ce8729c6d334c90f41e8` |
| `model.llm.middle_cycle_cross_pass_kv_queries` | F32 [24, 2304] | [549024, 770208] | 697440 | 18432 | `64d72809775a32e8daa72a4f8aa2a4ad4d1dcfb2cea07c998ad359f01462213b` |

Absolute byte ranges are `bytes=918624-937055` and `bytes=697440-715871`. Both
blobs are embedded as base64 in `CROSS_PASS_QUERY.json`. The independent stack
`torch.stack([q[0], kv[0], kv[1], q[1]])`, also computed with `numpy.stack` from
the embedded bytes, gives shape [4, 2304], 36864 F32 bytes, 9216 finite values,
sha256
`8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda`.

## What is checked

The checker loads the real `conversion/inkling2.py` as a package module and
builds a minimal live instance with `object.__new__(Inkling2LoopModel)`. It sets
`_fp8_e4m3_preserved = set()`, `_fp8_as_q8 = False`, `_fp8_dequantized = set()`,
`_packed_experts = {}`, `fuse_gate_up_exps = False`, `fuse_qkv = False`,
`_queries = {}`, the real loop dict
`{core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: False}`
and a `TensorNameMap` for `INKLING2_LOOP` with 24 blocks. No model is loaded and
no checkpoint file is read. It then calls the real paths:

- `filter_tensors` gives `model.middle_cycle_cross_pass_queries` and
  `model.middle_cycle_cross_pass_kv_queries`; both are keys of the class
  `_query_kinds` with values `q` and `kv`.
- Both `modify_tensors` generators are consumed in order, q then kv. The q
  generator emits nothing; the kv generator emits 12 tensors named
  `blk.6.loop_msg_query.weight` through `blk.17.loop_msg_query.weight`, each
  shape [4, 2304], dtype F32.
- `format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, 6, ".weight")` gives
  `blk.6.loop_msg_query.weight`.
- `tensor_force_quant(filtered_q, qname, 6, 2)` returns
  `gguf.GGMLQuantizationType.F32`, integer value 0, where `filtered_q` is
  `model.middle_cycle_cross_pass_queries` and `qname` is
  `blk.6.loop_msg_query.weight`.
- A separate live instance with mismatched q/kv shape is fed through the same
  two generators and the real validator must raise `ValueError`.

Live source is pinned by sha256 plus seven anchored needles, all in
`conversion/inkling2.py`: the `model.llm.` prefix normalization, both
cross-pass query entries in `_query_kinds`, the loop query F32 suffix rule, the
`torch.stack([q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]])` construction, the
`format_tensor_name(LOOP_MSG_QUERY, start + i, ".weight")` yield, and the whole
tensor shape validator. Dependency pins cover four files:
`conversion/base.py`, `gguf-py/gguf/constants.py`,
`gguf-py/gguf/tensor_mapping.py`, and `gguf-py/gguf/lazy.py`;
`conversion/inkling2.py` is pinned under `converter` and is checked live
alongside them.

Independent references are computed from the embedded real bytes only:

- `numpy.stack([q[0], kv[0], kv[1], q[1]])` with dtype `<f4`, no torch and no
  gguf imports.
- `torch.stack([q[0], kv[0], kv[1], q[1]])` with torch F32 tensors.
- The live block-6 export bytes are compared byte-for-byte with both references.
  All three 36864-byte streams have sha256 `8661d1d5...` and 0 differing bytes;
  all 9216 values are finite.

That byte equality, together with the live converter name, shape and quant
paths, is the correctness evidence here. The zero padding is checked to be
zero, and the real rows are checked to be nonzero, so padding cannot silently
replace real data.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It verifies exact contract and summary key sets, its own pinned
sha256, embedded blob digests and lengths, header and provenance facts, slice
identity and byte ranges, live source pins and all seven anchored needles, live
query kinds, loop config, names, shapes, quant rule and shape validator, all
byte-exactness and finiteness checks, scope flags, static no-network and
no-probe-read self-checks, and the sha256 of the committed canonical summary.
The expected summary digest is pinned as a literal in the checker and the
tests, not in the contract. The checker self-hash is pinned in the contract and
in a test literal, because the checker cannot contain its own hash.

If every write primitive in the audit directory fails, the startup sentinel
cannot be placed and a stale PASS summary may remain readable on disk; the
checker still exits nonzero and the in-memory verdict is `NO_GO`, so only the
exit status is authoritative in that case. The same caveat applies to `--out`
runs: the sentinel and the final verdict go only to the requested output path.
The committed canonical summary is required by default; `--bootstrap` is an
explicit opt-in for first-time generation. A bootstrap run with a non-canonical
`--out` writes an explicitly labeled `BOOTSTRAP PASS (uncommitted)` summary
whose `summary_path` is the real output path; exit 0 there is generation-only
and verifies no committed digest. `--bootstrap` cannot bypass a committed
summary whose digest is wrong. To regenerate the committed bytes, delete the
canonical summary and run `--bootstrap` with no `--out`, then confirm a default
run passes.

The canonical summary is both the authenticity pin and the sentinel target. If
the checker is killed between the sentinel write and the final atomic write,
the canonical file holds `NO_GO`; recovery is the deletion plus canonical
`--bootstrap` regeneration described above. Fail-closed, never silently
repaired.

Negative controls live in isolated temp trees only. They cover tampered slice
bytes and digests, wrong export names and source tensors, missing needles,
drifted hash pins, tampered dependencies, stale PASS overwrite, sentinel
ordering, bootstrap scope, wrong, missing, speed-claim and blocker summaries,
malformed and extra-key contracts, numpy/torch/live export failures, live code
and shape-validator failures, all-writes-fail and final-write-fail paths, a
bypass attempt, and atomic write failure. The one real-tree test saves and
restores the canonical summary bytes exactly; the canonical file is never left
as `NO_GO` or a sentinel.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_cross_pass_query.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_cross_pass_query.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_cross_pass_query.py --root . --bootstrap --out /tmp/m54-bootstrap/summary.json
cp /tmp/m54-bootstrap/summary.json tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json
```

The generated summary is `tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json`. Reruns
are byte-identical. It records `verdict = PASS`, 35 of 35 checks passed, 12
emitted tensors, `differing_bytes` of 0 for all three byte-stream comparisons,
9216 finite values, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
