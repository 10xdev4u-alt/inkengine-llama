# M58 All-Block Real-Weight Cross-Pass Message Query Export Bit-Exact Gate

Offline, fail-closed bit-exact gate for all 12 `LOOP_MSG_QUERY` exports of the
real 3-pass looped graph (blocks 6 through 17). It closes the explicit residual
of M54: M54 verified only the i=0 block 6 export against real bytes and checked
blocks 7 through 17 for names, shapes and dtype only. M58 verifies every one of
the 12 exports against real HF checkpoint bytes. Full section-3 item (b) of
`loopkit/docs/INKLING_INTEGRATION.md` remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true` and `no_weights = false`: two full banks were
  fetched once out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is rows 0:24 of `model.llm.middle_cycle_cross_pass_queries` (q) and
  `model.llm.middle_cycle_cross_pass_kv_queries` (kv): 24 x 2304 F32 values,
  221184 bytes per bank. Unlike M54 there is NO zero padding. Every row used by
  the converter is a real checkpoint row. The checker decodes only embedded
  base64; it makes no network calls and opens no cached checkpoint or probe file.
- All 12 emitted tensors are checked byte-for-byte against two independent
  references, their individual sha256 digests are pinned, and all 110592 values
  are checked finite.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed. No tensor parity, logits parity, model output
  parity, engine run, graph execution, timing, or speedup is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`. This milestone makes NO SPEED CLAIM. The CycleAudit
  requirement `claim<=ci_low repeats>=20 loops=3` remains mandatory for any
  future number.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors. The header JSON
  has 1245 keys, one of which is `__metadata__`, so the JSON key count is 1245
  but the actual tensor count is 1244.

| Tensor | Dtype / shape | Header data_offsets | Absolute start | Bank bytes | Bank sha256 |
| --- | --- | --- | --- | --- | --- |
| `model.llm.middle_cycle_cross_pass_queries` | F32 [24, 2304] | [770208, 991392] | 918624 | 221184 | `4eb20daee3ddc16eda2d22bc3f6230a69d740c63438b389b6f7e3dc1a15e1b3e` |
| `model.llm.middle_cycle_cross_pass_kv_queries` | F32 [24, 2304] | [549024, 770208] | 697440 | 221184 | `b47a4cb44926ab091354e42edd3262b8935eb8acaedf303fd2e22cace87b07cc` |

Absolute byte ranges are `bytes=918624-1139807` (q) and `bytes=697440-918623`
(kv). Both full banks are embedded as base64 in `CROSS_PASS_QUERY_ALL.json`.
For each i = 0..11, the independent stack
`torch.stack([q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]])`, also computed with
`numpy.stack` from the embedded bytes, gives shape [4, 2304], 36864 F32 bytes,
9216 finite values, and its own pinned sha256:

| Block | sha256 of the 36864-byte export |
| --- | --- |
| 6 | `8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda` |
| 7 | `db6f9196148d82cfb90367accb689b7da284b593bd3650126ddbfc662f113381` |
| 8 | `da1cc7a952fc274663d76da5f7b1e657e5a7b830acdcad74c7db465a165e7c28` |
| 9 | `47274342b688626fdd933514c7484c8d67083cd2591596e37d23bb7a522d306c` |
| 10 | `82e22019e5e7de66601a5f4b027e5bec09299c4f62a0df9216541f491cc46fe1` |
| 11 | `cfd0c639805644755ad7ab03c7aa9500f9a66d14a46b92c95c20fc5ba6d671cc` |
| 12 | `d2a4f1e0a2147486e0e75eed297a1eb5bcec4f941a8cffccb0180f4b4391211e` |
| 13 | `c21579b835ff6f44d7abce1dd1d39222fb43fa45088efca524b571e44658291e` |
| 14 | `2741929dd8a77131ecf0853f5305da87250130a74260d75caa1ed7d7ca433b64` |
| 15 | `a7b5b35c9404bf94e22f4329885e50c1380d68ebb6a6a926bfae61b64ba89463` |
| 16 | `71724fdf52427cb58d15c1c474e16e12e99190c710a9c3e3dbd1316112a275b5` |
| 17 | `a96e3151364d026ea524e5ccc7c8710b34ccde428628576d41b44cf95cbd4cb2` |

The concatenated 12-block output is 442368 bytes, 110592 finite F32 values,
sha256 `583b63f469b4174ffc14e7daaef0c6bc21e29b7e2e36d5847a6878b411cbfe47`.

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

Live source is pinned by sha256 plus eight anchored needles, all in
`conversion/inkling2.py`: the `model.llm.` prefix normalization, both
cross-pass query entries in `_query_kinds`, the loop query F32 suffix rule, the
`torch.stack([q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]])` construction, the
`format_tensor_name(LOOP_MSG_QUERY, start + i, ".weight")` yield, the whole
tensor shape validator, and the `for i in range(q.shape[0] // 2)` loop over
core layers. Dependency pins cover four files: `conversion/base.py`,
`gguf-py/gguf/constants.py`, `gguf-py/gguf/tensor_mapping.py`, and
`gguf-py/gguf/lazy.py`; `conversion/inkling2.py` is pinned under `converter`
and is checked live alongside them.

For every block i = 0..11 the checker computes independent numpy and torch
stacks from the embedded real banks, compares each 36864-byte stream to the live
export byte-for-byte (0 differing bytes), checks the per-block sha256 against
the frozen digest, and checks that all 9216 values are finite. It also checks
the concatenated 442368-byte stream sha256. Those byte equalities, together
with the live converter name, shape and quant paths, are the correctness
evidence.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It verifies exact contract and summary key sets, its own pinned
sha256, embedded bank digests and lengths, header and provenance facts, slice
identity and byte ranges, live source pins and all eight anchored needles, live
query kinds, loop config, names, shapes, quant rule and shape validator, all
per-block byte-exactness, digest and finiteness checks, the combined digest,
scope flags, static no-network and no-probe-read self-checks, and the sha256 of
the committed canonical summary. The expected summary digest is pinned as a
literal in the checker and the tests, not in the contract. The checker self-hash
is pinned in the contract and in a test literal, because the checker cannot
contain its own hash.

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
summary whose digest is wrong. Noncanonical runs are honestly labeled and are
not authoritative; only the canonical default run is the gate. To regenerate
the committed bytes, delete the canonical summary and run `--bootstrap` with no
`--out`, then confirm a default run passes.

The canonical summary is both the authenticity pin and the sentinel target. If
the checker is killed between the sentinel write and the final atomic write,
the canonical file holds `NO_GO`; recovery is the deletion plus canonical
`--bootstrap` regeneration described above. Fail-closed, never silently
repaired. The summary contains no timing, no raw pointer or address, and no
speed number.

Negative controls live in isolated temp trees only. They cover tampered bank
bytes and digests, wrong bank length, shape and offsets, wrong source and
filtered names, wrong export names, counts, stack order, quant and format keys,
swapped q/kv order, each removable needle, drifted hash pins, tampered
dependencies, wrong per-block and combined digests, stale PASS overwrite,
sentinel ordering, bootstrap scope, wrong, missing, extra, speed-claim and
blocker summaries, malformed and extra-key contracts, numpy/torch/live export
failures, live code and shape-validator failures, all-writes-fail and
final-write-fail paths, a bypass attempt, and atomic write failure. The two
real-tree tests save and restore the canonical summary bytes exactly; the
canonical file is never left as `NO_GO` or a sentinel.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_cross_pass_query_all.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_cross_pass_query_all.py
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_cross_pass_query_all.py --root . --bootstrap --out /tmp/m58-bootstrap/summary.json
cp /tmp/m58-bootstrap/summary.json tools/audit/M58_CROSS_PASS_QUERY_ALL_SUMMARY.json
```

The generated summary is `tools/audit/M58_CROSS_PASS_QUERY_ALL_SUMMARY.json`.
Reruns are byte-identical. It records `verdict = PASS`, 48 of 48 checks passed,
12 emitted tensors, `differing_bytes` of 0 for all three aggregate byte-stream
comparisons and for all 12 per-block comparisons, 110592 finite values,
`no_weights = false`, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.

## M54 to M58 closure

M54's residual was explicit: only block 6 was compared with real bytes, while
blocks 7 through 17 were checked for names, shapes and dtype only. M58 embeds
the full q and kv banks, adds eight converter needles including the core-layer
loop, pins 12 per-block digests and the combined digest, and verifies all 12
exports byte-for-byte. That residual is closed. The wider section-3 item (b)
goal remains `NO_GO_BLOCKED`.
