# M61 Real-Weight MoE Router Gate Bit-Exact Gate (All Core Layers)

Offline, fail-closed precision, name-routing and F32-emission gate for the MoE
router gate tensors of the fork converter, generalized from M53's layer 0 to all
12 core loop layers 6..17. It uses 24 bounded real slices from the HF
checkpoint, fetched once out of band. This closes the next bounded,
weight-bearing slice of section-3 item (b) of
`loopkit/docs/INKLING_INTEGRATION.md`: `gate.weight` (BF16 to F32) and
`gate.bias` (F32 to `e_score_correction_bias` to `exp_probs_b.bias`) on every
core layer that is wired into the 3-pass looped graph. Full section-3 item (b)
remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: 24 bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is the leading 512 BF16 values (1024 raw bytes; 2048 F32 bytes) of
  each layer's `gate.weight` and all 128 F32 values (512 bytes) of each layer's
  `gate.bias`, for layers 6 through 17 inclusive. That is 6144 weight values and
  1536 bias values in total, not the full tensors. The weight slice is row 0,
  columns 0..511 of each `[128, 2304]` tensor.
- The checker decodes only the embedded base64; it makes no network calls and
  opens no cached checkpoint and no probe file. `m61_real_slices.json` is never
  read by the checker.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- No tensor parity, logits parity, model output parity, routing-output parity,
  engine run, graph execution, timing, or speedup is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only the bounded router
  storage-precision, name-routing and F32-emission sub-check for the 12 core
  layers.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.
- M53 verified the same router gate for layer 0 only. M61 generalizes that
  check to all 12 core loop layers; it does not supersede M53's layer-0 evidence
  and does not imply any loop-level runtime behavior.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors in the header.

Each of the 24 entries in `ROUTER_GATE_ALL.json` records the exact source
tensor, shape, dtype, header `data_offsets`, absolute start, slice length and
slice sha256. Absolute byte ranges are `data_base` plus the header
`data_offsets`; the checker recomputes and verifies every range. The per-layer
F32 sha256 values are frozen in the contract and recomputed independently by
the checker. Live F32 sha256 values, per layer, are not copied into the summary;
they are verified as a per-layer AND.

## What is checked

The checker reads the real `conversion/inkling2.py` source bytes, requires their
sha256 to equal the pinned value inside the loader, and executes the exact
verified bytes with `compile()`/`exec()` into a fresh module. It never calls the
stock source-path loader, so no `__pycache__` `.pyc` can be executed. Before
importing any dependency it validates all five pinned sources by sha256, and it
redirects `sys.pycache_prefix` to a fresh private temporary directory for the
import, restoring and deleting it afterward. `sys.dont_write_bytecode` is also
set during the import. This closes both stale-cache reads and forged-`.pyc`
poisoning for the transitive closure. The checker then builds a minimal live
instance with `object.__new__(Inkling2LoopModel)`, and sets
`_fp8_e4m3_preserved = set()`, `_fp8_as_q8 = False`, `_fp8_dequantized = set()`,
`_packed_experts = {}`, `fuse_gate_up_exps = False`, `fuse_qkv = False`, and a
`TensorNameMap` for `INKLING2_LOOP` with 24 blocks. No model is loaded and no
checkpoint file is read. For each layer 6..17 and both tensor kinds it calls the
real paths:

- `filter_tensors` gives `model.layers.N.mlp.gate.weight` and
  `model.layers.N.mlp.gate.e_score_correction_bias`.
- For `gate.weight`, `TensorNameMap.get_name` is `None`, and the base
  `map_tensor_name` gives `blk.N.ffn_gate_inp.weight`.
- For `gate.bias`, `TensorNameMap.get_name` gives `blk.N.exp_probs_b`, and the
  converter `modify_tensors` appends `.bias` to give
  `blk.N.exp_probs_b.bias`.
- `_tensor_requires_f32` is True for both kinds. The block id passed is the real
  layer index N, not 0: with `bid = 0` the `FFN_GATE_INP` match fails for core
  layers and the weight would be treated as quantizable. This is the key
  difference from M53, where the checked layer was 0.
- `tensor_force_quant` is proven only for `gate.weight` (n_dims 2): the checker
  puts that layer's source tensor in `_fp8_e4m3_preserved` and requires the
  result to be the real `GGMLQuantizationType.F32` enum member by identity. A
  boolean `False` or a plain integer is rejected, even though `False == F32`
  numerically. For `gate.bias` (n_dims 1) the live `tensor_force_quant` branch
  returns `False`, so it is not used as F32 evidence; bias F32 is proven by
  `_tensor_requires_f32` via `n_dims <= 1` and by the unchanged F32 bytes.

`modify_tensors` is called with a full deterministic `torch.arange` tensor:
a BF16 tensor of shape `[128, 2304]` for the weight (with the raw 1024-byte slice
written into the flat byte start and then cast to F32) and an F32 tensor of
shape `[128]` for the bias (with the raw 512-byte slice written into the flat
byte start). The emitted tensor must have the frozen mapping name, dtype
`torch.float32`, the expected shape and byte-exact leading bytes.

Live source is pinned by sha256 plus five anchored needles: three in
`conversion/inkling2.py` (the `model.llm.` prefix normalization, the
`mlp.gate.bias` to `e_score_correction_bias` rewrite, and the `.bias` suffix
rule) and two in `conversion/base.py` (the `FFN_GATE_INP` F32 list entry and the
`n_dims <= 1` F32 condition). Dependency pins cover `conversion/inkling2.py`,
`conversion/base.py`, `gguf-py/gguf/constants.py`,
`gguf-py/gguf/tensor_mapping.py`, and `gguf-py/gguf/lazy.py`.

Independent references are computed in the checker:

- For each layer, `gate.weight`: torch `bfloat16.float()` and a pure-python
  decoder that shifts each 16-bit BF16 code left by 16 into the IEEE754 F32 bit
  pattern. Both produce 2048 bytes and 512 finite values per layer with the
  same frozen sha256, and 0 differing bytes.
- For each layer, `gate.bias`: the F32 bytes are unchanged (identity), 512 bytes
  and 128 finite values per layer with the same frozen sha256, and 0 differing
  bytes.
- The BF16 cast-back roundtrip is an internal regression invariant only, not an
  independent correctness proof.
- Finite counts, differing-byte counts and roundtrip success are aggregated
  over all 12 layers with AND logic. There is no vacuous OR: any failing layer
  makes the run `NO_GO`. Counts are validated with strict `int` discipline so a
  boolean `False` cannot be accepted as zero.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It verifies exact contract and summary key sets, its own pinned
sha256, all 24 embedded blob digests and lengths, all 24 slice identities and
byte ranges, scope flags, live source pins and anchored needles, live mapped
names and F32 requirements, `modify_tensors` emission and byte exactness, every
F32 digest and identity, static no-network and no-probe-read self-checks, and
the sha256 of the committed canonical summary. The expected summary digest is
pinned as a literal in the checker and the tests, not in the contract.

If every write primitive in the audit directory fails, the startup sentinel
cannot be placed and a stale PASS summary may remain readable on disk; the
checker still exits nonzero and the in-memory verdict is `NO_GO`, so only the
exit status is authoritative in that case. The same caveat applies to `--out`
runs: the sentinel and the final verdict go only to the requested output path.
The committed canonical summary is required by default; `--bootstrap` is an
explicit opt-in for first-time generation. A bootstrap run with a non-canonical
`--out` writes an explicitly labeled `BOOTSTRAP PASS (uncommitted)` summary
whose `summary_path` is the real output path; exit 0 there is generation-only
and verifies no committed digest. To regenerate the committed bytes, delete the
canonical summary and run `--bootstrap` with no `--out`, then confirm a default
run passes.

The canonical summary is both the authenticity pin and the sentinel target. If
the checker is killed between the sentinel write and the final atomic write,
the canonical file holds `NO_GO`; recovery is the deletion plus canonical
`--bootstrap` regeneration described above. Fail-closed, never silently
repaired.

Negative controls live in isolated temp trees only. They cover a tampered
weight blob, a tampered bias digest, wrong mapped names and source tensors,
missing needles, drifted hash pins, tampered dependencies, stale PASS
overwrite, sentinel ordering, bootstrap scope, malformed and extra-key
contracts, bit-exact and identity failures, mapping, F32-requirement and
modify-tensor failures, all-writes-fail and final-write-fail paths, atomic
write failure, and forged matching-header `.pyc` files for both `inkling2` and
`base`. The one real-tree test saves and restores the canonical summary
bytes exactly; the canonical file is never left as `NO_GO` or a sentinel.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_router_gate_all.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_router_gate_all.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_router_gate_all.py --root . --bootstrap --out /tmp/m61-bootstrap/summary.json
cp /tmp/m61-bootstrap/summary.json tools/audit/M61_ROUTER_GATE_ALL_SUMMARY.json
```

The generated summary is `tools/audit/M61_ROUTER_GATE_ALL_SUMMARY.json`. Reruns
are byte-identical. It records `verdict = PASS`, 36 of 36 checks passed,
`differing_bytes` of 0 for both slice kinds, 6144 and 1536 finite values, 12
layers, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
