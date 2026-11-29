# M62 Loop Controller Bit-Exact Gate (All Core Layers)

Offline, fail-closed gate for the rank-64 loop controller exports of the fork
converter, generalized from M50/M55/M56's layer 6 to all 12 core loop layers
6..17. It embeds 144 bounded real slices from the HF checkpoint, fetched once
out of band. The gate covers bounded bit-exact storage precision plus name
routing only, for these 12 kinds on every core layer:

- gain and forget for the attn (Q), K, V and FFN (mlp) streams, source shape
  `[2304, 64]`, rows 0..7 x columns 0..63 = 512 BF16 values / 1024 bytes,
  mapped to `blk.N.loop_{q,k,v,ffn}_ctrl_{gain,forget}.weight`;
- down for the same four streams, source shape `[64, 4608]`, row 0 columns
  0..511 = 512 BF16 values / 1024 bytes, mapped to
  `blk.N.loop_{q,k,v,ffn}_ctrl_down.weight`.

That is 12 kinds x 12 layers = 144 slices, 147456 raw BF16 bytes and 294912
F32 bytes. Full section-3 item (b) of `loopkit/docs/INKLING_INTEGRATION.md`
remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_controller_slice = true`: 144 bounded slices were fetched once out of
  band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Each slice is a bounded 1024-byte window, not a full tensor. The gain/forget
  window is the flat start of each `[2304, 64]` tensor; the down window is the
  flat start of each `[64, 4608]` tensor.
- The checker decodes only the embedded base64. It makes no network calls,
  opens no cached checkpoint and reads no `m62_real_slices.json` probe file.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- No tensor parity, logits parity, model output parity, engine run, graph
  execution, timing or speedup is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.
- M50/M55/M56 verified the same controller slices for layer 6 only. M62
  generalizes that bounded evidence to all 12 core loop layers; it does not
  supersede those contracts and does not imply loop-level runtime behavior.

## Frozen provenance

The checkpoint header bytes 0..148415 were fetched once out of band:

- 148416 bytes, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`;
- 8-byte little-endian length prefix, JSON header length 148408, data base
  offset 148416, 1244 tensors.

`LOOP_CTRL_ALL.json` records, for every layer and kind, the exact source
tensor, shape, dtype, both slicing descriptors, header `data_offsets`, absolute
start, length, raw slice sha256 and F32 sha256. Absolute byte ranges are
`data_base` plus `data_offsets[0]`; the checker recomputes and verifies all 144
ranges. The layer-6 digests for the 10 kinds shared with M55/M56 and the two
FFN gain/forget kinds shared with M50 were re-fetched and matched exactly
before freezing. The per-slice F32 sha256 values are frozen in both the
contract and the checker and recomputed independently at every run.

## Import and dependency hardening

The checker reads the real `conversion/inkling2.py` bytes and requires their
sha256 to equal the pinned value. Five direct dependency pins are checked
before any import: `conversion/inkling2.py`, `conversion/base.py`,
`gguf-py/gguf/constants.py`, `gguf-py/gguf/tensor_mapping.py` and
`gguf-py/gguf/lazy.py`.

A transitive snapshot pins all 148 `.py` files under `conversion/` and
`gguf-py/gguf/` in the contract and in the checker. The checker reads each
pinned source once into an immutable absolute-path-to-bytes map, then installs
a private `sys.meta_path` finder that executes only those bytes via
`compile()` with `dont_inherit=True`. It refuses every unpinned module, never
reads a `.pyc`, and restores `sys.dont_write_bytecode` and removes the finder in
a `finally` block. Builtins and the checker's helper globals are snapshotted
before the import and restored afterwards, so imported code cannot rewrite the
verdict path. A temporary `.pyc` planted with a matching header cannot change
the executed source. The contract's file set is exact: one extra `.py` under
either pinned root makes the run `NO_GO`.

Five needles anchor the live source: three in `conversion/inkling2.py` (the
`model.llm.` prefix normalization, the `*_ctrl_*` F32 force-quant suffix tuple
and its `GGMLQuantizationType.F32` return) and two in `conversion/base.py` (the
`FFN_GATE_INP` F32 list entry and the `n_dims <= 1` F32 condition).

## What is checked

For each of the 144 slices the checker calls the real converter paths on the
immutable snapshot:

- `filter_tensors` maps the raw source name to `model.layers.N.controllers.*`;
- `TensorNameMap(INKLING2_LOOP, 24)` gives the bare `blk.N.loop_*_ctrl_*` name;
- the base `map_tensor_name` agrees with that bare name;
- `tensor_force_quant(source, mapped_name, bid=N, n_dims=2)` returns exactly
  the `GGMLQuantizationType.F32` enum by identity. A boolean or a plain integer
  lookalike is rejected even though `False == F32` numerically;
- `modify_tensors` is exercised on a deterministic `torch.arange` full tensor
  of the real shape with the real 1024-byte slice written into the flat byte
  start. The single emitted tensor must have the frozen mapped name, dtype
  `torch.float32`, the original shape and element count, byte-for-byte
  pass-through, and leading F32 bytes equal to the independent decoder output.

Independent F32 evidence is computed per slice:

- torch `bfloat16.float()` and a pure-python `code << 16` decoder both produce
  2048 bytes and 512 finite values with the frozen F32 sha256;
- differing bytes are counted byte-for-byte;
- casting the F32 bytes back to BF16 is checked as an internal regression
  invariant only, not as an independent correctness proof.

Finite counts, differing-byte counts, roundtrip success, digests and identity
are aggregated with AND over all 144 slices. There is no vacuous OR and no
skip on a missing slice: any failing slice makes the run `NO_GO`.

## Gate behavior

A `NO_GO` sentinel is written to the summary path before any check. The final
verdict is written atomically through a same-directory temp file and
`os.replace`. The checker verifies exact contract and summary key sets, its own
pinned sha256, all 144 embedded blob digests and lengths, all 144 slice
identities and byte ranges, direct and transitive source pins, needles, static
no-network and no-probe-read self-checks, and the sha256 of the committed
canonical summary. `summary_shape` re-derives structural validity, and
`verdict_integrity` re-derives verdict, blocker and counts from the individual
checks after the import; a mismatch fails closed.

If every write primitive fails, the startup sentinel cannot be placed and a
stale PASS summary may remain readable on disk; the checker still exits nonzero
and the in-memory verdict is `NO_GO`, so only exit status is authoritative in
that case. The same caveat applies to `--out` runs: sentinel and final verdict
go only to the requested output path. The committed canonical summary is
required by default. `--bootstrap` is an explicit opt-in for first-time
generation; a bootstrap run with a non-canonical `--out` writes an explicitly
labeled `BOOTSTRAP PASS (uncommitted)` summary, and exit 0 there is
generation-only and verifies no committed digest. To regenerate the committed
bytes, delete the canonical summary, run `--bootstrap` with no `--out`, then
confirm a default run passes.

Negative controls live in isolated temp trees only. They cover a tampered
weight blob, a tampered down digest, wrong mapped names and source tensors,
missing needles, drifted hash pins, tampered dependencies, an unpinned extra
`.py`, a stale PASS overwrite, sentinel ordering, bootstrap scope, malformed
and extra-key contracts, bit-exact and F32-requirement failures, all-writes-fail
and final-write-fail paths, atomic write failure, and forged matching-header
`.pyc` files for the converter and a transitive dependency. A standalone
control proves the forged-`.pyc` technique is non-vacuous in this environment.
The one real-tree test saves and restores canonical summary bytes exactly.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_loop_ctrl_all.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_loop_ctrl_all.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_loop_ctrl_all.py --root . --bootstrap --out work-m62/m62-bootstrap.json
cp work-m62/m62-bootstrap.json tools/audit/M62_LOOP_CTRL_ALL_SUMMARY.json
```

The generated summary is `tools/audit/M62_LOOP_CTRL_ALL_SUMMARY.json`. Reruns
are byte-identical. It records `verdict = PASS`, 35 of 35 checks passed, zero
differing bytes, 73728 finite values, 144 slices, 12 layers, `speed_claim =
null`, `full_checkpoint = false`, `no_engine_run = true`,
`no_graph_execution = true`, `no_timing = true` and `item_b = NO_GO_BLOCKED`.
No item (b) closure, engine evidence, logits parity or speedup is implied.
