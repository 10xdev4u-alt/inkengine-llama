# M68 NVFP4 Expert Dequant Bit-Exact Gate (All 128 Experts, All 12 Core Layers)

Offline, fail-closed gate for the NVFP4 expert dequant path of the fork
converter. It generalizes M63, which verified expert 0 of core layer 6 plus all
12 core layers at expert 0, to all 128 routed experts on each of the 12 core loop layers 6..17. That
is the dequant evidence needed for union-resident MoE routing: any expert the
router selects must dequantize bit-exactly on every core layer. The gate covers
dequant math only. Full section-3 item (b) of `loopkit/docs/INKLING_INTEGRATION.md`
remains `NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: 3072 bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
  The checker makes no network calls and never opens the fetched slice file.
- For each of the 128 experts, the w13 slice is the leading logical row only,
  1152 packed bytes expanding to 2304 F32 columns, with 144 E4M3 scale bytes.
  The w2 slice is the leading logical row only, 576 packed bytes expanding to
  1152 F32 columns, with 72 E4M3 scale bytes. `rows=slice(0,1,1)` is passed to
  the converter for both kinds.
- `core_layers_6_to_17_only = true` and `row_0_only = true`: layers 6..17
  only, row 0 only, all 128 experts on each layer. This is a bounded slice
  audit, not a full-checkpoint audit.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity, tensor parity or logits parity is claimed.
- No engine run, no graph execution, no timing and no speedup is claimed.
  `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.
  Section-3 item (b) stays `NO_GO_BLOCKED`.

## What is verified

For each of the 3072 layer/expert/kind slices, on every canonical run:

- the live converter `_dequant_expert_chunk` is called with the real packed
  bytes, block scales, amax and denominator of that expert, with `expert=E` and
  `rows=slice(0,1,1)`;
- its F32 output dtype, shape, size, digest and finite count match the frozen
  digests;
- an independent E2M1/E4M3 decode of the same bytes is byte-identical to the
  converter output and matches the same frozen digest;
- an internal nibble roundtrip invariant recovers every E2M1 code. Its check is
  named `nibble_roundtrip_internal_only`: this is a regression check, not an
  independent correctness proof.

Aggregation is AND across all 3072 slices. A missing slice key, a missing result
slot or any failing slice blocks the gate. The ordered per-slice F32 digests
hash to the frozen aggregate digest
a7c8bb7b1fa2390cf234214f1ea00b45dbe8838186c7666dce1f627f70d04b5a; the total
dequantized value count is 5308416 and the converter/reference differing byte
count must be 0.

## Cross-check against M63 and M67

The M63 frozen expert-0 8-row blobs for all 12 layers and the M67 frozen layer-6
full blobs are embedded in `cross_check`. For the M63 leg, the checker
requires that each M68 row-0 blob is an exact byte prefix: w13 packed 1152 B of
9216 B, w13 scale 144 B of 2304 B, w2 packed 576 B of 4608 B, w2 scale 72 B of
576 B, and both amax and denominator blobs identical at 4 B. It then reruns the
converter on the full M63 expert-0 slice and reproduces the frozen M63 output
digests `e4977a9adc460cbf51314fe86cfddf857a9672e5cf98422f46810169620e2624`
(w13) and `66452c9105dc5993e1c2361939b12fb3a9180deb6e5547991b1c99d7ac156621`
(w2) for every layer, and checks that each leading row matches the corresponding
M68 digest. For the M67 leg, every layer-6 full blob, its sha256 and its output
digest must equal the frozen M67 cross entry exactly, for all 128 experts.
No tensor, logits or runtime parity follows from either cross-check.

## Expert tensor names

The milestone request refers to `blk.6.ffn_gate_up_proj.weight` and
`blk.6.ffn_down_proj.weight`. In the pinned converter those `.gate_up_proj` and
`.down_proj` strings are *pre-map targets*: `modify_tensors` builds
`model.layers.6.mlp.experts.gate_up_proj` and `.down_proj`, then calls
`map_tensor_name`. The actual GGUF names emitted for union-resident experts are
`blk.6.ffn_gate_up_exps.weight` and `blk.6.ffn_down_exps.weight`, consistent with
`QUANT_LAYOUT.json` and `loopkit/docs/INKLING_INTEGRATION.md`. Both the pre-map
targets and the emitted names are pinned in the contract. The live check
creates a minimal converter instance with no full tensor and no checkpoint read,
calls `filter_tensors`, `map_tensor_name` and `modify_tensors`, and requires the
emitted names to match. This ties the dequant slices to the engine's expert
tensor layout without running the engine.

## Frozen provenance

The checkpoint header bytes 0..148415 were fetched once out of band:

- 148416 bytes, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`;
- JSON header length 148408, data base offset 148416, 1244 tensors.

`EXPERT_DEQUANT_ALL128_ALL12.json` records, for every slice and blob, the exact source
tensor name, shape, dtype, header `data_offsets`, absolute start, byte length,
raw sha256 and embedded base64 bytes, plus the frozen F32 output digest.
Absolute start is `data_base` plus `data_offsets[0]`; the checker recomputes and
verifies all ranges and all slice keys.

## Import and dependency hardening

The checker requires `conversion/inkling2.py` to match
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`. Direct
pins cover `conversion/base.py`, `gguf-py/gguf/lazy.py`,
`gguf-py/gguf/constants.py` and `gguf-py/gguf/tensor_mapping.py`. Thirteen
needles anchored in `_dequant_expert_chunk` and `modify_tensors` are verified
against the pinned source.

A transitive snapshot pins all 148 `.py` files under `conversion/` and
`gguf-py/gguf/`. The checker reads each pinned source once into an immutable
map, installs a private meta-path loader with a private package prefix, and
executes the exact bytes. It never reads a disk `.py` or `.pyc` for any pinned
module at use time and refuses any unpinned module. An extra unpinned `.py`, a
tampered pinned file or a forged timestamp-matched `.pyc` therefore fails
closed. The imported numpy and torch libraries are preloaded from the normal
environment before the snapshot loader is installed.

Static self-checks scan the checker AST for network imports and URL calls, and
for probe/cache paths, `open` and `mmap`. Security-relevant `hashlib`, `json`,
`os` and `Path` callables are captured before external code runs, and builtins
plus module globals are restored after converter import.

## Fail-closed summary discipline

A NO_GO sentinel is written before any check runs. The final summary is written
atomically with `os.replace`. Exact contract and summary key sets are enforced;
bool and int lookalikes are rejected. The checker's own sha256 is pinned in the
contract and repeated as a literal in the tests, and the contract sha256 is
pinned in the tests. The contract checker hash is not an immutable anchor: CI
must run `pytest` so the literal hash pins are enforced. The committed summary
canonical-form digest (`generation_only=false`) is re-measured on every
authoritative run, including `--out`, and is not accepted from `--bootstrap`.
All `--bootstrap` runs set `generation_only=true` in the summary, emit a
`generation-only: canonical committed-summary digest NOT VERIFIED` INFO line
(also printed on stdout), and keep the digest check informational rather than
blocking, so a first-time generation can run before a digest pin exists.
`verdict_integrity` is a structural consistency check: it re-derives the
verdict, blocker and counts from the same final check map and is not independent
evidence of correctness. On NO_GO runs, parity and provenance/pin/M63 INFO
lines say `NOT MEASURED` or `NOT VERIFIED` instead of asserting those facts.
If all write primitives fail, a stale PASS file may remain readable; the NO_GO
verdict and nonzero exit status are authoritative.

## How to regenerate

Run from the repository root:

    python3 tools/audit/check_expert_dequant_all128_all12.py

The command prints a verdict and exits 0 on PASS, 1 on NO_GO. To regenerate a
missing canonical summary on a throwaway tree:

    python3 tools/audit/check_expert_dequant_all128_all12.py --bootstrap --out PATH

The `--out` form is labelled uncommitted and never authorizes the committed
gate. A bootstrap summary has `generation_only=true`; the committed form is
the same summary with `generation_only=false` and `summary_path` set to the
canonical path. Freezing that canonical form requires updating
`EXPECTED_SUMMARY_SHA256` in the checker, the checker sha256 in the contract
and the matching literals in the tests.

Run the tests with:

    PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_expert_dequant_all128_all12.py

## Files

- `EXPERT_DEQUANT_ALL128_ALL12.json`: frozen contract with 3072 embedded slices,
  M63 prefix blobs, M67 full cross blobs, digests, pins and scope flags.
- `check_expert_dequant_all128_all12.py`: offline checker.
- `test_expert_dequant_all128_all12.py`: behavior and negative-control tests.
- `EXPERT_DEQUANT_ALL128_ALL12.md`: this document.
- `M68_EXPERT_DEQUANT_ALL128_ALL12_SUMMARY.json`: generated PASS summary.

## CycleAudit

NO SPEED CLAIM; CycleAudit `claim<=ci_low repeats>=20 loops=3` remains mandatory
for any future number. Section-3 item (b) stays `NO_GO_BLOCKED`.
