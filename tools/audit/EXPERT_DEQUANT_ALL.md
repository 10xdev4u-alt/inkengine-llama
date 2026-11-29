# M63 NVFP4 Expert Dequant Bit-Exact Gate (All Core Layers)

Offline, fail-closed gate for the NVFP4 expert dequant path of the fork
converter. It generalizes M49 (w13 dequant, layer 0 only) and M52 (w2 dequant,
layer 0 only) to all 12 core loop layers 6..17, where union-resident MoE
routing and the 3-pass looped graph apply. The gate covers dequant math only.
Full section-3 item (b) of `loopkit/docs/INKLING_INTEGRATION.md` remains
`NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: 24 bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Per layer, the w13 slice is 8 logical rows (source rows 0::2 of 16) with
  1152 packed bytes per row, 2304 F32 output columns. The w2 slice is 8 rows
  (source rows 0:8:1) with 576 packed bytes per row, 1152 F32 output columns.
- The checker decodes only the embedded base64. It makes no network calls,
  opens no cached checkpoint and reads no `m63_real_slices.json` or
  `m63_digests.json` probe file.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity, tensor parity or logits parity is claimed.
- No engine run, no graph execution, no timing and no speedup is claimed.
  `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number.

## What is verified

For each of the 24 layer/kind slices, on every canonical run:

- the live converter `_dequant_expert_chunk` is called on deterministic fake
  tensors built from the pinned slice spec (w13 name `w13_weight`, rows
  `slice(0,16,2)`; w2 name `w2_weight`, rows `slice(0,8,1)`; expert 0);
- its F32 output shape, dtype, digest and finite count match the frozen digests;
- an independent E2M1/E4M3 decode of the same packed bytes and block scales,
  followed by multiplication by `amax/denominator`, is byte-identical to the
  converter output and matches the same frozen digest;
- an internal nibble roundtrip invariant recovers every E2M1 code.

Aggregation is AND across all 24 slices. No slice may be skipped, missing or
failing. A separate cross-check reruns layer 0 and requires the frozen M49 w13
digest `9547aea0c06faaac021399f73c1f6ce4b556f57fc7615d220beaf00df84b0150` and
M52 w2 digest `ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c`.
The aggregate digest over the 24 ordered per-slice output digests is
`9e2844cc7f46ad69614113394fbdc62889919997357853afe9efac6ed1205621`, and the
total dequantized value count is 331776.

## Frozen provenance

The checkpoint header bytes 0..148415 were fetched once out of band:

- 148416 bytes, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`;
- JSON header length 148408, data base offset 148416, 1244 tensors.

`EXPERT_DEQUANT_ALL.json` records, for every slice and blob, the exact source
tensor name, shape, dtype, header `data_offsets`, absolute start, byte length,
raw sha256 and embedded base64 bytes, plus the frozen output digest. Absolute
start is `data_base` plus `data_offsets[0]`; the checker recomputes and verifies
all ranges. The layer-0 outputs reproduce M49 and M52 exactly before any pin
was frozen.

## Import and dependency hardening

The checker requires `conversion/inkling2.py` to match
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`. Direct
pins cover `conversion/base.py`, `gguf-py/gguf/lazy.py`,
`gguf-py/gguf/constants.py` and `gguf-py/gguf/tensor_mapping.py`. Ten needles
anchored in `_dequant_expert_chunk` are verified against the pinned source.

A transitive snapshot pins all 148 `.py` files under `conversion/` and
`gguf-py/gguf/`. The checker reads each pinned source once into an immutable
map, installs a private meta-path loader with a private package prefix, and
executes the exact bytes. It never reads a disk `.py` or `.pyc` at use time and
refuses any unpinned module. An extra unpinned `.py`, a tampered pinned file or
a forged timestamp-matched `.pyc` therefore fails closed.

Static self-checks scan the checker AST for network imports and URL calls, and
for probe/cache paths, `open` and `mmap`. Security-relevant `hashlib`, `json`,
`os` and `Path` callables are captured before external code runs, and builtins
plus module globals are restored after converter import.

## Fail-closed summary discipline

A NO_GO sentinel is written before any check runs. The final summary is written
atomically with `os.replace`. Exact contract and summary key sets are enforced;
bool and int lookalikes are rejected. The checker's own sha256 is pinned in the
contract and repeated as a literal in the tests. The committed summary digest
is re-measured on every canonical run and is not accepted from `--out` or
`--bootstrap`; bootstrap output is explicitly labelled generation-only and
non-authoritative when written outside the canonical path. `verdict_integrity`
re-derives the verdict, blocker and counts from the final check map.

## How to regenerate

Run from the repository root:

    python3 tools/audit/check_expert_dequant_all.py

The command prints a JSON-style verdict and exits 0 on PASS, 1 on NO_GO. To
regenerate a missing canonical summary on a throwaway tree:

    python3 tools/audit/check_expert_dequant_all.py --bootstrap --out PATH

The `--out` form is labelled uncommitted and never authorizes the committed
gate. Copying a freshly bootstrapped canonical summary into place also requires
updating `EXPECTED_SUMMARY_SHA256` in the checker, the checker sha256 in the
contract and the matching literals in the tests.

Run the tests with:

    PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_expert_dequant_all.py

## Files

- `EXPERT_DEQUANT_ALL.json`: frozen contract with embedded slices and digests.
- `check_expert_dequant_all.py`: offline checker.
- `test_expert_dequant_all.py`: user-level behavior and negative-control tests.
- `EXPERT_DEQUANT_ALL.md`: this document.
- `M63_EXPERT_DEQUANT_ALL_SUMMARY.json`: generated PASS summary.

## CycleAudit

NO SPEED CLAIM; CycleAudit `claim<=ci_low repeats>=20 loops=3` remains mandatory
for any future number. Section-3 item (b) stays `NO_GO_BLOCKED`.
