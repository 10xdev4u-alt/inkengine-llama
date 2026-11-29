# M69 MXFP8 Expert Dequant Bit-Exact Gate (128 Experts, Layers 20..23)

Offline, fail-closed gate for the MXFP8 expert dequant path of the fork
converter. It generalizes M64 (expert 0 on all 4 MXFP8 layers) and M51/M52
(layer-20 expert 0 w13/w2) to all 128 routed experts on all 4 MXFP8 layers
20..23, row 0 only. It is evidence for union-resident MoE routing. Full
section-3 item (b) of `loopkit/docs/INKLING_INTEGRATION.md` stays
`NO_GO_BLOCKED`.

## Scope, stated plainly

- `real_weight_slice = true`: 1024 bounded slices were fetched once out of band
  from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Each slice is logical row 0 of one expert: w13 has 2304 F8_E4M3 weight bytes
  and 72 U8 scale bytes (2304 float32 output columns); w2 has 1152 weight bytes
  and 36 scale bytes (1152 float32 output columns).
- The converter is called on fake tensors of shape `(128,1,cols)` / `(128,1,cols/32)`.
  The real row is placed at the slice expert index and the converter is called
  with that expert bound and `rows=slice(0,1,1)`, `amax=None` and
  `denominator=None`. Expert identity is a real argument, not a label.
- The checker decodes only the embedded base64. It makes no network calls,
  opens no cached checkpoint and reads no `m69_real_slices.json` or
  `m69_digests.json` probe file.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity, tensor parity or logits parity is claimed.
- No engine run, no graph execution, no timing and no speedup is claimed.
  `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.

## What is verified

For each of the 1024 layer/expert/kind slices, on every canonical run:

- the live converter `_dequant_expert_chunk` output shape, dtype, digest and
  finite count match the frozen pins;
- an independent E4M3/UE8M0 decode of the same bytes is byte-identical to the
  converter output and matches the same frozen digest;
- UE8M0 byte 255 (NaN) is rejected and every dequantized value is finite;
- the ordered per-slice F32 digests reproduce the aggregate digest
  `7a16989b9ad64a5ba02b9f6254fa06b91abe2c87a18afd37fe475117a75e8eb1`. The order is layers 20..23, kinds w13,w2, then experts 0..127,
  with ASCII lines `L:E:K:sha`.

Aggregation is AND across all 1024 slices. No slice may be skipped, missing or
failing. The total dequantized value count is 1769472. The independent
reference has its own E4M3 decode table built from the format definition and
its own `np.ldexp(1, b - 127)` UE8M0 math; it never imports the converter table.

## Dual cross-check

The frozen expert-0 8-row M64 blobs for all 4 layers are embedded in
`cross_check.m64_expert0`. For every layer and kind the checker requires:

- the row-0 weight and scale blobs of expert 0 are exact byte prefixes of the
  M64 8-row blobs (2304/72 bytes for w13, 1152/36 for w2);
- rerunning the live converter on the full M64 8-row slice reproduces that
  layer's frozen M64 output digest, including
  `5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4` (w13,
  layer 20) and
  `a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32` (w2,
  layer 20).

The second leg independently pins the layer-20 M51 w13 digest
`5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4` and M52 w2
digest `a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32` as
checker literals and requires the converter and reference to reproduce both.
Neither leg implies tensor, logits or runtime parity.

## Frozen provenance

The checkpoint header bytes 0..148415 were fetched once out of band: 148416
bytes, sha256
`a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`, JSON
header length 148408, data base offset 148416, 1244 tensors, 1245 JSON keys.
`MXFP8_DEQUANT_ALL128.json` records, for every slice and blob, the exact source
tensor name, shape, dtype, header `data_offsets`, absolute start, byte length,
raw sha256 and embedded base64 bytes, plus the frozen output digest. Absolute
start is `data_base` plus `data_offsets[0]`; the checker recomputes all ranges.

## Import and dependency hardening

The checker requires `conversion/inkling2.py` to match
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`. Direct
pins cover `conversion/base.py`, `gguf-py/gguf/lazy.py`,
`gguf-py/gguf/constants.py`, `gguf-py/gguf/tensor_mapping.py` and
`gguf-py/gguf/gguf_writer.py`. Anchored needles in `_dequant_expert_chunk` are
verified against the pinned source.

A transitive snapshot pins all 148 `.py` files under `conversion/` and
`gguf-py/gguf/`. The checker reads each pinned source once into an immutable
map, installs a private meta-path loader with a private package prefix and
executes the exact bytes. It never reads a disk `.py` or `.pyc` at use time and
refuses any unpinned module. An extra unpinned `.py`, a tampered pinned file or
a forged timestamp-matched `.pyc` therefore fails closed.

Static self-checks scan the checker AST for network imports and URL calls, for
probe/cache paths, `open` and `mmap`, and for file-read calls on any object
outside an explicit allowlist. Security-relevant `hashlib`, `json`, `os` and
`Path` callables are captured before external code runs, and builtins plus
module globals are restored after converter import.

## Fail-closed summary discipline

A NO_GO sentinel is written before any check runs. The final summary is written
atomically with `os.replace`. Exact contract and summary key sets are enforced;
bool and int lookalikes are rejected. The checker's own sha256 is pinned in the
contract and repeated as a literal in the tests. The committed summary digest
is re-measured on every authoritative run, including `--out`; `--bootstrap`
output is explicitly labelled generation-only, leaves the digest check
informational, and authenticates no committed digest. On NO_GO runs the summary
prints `NOT VERIFIED` / `NOT MEASURED` instead of asserting parity or
provenance. `verdict_integrity` is a structural self-check: it re-derives the
verdict, blocker and counts from the final check map and is not independent
evidence of dequant correctness.

## How to regenerate

Run from the repository root:

    PYTHONPATH=.:gguf-py python3 tools/audit/check_mxfp8_dequant_all128.py --root .

The command prints a verdict and exits 0 on PASS, 1 on NO_GO. To regenerate a
missing canonical summary on a throwaway tree:

    PYTHONPATH=.:gguf-py python3 tools/audit/check_mxfp8_dequant_all128.py --bootstrap --out PATH

Copying a freshly bootstrapped canonical summary into place also requires
updating `EXPECTED_SUMMARY_SHA256` in the checker, the checker sha256 in the
contract and the matching literals in the tests.

Run the tests with:

    PYTHONPATH=.:gguf-py python3 -m pytest -q tools/audit/test_mxfp8_dequant_all128.py

## Files

- `MXFP8_DEQUANT_ALL128.json`: frozen contract with 1024 embedded slices, M64
  prefix blobs, digests, pins and scope flags.
- `check_mxfp8_dequant_all128.py`: offline checker.
- `test_mxfp8_dequant_all128.py`: behavior and negative-control tests.
- `MXFP8_DEQUANT_ALL128.md`: this document.
- `M69_MXFP8_DEQUANT_ALL128_SUMMARY.json`: generated PASS summary.

## CycleAudit

NO SPEED CLAIM; CycleAudit `claim<=ci_low repeats>=20 loops=3` remains mandatory
for any future number. Section-3 item (b) stays `NO_GO_BLOCKED`.
