# M49 Real-Weight NVFP4 Dequant Gate

Offline, fail-closed bit-exactness gate for the fork converter's NVFP4 expert
dequant math, using a bounded real weight slice from the HF checkpoint.

## Scope, stated plainly

- `real_weight_slice = true`: one bounded slice was fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- Coverage is **8 rows x 2304 float32 values** from expert 0 of layer 0 only,
  selected by `w13_weight` chunk rows `slice(0, 16, 2)`. That is 18432 values.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only a dequant-math
  sub-check.
- CycleAudit requirement is unchanged and mandatory for any future number:
  `claim<=ci_low repeats>=20 loops=3`. No speed number is reported here.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1245 tensors in the header.

Tensor metadata and the four embedded slices:

| Item | Shape / bytes | Header data_offsets | Absolute slice offset | Slice sha256 |
| --- | --- | --- | --- | --- |
| `w13_weight` (U8) | [128, 2304, 1152] | [9206310048, 9546048672] | 9206458464 | `7974f9e95fd1027cf9277434f2f4d18eb6f2f5998f29a946eb8b073a66e8e041` |
| `w13_weight_scale` (F8_E4M3) | [128, 2304, 144] | [3855426720, 3897894048] | 3855575136 | `ff0597548d78a0ef504e32dc19a74a32f68bccce45886cb660f4f62000c6bf9a` |
| `w13_weight_amax` (F32) | [128] | [516096, 516608] | 664512 | `84316527041dd399bbe1cfd8be01ad777229f59021ba827e325ce9e373972bc0` |
| `w13_weight_outer_scale_denominator` (F32) | [1] | [516608, 516612] | 665024 | `0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa` |

The slice blobs are embedded as base64 in `REAL_WEIGHT_DEQUANT.json`. Each absolute
offset is `data_base_offset + header data_offsets[0] + 0`, where the final term
is the start of expert 0. The checker decodes only those embedded bytes: it
makes no network calls, does not read the fetched probe file, and opens no
cached checkpoint file.

The embedded `amax` is float32 `0.1211204081773758`; the embedded denominator
is float32 `2688.0`.

## What is checked

The checker calls the real `conversion/inkling2.py` function
`_dequant_expert_chunk` with eager fake tensors: packed weights `[1, 16, 1152]`
(even rows filled from the 8 fetched packed rows), scales `[1, 16, 144]`, amax
`[1]` float32 and denominator `[1]` float32, named `w13_weight`, expert 0, rows
`slice(0, 16, 2)`. The live converter source is pinned by sha256
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7` plus
anchored source needles.

An independent reference is written in the checker: the literal E2M1 table
`[0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6]`, an E4M3 byte table built
locally from sign/exponent/mantissa bits, `values[:,0::2] = E2M1[packed & 15]`,
`values[:,1::2] = E2M1[packed >> 4]`, reshape `(8, -1, 16)` times scale rows
0, 2, ..., 14, then multiply by `amax / denominator` in float32. The checker
does not import the converter's codebook tables and does not import the loopkit
witness `loopkit/src/loopkit/nvfp4.py`; that witness is only pinned by sha256
`80647d634df468e9107b53d7b6701f6e7f01c0a6d0e6922d595420084f77bc33`.

Both paths produce shape `(8, 2304)` float32, 18432 finite values, sha256
`9547aea0c06faaac021399f73c1f6ce4b556f57fc7615d220beaf00df84b0150`, with
byte-identical float32 output. That byte equality is the independent correctness
evidence in this gate: the reference is written from the format definition and
does not import converter tables.

The nibble roundtrip is an **internal regression invariant only**, not independent
correctness evidence. It divides converter output by the reference's own block
factor (`block scale * amax / denominator`), maps magnitudes back to the nearest
E2M1 level with signbit, and recovers all 18432 original interleaved nibbles with
0 mismatches. Because it reuses the reference block scales and factor, it can
detect drift but cannot independently establish that those scales and factor are
correct. Full section-3 item (b) still requires an independent ModelOpt reference.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks and
before producing the final summary. The final verdict is written atomically via
a same-directory temp file and `os.replace`. If the sentinel write fails, checks
abort and any stale summary is best-effort removed; if the final write fails,
the target is best-effort removed and the error is re-raised so the CLI exits 1.
It verifies the exact top-level contract key set, its own pinned sha256, embedded
blob digests and lengths, tensor metadata and offsets and slice identity,
live converter/base/lazy-module/witness hashes and converter needles, all
computation checks, scope flags, static no-network and no-probe-read self-checks,
summary shape, and the sha256 of the committed canonical summary. The expected
summary digest is pinned as a literal in the checker and in the tests, not in the
contract, so that the pin cannot circularly depend on `contract_sha256`.

Negative controls in isolated temp trees cover tampered embedded bytes and
digests, wrong tensor shape/name/offset, changed expert/layer/tensor identity,
missing or drifted converter needles and hash, tampered or deleted witness,
tampered pinned dependency, tampered committed summary, seeded stale PASS
overwrite, all-writes-fail and final-write-fail paths, sentinel-before-checks
ordering, malformed and missing contracts, and atomic write failure. If the
filesystem refuses every write primitive, the checker cannot rewrite a stale
summary on disk; it instead returns NO_GO, exits nonzero and prints a loud
`stale_summary_cleanup_failed` warning. In that pathological case consumers
must trust the exit status, not the stale file.

Commands from the fork root:

```
PYTHONPATH=.:../loopkit/src:gguf-py python3 tools/audit/check_real_weight_dequant.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_real_weight_dequant.py
```

The generated summary is
`tools/audit/M49_REAL_WEIGHT_DEQUANT_SUMMARY.json`. Reruns are byte-identical.
The summary records `verdict = PASS`, 30 of 30 checks passed, `speed_claim =
null`, `full_checkpoint = false`, `no_engine_run = true`,
`no_graph_execution = true`, `no_timing = true`, and `item_b = NO_GO_BLOCKED`.
No item (b) closure, engine evidence, logits parity, or speedup is implied.
