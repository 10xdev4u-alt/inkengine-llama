# M50 Real-Weight Loop Controller BF16 to F32 Gate

Offline, fail-closed storage-precision gate for the rank-64 cross-pass loop
controllers, using two bounded real slices from the HF checkpoint.

## Scope, stated plainly

- `real_weight_slice = true`: two bounded slices were fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is layer 6 only, rows 0:8:1 (8 rows) and all 64 rank columns of the
  `gain_weight` and `forget_weight` controllers. That is 1024 BF16 bytes and
  512 values per slice, 2048 F32 bytes per slice.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate closes only a controller
  storage-precision sub-check; union-resident MoE routing and the 3-pass looped
  graph are not executed here.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` is mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors in the header.

The two source tensors are BF16 with shape `[2304, 64]` and row slice `[0, 8, 1]`:

| Tensor | data_offsets | Absolute start | BF16 bytes | BF16 sha256 | GGUF name |
| --- | --- | --- | --- | --- | --- |
| `model.llm.layers.6.controllers.mlp.forget_weight` | [2112623520, 2112918432] | 2112771936 | 1024 | `41d291394f49afb48ffd2078648d65772aeaf81d858c14f35ebdc5c0862f92c8` | `blk.6.loop_ffn_ctrl_forget.weight` |
| `model.llm.layers.6.controllers.mlp.gain_weight` | [2112918432, 2113213344] | 2113066848 | 1024 | `e7f515df0b8bcc3127dc7cb95c9551afd96830e7d43ff1086de77f5d0b8d0db6` | `blk.6.loop_ffn_ctrl_gain.weight` |

Each absolute start is `data_base_offset + header data_offsets[0]`. The slices
are embedded as base64 in `LOOP_CONTROLLER_F32.json`. The checker decodes only
those embedded bytes: it makes no network calls and opens no cached checkpoint
or probe file.

## What is checked

The checker loads `conversion/inkling2.py` as a real package module using the
same loader pattern as M49. It calls the real
`Inkling2LoopModel.filter_tensors((raw_name, lambda: None))` to normalize
`model.llm.` to `model.`, then calls the real
`TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(normalized) + ".weight"`
and requires the frozen mapped names above. It calls the real
`Inkling2LoopModel.tensor_force_quant(None, raw_name, mapped_name, None, 2)`
and requires `GGMLQuantizationType.F32` for both slices. An anchored source
needle covers the `_ctrl_gain.weight` and `_ctrl_forget.weight` F32 rule.

Each BF16 slice is converted to F32 in two ways:

1. `torch.frombuffer(bytearray(blob), dtype=torch.bfloat16).float()`.
2. An independent pure-python decoder that shifts each 16-bit BF16 code left by
   16 into an IEEE754 F32 bit pattern, with no torch and no gguf imports.

Both paths produce 512 F32 values (2048 bytes) per slice with bit-identical
bytes:

- gain F32 sha256
  `eb350028bd5ccff4da799592fa7fa7b62aa6d360d3ab7747a65fc5ec61c635ed`
- forget F32 sha256
  `a2faadc53e137e466999eb16fd4c7ebbf0cb3ebb77dbf7f3b74047c5ab14fb75`
- differing bytes: gain 0/2048, forget 0/2048; all values finite.

The BF16-to-F32 check is a no-loss upcast for these slices. It does not imply
that full-tensor conversion, model output, or graph execution is bit-exact.

The BF16 roundtrip (512/512 values recovered per slice by casting the F32 bytes
back to BF16 with torch and comparing the raw bytes) is an **internal regression
invariant only**, explicitly not independent correctness proof. It reuses the
same F32 values produced by the gate, so it can detect drift but cannot prove
the decoding rule correct on its own. The independent evidence here is the byte
equality between torch and the rule stated from the BF16 format definition.

Source pins are live hashes from the repo: `conversion/inkling2.py`
`aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`,
`conversion/base.py` `614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef`,
`gguf-py/gguf/tensor_mapping.py` `c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463`,
`gguf-py/gguf/constants.py` `f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b`,
and `gguf-py/gguf/lazy.py` `dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1`.

## Gate behavior

The checker writes a `NO_GO` sentinel summary before running any checks and
before producing the final summary. The final verdict is written atomically via
a same-directory temp file and `os.replace`. If the sentinel write fails, checks
abort and any stale summary is best-effort removed; if the final write fails,
the target is best-effort removed and the error is re-raised so the CLI exits 1.
It verifies the exact top-level contract key set, its own pinned sha256,
embedded blob digests and lengths, slice identity and header provenance, live
converter and dependency hashes, anchored needles, real converter API results,
both F32 decoders, finite values, scope flags, static no-network and
no-probe-read self-checks, summary shape, and the sha256 of the committed
canonical summary. The expected summary digest is pinned as a literal in the
checker and in the tests, not in the contract, so the pin cannot circularly
depend on `contract_sha256`.

The committed canonical summary is required by default: if it is absent or
does not match the pin, `committed_summary_authentic` fails and the verdict is
NO_GO. Only the explicit `--bootstrap` opt-in permits a missing canonical
summary for first-time generation. The bootstrap run writes to `--out`, reports
the canonical `summary_path` in the summary, and records the bootstrap lineage
in `info`; its bytes are identical to a canonical run, so the canonical file is
created by copying that output. Default runs never need or use the flag.

Negative controls in isolated temp trees cover tampered blob bytes and digests,
wrong shape/offset/mapped name/absolute start, changed layer or source tensor,
missing or drifted converter needles and hashes, drifted or tampered gguf
dependency pins, tampered committed summary, seeded stale PASS overwrite,
all-writes-fail and final-write-fail paths, sentinel-before-checks ordering,
malformed and missing contracts, a missing canonical summary (default OFF),
bootstrap generation of byte-identical summary output, decoder/roundtrip/finite/
quant failures, and atomic write failure. No test writes the real tree; real
tree assertions are read-only. If the
filesystem refuses every write primitive, the checker cannot rewrite a stale
summary on disk; it instead returns NO_GO, exits nonzero and prints a loud
`stale_summary_cleanup_failed` warning. In that pathological case consumers
must trust the exit status, not the stale file.

Commands from the fork root:

```
python3 tools/audit/check_loop_controller_f32.py --root .
python3 -m pytest -q tools/audit/test_loop_controller_f32.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
python3 tools/audit/check_loop_controller_f32.py --root . --bootstrap --out /tmp/m50-summary.json
cp /tmp/m50-summary.json tools/audit/M50_LOOP_CONTROLLER_F32_SUMMARY.json
```

The generated summary is `tools/audit/M50_LOOP_CONTROLLER_F32_SUMMARY.json`.
Reruns are byte-identical. The summary records `verdict = PASS`, 32 of 32 checks
passed, `differing_bytes = {gain: 0, forget: 0}`, `speed_claim = null`,
`full_checkpoint = false`, `no_engine_run = true`, `no_graph_execution = true`,
`no_timing = true`, and `item_b = NO_GO_BLOCKED`. No item (b) closure, engine
evidence, logits parity, or speedup is implied.
