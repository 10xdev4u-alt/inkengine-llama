# M55 Real-Weight Attention-Stream Controller BF16 to F32 Gate

Offline, fail-closed storage-precision gate for the rank-64 Q/K/V attention-stream
loop controllers, using six bounded real slices from the HF checkpoint.

## Scope, stated plainly

- `real_weight_slice = true`: six bounded slices were fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is layer 6 only, rows 0:8:1 (8 rows) and all 64 rank columns of the
  `gain_weight` and `forget_weight` controllers of the `attn` (Q), `k` and `v`
  streams. That is 1024 BF16 bytes and 512 values per slice, 2048 F32 bytes per
  slice. M50 covered the FFN/mlp stream; this gate completes the
  attention-stream controller export coverage.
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

All six source tensors are BF16 with shape `[2304, 64]` and row slice `[0, 8, 1]`:

| Slice | Source tensor | data_offsets | Absolute start | BF16 sha256 | GGUF name |
| --- | --- | --- | --- | --- | --- |
| `attn_forget` | `model.llm.layers.6.controllers.attn.forget_weight` | [2110264224, 2110559136] | 2110412640 | `342db9d223d41526872e67a675374b0a26582c2475fdc77d24c6c19bd5aadc74` | `blk.6.loop_q_ctrl_forget.weight` |
| `attn_gain` | `model.llm.layers.6.controllers.attn.gain_weight` | [2110559136, 2110854048] | 2110707552 | `28ba56eb49c4c97fbf0660fd83987af206f79aa6386ca34715aee10881b36dd9` | `blk.6.loop_q_ctrl_gain.weight` |
| `k_forget` | `model.llm.layers.6.controllers.k.forget_weight` | [2111443872, 2111738784] | 2111592288 | `3b973db23fc8f7de1178a20ddd1f5bfcdb08d7c9dc642dea60a0d3a66529db7b` | `blk.6.loop_k_ctrl_forget.weight` |
| `k_gain` | `model.llm.layers.6.controllers.k.gain_weight` | [2111738784, 2112033696] | 2111887200 | `b0210751029db1921af52498e4ed4776487309765d56afed4b91289a0fc0040e` | `blk.6.loop_k_ctrl_gain.weight` |
| `v_forget` | `model.llm.layers.6.controllers.v.forget_weight` | [2113803168, 2114098080] | 2113951584 | `365c827182221f1f1e515f002b8a9982def1ad36f66673705b9a95cce7a8a26e` | `blk.6.loop_v_ctrl_forget.weight` |
| `v_gain` | `model.llm.layers.6.controllers.v.gain_weight` | [2114098080, 2114392992] | 2114246496 | `8fb2fb7e4e7b99f45898be7dc2439ae75bea51b05f54d1212a17ca8f565a4669` | `blk.6.loop_v_ctrl_gain.weight` |

Each absolute start is `data_base_offset + header data_offsets[0]`. The three
gain slices start where the matching forget slice ends. The slices are embedded
as base64 in `ATTN_LOOP_CONTROLLER_F32.json`. The checker decodes only those
embedded bytes: it makes no network calls and opens no cached checkpoint or
probe file.

## What is checked

The checker loads `conversion/inkling2.py` as a real package module under an
`_m55_conv_` package prefix. It calls the real
`Inkling2LoopModel.filter_tensors((raw_name, lambda: None))` to normalize
`model.llm.` to `model.`, then calls the real
`TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(normalized) + ".weight"`
and requires the frozen mapped names for all six controllers. It calls the real
`Inkling2LoopModel.tensor_force_quant(None, raw_name, mapped_name, None, 2)`
and requires `GGMLQuantizationType.F32` for all six. An anchored source needle
covers the `_ctrl_gain.weight` and `_ctrl_forget.weight` F32 rule.

Each BF16 slice is converted to F32 in two ways:

1. `torch.frombuffer(bytearray(blob), dtype=torch.bfloat16).float()`.
2. An independent pure-python decoder that shifts each 16-bit BF16 code left by
   16 into an IEEE754 F32 bit pattern, with no torch and no gguf imports.

Both paths produce 512 F32 values (2048 bytes) per slice with bit-identical
bytes:

- attn_gain F32 sha256
  `9232f5f62d266931854881b108339eb942ca8b8cd4ff51c7a8762603e8086f1f`
- attn_forget F32 sha256
  `aba6ce326510967d1d13312c9e8123cd64ef483754717d01d37f3ec52cff74e0`
- k_gain F32 sha256
  `967065d653cfdc5f5ec0c9c0a9daa1cf270e586a9c4f8a0cb4a61b7dd518688a`
- k_forget F32 sha256
  `8ddf9a2f2092b435aeae9617634c7d54b57f0cf1ce0d086dad934083e7b04e8f`
- v_gain F32 sha256
  `11773b2790b887ad77a19e13e6c6a67267f30f895ad7631cec5b2247df910c6f`
- v_forget F32 sha256
  `52db1394e3b05bc0dcb3130d6227c93a042f01d328aa1dc4030cc827c63e15c4`
- differing bytes: 0/2048 for each of the six slices; all values finite.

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
both F32 decoders for all six slices, finite values, scope flags, static
no-network and no-probe-read self-checks, summary shape, and the sha256 of the
committed canonical summary. The expected summary digest is pinned as a literal
in the checker and in the tests, not in the contract, so the pin cannot
circularly depend on `contract_sha256`.

The committed canonical summary is required by default: if it is absent or
does not match the pin, `committed_summary_authentic` fails and the verdict is
NO_GO. Only the explicit `--bootstrap` opt-in permits a missing canonical
summary for first-time generation. The bootstrap run writes to `--out`, reports
the canonical `summary_path` in the summary, and records the bootstrap lineage
in `info`; its bytes are identical to a canonical run, so the canonical file is
created by copying that output. Default runs never need or use the flag.

Negative controls in isolated temp trees cover tampered blob bytes and digests
for each slice, wrong shape/offset/mapped name/absolute start, changed layer or
source tensor, missing or drifted converter needles and hashes, drifted or
tampered gguf dependency pins, tampered committed summary, seeded stale PASS
overwrite, all-writes-fail and final-write-fail paths, sentinel-before-checks
ordering, malformed and missing contracts, a missing canonical summary (default
OFF), bootstrap generation of byte-identical summary output, decoder/roundtrip/
finite/quant failures, and atomic write failure. No test writes the real tree;
real tree assertions are read-only. If the filesystem refuses every write
primitive, the checker cannot rewrite a stale summary on disk; it instead
returns NO_GO, exits nonzero and prints a loud `stale_summary_cleanup_failed`
warning. In that pathological case consumers must trust the exit status, not
the stale file.

Commands from the fork root:

```
python3 tools/audit/check_attn_loop_controller_f32.py --root .
python3 -m pytest -q tools/audit/test_attn_loop_controller_f32.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
python3 tools/audit/check_attn_loop_controller_f32.py --root . --bootstrap --out /tmp/m55-summary.json
cp /tmp/m55-summary.json tools/audit/M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json
```

The generated summary is `tools/audit/M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json`.
Reruns are byte-identical. The summary records `verdict = PASS`, 44 of 44 checks
passed, all six `differing_bytes` entries at 0, `speed_claim = null`,
`full_checkpoint = false`, `no_engine_run = true`, `no_graph_execution = true`,
`no_timing = true`, and `item_b = NO_GO_BLOCKED`. No item (b) closure, engine
evidence, logits parity, or speedup is implied.
