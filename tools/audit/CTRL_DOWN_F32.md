# M56 Real-Weight Down-Controller BF16 to F32 Gate

Offline, fail-closed storage-precision gate for the rank-64 Q/K/V/FFN loop
controllers, using four bounded real slices from the HF checkpoint.

## Scope, stated plainly

- `real_weight_slice = true`: four bounded slices were fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- Coverage is layer 6 only. Each slice is the leading 512 BF16 codes (1024 bytes)
  of row 0, columns 0:512:1, of a `[64, 4608]` `down_weight` tensor. That is 512
  values and 2048 F32 bytes per slice. M55 covered the gain and forget
  controllers of the Q/K/V streams and explicitly left `*_ctrl_down.weight` out
  of scope; this gate closes that gap for Q, K, V and FFN (mlp).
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

All four source tensors are BF16 with shape `[64, 4608]`, row slice `[0, 1, 1]`
and column slice `[0, 512, 1]`:

| Slice | Source tensor | data_offsets | Absolute start | BF16 sha256 | GGUF name |
| --- | --- | --- | --- | --- | --- |
| `attn_down` | `model.llm.layers.6.controllers.attn.down_weight` | [2109674400, 2110264224] | 2109822816 | `243811cd6ee85c9d6dd01b101db3bf22dee53e7c8992072616ef04a59b510199` | `blk.6.loop_q_ctrl_down.weight` |
| `k_down` | `model.llm.layers.6.controllers.k.down_weight` | [2110854048, 2111443872] | 2111002464 | `f4fd81b6094f2a350644d307c2f2d20084f05acebf3ffa12aecb4744d340c223` | `blk.6.loop_k_ctrl_down.weight` |
| `mlp_down` | `model.llm.layers.6.controllers.mlp.down_weight` | [2112033696, 2112623520] | 2112182112 | `9c45c4aa69170b63684236cd052dd954d934111f9dfb2d288b29102aa2610078` | `blk.6.loop_ffn_ctrl_down.weight` |
| `v_down` | `model.llm.layers.6.controllers.v.down_weight` | [2113213344, 2113803168] | 2113361760 | `0874f57e1921e174ce3e11e928c00134e71d6890df9054db2617f7fb8d79bd7f` | `blk.6.loop_v_ctrl_down.weight` |

Each absolute start is `data_base_offset + header data_offsets[0]`. The four
tensor extents are distinct and ascending in attn, k, mlp, v order; each spans
589824 bytes (`64 x 4608 x 2`). Only the leading 1024 bytes of each tensor are
embedded as base64 in `CTRL_DOWN_F32.json`. The checker decodes only those
embedded bytes: it makes no network calls and opens no cached checkpoint or
probe file.

## What is checked

The checker loads `conversion/inkling2.py` as a real package module under an
`_m56_conv_` package prefix. It calls the real
`Inkling2LoopModel.filter_tensors((raw_name, lambda: None))` to normalize
`model.llm.` to `model.`, then calls the real
`TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(normalized) + ".weight"`
and requires the frozen mapped names for all four controllers. It calls the real
`Inkling2LoopModel.tensor_force_quant(None, raw_name, mapped_name, None, 2)`
and requires `GGMLQuantizationType.F32` for all four. An anchored source needle
covers the `_ctrl_down.weight` F32 rule.

Each BF16 slice is converted to F32 in two ways:

1. `torch.frombuffer(bytearray(blob), dtype=torch.bfloat16).float()`.
2. An independent pure-python decoder that shifts each 16-bit BF16 code left by
   16 into an IEEE754 F32 bit pattern, with no torch and no gguf imports.

Both paths produce 512 F32 values (2048 bytes) per slice with bit-identical
bytes:

- attn_down F32 sha256
  `9ce869bca29695366b5444179285d6da8682facedcd6c141d6cea38ac32d5041`
- k_down F32 sha256
  `e991b5e68c4375dfd0bebbe636559d5cef7fabedc3b492c6a31d7dc2667dde2d`
- mlp_down F32 sha256
  `fee801063a8efc6eefdf736818cc30b592363ec9382885328c3e9328371ff857`
- v_down F32 sha256
  `e615108c85b67ef776b079828f54595da2a8ce669917e9f954b3d28b8d5b6434`
- differing bytes: 0/2048 for each of the four slices; all values finite.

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
both F32 decoders for all four slices, finite values, scope flags, static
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
finite/quant failures, an all-slice aggregation regression for finite values,
and atomic write failure. No test writes the real tree; real tree assertions are
read-only. If the filesystem refuses every write primitive, the checker cannot
rewrite a stale summary on disk; it instead returns NO_GO, exits nonzero and
prints a loud `stale_summary_cleanup_failed` warning. In that pathological case
consumers must trust the exit status, not the stale file.

Commands from the fork root:

```
python3 tools/audit/check_ctrl_down_f32.py --root .
python3 -m pytest -q tools/audit/test_ctrl_down_f32.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
python3 tools/audit/check_ctrl_down_f32.py --root . --bootstrap --out /tmp/m56-summary.json
cp /tmp/m56-summary.json tools/audit/M56_CTRL_DOWN_F32_SUMMARY.json
```

The generated summary is `tools/audit/M56_CTRL_DOWN_F32_SUMMARY.json`.
Reruns are byte-identical. The summary records `verdict = PASS`, 38 of 38 checks
passed, all four `differing_bytes` entries at 0, `speed_claim = null`,
`full_checkpoint = false`, `no_engine_run = true`, `no_graph_execution = true`,
`no_timing = true`, and `item_b = NO_GO_BLOCKED`. No item (b) closure, engine
evidence, logits parity, or speedup is implied.
