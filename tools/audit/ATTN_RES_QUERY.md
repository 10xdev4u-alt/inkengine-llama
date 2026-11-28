# M57 Real-Weight Attention-Residual Query Bank Export Gate

Offline, fail-closed byte pass-through gate for four bounded real slices of the
attention-residual query bank, using F32 bytes fetched out of band from the HF
checkpoint. This is the section-3 item (b) residual-query bounded slice.

## Scope, stated plainly

- `real_weight_slice = true`: four bounded slices were fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- The slices are the FIRST 1024 bytes (256 F32 values, flat offset 0) of four
  real tensors. `attn22` is the `[3,2304]` three-pass tail bank; the other three
  are `[2304]` vectors. This closes the bounded-slice evidence gap for residual
  queries left by the earlier cross-pass query check, which covered only
  `loop_msg_query.weight`; section-3 item (b) as a whole remains blocked.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) remains `NO_GO_BLOCKED` without a full checkpoint and
  an independent ModelOpt reference. This gate checks only converter naming,
  force-quant selection and byte pass-through on bounded real slices; it does
  not execute the 3-pass looped graph.
- NO SPEED CLAIM. The CycleAudit requirement
  `claim<=ci_low repeats>=20 loops=3` is mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors in the header.

All four slices are F32, exactly 256 values (1024 bytes) starting at flat
offset 0 of their tensor:

| Slice | Source tensor | Shape | data_offsets | Absolute start | F32 sha256 | Filtered tensor | GGUF name |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `attn22` | `model.llm.attn_res.attn_queries.22` | [3,2304] | [175104,202752] | 323520 | `bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff` | `model.layers.23.attention_input.query` | `blk.23.attn_res_query.weight` |
| `attn6` | `model.llm.attn_res.attn_queries.6` | [2304] | [248832,258048] | 397248 | `a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37` | `model.layers.7.attention_input.query` | `blk.7.attn_res_query.weight` |
| `mlp6` | `model.llm.attn_res.mlp_queries.6` | [2304] | [470016,479232] | 618432 | `98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4` | `model.attn_res.mlp_queries.6` | `blk.6.ffn_res_query.weight` |
| `outq` | `model.llm.attn_res.output_query` | [2304] | [506880,516096] | 655296 | `9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411` | `model.attn_res.output_query` | `output_res_query.weight` |

Each absolute start is `data_base_offset + header data_offsets[0]`. Only the
leading 1024 bytes of each tensor are embedded as base64 in
`ATTN_RES_QUERY.json`. The checker decodes only those embedded bytes: it makes
no network calls and opens no cached checkpoint or probe file.

The `attn22` row demonstrates the converter's +1 block-index shift:
`attn_queries.22` is normalized to `layers.23.attention_input.query` and mapped
to block 23, not block 22. `attn6` shows the same shift for a non-tail bank.
`mlp6` and `outq` show that names without a numeric `attn_queries` suffix pass
through the normalizer unmapped by that rule.

## What is checked

The checker loads `conversion/inkling2.py` as a real package module under an
`_m57_conv_` package prefix. Four anchored needles pin the normalization line,
the `attn_res.attn_queries.(\d+)` +1 shift line, the `_res_query.weight` force-quant
branch, and its `return gguf.GGMLQuantizationType.F32` line. The checker then:

1. Calls the real `Inkling2LoopModel.filter_tensors((raw_name, lambda: None))`
   and requires the frozen `filtered_tensor` for all four slices.
2. Calls the real
   `TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(filtered) + ".weight"`
   and requires the frozen `mapped_name` for all four slices.
3. Calls `tensor_force_quant` on a minimal live instance built with
   `object.__new__(cls)` and requires `GGMLQuantizationType.F32` (integer 0) for
   all four slices.
4. Builds a full zero F32 tensor of the declared shape, copies the 256 real F32
   values into its flat start, and calls `modify_tensors` through the live loop
   instance. It requires exactly one emitted pair with the mapped name, F32
   dtype, the declared shape, and byte-identical values: the emitted tensor's
   full bytes must equal the input's, and its first 1024 bytes must equal the
   embedded real slice.

For bit-exactness, each slice is decoded two ways:

1. `torch.frombuffer(bytearray(blob), dtype=torch.float32).numpy().tobytes()`.
2. An independent pure-python `struct.unpack('<256f')` followed by
   `struct.pack('<256f', ...)`, with no torch and no gguf imports.

Both paths must produce exactly the original 1024 bytes with the pinned sha256,
and all 256 values must be finite. Differing bytes are 0/1024 for each slice.
This is a byte pass-through and storage-precision check only. It does not imply
that full-tensor conversion, model output, or graph execution is bit-exact.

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
converter and dependency hashes, anchored needles, all four real converter API
results, both F32 decoders, finite values, scope flags, static no-network and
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

Negative controls in isolated temp trees cover tampered base64 bytes and
digests for each slice, wrong mapped/filtered names, wrong shape/offset/absolute
start, changed source tensor, missing or drifted converter needles and hashes,
drifted or tampered gguf dependency pins, a tampered committed summary, a
drifted summary pin, seeded stale PASS overwrite, all-writes-fail and
final-write-fail paths, sentinel-before-checks ordering, malformed and missing
contracts, a missing canonical summary (default OFF), bootstrap generation of
byte-identical summary output, decoder/passthrough/finite/quant failures, and
atomic write failure. No test writes the real tree; real tree assertions are
read-only. If the filesystem refuses every write primitive, the checker cannot
rewrite a stale summary on disk; it instead returns NO_GO, exits nonzero and
prints a loud `stale_summary_cleanup_failed` warning. In that pathological case
consumers must trust the exit status, not the stale file.

Commands from the fork root:

```
PYTHONPATH=gguf-py python3 tools/audit/check_attn_res_query.py --root .
PYTHONPATH=gguf-py python3 -m pytest -q tools/audit/test_attn_res_query.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=gguf-py python3 tools/audit/check_attn_res_query.py --root . --bootstrap --out /tmp/m57-summary.json
cp /tmp/m57-summary.json tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json
```

The generated summary is `tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json`.
Reruns are byte-identical. The summary records `verdict = PASS`, 40 of 40 checks
passed, all four `differing_bytes` entries at 0, `speed_claim = null`,
`full_checkpoint = false`, `no_engine_run = true`, `no_graph_execution = true`,
`no_timing = true`, and `item_b = NO_GO_BLOCKED`. No item (b) closure, engine
evidence, logits parity, or speedup is implied.
