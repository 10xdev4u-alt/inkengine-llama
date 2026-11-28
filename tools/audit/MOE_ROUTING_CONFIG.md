# M59 MoE Routing And 3-Pass Loop Config Gate

Offline, fail-closed contract proving that the MoE routing and 3-pass loop
parameters assumed by the union-resident MoE routing work match two independent
facts: the real HF checkpoint `config.json` bytes, and the LIVE converter's
actual GGUF metadata writes. No weights are read, no engine runs, the checker
makes no network call, and no Kaggle kernel is involved.

## Scope, stated plainly

- The exact 2722-byte HF `config.json` is embedded verbatim in
  `MOE_ROUTING_CONFIG.json` under `hf_config.content`. It was fetched once out of
  band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json`
  and is already present in `tools/audit/OUTLIER_PREMISE.json` at
  `inline_verification.content`. The checker recomputes the byte count (2722) and
  sha256
  (`a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`) from the
  embedded string, compares them to the frozen pins, then parses the JSON. It
  never re-fetches from the network.
- From `text_config`: `n_routed_experts = 128`, `num_experts_per_tok = 8`,
  `n_shared_experts = 0`, `route_scale = 8.0`, `mlp_gate_softcap = 4.0`,
  `mlp_up_softcap = 25.0`, `use_gate_bias = true`, `intermediate_size = 1152`,
  `n_layers_per_attn_res_block = 6`, and
  `loop_config = {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64,
  is_varloop: false}`.
- The fork's local `loopkit/configs/inkling2mini.toml` is checked by sha256 pin
  plus anchored needles: `experts = 128`, `experts_per_token = 8`, `loop_start =
  6`, `loop_end = 18`, `loop_passes = 3`. Its sha256 is
  `8be0e650f90cb490af15057768fbe1d7cc9538f23f36edeb11ccd7c31d3a89eb`.
- `outlier_dim = 2027` is present in that toml but is an UNVERIFIED LOCAL
  HYPOTHESIS, not a stated model property, not evidence, and not used by this
  gate. The checker confirms the line is present only to document that it is
  labeled unverified.
- No full checkpoint conversion parity is claimed. No weight tensor, engine run,
  graph execution, timing, speedup, tensor or logits parity, and no section-3
  item (b) closure is claimed. Full section-3 item (b) remains `NO_GO_BLOCKED`.
- NO SPEED CLAIM. The CycleAudit requirement `claim<=ci_low repeats>=20 loops=3`
  remains mandatory for any future number.

## What is checked

The checker loads the real `conversion/inkling2.py` from the checked root with
`importlib.util.spec_from_file_location` (never from a cache file) and builds a
minimal `Inkling2LoopModel` with `object.__new__`. There is NO monkeypatch: the
full real method chain `Inkling2LoopModel.set_gguf_parameters()` ->
`Inkling2Model.set_gguf_parameters()` -> `TextModel.set_gguf_parameters()` ->
`ModelBase.set_gguf_parameters()` executes. Every GGUF writer call is captured
by a recording stub that performs no IO. Instance attributes come from the
embedded real HF config: `hparams` (plus `conv_kernel_size` from
`sconv_kernel_size`), `is_swa`, `loop`, and `block_count`. `find_hparam` supports
the `optional=True` keyword used by `ModelBase`.

Two attributes are HARNESS PLACEHOLDERS, not checkpoint evidence:
`rope_parameters = {}` because the real config has no `rope_scaling` block, and
`ftype = LlamaFileType.MOSTLY_BF16`. The resulting `add_file_type` call is
recorded as data but is NOT gated, and the harness discloses this in every
summary. All other captured calls are frozen and gated.

A total of 37 calls are captured, in this exact order and with these values:

| Method | Value |
| --- | --- |
| `add_block_count` | 24 |
| `add_context_length` | 1048576 |
| `add_embedding_length` | 2304 |
| `add_feed_forward_length` | 1152 |
| `add_head_count` | `[24] * 24` |
| `add_head_count_kv` | `[8] * 24` |
| `add_layer_norm_rms_eps` | 1e-06 |
| `add_expert_count` | 128 |
| `add_expert_used_count` | 8 |
| `add_key_length` | 128 |
| `add_value_length` | 128 |
| `add_file_type` | `LlamaFileType.MOSTLY_BF16` (harness placeholder, not gated) |
| `add_vocab_size` | 201024 |
| `add_vocab_size_unpadded` | 200058 |
| `add_expert_feed_forward_length` | 1152 |
| `add_key_length_swa` | 128 |
| `add_value_length_swa` | 128 |
| `add_rope_dimension_count` | 0 |
| `add_sliding_window` | 1024 |
| `add_sliding_window_pattern` | `[False] * 24` |
| `add_shortconv_l_cache` | 4 |
| `add_expert_weights_scale` | 8.0 |
| `add_activation_situ_beta` | 4.0 |
| `add_activation_situ_linear_beta` | 25.0 |
| `add_attn_res_block_size` | 6 |
| `add_final_logit_softcapping` | 30.0 |
| `add_relative_length` | 16 |
| `add_relative_extent` | 1024 |
| `add_qk_clip` | 22.627416997969522 |
| `add_relative_clip` | 8.0 |
| `add_log_scale_floor` | 8192 |
| `add_log_scale_alpha` | 0.1 |
| `add_loop_start` | 6 |
| `add_loop_end` | 18 |
| `add_loop_count` | 3 |
| `add_loop_gate_rank` | 64 |
| `add_loop_varying` | False |

All 37 calls are frozen in `MOE_ROUTING_CONFIG.json` under `expected_calls` and
recorded in the summary under `captured_calls`. The full sequence must equal the
frozen sequence exactly, except that `add_file_type` is checked for name and
position only: a missing, extra, out-of-order or wrong-value gated call fails
closed.

The strict routing and loop subset is gated from the OBSERVED writer calls:
`add_expert_count = 128`, `add_expert_used_count = 8`,
`add_expert_feed_forward_length = 1152`, `add_expert_weights_scale = 8.0`,
`add_activation_situ_beta = 4.0`, `add_activation_situ_linear_beta = 25.0`,
`add_attn_res_block_size = 6`, `add_loop_start = 6`, `add_loop_end = 18`,
`add_loop_count = 3`, `add_loop_gate_rank = 64`, `add_loop_varying = False`.
`n_routed_experts = 128` and `num_experts_per_tok = 8` are additionally
cross-checked directly against the embedded real config as an independent
check. Values are compared with type discipline, so `False` does not pass as
`0`.

Live source is pinned by sha256 and eleven anchored needles in
`conversion/inkling2.py` (the four routing softcap/scale/block writes, the five
loop writes, the `n_routed_experts`/`num_experts_per_tok` validation line, and the
`loop_config` key-set validation). Dependency pins cover `conversion/base.py`,
`gguf-py/gguf/gguf_writer.py`, `gguf-py/gguf/constants.py`,
`tools/audit/OUTLIER_PREMISE.json`, and the loopkit toml.

## Gate behavior

The checker measures the committed summary digest before writing anything, then
writes a `NO_GO` sentinel summary atomically before running any checks. The
final verdict is written atomically via a same-directory temp file and
`os.replace`. It enforces the exact contract and summary top-level key sets, its
own pinned sha256, the embedded config byte count and digest, the parsed config
fields, all live source pins and anchored needles, the exact captured call
sequence and routing subset, the local toml values, scope flags, static
no-network and no-file-read-outside-allowlist self-checks, an AST allowlist of
its own file-read call sites, and the sha256 of the committed canonical summary.
INFO lines that assert parity or matching are emitted only when the corresponding
measured checks pass; a `NO_GO` run caused by a failed measurement reports
`FAILED` instead of claiming parity. On any non-canonical `--out` run, bootstrap
or otherwise, `committed_summary_digest` is computed against the canonical
summary bytes rather than the output path; only `committed_summary_authentic`
authenticates the committed canonical file. A bootstrap `--out` run is explicitly
labeled uncommitted and reports the digest as an unmeasured PASS; its exit 0 is
generation-only.

If every write primitive in the audit directory fails, the startup sentinel
cannot be placed and a stale PASS summary may remain readable on disk; the
checker still exits nonzero and the in-memory verdict is `NO_GO`, so only the
exit status is authoritative in that case. The same caveat applies to `--out`
runs: the sentinel and the final verdict go only to the requested output path.
The committed canonical summary is required by default; `--bootstrap` is an
explicit opt-in for first-time generation. A bootstrap run with a non-canonical
`--out` writes an explicitly labeled `BOOTSTRAP PASS (uncommitted)` summary whose
`summary_path` is the real output path; exit 0 there is generation-only and
verifies no committed digest. To regenerate the committed bytes, delete the
canonical summary and run `--bootstrap` with no `--out`, then confirm a default
run passes.

The canonical summary is both the authenticity pin and the sentinel target. If
the checker is killed between the sentinel write and the final atomic write, the
canonical file holds `NO_GO`; recovery is the deletion plus canonical
`--bootstrap` regeneration described above. Fail-closed, never silently
repaired.

Negative controls live in isolated temp trees only. They cover tampered config
bytes and digests, a wrong routing value in the contract, missing converter and
toml needles, tampered live converter/base/gguf_writer/constants/OUTLIER_PREMISE
and toml files, drifted pins, a deleted or tampered committed summary, a stale
seeded PASS, sentinel ordering, bootstrap scope, malformed and extra-key
contracts, fake converters that emit wrong or missing routing calls (including
wrong or missing `add_expert_count` and `add_expert_used_count`), all-writes-fail
and final-write-fail paths, and atomic write failure. The one real-tree test
saves and restores the canonical summary bytes exactly.

## Commands

From the fork root:

```
PYTHONPATH=.:gguf-py python3 tools/audit/check_moe_routing_config.py --root .
PYTHONPATH=.:gguf-py python3 -m pytest -q tools/audit/test_moe_routing_config.py
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit
```

First-time generation only (canonical summary absent), then confirm a default
run passes:

```
PYTHONPATH=.:gguf-py python3 tools/audit/check_moe_routing_config.py --root . --bootstrap
PYTHONPATH=.:gguf-py python3 tools/audit/check_moe_routing_config.py --root .
```

The generated summary is `tools/audit/M59_MOE_ROUTING_CONFIG_SUMMARY.json`.
Reruns are byte-identical. It records `verdict = PASS`, 29 of 29 checks passed,
37 captured calls, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_network_call = true`, `no_weights = true`,
`no_kaggle = true`, `file_type_is_harness_placeholder = true`,
`add_file_type_gated = false`, `outlier_dim_status =
UNVERIFIED_LOCAL_HYPOTHESIS`, and `item_b = NO_GO_BLOCKED`. No item (b) closure,
engine evidence, logits parity, full conversion parity, or speedup is implied.
