# M66 - all-core-layer conv/clip F32 export gate

NO SPEED CLAIM. Section 3 item (b) remains `NO_GO_BLOCKED` without a full
checkpoint conversion and an independent ModelOpt reference.

## Scope

This gate generalizes the M60 gate from core layer 6 to all 12 core loop layers
6..17. It covers 88 leading BF16 slices from the real
`thinkingmachines/Inkling-2-Mini` safetensors header:

- 10 normal layers (6,7,8,9,10,12,13,14,15,16) x 7 families = 70 slices.
- 2 attention-res boundary layers (11,17) x 9 families = 18 slices.

It is a storage/export byte-pass-through gate only. It does not convert a full
checkpoint, does not compare model tensors or logits, does not run an engine,
does not execute a graph, and does not time anything.

## Provenance

Source: `model-00001-of-00001.safetensors`, header sha256
`a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`, header
json length 148408, header bytes 148416, data base 148416, 1244 tensors.
The 88 slices were fetched once out of band with bounded HTTP range reads and
embedded as base64 in `CONV_CLIP_ALL.json`. The checker makes no network call,
opens no cached checkpoint, and decodes only embedded bytes. The checker's
`evidence:` INFO line records this out-of-band provenance claim from the
contract; the checker does not verify the fetch itself. The prepared
`conv_clip_slices.json` is not read by the checker; its name is a forbidden
token in the checker's static self-check.

## Families and transforms

Normal layers, per block N:

| family | source | emitted | transform |
| --- | --- | --- | --- |
| K_SCONV | `attn.k_sconv.weight` [1024,1,4] | `blk.N.attn_k_conv.weight` [1024,4] | squeeze dim 1 |
| Q_CLIP | `attn.q_l2_clip.scale` [24,128] | `blk.N.attn_q_clip.weight` [24,128] | none |
| REL_CLIP | `attn.rel_l2_clip.scale` [24,16] | `blk.N.attn_rel_clip.weight` [24,16] | none (768 leading bytes) |
| REL_BIAS | `attn.rel_logits_proj.proj` [16,1024] | `blk.N.attn_rel_bias.weight` [1024,16] | transpose |
| V_SCONV | `attn.v_sconv.weight` [1024,1,4] | `blk.N.attn_v_conv.weight` [1024,4] | squeeze dim 1 |
| ATTN_SCONV | `attn_sconv.weight` [2304,1,4] | `blk.N.attn_post_conv.weight` [2304,4] | squeeze dim 1 |
| MLP_SCONV | `mlp_sconv.weight` [2304,1,4] | `blk.N.ffn_post_conv.weight` [2304,4] | squeeze dim 1 |

Boundary layers 11 and 17 keep Q_CLIP, REL_CLIP, REL_BIAS, ATTN_SCONV,
MLP_SCONV and replace the plain short convs with four helpers:

| family | source | emitted | transform |
| --- | --- | --- | --- |
| K_STATIC | `attn.k_sconv.static_w` [4,1024] | `blk.N.attn_k_conv.weight` [1024,4] | flip(0).T |
| K_PROJ | `attn.k_sconv.weight_proj` [32,2304] | `blk.N.attn_k_conv_proj.weight` [32,2304] | none |
| V_STATIC | `attn.v_sconv.static_w` [4,1024] | `blk.N.attn_v_conv.weight` [1024,4] | flip(0).T |
| V_PROJ | `attn.v_sconv.weight_proj` [32,2304] | `blk.N.attn_v_conv_proj.weight` [32,2304] | none |

The leading 1024 BF16 bytes of a `static_w` slice are source row 0. After
`flip(0)` that row becomes row 3, and after transpose it becomes emitted
column 3. The gate checks the decoded values in column 3, not column 0; a
control test that flips the expectation back to column 0 fails closed.
The weight_proj leading bytes are checked at the flat output start.

## Force-quant token caveat

The live converter's `tensor_force_quant` returns the `F32` IntEnum member for
84 slices. For the four `weight_proj` slices the emitted name ends in
`_conv_proj.weight`, which misses the converter's `_conv.weight` suffix, so the
base implementation returns the Python bool `False` (integer value 0). The
contract records this per slice as `force_quant_expectation`: `F32_ENUM` or
`BASE_FALSE`. The checker enforces strict type identity for each declared
token: enum identity for `F32_ENUM` (rejecting `False` and `0` lookalikes) and
`quant is False` for `BASE_FALSE` (rejecting `0` and `F32`). The summary still
records integer value 0 for all 88 slices. This is an honest consequence of
the pinned converter; it is not an F32 enum claim for the proj helpers.

## Gate design

The checker reuses the M60 fail-closed structure:

- 297 explicit checks: 33 structural/live checks plus 3 per slice x 88 slices.
- `slice_coverage` pins the exact 88-slice key set and per-layer family counts;
  `m60_layer6_digest_overlap` reproduces the seven frozen M60 layer-6 digests
  inside the new contract. The four frozen M57 residual-query digests are not
  applicable to conv/clip slices; they are recorded as literal context pins in
  the tests only, and no M66 slice digest equals them.
- Contract top-level keys and summary top-level keys are exactly pinned.
- The checker's own sha256 is pinned in the contract; the contract sha256 and
  canonical summary sha256 are pinned again as literals in the tests.
- Live sha256 pins for `conversion/inkling2.py`, `conversion/base.py`,
  `tensor_mapping.py`, `constants.py`, `lazy.py` and `gguf_writer.py`.
- A 148-file transitive source snapshot of `conversion/` plus `gguf-py/gguf/`
  (excluding `__pycache__`) is pre-hashed before import. A `sys.meta_path`
  finder executes only those immutable bytes, writes no bytecode, reads no
  `.pyc`, and refuses unpinned modules. External imports are preloaded only
  after integrity checks pass.
- Security-relevant hashlib/json/os/path callables are bound before external
  code runs; builtins and the pinned set of security-relevant module globals
  are snapshotted and restored after import (other module constants are not).
  Verdict and summary builders are bound before import. `summary_shape`
  re-derives verdict, blocker and counts from the trusted checks, and
  `verdict_integrity` fails closed on mismatch.
- Static no-network/no-probe-read AST self-checks plus a file-read allowlist.
  A `NO_GO` sentinel is written at startup; the final write is atomic via
  `os.replace`. On `NO_GO` runs the INFO lines explicitly say `NOT MEASURED`
  for provenance, BF16 decode and bit-exactness, and zero `differing_bytes`
  values are structural placeholders rather than a measurement; only the
  checks dict and exit status are authoritative. A canonical summary is
  mandatory by default; the default-off `--bootstrap` flag writes only to
  `--out` and skips the committed-file presence check, but the canonical
  summary digest is still verified.
- For each slice: real `filter_tensors`, `TensorNameMap.get_name` with the
  M60 try-suffix tuple, strict force-quant token, real `modify_tensors` on a
  declared-shape full tensor with deterministic nonzero tail, two independent
  BF16 decoders (torch and pure python `code << 16`), finite-value checks, zero
  differing bytes, and the family-specific transform assertion.

## Summary

`M66_CONV_CLIP_ALL_SUMMARY.json` records verdict PASS, blocker empty, all 297
checks true, 88 emitted names/shapes/force-quants, zero differing bytes per
slice, `speed_claim: null`, `full_checkpoint: false`, `no_engine_run: true`,
`no_graph_execution: true`, `no_timing: true`, and `item_b: NO_GO_BLOCKED`.

Any future speed number requires CycleAudit with `claim <= ci_low`, at least
20 repeats, and 3 loops. No speed number is claimed here.

## Validation

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_conv_clip_all.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_conv_clip_all.py
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit
git diff --check
```

The test file uses isolated temporary trees for every negative control and
never writes the real tree. Controls cover tampered slice blobs, tampered
dependency pins, forged converter `.pyc` (canonical run stays PASS and the
payload never executes), tampered and empty committed summaries, seeded stale
PASS overwrite, missing converter/tensor-map needles, extra unpinned `.py`,
bool/int force-quant lookalikes, TOCTOU source rewrite, and the static-w
column-3 expectation flip.
