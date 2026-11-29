# M60 Real-Weight F32-Forced Attention Helper Export Gate

Offline, fail-closed converter gate for seven bounded real BF16 slices of the
F32-forced attention helper families on core layer 6. This is the next bounded
slice of section-3 item (b) "real-weight conversion parity": short convs, post
convs, clip scales and the rel logits bias where the 3-pass loop graph and the
union-resident MoE routing apply.

## Scope, stated plainly

- `real_weight_slice = true`: seven bounded leading slices were fetched out of
  band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
  They are BF16 bytes from `model.llm.layers.6.*`. The checker decodes only the
  embedded bytes and never makes a network call or opens a cached checkpoint.
- PASS means byte-exact converter naming, force-quant selection and F32 byte
  pass-through on THESE BOUNDED REAL SLICES ONLY. It does not mean a full
  checkpoint was converted.
- `full_checkpoint = false`: no full checkpoint was converted, and no full
  checkpoint parity is claimed.
- `no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`,
  `speed_claim = null`.
- No tensor parity, logits parity, model output parity, or speedup is claimed.
- Full section-3 item (b) stays `NO_GO_BLOCKED` without a full checkpoint and an
  independent ModelOpt reference. This gate does not execute the 3-pass looped
  graph and does not exercise MoE routing at runtime.
- NO SPEED CLAIM. CycleAudit `claim<=ci_low repeats>=20 loops=3` remains
  mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band:

- header bytes: 148416, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
- header length 148408, data base offset 148416, 1244 tensors in the header.

All seven slices are the leading BF16 values of their tensor. Each absolute
start is `data_base_offset + data_offsets[0]`.

| Slice | Source tensor | Declared shape | Emitted shape | transform | data_offsets | Absolute start | BF16 sha256 | Emitted GGUF name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `k_sconv` | `model.llm.layers.6.attn.k_sconv.weight` | [1024,1,4] | [1024,4] | squeeze dim 1 | [2070077088,2070078112] | 2070225504 | `dc968c796a580ea4ef3220505558b685818968ccebb1e93b42b9a5724dc7067f` | `blk.6.attn_k_conv.weight` |
| `q_clip` | `model.llm.layers.6.attn.q_l2_clip.scale` | [24,128] | [24,128] | none | [2070085280,2070086304] | 2070233696 | `89876a5131d2b15674c1413dfdaac7b1a4d78eb9de9b88646812a9a9c74e9f54` | `blk.6.attn_q_clip.weight` |
| `rel_clip` | `model.llm.layers.6.attn.rel_l2_clip.scale` | [24,16] | [24,16] | none | [2070091424,2070092192] | 2070239840 | `40eb8018890bf65dd5ee210ae129cda9682e92da6f09c5b8ff1814501fbe28db` | `blk.6.attn_rel_clip.weight` |
| `rel_bias` | `model.llm.layers.6.attn.rel_logits_proj.proj` | [16,1024] | [1024,16] | transpose | [2070092192,2070093216] | 2070240608 | `0f960b12df995f228c927fc97d29c067cfee55035e3d86dd61eb28e47b65d4fc` | `blk.6.attn_rel_bias.weight` |
| `v_sconv` | `model.llm.layers.6.attn.v_sconv.weight` | [1024,1,4] | [1024,4] | squeeze dim 1 | [2070124960,2070125984] | 2070273376 | `f0c030b5b744cafacc5d8dd83e73f5d735fb868e0b4aae6042721f8c49ed499b` | `blk.6.attn_v_conv.weight` |
| `attn_sconv` | `model.llm.layers.6.attn_sconv.weight` | [2304,1,4] | [2304,4] | squeeze dim 1 | [2109655968,2109656992] | 2109804384 | `adfe9a5887b5125f77360863c553a0721d18e6aa46166a3d0d7e62bede34cd14` | `blk.6.attn_post_conv.weight` |
| `mlp_sconv` | `model.llm.layers.6.mlp_sconv.weight` | [2304,1,4] | [2304,4] | squeeze dim 1 | [2114987424,2114988448] | 2115135840 | `04a5edd6833f6d63b30fbb5864c183db5ebbcc28b07fa1e1b71158e902e61197` | `blk.6.ffn_post_conv.weight` |

Only the leading BF16 bytes of each tensor are embedded as base64 in
`CONV_CLIP_F32.json`: 1024 bytes (512 values) per slice except `rel_clip`,
which is 768 bytes (384 values).

## What is checked

The checker loads `conversion/inkling2.py` as a real package module under an
`_m60_conv_` package prefix. Seven anchored converter needles pin the name
normalization, the F32 force-quant suffix set
(`_conv.weight`, `_clip.weight`, `_res_query.weight`, `attn_rel_bias.weight`),
the `sconv.weight` squeeze and the `rel_logits_proj.proj` transpose. Seven
anchored tensor-map needles pin the seven source entries and the pinned
`try_suffixes` tuple is `(".weight", ".bias", ".scale", ".proj")`. The checker
then, for each of the seven slices:

1. Calls the real `Inkling2LoopModel.filter_tensors((raw_name, lambda: None))`
   and requires the frozen filtered name.
2. Calls the real
   `TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(filtered,
   try_suffixes=(".weight", ".bias", ".scale", ".proj"))` and requires the
   frozen emitted name, appending `.weight` where the map returns a bare
   parameter name.
3. Calls `tensor_force_quant(raw_name, emitted_name, bid=6, n_dims=2)` on a
   minimal live instance built with `object.__new__(cls)` and requires
   `GGMLQuantizationType.F32` (integer 0).
4. Builds a full F32 tensor of the declared shape using a deterministic
   `arange` pattern, writes the independently decoded real BF16 values into the
   flat start, and calls the real `modify_tensors`. It requires exactly one
   emitted pair with the mapped name, F32 dtype, the expected output shape, and
   byte-exact values. For the squeeze and no-op families the emitted bytes must
   equal the input bytes and the leading decoded slice. For `rel_bias` the
   emitted tensor must equal the full input transpose and the decoded slice
   must appear in emitted column 0, while the flat leading bytes must differ.

For bit-exactness, each slice is decoded two ways:

1. `torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().numpy().tobytes()`.
2. An independent pure-python decode: `struct.unpack` of 16-bit codes followed
   by `struct.pack("<I", code << 16)`, with no torch and no gguf imports.

Both decoders must agree byte-for-byte, the decoded F32 length must equal the
value count times four, all values must be finite, and the raw BF16 digest must
match the pin. The differing-byte metric compares only like-sized decoded F32
buffers (512 values = 2048 bytes per slice, 384 values = 1536 bytes for
`rel_clip`); raw BF16 buffers are never compared to F32 buffers. Differing bytes
are 0 for every slice. This is a byte pass-through and storage-precision check
only. It does not imply full-tensor conversion, model output, graph execution,
or runtime parity.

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
embedded blob digests and lengths, slice identity and transforms, header
provenance, live converter and dependency hashes, converter and tensor-map
needles, all four real converter API results across seven slices, both BF16
decoders, finite values, scope flags, static no-network and no-probe-read
self-checks, summary shape, and the sha256 of the committed canonical summary.
The expected summary digest is pinned as a literal in the checker and in the
tests, not in the contract, so the pin cannot circularly depend on the contract
digest.

External code is imported only after every integrity check it depends on is
True: frozen contract, checker self-hash, converter/base/tensor-map/constants/
lazy live hashes, dependency and tensor-map pins, converter and tensor-map
needles, committed-summary authenticity, and `transitive_source_pins`. The
transitive pin freezes the exact set of 148 Python files under `conversion/` and
`gguf-py/gguf/` (excluding `__pycache__`) with a sha256 for each; a missing,
added, or changed file fails the gate before any external module is executed.
If any gate check fails, no external module is imported and all live checks stay
False. The checker binds its verdict and summary builders to local callables
before any import, snapshots `vars(builtins)` and its own helper globals at
startup, restores both immediately after the gated import and again before
final verdict assembly, then re-derives the verdict, blocker and counts from the
final trusted checks dict and fails closed on any mismatch. After the pin check
passes, all 148 pinned source files are read into one immutable absolute-path
to bytes mapping. The converter is compiled and executed from that mapping, and
a `sys.meta_path` finder serves every pinned transitive module from the same
mapping; it never reads disk, never reads `.pyc`, and refuses any module that is
not pinned unless it was a standard-library or third-party module already in
`sys.modules` before the finder was installed. This closes the time-of-check/
time-of-use window in which a symlink or file could be swapped after hashing.
`hashlib.sha256`, `json.loads/dumps`, `os.replace` and the path read/write
helpers used by the integrity and verdict code are bound to local callables at
startup, so a patch applied by imported code cannot falsify a measurement. The
static `.pyc` and forbidden-read guards remain. The summary records the measured
live converter sha256, not just the pin.

The committed canonical summary is required by default: if it is absent or
does not match the pin, `committed_summary_authentic` fails and the verdict is
NO_GO. Only the explicit `--bootstrap` opt-in permits a missing canonical
summary for first-time generation. The bootstrap run writes to `--out`, reports
the canonical `summary_path` in the summary, and records the bootstrap lineage
in `info`. Its exit 0 is generation-only and must not be mistaken for a PASS of
the committed summary. Default runs never need or use the flag.

Negative controls in isolated temp trees cover tampered base64 bytes and
digests for every slice, wrong mapped/filtered names, wrong declared and output
shapes, wrong transform, wrong offset and absolute start, changed source tensor,
missing or drifted converter needles and hashes, missing tensor-map needle,
wrong try-suffix tuple, drifted or tampered gguf dependency pins, a tampered
committed summary, a drifted summary pin, seeded stale PASS overwrite,
all-writes-fail and final-write-fail paths, sentinel-before-checks ordering,
malformed and missing contracts, a missing canonical summary (default OFF),
bootstrap generation of byte-identical summary output, decoder/passthrough/
finite/quant failures, byte flips in both the slice and rel-bias tail, and
atomic write failure. Two hostile-code controls append a verdict-forging
monkeypatch to the converter and plant forged `.pyc` files for the converter and
for `tensor_mapping.py`; each is checked both on a canonical run and with a
seeded stale PASS, and neither may produce a payload marker. Three transitive
controls patch `utility.py` builtins, add an unexpected `.py` file under
`gguf-py/gguf/`, and drift a transitive hash; all must return NO_GO before any
payload runs. A further control patches `all` and `sorted` around the run and
requires the verdict to remain NO_GO with builtins restored. Two snapshot
controls mutate the converter on disk after the snapshot is taken and require
the loader to serve the original bytes, and require the finder to refuse an
unpinned module. A white-box control forces the gate open and has imported code
patch `hashlib.sha256`; the verdict must stay NO_GO and the trusted digest
measurement must be unchanged. No test writes the real tree; real tree
assertions are read-only. If the filesystem refuses every write primitive, the checker cannot
rewrite a stale summary on disk; it instead returns NO_GO, exits nonzero and
prints a loud `stale_summary_cleanup_failed` warning. In that pathological case
consumers must trust the exit status, not the stale file.

Commands from the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_conv_clip_f32.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_conv_clip_f32.py
```

First-time generation only (canonical summary absent), with the output copied
into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_conv_clip_f32.py --root . --bootstrap --out /tmp/m60-summary.json
cp /tmp/m60-summary.json tools/audit/M60_CONV_CLIP_F32_SUMMARY.json
```

The generated summary is `tools/audit/M60_CONV_CLIP_F32_SUMMARY.json`.
Reruns are byte-identical. The summary records `verdict = PASS`, 52 of 52 checks
passed, all seven `differing_bytes` entries at 0, the exact emitted names,
shapes and force-quant values, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
