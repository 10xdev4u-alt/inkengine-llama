# M65 All-Residual-Query-Bank Export Gate

Offline, fail-closed, bit-exact converter export gate for all 48 real F32
residual-query banks that carry cross-layer pass state into the three-pass
looped graph. This generalizes M57, which checked only four leading slices.

## Scope, stated plainly

PASS means exactly this bounded claim:

- 23 `attn_res.attn_queries.i` banks (`i = 0..22`), 24
  `attn_res.mlp_queries.i` banks (`i = 0..23`), and the single
  `attn_res.output_query` bank were fetched out of band from
  `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors`.
- For each bank, the real `filter_tensors` result, the real
  `TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(...) + ".weight"` result,
  a strict `GGMLQuantizationType.F32` from `tensor_force_quant`, and the real
  `modify_tensors` output on a full tensor of the declared HF shape are verified.
- The full tensor's leading 1024 bytes are the real F32 slice; the tail is
  deterministic nonzero filler. The emitted name, shape, dtype and leading 1024
  bytes must match, and the whole emitted tensor must be a byte-for-byte
  pass-through of the input.
- Independent `torch.frombuffer` F32 interpretation and pure-python
  `struct.unpack('<256f')` / `struct.pack` round-trips both reproduce the 1024
  real bytes with 0 differing bytes and 256 finite values per slice.

PASS does NOT mean:

- full-checkpoint conversion parity, full-tensor conversion parity, tensor parity,
  logits parity, or model-output parity;
- an engine run, graph execution, or looped-graph behavior of any kind;
- timing measurements or any speed claim;
- closure of section-3 item (b), which stays `NO_GO_BLOCKED` without a full
  checkpoint and an independent ModelOpt reference.

NO SPEED CLAIM. The CycleAudit requirement `claim<=ci_low repeats>=20 loops=3`
remains mandatory for any future number.

## Frozen provenance

The checkpoint header bytes 0-148415 were fetched once out of band: header
sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`,
header length 148408, data base offset 148416, 1244 tensors, 1245 JSON keys.
Every embedded blob is the leading 1024 bytes (256 F32 values) of its source
tensor. Absolute starts are `data_base_offset + data_offsets[0]`.

The four M57 cross-check digests are reproduced from the embedded M65 blobs:

| M57 slice | M65 slice | sha256 |
| --- | --- | --- |
| `attn22` | `attn_22` | `bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff` |
| `attn6` | `attn_06` | `a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37` |
| `mlp6` | `mlp_06` | `98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4` |
| `outq` | `outq` | `9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411` |

Four `attn_queries` banks (`i = 4, 10, 16, 22`) have HF shape `[3,2304]` and map
to blocks 5, 11, 17 and 23; the other 44 banks have shape `[2304]`. The +1 block
shift for `attn_queries.i` is exercised by all 23 attention banks.

## Checker design

`check_res_query_all.py` is stdlib-plus-torch, offline, and fail-closed.
`--root` selects the repo, while `--bootstrap` and `--out` are opt-in and default
off. It writes a `NO_GO` sentinel before checks, then writes the final summary
atomically via a same-directory temp file and `os.replace`.

The checker verifies the exact contract key set, its own pinned sha256, all 48
embedded blob digests and lengths, slice identity (unique, non-overlapping
offsets), M57 cross-check identity, header provenance, 148 pinned transitive
Python sources, live source hashes and anchored converter needles, static
no-network/no-cache guards and an AST file-read allowlist, and the committed
summary sha256. The expected summary digest is a literal in the checker and in
the tests, not in the contract. The contract's `checker_sha256` is compared with
the on-disk checker; it is NOT an immutable anchor, because anyone able to edit
the checker could also edit the contract. A coordinated checker-plus-contract
edit is detected only by the independent literal pins in
`test_res_query_all.py`, so CI must run the pytest suite and not just the
checker CLI.

External modules are imported only after every integrity check passes. The
converter and gguf modules are compiled from an immutable pre-hashed source
snapshot under a private `_m65_conv_` package prefix, with `sys.dont_write_bytecode`
and a private `sys.pycache_prefix`; no disk `.py` or forged `.pyc` is read at use
time. Security-relevant `hashlib`, `json` and `os` callables are bound locally,
and builtins plus a curated set of trusted module globals are restored after
the import; that curated restore is defense in depth, not a guarantee that
every module global is reset.

Aggregate `all_slices_bit_exact` is an AND over all 48 per-slice checks plus
zero differing bytes and 12288 finite values, so a missing or skipped slice
cannot pass. Summary shape is re-derived from the checks dict, and a final
`verdict_integrity` check rejects any mismatch between the checks and the
written verdict, blocker and counts. A NO_GO run reports only measured outcomes;
it never claims converter parity or a passing digest.

## Commands

From the fork root:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_res_query_all.py --root .
PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit/test_res_query_all.py
git diff --check
```

First-time generation only, with the output copied into place afterwards:

```
PYTHONPATH=../loopkit/src:gguf-py python3 tools/audit/check_res_query_all.py --root . --bootstrap --out /tmp/m65-summary.json
cp /tmp/m65-summary.json tools/audit/M65_RES_QUERY_ALL_SUMMARY.json
```

A noncanonical `--out --bootstrap` PASS is generation-only: it does not verify a
committed digest and must not be reported as a canonical gate result. The
committed canonical summary was generated with `--bootstrap` at the canonical
path and then confirmed byte-identical on a default run.

If every write primitive fails, the checker cannot rewrite a stale summary on
disk; it returns NO_GO, exits nonzero and warns. In that pathological case only
the exit status is authoritative, not any stale file on disk.

The generated summary `tools/audit/M65_RES_QUERY_ALL_SUMMARY.json` records
`verdict = PASS`, 82/82 checks passed, 48/48 slice checks passed, 0 differing
bytes, 12288 finite values, `speed_claim = null`, `full_checkpoint = false`,
`no_engine_run = true`, `no_graph_execution = true`, `no_timing = true`, and
`item_b = NO_GO_BLOCKED`. No item (b) closure, engine evidence, logits parity,
or speedup is implied.
