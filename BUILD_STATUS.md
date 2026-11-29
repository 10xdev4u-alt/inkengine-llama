# Fork build status — verified on Kaggle CPUs (2026-11-24)

Kernel `jprinceraj/inkengine-fork-build`, fork `main` @ `646c1a5`, GCC 13.3,
CMake with `GGML_CUDA=OFF`, `LLAMA_BUILD_TESTS=OFF`, `LLAMA_CURL=OFF`.

| Check | Result |
|---|---|
| Clone `-b main` and component presence | PASS |
| CMake configure + build target `llama-cli` | **BUILD OK** |
| `llama-cli --version` | `1.0.0-dev (build 1, commit 646c1a5)` |
| `tools/roret` ctest | PASS (1/1 ctest: test_union_cache) |
| `tools/pibs` ctest | rc 0 |
| `tools/odsl` ctest | rc 0 |
| Overall kernel | **COMPLETE / KAGGLE FORK BUILD PASS** |

Fixes required along the way (all committed):
- kernel cloned upstream default branch `master` instead of our `main` → `-b main`;
- ODSL depended on the sibling `inkengine` repo → LUT and vectors vendored here;
- upstream `*.bin` ignore hid the vectors → force-added; local build dirs untracked.

`tools/roret/test_union_cache.cpp` is now compiled and registered with ctest:
clean default and Release builds both report 1/1 real test, and `-UNDEBUG`
keeps its `assert()` calls active in Release (Release would otherwise define
`NDEBUG` and silently disable the test oracle).

The fork is buildable and all loop-specific prototypes are independently
verifiable on a fresh machine. No speedup is claimed yet; see each tool's
RESULTS.md for the honest numeric models.

## Re-verified 2026-11-24 (kernel v6, HEAD 149a963)

- Full `llama-cli` build: OK
- roret / pibs / odsl ctest: rc 0 each
- audit fixture + gate verifier: 13 passed in 10.30s
- Overall: **COMPLETE / KAGGLE FORK BUILD PASS**
- Note: audit tests require loopkit cloned at `/tmp/loopkit/src`; the kernel now does that.

## Local re-verification 2026-11-25 (M4 increment, branch `main`)

- Full `GGML_CUDA=OFF` `llama-cli` build: OK (100%).
- roret ctest: **2/2** (`test_union_cache`, `test_roret_tile_bitexact`); pibs 1/1; odsl 1/1.
- audit pytest: 13 passed. Standalone bit-exact tests clean under C++17 and C++20 with `-Werror`.
- `tools/roret/test_roret_tile_bitexact.cpp` exercises the real LRU planner and real
  RORET header on synthetic tiles: 24 configs, 0 differing bytes. Host/tile-level
  parity only; engine-level `ffn_moe_*`/logits parity remains NO_GO (see
  `tools/roret/BITEXACT_REPORT.md`). No speed claim.

## M24/M25 re-verification 2026-11-28 (branch main)

- Gate: `claim=1.0`, `ci_low=0.9977116162363447`,
  `ci_high=0.9999835093546772`, point-estimate ratio `0.9999176055055583`,
  `claim_valid=false`, gate exit 1, verdict `NO_CLAIM`. Notebook
  `overall_verdict=PASS` means gate integrity only, NOT a speed claim.
- No speed number is supported: the whole 95% interval is below 1.0 on the
  synthetic 16-token fixture, scoped to a fixed-seed random-weight fixture, not
  a real model. This is a NO SPEED CLAIM state; the point estimate must NOT be
  published as a speed number.
- Evidence: `tools/roret/M24_CYCLE_AUDIT.md` and
  `tools/roret/kaggle-cycle-audit/M24_SUMMARY.json`.
- Local tests on 2026-11-28: ctest roret 10/10, pibs 2/2, odsl 1/1; audit
  pytest 17 passed; loopkit fast pytest 40 passed, 1 deselected.

## M26 re-verification 2026-11-28 (branch main)

- New default-off raw intermediate-tensor dump in `common/debug.cpp`, gated by
  `LLAMA_DUMP_TENSORS_DIR` plus an explicit `--tensor-filter`; no `src/` edit.
- New `tools/roret/check_intermediate_parity.py` and report
  `tools/roret/M26_INTERMEDIATE_PARITY.md`.
- Incremental `GGML_CUDA=OFF` `LLAMA_RORET_CPU_TEST=ON` `llama-debug` rebuild:
  exit 0, no warnings.
- CPU-test parity: 40 tensors per cpu_share, 30080 bytes compared, 0 differing
  bytes at both 0.0 and 1.0; hook ABSENT off / ACTIVE on; both exits 0; verdict
  PASS at CPU-test scope only. Three fail-closed negative controls returned 1
  (empty stub, nonzero-exit stub, deliberately wrong expected-name set).
- Post-review hardening: exact expected tensor-name set and equal occurrence
  counts required in both phases, stale dump dir removal is strict, `.bin`
  sizes are checked against manifest `nbytes`, and C++ write failures are
  logged and skip the manifest row. Re-run after hardening: still PASS with the
  same 40/30080/0 figures.
- Local tests this pass: ctest roret 10/10, pibs 2/2, odsl 1/1; audit pytest 17
  passed; loopkit fast pytest 41 passed.
- No GPU run, no real weights, no speed claim; GPU intermediate parity remains
  unmeasured. Any future number still needs CycleAudit `claim <= ci_low`,
  `repeats >= 20`, `loops = 3`.

## M27 re-verification 2026-11-28 (Kaggle 2xT4, branch main)

- Engine-level intermediate per-pass MoE tensor parity (RORET off vs on) now
  measured on device: `cpu_share` 0.0 and 1.0 each give 40 tensors, 30080 bytes
  compared, 0 differing bytes; hook ABSENT off / ACTIVE on; harness exit 0.
- Kernel `jprinceraj/inkengine-cuda-intermediate-parity` v1 COMPLETE; clone
  `-b main` HEAD `6353cf4`, CUDA configure with `-DGGML_CUDA_NO_VMM=ON` exit 0,
  `llama-debug` build exit 0, fixture sha256 matches the frozen value.
- `tools/roret/kaggle-intermediate-parity/M27_SUMMARY.json`:
  `overall_verdict=PASS`, blocker empty, 20/20 gate keys true.
- The harness `--ngl`/`--threads` flags are default-off; the CPU-test command
  is unchanged and its parity regression still passes 40/30080/0 both shares.
- Local suites this pass: ctest roret 10/10, pibs 2/2, odsl 1/1; audit pytest
  17 passed; loopkit fast pytest 40 passed, 1 deselected.
- Correctness scope only. No real weights, no timing. NO SPEED CLAIM; any future
  number still requires CycleAudit `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M28 real-weight parity readiness gate (branch main)

- No real weights are held (roadmap constraint 2), so the only honest local
  result is NO_GO. The gate refuses to classify the frozen synthetic fixture
  as real and does not run the engine when classification fails.
- Added `tools/roret/check_real_weight_parity.py`: fail-closed classification
  from attestation, existence, sha256, size, architecture and expert_count,
  plus reuse of the M26/M27 `compare_share` harness for OFF/ON raw byte parity.
  The verdict is written to `M28_REAL_WEIGHT_SUMMARY.json`; exit 0 only on PASS.
- Added `tools/audit/test_real_weight_gate.py` (pure-function tests), and
  `tools/roret/REAL_WEIGHT_PARITY.md` with the command and metadata-derived
  `--expect-names` recipe for when a real Inkling2 GGUF exists.
- Local smoke check on the frozen synthetic fixture with attestation: exit 1,
  weights_class `synthetic_or_unknown`, two blockers (frozen sha, size),
  no engine run. Local suite: `tools/audit` pytest 29 passed (17 existing plus
  12 new). No `src/` edit, no Kaggle kernel, no speed claim.

## M29 upstream loop-contract parity (branch main)

- First unchecked cheap-verification experiment in `loopkit/docs/INKLING_INTEGRATION.md`
  section 4 item 1, now executable offline via `tools/audit/check_upstream_loop_contract.py`.
- Frozen facts in `tools/audit/UPSTREAM_LOOP_CONTRACT.json` (upstream raw
  `constants.py` sha256 `d904f1dc06317f950c51f82425593790e6bc0f6179b9f6c7b2861ba4c8420bfb`,
  `inkling2-loop.cpp` sha256
  `b5983c6ef955b54d35187933fb0295988997385a12d608c762eb67d06b473772`).
- Checker exit 0, verdict PASS, 10/10 checks: arch string `inkling2_loop`;
  47 tensor names identical to upstream; 5 `LLM_KV_LOOP_*` keys; slot formula
  `n_phys + (size_t) (n_passes - 1)*(core_end - core_start)`; fork arch int 179
  and 5 additive/default-off RORET wiring markers. Upstream arch int 181 is
  recorded as benign version drift (INFO only).
- `M29_UPSTREAM_CONTRACT_SUMMARY.json` sha256
  `d2df484e02cf2feb471968f3d8d6dd2e47251d5c218907b030851c9c8cac00a2`;
  `speed_claim: null`, note "contract parity only, no timing".
- Independent review (0 CRITICAL/HIGH, 1 MEDIUM) hardening: extraction errors
  now force a written NO_GO summary instead of leaving a stale PASS artifact;
  regression test added. Five fail-closed negative controls verified.
- Local tests this pass: new audit tests 20 passed, full `tools/audit` 66 passed,
  loopkit fast pytest 40 passed 1 deselected, 5 standalone C++ RORET tests
  compiled under C++17 `-Werror -UNDEBUG` and ran rc 0. No `src/` or CMake edit,
  so no engine rebuild was needed. No Kaggle kernel, no speed claim.

## M30 rank-64 gate semantics gate (branch main)

- Roadmap section 4 item 2 (next unchecked after M29): the upstream graph uses
  rank-64 per-channel gain/forget controllers, not the local scalar `gamma`.
- New `tools/audit/check_gate_semantics.py` mirrors the exact op sequence at
  `src/models/inkling2.cpp:236-244` and writes
  `tools/audit/M30_GATE_SEMANTICS_SUMMARY.json`: verdict PASS, 23/23 boolean
  checks PASS, blocker empty, `speed_claim: null`, note "gate semantics only,
  no timing". Fails closed on tampered facts, marker needles, op sequence,
  ctrl tensors or live `src/` sha256; stale PASS summaries are overwritten.
- Fixed-seed synthetic instance: best scalar gamma 0.349170 leaves max abs gap
  3.013654 (tol 0.010000); zero controller weights give `out == cur` exactly.
  This is one small synthetic case, not a universal proof, no weights, no graph
  execution and no timing.
- Local tests this pass: new audit suite 23 passed, full `tools/audit` 89 passed,
  ASCII-only new files, `git diff --check` clean. No `src/` or CMake edit, no
  engine rebuild, no Kaggle kernel, NO SPEED CLAIM.

## M31 loop-boundary metadata gate (branch main)

- Roadmap section 4 item 3 (next unchecked after M30). Reconciled primary-source
  boundaries are now executable: `core_start=6`, `core_end=18` (exclusive), so the
  loop core is layers 6..17 (12 layers), prelude 0..5, coda 18..23, and
  `n_slot = 24 + 2*12 = 48`.
- New `tools/audit/check_loop_boundaries.py` with frozen facts in
  `LOOP_BOUNDARIES.json`, tests, report `LOOP_BOUNDARIES.md`, and generated
  `M31_LOOP_BOUNDARIES_SUMMARY.json`: verdict PASS, 22/22 checks true, blocker
  empty, `speed_claim: null`, note "loop boundary contract only, no timing".
- Five live source hashes are gated (format facts doc, converter, tensor mapping,
  loop graph source, GGUF constants); failure of any extraction, needle, hash or
  stale-doc check forces NO_GO and overwrites the summary instead of leaving a
  stale PASS. Independent review found one HIGH (en-dash/line-wrap fail-open in
  the stale-phrase check) and one LOW (`12x3=48` shorthand); both fixed, and the
  original `git show HEAD` wording is now caught by the gate.
- Corrected the stale section 4 premises in both `loopkit/docs/ENGINE_SPEC.md` and
  `inkengine/docs/ENGINE_SPEC.md` (byte-identical, sha256
  `6557926f895811e326c1d64ce635b4721470dac3c9d423dc80a07eb616737d7d`); changed
  lines ASCII-only, `git diff --check` clean in all three repos.
- Local tests this pass: checker exit 0, `tools/audit` pytest 112 passed, loopkit
  fast pytest 40 passed 1 deselected. No `src/` or CMake edit, no engine rebuild,
  no Kaggle kernel. Metadata/contract scope only: no weights, no graph execution,
  no timing, NO SPEED CLAIM. Any future number still needs CycleAudit
  `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M32 pass-indexed KV slot gate (branch main)

- Roadmap section 4 item 5 (next unchecked cheap-verification item). New offline,
  fail-closed gate `tools/audit/check_pass_indexed_kv.py` with frozen facts in
  `tools/audit/PASS_INDEXED_KV.json`, report `PASS_INDEXED_KV.md` and generated
  `M32_PASS_INDEXED_KV_SUMMARY.json`: verdict PASS, blocker empty, 27/27 checks true,
  `speed_claim: null`, note "pass-indexed KV slot contract only, no timing".
- Frozen facts: `n_phys=24`, `n_passes=3`, `core_start=6`, `core_end=18`, `n_slot=48`,
  `n_ctrl=4=LOOP_CTRL_COUNT`; the three live formula strings and 19 source needles
  are frozen too. Derived slot map has 36 entries: pass 0 il=ip=6..17, pass 1 il=24..35,
  pass 2 il=36..47, all distinct and inverted by `layer_phys(il)`. Coda slots 18..23
  and prelude slots 0..5 are each used once, so 48 applications fill 48 slots.
  RORET routing is keyed by `(roret_il=ip, roret_pass=pass)`, not by the cache slot.
- Three gated source hashes (frozen equals live): `conversion/inkling2.py` sha256
  `aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`,
  `src/models/inkling2-loop.cpp` sha256
  `a3fb8b2d6883a1977a283e2769f738273d45321fd612fbe4949fbcec0df0dfab`,
  `src/models/inkling2.cpp` sha256
  `c5b543ad965857efd7f9818d42d1f7a418954758b75ec68c82485ffbd341225f`.
- Checker exit 0. Fail-closed on any frozen fact/needle/hash mutation, malformed JSON,
  missing source or extraction exception; a pre-seeded stale PASS is always overwritten.
- Local tests this pass: new audit suite 69 passed, full `tools/audit` 181 passed,
  loopkit fast pytest 40 passed 1 deselected, `git diff --check` clean, all new files
  ASCII-only. No `src/` or CMake edit, no engine rebuild, no Kaggle kernel.
  Contract/metadata scope only: no weights, no graph execution, no timing, NO SPEED CLAIM.
  Any future number still needs CycleAudit `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M33 quant-layout and Unsloth quant contract gate (branch main)

- Roadmap section 4 item 6 (next unchecked cheap-verification item after M32;
  item 4 stays blocked without weights or hosted inference). New offline,
  fail-closed gate `tools/audit/check_quant_layout.py` with frozen facts in
  `QUANT_LAYOUT.json`, report `QUANT_LAYOUT.md` and generated
  `M33_QUANT_LAYOUT_SUMMARY.json`: verdict PASS, 28/28 checks true, blocker
  empty, `speed_claim: null`, note "quant layout and Unsloth quant contract
  only, no timing". Checker exit 0; no network calls from the checker.
- Frozen converter semantics from `conversion/inkling2.py` (sha256
  `aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`): NVFP4
  dequant groups a flat 16 per row with E4M3 block scales and FP32
  amax/outer-scale denominator (`scheme nvfp4_nearest`, `weight_scale_format
  amax_denominator`); MXFP8 groups a flat 32 per row with UE8M0 scales and must
  not carry amax/denominator (`scheme mxfp8_nearest`). Divisibility and
  stored-block guards are frozen as 17 needle groups.
- One bounded HTTP range probe (bytes 0-16777215) of
  `unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ1_S.gguf`, first-16MiB sha256
  `87dfcdffd5f422312d54bbe180317dbab93d88a37a8bc0141125ddc8e731ba76`, GGUF v3,
  744 tensors, 63 KVs: `general.architecture inkling2_loop`, `general.file_type
  24` (MOSTLY_IQ1_S except 1d tensors), 156 loop tensors with F32 rank-64
  controllers, expert weights IQ1_S / Q2_0, not native NVFP4/MXFP8. The checker
  never re-fetches.
- OPEN finding recorded, not resolved: HF scale shapes give 16 elements/scale
  for both precisions (2304/144, 1152/72), the converter uses a flat 32 for
  MXFP8, and published `weight_block_shape [32,32]` gives 1024. These three do
  not agree; `checkpoint_scale_parity: UNVERIFIED` without weights or a full
  header. PASS means only that frozen facts and live files agree; no speed
  claim.
- Independent Hy4 Flash review: 0 CRITICAL/HIGH/MEDIUM; 3 LOW non-blocking
  notes (summary write outside try, weak warning-body needle, heading wording).
  The needle and wording notes were applied; the write-path note is an
  unwritable-directory case that no fail-closed code can overwrite. 15 tamper
  scenarios in an isolated copy all forced NO_GO and overwrote a seeded PASS.
- Local tests this pass: new audit suite 54 passed, full `tools/audit` 235
  passed, loopkit fast pytest 41 passed, `git diff --check` clean, all new files
  ASCII-only. No `src/`/CMake edit, no engine rebuild, no Kaggle kernel.
  Contract/metadata scope only: no weights, no graph execution, no timing,
  NO SPEED CLAIM. Any future number still needs CycleAudit
  `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M34 MXFP8 expert scale-layout gate (2026-11-28, branch main)

- Resolves GitHub issue #9 with a new offline, fail-closed gate
  `tools/audit/check_mxfp8_scale_layout.py`, frozen facts in
  `tools/audit/MXFP8_SCALE_HEADER.json`, report `MXFP8_SCALE_HEADER.md` and
  generated `M34_MXFP8_SCALE_SUMMARY.json`: verdict PASS, blocker empty,
  18/18 checks true, `speed_claim: null`, note "MXFP8 scale-layout parity only;
  no timing or speed claim". Checker exit 0; no network calls in the checker.
- One out-of-band bounded header fetch (bytes 0-148415, 148416 bytes, sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`,
  header len 148408, 1245 tensors) gives MXFP8 layers 20-23 scale shapes
  [128,2304,72] and [128,2304,36], i.e. 32 elements per scale and stored block
  (1,32). NVFP4 layer 19 scales are [128,2304,144] and [128,2304,72], i.e. 16
  per scale. The converter (sha256
  `aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`) checks
  `block != (1, 16 if nvfp4 else 32)` and reshapes dequant to 32 for MXFP8:
  the converter is correct and needs no change.
- Three-way resolution: 16 was the mislabeled NVFP4 shape (WRONG for MXFP8);
  32 is the real stored layout and converter behavior (CORRECT);
  published `hf_quant_config.json` `weight_block_shape [32,32]` = 1024
  elements per scale is config metadata and is recorded as INFO, not a
  correctness blocker. M33's OPEN finding and UNVERIFIED parity are explicitly
  SUPERSEDED in the new facts; no M33 file or sibling loopkit doc was edited.
- Fails closed on frozen shape/hash/provenance mutation, converter needle or
  live-hash tamper, missing or malformed M33 facts, malformed JSON, and any
  extraction exception; a seeded stale PASS is always overwritten with NO_GO.
- Local tests this pass: checker exit 0; new audit suite 18 passed; full
  `tools/audit` 253 passed; loopkit fast pytest 41 passed with
  `PYTHONPATH=../loopkit/src`; `git diff --check` clean; all new files
  ASCII-only. No `src/`, `conversion/`, CMake or sibling-repo edit, no engine
  rebuild, no Kaggle kernel. Metadata/header scope only: no weights loaded, no
  engine run, no timing, NO SPEED CLAIM. Any future number still needs
  CycleAudit `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M35 d2027 outlier-premise gate (2026-11-28, branch main)

- Adds an offline, fail-closed gate `tools/audit/check_outlier_premise.py`,
  frozen facts `tools/audit/OUTLIER_PREMISE.json`, report `OUTLIER_PREMISE.md`
  and generated `M35_OUTLIER_PREMISE_SUMMARY.json`: verdict PASS, blocker empty,
  27/27 checks true, `classification: LOCAL_ONLY_UNVERIFIED`,
  `real_trace_verdict: NO_GO_BLOCKED`, `side_lane_enabled: false`,
  `speed_claim: null`, note "outlier premise classification only; no timing".
  Checker exit 0; no network calls and no loopkit imports.
- Three out-of-band primary-source records are frozen: TML release post 448727
  bytes sha256 `1301b66c36ff9112dd9c731cc5c83eba1e6b6c401c6364301fbc933d40f7249c`,
  TML model card 222597 bytes sha256
  `2fd49bae2efdbef1914314280ebc2d93742f89e903f66354c30b02b95f5efe28`, HF
  `config.json` 2722 bytes sha256
  `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`; all
  have zero "2027" hits. The 2722-byte `config.json` is embedded verbatim in
  the facts and the offline checker recomputes its byte count, sha256 and
  zero-hit count; the two HTML records remain out-of-band assertions the
  offline checker cannot re-fetch or recompute. `hidden_size = 2304` is
  recorded as INFO only, not evidence. Six live local files (loopkit config/model/integration doc, fork
  README, two ODSL docs) are hash-gated with needles labeling d2027 an
  unverified local hypothesis and the side-lane default-off.
- Engine scope `src/`, `common/`, `ggml/`: 24 loop-specific files, no
  `outlier_dim`, no `d2027`, no scoped 2027 literal and no ODSL side-lane
  enable. Unrelated hits (`0x2027`, `2027.0`, `-1.453152027f`) are excluded by
  scope and are not reported as evidence. The speculative FP32 side-lane is
  NOT enabled in the fork engine path.
- Fails closed on frozen primary sha/bytes/hits mutation, inline-content
  mutation, facts-digest mismatch, needle or live-hash mismatch, missing file,
  malformed JSON, extraction exception, and any enabled side-lane; a seeded
  stale PASS is always overwritten with NO_GO. Path and content markers are
  case-insensitive, so a new engine file cannot evade the scoped `2027` check
  by uppercase marker text; a concrete bypass probe returned NO_GO.
- Local tests this pass: checker exit 0; new audit suite 27 passed; full
  `tools/audit` 280 passed with `PYTHONPATH=../loopkit/src:gguf-py`; loopkit
  fast pytest 41 passed; `git diff --check` clean; all new files ASCII-only.
  No `src/`, CMake, engine or sibling-repo edit, no engine rebuild, no Kaggle
  kernel. Metadata/contract scope only: no weights, no forward-hook trace, no
  timing, NO SPEED CLAIM. Real-trace falsification stays NO_GO_BLOCKED because
  it needs weights or hosted inference. Any future number still needs
  CycleAudit `claim <= ci_low`, `repeats >= 20`, `loops = 3`.

## M36 union-wiring contract gate (2026-11-28, branch main)

- Adds five files under `tools/audit/`: `UNION_WIRING.json` (frozen source sha256
  and needle contract), `check_union_wiring.py` (stdlib-only, offline, fail-closed
  CLI with optional `--root`), `test_union_wiring.py` (58 tests: 47 invoke the
  checker CLI through subprocess, 11 are direct assertion/unit tests),
  `UNION_WIRING.md` (scope doc), and generated
  `M36_UNION_WIRING_SUMMARY.json`.
- Gate covers eight gated sources with 18 ordered chain checks, 7 default-off
  checks and 5 absent checks, plus contract/hash/coverage/completion checks:
  35 booleans total. The chain now gates the union-cache implementation in
  `src/llama-roret.h` (add, residents, clear_layer, internal union bits/state)
  and the lookup-keyed set/find binding semantics in
  `src/llama-roret-binding.h`. Every requested needle was verified verbatim;
  no substitution was needed. Generated summary: verdict PASS, blocker empty,
  35/35 checks true, `check_counts` total 35 passed 35 failed 0,
  `speed_claim: null`, `no_weights: true`, `no_engine_run: true`.
- Fails closed on live or frozen sha256 mismatch, chain/default-off needle
  deletion, absent-needle injection, frozen-field tamper, malformed or missing
  contract, missing source, and any exception; a seeded stale PASS is always
  overwritten with NO_GO. Tamper tests use isolated temp copies of the sources,
  including dedicated hash/needle tamper cases for the two new headers.
- Summary writes are robust: a NO_GO sentinel is written before checks and the
  final result is written atomically (temp file plus `os.replace`); a write
  failure returns exit 1 and leaves the last written file unchanged. Tests cover
  the sentinel ordering, atomic write failure cleanup, and the non-zero CLI exit.
- Local checks this pass: checker exit 0; new suite 58 passed; full
  `tools/audit` 338 passed with `PYTHONPATH=../loopkit/src:gguf-py`; loopkit
  fast pytest 41 passed from the loopkit root with `PYTHONPATH=src`;
  `git diff --check` clean; all new files ASCII-only. No `src/`, CMake or
  sibling-repo edit, no engine run, no Kaggle kernel, no weights. This is a
  source-contract gate only: no graph execution, no bit-exact or tensor parity,
  no timing and no speedup. NO SPEED CLAIM; CycleAudit `claim <= ci_low`,
  `repeats >= 20`, `loops = 3` remains mandatory for any future number.

## M37 GGUF loop-tensor shape contract gate (2026-11-28, branch main)

- Resolves the last unchecked `[?]` item in
  `loopkit/docs/INKLING_INTEGRATION.md` section 2: exact per-tensor GGUF shapes
  beyond the HF shapes. That doc is intentionally NOT edited because M35
  hash-gates it; its marker stays pending a coordinated two-repo doc update.
- One bounded out-of-band range probe of
  `unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ1_S.gguf` bytes
  0-16777215 (16777216 bytes, sha256
  `87dfcdffd5f422312d54bbe180317dbab93d88a37a8bc0141125ddc8e731ba76`,
  GGUF v3, 744 tensors, 63 KVs) is frozen in
  `tools/audit/GGUF_LOOP_SHAPES.json`. The same hash is cross-checked against
  M33 `QUANT_LAYOUT.json`; the offline checker never fetches or reads a cache.
- Exact 204-tensor contract: 12 `loop_msg_query` [2304,4], 144 controllers
  (4 families x 3 roles on core layers 6..17; down [4608,64], gain/forget
  [64,2304]), 23 `attn_res_query` ([2304], 4 global-tail layers 5/11/17/23
  are [2304,3]), 24 `ffn_res_query` [2304], 1 `output_res_query` [2304],
  all F32. GGUF dims are reversed vs HF dims.
- New `tools/audit/check_gguf_loop_shapes.py`: stdlib-only, offline,
  fail-closed CLI with `--root`; NO_GO sentinel before checks and atomic final
  write; verdict PASS, blocker empty, 22/22 checks true, `speed_claim: null`,
  `no_weights: true`, `no_engine_run: true`. Summary sha256
  `693289c81e8d3e26affa58e5a3c22e167c56c2e7c2e49f9bed2d86fd849e1cfb`.
  It binds four live source hashes plus 6 needle groups, derives dimensions
  from primary dims, compares the measured shape/dtype histogram to the
  contract histogram, and rejects extra top-level facts keys. A sentinel
  write failure now forces NO_GO.
- Independent Hy4 Flash adversarial review: 0 CRITICAL/HIGH, 2 MEDIUM and
  3 LOW. Fixes applied: frozen measured-shape histogram anchors the contract
  to the header measurement, exact top-level fact key set, sentinel failure
  forces NO_GO, checker source SHA-256 pinned in tests, and the real-tree CLI
  test restores the summary bytes it overwrites.
- Local tests this pass: checker exit 0; new suite 38 passed; full
  `tools/audit` 376 passed with `PYTHONPATH=../loopkit/src:gguf-py`; loopkit
  fast pytest 41 passed; `git diff --check` clean; all new files ASCII-only.
  No `src/`, CMake or sibling-repo edit, no engine run, no Kaggle kernel,
  no weights. Metadata/contract scope only: no graph execution, no tensor or
  logits parity, no timing. NO SPEED CLAIM; CycleAudit `claim <= ci_low`,
  `repeats >= 20`, `loops = 3` remains mandatory for any future number.

## M38 coordinated integration-doc closure (2026-11-28, branch main)

- Resolved the stale markup in `loopkit/docs/INKLING_INTEGRATION.md`: section-2
  GGUF loop-tensor shapes and cache-hook plug-in, section-4 items 1, 2, 3, 5 and 6,
  plus the section-5 dated closure note, now carry evidence-labelled `[F]` markers
  pointing at the M29-M37 audit artifacts. Item 4 stays `[L]` with the cheap M35
  classification recorded and real-trace falsification still NO_GO_BLOCKED.
  Doc sha256 old `69c587aba7ebbe3b866b7ca95107cfb891b28b3b30d3c54eeba698f878655432`
  -> new `054188036cb75d373b3a1740051f873e3e5646f5cb8c47810426a7f2f930e4b0`.
  All pinned source needles (d2027 wording, side-lane flag, quant shapes and
  section-4 headings) are byte-identical; existing non-ASCII bytes are untouched.
- Refreshed the new hash in exactly these files: `tools/audit/GATE_SEMANTICS.json`,
  `check_gate_semantics.py`, `GATE_SEMANTICS.md`, `QUANT_LAYOUT.json`,
  `check_quant_layout.py`, `QUANT_LAYOUT.md`, `OUTLIER_PREMISE.json`,
  `check_outlier_premise.py`. `OUTLIER_PREMISE.md` had no hash pin and was not edited.
  The M35 checker's `FROZEN_FACTS_SHA256` also had to move from
  `fbbcd51af241476b0a4e7755dd62ac50bcadefffe69972790a21ad5f6d074c55` to
  `46c7260707371d83a7f662f4c7fad1420736b6f38469c512b835fb74956d6917` because
  editing `OUTLIER_PREMISE.json` changes that whole-file digest; without it the M35
  gate could not return PASS. M29/M36/M37 contracts, checkers and summaries,
  `DECISIONS.tsv`, `PASS_INDEXED_KV.json`, `ENGINE_SPEC.md`, `src/`, CMake and
  the engine were not touched.
- Regenerated summaries from the inkengine-llama root with
  `PYTHONPATH=../loopkit/src:gguf-py`: M30 sha256
  `f5b0f0367379430706ab044f0963cd296dcbd04c4aa66ff6cdd522e6093e2de8`, M33 sha256
  `81f7d4cd842b62b503993b60c1a6481775cdcd5d8e979dc3990de8dc77c4ebf9`, M35 sha256
  `add7b5ccf99d0c329eae837eb4b360cfe0623e18b655da24f4b3dece25e257b3`; all three
  checkers exit 0 with verdict PASS and each summary contains the new doc hash and
  no old-hash occurrence.
- New fail-closed closure gate (5 ASCII-only files): `INTEGRATION_DOC_CLOSURE.json`
  (checker sha256 `7b2232149c4c6292beface76184c53bd92b8de9cc30ab633db79dafb827532b8`,
  frozen_on 2026-11-28), `check_integration_doc_closure.py` (stdlib-only, offline,
  `--root`, NO_GO sentinel before checks, atomic `os.replace` final write),
  `test_integration_doc_closure.py`, `INTEGRATION_DOC_CLOSURE.md` and generated
  `M38_INTEGRATION_DOC_CLOSURE_SUMMARY.json` (sha256
  `0eda87b02afb183772bab4b2833f4613014242f154d5a74b7979f5fb6abf5ec5`, verdict PASS,
  blocker empty, 19/19 checks, speed_claim null). The gate checks the exact contract
  key set, the live doc and checker hashes, every resolved/blocker/closure needle,
  the nine M29-M37 evidence artifact pairs, each cited summary verdict and count,
  the M35 classification and blocked verdict, the M37 history note, and the
  generated summary shape.
- Tests: full `tools/audit` suite 407 passed (376 baseline + 31 new) with
  `PYTHONPATH=../loopkit/src:gguf-py`; new closure suite 31 passed; loopkit fast
  suite 40 passed, 1 deselected (the brief's stated 41-pass baseline was 40 in this
  checkout); `git diff --check` clean in both repos; no new non-ASCII code points
  (two modified doc lines retain pre-existing U+2013 and U+00D7 bytes). An
  adversarial review found no CRITICAL/HIGH issue and three LOW nits, all fixed:
  the ASCII claim above was imprecise, `check_summary_expectations` now guards
  summary loads so independent checks still run on a missing evidence summary,
  and `evidence_verdicts` is now observed from the loaded summaries instead of
  hardcoded PASS. No Kaggle kernel, no network call, no weights, no engine rebuild,
  no speed claim.
  M37's "marker pending" `doc_note` remains as history; M38 supersedes it here.
- Scope: documentation-contract closure only. No weights, no engine run, no graph
  execution, no tensor or logits parity, no timing. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number.
  The d2027 premise stays LOCAL_ONLY_UNVERIFIED and its real-trace falsification
  stays NO_GO_BLOCKED without weights or hosted inference.

## M39 - wiring evidence chain integrity gate (2026-11-28, branch main)

- Adds a single offline, fail-closed command that re-verifies the accumulated
  M29-M38 evidence chain: `tools/audit/check_evidence_chain.py`. Five new
  ASCII-only files under `tools/audit/`: `EVIDENCE_CHAIN.json` (frozen contract,
  sha256 `065311f38f1fff6f51771b57b0c6887775b0035af04a37f928ab304ccddae86b`),
  `check_evidence_chain.py` (sha256
  `aba235c2ae6291b48135843295045e564958541b85fc8aac20cf1333ad099e79`),
  `test_evidence_chain.py` (sha256
  `076c3553401c7326d6052d30cf9fe846ead200f3f5a6343bc8e4cc0f19620923`),
  `EVIDENCE_CHAIN.md` (sha256
  `ad5ccafaa13a332f860ff5a851114f5d9afc7c877e8a2bab6ecf622263cd0e95`), and
  the generated `M39_EVIDENCE_CHAIN_SUMMARY.json`.
- The checker source hash is pinned only in `EVIDENCE_CHAIN.json`, not inside
  the checker itself, so the pin is not self-referential. `EVIDENCE_CHAIN.md`
  records that a future legitimate checker edit must update that pin openly.
- Frozen contract: `schema_version` 1, `frozen_on` 2026-11-28, `scope`/`note`/
  `speed_claim` null, `no_weights` true, `no_engine_run` true, ten
  M29-M38 summary paths each with sha256 and expected verdict PASS, milestones
  `["M29", ..., "M38"]`, and `wiring_contract: tools/audit/UNION_WIRING.json`.
  Any missing, malformed or extra top-level key fails closed.
- Measured checker result from the inkengine-llama root: exit 0, verdict PASS,
  `blocker` empty list, `check_counts` total 94 passed 94 failed 0,
  `speed_claim: null`, `no_weights: true`, `no_engine_run: true`, note "wiring
  evidence integrity only, no timing". Generated summary sha256
  `4f6361b562a82ad2942f32b1b8f07bb5bf22417701f1ca940c0a1b837ae78ba3`.
- The 94 booleans cover: exact contract and checker-hash match; eight pinned
  live union-wiring sources from `UNION_WIRING.json` with frozen equals live
  sha256; ten `land <milestone>` rows in `DECISIONS.tsv`; ten
  `## <milestone> ` headings in `BUILD_STATUS.md`; six integrity properties
  per frozen summary (exists, JSON object, sha256, verdict, no speed claim,
  empty blocker); a static no-network self-check; and run completion.
- Honest shape finding: the M29 summary predates the `blocker` field and has no
  `blocker` key at all, while M30-M38 use `""`. Both are read as "no blocker".
  The byte-exact sha256 pin still detects any edit to M29, so the allowance
  does not weaken the gate. No summary was regenerated and no frozen hash was
  changed to make this gate pass.
- Any previous summary is unlinked first, then a NO_GO sentinel is written
  before checks, and the final verdict uses an atomic temp file plus
  `os.replace`. This closes a dual write failure path found by independent
  Hy4 Flash review: even if both writes fail, no stale PASS remains on disk.
  A final write failure exits 1. Tests cover sentinel ordering, atomic-write
  failure and non-zero CLI exit, plus missing/wrong-sha/wrong-verdict/
  speed-claim/blocker summaries, malformed JSON, mutated live wiring source,
  missing DECISIONS row, missing BUILD_STATUS heading, extra contract key,
  contract field tamper, checker-hash mismatch, and stale-PASS overwrite.
  The reviewer's second LOW note (one test ran against the real tree and
  restored the generated summary bytes) was fixed by dropping that test;
  tamper tests use isolated temp trees only.
- Local tests this pass: new suite 45 passed; full `tools/audit` suite 452
  passed (407 baseline plus 45 new) with
  `PYTHONPATH=../loopkit/src:gguf-py`; `git diff --check` clean; all five new
  files have 0 non-ASCII bytes. No `src/`, `common/`, `ggml/`, CMake or
  `DECISIONS.tsv` edit, no sibling-repo edit, no engine rebuild, no Kaggle
  kernel, no network call, no weights.
- Scope: evidence-chain integrity only. No engine run, no graph execution, no
  tensor or logits parity, no timing. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future
  number. Real-weight parity stays blocked without weights.

## M40 - CPU-only 3-pass runtime binding gate (2026-11-28, branch main)

- Adds five new ASCII-only files under `tools/audit/`: `THREEPASS_BINDING.json`
  (sha256 `d7957f4809285c19f8e68d58ec2a12b5d7062127fef06fe693bcab10adeddd7e`),
  `check_3pass_binding.py` (sha256
  `35357c44fdf72b95c240ad1eeefb940c97a28a8a10c38c2955bafd8a2f0eafcf`),
  `test_3pass_binding.py` (sha256
  `efb72aa26936055afed0170b6d7cde7d58a5977d40545ddedaee5ea246d9956e`),
  `THREEPASS_BINDING.md` (sha256
  `de3192af6ab25b84255a969d321d60ac4ff4c0edef2074b30e738e6b5ec0571f`), and
  the generated `M40_3PASS_BINDING_SUMMARY.json` (sha256
  `734658f8a2070dfa8798ceaaa08c4724e28cb8f8c678b9c38236303b097cd9ae`).
- Exact commands from the fork root with the parent-built binary:
  `cmake -S . -B /tmp/opencode/ink-build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DLLAMA_RORET_CPU_TEST=ON`
  and `cmake --build /tmp/opencode/ink-build --target llama-cli -j4`;
  `PYTHONPATH=gguf-py python3 tools/audit/make_synthetic_gguf.py --out /tmp/opencode/synthetic.gguf`;
  `python3 tools/audit/check_3pass_binding.py --cli /tmp/opencode/ink-build/bin/llama-cli --gguf /tmp/opencode/synthetic.gguf --out-dir /tmp/opencode/m40-3pass-logs-final`;
  `python3 -m pytest tools/audit/test_3pass_binding.py -q`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest tools/audit -q`;
  `git diff --check`.
- The checker is stdlib-only, offline and fail-closed. It pins the exact
  contract key set and its own sha256 in the contract (tests additionally pin
  the contract sha256), verifies the 887392-byte synthetic fixture sha256
  `cf72921a76518bff78f969227be8b036a9dc869ca8c0eb5e78a66c89a81e9617`
  and its `inkling2_loop` arch string, then runs the same CPU-only `llama-cli`
  command with `LLAMA_RORET` unset and with `LLAMA_RORET=1 LLAMA_RORET_TRACE=1`.
  It writes a NO_GO sentinel before checks and the final verdict atomically.
  The only required ON enable needle is
  `RORET union-resident MoE bookkeeping enabled`.
  `LLAMA_RORET_CPU_TEST: using CPU backend for MoE cache` appears in OFF as
  well as ON, so it is an unconditional build marker counted in `info`
  (measured off=2, on=2), never a gating enable needle.
- Honest measured result on the real binary: checker exit 0, verdict **PASS**,
  21/21 checks true, empty blocker. Both phases exited 0 at
  `--moe-cache-cpu-share 1.0`; the sibling value `0` aborted during warmup in
  both phases and was rejected as unusable. The ON trace contained 42
  `RORET_BIND set` rows for `key_il=1` with the distinct pass set
  `[0, 1, 2]`; `no_mulmat_total` was 0 and the scoped `no_mulmat` count was 0,
  which is the only observable CPU property for that control. OFF had no hook
  or RORET trace lines. Generated text was byte-identical at 30 bytes and
  normalized stdout at 906 bytes, with 1 dropped line in each phase.
  Normalization drops only lines whose stripped form starts with a trace or
  enable needle, plus llama-cli's non-deterministic
  `[ Prompt: ... t/s | Generation: ... t/s ]` metrics line; an embedded
  occurrence is not dropped, and unequal dropped-line counts fail closed.
  No timing value is compared or recorded.
- Disclosed scope correction: `RORET_PASS` traffic-row gating was REMOVED from
  the required checks because the CPU fallback cannot emit device slot-map
  copy traffic (M21/M22 root cause). Parse completion is recorded by the
  `trace_parse_completed` liveness check; the observed `pass_row_passes` is
  `[]` and `pass_row_count` is 0. These rows are informational only, are
  reported in the summary and in the contract's `cpu_traffic_scope` string,
  and are not treated as traffic evidence. Two of the 21 checks
  (`trace_parse_completed` and `run_completed`) are liveness flags, not
  evidence; the remaining 19 gates carry the binding, hook, contract and
  parity evidence.
- Local tests this pass: new suite 25 passed; full `tools/audit` suite 477
  passed (452 baseline plus 25 new) with `PYTHONPATH=../loopkit/src:gguf-py`;
  `git diff --check` clean; all new files have 0 non-ASCII bytes. No `src/`,
  `common/`, `ggml/`, CMake, `DECISIONS.tsv` or sibling-repo edit, no network
  call, no Kaggle kernel, no real weights.
- Scope: CPU-only runtime binding on a fixed-seed synthetic fixture. No speed,
  timing, throughput or wall-clock win is claimed. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future
  number. GPU traffic and real-weight parity stay outside this gate.

## M41 - fail-closed runtime 3-pass loop replay / pass-to-slot mapping gate (2026-11-28, branch main)

- Adds five new ASCII-only files under `tools/audit/`: `THREEPASS_REPLAY.json`
  (sha256 `00e7215637a42f08effaaa5a129846ffcbdb1297284f738b95c04df02ae4657b`),
  `check_3pass_replay.py` (sha256
  `340d96ff2dd99020bdc029f48b2f2cdeb2ee58aac8e108bd6a6e78f7721e188f`),
  `test_3pass_replay.py` (sha256
  `c3e0f3ed9170234d578baf2ce671c77d257537e845f972ffb4d0f7a52bd32f8c`),
  `THREEPASS_REPLAY.md` (sha256
  `be1f1a5ca71873f22b37ebd503f9e2e2f82d7d1554a4af7a423943263ed57b58`), and
  the generated `M41_3PASS_REPLAY_SUMMARY.json` (sha256
  `94e67830ba309791b2bd87abc5c8ee1225fbe964f0c691e5082d8a31ccb9b186`).
- Exact commands from the fork root with the parent-built binary:
  `cmake -S . -B /tmp/opencode/m41-probe -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DLLAMA_RORET_CPU_TEST=ON -DCMAKE_BUILD_TYPE=Release`
  and `cmake --build /tmp/opencode/m41-probe --target llama-debug -j4`;
  `PYTHONPATH=gguf-py python3 tools/audit/make_synthetic_gguf.py --out /tmp/opencode/synthetic.gguf`;
  `python3 tools/audit/check_3pass_replay.py --root . --cli /tmp/opencode/m41-probe/bin/llama-debug --gguf /tmp/opencode/synthetic.gguf --out-dir /tmp/opencode/m41-real`;
  `python3 -m pytest tools/audit/test_3pass_replay.py -q`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest tools/audit -q`;
  `PYTHONPATH=../loopkit/src python3 -m pytest ../loopkit/tests -q -k 'not slow'`;
  `git diff --check`. The suggested `PYTHONPATH=src` variant fails at
  collection with `ModuleNotFoundError: No module named 'loopkit'`; the
  sibling source path `../loopkit/src` is required.
- The checker is stdlib-only, offline and fail-closed. It pins the exact
  contract key set and its own sha256 in the contract (tests additionally pin
  the contract sha256); the fixture sha256 and byte count are pinned both in
  the contract and as literals in the checker (check
  `fixture_pin_authority`). It verifies the 887392-byte synthetic fixture sha256
  `cf72921a76518bff78f969227be8b036a9dc869ca8c0eb5e78a66c89a81e9617`,
  its byte count and its `inkling2_loop` arch string, then runs the same
  CPU-only `llama-debug` command with `LLAMA_RORET`/`LLAMA_RORET_TRACE`
  unset and with both set to `1`. `LLAMA_DUMP_TENSORS_DIR` gives each phase a
  private dump directory; the tensor filter is
  `^ffn_moe_(logits|probs|topk|weights|out)-[0-9]+$`. It writes a NO_GO
  sentinel before checks and the final verdict atomically. The only required
  ON enable needle is `RORET union-resident MoE bookkeeping enabled`;
  `LLAMA_RORET_CPU_TEST: using CPU backend for MoE cache` is an unconditional
  build marker counted in `info` (measured off=2, on=2), never a gating needle.
- Honest measured result on the real binary: checker exit 0, verdict **PASS**,
  31/31 checks true, empty blocker. Both phases exited 0. OFF and ON each
  wrote 40 manifest rows, 20 names (5 kinds x il=0..3), slots `{0,1,2,3}`
  and exactly 2 occurrences per name (`__0`, `__1`). The ON trace had 48
  `RORET_BIND set` rows: `key_il=1` at passes 0, 1 and 2 with 12 rows each,
  plus 12 `key_il=-1 pass=-1` sentinel rows; OFF had 0 bind rows. Core slots
  `{1,2,3}` were derived from the frozen fixture constants
  (`N_LAYER=2, CORE_START=1, CORE_END=2, N_PASSES=3, GATE_RANK=8`), giving the
  recorded pass-to-slot map `{0:1, 1:2, 2:3}`. Raw dump parity was 40 files,
  30080 bytes, 0 differing bytes; stdout was byte-identical at 20516 bytes.
  These values match the independent feasibility probe with no deviation.
- The pass set is read from the ON trace and the core slot set from the same
  ON manifest, then compared through the derived map. The checker also extracts
  each bind row's `slot_map=` pointer and requires the per-pass pointer sets to
  be equally sized, nonzero and pairwise disjoint (two pointers per pass here,
  one per graph eval); a shared pointer across passes fails closed. This is
  observed slot-map separation, not a tautology from the frozen map. Raw
  addresses are not recorded (ASLR varies them); the summary stores only
  per-pass pointer counts and the disjointness verdict, and two consecutive
  real runs produced byte-identical summaries. It remains set-level
  co-occurrence, not a per-event pointer linkage; the occurrence
  index encodes graph-eval count, not pass, and is never used as a pass
  identifier. (Superseded by M42 below for the pointer-identity scope only:
  per-event binding-to-dumped-slot linkage is now gated; the eval-index rule
  and the disjoint-slot-map evidence still stand.)
- Tamper coverage in isolated temp trees: mutated manifest name, mutated
  slot, wrong occurrence count, malformed manifest row, missing pass, bind
  rows OFF, enable marker flip in both directions, byte flip in a `.bin`,
  stdout mismatch, nonzero engine exit, wrong fixture sha256, wrong fixture
  byte count, checker hash drift, extra/missing contract key, malformed
  contract JSON, missing CLI, stale PASS overwrite, sentinel-before-engine
  check and atomic-write-failure exit 1. Also: a shared `slot_map` pointer
  across all three passes is NO_GO, and a forged fixture plus matching contract
  sha/byte pin still fails `fixture_pin_authority`. No tamper test touches the
  real tree.
- Local tests this pass: new suite 27 passed; full `tools/audit` suite 504
  passed (477 baseline plus 27 new) with
  `PYTHONPATH=../loopkit/src:gguf-py`; loopkit fast suite 41 passed with
  `PYTHONPATH=../loopkit/src`; `git diff --check` clean; M39 evidence-chain
  checker still PASS 94/94; all
  five new files have 0 non-ASCII bytes. No `src/`, `common/`, `ggml/`,
  CMake, `DECISIONS.tsv` or sibling-repo edit, no network call, no Kaggle
  kernel and no real weights.
- Scope: CPU-only synthetic runtime replay, disjoint per-pass slot-map pointer
  sets and set-level pass/slot co-occurrence. No GPU, no per-event
  binding-to-tensor linkage, no tensor-value reference and no timing,
  throughput or wall-clock win. NO SPEED CLAIM;
  CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for
  any future number. (Superseded by M42 below for the per-event linkage scope.)

## M42 re-verification 2026-11-28 (branch main, HEAD bbbd992 + M42 worktree)

- M41 left one explicit gap: set-level pass/slot co-occurrence and disjoint
  slot-map pointers, but no per-event proof that a particular `RORET_BIND set`
  row points at a particular tensor. M42 closes the observable part of that gap
  on the CPU synthetic fixture.
- Only source edit: `common/debug.cpp` adds a default-off `LLAMA_DUMP_TENSOR_PTR`
  flag that appends a separate `manifest_ptr.tsv` (`filename<TAB>ptr`) alongside
  the existing dump. The 12-field `manifest.tsv` schema is unchanged. With the
  flag unset, no pointer manifest is written and M41 behavior is unchanged.
- New files under `tools/audit/`: `BIND_TENSOR_LINK.json` (frozen contract),
  `check_bind_tensor_link.py` (stdlib-only checker), `test_bind_tensor_link.py`,
  `BIND_TENSOR_LINK.md`, and generated `M42_BIND_TENSOR_LINK_SUMMARY.json`.
  The tensor filter is widened to include `ffn_moe_slots-<il>`; all other CLI
  flags match M41, including `cpu_share=1.0`.
- Honest measured result on the real binary: checker exit 0, verdict **PASS**,
  45/45 checks true, empty blocker. Both engine phases exited 0. The ON trace
  had 48 `RORET_BIND set` rows (12 each for passes 0/1/2 at `key_il=1`, plus 12
  `key_il=-1 pass=-1` sentinels) and the ON pointer manifest had 48 rows;
  OFF had 0 bind rows and 0 pointer rows. Eight `ffn_moe_slots` dumps were
  observed (slots 0..3, two occurrences each): six matched a `key_il=1` set
  lookup for pass 0/1/2 at slots 1/2/3 (two occurrences each, one per graph
  eval), and two matched the sentinel at slots-0. Per pass the checker requires
  exactly one distinct matched pointer, two matched set rows, and the basename
  set equal to the frozen pass-to-slot slot; swapped `il`, a shared pointer
  across passes, a wrong `key_il`, or an unbound slot pointer fail closed.
- The remaining 30 non-sentinel set rows have no evaluated slot dump in this
  CPU build and are recorded as `unmatched_set_rows_on=30`; they are NOT
  claimed as linked. Raw bytes: 48 `.bin` files / 30720 bytes compared, 0
  differing; stdout 23892 bytes, 0 differing. Two consecutive real runs gave
  byte-identical summaries; no raw pointer or address is written to the
  summary (ASLR varies them).
- Fail-closed controls verified in isolated temp trees: mutated/missing/duplicate
  pointer row, pointer bound to the wrong `il`, pointer shared across passes,
  missing pass, bind rows in OFF, pointer manifest in OFF, enable-marker flip
  in both directions, byte flip in a `.bin`, stdout mismatch, nonzero engine
  exit, wrong fixture sha256/bytes, checker hash drift, contract key drift,
  malformed contract JSON, missing CLI, stale PASS overwrite,
  sentinel-before-engine check and atomic-write-failure exit 1. No tamper test
  touches the real tree.
- Default-off regression: rerunning M41's checker with the newly built binary
  gave 31/31 PASS and a byte-identical M41 summary with no pointer manifest.
- Local tests this pass: new suite 28 passed; full `tools/audit` suite 532
  passed (504 prior plus 28 new) with `PYTHONPATH=../loopkit/src:gguf-py`;
  loopkit fast suite 40 passed, 1 deselected with `PYTHONPATH=src`;
  `git diff --check` clean; all new lines ASCII-only with no literal tabs in
  source. Only `common/debug.cpp` was edited outside `tools/audit/`.
- Scope: per-event pointer identity between the registered RORET binding and
  the dumped `ffn_moe_slots-<il>` tensor on the fixed-seed synthetic 3-pass
  fixture, including the pass-to-slot map. NOT tensor-value correctness, NOT
  tensor-value reference, no copy-callback linkage (the CPU log emits zero
  `resolve`/`hit` rows), no real weights, no GPU, no timing, throughput or
  wall-clock win. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`,
  `loops=3` remains mandatory for any future number.

## M43 runtime wiring evidence chain gate (2026-11-28, branch main)

- Gap closed: M39's evidence-chain gate pins M29-M38 summaries only. The three
  runtime wiring gates M40 (CPU 3-pass binding), M41 (3-pass replay and
  pass-to-slot map) and M42 (per-event binding-to-dumped-slot pointer identity),
  plus M39 itself, had no independent byte-level integrity gate. M43 adds that
  gate without editing any M39-M42 artifact.
- Five new ASCII-only files under `tools/audit/` with sha256:
  `RUNTIME_EVIDENCE_CHAIN.json` fe39a5d642af5e13d6271ff16d8994db845800e413fd2a6b76d13a383af7cec2,
  `check_runtime_evidence_chain.py` 87aac891e0a3267e0bb5e7aebef52c67521fe8b85f609fdecce9b03425102436,
  `test_runtime_evidence_chain.py` 0ecd2b3e46b7fe278bf7af001387def7fdeecfa94d764093a4faeb98680b34c6,
  `RUNTIME_EVIDENCE_CHAIN.md` 70794bebbf08567fab12bfb7b7cd3e0a2123839d28b87a022881038aa3c7f04b,
  and generated `M43_RUNTIME_EVIDENCE_CHAIN_SUMMARY.json` 44aaff0822561677d97afa3f392393c7066bc36f1ac9fb68e91a27d03f0cc76b.
- Measured checker run: `python3 tools/audit/check_runtime_evidence_chain.py
  --root .` exit 0, verdict PASS, blocker empty, check_counts 52/52 passed and
  0 failed; note "runtime wiring evidence integrity only, no timing";
  speed_claim null, no_weights true, no_engine_run true. The generated summary
  sha256 is 44aaff0822561677d97afa3f392393c7066bc36f1ac9fb68e91a27d03f0cc76b,
  matching the pin recorded above.
- Commands used from the fork root, with no network and no gh write:
  `python3 tools/audit/check_runtime_evidence_chain.py --root .`;
  `python3 -m pytest -q tools/audit/test_runtime_evidence_chain.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`;
  `python3 tools/audit/check_evidence_chain.py --root .`;
  `git diff --check` and `sha256sum` on the five new files.
- Test results: new suite 64 passed; full `tools/audit` 596 passed (532 baseline
  plus 64 new); loopkit fast suite 40 passed, 1 deselected; M39 gate exit 0,
  verdict PASS with 94/94 checks and its summary bytes unchanged (sha256
  4f6361b562a82ad2942f32b1b8f07bb5bf22417701f1ca940c0a1b837ae78ba3). The full
  suite regenerated `M33_QUANT_LAYOUT_SUMMARY.json` with a machine-specific path
  line; it was restored with `git checkout --
  tools/audit/M33_QUANT_LAYOUT_SUMMARY.json`, so the final diff has only the five
  new files plus this section.
- Two real weaknesses were fixed before the pins were frozen. A negative
  control during implementation showed the first draft of
  `check_frozen_contract` did not deep-compare the `contracts` object, so a
  tampered pin could leave `frozen_contract` true; it now compares the whole
  object. An independent Hy4 Flash adversarial review (0 CRITICAL/HIGH, 5 LOW)
  showed the DECISIONS row check used substring matching, so a row reading
  `land M410-CANCELLED` still satisfied M41; it now requires an exact
  `land M<xx>` value or that token followed by a space, and a dedicated negative
  control covers the bypass. The other four LOW notes are inherited from the
  M39 pattern and are recorded honestly: a fabricated BUILD_STATUS heading can
  satisfy the presence check, a coordinated checker-plus-contract edit is
  detected only by the pytest literal pins (so CI must run the suite, not just
  the checker), an unlink failure combined with two write failures can leave a
  stale PASS file while still exiting 1, and the generated summary cannot
  self-pin. The checker, contract, test and summary hashes above were recomputed
  after the fixes. All tamper tests use isolated temp trees; no test runs the
  checker on the real tree.
- Scope: evidence-chain integrity only. No engine run by this gate, no graph
  execution, no weights, no tensor or logits parity, no pointer re-derivation
  and no timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`,
  `loops=3` remains mandatory for any future number. A legitimate future pin
  change must be explained openly here, not made silently to force PASS.

## M44 fork/upstream `llama-cli` GGUF byte-compatibility gate (2026-11-28, branch `main`)

- Gap closed: `INKLING_INTEGRATION.md` section 3 item (d), "a GGUF produced by the
  fork is byte-compatible with upstream `llama-cli`", was the last unchecked
  cheap-verification item. M29-M43 verified contracts, evidence chains and
  runtime bindings inside the fork, but never ran an unmodified upstream build
  on the same frozen fixture.
- Five new ASCII-only files under `tools/audit/` with sha256:
  `UPSTREAM_CLI_COMPAT.json` 5fb7e01e63c526844231daa6905ea7e78c9f5f37d85fbc595a0286bbae6b2ae6,
  `check_upstream_cli_compat.py` 08c9902d011024317debe5ccf296b08c7fa0e1ebfbdc8854b665b340c03d2289,
  `test_upstream_cli_compat.py` 8152a3690391a8603f86fa8d5086e5ab3afb4c30913328d271e82398991b1a2b,
  `UPSTREAM_CLI_COMPAT.md` 403f591fba0e1db10c3e6ade2476fdcde9499627d1f4171c58b13cca79cc2ec2,
  and generated `M44_UPSTREAM_CLI_COMPAT_SUMMARY.json` 38ab9c92f7c378e7f4ed23d834b2bd60367207b754e80f37e6f359c8a5ce8122.
- Method: two distinct local `GGML_CUDA=OFF` builds, upstream base
  `bc641b516fe01f346b9f2bf70d69fb7afa3ac222` and fork HEAD
  `5039437e312ecc0bf37674e24b89c7e2e8ee7a99` (fork also
  `LLAMA_RORET_CPU_TEST=ON`), both run on the frozen synthetic `inkling2_loop`
  fixture sha256 `cf72921a76518bff78f969227be8b036a9dc869ca8c0eb5e78a66c89a81e9617`
  with `-t 1 -n 16 -s 0 --temp 0 -p hello --no-perf --no-show-timings
  --no-warmup -st`. Seven `LLAMA_*` env keys are stripped for both runs. Both
  CLI files are hash-pinned in the contract and required to have different
  hashes. A positive control invokes each binary with `LLAMA_RORET=1 -cmoe
  --moe-cache-mib 16 --verbose` and requires the marker on the fork stderr and
  its absence on the upstream stderr; control exit codes are not gated because
  the CPU-test `-cmoe` path can abort during teardown after printing.
- The `build : <build-info>` banner line is removed from both stdout streams
  before byte comparison; it records build provenance (build number and
  commit), not GGUF or graph output, and necessarily differs between the two
  builds. All other stdout bytes, including prompt echo and generated tokens,
  are compared. Stderr is used only for the enable-marker checks.
- Real checker run: exit 0, verdict PASS, 26/26 checks, blockers empty,
  `stdout_differing_bytes` 0, 918 stdout bytes on each side, both main exits 0,
  both main enable markers absent, positive control present/absent as required.
  Raw stdout differed only in the banner line; normalized stdout was identical.
  Generated-token payload `fffa3fa3fa3fa397` was present in both stdout streams.
- Real negative control with the two CLI paths swapped exited 1 with verdict
  NO_GO and four failing checks (both CLI hash pins and both control marker
  checks), writing to a separate output path; the PASS summary was unchanged.
- Two Hy4 Flash subagents (implementation plus independent adversarial review,
  two passes) found and fixed vacuous-PASS paths, nondeterministic stdout from
  `--no-perf` alone, a vacuous marker check, a stale-PASS path on failed initial
  sentinel write, and weak fixture pinning. Local tests after fixes: new suite
  60 passed, full `tools/audit` 656 passed, loopkit fast suite 40 passed with 1
  deselected, `git diff --check` clean, all five new files ASCII-only with no
  literal tabs. The full audit regenerated `M33_QUANT_LAYOUT_SUMMARY.json` with
  a machine-specific path; it was restored with `git checkout --`, so the final
  diff has only the five new files plus this section.
- Scope: byte compatibility of one frozen synthetic GGUF on two CPU builds with
  union routing compiled in but default-off. No real weights, no GPU, no tensor
  or logits reference, no timing, throughput or wall-clock result. NO SPEED
  CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory
  for any future number. No issue or PR filed; issues #1-#9 remain closed.

## M45 - CPU-only full-topology 3-pass union-wiring gate (2026-11-28, branch main)

- Closes the last locally reachable wiring-shaped gap: M40-M42 exercised the union-resident MoE hook only on a toy fixture (2 physical layers, 1 core layer, rank 8, 4 cache slots). M45 runs the real Inkling2 loop structure on a deterministic synthetic GGUF: 24 physical layers, logical core 6..17, 3 passes, rank-64 controllers, `attn_res.block_size=6` and 48 cache slots. No real weights and no Kaggle kernel.
- Six new ASCII-only, tab-free files under `tools/audit/` with sha256: generator `make_fulltopo_gguf.py` fb375e727f6dc866321cddf743ff33f62a66e1c18f0f6510a2caadeb0cef3c6a, contract `FULLTOPO_BINDING.json` eae32687a5a68c35165158d650deb42f5385ab7dbc5a54384f0bfd2c7850b50c, checker `check_fulltopo_binding.py` 81d572430c3ba35b7a63a69c8f099b4f9facdcbed2baf0e492dbccb3a9b696cd, tests `test_fulltopo_binding.py` 4b846258aba9ab28103f3d97d9bb354a87481f2038e0c8e4414350c05ba3e011, scope doc `FULLTOPO_BINDING.md` 097dcd2e23fcb89f256fa21b07dda161fd764090809e15af0468b91c579f6fd6, generated `M45_FULLTOPO_BINDING_SUMMARY.json` e5b16a03b32334e776c590eb19d5aa40e11050a01921c1f6af1a71b48ad5f5f3.
- Fixture: 11941248 bytes, sha256 `3ccf2fb4c6ef4fab60464d2a35a2ea42b24186db3e8b12cd68881f4fa873dff7`, 708 tensors, arch `inkling2_loop`, seed 0; the generator reproduces it byte-for-byte. The first probe used the simplified block size 1; before pins were frozen this was corrected to the upstream value 6, the fixture regenerated, and the real binary re-probed with identical binding coverage. The pin change is recorded here openly, not silently to force PASS.
- Commands from the fork root: `cmake -S . -B /tmp/opencode/m44-probe -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DLLAMA_RORET_CPU_TEST=ON -DCMAKE_BUILD_TYPE=Release`, `cmake --build /tmp/opencode/m44-probe --target llama-debug -j4`, `PYTHONPATH=gguf-py python3 tools/audit/make_fulltopo_gguf.py --out /tmp/opencode/fulltopo-final.gguf`, `python3 tools/audit/check_fulltopo_binding.py --root . --cli /tmp/opencode/m44-probe/bin/llama-debug --gguf /tmp/opencode/fulltopo-final.gguf --out-dir /tmp/opencode/m44-real-final2`, `python3 -m pytest -q tools/audit/test_fulltopo_binding.py`, `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`, `PYTHONPATH=src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`, both evidence-chain checkers and `git diff --check`.
- Measured result on the real CPU-only binary: checker exit 0, verdict **PASS**, blocker empty, 35/35 checks true. OFF and ON exits 0/0. ON `RORET_BIND set`: 576 rows = 144 sentinel rows plus 144 rows for each pass 0/1/2; 36 real `(key_il, pass)` pairs covering every core layer 6..17 at every pass, no missing and no unexpected pair. Dumps: 480 manifest rows, 240 names (5 kinds x 48 slots), exactly 2 occurrences each, physical slots 0..47; 480 `.bin` files, 360960 bytes compared, 0 differing; text 245927 bytes, 0 differing; normalized stdout 0 differing with 0 dropped lines in both phases. Per-pass `slot_map` pointer sets are nonzero, equally sized (24 each) and pairwise disjoint. `RORET_PASS` rows are 0 on this CPU fallback and are informational only, never gated. No timing was measured or recorded.
- Fail-closed design: NO_GO sentinel is written before the engine runs and before output-directory creation; the final verdict uses atomic `os.replace`, so a killed run or write failure cannot leave a stale PASS. Checker sha256 is pinned only in the contract with test literals as a second witness; fixture sha256/bytes are also literal checker pins; exact top-level contract key set; static no-network self-check; anchored end-of-line needle matching; dump-cleanup failure now fails the manifest checks. Tamper tests use isolated temp trees only.
- Independent Hy4 Flash adversarial review: 0 CRITICAL/HIGH. Fix applied from the MEDIUM findings: this pin record and the corrected stdout byte count in the scope doc. LOW fixes applied: scope wording now says disjoint pass-indexed slot-map sets rather than claiming per-slot binding; enable-needle matching anchored to end of line; sentinel moved before `out_dir.mkdir`; dump-cleanup errors surfaced; the implied-by-`on_slot_set` subset check is disclosed in `info`; the stale `/tmp` fixture sidecar was regenerated.
- Local tests this pass: new suite 23 passed; full `tools/audit` suite 619 passed (the M33 summary path line regenerated by the full suite was restored with `git checkout --`); loopkit fast suite 40 passed, 1 deselected; M39 wiring evidence-chain gate PASS 94/94 and M43 runtime evidence-chain gate PASS 52/52 after the new row and heading were appended; ctest roret 10/10, pibs 2/2, odsl 1/1; `git diff --check` clean; all six new files have 0 non-ASCII bytes and 0 tabs.
- Scope: set-level binding, topology and byte-parity evidence on a fixed-seed synthetic fixture with real loop structure. NOT per-event binding-to-tensor pointer linkage, NOT reference tensor-value correctness, NOT real-weight parity, NOT GPU copy-callback hit/upload traffic, and NOT timing, throughput or wall-clock gain. NO SPEED CLAIM; the eligible M24 Kaggle CycleAudit placed the whole 95% interval below 1.0. Any future number still needs `claim<=ci_low`, `repeats>=20`, `loops=3`.


## M46 - coordinated section-3 integration-doc closure (2026-11-28, branch main)

- Closes issue #10: loopkit/docs/INKLING_INTEGRATION.md section 3 item (d) is marked RESOLVED with M44 evidence; items (b) real-weight conversion parity and (e) tokenizer/chat-template remain open, and the other section-3 items are unchanged.
- Loopkit doc sha256 054188036cb75d373b3a1740051f873e3e5646f5cb8c47810426a7f2f930e4b0 -> 9b0993f68bd2169468c4beedb1d54522e7ce9bd3f1c3b1c94d4033120aa0affc; only sections 3 and 5 changed, exactly one literal [?] remains (the label legend).
- M44 evidence: tools/audit/UPSTREAM_CLI_COMPAT.json sha256 5fb7e01e63c526844231daa6905ea7e78c9f5f37d85fbc595a0286bbae6b2ae6 and tools/audit/M44_UPSTREAM_CLI_COMPAT_SUMMARY.json sha256 38ab9c92f7c378e7f4ed23d834b2bd60367207b754e80f37e6f359c8a5ce8122; 26/26 checks PASS, 0 differing bytes at 918 bytes/side, synthetic CPU fixture and compile/stdout-byte scope only.
- Refreshed the current doc-hash pins in check_gate_semantics.py, check_quant_layout.py, check_outlier_premise.py, check_integration_doc_closure.py, GATE_SEMANTICS.json, QUANT_LAYOUT.json, OUTLIER_PREMISE.json, INTEGRATION_DOC_CLOSURE.json, GATE_SEMANTICS.md, QUANT_LAYOUT.md and INTEGRATION_DOC_CLOSURE.md; OUTLIER_PREMISE.json digest 46c7260707371d83a7f662f4c7fad1420736b6f38469c512b835fb74956d6917 -> 0d73a0c2de1e0e15632f55cc0024cdf4ce1b57d323671e38a6b23db7424533a6 and that new digest is pinned in check_outlier_premise.py. Historical hash records in this file and DECISIONS.tsv were not rewritten.
- M38 closure gate extended with M44 in EXPECTED_MILESTONES, EVIDENCE, the section3_item_d needle entry and PROVENANCE; DESCRIPTION mentions M44; 8 resolved needles (was 7), 10 needle names (was 9), 21 checks (was 19). INTEGRATION_DOC_CLOSURE.json pins m44_summary_sha256 and check_integration_doc_closure.py adds the dedicated gated check m44_evidence_pins: it byte-pins the M44 summary and validates verdict PASS, speed_claim null, blockers empty, checks_passed == checks_total == 26, checks_failed 0, stdout_differing_bytes 0 and no_weights true. Its negative-control test rewrites the fixture summary to 0/26 checks, 918 differing bytes and a non-empty blockers list while keeping verdict PASS, and must get NO_GO. Checker sha256 da7e4a5e67ffe926a9405ad28f05711306b297dce7498328328d10ef7cb49d46 is pinned in INTEGRATION_DOC_CLOSURE.json and test_integration_doc_closure.py.
- Machine-specific summaries fixed: check_quant_layout.py and check_outlier_premise.py now emit the location-independent INFO line 'loopkit root ../loopkit' instead of an absolute checkout path. Re-running the two checkers from a copied checkout at a different path produced byte-identical M33/M35 summaries. All gated sha256 checks and verdicts are unchanged; only the INFO line changed.
- Regenerated from the fork root, each exit 0 verdict PASS blocker empty speed_claim null: M30_GATE_SEMANTICS_SUMMARY.json sha256 b207299febeba25d959a1a804b0133b1c436aa5c2f9e44626c445dfe25375e67 (unchanged); M33_QUANT_LAYOUT_SUMMARY.json sha256 1b44752269ccfc3f26717ad9874a39e0b1c3f0511ca9da13a4e42b1b3ca5bd49; M35_OUTLIER_PREMISE_SUMMARY.json sha256 19416074c6979e612132758a3830da3cbb3d3ea228fc178639748460e5f45c55; M38_INTEGRATION_DOC_CLOSURE_SUMMARY.json sha256 01b33a65a7e437d44fec8b9fb04be0c0ffcbb7734cc930e0b04f355da1b0e2ce.
- M39 chain gate refreshed: EVIDENCE_CHAIN.json sha256 39a40b9b60913e566423cd4329d1a4f892e20b17365141ed14a728e415f0ff89, check_evidence_chain.py sha256 5fd2d7a2e6976e4971a2ea84b9b68ba5edd240ff6b9969b71f555cc27cb1e63a, regenerated M39_EVIDENCE_CHAIN_SUMMARY.json sha256 a8efa53efc0f2223c67b17a8db260fba7140c01e298760011906f3f461da09be; exit 0 PASS 94/94.
- M43 chain gate refreshed: RUNTIME_EVIDENCE_CHAIN.json sha256 5a6cee68adfce706fd796c06e32bfaede59fc35609f31ead3725e020a8a2fced, check_runtime_evidence_chain.py sha256 bdb4be142fdf8eae9b5a9a7d2a99dac3a8dccf51ef0630444ae0baae0942f977, regenerated M43_RUNTIME_EVIDENCE_CHAIN_SUMMARY.json sha256 e0600a2df69aa5080c7c49905e4cdd96bd3a6dd00db5e373b3466a50d1368510; exit 0 PASS 52/52.
- Test counts: targeted six audit test files 245 passed; full tools/audit suite 680 passed; loopkit fast suite 40 passed 1 deselected; gate checks M38 21/21, M39 94/94, M43 52/52. M39 and M43 gates were re-run after this section and the DECISIONS row were appended and still PASS.
- Independent Hy4 Flash adversarial review: 0 CRITICAL/HIGH. Both MEDIUM findings are fixed (the fail-closed M44 evidence pin and the machine-specific summary info lines); both LOW prose findings are fixed (INTEGRATION_DOC_CLOSURE.md scope says M29-M37 plus M44 and this section no longer claims added lines are tab-free).
- Verification: all six checkers exit 0 PASS in dependency order; git diff --check clean in both repos; added lines are ASCII-only with tabs used only as DECISIONS.tsv field separators; no src/, CMake, engine or network/Kaggle changes; no commit, push, issue or PR.
- Scope: synthetic CPU byte compatibility only. No real weights, no GPU, no tensor or logits parity, no timing, no throughput or wall-clock result. NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains mandatory for any future number. Items (b) and (e) remain open.

## M47 - offline tokenizer and chat-template contract gate (2026-11-28, branch main)

- Closes the last cheap weight-free section-3 item (e) of `loopkit/docs/INKLING_INTEGRATION.md`, "that tokenizer / chat template (`tml-renderers`) matches", as a frozen-contract gate. No edit was made to that doc: M30/M33/M35/M38 hash-pin its bytes, so the marker update must be a coordinated two-repo milestone. Item (b) real-weight conversion parity remains NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256: contract `TOKENIZER_CHAT_TEMPLATE.json` 998c58d244e66d5b2dd8b09fcd33ebee9e187b38ea95adf66779463186b2d9e7, checker `check_tokenizer_chat_template.py` e187bb9ac6914987b40bee59452633a585984dc65d0aecb4ef3766ab79ee0e3f, tests `test_tokenizer_chat_template.py` a26ae3ffcac9c7c84da618cddfa816023c02193fa7c256e8ea0224e9ad1521be, scope doc `TOKENIZER_CHAT_TEMPLATE.md` 297b036834e109958c9612759c42730d663cb5346b41165d1c6da9b0d4d2664b, generated `M47_TOKENIZER_CHAT_TEMPLATE_SUMMARY.json` 3fdc5c088c4a49008bee34f7cd386b021dd89aa3e01bbdd2d35d6f06a6dc6f20.
- Out-of-band primary-source evidence re-measured locally: HF `thinkingmachines/Inkling-2-Mini` commit c9d028302cd0f035fdf8e7e91f089a4ce94d2195; `chat_template.jinja` 6868 bytes sha256 53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc, `tokenizer_config.json` 13235 bytes sha256 bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636 (no inline `chat_template` key), `special_tokens_map.json` 529 bytes sha256 c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0, `tokenizer.json` 26178678 bytes sha256 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6 (BPE, 199998 base vocab entries). The bounded GGUF probe of `Inkling-2-Mini-UD-IQ1_S.gguf` bytes 0-16777215 has sha256 87dfcdffd5f422312d54bbe180317dbab93d88a37a8bc0141125ddc8e731ba76, GGUF v3, 744 tensors, 63 KVs; the out-of-band bounded probe measured byte equality for `tokenizer.chat_template` (6868 bytes, same sha256). The offline checker verifies only that the frozen digests and lengths are internally consistent and source-pinned and cannot observe live GGUF drift. Long token/token-type/merge arrays are not claimed to be fully validated.
- Real checker run from the fork root: exit 0, verdict PASS, blocker empty, 26/26 checks, speed_claim null, no_weights true, no_engine_run true. Frozen facts: eos `<|content_model_end_sampling|>` id 200006 equals eot, pad `<|endoftext|>` id 199999, add_bos/add_eos/clean_spaces false, padded vocab 201024 > unpadded 200058 > eos > pad; converter sha256 aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7 and all 13 needles verified live.
- Fail-closed design: NO_GO sentinel written before any check, atomic `os.replace` final write, exact contract and summary key sets, checker self-hash pinned in the contract and a second literal pin in the tests, static no-network and no-cache-read self-checks, negative controls in isolated temp trees (tampered template bytes/digest, wrong token id and GGUF KV, missing converter needle, live source and checker hash drift, malformed or missing contract, stale PASS overwrite, sentinel-before-checks and atomic-write failure). The real-tree test restores the summary bytes it writes. The template checks are named `frozen_template_digest_consistency` and `frozen_template_length_consistency`, the summary `info` line says `template parity check FAILED` on parity failure instead of claiming byte identity, and `summary_shape` checks structure only so it stays true on NO_GO without adding a blocker. The two primary-source byte tests assert the contract-embedded sha256 and length against the pinned digests with no `/tmp` reads.
- Verification: new suite 43 passed; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 723 passed; `git diff --check` clean. Only the five new files plus this section are present in the diff; no src/, CMake, gguf-py or loopkit file was changed, no commit or push.
- Scope: out-of-band measured byte equality of the chat template and offline-verified consistency of bounded tokenizer metadata only. The offline checker cannot observe live GGUF drift. No weights, no engine run, no tokenization golden test on real weights, no timing or throughput. NO SPEED CLAIM; CycleAudit `claim<=ci_low repeats>=20 loops=3` remains mandatory for any future number. The section-3 marker update and item (b) both stay open.
## M48 - coordinated section-3 item (e) closure (2026-11-28, branch main)

- Closes the last unchecked cheap item in `loopkit/docs/INKLING_INTEGRATION.md` section 3: item (e), "that tokenizer / chat template (`tml-renderers`) matches", is marked RESOLVED by M47 as a frozen tokenizer/chat-template contract gate only. Item (b) real-weight conversion parity remains NO_GO_BLOCKED; items (a), (c), (d) and (f) are unchanged.
- Loopkit doc sha256 9b0993f68bd2169468c4beedb1d54522e7ce9bd3f1c3b1c94d4033120aa0affc -> 95f7595401bf534fa7e3d007423979e7246151678eb67655cd35d9f3660d07d3. Only the section-3 marker/paragraph and the section-5 notes changed; exactly one literal `[?]` remains (the label legend); added lines are ASCII-only and no new non-ASCII bytes were introduced.
- M47 evidence: contract `tools/audit/TOKENIZER_CHAT_TEMPLATE.json` sha256 998c58d244e66d5b2dd8b09fcd33ebee9e187b38ea95adf66779463186b2d9e7 and summary `M47_TOKENIZER_CHAT_TEMPLATE_SUMMARY.json` sha256 3fdc5c088c4a49008bee34f7cd386b021dd89aa3e01bbdd2d35d6f06a6dc6f20; 26/26 checks PASS, blocker empty, speed_claim null. The out-of-band bounded probe measured byte equality of `tokenizer.chat_template` (6868 bytes, sha256 53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc) with HF `chat_template.jinja`; the offline checker verifies frozen-digest/length consistency only and cannot observe live GGUF drift.
- Refreshed every current doc-hash pin in check_gate_semantics.py, check_quant_layout.py, check_outlier_premise.py, check_integration_doc_closure.py, GATE_SEMANTICS.json, GATE_SEMANTICS.md, QUANT_LAYOUT.json, QUANT_LAYOUT.md, OUTLIER_PREMISE.json, INTEGRATION_DOC_CLOSURE.json and INTEGRATION_DOC_CLOSURE.md (New doc sha256 line only). Historical hash records in this file, DECISIONS.tsv and the INTEGRATION_DOC_CLOSURE.md "Old doc sha256" line were left intact. OUTLIER_PREMISE.json digest 0d73a0c2de1e0e15632f55cc0024cdf4ce1b57d323671e38a6b23db7424533a6 -> f2dd8abb5592920602e6a8c15cfdb0dbcef94e3506285a9abc8a84af810c3935, and that new digest is pinned in check_outlier_premise.py.
- M38 closure gate extended in lockstep in check_integration_doc_closure.py and INTEGRATION_DOC_CLOSURE.json: M47 added to EXPECTED_MILESTONES, EVIDENCE and provenance milestones; new top-level m47_summary_sha256 and checker constant M47_SUMMARY_SHA256; new gated check m47_evidence_pins byte-pins the M47 summary and validates verdict PASS, empty blocker, 26/26 checks with 0 failed, speed_claim null, no_weights/no_engine_run true and the historical doc_note; new section3_item_e needle group; M46 and M48 closure-note needles; DESCRIPTION mentions M47/M48. Now 9 resolved needles, 11 needle groups and 23 checks. Checker sha256 0db6db1437a0b12896d59388c50bbd96b135fd476e8b666ecdfb259cb24d41a7 is pinned in the contract and as a second literal in the tests; contract sha256 afb2566341b2e95adaf75c8bdd164734f6b191051b227e8ca399dd9495a62cc4 is pinned in the tests. New negative controls tamper the M47 summary fields/bytes, the M47 contract pin and the section-3 item (e) needle; all force NO_GO.
- Regenerated from the fork root in dependency order, each exit 0 verdict PASS blocker empty speed_claim null: M30_GATE_SEMANTICS_SUMMARY.json sha256 a8273ed0cc601b177d2892cea64ab080b34224cc244ee456787ec4e585c3bf4c (23/23); M33_QUANT_LAYOUT_SUMMARY.json sha256 9501a87f9e1d937f613fff9b362d7d1a1dd459af7e0da69ee1ea662248dd6462 (28/28); M35_OUTLIER_PREMISE_SUMMARY.json sha256 97dda997409491e1057234206ca7fb9bf871945d952a8cb56603f95d341d6861 (27/27); M38_INTEGRATION_DOC_CLOSURE_SUMMARY.json sha256 e4cc7af59c18e3b64addb3aa4f9464ec360d837281a1d3c7cc97067214fbb1aa (23/23).
- Evidence-chain pins refreshed: EVIDENCE_CHAIN.json sha256 1e0300c7a8cab53602b565094386712fd9cafa1751d6148e7301af6da6f0d276 and check_evidence_chain.py sha256 ca57106ce641511d05aabe701021307369fe9c36f3c6a0e96b0902b55672e29b; regenerated M39_EVIDENCE_CHAIN_SUMMARY.json sha256 fb7ec46ee0cdd98e5c1bbc78af69bd6aa5a3dbb1c245e2a7de15bacb3cbfd6a6, exit 0 PASS 94/94. RUNTIME_EVIDENCE_CHAIN.json sha256 6cc30cab6acade6c98ffb52c3325cc1e5dca93998c20b0137a910be032b73b56 and check_runtime_evidence_chain.py sha256 4d90a692ebdf250ddac4f3666e506bc3a7de548e7a66527aae80d3182801e1aa; regenerated M43_RUNTIME_EVIDENCE_CHAIN_SUMMARY.json sha256 d6023ed61144bc84fb5eabbaf46cd5d4475cc139ac8ba1626df2b92e7271e637, exit 0 PASS 52/52. Both chain test literal pins were updated.
- Verification commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` -> 727 passed; `PYTHONPATH=src python3 -m pytest -q tests -m 'not kaggle'` from the loopkit root -> 40 passed, 1 deselected; the six regenerated checkers -> PASS with counts 23/23, 28/28, 27/27, 23/23, 94/94 and 52/52; both chains re-run after this section and the DECISIONS row were appended and still PASS; `git diff --check` clean in both repos; added lines ASCII-only with tabs only as DECISIONS.tsv field separators; no src/, CMake, gguf-py or engine files changed; no commit, push, issue or PR.
- Post-review fail-open fix (2026-11-28): independent adversarial review found that `check_m44_evidence_pins` and `check_m47_evidence_pins` byte-pinned only the summary files, so tampering the live M44/M47 contract could leave the gate PASS; both checks now hash the live `tools/audit/UPSTREAM_CLI_COMPAT.json` (sha256 5fb7e01e63c526844231daa6905ea7e78c9f5f37d85fbc595a0286bbae6b2ae6, pinned to the checker constant because the M44 summary carries no `contract_sha256` field) and `tools/audit/TOKENIZER_CHAT_TEMPLATE.json` (sha256 998c58d244e66d5b2dd8b09fcd33ebee9e187b38ea95adf66779463186b2d9e7, also required to equal the M47 summary's `contract_sha256`), with new isolated-tree negative controls that tamper each contract and require CLI exit 1 with a seeded PASS summary overwritten to NO_GO. Cascaded shas: closure checker 838d0c34eba0de7e0269d1bf905e4b02b3f07caa27f709073788c36a855c2c4d, closure contract 57cff9649902f9385edaf83efe19a075e4f2652102425e5e1be507bbd6e299e1, M38 summary e9c71e3c375e925204fa95fe2538a329c648489dd25f569453105044697c1f99, EVIDENCE_CHAIN.json 890313d7df78900c1369401752241b2d959c98b6fe3d0906ddcc2b794a1ab68d and checker 9de42b929607ac0369c6049c565cf3df38ddecea5d591389be883e198922bdef, M39 summary c83073b57ab412af541bf622c6fe69e60e015c7a723856b175f23ef3be44d8fe, RUNTIME_EVIDENCE_CHAIN.json 6196de81800bfddd859aed241100138f910e84786cfdf2e74bcda3b885df66fc and checker b6df6594b0a4dee61d4d8d714de37454cc9ae5310e651f2e1b602fd49e06cfbe, M43 summary 444a8876a161122d2c47344ee2866632d652f6937872f5829efe34fa49703339; fresh verification: all six checkers exit 0 PASS (M30 23/23, M33 28/28, M35 27/27, M38 23/23, M39 94/94, M43 52/52), full tools/audit pytest 729 passed, loopkit fast suite 40 passed 1 deselected, both contract-tamper negative controls fail closed, git diff --check clean in both repos; no DECISIONS.tsv row was added.
- Scope: documentation-contract closure only. No real weights, no engine run, no tokenization golden test, no GPU, no tensor/logits parity and no timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory before any future number. Item (b) real-weight conversion parity stays NO_GO_BLOCKED.

## M49 - real-weight NVFP4 expert dequant bit-exact gate (2026-11-28, branch main)

- Closes the first bounded, weight-bearing step of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md`: "whether the converter's FP32 expansion
  of experts preserves the no-conversion-loss claim bit-for-bit on real weights".
  All cheap contract gates M29-M48 were closed, but none had touched a real
  checkpoint byte. Full item (b) conversion parity remains NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256:
  contract `REAL_WEIGHT_DEQUANT.json` 78581e87ae76fe7cf2e8d5b5d395a0605f66d5b2c0778da0b605a78d60441b9a,
  checker `check_real_weight_dequant.py` 5216c7ad7a453fbfefa8715a3e5d727544b1c6a6f1da97af5875791e7ff77e7d,
  tests `test_real_weight_dequant.py` 511ad8ecc955492b5a1007fa19ebf768116b612a281e1f21c635d59910e138e4,
  scope doc `REAL_WEIGHT_DEQUANT.md` 6113b8173d747936c485a242b4e7955ba02d1bf89f11926dee551d866b46deb4,
  generated summary `M49_REAL_WEIGHT_DEQUANT_SUMMARY.json`
  8200d5e504ed00fe2652f8ffe2558f065a6c167f39ea779ce4e061444f389abf.
- Method: out-of-band bounded HTTP range reads of the real HF
  `thinkingmachines/Inkling-2-Mini` single safetensors (header bytes 0-148415,
  148416 B, sha256 a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, 1245 tensors, data base 148416). Slice: expert 0 of
  `model.llm.layers.0.mlp.experts.w13_weight`, logical rows 0:16:2 (8 rows).
  Packed U8 bytes 9216 B at absolute 9206458464 sha256
  7974f9e95fd1027cf9277434f2f4d18eb6f2f5998f29a946eb8b073a66e8e041; F8_E4M3
  scale bytes 2304 B at 3855575136 sha256
  ff0597548d78a0ef504e32dc19a74a32f68bccce45886cb660f4f62000c6bf9a; amax 4 B
  at 664512 sha256 84316527041dd399bbe1cfd8be01ad777229f59021ba827e325ce9e373972bc0
  (float32 0.1211204081773758); denominator 4 B at 665024 sha256
  0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa
  (float32 2688.0). All four blobs are embedded base64 in the contract; the
  offline checker makes no network calls and never reads a probe/cache path.
- The checker calls the REAL `conversion/inkling2.py::_dequant_expert_chunk`
  (source sha256 aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7)
  on eager tensors built solely from the embedded real bytes, and compares all
  18432 resulting float32 bit patterns with an independently written E2M1/E4M3
  reference (literal tables, no converter/loopkit import). Both produce shape
  (8, 2304) float32 sha256
  9547aea0c06faaac021399f73c1f6ce4b556f57fc7615d220beaf00df84b0150, 0 differing
  bits. The 18432/18432 nibble recovery is recorded as an INTERNAL regression
  invariant, not independent correctness proof.
- Fail-closed design: NO_GO sentinel before checks and before any output
  directory creation; atomic `os.replace` final write; exact top-level contract
  and summary key sets; checker self-hash and committed-summary digest pinned as
  literals plus independent test literals; live sha256 pins for the converter,
  `conversion/base.py` (614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef),
  `gguf-py/gguf/lazy.py` (dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1)
  and the sibling witness `loopkit/src/loopkit/nvfp4.py`
  (80647d634df468e9107b53d7b6701f6e7f01c0a6d0e6922d595420084f77bc33, hashed but
  never imported); slice identity fields drive the converter call; static
  no-network and no-probe-read self-checks. If every write primitive fails, the
  checker emits `stale_summary_cleanup_failed`, exits 1 and tells consumers to
  trust the exit status rather than an unwritable stale file.
- Two Hy4 Flash subagents (implementation plus independent adversarial review,
  then a second re-review): first review found 3 HIGH (vacuous witness pin,
  stale PASS on failed writes, unauthenticated committed summary), 2 MEDIUM
  (unpinned dependency closure, decorative slice identity) and 3 LOW, all fixed
  and re-verified; re-review found no CRITICAL/HIGH and one MEDIUM (all-write
  primitives failing), fixed by explicit warning and an honest doc caveat.
  Negative controls in isolated temp trees: tampered blobs/digests, wrong shape
  and offsets, changed expert/layer/tensor, missing or drifted needles/hashes,
  tampered/deleted witness and dependencies, tampered committed summary, stale
  PASS overwrite, sentinel/final/all-write failures and malformed contracts.
- Local tests: real checker exit 0, verdict PASS, 30/30 checks, blocker empty,
  speed_claim null, byte-identical on rerun; new suite 46 passed; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 775 passed;
  loopkit fast suite 40 passed, 1 deselected; M39 and M43 chain gates still PASS
  after this section and the DECISIONS row were appended; `git diff --check`
  clean; all five new files 0 non-ASCII bytes and 0 literal tabs. No src/,
  CMake, engine, loopkit doc, Kaggle kernel, network-by-checker, issue or PR.
- Scope: dequant-math bit-exactness on 8 rows x 2304 values from one expert of
  one layer of a real checkpoint. NOT full checkpoint conversion parity, NOT
  tensor or logits parity, NOT an engine run, NOT graph execution and NOT timing.
  NO SPEED CLAIM; CycleAudit `claim<=ci_low repeats>=20 loops=3` remains mandatory.
  Section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and an
  independent ModelOpt reference.

## M50 - real-weight rank-64 loop-controller BF16-to-F32 no-loss gate (2026-11-28, branch main)

- Closes the next bounded slice of section-3 item (b) after M49: the converter's
  F32 storage of the rank-64 cross-pass gain/forget controllers on a real
  checkpoint core layer. Routing-relevant tensors, not just expert dequant
  math, are now checked against real bytes. Full item (b) remains
  NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/`: contract
  `LOOP_CONTROLLER_F32.json` sha256
  9e26485a82a9b8e241b3d8d9e23904ceba41ea62771cf1a538b1d951a99b1add, checker
  `check_loop_controller_f32.py` sha256
  0d7325af84d20eb679d5b7da6a6a25f9da56d1002802fd047ee2d3223ac73097, tests
  `test_loop_controller_f32.py` sha256
  7fbad075bea8c0ccbf500b60b3ec59ccce857a3e5504d6b395543b9320bc63c7, scope doc
  `LOOP_CONTROLLER_F32.md` sha256
  cdb2211455ddb9dacc757cd0bad844e35a282fda62af1f617240d6da1df762ec, generated
  `M50_LOOP_CONTROLLER_F32_SUMMARY.json` sha256
  4d911dfcae5cb47eea1d632a9b517ce987afe04567c4ab94a8e93416d4b79e90.
- Method: out-of-band bounded HTTP range reads of the real HF
  `thinkingmachines/Inkling-2-Mini` safetensors (header bytes 0-148415,
  148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors). Two slices from layer 6
  (the first core layer of the 3-pass loop): `controllers.mlp.gain_weight`
  BF16 [2304,64], 1024 B at absolute 2113066848, sha256
  e7f515df0b8bcc3127dc7cb95c9551afd96830e7d43ff1086de77f5d0b8d0db6, and
  `controllers.mlp.forget_weight` BF16 [2304,64], 1024 B at absolute 2112771936,
  sha256 41d291394f49afb48ffd2078648d65772aeaf81d858c14f35ebdc5c0862f92c8.
  Both are rows 0:8 of 64 columns (512 BF16 values each). Both blobs are
  embedded base64 in the contract; the offline checker makes no network call
  and never reads a probe or cache path.
- The checker calls the REAL converter APIs: `Inkling2LoopModel.filter_tensors`
  normalizes `model.llm.` to `model.`, gguf-py
  `TensorNameMap(MODEL_ARCH.INKLING2_LOOP, 24).get_name(...)` plus the converter
  suffix yields `blk.6.loop_ffn_ctrl_gain.weight` and
  `blk.6.loop_ffn_ctrl_forget.weight`, and the real
  `Inkling2LoopModel.tensor_force_quant` returns `F32` for both. Dependency
  closure is hash-pinned: `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py` 614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/tensor_mapping.py` c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/constants.py` f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/lazy.py` dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exact evidence: for each slice `torch.frombuffer(...dtype=bfloat16).float()`
  and an independent pure-python decoder (each 16-bit BF16 code shifted left 16
  into an IEEE754 F32 bit pattern, no torch or converter tables) produce the
  same 2048 F32 bytes, 0 differing bytes. Gain F32 sha256
  eb350028bd5ccff4da799592fa7fa7b62aa6d360d3ab7747a65fc5ec61c635ed; forget
  F32 sha256 a2faadc53e137e466999eb16fd4c7ebbf0cb3ebb77dbf7f3b74047c5ab14fb75.
  A cast-back-through-torch BF16 roundtrip recovers 512/512 values per slice;
  it is labelled an internal regression invariant only, not independent
  correctness proof.
- Fail-closed design: NO_GO sentinel before checks and before output-directory
  creation, atomic `os.replace` final write, exact top-level contract and
  summary key sets, checker self-hash and committed-summary digest pins, live
  source pins, static no-network and no-probe-read self-checks, converter
  exceptions recorded in `info` while still failing closed. The canonical
  summary is mandatory by default: a missing summary is NO_GO. A `--bootstrap`
  flag (default off) permits first-time generation into an output path; its
  bytes are identical to the canonical file and the lineage is disclosed in
  `info`. Negative controls use isolated temp trees only and cover tampered
  blobs/digests, wrong shape/offset/mapped name, source and needle drift,
  deleted/tampered committed summary, stale PASS overwrite, sentinel/final/all
  write failures, bootstrap bypass and malformed or extra-key contracts.
- Two Hy4 Flash subagents (implementation plus independent adversarial review,
  then a fix pass): review found 1 MEDIUM (a missing canonical summary still
  passed vacuously) and 3 LOW (a tautological roundtrip check, a test that
  wrote the real tree, swallowed converter diagnostics with obfuscated tokens),
  all fixed and re-verified. Canonical checker exit 0, verdict PASS, blocker
  empty, 32/32 checks, differing bytes gain 0/2048 and forget 0/2048.
- Commands from the fork root: `python3 tools/audit/check_loop_controller_f32.py
  --root .`; `python3 -m pytest -q tools/audit/test_loop_controller_f32.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`;
  `python3 tools/audit/check_evidence_chain.py --root .`;
  `python3 tools/audit/check_runtime_evidence_chain.py --root .`;
  `git diff --check`.
- Local tests: checker PASS 32/32 with empty blocker; new suite 49 passed plus
  3 subtests; full `tools/audit` suite 824 passed plus 3 subtests; loopkit fast
  suite 40 passed, 1 deselected; M39 evidence chain PASS 94/94 and M43 runtime
  evidence chain PASS 52/52 after the DECISIONS row and this section were
  appended; `git diff --check` clean; all five new files have 0 non-ASCII bytes
  and 0 literal tabs. No `src/`, CMake, engine, loopkit doc, network-by-checker,
  Kaggle kernel, issue or PR.
- Scope: BF16-to-F32 upcast bit-exactness on 8 rows x 64 columns of the gain and
  forget controllers of layer 6 of a real checkpoint, plus live verification
  that the converter stores those routing tensors as F32. NOT full checkpoint
  conversion parity, NOT tensor or logits parity, NOT an engine run, NOT graph
  execution and NOT timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`,
  `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3
  item (b) stays NO_GO_BLOCKED without a full checkpoint and an independent
  ModelOpt reference.

## M51 - real-weight MXFP8 expert dequant bit-exact gate (2026-11-28, branch main)

- Closes the MXFP8 (E4M3 weight / UE8M0 scale) branch of section-3 item (b) on
  one bounded real slice after the NVFP4 M49 gate: expert 0, rows 0:8:1, layer
  20 `w13_weight`. Full item (b) remains NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/`: contract
  `MXFP8_EXPERT_DEQUANT.json` sha256
  9540aecbe9ab707763dec1da049c921c36a6022078ee8016497f6d910faa9fb4, checker
  `check_mxfp8_expert_dequant.py` sha256
  e9f3e88a9217c94de6bba68e396b4e5f8daf251d8b6170ebfbd11e045abe39b2, tests
  `test_mxfp8_expert_dequant.py` sha256
  b5cca18f78e863e75f0f1823dbe7e759a8e2bb3d474b697db7bb0081ee7eb61d, scope doc
  `MXFP8_EXPERT_DEQUANT.md` sha256
  a641de55582c1b53184766c5d76a1e7762caaea8dc5cbffc303ea353b99d9d17, generated
  `M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json` sha256
  77101ba7003898ed14c774e4407bcc775403fd2118454cb9f359d86bea01508d.
- Real head facts: header sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247, header
  len 148408, data base 148416, 1245 tensors. Weight slice at 4683688032,
  18432 bytes, sha256
  65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf; scale
  slice at 15831361632, 576 bytes, sha256
  337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba. Scale
  bytes min 113, max 115, no byte 255.
- Live dependency pins verified before pinning: `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exact evidence: the real converter `_dequant_expert_chunk` with amax=None
  and denominator=None and an independent pure-numpy E4M3/UE8M0 decoder (32-element
  block, no converter table import) both produce shape (8, 2304) float32, 18432
  finite values, sha256
  5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4, with
  0/73728 differing bytes.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary key sets, self-hash and committed-summary digest
  pins, live source pins and converter needles, static no-network and
  no-probe-read self-checks. The canonical summary is mandatory by default;
  `--bootstrap` into `--out` generated it first and the output was copied into
  place. Negative controls stay in isolated temp trees; the single real-tree
  test restores summary bytes. The checker reads only embedded base64; it makes
  no network calls and reads no cached checkpoint. A documented caveat: if all
  write primitives in the audit directory fail, a stale PASS summary may remain
  readable on disk while the checker exits nonzero with an in-memory NO_GO, so
  only the exit status is authoritative in that case.
- Local tests: new suite 52 passed; full `tools/audit` suite 876 passed plus 3
  subtests. Default checker exit 0, verdict PASS, blocker empty, 28/28 checks,
  differing_bytes 0; two consecutive runs byte-identical; `git diff --check`
  clean; all five files 0 non-ASCII bytes and 0 tabs.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_mxfp8_expert_dequant.py --root .`; `PYTHONPATH=../loopkit/src:gguf-py
  python3 -m pytest -q tools/audit/test_mxfp8_expert_dequant.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `git diff --check`.
- Scope: MXFP8 dequant bit-exactness on 8 rows x 2304 values from expert 0 of
  layer 20 of a real checkpoint. NOT full checkpoint conversion parity, NOT
  tensor or logits parity, NOT an engine run, NOT graph execution and NOT
  timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3`
  remains mandatory for any future number. Section-3 item (b) stays
  NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference.

## M52 - real-weight expert w2 dequant bit-exact gate (2026-11-28, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49 (NVFP4 w13), M50 (rank-64
  controller BF16-to-F32) and M51 (MXFP8 w13): the expert `w2` down-projection
  dequant for BOTH native precisions, checked against real HF checkpoint bytes.
  Full section-3 item (b) conversion parity remains NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256: contract
  `EXPERT_W2_DEQUANT.json` 01948602b837d341be8c7b98b05831a6f8e229a9ea6aed020eb314db21ca5928,
  checker `check_expert_w2_dequant.py` 7550d88db113496fd5a7e80a6d2a8a659598df9520a561d3fc407f817e199cef,
  tests `test_expert_w2_dequant.py` 203ca47ee88b4db9b022dd2ccfb4a022db1540757e227e57abb34b111e800019,
  scope doc `EXPERT_W2_DEQUANT.md` b676f7732789a4ce0de8841c80c99d3a5bdbf7d93dc7a186e5b8d72c0a7bebfc,
  generated `M52_EXPERT_W2_DEQUANT_SUMMARY.json` 468c48c3794839016760635e2123897cb2d5dcd8982db32cec2aa2f51e97df26.
- Honest pre-pin correction: the first probe used raw safetensors `data_offsets`
  as absolute file offsets, so it captured bytes 148416 too early (the tail of
  `w13`), not real `w2` weights. This was detected before any pins were frozen;
  all six slices were re-fetched at `data_offset + data_base(148416)`, and the
  corrected bytes were re-verified byte-for-byte. No first-probe bytes or
  digests survive in any artifact. Disclosed in the contract provenance note,
  the checker summary `info`, and the scope doc.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1245 tensors). The offline checker makes
  no network call and opens no probe/cache path.
- NVFP4 slice: layer 0, expert 0, rows 0:8:1. `w2_weight` U8 [128,2304,576]
  packed 4608 B at data_offset 9546048672 (absolute 9546197088), sha256
  f97516aba06e7d9528e25395b3eade0ea451106d4dae0920ba45a20c37f49a9d;
  `w2_weight_scale` F8_E4M3 [128,2304,72] 576 B at data_offset 3897894048
  (absolute 3898042464), sha256
  a41c95429167a9b2c061ce9c0c3c70021bed585a8ff152d28a6b8dd38c4bc588; amax
  0.2416560798883438 sha256
  5982aa60db55b4d189a62ddc3fd6e64abff8744084a53d092ccc1e2c194270b9 and
  denominator 2688.0 sha256
  0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa.
- MXFP8 slice: layer 20, expert 0, rows 0:8:1. `w2_weight` F8_E4M3
  [128,2304,1152] 9216 B at data_offset 5363016864 (absolute 5363165280),
  sha256 561ceb522547fce4f353fe37c37090138398db9c4ebbb8ee2fe54b19efc6c5d3;
  `w2_weight_scale` U8 [128,2304,36] 288 B at data_offset 15852446880
  (absolute 15852595296), sha256
  a13a526447a37504effc53ee15f397354607663bec2bb9f6cf0d0655f21dcf38; scale
  bytes 114..116, no byte 255.
- Bit-exact evidence: the real `conversion/inkling2.py::_dequant_expert_chunk`
  (sha256 aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7)
  and independent pure-numpy decoders (literal E2M1/E4M3 tables and UE8M0
  2^(b-127), no converter table import) both produce float32 shape (8,1152)
  with 9216 finite values: NVFP4 sha256
  ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c and MXFP8
  sha256 a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32,
  0/36864 differing bytes each. Dependency closure pins: `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef and
  `gguf-py/gguf/lazy.py` dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary key sets, checker self-hash and committed-summary
  digest pins, live source pins and anchored needles for both dequant branches,
  static no-network and no-probe-read self-checks, canonical summary mandatory
  by default with default-off `--bootstrap`. Independent Hy4 Flash adversarial
  review: 0 CRITICAL/HIGH, 1 MEDIUM and 5 LOW; fixes applied: the summary
  `info` lines now report a parity failure instead of claiming bit-exactness on
  a NO_GO run, and the scope doc states that `--out` runs write the sentinel and
  verdict only to the requested path (exit status authoritative). Negative
  controls stay in isolated temp trees.
- Local tests: checker exit 0, verdict PASS, 32/32 checks, differing_bytes 0,
  byte-identical on rerun; targeted suite 55 passed; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 931 passed
  plus 3 subtests; loopkit fast suite 40 passed, 1 deselected; M39 wiring chain
  PASS 94/94 and M43 runtime chain PASS 52/52 after this section and the
  DECISIONS row were appended; `git diff --check` clean; all five new files have
  0 non-ASCII bytes and 0 literal tabs. An earlier full-suite run showed mass
  failures from /tmp write quota; after stale pytest temp state was cleared the
  same suite passed 931/931, so those failures were environmental, not gate
  failures. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py, loopkit
  doc, engine rebuild, network-by-checker, Kaggle kernel, issue or PR.
- Scope: dequant bit-exactness on 8 rows x 1152 values from expert 0 of layer 0
  (NVFP4) and expert 0 of layer 20 (MXFP8) of a real checkpoint, completing w2
  coverage beside M49/M51's w13. NOT full checkpoint conversion parity, NOT
  tensor or logits parity, NOT an engine run, NOT graph execution and NOT
  timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3`
  remains mandatory for any future number. Section-3 item (b) stays
  NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference.

## M53 - real-weight MoE router gate bit-exact gate (2026-11-29, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49/M50/M51/M52: the layer-0 MoE
  ROUTER tensors `gate.weight` (BF16 to F32) and `gate.bias` (F32 to
  `e_score_correction_bias` to `exp_probs_b.bias`), directly relevant to
  union-resident MoE routing. Full section-3 item (b) stays NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256: contract
  `ROUTER_GATE_F32.json` a153ff773b6bab22117f04e0a6016690a9a7b33a722edb3ee8858c39d09b0ba6,
  checker `check_router_gate_f32.py`
  e5f35d676c1d1ad44342e5deed30234df65480dc6395a266d6bb315daef6d1e9,
  tests `test_router_gate_f32.py`
  070b5047a4cefc6d30f947dee619f3ce06e7958630d328a09a9cb18dc8b73c3e,
  scope doc `ROUTER_GATE_F32.md`
  efc445c272541e96d09cded3bf362099a8b811267f2f1b6aa8ebe18e580382a2,
  generated `M53_ROUTER_GATE_F32_SUMMARY.json`
  64ed5e000e93172bf05a621a79bab6e25ccf50c88d617a7cd6d698fdbbf0665f.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors). The checker decodes only
  embedded base64; no network call and no cached checkpoint/probe read.
- `gate.weight` BF16 [128,2304] rows 0:8:1, data_offsets [981178272,
  981768096], absolute start 981326688, 36864 B, sha256
  322f95a13ba9e3eb1ebd5583879df4ab016d661bf74e7d87e90992287b346474. Both the
  independent pure-python `code << 16` decoder and torch `bfloat16.float()`
  give 73728 B, 18432 finite values, sha256
  a033519a5c9d5f9076dd717ba8c70225979ffbd92e930f27ea6438c10401a3fc, 0/73728
  differing bytes. `gate.bias` F32 [128], data_offsets [517128, 517640],
  absolute start 665544, 512 B, sha256
  e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814; F32
  identity, 128 finite values, 0/512 differing bytes.
- Live converter: `filter_tensors` gives `model.layers.0.mlp.gate.weight` and
  `model.layers.0.mlp.gate.e_score_correction_bias`; `TensorNameMap.get_name`
  is None for `gate.weight` so base `map_tensor_name` gives
  `blk.0.ffn_gate_inp.weight`; for `gate.bias` the map gives `blk.0.exp_probs_b`
  and `modify_tensors` appends `.bias` to give `blk.0.exp_probs_b.bias`.
  `_tensor_requires_f32` is True for both (FFN_GATE_INP at n_dims 2 and
  n_dims <= 1). The minimal instance is made with `object.__new__` and the
  required fp8/map attributes; no model load and no checkpoint read.
- Dependency pins (live sha256): `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/constants.py`
  f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/tensor_mapping.py`
  c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
  Four of these live under `dependencies`; `conversion/inkling2.py` is pinned
  under `converter` and is checked live alongside them. All five anchored
  needles from the out-of-band facts are asserted: three in
  `conversion/inkling2.py` and two in `conversion/base.py`.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary key sets, checker self-hash and
  committed-summary digest pins, static no-network and no-probe-read checks plus
  an AST allowlist of the checker's file-read call sites. Canonical summary
  mandatory by default; default-off `--bootstrap` regenerated it first. A
  bootstrap run with a non-canonical `--out` now reports the real output path and
  is explicitly labeled `BOOTSTRAP PASS (uncommitted)`, so exit 0 there never
  masquerades as a committed gate result; canonical bytes are regenerated by
  `--bootstrap` with no `--out`. Because the canonical summary is also the
  sentinel target, an interrupted run leaves NO_GO there and recovery is the
  documented delete-plus-canonical-bootstrap regeneration. Negative controls stay
  in isolated temp trees; the one real-tree test restores summary bytes. Caveat:
  if all write primitives fail, a stale PASS may remain readable while the
  checker exits nonzero with an in-memory NO_GO, so only exit status is
  authoritative in that case (also for `--out`).
- Local validation: canonical checker exit 0, verdict PASS, blocker empty,
  33/33 checks, differing_bytes 0/0; two consecutive runs byte-identical;
  targeted suite 47 passed plus 4 subtests; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 978 passed
  plus 7 subtests after stale pytest temp state (1.6 GB under `/tmp`) was moved
  aside, matching the environmental failure M52 documented; loopkit fast suite
  40 passed, 1 deselected with `PYTHONPATH=src`; M39 wiring chain PASS 94/94 and
  M43 runtime chain PASS 52/52 after this section; `git diff --check` clean; all
  five new files 0 non-ASCII bytes and 0 literal tabs. No `src/`, `common/`,
  `ggml/`, CMake, conversion, gguf-py, loopkit file, engine rebuild,
  network-by-checker, Kaggle kernel, issue or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_router_gate_f32.py --root .`; `PYTHONPATH=../loopkit/src:gguf-py
  python3 -m pytest -q tools/audit/test_router_gate_f32.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `git diff --check`.
- Scope: router storage precision and name-routing bit-exactness on 8 rows x
  2304 BF16 `gate.weight` values and all 128 F32 `gate.bias` values from layer 0.
  NOT full checkpoint conversion parity, NOT tensor or logits parity, NOT an
  engine run, NOT graph execution and NOT timing. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future
  number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and
  an independent ModelOpt reference.

## M54 - real-weight cross-pass message query (LOOP_MSG_QUERY) export bit-exact gate (2026-11-29, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49-M53: the cross-pass message
  queries that carry state between the 3 loop passes. This is the first real-weight
  gate aimed directly at the 3-pass looped graph wiring rather than at expert
  dequant or controller/router export. Full section-3 item (b) stays
  NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256: contract
  `CROSS_PASS_QUERY.json` 4ac00e5243da7a29660b0e77cbbfa3fe3f19b91f562065db760cb7372966d41b,
  checker `check_cross_pass_query.py`
  e35d9bb41c9f5ee502f74f780b784a7ac2b5f35c01f1d6ecfa80ee86670a85d9,
  tests `test_cross_pass_query.py`
  dcdf1089b0136aa6e8fb0f788907086964c2c05d9e11171a351de198303b71e9,
  scope doc `CROSS_PASS_QUERY.md`
  7d275e67b2b9b49b7ed846023f5413485c99ad2e30b96e1efb5b94c6ecb340aa,
  generated `M54_CROSS_PASS_QUERY_SUMMARY.json`
  1be2c2a5615d5f7f0e13a948628b13cf1da5187f07ca9946244fe0c397a8c0e8.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors and 1245 JSON keys including
  `__metadata__`). The checker decodes only embedded base64; no network call and
  no cached checkpoint/probe read.
- Real F32 [24,2304] cross-pass queries, bounded rows 0:2 slices:
  `model.llm.middle_cycle_cross_pass_queries` data_offsets [770208, 991392],
  absolute start 918624, 18432 B, sha256
  da3070b3c2795d39aaa57ae07f6b306663b3696c3176ce8729c6d334c90f41e8;
  `model.llm.middle_cycle_cross_pass_kv_queries` data_offsets [549024, 770208],
  absolute start 697440, 18432 B, sha256
  64d72809775a32e8daa72a4f8aa2a4ad4d1dcfb2cea07c998ad359f01462213b.
- Live converter: `filter_tensors` maps both `model.llm.` names to their
  `model.middle_cycle_cross_pass*` forms; both are `_query_kinds` keys with values
  `q` and `kv`; real loop config core 6..18, num_passes 3, gate_rank 64,
  is_varloop False. Both `modify_tensors` generators are consumed in q-then-kv
  order and emit 12 tensors `blk.6..blk.17.loop_msg_query.weight`, each [4,2304]
  F32, with `tensor_force_quant` returning F32 (integer 0).
- Bit-exactness: independent `numpy.stack` and `torch.stack` of `[q0, kv0, kv1,
  q1]` both give 36864 B, 9216/9216 finite F32 values, sha256
  8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda, with
  0/36864 differing bytes live-vs-numpy, live-vs-torch and numpy-vs-torch.
- Honest scope of the embedding: only rows 0:2 of q and kv are real. Rows 2:24 in
  the checker are zero padding required by the converter's whole-tensor shape
  validator; they are explicitly NOT claimed as real weights. Only the i=0 block
  6 export is verified against real bytes. Blocks 7-17 are checked for exact
  emitted names, shapes and dtype only, not for value parity.
- Dependency pins (live sha256): `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/constants.py`
  f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/tensor_mapping.py`
  c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary key sets, checker self-hash pinned in the contract
  plus test literal, committed-summary digest pinned in checker/test, static
  no-network/no-probe-read checks and AST file-read allowlist, canonical summary
  mandatory by default with default-off `--bootstrap`. Caveat inherited from M53:
  a bootstrap run with non-canonical `--out` reports `committed_summary_authentic`
  and `committed_summary_digest` as PASS even though no committed digest was
  verified; only the canonical default-run summary is authoritative, and if all
  write primitives fail a stale PASS may remain readable so exit status is
  authoritative then.
- Independent Hy4 Flash adversarial review: 0 CRITICAL/HIGH, 2 MEDIUM and 1 LOW.
  The 1245-vs-1244 tensor-count MEDIUM and a `tensor_force_quant` doc-argument LOW
  were fixed before commit with a coordinated hash re-freeze; the second MEDIUM
  (bootstrap/out over-reporting) is inherited from M53 and recorded above as an
  honest caveat rather than diverging from the established gate pattern.
- Local validation: canonical checker exit 0, verdict PASS, blocker empty, 35/35
  checks, three differing_bytes counts 0/36864, byte-identical on rerun; targeted
  suite 51 passed plus 4 subtests; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1029 passed
  plus 11 subtests; loopkit fast suite 41 passed with `PYTHONPATH=src`; M39
  evidence chain PASS 94/94 and M43 runtime chain PASS 52/52 after this section;
  `git diff --check` clean; all five new files 0 non-ASCII bytes and 0 literal
  tabs. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py or loopkit file
  edit, no engine rebuild, no Kaggle kernel, no issue or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_cross_pass_query.py --root .`; `PYTHONPATH=../loopkit/src:gguf-py
  python3 -m pytest -q tools/audit/test_cross_pass_query.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `git diff --check`.
- Scope: cross-pass query export bit-exactness on rows 0:2 of q and kv from the
  3-pass loop; NOT full-checkpoint conversion parity, NOT tensor or logits parity,
  NOT an engine run, NOT graph execution and NOT timing. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future
  number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and an
  independent ModelOpt reference.

## M55 - real-weight attention-stream (Q/K/V) rank-64 loop-controller BF16-to-F32 gate (2026-11-29, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49-M54. M50 verified the FFN/mlp
  gain/forget controller export at layer 6; M55 extends bounded gain/forget
  slice evidence to the attention stream (Q/K/V) at the same core layer, which
  carries the cross-pass gate math of the 3-pass loop. `*_ctrl_down.weight` and
  `loop_msg_query.weight` remain out of scope. Full item (b) stays
  NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256:
  contract `ATTN_LOOP_CONTROLLER_F32.json`
  532a6324b93173219ddf4b83406653b02fd31febf29f8dc2c8294ea4a8274ecb, checker
  `check_attn_loop_controller_f32.py`
  9d7dffe7a66b65881748708e6004c18d66c629bb6890fc7a3a05405226cfe643, tests
  `test_attn_loop_controller_f32.py`
  4651003ac9f6720e0c12d0330d211c781a85525219a2e0de73f9a4e3433984c8, scope doc
  `ATTN_LOOP_CONTROLLER_F32.md`
  63b33abd2fa3c72e151c57a8fb579a8dbeb677ba4f2828ddaa5bb1d9f7c42f43, generated
  `M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json`
  9246d31e29a4d8af633a7a1b8c1efd9de9ce8a1af8e4a372ab103bec067db316.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors). The checker decodes only
  embedded base64; it makes no network call and opens no cached checkpoint or
  probe path.
- Six real BF16 [2304,64] controller slices, rows 0:8 (1024 B each): attn gain
  mapped `blk.6.loop_q_ctrl_gain.weight`, data_offsets [2110559136, 2110854048],
  absolute start 2110707552, sha256
  28ba56eb49c4c97fbf0660fd83987af206f79aa6386ca34715aee10881b36dd9, F32 sha256
  9232f5f62d266931854881b108339eb942ca8b8cd4ff51c7a8762603e8086f1f; attn forget
  mapped `blk.6.loop_q_ctrl_forget.weight`, absolute start 2110412640, sha256
  342db9d223d41526872e67a675374b0a26582c2475fdc77d24c6c19bd5aadc74, F32 sha256
  aba6ce326510967d1d13312c9e8123cd64ef483754717d01d37f3ec52cff74e0; k gain
  mapped `blk.6.loop_k_ctrl_gain.weight`, absolute start 2111887200, sha256
  b0210751029db1921af52498e4ed4776487309765d56afed4b91289a0fc0040e, F32 sha256
  967065d653cfdc5f5ec0c9c0a9daa1cf270e586a9c4f8a0cb4a61b7dd518688a; k forget
  mapped `blk.6.loop_k_ctrl_forget.weight`, absolute start 2111592288, sha256
  3b973db23fc8f7de1178a20ddd1f5bfcdb08d7c9dc642dea60a0d3a66529db7b, F32 sha256
  8ddf9a2f2092b435aeae9617634c7d54b57f0cf1ce0d086dad934083e7b04e8f; v gain
  mapped `blk.6.loop_v_ctrl_gain.weight`, absolute start 2114246496, sha256
  8fb2fb7e4e7b99f45898be7dc2439ae75bea51b05f54d1212a17ca8f565a4669, F32 sha256
  11773b2790b887ad77a19e13e6c6a67267f30f895ad7631cec5b2247df910c6f; v forget
  mapped `blk.6.loop_v_ctrl_forget.weight`, absolute start 2113951584, sha256
  365c827182221f1f1e515f002b8a9982def1ad36f66673705b9a95cce7a8a26e, F32 sha256
  52db1394e3b05bc0dcb3130d6227c93a042f01d328aa1dc4030cc827c63e15c4.
- Live converter: `filter_tensors` normalizes `model.llm.` to `model.`;
  `TensorNameMap(INKLING2_LOOP, 24)` maps the six normalized names to the frozen
  GGUF names above; `tensor_force_quant` returns F32 (integer 0) for all six.
  Dependency closure pins (live sha256): `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/constants.py`
  f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/tensor_mapping.py`
  c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exactness: torch `bfloat16.float()` and an independent pure-python
  BF16-code-shift decoder both give 2048 F32 bytes and 512 finite values per
  slice, with 0 differing bytes for all six slices. The BF16 roundtrip is an
  internal regression invariant only, not an independent correctness proof.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary top-level key sets, checker sha256 pinned in the
  contract plus a second literal in tests, contract sha pinned in tests,
  committed summary digest pinned in checker and tests, live source sha pins,
  static no-network/no-probe-read self-checks plus an AST file-read allowlist,
  canonical summary mandatory by default with default-off `--bootstrap`. The
  finite-values and roundtrip checks require ALL six slices (not any one); a
  regression test covers the one-slice failure. Caveat inherited from M50/M53:
  a bootstrap run with a non-canonical `--out` reports the committed-summary
  checks as PASS without authenticating a committed digest, and if all write
  primitives fail a stale PASS may remain readable, so only the exit status is
  authoritative in those cases.
- Independent Hy4 Flash adversarial review: 0 CRITICAL/HIGH. Two MEDIUM findings
  were fixed before commit: the scope wording no longer claims complete
  controller coverage (`*_ctrl_down.weight` and `loop_msg_query.weight` are
  explicitly out of scope), and the per-slice finite/roundtrip aggregation was
  changed from OR to AND with a regression test. LOW/INFO notes: the summary
  `info` lines asserting runtime outcomes were made conditional on the measured
  checks, an unused numpy import was removed, and the `subTest` temp-tree reuse
  plus non-canonical bootstrap reporting are inherited from the M50 pattern and
  recorded as non-blocking.
- Local validation: canonical checker exit 0, verdict PASS, blocker empty,
  44/44 checks, differing_bytes 0/2048 for each of the six slices; byte-identical
  on rerun and on a fresh-tree `--bootstrap`; targeted suite 51 passed plus 21
  subtests; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q
  tools/audit` 1080 passed plus 32 subtests; loopkit fast suite 40 passed, 1
  deselected with `PYTHONPATH=../loopkit/src`; M39 wiring evidence chain PASS
  94/94 and M43 runtime evidence chain PASS 52/52; `git diff --check` clean; all
  five new files have 0 non-ASCII bytes and 0 literal tabs. No `src/`,
  `common/`, `ggml/`, CMake, conversion, gguf-py, loopkit file, engine rebuild,
  network-by-checker, Kaggle kernel, issue or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_attn_loop_controller_f32.py --root .`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q
  tools/audit/test_attn_loop_controller_f32.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`.
- Scope: BF16-to-F32 upcast bit-exactness on 8 rows x 64 columns of the Q/K/V
  gain and forget controllers of layer 6 only. NOT full-checkpoint conversion
  parity, NOT tensor or logits parity, NOT an engine run, NOT graph execution and
  NOT timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`,
  `loops=3` remains mandatory for any future number. `*_ctrl_down.weight` and
  `loop_msg_query.weight` remain out of scope; section-3 item (b) stays
  NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference.

## M56 - real-weight rank-64 down-controller (Q/K/V/FFN) BF16-to-F32 gate (2026-11-29, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49-M55. M50 verified the FFN/mlp
  gain/forget controllers, M55 the Q/K/V gain/forget controllers, and both
  explicitly left `*_ctrl_down.weight` out of scope. M56 verifies the four
  rank-64 down controllers (Q/K/V/FFN) of the same core layer 6. Full item (b)
  stays NO_GO_BLOCKED.
- Five new ASCII-only, tab-free files under `tools/audit/` with sha256:
  contract `CTRL_DOWN_F32.json`
  bdf595b71b1f8130d39ea41051148d8a7e4a7bd3db6dbf9e0a3fb3069ff0f3d7, checker
  `check_ctrl_down_f32.py`
  9ed311634185953dca579124cbe7b8bafb2cc3a38bf9b56d3e1632940a619fc0, tests
  `test_ctrl_down_f32.py`
  fcf5e55600d6eac475d175b0882c347f3646be48e5f1744fe5516c2569fe1c0d, scope doc
  `CTRL_DOWN_F32.md`
  e8374f8784607678a4b1732c4e664ebffeeefe6aeb0c4961c3dfbebe7ac7c510, generated
  `M56_CTRL_DOWN_F32_SUMMARY.json`
  d9d3b7c61519cfedcd147022970385ea5a99629ab94ad0e9752ff3cdc7353e65.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors), byte-identical to the
  header frozen by M49-M55. The checker decodes only embedded base64; it makes
  no network call and opens no cached checkpoint or probe path.
- Four real BF16 [64,4608] down-controller slices, each the leading 1024
  contiguous bytes (512 BF16 codes, row 0, columns 0..511): attn at absolute
  start 2109822816, sha256
  243811cd6ee85c9d6dd01b101db3bf22dee53e7c8992072616ef04a59b510199 -> F32
  sha256 9ce869bca29695366b5444179285d6da8682facedcd6c141d6cea38ac32d5041;
  k at 2111002464, sha256
  f4fd81b6094f2a350644d307c2f2d20084f05acebf3ffa12aecb4744d340c223 -> F32
  sha256 e991b5e68c4375dfd0bebbe636559d5cef7fabedc3b492c6a31d7dc2667dde2d;
  mlp at 2112182112, sha256
  9c45c4aa69170b63684236cd052dd954d934111f9dfb2d288b29102aa2610078 -> F32
  sha256 fee801063a8efc6eefdf736818cc30b592363ec9382885328c3e9328371ff857;
  v at 2113361760, sha256
  0874f57e1921e174ce3e11e928c00134e71d6890df9054db2617f7fb8d79bd7f -> F32
  sha256 e615108c85b67ef776b079828f54595da2a8ce669917e9f954b3d28b8d5b6434.
  Each `absolute_start = data_base + data_offsets[0]` and each span lies inside
  the real 589824-byte tensor extent.
- Live converter: `filter_tensors` normalizes `model.llm.` to `model.`;
  `TensorNameMap(INKLING2_LOOP, 24)` maps the four normalized names to
  `blk.6.loop_q_ctrl_down.weight`, `blk.6.loop_k_ctrl_down.weight`,
  `blk.6.loop_v_ctrl_down.weight` and `blk.6.loop_ffn_ctrl_down.weight`;
  `tensor_force_quant` returns F32 (integer 0) for all four. Dependency closure
  pins (live sha256): `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/constants.py`
  f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/tensor_mapping.py`
  c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exactness: torch `bfloat16.float()` and an independent pure-python
  BF16-code-shift decoder both give 2048 F32 bytes and 512 finite values per
  slice, with 0 differing bytes for all four slices. The BF16 roundtrip is an
  internal regression invariant only, not an independent correctness proof.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary top-level key sets, checker sha256 pinned in the
  contract plus a second literal in tests, contract sha pinned in tests,
  committed summary digest pinned in checker and tests, live source sha pins,
  static no-network/no-probe-read self-checks plus an AST file-read allowlist,
  canonical summary mandatory by default with default-off `--bootstrap`. The
  finite-values and roundtrip checks require ALL four slices (not any one); a
  regression test covers the one-slice failure. Caveats inherited from
  M50/M53/M55: a bootstrap run with a non-canonical `--out` reports committed
  checks as PASS without authenticating a committed digest, and if all write
  primitives fail a stale PASS may remain readable, so only the exit status is
  authoritative in those cases.
- Two Hy4 Flash subagents (implementation plus independent adversarial review:
  0 CRITICAL/HIGH; 1 LOW fixed before commit - the byte-hygiene test now asserts
  no CRLF as well as ASCII-only and no tabs; 4 INFO inherited caveats recorded:
  NO_GO F32 digest shape reporting, canonical-only digest check naming,
  all-writes-fail stale PASS, and unconditional digest/name info lines).
- Local validation: canonical checker exit 0, verdict PASS, blocker empty,
  38/38 checks, differing_bytes 0/2048 for each of the four slices;
  byte-identical on rerun; targeted suite 51 passed plus 15 subtests; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1131
  passed plus 47 subtests; loopkit fast suite 40 passed, 1 deselected with
  `PYTHONPATH=../loopkit/src`; M39 wiring evidence chain PASS 94/94 and M43
  runtime evidence chain PASS 52/52; `git diff --check` clean; all five new files
  have 0 non-ASCII bytes, 0 literal tabs and 0 CRLF. The first full-suite run
  hit `OSError: [Errno 122] Disk quota exceeded` from accumulated pytest temp
  artifacts; disposable `/tmp/pytest-of-*` dirs and this run's own review copies
  were removed and the full suite then passed unchanged. No `src/`, `common/`,
  `ggml/`, CMake, conversion, gguf-py, loopkit file, engine rebuild,
  network-by-checker, Kaggle kernel, issue or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_ctrl_down_f32.py --root .`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q
  tools/audit/test_ctrl_down_f32.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`.
- Scope: BF16-to-F32 upcast bit-exactness on the leading 512 BF16 codes of the
  Q/K/V/FFN down controllers of layer 6 only. NOT full-checkpoint conversion
  parity, NOT tensor or logits parity, NOT an engine run, NOT graph execution
  and NOT timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`,
  `loops=3` remains mandatory for any future number. Section-3 item (b) stays
  NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference.

## M57 - real-weight attention-residual query bank export bit-exact gate (2026-11-29, branch main)

- Closes the next bounded, weight-bearing slice of section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md` after M49-M56. M49-M52 covered expert
  dequant and w2, M50/M55/M56 the rank-64 controllers, M53 the MoE router gate
  and M54 the LOOP_MSG_QUERY cross-pass queries. No earlier gate covered the
  attention-residual query banks that carry cross-layer state into the three
  loop passes. M57 verifies the converter's +1 block-index shift for
  `attn_res.attn_queries.i`, the `[3,2304]` tail bank, F32 force-quant and byte
  pass-through on real HF bytes. Full item (b) stays NO_GO_BLOCKED.
- Five new ASCII-only, tab-free, CRLF-free files under `tools/audit/` with
  sha256: contract `ATTN_RES_QUERY.json`
  100e4d4e5f25ad252e5b081120a322b3c8be7c307b161f504c0e6809ff0c0066, checker
  `check_attn_res_query.py`
  1a2885c496c8901f6ff0a3a8b9b5f4add65cb976080eae50e40417a82a80f90d, tests
  `test_attn_res_query.py`
  fbbdf2e37d38ce4518545931365ff261a84d3cd6af87150bbd4c10d1944e4588, scope doc
  `ATTN_RES_QUERY.md`
  13dd245463b9033d43e01745762b7c7e5ecfdfe71868af582dc5b572d22b7fca, generated
  `M57_ATTN_RES_QUERY_SUMMARY.json`
  e82fc9728812a965ad318d7514c1470e7ca68453202496e9d69cc6e94c897f15.
- Header provenance: bounded out-of-band read of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors, 1245 JSON keys),
  byte-identical to the header frozen by M49-M56. The checker decodes only
  embedded base64; it makes no network call and opens no cached checkpoint.
- Four real F32 slices, each the leading 1024 bytes (256 values at flat offset
  0): `attn22` from `model.llm.attn_res.attn_queries.22` shape `[3,2304]`,
  data offsets [175104,202752], abs 323520, sha256
  bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff, filtered
  to `model.layers.23.attention_input.query` and mapped to
  `blk.23.attn_res_query.weight`; `attn6` from `attn_queries.6` [2304], offsets
  [248832,258048], abs 397248, sha256
  a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37 ->
  `blk.7.attn_res_query.weight`; `mlp6` from `mlp_queries.6` [2304], offsets
  [470016,479232], abs 618432, sha256
  98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4 ->
  `blk.6.ffn_res_query.weight`; `outq` from `attn_res.output_query` [2304],
  offsets [506880,516096], abs 655296, sha256
  9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411 ->
  `output_res_query.weight`.
- Live converter: `Inkling2LoopModel.filter_tensors` normalizes `model.llm.` and
  shifts `attn_queries.i` to `layers.i+1.attention_input.query`;
  `TensorNameMap(INKLING2_LOOP, 24).get_name(...) + ".weight"` yields the four
  frozen names; `tensor_force_quant` returns F32 (integer 0) via the pinned
  `_res_query.weight` rule; `modify_tensors` yields one float32 tensor of the
  declared shape whose bytes match the real slice on the leading 1024 bytes and
  the whole non-zero-tail test tensor. Dependency sha pins: `conversion/inkling2.py`
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  `conversion/base.py`
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  `gguf-py/gguf/constants.py`
  f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  `gguf-py/gguf/tensor_mapping.py`
  c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  `gguf-py/gguf/lazy.py`
  dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exactness: `torch.frombuffer(..., dtype=torch.float32)` and an independent
  pure-python `struct.unpack("<256f")`/`struct.pack` round-trip both reproduce
  the original 1024 bytes for each slice with 0/1024 differing bytes and all 256
  values finite. This is a storage-precision pass-through check, not a claim
  about converter correctness beyond the verified names and names' byte path.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract/summary key sets, checker sha256 pinned in the contract
  and a second literal in tests, contract sha pinned in tests, committed summary
  digest pinned in checker and tests, live source sha pins, static no-network and
  no-probe-read self-checks plus an AST file-read allowlist, canonical summary
  mandatory by default with default-off `--bootstrap`. The
  `committed_summary_digest` check is computed against the canonical variant even
  on `--out` runs, closing an inherited vacuous-check caveat. The
  `modify_tensors` pass-through uses a non-zero tail and has first-byte and
  tail-byte flip negative controls, closing an inherited tautology caveat.
- Two Hy4 Flash subagents (implementation plus independent adversarial review:
  0 CRITICAL/HIGH/MEDIUM; 2 LOW fixed before commit and 3 INFO caveats recorded:
  `real_weight_slice` is an attestation rather than machine-derived provenance,
  F32 decoder checks are storage round-trips rather than semantic validation,
  and the doc wording no longer implies item (b) closure).
- Local validation: canonical checker exit 0, verdict PASS, blocker empty,
  40/40 checks, differing_bytes 0/1024 for each of the four slices;
  byte-identical on rerun; targeted suite 51 passed plus 11 subtests; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1182 passed
  plus 58 subtests after disposable `/tmp/pytest-of-*` dirs were cleared to
  resolve a disk quota error; loopkit fast suite 40 passed, 1 deselected; M39
  evidence chain PASS 94/94 and M43 runtime evidence chain PASS 52/52;
  `git diff --check` clean; all five new files ASCII-only with 0 tabs, 0 CRLF.
  No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py, loopkit file, engine
  rebuild, network-by-checker, Kaggle kernel, issue or PR.
- Commands from the fork root: `PYTHONPATH=gguf-py python3
  tools/audit/check_attn_res_query.py --root .`;
  `PYTHONPATH=gguf-py python3 -m pytest -q
  tools/audit/test_attn_res_query.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not kaggle'`.
- Scope: F32 byte pass-through of the leading 1024 bytes of four real
  attention-residual query banks, the +1 block-index shift, the `[3,2304]`
  three-pass tail bank and force-quant F32. NOT full-checkpoint conversion
  parity, NOT tensor or logits parity, NOT an engine run, NOT graph execution and
  NOT timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`,
  `loops=3` remains mandatory for any future number. Section-3 item (b) stays
  NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference.

## M58 - real-weight cross-pass query export bit-exact gate for all 12 core layers (2026-11-29, branch main)

- Closes the explicit residual of M54 in section-3 item (b) of
  `loopkit/docs/INKLING_INTEGRATION.md`. M54 verified the i=0 block 6
  `loop_msg_query` export against real bytes and checked blocks 7..17 for
  names/shapes/dtype only. M58 verifies ALL 12 core-layer exports (blocks
  6..17) bit-exactly against real HF checkpoint bytes. Full item (b) stays
  NO_GO_BLOCKED.
- Five new ASCII-only, tab-free, CRLF-free files under `tools/audit/` with
  sha256: contract `CROSS_PASS_QUERY_ALL.json`
  016d139ba43693993bff5a04319c6ee818eafa5d07a98a3b24ead5d9f78a4823, checker
  `check_cross_pass_query_all.py`
  2b8c395206af75a2554b0eb35e0752a68a7f2f20e2a9e43466376afc49fdbe7c, tests
  `test_cross_pass_query_all.py`
  c541da46e9d8fd49081f8544963a7dfa9b2a15471f5f4a33fc3392cc53b73860, scope
  doc `CROSS_PASS_QUERY_ALL.md`
  51f695e7d9b0caa135acbc4a6c46ba8f0be8c91a5456682627c8b6cfbf189e57,
  generated `M58_CROSS_PASS_QUERY_ALL_SUMMARY.json`
  f422ef6dc8b719d31d47aad185bdf05ab7f5cfa222884ff650e2d9e4ffec3549.
- Header provenance: bounded out-of-band HTTP range reads of
  `thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors`, bytes
  0-148415 (148416 B, sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247,
  header_len 148408, data base 148416, 1244 tensors and 1245 JSON keys
  including `__metadata__`), byte-identical to the header frozen by M49-M57.
  Both full F32 [24,2304] banks were fetched as bounded ranges: q at absolute
  918624..1139807 (221184 B, sha256
  4eb20daee3ddc16eda2d22bc3f6230a69d740c63438b389b6f7e3dc1a15e1b3e) and kv
  at 697440..918623 (221184 B, sha256
  b47a4cb44926ab091354e42edd3262b8935eb8acaedf303fd2e22cace87b07cc). The
  first 18432 bytes of each bank reproduce M54's frozen row 0:2 digests
  exactly. The offline checker decodes only embedded base64; it makes no
  network call and opens no cached checkpoint or probe path.
- Live converter: the real `Inkling2LoopModel.filter_tensors` maps both
  `model.llm.middle_cycle_cross_pass*` names; both are `_query_kinds` keys
  with values q and kv; the loop config is core 6..18, num_passes 3,
  gate_rank 64, is_varloop False. Both `modify_tensors` generators are
  consumed in q-then-kv order and emit exactly 12 tensors
  `blk.6..17.loop_msg_query.weight`, each [4,2304] float32, with
  `tensor_force_quant` returning F32 (integer 0). A mismatched-row negative
  control raises `ValueError` live. Dependency sha pins: converter
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  base 614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  constants f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  tensor_mapping c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  lazy dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Bit-exactness: independent `numpy.stack` and `torch.stack` of
  `[q[2i], kv[2i], kv[2i+1], q[2i+1]]` for i=0..11 agree byte-for-byte with
  all 12 live exports: 110592/110592 finite F32 values, 0 differing bytes on
  every block and in aggregate. Per-block digests run from block 6
  `8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda`
  (matches M54) to block 17
  `a96e3151364d026ea524e5ccc7c8710b34ccde428628576d41b44cf95cbd4cb2`; the
  concatenated 442368-byte output sha256 is
  583b63f469b4174ffc14e7daaef0c6bc21e29b7e2e36d5847a6878b411cbfe47.
- Fail-closed design: NO_GO sentinel before checks and output-directory
  creation, atomic `os.replace` final write, exact contract/summary top-level
  key sets, checker self-hash pinned in the contract plus a second literal in
  tests, contract sha pinned in tests, committed-summary digest pinned in
  checker and tests, live source sha pins and 8 anchored needles, static
  no-network and no-probe-read checks plus an AST file-read allowlist,
  canonical summary mandatory by default with default-off `--bootstrap`.
  Independent Hy4 Flash adversarial review (0 CRITICAL/HIGH) found one MEDIUM
  overclaim: INFO lines asserted measured parity on NO_GO runs. Fixed by
  making the weight-honesty, bit-exact and M54-closure INFO lines conditional
  on the measured checks; PASS strings stayed byte-identical so the summary
  digest pin is unchanged. An isolated tamper probe with a corrupted embedded
  bank now returns NO_GO (6 failed checks) and reports `... FAILED` lines with
  the measured combined digest instead of claiming parity. Inherited caveats
  recorded: noncanonical `--out` bootstrap runs are labeled honestly and only
  the canonical default summary is authoritative; if all write primitives
  fail a stale PASS may remain readable so exit status is authoritative.
- Local validation: canonical checker exit 0, verdict PASS, blocker empty,
  48/48 checks, differing bytes 0 in every comparison, byte-identical on
  rerun; targeted suite 70 passed plus 24 subtests; full
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1252
  passed plus 82 subtests after stale disposable `/tmp/pytest-of-*` dirs were
  cleared (the same disk-quota condition M52/M53/M56/M57 recorded; the first
  run failed 595 tests for `Errno 122` and passed unchanged after cleanup);
  loopkit fast suite 40 passed, 1 deselected; M39 wiring evidence chain PASS
  94/94 and M43 runtime evidence chain PASS 52/52; `git diff --check` clean;
  all four new source/doc files have 0 non-ASCII bytes, 0 literal tabs and 0
  CRLF. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py or loopkit
  file was edited, no engine rebuild, no Kaggle kernel, no network call by the
  checker, no issue or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_cross_pass_query_all.py --root .`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q
  tools/audit/test_cross_pass_query_all.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `PYTHONPATH=../loopkit/src python3 -m pytest -q ../loopkit/tests -m 'not
  kaggle'`.
- Scope: all 12 real `LOOP_MSG_QUERY` exports on bounded full-bank slices of
  q and kv from the 3-pass loop, plus the converter's names, dtype and shape
  validator. NOT full-checkpoint conversion parity, NOT tensor or logits
  parity, NOT an engine run, NOT graph execution and NOT timing. NO SPEED
  CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains
  mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED
  without a full checkpoint and an independent ModelOpt reference.

## M59 - MoE routing and 3-pass loop config gate (2026-11-29, branch main)

- Closes the parameter-freezing premise for union-resident MoE routing and the
  3-pass looped graph after M49-M58 verified bounded real-weight conversion
  slices. Full section-3 item (b) stays NO_GO_BLOCKED; no weights, no engine
  run, no graph execution and no Kaggle kernel.
- Five new ASCII-only, tab-free, CRLF-free files under `tools/audit/` with sha256:
  contract `MOE_ROUTING_CONFIG.json`
  f10f7d46aeef7a29ab0a79b516df84146f847152972c4b6e68c164a63bc85e14, checker
  `check_moe_routing_config.py`
  f5af14582990a69e5600f0f5cc8e964180a9b6cdfe2ef6460125ee3a14eed816, tests
  `test_moe_routing_config.py`
  0a4d8de17fa96228b6c6c055cd1a091a84264ea5f6740ee3b7bb92d54fdc8372, scope doc
  `MOE_ROUTING_CONFIG.md`
  c0030e88f477c188faeecc8bb5e6db72e2f6af815feea6ecff9a9a9600840b08, generated
  `M59_MOE_ROUTING_CONFIG_SUMMARY.json`
  895b70852cebe520ad98472daf705e2e7c8e65ba6a8320c0919ec892ba4ba00e.
- Evidence: the exact 2722-byte HF `config.json` (sha256
  a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2) is embedded
  verbatim and byte-identical to the inline_verification.content field of
  `OUTLIER_PREMISE.json`. Its `text_config` yields `n_routed_experts = 128`,
  `num_experts_per_tok = 8`, `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`,
  `route_scale = 8.0`, `intermediate_size = 1152`,
  `n_layers_per_attn_res_block = 6` and loop `core_start 6, core_end 18,
  num_passes 3, gate_rank 64, is_varloop false`. The local fork toml (sha256
  8be0e650f90cb490af15057768fbe1d7cc9538f23f36edeb11ccd7c31d3a89eb) matches by
  digest and anchored needles. `outlier_dim = 2027` is labeled
  UNVERIFIED_LOCAL_HYPOTHESIS and is not used by the gate.
- Live converter: the real `Inkling2LoopModel.set_gguf_parameters()` chain through
  `Inkling2Model`, `TextModel` and `ModelBase` runs on a minimal `object.__new__`
  instance with no monkeypatch and a recording GGUF writer stub. All 37 calls are
  captured; 36 are gated by exact order and type-disciplined value, and
  `add_file_type` is recorded as a harness placeholder (`ftype = MOSTLY_BF16`)
  with empty `rope_parameters` explicitly disclosed. The routing subset (expert
  counts, softcaps, scale, attn-res block size and five loop writes) is gated from
  observed calls and cross-checked against the embedded config. Dependency sha
  pins: converter aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7,
  base 614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  gguf_writer 695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0,
  constants f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  OUTLIER_PREMISE.json
  f2dd8abb5592920602e6a8c15cfdb0dbcef94e3506285a9abc8a84af810c3935.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract and summary top-level key sets, checker self-hash pinned
  in the contract, committed-summary digest pin, live source pins and eleven
  anchored needles, static no-network and no-probe-read checks plus an AST
  file-read allowlist, canonical summary mandatory by default with default-off
  `--bootstrap`. `committed_summary_digest` is measured against the canonical
  variant on every non-bootstrap run, including `--out`; bootstrap `--out` runs
  are explicitly labeled uncommitted and their exit 0 is generation-only.
- Two Hy4 Flash subagents (implementation and independent adversarial review).
  The review found 1 MEDIUM (an unmeasured `committed_summary_digest` on `--out`
  runs) and 3 LOW (full-sequence type discipline, inaccurate stub wording, and a
  broader-than-code NO_GO INFO claim). All were fixed: the gate was reworked to
  the full 37-call chain with `same_value` on every gated call, harness
  placeholders were disclosed in the doc and every summary, the digest check was
  moved to the canonical variant for all non-bootstrap runs, the NO_GO INFO
  wording was narrowed, and pins were re-frozen twice. One stale test key mapping
  was fixed after the rework. Inherited caveats (all-writes-fail stale PASS,
  bootstrap generation-only exit) remain disclosed.
- Local validation: canonical checker exit 0, verdict PASS, 29/29 checks, 37
  captured calls, byte-identical on rerun; targeted suite 52 passed plus 10
  subtests; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q
  tools/audit` 1304 passed plus 92 subtests; loopkit fast suite 40 passed, 1
  deselected; M39 evidence chain PASS 94/94 and M43 runtime chain PASS 52/52;
  `git diff --check` clean; all five new files have 0 non-ASCII bytes, 0 literal
  tabs and 0 CRLF. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py or
  loopkit file was edited, no engine rebuild, no network call by the checker, no
  issue or PR.
- Commands from the fork root: `PYTHONPATH=.:gguf-py python3
  tools/audit/check_moe_routing_config.py --root .`; `PYTHONPATH=.:gguf-py python3
  -m pytest -q tools/audit/test_moe_routing_config.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `git diff --check`.
- Scope: config and converter-metadata parameter freezing only. NOT
  full-checkpoint conversion parity, NOT tensor or logits parity, NOT an engine
  run, NOT graph execution and NOT timing. NO SPEED CLAIM; CycleAudit
  `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future
  number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and
  an independent ModelOpt reference.

## M60 - F32-forced attention helper slices on core layer 6 (2026-11-29, branch main)

- Adds the next bounded slice of section-3 item (b): seven real BF16 leading
  slices from `model.llm.layers.6.*`, where the 3-pass loop graph and the
  union-resident MoE routing apply. PASS here means bounded converter naming,
  force-quant selection and F32 byte pass-through only. Full section-3 item (b)
  stays NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt
  reference; no full checkpoint, no engine run, no graph execution, no tensor or
  logits parity, no timing and NO SPEED CLAIM.
- Five new ASCII-only, tab-free, CRLF-free files under `tools/audit/` with sha256:
  contract `CONV_CLIP_F32.json`
  45fc24c13b31c962a1897b7765af2c94953d530408339d69fc57d2c384ed296c, checker
  `check_conv_clip_f32.py`
  31e38e8d57380cac5f57264f8f28565b3b6a4ea30acfc8becdabc0d041735b16, tests
  `test_conv_clip_f32.py`
  e9502c5f46df93a1edc47bdc0675a8b8b4a3dfbd8dc58f37f8b418cffb1c05e3, scope doc
  `CONV_CLIP_F32.md`
  158d2e028f10a292e1119ca2a40bc2bc271c8691217b62fbc96c70be29f96320, generated
  `M60_CONV_CLIP_F32_SUMMARY.json`
  f386dfcb94254f43af3726769d118d74281b5c0e595934427c5398298eb2bb29.
- Evidence: seven leading BF16 slices fetched out of band from the single HF
  safetensors, embedded as base64; raw digests dc968c79 (k_sconv, 1024 B),
  89876a51 (q_clip, 1024 B), 40eb8018 (rel_clip, 768 B), 0f960b12 (rel_bias,
  1024 B), f0c030b5 (v_sconv, 1024 B), adfe9a58 (attn_sconv, 1024 B) and
  04a5edd6 (mlp_sconv, 1024 B). Checkpoint header sha256
  a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247, header
  len 148408, data base 148416, 1244 tensors. No network call by the checker.
- Live converter: real `Inkling2LoopModel.filter_tensors`,
  `TensorNameMap(INKLING2_LOOP, 24).get_name` with suffixes
  `(".weight",".bias",".scale",".proj")`, `tensor_force_quant` at bid 6 and
  `modify_tensors` on synthetic full tensors seeded with independently decoded
  real BF16 values. Emitted names/shapes/force-quant:
  `blk.6.attn_k_conv.weight` [1024,4] F32,
  `blk.6.attn_q_clip.weight` [24,128] F32,
  `blk.6.attn_rel_clip.weight` [24,16] F32,
  `blk.6.attn_rel_bias.weight` [1024,16] F32 (transpose verified against the
  full input and at column 0),
  `blk.6.attn_v_conv.weight` [1024,4] F32,
  `blk.6.attn_post_conv.weight` [2304,4] F32 and
  `blk.6.ffn_post_conv.weight` [2304,4] F32 (squeeze dim 1). All seven
  force-quant values are 0. Dependency sha pins: converter
  aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7, base
  614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef,
  tensor_mapping c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463,
  constants f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b,
  lazy dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final
  write, exact contract and summary top-level key sets, checker self-hash pinned
  in the contract, committed-summary digest pin re-measured on every canonical
  run, fourteen anchored needles (force-quant/squeeze/transpose and seven
  tensor-map entries), static no-network and no-probe-read checks, canonical
  summary mandatory by default and default-off `--bootstrap` explicitly labeled
  generation-only. Independent adversarial reviews found four fail-open or
  binding gaps, all fixed: external modules are imported only after all 13
  integrity checks pass and verdict/summary builders are bound locally before
  import; `transitive_source_pins` freezes the exact 148-file Python source set
  under `conversion/` and `gguf-py/gguf/` with per-file sha256, so a tampered,
  added or missing transitive module fails before any import; `vars(builtins)`
  and the checker helper globals are snapshotted at startup and restored after
  the gated import and again before final verdict assembly; `hashlib.sha256`,
  `json.loads/dumps`, `os.replace` and the path read/write helpers are bound to
  local callables at startup and used by all integrity and verdict code. After
  the pin check passes, every pinned source is read once into an immutable
  absolute-path to bytes snapshot; the converter and all transitive pinned
  modules are compiled and executed from that snapshot by a `sys.meta_path`
  finder that never reads disk or `.pyc` and refuses unpinned modules, closing
  the time-of-check/time-of-use window. `summary_shape` re-derives verdict,
  blocker and counts from the checks dict, and a final `verdict_integrity` check
  fails closed on any mismatch. The differing-byte metric compares only
  like-sized decoded F32 buffers, the summary stores the measured live converter
  sha256, and the static cache-path guard pins the local `.bin` and header
  filenames.
- Local validation: canonical checker exit 0, verdict PASS, 52/52 checks,
  byte-identical summary on rerun; targeted suite 74 passed plus 17 subtests;
  full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`
  1378 passed plus 109 subtests with `TMPDIR` set to
  `work-m60/tmprv` (off a full /tmp quota);
  M39 evidence chain PASS 94/94 and M43 runtime chain PASS 52/52; twelve CLI
  negative controls (tampered slice digest, mutated force-quant needle, wrong
  mapped name, missing dependency, malformed contract, tampered committed
  summary, hostile verdict-forging converter, forged converter `.pyc`, forged
  `tensor_mapping.py` `.pyc`, unpinned `utility.py` builtins patch, unexpected
  `.py` file under `gguf-py/gguf/`, transitive hash mismatch) each exit 1 with
  NO_GO and overwrite a seeded stale PASS, with no hostile payload marker
  created; canonical runs with the forged `.pyc` files present stay PASS with no
  marker; a direct `builtins.all`/`sorted` patch cannot forge a PASS and leaves
  builtins restored; a deterministic post-pinning converter mutation is ignored
  by the snapshot loader, the finder refuses an unpinned module, and a
  gate-forced-open `hashlib.sha256` patch cannot forge the committed digest;
  `git diff --check` clean; all five new files have 0 non-ASCII bytes, 0 literal
  tabs and 0 CRLF. No engine rebuild, no network call by the checker, no issue
  or PR.
- Commands from the fork root: `PYTHONPATH=../loopkit/src:gguf-py python3
  tools/audit/check_conv_clip_f32.py --root .`; `PYTHONPATH=../loopkit/src:gguf-py
  python3 -m pytest -q tools/audit/test_conv_clip_f32.py`;
  `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit`;
  `git diff --check`.
- Scope: converter naming, F32 force-quant and byte pass-through on seven
  bounded real slices only. NOT full-checkpoint conversion parity, NOT tensor or
  logits parity, NOT an engine run, NOT graph execution and NOT timing. NO SPEED
  CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory
  for any future number.

## M61 - MoE router gate bit-exact gate for all 12 core loop layers (2026-11-29, branch main)

- M53 verified the MoE router gate (`mlp.gate.weight` BF16-to-F32 and
  `mlp.gate.bias` F32 identity) on layer 0 only. M61 generalizes the same
  check to all 12 core loop layers 6..17, where union-resident MoE routing and
  the 3-pass looped graph apply. No full checkpoint, no engine run, no Kaggle
  kernel.
- Real slices fetched once out of band from the HF safetensors by HTTP range
  reads: header bytes 0-148415 sha256
  `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`
  (148416 B, header_len 148408, data_base 148416, 1244 tensors). For each layer
  6..17, the leading 1024 B (512 BF16 values) of
  `model.llm.layers.N.mlp.gate.weight` [128,2304] and all 512 B (128 F32 values)
  of `model.llm.layers.N.mlp.gate.bias` [128] were embedded as base64: 24 blobs,
  24576 weight bytes and 6144 bias bytes.
- Five new ASCII tab-free CRLF-free tools/audit files sha256:
  `ROUTER_GATE_ALL.json` `6ee0fe534276d544f51356d1f6c3cc11506133d2c868ae413a76b0a2b8196ddd`,
  `check_router_gate_all.py` `da6649b1064b45db38135ff61e3eae8c974ac310d70ac121704a379391f1a9ec`,
  `test_router_gate_all.py` `1d9a444cf3c1049d3fbce6e3414a26efcf38e199db4b73ac4a1481d282170c78`,
  `ROUTER_GATE_ALL.md` `14d9a2fdd34662d5ed2abc9ec5e9d8b7763f8af2ff964ec72ef8ca594d761437`,
  `M61_ROUTER_GATE_ALL_SUMMARY.json` `299acb5ec582a92a3c8af3cd03c6ced558c9c5bf339ccb4aa1b214d770777450`.
- Live converter path per layer: `filter_tensors`, `TensorNameMap`/base
  `map_tensor_name` giving `blk.N.ffn_gate_inp.weight` and
  `blk.N.exp_probs_b.bias`, strict `_tensor_requires_f32`, strict F32-enum
  `tensor_force_quant` for gate.weight with `_fp8_e4m3_preserved` set to the
  source tensor, and `modify_tensors` byte pass-through. torch
  `bfloat16.float()` and an independent pure-python `code<<16` decoder agree on
  all 12 layers: 0/24576 differing weight bytes and 0/6144 differing bias
  bytes, 6144/6144 BF16 roundtrip values.
- Two Hy4 Flash subagents (implementation plus independent adversarial review)
  and a re-review: the first review found 1 CRITICAL poisoned-`.pyc` fail-open,
  1 MEDIUM bool-as-F32 sub-check and 1 LOW module-alias hash binding; all were
  fixed before commit by executing only the pre-hashed source bytes in a fresh
  module with pin verification before import and a private pycache prefix,
  strict F32 identity with bool/int rejection, and locally bound callables.
  Re-review found all prior findings resolved and no new CRITICAL/HIGH/MEDIUM.
  Forged `inkling2.pyc` and `base.pyc` with matching headers, a tampered blob,
  a tampered dependency and a tampered summary all fail closed; the forged pyc
  was confirmed non-vacuous against a stock `exec_module` loader.
- Verification: canonical checker exit 0 PASS 36/36, blocker empty, byte-stable
  on rerun; targeted pytest 53 passed plus 4 subtests; full `tools/audit`
  1431 passed plus 113 subtests; loopkit fast 40 passed 1 deselected; M39 chain
  PASS 94/94 and M43 chain PASS 52/52; `git diff --check` clean.
- Scope: bounded router precision and name routing only. NOT full-checkpoint
  conversion parity, NOT tensor or logits parity, no engine run, no graph
  execution and no timing. NO SPEED CLAIM; CycleAudit `claim<=ci_low`,
  `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3
  item (b) stays NO_GO_BLOCKED. No issue or PR filed.
## M62 - Rank-64 loop-controller bit-exact gate for all 12 core loop layers (2026-11-29, branch main)

- M50/M55/M56 verified the rank-64 loop controllers (FFN and Q/K/V gain/forget, and Q/K/V/FFN down) on layer 6 only. The 3-pass looped graph applies these gain/forget/down controllers on all 12 core layers 6..17, so wiring union-resident MoE routing and the 3-pass graph must not rest on single-layer controller evidence. Generalizes M55 and M56 to all core layers; no full checkpoint, no engine run, no Kaggle kernel.
- Real slices fetched once out of band from the HF safetensors by HTTP range reads: header bytes 0-148415 sha256 a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247 (148416 B, header_len 148408, data_base 148416, 1244 tensors). For each layer 6..17, 8 rows x 64 cols (1024 B) of the attn/k/v/mlp gain_weight and forget_weight [2304,64], and row 0 cols 0:512 (1024 B) of the attn/k/v/mlp down_weight [64,4608]: 144 slices, all embedded base64. Layer 6 reproduces all twelve frozen M50/M55/M56 digests before any pin was frozen.
- Five new ASCII tab-free CRLF-free tools/audit files sha256: LOOP_CTRL_ALL.json ceb0332ba66e58ce479211a0806d8ff9ae499390dc3bbaf2b655a62f1b815aca, check_loop_ctrl_all.py d4f094784c665ca322d5cbbb79e67b2a3a94a4e1dbf914ddffe98c35074a3f88, test_loop_ctrl_all.py df32129b263cdece8a3fb5cb7172de564bf006fa53896fac770619762fd84ecc, LOOP_CTRL_ALL.md de7dd5cb13c143ddced676f0dbedec0f75f0bbbc84c1007426141e7175a9c8df, M62_LOOP_CTRL_ALL_SUMMARY.json 02446f052f4b19d0c89182f86777c4c40fe8da041e8b2f8b810c96ee7586c1b0.
- Live converter path per slice: filter_tensors, TensorNameMap(INKLING2_LOOP,24)/base map_tensor_name giving blk.N.loop_{q,k,v,ffn}_ctrl_{gain,forget,down}.weight, strict F32-enum tensor_force_quant with bool/int rejection, and modify_tensors byte pass-through on a full-tensor probe. torch bfloat16.float() and an independent pure-python code<<16 decoder agree on all 144 slices; 73728/73728 BF16 roundtrip values are an internal regression invariant only.
- Fail-closed design: NO_GO sentinel before checks, atomic os.replace final write, exact contract/summary key sets, checker self-hash pinned in contract and second literal in tests, committed summary digest re-measured on every canonical run and not accepted from --out/--bootstrap (generation-only, labelled), 148-file transitive source snapshot loaded from immutable bytes with no disk/.pyc reads and a private pycache prefix, locally bound hashlib/json/os helpers with builtins restored, five anchored needles, static no-network/no-cache self-checks, AND aggregation across all 144 slices so a skipped or missing slice fails, summary_shape re-derivation and verdict_integrity final check.
- Two Hy4 Flash subagents (implementation plus independent adversarial review): review found 0 CRITICAL/HIGH/MEDIUM, 1 LOW doc needle-count error (fixed before commit) and 2 INFO (verdict_integrity re-derivation is structural rather than independent but authoritative checks and committed digest still enforce verdict; git diff --check is vacuous on untracked files, replaced by an explicit byte-hygiene check). Ten isolated-tree tamper probes all fail closed: tampered slice blob, tampered pinned dependency, forged converter .pyc (confirmed non-vacuous against a stock SourceFileLoader), tampered committed summary, extra unpinned .py, empty summary, forced write failure, TOCTOU source rewrite, baseline PASS, and bool/0/2 F32 lookalike rejection.
- Verification: canonical checker exit 0 PASS 35/35, blocker empty, byte-identical on rerun; targeted pytest 54 passed plus 4 subtests; full tools/audit pytest 1485 passed plus 117 subtests; loopkit fast 40 passed 1 deselected; M39 chain verdict PASS 94/94 and M43 chain verdict PASS 52/52; git diff --check clean; all five files ASCII, 0 tabs, 0 CRLF.
- Scope: bounded BF16-to-F32 storage precision, name routing and byte pass-through on 144 1024-byte controller slices on all 12 core layers. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing. NO SPEED CLAIM; CycleAudit claim<=ci_low, repeats>=20, loops=3 remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED. No issue or PR filed.

## M63 - fail-closed real-weight NVFP4 expert dequant bit-exact gate for all 12 core loop layers (2026-11-29, branch main)

- M49 verified NVFP4 w13 dequant on layer 0 only and M52 verified w2 dequant on layer 0 only. The union-resident MoE routing and 3-pass looped graph operate on core layers 6..17, so single-layer dequant evidence does not cover the core layers. M63 generalizes both gates to all 12 core loop layers 6..17; no full checkpoint, no engine run, no Kaggle kernel.
- Real slices fetched once out of band from the HF safetensors by HTTP range reads: header bytes 0-148415 sha256 a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247 (148416 B, header_len 148408, data_base 148416, 1244 tensors / 1245 JSON keys). For each layer 6..17, embedded w13 rows 0:16:2 (8 logical rows x 1152 packed bytes, 2304 F32 output columns) and w2 rows 0:8:1 (8 rows x 576 packed bytes, 1152 F32 output columns), each with packed/scale/amax/denominator blobs: 24 slices, 331776 F32 output values. Layer 0 reproduces the frozen M49 w13 digest 9547aea0c06faaac021399f73c1f6ce4b556f57fc7615d220beaf00df84b0150 and M52 w2 digest ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c exactly before any pin was frozen. The aggregate digest over the 24 ordered per-slice output digests is 9e2844cc7f46ad69614113394fbdc62889919997357853afe9efac6ed1205621.
- Five new ASCII tab-free CRLF-free tools/audit files sha256: EXPERT_DEQUANT_ALL.json ffd0a56fa8a45b4a01514d8edfc9e8e7e4c428d82ab1580c9df820d66cec6cb4, check_expert_dequant_all.py 3d1ea749e1ffa1c9d43fa5b0625e41456b95ddc7fb7c0c7d55b392d38019377b, test_expert_dequant_all.py 3137854c1ef15b590ffafa54328f437211a3e4f1237f21379aaab4025e6743e8, EXPERT_DEQUANT_ALL.md 492014754faf4e15af881f9639220667bd3f8e78b587a6e3bae5585ed91a75af, M63_EXPERT_DEQUANT_ALL_SUMMARY.json 816a47a24ee5e415db580651d73a68816a5e7502ce1379f89269e905746418ed.
- Live converter path per slice: the real _dequant_expert_chunk is called from immutable source bytes on fake tensors built from the pinned spec (w13 name w13_weight rows slice(0,16,2), w2 name w2_weight rows slice(0,8,1), expert 0). Per-slice converter digest, independent E2M1/E4M3 reference digest, converter-vs-reference byte equality, finite count and nibble roundtrip invariant are all enforced; aggregation is AND across all 24 slices with no skip on missing. A separate cross-check reruns layer 0 against the frozen M49/M52 digests.
- Fail-closed design: NO_GO sentinel before checks, atomic os.replace final write, exact contract/summary key sets, checker self-hash pinned in contract and second literal in tests, committed summary digest re-measured on every canonical run and not accepted from --out/--bootstrap (generation-only, labelled), 148-file transitive source snapshot loaded from immutable bytes with a private pycache prefix and no disk/.pyc reads, locally bound hashlib/json/os helpers with builtins restored, 10 anchored converter needles, static no-network/no-cache self-checks, 24 explicit per-slice checks plus slice_coverage so any skipped or missing slice fails, summary_shape re-derivation and verdict_integrity final check.
- Verification: canonical checker exit 0 PASS 58/58, blocker empty, 24/24 slice checks, byte-identical on rerun; targeted pytest 47 passed plus 4 subtests; full tools/audit pytest 1532 passed plus 121 subtests; loopkit fast PYTHONPATH=src 40 passed 1 deselected; M39 chain verdict PASS 94/94 and M43 chain verdict PASS 52/52; git diff --check clean; all five files ASCII, 0 tabs, 0 CRLF. Eight isolated-tree negative-control probes all exit 1 NO_GO: tampered slice blob, tampered pinned dependency, forged converter .pyc (combined with a blob tamper so it cannot rescue a NO_GO), tampered committed summary, extra unpinned .py, empty summary, baseline PASS overwrite and missing converter needle.
- Scope: bounded NVFP4 expert dequant bit-exactness on 24 expert weight slices on all 12 core layers. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing. NO SPEED CLAIM; CycleAudit claim<=ci_low, repeats>=20, loops=3 remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED. No issue or PR filed.

## M64 - MXFP8 expert w13/w2 dequant bit-exact gate for all 4 MXFP8 layers (2026-11-29, branch main)

- Section recorded retroactively on 2026-11-29 from commit `0bb5f0ac7` and its DECISIONS.tsv row; the M64 commit added the five gate files and the DECISIONS row but omitted this BUILD_STATUS section. No facts below are new measurements from this run.
- Closes the M51/M52 layer-20-only MXFP8 residual: expert 0 w13 rows 0:8:1 (18432 B F8_E4M3 weight plus 576 B U8 scale) and w2 rows 0:8:1 (9216 B weight plus 288 B scale) for layers 20..23, 8 slices and 110592 F32 output values. Layer 20 reproduced the frozen M51 w13 digest `5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4` and M52 w2 digest `a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32` before pins were frozen; ordered aggregate output sha256 `23bb28e0edd325b852131c0c9592ae3b5f40ddf28fd2c60f3ed1a844cb36baf9`.
- Five tools/audit files: `MXFP8_DEQUANT_ALL.json` sha256 `d33c33fa97a4cf1b27b90d406debc2e66feed843569991377c021dc61b7208cb`, `check_mxfp8_dequant_all.py` `dee1ff197597709c8fc6c02d7338e842133c62ff585f0eaa07b6c0be66d3fc07`, `test_mxfp8_dequant_all.py` `6c93dadd139ae17d93efda26ff68f97c42da7a505a0dfd18bad6b99abfb8bf36`, `MXFP8_DEQUANT_ALL.md` `498e744d77da61232da6ef9622390bf8d72c7aa7a4b94558048a06819eb512de`, `M64_MXFP8_DEQUANT_ALL_SUMMARY.json` `009dbb642d1e664cfa0c3aa2544f097282794f3a6a9bcabc1961e7cf4756d0c7`.
- M64 reported checker exit 0 PASS 44/44 with empty blocker, 110592/110592 finite values and 0/442368 differing bytes; two Hy4 Flash subagents (implementation plus independent adversarial review) fixed two MEDIUM findings before commit (conditional PASS INFO lines with target-prefixed pinned digest fields, and stripping the repo root from `sys.path` so an unpinned `yaml`/`transformers` preload cannot execute); eight isolated negative controls exited 1 NO_GO; targeted pytest 50 passed plus 5 subtests; full tools/audit 1582 passed plus 126 subtests; loopkit fast 40 passed 1 deselected; M39 94/94 and M43 52/52; `git diff --check` clean. Those figures are transcribed from the M64 DECISIONS row and were not re-measured in this run.
- Scope: bounded MXFP8 w13/w2 dequant bit-exactness on 8 expert-0 slices across layers 20..23. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED.

## M65 - all 48 real F32 residual-query bank export gate (2026-11-29, branch main)

- Closes the M57 residual: M57 verified only the leading 1024 bytes of four residual-query banks (`attn22`, `attn6`, `mlp6`, `outq`). The 3-pass looped graph carries cross-layer pass state in all 48 real F32 banks (23 attention-residual, 24 FFN-residual, 1 output bank), so wiring union-resident MoE routing and the looped graph must not rest on four sampled banks. M65 generalizes M57 to all 48; no full checkpoint, no engine run, no graph execution, no Kaggle kernel and no issue or PR.
- One bounded out-of-band range read of 516096 contiguous bytes (absolute 148416..664511) from the real HF safetensors, block sha256 `f9509569d303ba8f0e8fe9e547179f08254755487b52071856efe1d4a6b0ddd2`. Header bytes 0-148415 sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`, header_len 148408, data base 148416, 1244 tensors; the leading 1024 F32 bytes of each of the 48 tensors are embedded base64 in the contract. All four M57 frozen digests were reproduced before pins were frozen: `attn22` `bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff`, `attn6` `a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37`, `mlp6` `98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4`, `outq` `9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411`.
- Five new ASCII, tab-free, CRLF-free tools/audit files with sha256: contract `RES_QUERY_ALL.json` `ab77c618a9aa93678e9fa50d85e67c64d8093ed39b7a3b763a4b607e84cb7eea`, checker `check_res_query_all.py` `f3069c6bb884865e9f3836d597073a54de7ca3db6308f50e2d6fdf4b9dcfb76d`, tests `test_res_query_all.py` `8d7558334e4147d825a31ab1189edc223baca6a8831207a93affe23d6ec999ba`, scope doc `RES_QUERY_ALL.md` `9a2c4d071d6170222fa2e38f051da74519cd1ff3d2fba89caa89c3e2f94dbed7`, generated `M65_RES_QUERY_ALL_SUMMARY.json` `7d54298170b5e094533faccae920a6a67ea7b397aea6707acd12fdab8912ecdf`.
- Live converter path per slice: real `Inkling2LoopModel.filter_tensors` (with the `attn_queries.i -> layers.i+1` shift), `TensorNameMap(INKLING2_LOOP, 24).get_name(...) + ".weight"` matching the frozen name, strict F32-enum `tensor_force_quant` with bool/int lookalike rejection, and `modify_tensors` byte pass-through on a declared-shape full tensor whose leading bytes are the real slice and whose tail is deterministic nonzero filler. Independent `torch.frombuffer` and pure-python `struct '<256f'` round-trips both reproduce the 1024 real bytes. The four `[3,2304]` tail banks are `attn_queries.4/10/16/22` mapping to blocks 5/11/17/23; all 48 emitted names match the M37 GGUF shape contract.
- Canonical checker exit 0, verdict PASS, blocker empty, 82/82 checks including 48/48 slice checks, 12288/12288 finite values and 0 differing bytes; byte-identical on rerun. Dependency sha pins: converter `aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7`, base `614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef`, constants `f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b`, tensor_mapping `c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463`, lazy `dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1`, gguf_writer `695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0`, plus a 148-file pre-hashed transitive source snapshot compiled from immutable bytes with no disk/.pyc reads.
- Two Hy4 Flash subagents (implementation plus independent adversarial review): no CRITICAL/HIGH; two MEDIUM findings fixed before commit - NO_GO runs no longer assert the full 48-bank verification or real-HF provenance (all such INFO lines are conditional on measured checks), and the doc now states honestly that the contract's `checker_sha256` is not an immutable anchor and that a coordinated checker-plus-contract edit is caught only by the literal pins in pytest, so CI must run the suite. LOW fixes: `slice_coverage` now validates the contract's 48-slice key set rather than key presence in the checks dict; `run_completed` reflects measured slice/cross-check success; the globals-restore caveat is narrowed in the doc.
- Local validation: canonical checker PASS 82/82; targeted pytest 43 passed; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1625 passed plus 126 subtests (the first run hit the documented `Errno 122` tmpfs quota after 513 MB of stale `/tmp/pytest-of-*` dirs; they were moved aside to `run-m65/stale-pytest-20261129c` and the same suite passed unchanged); `git diff --check` clean; all five new files ASCII-only with 0 tabs and 0 CRLF. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py, loopkit, engine, network-by-checker, Kaggle kernel, issue or PR.
- Scope: bounded converter naming, strict F32 force-quant and leading-1024-byte pass-through on 48 real F32 residual-query banks. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference. Inherited caveats: a noncanonical `--out --bootstrap` run is generation-only and authenticates no committed digest; if every write primitive fails a stale PASS may remain readable, so only the exit status is authoritative then.


## M66 - all-12-core-layer conv/clip F32 export bit-exact gate including attn-res boundary variants (2026-11-29, branch main)

- Closes the M60 single-layer residual in section-3 item (b). M60 verified seven F32-forced attention/FFN helper families on core layer 6 only. The 3-pass looped graph and union-resident MoE routing use those helpers on all 12 core layers 6..17, and the attention-res block boundaries 11 and 17 use a distinct `static_w` plus `weight_proj` short-conv form M60 never covered. Full item (b) stays NO_GO_BLOCKED. No full checkpoint, no engine run, no graph execution, no Kaggle kernel and no issue or PR.
- One bounded out-of-band read of the real HF safetensors header (bytes 0-148415, sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247`, header_len 148408, data_base 148416, 1244 tensors) and 88 bounded leading BF16 slices: 10 normal layers x 7 families (70) plus boundary layers 11/17 x 9 families (18), 43520 BF16 values and 174080 decoded F32 bytes, all embedded as base64. The checker decodes only embedded bytes and makes no network call or checkpoint read. All seven frozen M60 layer-6 digests were reproduced before any new pin was frozen.
- Five new ASCII-only, tab-free, CRLF-free tools/audit files with sha256: contract `CONV_CLIP_ALL.json` `831f87cda7641021b274dbda30721f1c98ec134b2e71066a39d355376f0f9d09`, checker `check_conv_clip_all.py` `aed30b1aa5cab1effbb8053856ecf73db059f307d4f62de2bc16256bc2d1c303`, tests `test_conv_clip_all.py` `e76ab7adb81bf94782120f5bea065aba459daf70892ee566f4a08029c016de9b`, scope doc `CONV_CLIP_ALL.md` `876a4d0327dd27fa59635d8272e56be5104f86e611d081d2029da5eebc8ed258`, generated `M66_CONV_CLIP_ALL_SUMMARY.json` `ce7a454545d05615ac9dbe5a016e3f4dadc22ef132a336c1ded8b80f768b139f`.
- Live converter path per slice: real `Inkling2LoopModel.filter_tensors`, `TensorNameMap(INKLING2_LOOP, 24).get_name(...)` with the pinned try-suffix tuple, strict type-disciplined `tensor_force_quant` (84 `F32_ENUM` tokens and 4 `BASE_FALSE` tokens, rejecting bool/int lookalikes) and real `modify_tensors` on a declared-shape full tensor with deterministic nonzero tail. Normal families use squeeze dim 1, no-op or transpose; boundary `static_w` uses flip(0).T with the decoded leading row checked in emitted column 3, and `weight_proj` is a no-op passthrough to `blk.N.attn_{k,v}_conv_proj.weight`. The four `weight_proj` force-quant calls return the base fallback Python `False` (int 0), not the F32 enum, and are pinned and enforced as such. Independent torch `bfloat16.float()` and pure-python `code<<16` decoders agree on all 88 slices with 0 differing bytes.
- Fail-closed design: NO_GO sentinel before checks, atomic `os.replace` final write, exact contract/summary key sets, checker self-hash pinned in the contract plus a second literal in tests, contract sha pinned in tests, committed-summary digest pinned in checker and tests, live dependency sha pins and anchored needles, 148-file transitive source snapshot compiled from immutable bytes with a private pycache prefix and no disk/.pyc reads, locally bound hashlib/json/os helpers with builtins and the pinned security-relevant globals restored, static no-network/no-probe-read checks, canonical summary mandatory by default; `--bootstrap` skips only the committed-file presence check and still verifies the canonical digest, and is not a canonical run on its own. Exact 88-slice `slice_coverage`, `summary_shape` re-derivation and final `verdict_integrity` check. On NO_GO runs provenance, BF16-decode and bit-exact INFO lines now say NOT MEASURED, the boundary/needles/transitive/dependency-closure INFO lines say NOT VERIFIED or NOT MEASURED, `run_completed` is False, and zero `differing_bytes` values are disclosed as structural placeholders.
- Three Hy4 Flash subagents across two prior runs (implementation plus adversarial review, then an independent re-review and surgical fix) plus one further independent review in this landing run: no CRITICAL/HIGH in any round. The first review fixed one MEDIUM NO_GO-artifact overclaim (measurement-claim INFO lines conditional on measured checks, plus a regression test), narrowed one LOW doc overstatement about module-global restore, and replaced one LOW vacuous column-0 test with a non-vacuous live-code control. The re-review found one further MEDIUM: the boundary/needles/transitive INFO lines still asserted verified behavior on NO_GO runs. All three are now gated on `live_ok`, `converter_needles`/`tensor_map_needles` and `transitive_source_pins`, with PASS strings byte-identical. The landing review found one MEDIUM: the dependency-closure INFO line printed pinned hashes even when the measured live hashes failed (confirmed on a tampered `base.py` NO_GO run). It is now gated on all four measured live hashes and emits measured values plus `NOT VERIFIED` on NO_GO runs, with a new regression test (`test_no_go_dependency_info_reports_measured_hashes`). Two LOW fixes: `run_completed` now equals `integrity_ok` so a run that skipped live checks is not called completed, and the doc now states that `--bootstrap` skips only the committed-file presence check while the canonical digest is still verified. One INFO provenance-presentation caveat is recorded in the doc: the `evidence:` INFO line is an out-of-band contract claim, not verified by the checker. One LOW is disclosed honestly: `verdict_integrity` re-derives verdict/counts from the same checks dict, so it is structural consistency rather than independent evidence, and the authoritative gates are the trusted callables, byte pins and committed-summary digest. INFO caveat recorded: the checker hash lives in the contract it validates, so a coordinated checker-plus-contract-plus-summary forgery is broken only by the literal pins in pytest; CI must run the suite. Checker and contract hash pins were re-frozen twice and the canonical PASS summary stayed byte-identical.
- Local validation in this landing run from a fresh clone at `a5a929495`: canonical checker exit 0, verdict PASS, blocker empty, 297/297 checks, 0 differing bytes on all 88 slices, byte-identical on rerun; targeted pytest 68 passed plus 4 subtests; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1693 passed plus 130 subtests; loopkit fast suite 40 passed, 1 deselected; M39 wiring evidence chain PASS 94/94 and M43 runtime evidence chain PASS 52/52; `git diff --check` clean; all five new files 0 non-ASCII bytes, 0 literal tabs and 0 CRLF. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py or loopkit file was edited, no engine rebuild, no network call by the checker, no Kaggle kernel, no issue or PR.
- Scope: bounded converter naming, strict force-quant token identity, family transforms and leading-slice byte pass-through on 88 real BF16 helper slices across all 12 core loop layers. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference. Inherited caveats: a noncanonical `--out --bootstrap` run skips the committed-file presence check but still verifies the canonical digest and is not itself a canonical run; if every write primitive fails a stale PASS may remain readable, so only the exit status is authoritative then.


## M67 - all-128-expert NVFP4 dequant bit-exact gate on core layer 6 (2026-11-29, branch main)

- Generalizes M49/M52/M63 from expert 0 to all 128 routed experts on core layer 6, bounded to logical row 0 of w13/w2. Union-resident MoE routing selects 8 of 128 experts per token, so expert-0-only dequant evidence is insufficient. Full section-3 item (b) stays NO_GO_BLOCKED. No full checkpoint, no engine run, no graph execution, no Kaggle kernel and no issue or PR.
- One bounded out-of-band HF range fetch of 512 small slices: header bytes 0-148415 sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247` (148416 B, header_len 148408, data_base 148416, 1244 tensors, 1245 JSON keys). Layer 6 `w13_weight` [128,2304,1152] and `w2_weight` [128,2304,576], row 0 only: 1152/144/4/4 B and 576/72/4/4 B packed/scale/amax/denominator per expert. Expert 0 row-0 blobs are exact byte prefixes of M63's frozen layer-6 expert-0 blobs and reproduce both frozen M63 output digests. Ordered 256-slice aggregate output sha256 `2fc260e8048865776bf6a58ec5dcc731221ba948cbc94309b67739bc44548a2c`.
- Five new ASCII tab-free CRLF-free tools/audit files with sha256: `EXPERT_DEQUANT_ALL128.json` `d2bac7823034ab554b7b9b64fb68e5b12fea4462d67c2b13b84387738a578325`, `check_expert_dequant_all128.py` `e782b56f0888df999d6158b7dee5065ce349597b617118a8de111de1dac87808`, `test_expert_dequant_all128.py` `accbe14da76cba6064ce4aea227f0f0b19e65dfeabc5e00abb3b8ed91e7c48b2`, `EXPERT_DEQUANT_ALL128.md` `4b5bbba518b2c486728d3dd5b17dbe4c68b0f163f38f89ed63997e6d701ca48c`, `M67_EXPERT_DEQUANT_ALL128_SUMMARY.json` `4a4d2380cf25b6ec9293090545b4789aed1dace442342ac57056f60a2ed07bb3`.
- Live converter `_dequant_expert_chunk` runs from the immutable 148-file pre-hashed source snapshot on fake lazy tensors with `rows=slice(0,1,1)` and expert E; an independent numpy E2M1/E4M3 reference agrees byte-for-byte on all 256 slices with 442368/442368 finite values and 0/1769472 differing bytes. Live `filter_tensors`/`map_tensor_name`/`modify_tensors` confirms the fused expert tensors map to `blk.6.ffn_gate_up_exps.weight` and `blk.6.ffn_down_exps.weight`; no full tensor is emitted.
- Two Hy4 Flash subagents (implementation plus independent adversarial review) and a surgical fix round: no CRITICAL/HIGH; two MEDIUM fixed before commit (NO_GO INFO lines now gated on measured checks with explicit NOT VERIFIED lines, and canonical `--bootstrap` now sets `generation_only` and re-measures the committed digest as informational); three LOW fixes (structural `verdict_integrity` disclosure, internal-only nibble check name, pinned-module-scoped bytecode claim). Pins re-frozen and the canonical PASS stayed byte-identical.
- Local validation: canonical checker exit 0, verdict PASS, blocker empty, 291/291 checks, 256/256 slices, differing_bytes 0, byte-identical on rerun; tampered-blob probe exit 1 NO_GO with honest INFO lines; bootstrap probe sets generation_only with canonical digest NOT VERIFIED; targeted pytest 55 passed plus 4 subtests; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1748 passed plus 134 subtests; loopkit fast suite 40 passed, 1 deselected; `git diff --check` clean; all five files 0 non-ASCII bytes, 0 literal tabs and 0 CRLF.
- Scope: bit-exact NVFP4 expert dequant on 256 bounded row-0 slices across all 128 experts of core layer 6 plus the fused expert-tensor name mapping. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED.


## M68 - all-128-expert NVFP4 dequant bit-exact gate for all 12 core loop layers (2026-11-29, branch main)

- Generalizes M63 (expert 0, all 12 layers) and M67 (all 128 experts, layer 6) to the cross product: all 128 routed experts on every core layer 6..17, bounded to logical row 0 of w13/w2. Union-resident MoE routing selects 8 of 128 experts per token on each loop pass, so expert/layer coverage must be complete. Full section-3 item (b) stays NO_GO_BLOCKED. No full checkpoint, no engine run, no graph execution, no Kaggle kernel. Issue #13 claimed the milestone to avoid a duplicate landing (issue #11).
- One resumable out-of-band HF range fetch: 6144 packed/scale slices plus 48 scalar ranges, rate-limited to stay under the 3000-per-300s HF window with checkpointed retry after HTTP 429. Header bytes 0-148415 sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247` (148416 B, header_len 148408, data_base 148416, 1244 tensors, 1245 JSON keys), cached locally from earlier runs. For each layer 6..17 and expert 0..127: w13 row 0 = 1152 packed B + 144 scale B + 4 B amax + 4 B denominator; w2 row 0 = 576 packed B + 72 scale B + 4 B amax + 4 B denominator. 3072 slices, 5308416 F32 output values, ordered aggregate digest `a7c8bb7b1fa2390cf234214f1ea00b45dbe8838186c7666dce1f627f70d04b5a`.
- Dual cross-check: all 256 layer-6 slices reproduce the frozen M67 row-0 blobs and output digests exactly; all 24 layer expert-0 row-0 blobs are exact byte prefixes of the frozen M63 8-row slices, and the live converter rerun on every M63 full slice reproduces its frozen output digest. Both legs are pinned as checker literals (`FROZEN_CROSS_BLOBS` plus per-layer digest tables), not derived from mutable runtime facts.
- Five new ASCII tab-free CRLF-free tools/audit files with sha256: `EXPERT_DEQUANT_ALL128_ALL12.json` `d8bfb7073cf53ffac89ff8ed55c389bf9bc129cbeec2c615a04b34ee6ec86553`, `check_expert_dequant_all128_all12.py` `1cc0d0a01e20e4d462a7652c5ab61fb035a83aa6e8eec62717a99eb0355ec4a8`, `test_expert_dequant_all128_all12.py` `79189beb56bc5bc9440c9e7ca22f7ba1e7ee6ce0ba03b2105e23abcce8a1a11b`, `EXPERT_DEQUANT_ALL128_ALL12.md` `32adfe448e7312cafb948cc495c0929c40006d8e99f07e6da34b81dec3046e3c`, `M68_EXPERT_DEQUANT_ALL128_ALL12_SUMMARY.json` `2511b350c968b5959642091058c0add391d550b1fc003687630a07c162a8c86d`.
- Live converter `_dequant_expert_chunk` runs from the immutable 148-file pre-hashed source snapshot with `rows=slice(0,1,1)` and expert E on all 12 layers; an independent numpy E2M1/E4M3 reference agrees byte-for-byte on all 3072 slices with 5308416/5308416 finite values and 0/21233664 differing bytes. `filter_tensors`/`map_tensor_name`/`modify_tensors` confirms fused expert names `blk.L.ffn_gate_up_exps.weight` and `blk.L.ffn_down_exps.weight` for layers 6..17; no full tensor is emitted.
- Two Hy4 Flash subagents: a reproducible generator (`run-m68/build_m68.py`, stub-validated PASS 3107/3107 before real regeneration) and an independent adversarial review. Review found 0 CRITICAL/HIGH/MEDIUM, 1 LOW (conservative `--help` scope understatement naming layer 6 only) and 3 INFO cosmetic/defense-in-depth notes; all are recorded honestly and none opens a pass path, so no re-pin was needed.
- Local validation: canonical checker exit 0, verdict PASS, blocker empty, 3107/3107 checks, 3072/3072 slices, differing_bytes 0, byte-identical on rerun; targeted pytest 55 passed plus 4 subtests; M39 evidence chain PASS and M43 runtime evidence chain PASS; full `PYTHONPATH=../loopkit/src:gguf-py python3 -m pytest -q tools/audit` 1803 passed plus 138 subtests on a clean rerun in 1061s (the first run had one fixture-clone flake, `committed_summary_authentic` NO_GO, caused by a concurrent checker run during the independent review; isolated test and clean rerun pass); loopkit fast pytest 41 passed; `git diff --check` clean; all five new files 0 non-ASCII bytes, 0 literal tabs and 0 CRLF. No `src/`, `common/`, `ggml/`, CMake, conversion, gguf-py or loopkit edit, no engine rebuild, no checker network call, no Kaggle kernel.
- Scope: bit-exact NVFP4 expert dequant on 3072 bounded row-0 slices across all 128 experts of all 12 core loop layers plus the fused expert-tensor name mapping. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED. Inherited caveats: checker/contract anchors are pinned only by pytest literals so CI must run the suite, `verdict_integrity` is structural consistency rather than independent evidence, nibble roundtrip is internal-only, `--bootstrap` is generation-only and authenticates no committed digest, and if every write primitive fails a stale PASS may remain readable so exit status is authoritative.


## M69 - all-128-expert MXFP8 w13/w2 dequant bit-exact gate for layers 20..23 (2026-11-29, branch main)

- Generalizes M51/M52 (expert 0, layer 20) and M64 (expert 0, all four MXFP8 layers 20..23) to the cross product: all 128 routed experts on layers 20..23, bounded to logical row 0 of w13/w2. This is the symmetric MXFP8 residual of the NVFP4 cross product completed by M67/M68. Union-resident MoE routing selects 8 of 128 experts per token on these layers too. Full section-3 item (b) stays NO_GO_BLOCKED. No full checkpoint, no engine run, no graph execution, no Kaggle kernel. Issue #14 claimed the milestone to avoid a duplicate landing (issue #11).
- One resumable out-of-band HF range fetch of 2048 weight/scale slices (4 layers x 128 experts x 2 kinds), rate-limited below the 3000-per-300s HF window with checkpointed retry. Header bytes 0-148415 sha256 `a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247` (148416 B, header_len 148408, data_base 148416, 1244 tensors, 1245 JSON keys). For each layer 20..23 and expert 0..127: w13 row 0 = 2304 E4M3 weight B + 72 UE8M0 scale B; w2 row 0 = 1152 E4M3 weight B + 36 UE8M0 scale B. 1024 slices, 1769472 F32 output values, ordered aggregate digest `7a16989b9ad64a5ba02b9f6254fa06b91abe2c87a18afd37fe475117a75e8eb1`.
- Dual cross-check: all 8 expert-0 row-0 blobs are exact byte prefixes of the frozen M64 8-row blobs, and rerunning the converter on each full M64 slice reproduces its frozen output digest; layer 20 expert-0 further reproduces the frozen M51 w13 digest `5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4` and M52 w2 digest `a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32`. Both legs are pinned as checker literals, not derived from mutable runtime facts.
- Five new ASCII tab-free CRLF-free tools/audit files with sha256: `MXFP8_DEQUANT_ALL128.json` `f3177476d68d5fd10df34e28f35a9e3c47e3caae57abc7ad49d64b6435861ab7`, `check_mxfp8_dequant_all128.py` `720934a46ea8b43402984877fc3c62e3f68327c87e476825161b89cec1f797e9`, `test_mxfp8_dequant_all128.py` `c9858f1e31d0b881cc2c69dfc143fed6f218c2244ec4b167d72b93b6da3a9268`, `MXFP8_DEQUANT_ALL128.md` `a5dd94f32fcc2ae7973bc02ba08975a876c64ff1a7d73c47b35b3fb7817c14e0`, `M69_MXFP8_DEQUANT_ALL128_SUMMARY.json` `c23786e19bdd6c6cfcca06fbc7d31363afe82e332cab035c62acc5e13a0e881f`.
- Live converter `_dequant_expert_chunk` runs from the immutable 148-file pre-hashed source snapshot on fake `(128,1,cols)` tensors bound to expert E with `rows=slice(0,1,1)`; an independent numpy E4M3/UE8M0 reference agrees byte-for-byte on all 1024 slices with 1769472/1769472 finite values and 0 differing bytes. UE8M0 byte 255 is rejected.
- Local validation and review: canonical checker exit 0 verdict PASS blocker empty `1061/1061` checks and `1024/1024` slices, byte-identical on rerun; targeted pytest, full `tools/audit` suite, loopkit fast suite and both evidence-chain gates all re-run by the main thread before push; `git diff --check` clean; all five new files 0 non-ASCII bytes, 0 literal tabs and 0 CRLF. Two Hy4 Flash subagents produced a deterministic generator and an independent adversarial review. The review found one HIGH fail-open: security-relevant startup imports were unpinned, so a shadow `hashlib.py` on `PYTHONPATH` could forge a committed-summary PASS. Fixed by a new `startup_import_paths` integrity gate that fails closed when a critical module resolves under the audit dir, repo root or any `PYTHONPATH` entry; the shadow-import probe now returns NO_GO with `startup_import_paths` FAIL and no provenance asserted. Two MEDIUM findings were also fixed: `slice_coverage` now validates the contract slice key set instead of only the local checks dict, and all provenance/pin/cross-check INFO lines are gated on `measurement_ok` so NO_GO runs say NOT VERIFIED. INFO caveat: the M51/M52 digest literals equal the frozen M64 layer-20 digests, so independence is the separate converter/reference code path rather than distinct literal provenance.
- Scope: bit-exact MXFP8 w13/w2 dequant on 1024 bounded row-0 slices across all 128 experts of all 4 MXFP8 layers 20..23. NOT full-checkpoint conversion parity, NOT tensor or logits parity, no engine run, no graph execution, no timing, NO SPEED CLAIM; CycleAudit `claim<=ci_low`, `repeats>=20`, `loops=3` remains mandatory for any future number. Section-3 item (b) stays NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference. Inherited caveats: checker/contract anchors are pinned only by pytest literals so CI must run the suite, `verdict_integrity` is structural consistency, `--bootstrap` is generation-only, and if every write primitive fails a stale PASS may remain readable so exit status is authoritative.
