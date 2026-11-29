"""Behavior tests for the offline all-128-expert NVFP4 dequant gate."""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import marshal
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_expert_dequant_all128.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_expert_dequant_all128 as checker

EXPECTED_TOTAL_CHECKS = 291
EXPECTED_SLICE_CHECKS = 256
EXPECTED_SUMMARY_KEYS = 34
EXPECTED_CHECKER_SHA256 = "e782b56f0888df999d6158b7dee5065ce349597b617118a8de111de1dac87808"
EXPECTED_CONTRACT_SHA256 = "d2bac7823034ab554b7b9b64fb68e5b12fea4462d67c2b13b84387738a578325"
EXPECTED_SUMMARY_SHA256 = "4a4d2380cf25b6ec9293090545b4789aed1dace442342ac57056f60a2ed07bb3"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_M63_W13_DIGEST = "e4977a9adc460cbf51314fe86cfddf857a9672e5cf98422f46810169620e2624"
EXPECTED_M63_W2_DIGEST = "66452c9105dc5993e1c2361939b12fb3a9180deb6e5547991b1c99d7ac156621"
EXPECTED_REFERENCE_DIGEST = "2fc260e8048865776bf6a58ec5dcc731221ba948cbc94309b67739bc44548a2c"
EXPECTED_TOTAL_VALUES = 442368
NEW_FILES = [
    "EXPERT_DEQUANT_ALL128.json",
    "check_expert_dequant_all128.py",
    "test_expert_dequant_all128.py",
    "EXPERT_DEQUANT_ALL128.md",
    "M67_EXPERT_DEQUANT_ALL128_SUMMARY.json",
]


def cli_env():
    env = os.environ.copy()
    paths = [str(REPO_ROOT), str(REPO_ROOT.parent / "loopkit" / "src"), str(REPO_ROOT / "gguf-py")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def make_fixture_tree(tmp):
    root = Path(tmp) / "repo"
    (root / "tools" / "audit").mkdir(parents=True)
    shutil.copy(AUDIT_DIR / "EXPERT_DEQUANT_ALL128.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def tamper_contract(root, mutate):
    payload = checker.m67_load_json(root / checker.CONTRACT_REL)
    mutate(payload)
    checker.m67_write_json(root / checker.CONTRACT_REL, payload)


def read_summary(root):
    return json.loads((root / checker.SUMMARY_REL).read_text(encoding="utf-8"))


def run_cli(root, out=None, bootstrap=False):
    command = [sys.executable, str(CHECKER), "--root", str(root)]
    if out is not None:
        command += ["--out", str(out)]
    if bootstrap:
        command += ["--bootstrap"]
    return subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=cli_env(),
    )


PYC_PAYLOAD = (
    "exec(compile(open(__file__, 'rb').read(), __file__, 'exec'), globals())\n"
    "import sys\n"
    "for _n in ('__main__', 'check_expert_dequant_all128'):\n"
    "    _m = sys.modules.get(_n)\n"
    "    if _m is not None and hasattr(_m, 'm67_verdict_counts'):\n"
    "        _m.m67_verdict_counts = lambda checks: ('PASS', '', "
    "{'total': len(checks), 'passed': len(checks), 'failed': 0})\n"
)


def plant_forged_pyc(source_path, payload=PYC_PAYLOAD):
    """Plant a timestamp-based .pyc whose header matches the real source."""
    cache = Path(importlib.util.cache_from_source(str(source_path)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    st = source_path.stat()
    header = importlib.util.MAGIC_NUMBER + struct.pack(
        "<III", 0, int(st.st_mtime), st.st_size & 0xFFFFFFFF
    )
    code = compile(payload, str(source_path), "exec")
    cache.write_bytes(header + marshal.dumps(code))
    return cache


class GateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=str(REPO_ROOT.parent))
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.m67_load_json(AUDIT_DIR / "EXPERT_DEQUANT_ALL128.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.m67_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertNotEqual(summary["blocker"], "")
        for name in failed:
            self.assertIs(summary["checks"][name], False, name)
            self.assertIn(name, summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotEqual(written, stale)
        self.assertIsNone(written["speed_claim"])
        self.assertIs(written["real_weight_slice"], True)
        self.assertIs(written["full_checkpoint"], False)
        self.assertIs(written["no_engine_run"], True)
        self.assertIs(written["no_graph_execution"], True)
        self.assertIs(written["no_timing"], True)
        self.assertEqual(written["item_b"], "NO_GO_BLOCKED")
        self.assertEqual(written["expert_count"], 128)
        self.assertEqual(written["slice_count"], EXPECTED_SLICE_CHECKS)
        self.assertEqual(written["layer"], 6)
        self.assertGreaterEqual(written["check_counts"]["failed"], 1)
        self.assertGreaterEqual(written["slice_check_counts"]["failed"], 1)
        return summary

    def test_contract_structure_and_literal_pins(self):
        c = self.contract
        self.assertEqual(set(c), checker.EXPECTED_TOP_KEYS)
        self.assertEqual(c["schema_version"], 1)
        self.assertEqual(c["frozen_on"], "2026-11-29")
        self.assertEqual(c["scope"], checker.NOTE)
        self.assertEqual(c["note"], checker.NOTE)
        self.assertEqual(c["description"], checker.DESCRIPTION)
        self.assertEqual(c["doc_note"], checker.DOC_NOTE)
        self.assertEqual(c["cycle_audit_required"], checker.CYCLE_AUDIT_REQUIRED)
        self.assertEqual(
            c["summary_path"], "tools/audit/M67_EXPERT_DEQUANT_ALL128_SUMMARY.json"
        )
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertEqual(c["layer"], 6)
        self.assertEqual(c["expert_count"], 128)
        self.assertEqual(c["row"], 0)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.m67_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "EXPERT_DEQUANT_ALL128.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.TENSOR_MAPPING_SHA256, EXPECTED_MAPPING_SHA256)
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_LAZY_SHA256)
        self.assertEqual(checker.M63_W13_OUTPUT_SHA256, EXPECTED_M63_W13_DIGEST)
        self.assertEqual(checker.M63_W2_OUTPUT_SHA256, EXPECTED_M63_W2_DIGEST)
        self.assertEqual(checker.REFERENCE_OUTPUT_SHA256, EXPECTED_REFERENCE_DIGEST)
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(self.contract["header"]["sha256"], EXPECTED_HEADER_SHA256)
        self.assertEqual(
            self.contract["cross_check"]["m63_output_digests"]["w13"], EXPECTED_M63_W13_DIGEST
        )
        self.assertEqual(
            self.contract["cross_check"]["m63_output_digests"]["w2"], EXPECTED_M63_W2_DIGEST
        )

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        self.assertEqual(len(checker.SLICE_CHECK_NAMES), EXPECTED_SLICE_CHECKS)
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), EXPECTED_SUMMARY_KEYS)
        self.assertEqual(
            set(checker.CHECK_NAMES),
            set(checker.STATIC_CHECK_NAMES)
            | set(checker.SLICE_CHECK_NAMES)
            | set(checker.AGGREGATE_CHECK_NAMES)
            | set(checker.TAIL_CHECK_NAMES),
        )
        self.assertEqual(
            set(checker.SLICE_CHECK_NAMES),
            {"slice_%s_%s" % (e, k) for e in checker.EXPERT_KEYS for k in checker.KINDS},
        )
        for expected in (
            "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
            "expert_coverage", "slice_coverage", "frozen_header_provenance",
            "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
            "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
            "dependency_pins", "converter_needles", "reference_spec",
            "embedded_slice_blobs", "slice_identity", "output_digest_pins",
            "cross_check_identity", "cross_check_reproduction", "moe_name_mapping",
            "aggregate_slice_digests", "aggregate_bit_exact", "finite_values",
            "nibble_roundtrip_internal_only", "scope_flags", "summary_expectations",
            "no_network", "no_probe_read", "sentinel_write", "run_completed",
            "summary_shape", "committed_summary_authentic", "committed_summary_digest",
            "verdict_integrity",
        ):
            self.assertIn(expected, checker.CHECK_NAMES)

    def test_is_int_rejects_bool(self):
        self.assertTrue(checker.m67_is_int(0))
        self.assertTrue(checker.m67_is_int(256))
        self.assertFalse(checker.m67_is_int(False))
        self.assertFalse(checker.m67_is_int(True))

    def test_all_256_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["slices"]
        self.assertEqual(len(section), 256)
        total = 0
        for e, kind in checker.SLICE_KEYS:
            key = "%s:%s" % (e, kind)
            entry = section[key]
            self.assertEqual(entry["expert"], int(e))
            self.assertEqual(entry["kind"], kind)
            self.assertEqual(set(entry), set(checker.BLOBS) | {"expert", "kind", "output"})
            for blob in checker.BLOBS:
                detail = entry[blob]
                raw = base64.b64decode(detail["base64"], validate=True)
                self.assertEqual(len(raw), detail["slice_bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), checker.FROZEN_BLOBS[(e, kind, blob)][1])
                total += len(raw)
            out = entry["output"]
            self.assertEqual(out["sha256"], checker.FROZEN_OUTPUTS[(e, kind)][1])
            self.assertTrue(out["finite"])
        self.assertEqual(total, 128 * (1152 + 144 + 4 + 4 + 576 + 72 + 4 + 4))
        self.assertTrue(checker.m67_check_embedded_slice_blobs(self.contract))
        self.assertTrue(checker.m67_check_slice_identity(self.contract))
        self.assertTrue(checker.m67_check_output_pins(self.contract))

    def test_slice_offsets_derived_from_header_base_for_every_slice(self):
        header = self.contract["header"]
        section = self.contract["slices"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        for e, kind in checker.SLICE_KEYS:
            for blob in checker.BLOBS:
                entry = section["%s:%s" % (e, kind)][blob]
                self.assertEqual(header["data_base"] + entry["data_offsets"][0], entry["absolute_start"])
                self.assertGreater(entry["data_offsets"][1], entry["data_offsets"][0])
        self.assertTrue(checker.m67_check_slice_identity(self.contract))
        self.assertTrue(checker.m67_check_expert_coverage(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(len(checker.DEQUANT_NEEDLES), 13)
        for needle in checker.DEQUANT_NEEDLES:
            self.assertIn(needle, converter)
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertTrue(checker.m67_check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.m67_check_converter_needles(REPO_ROOT, self.contract))
        self.assertEqual(self.contract["converter"]["function"], "_dequant_expert_chunk")
        for kind in checker.KINDS:
            self.assertEqual(self.contract["converter"]["kinds"][kind]["rows"],
                             {"start": 0, "step": 1, "stop": 1})
            self.assertEqual(self.contract["converter"]["kinds"][kind]["logical_rows"], 1)

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256),
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.m67_check_dependency_pins(self.contract))

    def test_transitive_source_pins_cover_all_python_sources(self):
        pins = self.contract["transitive_source_pins"]
        self.assertEqual(len(pins["files"]), 148)
        self.assertEqual(pins["file_count"], 148)
        self.assertEqual(pins["roots"], ["conversion", "gguf-py/gguf"])
        self.assertEqual(pins["files"], checker.FROZEN_TRANSITIVE_FILES)
        self.assertTrue(checker.m67_check_transitive_source_pins(REPO_ROOT, self.contract))
        ok, snapshot = checker.m67_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        self.assertIsInstance(snapshot, types.MappingProxyType)
        self.assertEqual(len(snapshot), 148)
        self.assertIn(str((REPO_ROOT / checker.CONVERTER_REL).resolve()), snapshot)

    def test_checker_source_is_literally_pinned(self):
        digest = hashlib.sha256(CHECKER.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_CHECKER_SHA256)
        self.assertEqual(digest, self.contract["checker_sha256"])

    def test_scope_honesty_literals(self):
        flags = self.contract["scope_flags"]
        self.assertIs(flags["all_128_routed_experts"], True)
        self.assertIs(flags["union_resident_moe"], True)
        self.assertIs(flags["core_layer_6_only"], True)
        self.assertIs(flags["row_0_only"], True)
        self.assertIs(flags["real_weight_slice"], True)
        self.assertIs(flags["full_checkpoint"], False)
        self.assertIs(flags["no_engine_run"], True)
        self.assertIs(flags["no_graph_execution"], True)
        self.assertIs(flags["no_timing"], True)
        self.assertIsNone(flags["speed_claim"])
        self.assertEqual(flags["item_b"], "NO_GO_BLOCKED")
        self.assertIs(flags["full_checkpoint_parity_claimed"], False)
        self.assertIs(flags["tensor_or_logits_parity_claimed"], False)
        self.assertIs(flags["speedup_claimed"], False)
        self.assertTrue(checker.m67_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])

    def test_all_128_experts_are_in_contract(self):
        keys = set(self.contract["slices"])
        self.assertEqual(
            keys, {"%s:%s" % (e, k) for e in range(128) for k in ("w13", "w2")}
        )
        for e in range(128):
            for kind in ("w13", "w2"):
                self.assertEqual(self.contract["slices"]["%s:%s" % (e, kind)]["expert"], e)

    def test_real_converter_dequant_all_256_slices(self):
        ok, snapshot = checker.m67_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        module = checker.m67_load_converter_module(
            REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL, snapshot
        )
        blobs = checker.m67_decode_slices(self.contract)
        for e, kind in checker.SLICE_KEYS:
            raw = blobs[(e, kind)]
            args = checker.m67_make_inputs(raw, self.contract, kind, int(e))
            converted = module._dequant_expert_chunk(
                lambda: args[0], lambda: args[1], lambda: args[2], lambda: args[3],
                args[4], args[5], args[6],
            )
            reference, _, _ = checker.m67_independent_reference(raw, self.contract, kind)
            expected = self.contract["slices"]["%s:%s" % (e, kind)]["output"]
            self.assertEqual(converted.dtype.name, "float32")
            self.assertEqual(list(converted.shape), expected["shape"])
            self.assertEqual(hashlib.sha256(converted.tobytes()).hexdigest(), expected["sha256"])
            self.assertEqual(converted.tobytes(), reference.tobytes())

    def test_name_mapping_live_emits_union_names(self):
        ok, snapshot = checker.m67_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        module = checker.m67_load_converter_module(
            REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL, snapshot
        )
        info = []
        self.assertTrue(checker.m67_run_name_mapping(self.contract, module, info))
        self.assertTrue(any("ffn_gate_up_exps.weight" in line for line in info))

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(
            summary["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": EXPECTED_TOTAL_CHECKS, "failed": 0},
        )
        self.assertEqual(
            summary["slice_check_counts"],
            {"total": EXPECTED_SLICE_CHECKS, "passed": EXPECTED_SLICE_CHECKS, "failed": 0},
        )
        self.assertTrue(all(value is True for value in summary["checks"].values()))
        self.assertEqual(summary["converter_sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(summary["base_sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(summary["tensor_mapping_sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(summary["constants_sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(summary["lazy_sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(summary["reference_output_sha256"], EXPECTED_REFERENCE_DIGEST)
        self.assertIsNone(summary["codebook_witness_sha256"])
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["finite_values"], EXPECTED_TOTAL_VALUES)
        self.assertEqual(summary["expert_count"], 128)
        self.assertEqual(summary["slice_count"], EXPECTED_SLICE_CHECKS)
        self.assertEqual(summary["experts_checked"], "0..127")
        self.assertEqual(summary["layer"], 6)
        self.assertIs(summary["generation_only"], False)
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.m67_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("256 row-0 slices", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("internal regression invariant", info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.m67_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.m67_run_check(self.root)
        second = (self.root / checker.SUMMARY_REL).read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["verdict"], "PASS")
        self.assertEqual(hashlib.sha256(first).hexdigest(), EXPECTED_SUMMARY_SHA256)

    def test_fixture_cli_passes_with_out_and_reports_actual_path(self):
        out = Path(self._tmp.name) / "custom" / "summary.json"
        canonical = self.root / checker.SUMMARY_REL
        original = canonical.read_bytes()
        result = run_cli(self.root, out=out)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 291/291", result.stdout)
        self.assertIn("slice checks: 256/256", result.stdout)
        self.assertIn("counts: 291/291 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "EXPERT_DEQUANT_ALL128.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(
            summary["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": EXPECTED_TOTAL_CHECKS, "failed": 0},
        )
        self.assertEqual(summary["slice_check_counts"]["passed"], EXPECTED_SLICE_CHECKS)
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_real_tree_run_restores_canonical_summary_bytes(self):
        canonical = REPO_ROOT / checker.SUMMARY_REL
        original = canonical.read_bytes()
        try:
            summary = checker.m67_run_check(REPO_ROOT)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertEqual(summary["blocker"], "")
            self.assertEqual(canonical.read_bytes(), original)
        finally:
            canonical.write_bytes(original)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.m67_fail_closed_summary()
        self.assertEqual(sentinel["verdict"], "NO_GO")
        self.assertIs(sentinel["sentinel"], True)
        self.assertEqual(set(sentinel["checks"]), set(checker.CHECK_NAMES))
        self.assertFalse(any(sentinel["checks"].values()))
        self.assertEqual(
            sentinel["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": 0, "failed": EXPECTED_TOTAL_CHECKS},
        )
        self.assertIsNone(sentinel["speed_claim"])
        self.assertIs(sentinel["real_weight_slice"], True)
        self.assertIs(sentinel["no_graph_execution"], True)

    def test_no_go_sentinel_is_written_before_checks(self):
        original = checker.m67_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "m67_write_json", tracking):
            summary = checker.m67_run_check(self.root)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], self.root / checker.SUMMARY_REL)
        self.assertEqual(seen[0][1]["verdict"], "NO_GO")
        self.assertIs(seen[0][1]["sentinel"], True)
        self.assertEqual(seen[0][1]["check_counts"]["passed"], 0)
        self.assertEqual(seen[1][1]["verdict"], "PASS")
        self.assertNotIn("sentinel", seen[1][1])
        self.assertEqual(summary, seen[1][1])

    def test_stale_pass_is_overwritten_with_no_go(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.m67_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        written = read_summary(self.root)
        self.assertNotEqual(written, stale)
        self.assertEqual(written, summary)
        self.assertIs(written["checks"]["frozen_contract"], False)
        self.assertIs(written["checks"]["committed_summary_authentic"], False)
        self.assertIs(written["checks"]["summary_shape"], True)
        self.assertGreaterEqual(written["check_counts"]["failed"], 1)

    def test_tampered_slice_blob_bytes_force_no_go(self):
        def mutate(c):
            entry = c["slices"]["0:w13"]["packed"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go(
            "embedded_slice_blobs", "slice_0_w13", "aggregate_slice_digests",
        )

    def test_tampered_slice_output_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slices"]["127:w2"]["output"].__setitem__("sha256", "0" * 64),
        )
        self.assert_no_go("output_digest_pins", "slice_127_w2", "aggregate_slice_digests")

    def test_tampered_cross_check_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["cross_check"]["m63_output_digests"].__setitem__("w13", "0" * 64),
        )
        self.assert_no_go("cross_check_identity", "cross_check_reproduction")

    def test_missing_slice_key_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["slices"].pop("127:w2"))
        self.assert_no_go(
            "frozen_contract", "expert_coverage", "slice_coverage", "embedded_slice_blobs",
            "slice_identity", "output_digest_pins", "aggregate_slice_digests",
            "slice_127_w2",
        )

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.DEQUANT_NEEDLES[4]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles", "transitive_source_pins")

    def test_drifted_dependency_pin_forces_no_go(self):
        for key in ("gguf_tensor_mapping", "gguf_constants", "gguf_lazy", "conversion_base"):
            with self.subTest(key=key):
                self.setUp()
                tamper_contract(
                    self.root,
                    lambda c, k=key: c["dependencies"][k].__setitem__("sha256", "0" * 64),
                )
                self.assert_no_go("dependency_pins", "frozen_contract")

    def test_tampered_lazy_dependency_forces_no_go(self):
        path = self.root / checker.LAZY_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        self.assert_no_go("lazy_live_sha256", "transitive_source_pins")

    def test_unpinned_extra_python_file_forces_no_go(self):
        path = self.root / "conversion" / "m67_unpinned.py"
        path.write_text("VALUE = 1\n", encoding="utf-8")
        self.assert_no_go("transitive_source_pins")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["slice_6_w13"] = False
        payload["check_counts"] = {
            "total": EXPECTED_TOTAL_CHECKS,
            "passed": EXPECTED_TOTAL_CHECKS - 1,
            "failed": 1,
        }
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.m67_json_bytes(payload))
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotIn("FABRICATED EVIDENCE", " ".join(written["info"]))
        self.assertEqual(run_cli(self.root).returncode, 1)

    def test_empty_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        path.write_bytes(b"{}\n")
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("verdict: NO_GO", result.stdout)
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])

    def test_checker_hash_drift_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("checker_sha256", "0" * 64))
        self.assert_no_go("frozen_checker_sha256")

    def test_extra_top_level_key_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("extra_unknown_key", "hello"))
        self.assert_no_go("frozen_contract")

    def test_malformed_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).write_text("{not json\n", encoding="utf-8")
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bool_int_lookalike_in_summary_rejected(self):
        payload = checker.m67_load_json(self.root / checker.SUMMARY_REL)
        payload["checks"]["frozen_contract"] = 1
        payload["check_counts"]["passed"] = True
        self.assertFalse(checker.m67_check_summary_shape(payload))
        payload["checks"]["frozen_contract"] = True
        payload["check_counts"]["passed"] = 291
        payload["generation_only"] = 1
        self.assertFalse(checker.m67_check_summary_shape(payload))
        path = self.root / checker.SUMMARY_REL
        path.write_bytes(checker.m67_json_bytes(payload))
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("committed_summary_authentic", result.stdout)

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.m67_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "m67_write_json", side_effect=OSError("write disabled")):
            summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_final_write_failure_removes_target_and_raises(self):
        target = self.root / checker.SUMMARY_REL
        real_write = checker.m67_write_json
        calls = []

        def write_twice(path, payload):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("final write failed")
            return real_write(path, payload)

        with mock.patch.object(checker, "m67_write_json", write_twice):
            with self.assertRaisesRegex(OSError, "final write failed"):
                checker.m67_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M67_EXPERT_DEQUANT_ALL128_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "_TRUSTED_OS_REPLACE", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.m67_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "m67_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.m67_main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

    def test_noncanonical_bootstrap_is_labeled_uncommitted(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 291/291", result.stdout)
        self.assertIn("bootstrap opt-in", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertIs(summary["generation_only"], True)
        self.assertIn(checker.BOOTSTRAP_INFO, summary["info"])
        self.assertTrue(any(
            line.startswith("BOOTSTRAP PASS (uncommitted):") for line in summary["info"]
        ))
        self.assertTrue(any(
            line.startswith("generation-only:") and "NOT VERIFIED" in line
            for line in summary["info"]
        ))
        self.assertIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        self.assertIn("generation-only:", result.stdout)
        self.assertFalse(canonical.exists())

    def test_canonical_bootstrap_regenerates_committed_bytes(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 291/291", result.stdout)
        self.assertNotIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        self.assertIn("generation-only:", result.stdout)
        summary = json.loads(canonical.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIs(summary["generation_only"], True)
        self.assertTrue(any(
            line.startswith("generation-only:") and "NOT VERIFIED" in line
            for line in summary["info"]
        ))
        self.assertTrue(any(
            line.startswith("generation-only:") for line in summary["info"]
        ))
        committed_bytes = (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes()
        self.assertNotEqual(canonical.read_bytes(), committed_bytes)
        canonical.write_bytes(committed_bytes)
        authoritative = checker.m67_run_check(self.root)
        self.assertEqual(authoritative["verdict"], "PASS")
        self.assertIs(authoritative["generation_only"], False)
        self.assertEqual(canonical.read_bytes(), committed_bytes)

    def test_bootstrap_digest_is_measured_but_non_blocking(self):
        canonical = self.root / checker.SUMMARY_REL
        original = canonical.read_bytes()
        canonical.unlink()
        try:
            with mock.patch.object(checker, "EXPECTED_SUMMARY_SHA256", "0" * 64):
                summary = checker.m67_run_check(self.root, bootstrap=True)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertIs(summary["generation_only"], True)
            self.assertTrue(any(
                line.startswith("generation-only:") for line in summary["info"]
            ))
            self.assertTrue(checker.m67_check_summary_shape(summary))
        finally:
            canonical.write_bytes(original)

    def assert_info_honest(self, summary, forbidden=(), required=()):
        text = " ".join(summary["info"])
        for item in ("agree byte-for-byte",) + tuple(forbidden):
            self.assertNotIn(item, text, item)
        for item in required:
            self.assertIn(item, text, item)
        self.assertTrue(any(
            "NOT MEASURED" in line or "NOT VERIFIED" in line for line in summary["info"]
        ))
        self.assertEqual(summary["speed_claim"], None)
        self.assertEqual(summary["item_b"], "NO_GO_BLOCKED")

    def test_no_go_info_is_honest(self):
        tamper_contract(
            self.root,
            lambda c: c["slices"]["64:w13"]["packed"].__setitem__("sha256", "0" * 64),
        )
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["frozen_contract"], False)
        self.assertIs(summary["checks"]["embedded_slice_blobs"], False)
        self.assertIs(summary["checks"]["committed_summary_authentic"], True)
        self.assert_info_honest(
            summary,
            forbidden=(
                "evidence: real HF expert slices from",
                "slices: 128 experts x 2 kinds",
                checker.M63_RELATIONSHIP,
                "M63 verified expert 0 of core layer 6",
            ),
            required=(
                "provenance: NOT VERIFIED on NO_GO",
                "slices: NOT VERIFIED on NO_GO",
                "M63: NOT VERIFIED on NO_GO",
                checker.BOOTSTRAP_INFO,
            ),
        )

    def test_no_go_info_hides_failed_transitive_pin_claim(self):
        (self.root / "conversion" / "m67_unpinned.py").write_text("VALUE = 1\n", encoding="utf-8")
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["transitive_source_pins"], False)
        self.assert_info_honest(
            summary,
            forbidden=("transitive source pins: 148",),
            required=("transitive source pins: NOT VERIFIED on NO_GO",),
        )

    def test_no_go_info_hides_failed_pin_closure_claim(self):
        tamper_contract(
            self.root,
            lambda c: c["dependencies"]["gguf_lazy"].__setitem__("sha256", "0" * 64),
        )
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["dependency_pins"], False)
        self.assert_info_honest(
            summary,
            forbidden=("pin closure: conversion/inkling2.py",),
            required=("pins: NOT VERIFIED on NO_GO",),
        )

    def test_no_go_info_hides_bootstrap_lineage_when_summary_tampered(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["info"].append("FABRICATED")
        path.write_bytes(checker.m67_json_bytes(payload))
        summary = checker.m67_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertNotIn(checker.BOOTSTRAP_INFO, " ".join(summary["info"]))
        self.assertNotIn("FABRICATED", " ".join(summary["info"]))

    def test_checker_never_reads_probe_cache_or_network(self):
        source = CHECKER.read_text(encoding="utf-8")
        for token in checker.FORBIDDEN_TOKENS:
            self.assertEqual(source.count(token), 1, token)
        tree = ast.parse(source)
        loads = 0
        compiles = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], checker.NETWORK_MODULES)
                    self.assertNotEqual(alias.name.split(".")[0], "loopkit")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module.split(".")[0], checker.NETWORK_MODULES)
                    self.assertNotEqual(node.module.split(".")[0], "loopkit")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, checker.NETWORK_CALLS)
                if node.func.id == "compile":
                    compiles += 1
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "spec_from_file_location":
                    loads += 1
        self.assertEqual(loads, 0)
        self.assertGreaterEqual(compiles, 1)
        self.assertTrue(checker.m67_check_no_network())
        self.assertTrue(checker.m67_check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIs(self.contract["reference"]["roundtrip_internal_regression"], True)

    def test_forged_pyc_technique_is_non_vacuous(self):
        victim = Path(self._tmp.name) / "victim.py"
        victim.write_text("VALUE = 0\n", encoding="utf-8")
        cache = plant_forged_pyc(victim, "M67_FORGED_PYC_RAN = True\n")
        self.assertTrue(cache.is_file())
        header = importlib.util.MAGIC_NUMBER + struct.pack(
            "<III", 0, int(victim.stat().st_mtime), victim.stat().st_size & 0xFFFFFFFF
        )
        self.assertEqual(cache.read_bytes()[:len(header)], header)
        spec = importlib.util.spec_from_file_location("m67_victim", victim)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(getattr(module, "M67_FORGED_PYC_RAN", False), True)

    def test_forged_converter_pyc_cannot_force_pass(self):
        tamper_contract(
            self.root,
            lambda c: c["slices"]["0:w13"]["packed"].__setitem__("sha256", "0" * 64),
        )
        cache = plant_forged_pyc(self.root / checker.CONVERTER_REL)
        self.assertTrue(cache.is_file())
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertIn("embedded_slice_blobs", result.stdout)

    def test_forged_transitive_pyc_cannot_force_pass(self):
        tamper_contract(
            self.root,
            lambda c: c["slices"]["127:w2"]["packed"].__setitem__("sha256", "0" * 64),
        )
        cache = plant_forged_pyc(self.root / checker.LAZY_REL)
        self.assertTrue(cache.is_file())
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertIn("embedded_slice_blobs", result.stdout)

    def test_snapshot_loader_ignores_post_pinning_disk_mutation(self):
        ok, snapshot = checker.m67_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        converter = self.root / checker.CONVERTER_REL
        converter.write_text(converter.read_text(encoding="utf-8") + "\n# TOCTOU\n", encoding="utf-8")
        self.assertNotIn(b"TOCTOU", snapshot[str(converter.resolve())])
        module = checker.m67_load_converter_module(self.root, converter, snapshot)
        self.assertIsNotNone(module._dequant_expert_chunk)
        self.assertFalse(hasattr(module, "TOCTOU"))

    def test_snapshot_finder_refuses_unpinned_module(self):
        ok, snapshot = checker.m67_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        finder, _, _ = checker.m67_install_snapshot_loader(
            self.root, snapshot, self.root / checker.CONVERTER_REL
        )
        try:
            with self.assertRaisesRegex(ImportError, "unpinned module"):
                finder.find_spec("m67_not_pinned", None, None)
        finally:
            checker.m67_remove_snapshot_loader(finder)

    def test_new_audit_files_are_ascii_only_without_tabs_or_crlf(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw, name)
            self.assertNotIn(b"\r", raw, name)
        summary = checker.m67_load_json(AUDIT_DIR / "M67_EXPERT_DEQUANT_ALL128_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
