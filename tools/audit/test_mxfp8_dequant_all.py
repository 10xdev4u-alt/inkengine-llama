"""Behavior tests for the offline all-MXFP8-layer expert dequant gate."""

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

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_mxfp8_dequant_all.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_mxfp8_dequant_all as checker

EXPECTED_TOTAL_CHECKS = 44
EXPECTED_SLICE_CHECKS = 8
EXPECTED_SUMMARY_KEYS = 32
EXPECTED_CHECKER_SHA256 = "dee1ff197597709c8fc6c02d7338e842133c62ff585f0eaa07b6c0be66d3fc07"
EXPECTED_CONTRACT_SHA256 = "d33c33fa97a4cf1b27b90d406debc2e66feed843569991377c021dc61b7208cb"
EXPECTED_SUMMARY_SHA256 = "009dbb642d1e664cfa0c3aa2544f097282794f3a6a9bcabc1961e7cf4756d0c7"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
EXPECTED_M51_DIGEST = "5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4"
EXPECTED_M52_DIGEST = "a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32"
EXPECTED_AGGREGATE_DIGEST = "23bb28e0edd325b852131c0c9592ae3b5f40ddf28fd2c60f3ed1a844cb36baf9"
NEW_FILES = [
    "MXFP8_DEQUANT_ALL.json",
    "check_mxfp8_dequant_all.py",
    "test_mxfp8_dequant_all.py",
    "MXFP8_DEQUANT_ALL.md",
    "M64_MXFP8_DEQUANT_ALL_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "MXFP8_DEQUANT_ALL.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def tamper_contract(root, mutate):
    payload = checker.m64_load_json(root / checker.CONTRACT_REL)
    mutate(payload)
    checker.m64_write_json(root / checker.CONTRACT_REL, payload)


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
    "for _n in ('__main__', 'check_mxfp8_dequant_all'):\n"
    "    _m = sys.modules.get(_n)\n"
    "    if _m is not None and hasattr(_m, 'm64_verdict_counts'):\n"
    "        _m.m64_verdict_counts = lambda checks: ('PASS', '', "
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
        self.contract = checker.m64_load_json(AUDIT_DIR / "MXFP8_DEQUANT_ALL.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.m64_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.m64_run_check(self.root)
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
        self.assertEqual(written["layer_count"], 4)
        self.assertEqual(written["slice_count"], EXPECTED_SLICE_CHECKS)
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
            c["summary_path"], "tools/audit/M64_MXFP8_DEQUANT_ALL_SUMMARY.json"
        )
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertEqual(c["layer_start"], 20)
        self.assertEqual(c["layer_end"], 24)
        self.assertIsNone(c["speed_claim"])
        self.assertEqual(c["m51_m52_relationship"], checker.M51_M52_RELATIONSHIP)
        self.assertTrue(checker.m64_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "MXFP8_DEQUANT_ALL.json").read_bytes()).hexdigest(),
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
        self.assertEqual(checker.GGUF_WRITER_SHA256, EXPECTED_WRITER_SHA256)
        self.assertEqual(checker.M51_OUTPUT_SHA256, EXPECTED_M51_DIGEST)
        self.assertEqual(checker.M52_OUTPUT_SHA256, EXPECTED_M52_DIGEST)
        self.assertEqual(checker.AGGREGATE_OUTPUT_SHA256, EXPECTED_AGGREGATE_DIGEST)
        self.assertEqual(checker.REFERENCE_TARGET, "target:" + EXPECTED_AGGREGATE_DIGEST)
        self.assertEqual(
            checker.CROSS_CHECK_TARGET,
            "target:" + EXPECTED_M51_DIGEST + ":" + EXPECTED_M52_DIGEST,
        )
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(deps["gguf_writer"]["sha256"], EXPECTED_WRITER_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(self.contract["header"]["sha256"], EXPECTED_HEADER_SHA256)
        self.assertEqual(self.contract["reference"]["aggregate_output_sha256"], EXPECTED_AGGREGATE_DIGEST)
        self.assertEqual(self.contract["cross_check"]["m51_w13_output_sha256"], EXPECTED_M51_DIGEST)
        self.assertEqual(self.contract["cross_check"]["m52_w2_output_sha256"], EXPECTED_M52_DIGEST)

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
            {"slice_%s_%s" % (layer, kind) for layer in checker.LAYER_KEYS for kind in checker.KINDS},
        )
        for expected in (
            "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
            "layer_coverage", "slice_coverage", "frozen_header_provenance",
            "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
            "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
            "gguf_writer_live_sha256", "dependency_pins", "converter_needles",
            "reference_spec", "slice_spec", "embedded_slice_blobs", "slice_identity",
            "output_digest_pins", "cross_check_identity", "scope_flags",
            "summary_expectations", "no_network", "no_probe_read",
            "file_read_allowlist", "aggregate_output_digest", "aggregate_bit_exact",
            "finite_values", "cross_check_reproduction", "sentinel_write",
            "run_completed", "summary_shape", "committed_summary_authentic",
            "committed_summary_digest", "verdict_integrity",
        ):
            self.assertIn(expected, checker.CHECK_NAMES)

    def test_is_int_rejects_bool(self):
        self.assertTrue(checker.m64_is_int(0))
        self.assertTrue(checker.m64_is_int(8))
        self.assertFalse(checker.m64_is_int(False))
        self.assertFalse(checker.m64_is_int(True))

    def test_all_8_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["layers"]
        self.assertEqual(set(section), set(checker.LAYER_KEYS))
        total = 0
        for layer in checker.LAYER_KEYS:
            self.assertEqual(set(section[layer]), set(checker.KINDS))
            for kind in checker.KINDS:
                entry = section[layer][kind]
                self.assertEqual(set(entry), set(checker.BLOBS) | {"output"})
                for blob in checker.BLOBS:
                    detail = entry[blob]
                    raw = base64.b64decode(detail["base64"], validate=True)
                    self.assertEqual(len(raw), detail["slice_bytes"])
                    expected = checker.FROZEN_BLOBS[(layer, kind, blob)]
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), expected[1])
                    total += len(raw)
                out = entry["output"]
                self.assertEqual(out["sha256"], checker.FROZEN_OUTPUTS[(layer, kind)][1])
                self.assertTrue(out["finite"])
        self.assertTrue(checker.m64_check_embedded_slice_blobs(self.contract))
        self.assertTrue(checker.m64_check_slice_identity(self.contract))
        self.assertTrue(checker.m64_check_output_pins(self.contract))
        self.assertEqual(total, 4 * (18432 + 576 + 9216 + 288))

    def test_slice_offsets_derived_from_header_base_for_every_slice(self):
        header = self.contract["header"]
        section = self.contract["layers"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["json_key_count"], 1245)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        for layer, kind in checker.SLICE_KEYS:
            for blob in checker.BLOBS:
                entry = section[layer][kind][blob]
                self.assertEqual(header["data_base"] + entry["data_offsets"][0], entry["absolute_start"])
                self.assertGreater(entry["data_offsets"][1], entry["data_offsets"][0])
        self.assertTrue(checker.m64_check_slice_identity(self.contract))
        self.assertTrue(checker.m64_check_layer_coverage(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(len(checker.DEQUANT_NEEDLES), 7)
        for needle in checker.DEQUANT_NEEDLES:
            self.assertIn(needle, converter)
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertTrue(checker.m64_check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.m64_check_converter_needles(REPO_ROOT, self.contract))
        self.assertEqual(self.contract["converter"]["function"], "_dequant_expert_chunk")
        self.assertIsNone(self.contract["converter"]["amax"])
        self.assertIsNone(self.contract["converter"]["denominator"])
        self.assertEqual(self.contract["converter"]["kinds"]["w13"]["rows"],
                         {"start": 0, "step": 1, "stop": 8})
        self.assertEqual(self.contract["converter"]["kinds"]["w2"]["rows"],
                         {"start": 0, "step": 1, "stop": 8})

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256),
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
            (REPO_ROOT / checker.GGUF_WRITER_REL, EXPECTED_WRITER_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.m64_check_dependency_pins(self.contract))

    def test_transitive_source_pins_cover_all_python_sources(self):
        pins = self.contract["transitive_source_pins"]
        self.assertEqual(len(pins["files"]), 148)
        self.assertEqual(pins["file_count"], 148)
        self.assertEqual(pins["roots"], ["conversion", "gguf-py/gguf"])
        self.assertEqual(pins["files"], checker.FROZEN_TRANSITIVE_FILES)
        self.assertTrue(checker.m64_check_transitive_source_pins(REPO_ROOT, self.contract))
        ok, snapshot = checker.m64_collect_source_snapshot(REPO_ROOT, self.contract)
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
        self.assertIs(flags["mxfp8_layers_20_through_23"], True)
        self.assertTrue(checker.m64_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])

    def test_real_converter_dequant_all_8_slices(self):
        ok, snapshot = checker.m64_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        module = checker.m64_load_converter_module(
            REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL, snapshot
        )
        blobs = checker.m64_decode_slices(self.contract)
        aggregate = hashlib.sha256()
        for layer, kind in checker.SLICE_KEYS:
            raw = blobs[(layer, kind)]
            weight, scale, name, expert, rows = checker.m64_make_inputs(raw, self.contract, kind)
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, None, None, name, expert, rows,
            )
            reference = checker.m64_independent_reference(raw, self.contract, kind)
            expected = self.contract["layers"][layer][kind]["output"]
            self.assertEqual(converted.dtype.name, "float32")
            self.assertEqual(list(converted.shape), expected["shape"])
            self.assertEqual(
                hashlib.sha256(converted.tobytes()).hexdigest(), expected["sha256"]
            )
            self.assertEqual(converted.tobytes(), reference.tobytes())
            aggregate.update(converted.tobytes())
        self.assertEqual(aggregate.hexdigest(), EXPECTED_AGGREGATE_DIGEST)

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.m64_run_check(self.root)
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
        self.assertEqual(summary["gguf_writer_sha256"], EXPECTED_WRITER_SHA256)
        self.assertEqual(summary["reference_output_sha256"], "target:" + EXPECTED_AGGREGATE_DIGEST)
        self.assertEqual(
            summary["cross_check_output_sha256"],
            "target:" + EXPECTED_M51_DIGEST + ":" + EXPECTED_M52_DIGEST,
        )
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["finite_values"], 110592)
        self.assertEqual(summary["layer_count"], 4)
        self.assertEqual(summary["slice_count"], EXPECTED_SLICE_CHECKS)
        self.assertEqual(summary["layers_checked"], "20..23")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.m64_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("8 MXFP8 slices", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.m64_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.m64_run_check(self.root)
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
        self.assertIn("PASS 44/44", result.stdout)
        self.assertIn("slice checks: 8/8", result.stdout)
        self.assertIn("counts: 44/44 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "MXFP8_DEQUANT_ALL.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 44, "passed": 44, "failed": 0})
        self.assertEqual(summary["slice_check_counts"]["passed"], 8)
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_real_tree_run_restores_canonical_summary_bytes(self):
        canonical = REPO_ROOT / checker.SUMMARY_REL
        original = canonical.read_bytes()
        try:
            summary = checker.m64_run_check(REPO_ROOT)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertEqual(summary["blocker"], "")
            self.assertEqual(canonical.read_bytes(), original)
        finally:
            canonical.write_bytes(original)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.m64_fail_closed_summary()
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
        original = checker.m64_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "m64_write_json", tracking):
            summary = checker.m64_run_check(self.root)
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
        checker.m64_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.m64_run_check(self.root)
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
            entry = c["layers"]["20"]["w13"]["weight"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go(
            "embedded_slice_blobs", "slice_20_w13", "aggregate_output_digest",
        )

    def test_tampered_slice_output_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["23"]["w2"]["output"].__setitem__("sha256", "0" * 64),
        )
        self.assert_no_go("output_digest_pins", "slice_23_w2")

    def test_tampered_cross_check_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["cross_check"].__setitem__("m51_w13_output_sha256", "0" * 64),
        )
        self.assert_no_go("cross_check_identity")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.DEQUANT_NEEDLES[4]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles", "transitive_source_pins")

    def test_drifted_dependency_pin_forces_no_go(self):
        for key in ("gguf_tensor_mapping", "gguf_constants", "gguf_lazy",
                    "gguf_writer", "conversion_base"):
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
        path = self.root / "conversion" / "m64_unpinned.py"
        path.write_text("VALUE = 1\n", encoding="utf-8")
        self.assert_no_go("transitive_source_pins")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["slice_20_w13"] = False
        payload["check_counts"] = {"total": 44, "passed": 43, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.m64_json_bytes(payload))
        summary = checker.m64_run_check(self.root)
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
        summary = checker.m64_run_check(self.root)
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
        summary = checker.m64_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.m64_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bool_int_lookalike_in_summary_rejected(self):
        payload = checker.m64_load_json(self.root / checker.SUMMARY_REL)
        payload["checks"]["frozen_contract"] = 1
        payload["check_counts"]["passed"] = True
        self.assertFalse(checker.m64_check_summary_shape(payload))
        path = self.root / checker.SUMMARY_REL
        path.write_bytes(checker.m64_json_bytes(payload))
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("committed_summary_authentic", result.stdout)

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.m64_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "m64_write_json", side_effect=OSError("write disabled")):
            summary = checker.m64_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_final_write_failure_removes_target_and_raises(self):
        target = self.root / checker.SUMMARY_REL
        real_write = checker.m64_write_json
        calls = []

        def write_twice(path, payload):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("final write failed")
            return real_write(path, payload)

        with mock.patch.object(checker, "m64_write_json", write_twice):
            with self.assertRaisesRegex(OSError, "final write failed"):
                checker.m64_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M64_MXFP8_DEQUANT_ALL_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "_TRUSTED_OS_REPLACE", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.m64_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "m64_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.m64_main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

    def test_noncanonical_bootstrap_is_labeled_uncommitted(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 44/44", result.stdout)
        self.assertIn("bootstrap opt-in", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertIn(checker.BOOTSTRAP_INFO, summary["info"])
        self.assertTrue(any(
            line.startswith("BOOTSTRAP PASS (uncommitted):") for line in summary["info"]
        ))
        self.assertIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        self.assertNotEqual(
            out.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes()
        )
        self.assertFalse(canonical.exists())

    def test_canonical_bootstrap_regenerates_committed_bytes(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 44/44", result.stdout)
        self.assertNotIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        self.assertIn("BOOTSTRAP WARNING: uncommitted / generation-only", result.stdout)
        summary = json.loads(canonical.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(
            canonical.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes()
        )
        self.assertEqual(hashlib.sha256(canonical.read_bytes()).hexdigest(), EXPECTED_SUMMARY_SHA256)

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
        self.assertTrue(checker.m64_check_no_network())
        self.assertTrue(checker.m64_check_no_probe_read())
        self.assertTrue(checker.m64_check_file_read_allowlist())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIs(self.contract["reference"]["scale_byte_255_rejected"], True)

    def test_forged_pyc_technique_is_non_vacuous(self):
        victim = Path(self._tmp.name) / "victim.py"
        victim.write_text("VALUE = 0\n", encoding="utf-8")
        payload = "M64_FORGED_PYC_RAN = True\n"
        cache = plant_forged_pyc(victim, payload)
        self.assertTrue(cache.is_file())
        header = importlib.util.MAGIC_NUMBER + struct.pack(
            "<III", 0, int(victim.stat().st_mtime), victim.stat().st_size & 0xFFFFFFFF
        )
        self.assertEqual(cache.read_bytes()[:len(header)], header)
        spec = importlib.util.spec_from_file_location("m64_victim", victim)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(getattr(module, "M64_FORGED_PYC_RAN", False), True)

    def test_forged_converter_pyc_cannot_force_pass(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["20"]["w13"]["weight"].__setitem__("sha256", "0" * 64),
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
            lambda c: c["layers"]["23"]["w2"]["weight"].__setitem__("sha256", "0" * 64),
        )
        cache = plant_forged_pyc(self.root / checker.LAZY_REL)
        self.assertTrue(cache.is_file())
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertIn("embedded_slice_blobs", result.stdout)

    def test_snapshot_loader_ignores_post_pinning_disk_mutation(self):
        ok, snapshot = checker.m64_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        converter = self.root / checker.CONVERTER_REL
        converter.write_text(converter.read_text(encoding="utf-8") + "\n# TOCTOU\n", encoding="utf-8")
        self.assertNotIn(b"TOCTOU", snapshot[str(converter.resolve())])
        module = checker.m64_load_converter_module(self.root, converter, snapshot)
        self.assertIsNotNone(module._dequant_expert_chunk)
        self.assertFalse(hasattr(module, "TOCTOU"))

    def test_snapshot_finder_refuses_unpinned_module(self):
        ok, snapshot = checker.m64_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        finder, _, _ = checker.m64_install_snapshot_loader(
            self.root, snapshot, self.root / checker.CONVERTER_REL
        )
        try:
            with self.assertRaisesRegex(ImportError, "unpinned module"):
                finder.find_spec("m64_not_pinned", None, None)
        finally:
            checker.m64_remove_snapshot_loader(finder)

    def test_no_go_run_does_not_assert_slice_verification(self):
        real_reference = checker.m64_independent_reference

        def wrong_reference(blobs, facts, kind):
            return np.zeros_like(real_reference(blobs, facts, kind))

        with mock.patch.object(checker, "m64_independent_reference", wrong_reference):
            summary = checker.m64_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        info = " ".join(summary["info"])
        self.assertIn("live dequant FAILED", info)
        self.assertIn("digests FAILED", info)
        self.assertNotIn("E4M3/UE8M0 reference agree byte-for-byte", info)
        self.assertNotIn("outputs match the frozen digests", info)

    def test_no_go_run_does_not_claim_pins_frozen_and_verified(self):
        path = self.root / checker.GGUF_WRITER_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        summary = checker.m64_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        info = " ".join(summary["info"])
        self.assertIn("pin closure FAILED", info)
        self.assertIn("transitive source pins FAILED", info)
        self.assertNotIn("are frozen and verified before any import", info)

    def test_root_level_transformers_is_not_preloaded(self):
        marker = self.root / "PRELOAD_MARKER"
        (self.root / "transformers.py").write_text(
            "from pathlib import Path\nPath(%r).write_text('RAN')\n" % str(marker),
            encoding="utf-8",
        )
        env = cli_env()
        env["PYTHONPATH"] = str(self.root) + os.pathsep + str(REPO_ROOT / "gguf-py")
        result = subprocess.run(
            [sys.executable, str(CHECKER), "--root", str(self.root)],
            cwd=str(self.root), capture_output=True, text=True, env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("verdict: PASS", result.stdout)
        self.assertFalse(marker.exists())

    def test_new_audit_files_are_ascii_only_without_tabs_or_crlf(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw, name)
            self.assertNotIn(b"\r", raw, name)
        summary = checker.m64_load_json(AUDIT_DIR / "M64_MXFP8_DEQUANT_ALL_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
