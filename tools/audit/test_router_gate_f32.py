"""Behavior tests for the offline real-weight MoE router gate."""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_router_gate_f32.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_router_gate_f32 as checker

EXPECTED_TOTAL_CHECKS = 33
EXPECTED_SUMMARY_KEYS = 28
EXPECTED_CHECKER_SHA256 = "e5f35d676c1d1ad44342e5deed30234df65480dc6395a266d6bb315daef6d1e9"
EXPECTED_CONTRACT_SHA256 = "a153ff773b6bab22117f04e0a6016690a9a7b33a722edb3ee8858c39d09b0ba6"
EXPECTED_SUMMARY_SHA256 = "64ed5e000e93172bf05a621a79bab6e25ccf50c88d617a7cd6d698fdbbf0665f"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_WEIGHT_BLOB_SHA256 = "322f95a13ba9e3eb1ebd5583879df4ab016d661bf74e7d87e90992287b346474"
EXPECTED_BIAS_BLOB_SHA256 = "e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814"
EXPECTED_WEIGHT_F32_SHA256 = "a033519a5c9d5f9076dd717ba8c70225979ffbd92e930f27ea6438c10401a3fc"
EXPECTED_BIAS_F32_SHA256 = "e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
NEW_FILES = [
    "ROUTER_GATE_F32.json",
    "check_router_gate_f32.py",
    "test_router_gate_f32.py",
    "ROUTER_GATE_F32.md",
    "M53_ROUTER_GATE_F32_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "ROUTER_GATE_F32.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def tamper_contract(root, mutate):
    payload = checker.load_json(root / checker.CONTRACT_REL)
    mutate(payload)
    checker.write_json(root / checker.CONTRACT_REL, payload)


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


class GateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.load_json(AUDIT_DIR / "ROUTER_GATE_F32.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.run_check(self.root)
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
        self.assertGreaterEqual(written["check_counts"]["failed"], 1)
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
        self.assertEqual(c["summary_path"], "tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "ROUTER_GATE_F32.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        self.assertEqual(checker.WEIGHT_RAW_SHA256, EXPECTED_WEIGHT_BLOB_SHA256)
        self.assertEqual(checker.BIAS_RAW_SHA256, EXPECTED_BIAS_BLOB_SHA256)
        self.assertEqual(checker.WEIGHT_F32_SHA256, EXPECTED_WEIGHT_F32_SHA256)
        self.assertEqual(checker.BIAS_F32_SHA256, EXPECTED_BIAS_F32_SHA256)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.TENSOR_MAPPING_SHA256, EXPECTED_MAPPING_SHA256)
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_LAZY_SHA256)
        for name, digest in (("gate_weight", EXPECTED_WEIGHT_BLOB_SHA256), ("gate_bias", EXPECTED_BIAS_BLOB_SHA256)):
            self.assertEqual(self.contract["slice"][name]["slice_sha256"], digest)
        for name, digest in (("gate_weight", EXPECTED_WEIGHT_F32_SHA256), ("gate_bias", EXPECTED_BIAS_F32_SHA256)):
            self.assertEqual(self.contract["reference"]["output_sha256"][name], digest)
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), EXPECTED_SUMMARY_KEYS)
        self.assertEqual(
            set(checker.CHECK_NAMES),
            {
                "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
                "embedded_slice_blobs", "slice_identity", "frozen_header_provenance",
                "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
                "constants_live_sha256", "lazy_live_sha256", "dependency_pins",
                "converter_needles", "base_f32_needles", "mapped_names_live",
                "f32_requirement_live", "gate_weight_torch_f32_digest",
                "gate_weight_python_f32_digest", "gate_weight_bit_exact",
                "gate_bias_f32_digest", "gate_bias_identity", "bf16_f32_roundtrip",
                "gate_weight_finite_values", "gate_bias_finite_values", "scope_flags",
                "summary_expectations", "no_network", "no_probe_read",
                "sentinel_write", "run_completed", "summary_shape",
                "committed_summary_authentic", "committed_summary_digest",
            },
        )

    def test_embedded_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["slice"]
        raw = {name: base64.b64decode(entry["base64"], validate=True) for name, entry in section.items()}
        self.assertEqual(len(raw["gate_weight"]), 36864)
        self.assertEqual(len(raw["gate_bias"]), 512)
        for name, data in raw.items():
            self.assertEqual(checker.sha256_bytes(data), section[name]["slice_sha256"])
            self.assertEqual(len(data), section[name]["slice_bytes"])
        f32 = checker.python_bf16_to_f32(raw["gate_weight"])
        self.assertEqual(len(f32), 73728)
        self.assertEqual(checker.sha256_bytes(f32), EXPECTED_WEIGHT_F32_SHA256)
        self.assertEqual(raw["gate_bias"], f32[:0] + raw["gate_bias"])
        self.assertEqual(checker.sha256_bytes(raw["gate_bias"]), EXPECTED_BIAS_F32_SHA256)
        self.assertTrue(checker.bf16_f32_roundtrip(raw["gate_weight"], f32))
        self.assertTrue(checker.check_embedded_slice_blobs(self.contract))

    def test_slice_offsets_derived_from_header_base(self):
        header = self.contract["header"]
        section = self.contract["slice"]
        prov = self.contract["provenance"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        for name in ("gate_weight", "gate_bias"):
            entry = section[name]
            start, stop = entry["data_offsets"]
            self.assertEqual(header["data_base"] + start, entry["absolute_start"])
            self.assertGreater(stop, start)
            self.assertEqual(
                prov["slice_ranges"][name],
                "bytes=%d-%d" % (entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1),
            )
        self.assertEqual(section["gate_weight"]["row_slice"], [0, 8, 1])
        self.assertEqual(section["gate_weight"]["f32_bytes"], 73728)
        self.assertEqual(section["gate_bias"]["f32_bytes"], 512)
        self.assertTrue(checker.check_slice_identity(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        base = (REPO_ROOT / checker.BASE_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.ROUTER_NEEDLES), 3)
        self.assertEqual(len(checker.F32_NEEDLES), 2)
        self.assertEqual(len(checker.ALL_NEEDLES), 5)
        for needle in checker.ROUTER_NEEDLES:
            self.assertIn(needle, converter)
        for needle in checker.F32_NEEDLES:
            self.assertIn(needle, base)
        self.assertIn("e_score_correction_bias", checker.ROUTER_NEEDLES[1])
        self.assertIn(".e_score_correction_bias", checker.ROUTER_NEEDLES[2])
        self.assertTrue(checker.check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.check_converter_needles(REPO_ROOT, self.contract))
        self.assertTrue(checker.check_base_f32_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256),
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.check_dependency_pins(self.contract))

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
        self.assertTrue(checker.check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])

    def test_real_converter_apis_produce_frozen_names_and_f32_requirement(self):
        module = checker.load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        dummy, gguf, cls = checker.make_minimal_instance(module)
        self.assertIs(type(dummy), cls)
        self.assertEqual(dummy._fp8_e4m3_preserved, set())
        self.assertIs(dummy._fp8_as_q8, False)
        self.assertEqual(dummy._fp8_dequantized, set())
        self.assertIsInstance(dummy.tensor_map, gguf.TensorNameMap)
        for name in ("gate_weight", "gate_bias"):
            expected = checker.EXPECTED_SLICES[name]
            filtered, _ = cls.filter_tensors((expected["source_tensor"], lambda: None))
            self.assertEqual(filtered, expected["filtered_tensor"])
            self.assertEqual(dummy.tensor_map.get_name(filtered), expected["tensor_map_name"])
            mapped = dummy.map_tensor_name(filtered)
            self.assertEqual(mapped, expected["base_map_name"])
            emitted = [new_name for new_name, _ in dummy.modify_tensors(None, filtered, None)]
            self.assertEqual(emitted, [expected["mapped_name"]])
            self.assertIs(dummy._tensor_requires_f32(mapped, 0, expected["n_dims"]), True)

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(
            summary["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": EXPECTED_TOTAL_CHECKS, "failed": 0},
        )
        self.assertTrue(all(value is True for value in summary["checks"].values()))
        self.assertEqual(summary["converter_sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(summary["base_sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(summary["tensor_mapping_sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(summary["constants_sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(summary["lazy_sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(summary["gate_weight_f32_sha256"], EXPECTED_WEIGHT_F32_SHA256)
        self.assertEqual(summary["gate_bias_f32_sha256"], EXPECTED_BIAS_F32_SHA256)
        self.assertEqual(summary["differing_bytes"], {"gate_weight": 0, "gate_bias": 0})
        self.assertEqual(summary["gate_weight_finite_values"], 18432)
        self.assertEqual(summary["gate_bias_finite_values"], 128)
        self.assertEqual(summary["summary_path"], "tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("18432 values / 73728 bytes", info)
        self.assertIn("128 values / 512 bytes", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("internal regression invariant", info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.run_check(self.root)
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
        self.assertIn("counts: 33/33 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: gate_weight 0, gate_bias 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "ROUTER_GATE_F32.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 33, "passed": 33, "failed": 0})
        self.assertEqual(summary["differing_bytes"], {"gate_weight": 0, "gate_bias": 0})
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_real_tree_run_restores_canonical_summary_bytes(self):
        canonical = REPO_ROOT / checker.SUMMARY_REL
        original = canonical.read_bytes()
        try:
            summary = checker.run_check(REPO_ROOT)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertEqual(summary["blocker"], "")
            self.assertEqual(canonical.read_bytes(), original)
        finally:
            canonical.write_bytes(original)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.fail_closed_summary()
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
        original = checker.write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "write_json", tracking):
            summary = checker.run_check(self.root)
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
        checker.write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        written = read_summary(self.root)
        self.assertNotEqual(written, stale)
        self.assertEqual(written, summary)
        self.assertIs(written["checks"]["frozen_contract"], False)
        self.assertIs(written["checks"]["committed_summary_authentic"], False)
        self.assertIs(written["checks"]["summary_shape"], True)
        self.assertGreaterEqual(written["check_counts"]["failed"], 1)

    def test_missing_canonical_summary_fails_closed(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("verdict: NO_GO", result.stdout)
        canonical.unlink()
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertNotEqual(summary["blocker"], "")
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written["verdict"], "NO_GO")

    def test_noncanonical_bootstrap_is_labeled_uncommitted(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("counts: 33/33 passed, 0 failed", result.stdout)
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
        self.assertIn("counts: 33/33 passed, 0 failed", result.stdout)
        self.assertNotIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        summary = json.loads(canonical.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertFalse(any(
            line.startswith("BOOTSTRAP PASS (uncommitted):") for line in summary["info"]
        ))
        self.assertEqual(
            canonical.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes()
        )
        self.assertEqual(hashlib.sha256(canonical.read_bytes()).hexdigest(), EXPECTED_SUMMARY_SHA256)

    def test_checker_file_read_calls_are_allowlisted(self):
        tree = ast.parse(CHECKER.read_text(encoding="utf-8"))
        allowed = {
            "path.read_bytes", "path.read_text",
            "Path(__file__).read_bytes", "Path(__file__).read_text",
        }
        seen = {
            ast.unparse(node.func)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("read_bytes", "read_text")
        }
        self.assertTrue(seen)
        self.assertLessEqual(seen, allowed)

    def test_tampered_weight_blob_bytes_force_no_go(self):
        def mutate(c):
            entry = c["slice"]["gate_weight"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go("embedded_slice_blobs", "gate_weight_torch_f32_digest",
                          "gate_weight_python_f32_digest")

    def test_tampered_bias_blob_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["gate_bias"].__setitem__("slice_sha256", "0" * 64),
        )
        self.assert_no_go("embedded_slice_blobs", "frozen_contract")

    def test_wrong_mapped_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["gate_weight"].__setitem__(
                "mapped_name", "blk.0.ffn_gate_inp.bias"
            ),
        )
        self.assert_no_go("mapped_names_live", "embedded_slice_blobs", "frozen_contract",
                          "slice_identity")

    def test_wrong_source_tensor_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["gate_bias"].__setitem__(
                "source_tensor", "model.llm.layers.0.mlp.gate.weight"
            ),
        )
        self.assert_no_go("mapped_names_live", "embedded_slice_blobs", "frozen_contract",
                          "slice_identity")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.ROUTER_NEEDLES[1]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles")

    def test_missing_base_f32_needle_forces_no_go(self):
        path = self.root / checker.BASE_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.F32_NEEDLES[1]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("base_live_sha256", "base_f32_needles")

    def test_drifted_converter_hash_pin_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["converter"].__setitem__("sha256", "1" * 64))
        self.assert_no_go("frozen_contract")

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
        self.assert_no_go("lazy_live_sha256")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["gate_weight_bit_exact"] = False
        payload["check_counts"] = {"total": 33, "passed": 32, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.json_bytes(payload))
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotIn("FABRICATED EVIDENCE", " ".join(written["info"]))
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)

    def test_checker_hash_drift_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("checker_sha256", "0" * 64))
        self.assert_no_go("frozen_checker_sha256")

    def test_extra_top_level_key_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("extra_unknown_key", "hello"))
        self.assert_no_go("frozen_contract")

    def test_malformed_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).write_text("{not json\n", encoding="utf-8")
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bit_exact_failure_forces_no_go(self):
        with mock.patch.object(checker, "python_bf16_to_f32", return_value=b"\x00" * 73728):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["gate_weight_bit_exact"], False)
        self.assertIs(summary["checks"]["gate_weight_python_f32_digest"], False)
        self.assertIn("gate_weight_bit_exact", summary["blocker"])

    def test_bias_identity_failure_forces_no_go(self):
        fake = {
            "gate_weight_torch_f32_digest": True,
            "gate_weight_python_f32_digest": True,
            "gate_weight_bit_exact": True,
            "gate_bias_f32_digest": False,
            "gate_bias_identity": False,
            "bf16_f32_roundtrip": True,
            "gate_weight_finite_values": True,
            "gate_bias_finite_values": True,
        }
        with mock.patch.object(checker, "run_f32_checks", return_value=(fake, {"gate_weight": 0, "gate_bias": -1}, {"gate_weight": 18432, "gate_bias": 128})):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["gate_bias_identity"], False)
        self.assertIn("gate_bias_identity", summary["blocker"])

    def test_mapped_name_failure_forces_no_go(self):
        fake = {"mapped_names_live": False, "f32_requirement_live": True}
        with mock.patch.object(checker, "run_real_code_checks", return_value=fake):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["mapped_names_live"], False)
        self.assertIn("mapped_names_live", summary["blocker"])

    def test_f32_requirement_failure_forces_no_go(self):
        fake = {"mapped_names_live": True, "f32_requirement_live": False}
        with mock.patch.object(checker, "run_real_code_checks", return_value=fake):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["f32_requirement_live"], False)
        self.assertIn("f32_requirement_live", summary["blocker"])

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "write_json", side_effect=OSError("write disabled")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_all_write_primitives_fail_warns_instead_of_claiming_cleanup(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "write_json", side_effect=OSError("write disabled")):
            with mock.patch.object(Path, "unlink", side_effect=OSError("unlink disabled")):
                with mock.patch.object(Path, "write_bytes", side_effect=OSError("write disabled")):
                    summary = checker.run_check(self.root)
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        rc = checker.main(["--root", str(self.root)])
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertTrue(any(line.startswith("stale_summary_cleanup_failed:") for line in summary["info"]))
        self.assertEqual(rc, 1)
        self.assertIn("WARNING: stale_summary_cleanup_failed:", stderr.getvalue())
        target = self.root / checker.SUMMARY_REL
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), stale)

    def test_final_write_failure_removes_target_and_raises(self):
        target = self.root / checker.SUMMARY_REL
        real_replace = checker.os.replace
        calls = []

        def replace_twice(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("final write failed")
            return real_replace(src, dst)

        with mock.patch.object(checker.os, "replace", replace_twice):
            with self.assertRaisesRegex(OSError, "final write failed"):
                checker.run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker.os, "replace", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

    def test_checker_never_reads_probe_cache_or_network(self):
        source = CHECKER.read_text(encoding="utf-8")
        for token in checker.FORBIDDEN_TOKENS:
            self.assertEqual(source.count(token), 1, token)
        tree = ast.parse(source)
        loads = 0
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
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "spec_from_file_location":
                    loads += 1
        self.assertEqual(loads, 1)
        self.assertTrue(checker.check_no_network())
        self.assertTrue(checker.check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIs(self.contract["reference"]["roundtrip_internal_regression"], True)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
        summary = checker.load_json(AUDIT_DIR / "M53_ROUTER_GATE_F32_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
