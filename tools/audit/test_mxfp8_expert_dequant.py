"""Behavior tests for the offline real-weight MXFP8 expert dequant gate."""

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

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_mxfp8_expert_dequant.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_mxfp8_expert_dequant as checker

EXPECTED_TOTAL_CHECKS = 28
EXPECTED_CHECKER_SHA256 = "e9f3e88a9217c94de6bba68e396b4e5f8daf251d8b6170ebfbd11e045abe39b2"
EXPECTED_CONTRACT_SHA256 = "9540aecbe9ab707763dec1da049c921c36a6022078ee8016497f6d910faa9fb4"
EXPECTED_SUMMARY_SHA256 = "77101ba7003898ed14c774e4407bcc775403fd2118454cb9f359d86bea01508d"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_WEIGHT_SHA256 = "65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf"
EXPECTED_SCALE_SHA256 = "337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_OUTPUT_SHA256 = "5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4"
NEW_FILES = [
    "MXFP8_EXPERT_DEQUANT.json",
    "check_mxfp8_expert_dequant.py",
    "test_mxfp8_expert_dequant.py",
    "MXFP8_EXPERT_DEQUANT.md",
    "M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json",
]


def cli_env():
    env = os.environ.copy()
    paths = [
        str(REPO_ROOT),
        str(REPO_ROOT.parent / "loopkit" / "src"),
        str(REPO_ROOT / "gguf-py"),
    ]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def make_fixture_tree(tmp):
    root = Path(tmp) / "repo"
    (root / "tools" / "audit").mkdir(parents=True)
    shutil.copy(AUDIT_DIR / "MXFP8_EXPERT_DEQUANT.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    dst = root / checker.CONVERTER_REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / checker.CONVERTER_REL, dst)
    shutil.copy(REPO_ROOT / "conversion" / "base.py", dst.parent / "base.py")
    lazy = root / checker.LAZY_REL
    lazy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / checker.LAZY_REL, lazy)
    return root


def write_contract(root, payload):
    checker.write_json(root / checker.CONTRACT_REL, payload)


def tamper_contract(root, mutate):
    payload = checker.load_json(root / checker.CONTRACT_REL)
    mutate(payload)
    write_contract(root, payload)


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
        self.contract = checker.load_json(AUDIT_DIR / "MXFP8_EXPERT_DEQUANT.json")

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
        self.assertEqual(c["frozen_on"], "2026-11-28")
        self.assertEqual(c["scope"], checker.NOTE)
        self.assertEqual(c["note"], checker.NOTE)
        self.assertEqual(c["description"], checker.DESCRIPTION)
        self.assertEqual(c["summary_path"], "tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "MXFP8_EXPERT_DEQUANT.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        self.assertEqual(checker.WEIGHT_SHA256, EXPECTED_WEIGHT_SHA256)
        self.assertEqual(checker.SCALE_SHA256, EXPECTED_SCALE_SHA256)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_LAZY_SHA256)
        self.assertEqual(checker.OUTPUT_SHA256, EXPECTED_OUTPUT_SHA256)
        blobs = self.contract["slice"]["blobs"]
        for name, expected in (("weight", EXPECTED_WEIGHT_SHA256), ("scale", EXPECTED_SCALE_SHA256)):
            self.assertEqual(blobs[name]["sha256"], expected)
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(self.contract["reference"]["output_sha256"], EXPECTED_OUTPUT_SHA256)
        self.assertEqual(self.contract["converter"]["output_sha256"], EXPECTED_OUTPUT_SHA256)

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        self.assertEqual(
            set(checker.CHECK_NAMES),
            {
                "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
                "embedded_slice_blobs", "slice_tensor_metadata", "slice_offsets",
                "slice_identity", "frozen_header_provenance", "converter_live_sha256",
                "base_live_sha256", "lazy_live_sha256", "converter_needles",
                "dependency_pins", "scope_flags", "summary_expectations",
                "no_network", "no_probe_read", "scale_no_nan_byte",
                "converter_output_shape", "converter_output_digest",
                "reference_output_digest", "converter_ref_bit_exact",
                "finite_values", "run_completed", "sentinel_write",
                "summary_shape", "committed_summary_authentic",
                "committed_summary_digest",
            },
        )
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), 23)

    def test_embedded_blobs_decode_to_frozen_lengths_and_digests(self):
        blobs = self.contract["slice"]["blobs"]
        raw = {name: base64.b64decode(entry["base64"], validate=True) for name, entry in blobs.items()}
        self.assertEqual(len(raw["weight"]), 18432)
        self.assertEqual(len(raw["scale"]), 576)
        for name, data in raw.items():
            self.assertEqual(checker.sha256_bytes(data), blobs[name]["sha256"])
        self.assertTrue(checker.check_embedded_slice_blobs(self.contract))

    def test_scale_bytes_have_no_nan_byte_and_frozen_range(self):
        raw = base64.b64decode(self.contract["slice"]["blobs"]["scale"]["base64"], validate=True)
        values = np.frombuffer(raw, dtype=np.uint8)
        self.assertEqual(values.size, 576)
        self.assertEqual(int(values.min()), 113)
        self.assertEqual(int(values.max()), 115)
        self.assertFalse(np.any(values == 255))

    def test_slice_offsets_derived_from_header_base(self):
        prov = self.contract["provenance"]
        meta = self.contract["tensor_metadata"]
        blobs = self.contract["slice"]["blobs"]
        self.assertEqual(prov["header_len"], 148408)
        self.assertEqual(prov["data_base_offset"], 148416)
        self.assertEqual(prov["n_tensors"], 1245)
        self.assertEqual(prov["header_sha256"], EXPECTED_HEADER_SHA256)
        mapping = (
            ("weight", "w13_weight", 4683688032),
            ("scale", "w13_weight_scale", 15831361632),
        )
        for name, tensor, offset in mapping:
            self.assertEqual(prov["data_base_offset"] + meta[tensor]["data_offsets"][0], offset)
            self.assertEqual(blobs[name]["absolute_offset"], offset)
            self.assertEqual(
                prov["byte_ranges"][name],
                "bytes=%d-%d" % (offset, offset + blobs[name]["bytes"] - 1),
            )
        self.assertTrue(checker.check_slice_offsets(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        text = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.DEQUANT_NEEDLES), 7)
        for needle in checker.DEQUANT_NEEDLES:
            self.assertIn(needle, text)
        self.assertTrue(checker.check_live_hash(
            REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256,
        ))
        self.assertTrue(checker.check_converter_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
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
        self.assertEqual(
            self.contract["cycle_audit_required"],
            "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains mandatory for any future number.",
        )
        self.assertTrue(checker.check_scope_flags(self.contract))

    def test_slice_identity_is_consistent(self):
        self.assertTrue(checker.check_slice_identity(self.contract))
        slice_facts = self.contract["slice"]
        converter = self.contract["converter"]
        self.assertEqual(slice_facts["layer"], converter["layer"])
        self.assertEqual(slice_facts["expert"], converter["expert"])
        self.assertEqual(slice_facts["tensor"], converter["name"])
        self.assertIsNone(converter["amax"])
        self.assertIsNone(converter["denominator"])
        self.assertEqual(converter["fake_weight_shape"], [1, 8, 2304])
        self.assertEqual(converter["fake_scale_shape"], [1, 8, 72])

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(
            summary["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": EXPECTED_TOTAL_CHECKS, "failed": 0},
        )
        self.assertTrue(all(value is True for value in summary["checks"].values()))
        self.assertNotIn("checker_sha256", summary)
        self.assertNotIn("contract_sha256", summary)
        self.assertEqual(summary["converter_sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(summary["base_sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(summary["lazy_sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(summary["reference_output_sha256"], EXPECTED_OUTPUT_SHA256)
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["summary_path"], "tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("18432 finite values", info)
        self.assertIn("differing bytes 0/73728", info)
        self.assertIn("no byte 255 NaN", info)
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
        self.assertIn("counts: 28/28 passed, 0 failed", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_cli_passes_and_restores_matching_summary_bytes(self):
        summary_path = REPO_ROOT / checker.SUMMARY_REL
        original = summary_path.read_bytes()
        try:
            result = run_cli(REPO_ROOT)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            current = summary_path.read_bytes()
            self.assertEqual(current, original)
            self.assertEqual(hashlib.sha256(current).hexdigest(), EXPECTED_SUMMARY_SHA256)
            summary = read_summary(REPO_ROOT)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertEqual(summary["check_counts"]["failed"], 0)
        finally:
            summary_path.write_bytes(original)
        self.assertEqual(summary_path.read_bytes(), original)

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
        self.assertGreaterEqual(written["check_counts"]["failed"], 3)

    def test_tampered_embedded_weight_bytes_force_no_go(self):
        def mutate(c):
            entry = c["slice"]["blobs"]["weight"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go(
            "embedded_slice_blobs", "converter_output_digest",
            "reference_output_digest",
        )

    def test_tampered_embedded_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["blobs"]["scale"].__setitem__("sha256", "0" * 64),
        )
        self.assert_no_go("embedded_slice_blobs", "frozen_contract")

    def test_tampered_scale_255_byte_forces_no_go(self):
        def mutate(c):
            entry = c["slice"]["blobs"]["scale"]
            raw = bytearray(base64.b64decode(entry["base64"], validate=True))
            raw[0] = 255
            entry["base64"] = base64.b64encode(bytes(raw)).decode("ascii")
            entry["sha256"] = checker.sha256_bytes(bytes(raw))

        tamper_contract(self.root, mutate)
        self.assert_no_go("scale_no_nan_byte", "frozen_contract", "run_completed")

    def test_wrong_tensor_shape_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["tensor_metadata"]["w13_weight"].__setitem__("shape", [128, 2304, 2305]),
        )
        self.assert_no_go("slice_tensor_metadata", "frozen_contract", "slice_identity")

    def test_wrong_tensor_offset_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["tensor_metadata"]["w13_weight_scale"].__setitem__("data_offsets", [15831213217, 15852446880]),
        )
        self.assert_no_go("slice_offsets", "frozen_contract")

    def test_wrong_absolute_blob_offset_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["blobs"]["weight"].__setitem__("absolute_offset", 4683688033),
        )
        self.assert_no_go("slice_offsets", "frozen_contract")

    def test_wrong_tensor_name_forces_no_go(self):
        def mutate(c):
            meta = c["tensor_metadata"]
            meta["w2_weight"] = meta.pop("w13_weight")

        tamper_contract(self.root, mutate)
        self.assert_no_go("frozen_contract", "slice_tensor_metadata", "slice_identity")

    def test_changed_expert_forces_no_go(self):
        def mutate(c):
            c["slice"]["expert"] = 1
            c["converter"]["expert"] = 1

        tamper_contract(self.root, mutate)
        self.assert_no_go("frozen_contract", "slice_identity", "run_completed")

    def test_changed_layer_forces_no_go(self):
        def mutate(c):
            c["slice"]["layer"] = 21
            c["converter"]["layer"] = 21

        tamper_contract(self.root, mutate)
        self.assert_no_go("frozen_contract", "slice_identity")

    def test_changed_tensor_identity_forces_no_go(self):
        def mutate(c):
            c["slice"]["tensor"] = "w2_weight"
            c["converter"]["name"] = "w2_weight"

        tamper_contract(self.root, mutate)
        self.assert_no_go("frozen_contract", "slice_identity")

    def test_non_null_amax_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["converter"].__setitem__("amax", [1]))
        self.assert_no_go("frozen_contract", "slice_identity")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.DEQUANT_NEEDLES[5]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "            pass"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles", "converter_output_digest")

    def test_drifted_converter_hash_pin_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["converter"].__setitem__("sha256", "1" * 64))
        self.assert_no_go("frozen_contract")

    def test_missing_converter_forces_no_go(self):
        (self.root / checker.CONVERTER_REL).unlink()
        self.assert_no_go("converter_live_sha256", "converter_needles", "run_completed")

    def test_tampered_base_dependency_forces_no_go(self):
        path = self.root / checker.BASE_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        self.assert_no_go("base_live_sha256")

    def test_tampered_lazy_dependency_forces_no_go(self):
        path = self.root / checker.LAZY_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        self.assert_no_go("lazy_live_sha256")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["converter_ref_bit_exact"] = False
        payload["check_counts"] = {"total": 28, "passed": 27, "failed": 1}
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

    def test_missing_committed_summary_forces_no_go(self):
        (self.root / checker.SUMMARY_REL).unlink()
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])

    def test_bootstrap_generates_canonical_bytes(self):
        canonical = self.root / checker.SUMMARY_REL
        original = canonical.read_bytes()
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("bootstrap opt-in", result.stdout)
        generated = out.read_bytes()
        self.assertEqual(generated, original)
        self.assertEqual(hashlib.sha256(generated).hexdigest(), EXPECTED_SUMMARY_SHA256)
        self.assertEqual(json.loads(generated)["summary_path"], checker.SUMMARY_REL)
        self.assertFalse(canonical.exists())

    def test_bootstrap_does_not_bypass_tampered_committed_summary(self):
        (self.root / checker.SUMMARY_REL).write_bytes(b'{"verdict": "PASS"}\n')
        out = Path(self._tmp.name) / "bootstrap" / "bad.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIs(json.loads(out.read_text(encoding="utf-8"))["checks"]["committed_summary_authentic"], False)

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

    def test_independent_reference_ignores_converter_table(self):
        module = checker.load_converter_module(self.root, self.root / checker.CONVERTER_REL)
        with mock.patch.object(module, "_E4M3", np.zeros(256, dtype=np.float32)):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["converter_output_digest"], False)
        self.assertIs(summary["checks"]["reference_output_digest"], True)
        self.assertIs(summary["checks"]["converter_ref_bit_exact"], False)

    def test_reference_table_failure_forces_no_go(self):
        with mock.patch.object(checker, "independent_e4m3_table", return_value=np.zeros(256, dtype=np.float32)):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["converter_output_digest"], True)
        self.assertIs(summary["checks"]["reference_output_digest"], False)
        self.assertIn("reference_output_digest", summary["blocker"])

    def test_nonfinite_converter_output_forces_no_go(self):
        module = checker.load_converter_module(self.root, self.root / checker.CONVERTER_REL)
        bad = np.full((8, 2304), np.nan, dtype=np.float32)
        with mock.patch.object(module, "_dequant_expert_chunk", return_value=bad):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["finite_values"], False)
        self.assertIn("finite_values", summary["blocker"])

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
        target = self.root / "tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json"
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
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

    def test_checker_never_reads_probe_cache_or_network_module(self):
        source = CHECKER.read_text(encoding="utf-8")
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
                    self.assertIn("inkling2", ast.dump(node))
        self.assertEqual(loads, 1)
        self.assertTrue(checker.check_no_network())
        self.assertTrue(checker.check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
        summary = checker.load_json(AUDIT_DIR / "M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
