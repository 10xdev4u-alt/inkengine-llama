"""Behavior tests for the offline BF16->F32 attention-stream controller gate."""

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
CHECKER = AUDIT_DIR / "check_attn_loop_controller_f32.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_attn_loop_controller_f32 as checker

SLICE_NAMES = checker.SLICE_NAMES
EXPECTED_TOTAL_CHECKS = 44
EXPECTED_CHECKER_SHA256 = "9d7dffe7a66b65881748708e6004c18d66c629bb6890fc7a3a05405226cfe643"
EXPECTED_CONTRACT_SHA256 = "532a6324b93173219ddf4b83406653b02fd31febf29f8dc2c8294ea4a8274ecb"
EXPECTED_SUMMARY_SHA256 = "9246d31e29a4d8af633a7a1b8c1efd9de9ce8a1af8e4a372ab103bec067db316"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_BLOB_SHA256 = {
    "attn_gain": "28ba56eb49c4c97fbf0660fd83987af206f79aa6386ca34715aee10881b36dd9",
    "attn_forget": "342db9d223d41526872e67a675374b0a26582c2475fdc77d24c6c19bd5aadc74",
    "k_gain": "b0210751029db1921af52498e4ed4776487309765d56afed4b91289a0fc0040e",
    "k_forget": "3b973db23fc8f7de1178a20ddd1f5bfcdb08d7c9dc642dea60a0d3a66529db7b",
    "v_gain": "8fb2fb7e4e7b99f45898be7dc2439ae75bea51b05f54d1212a17ca8f565a4669",
    "v_forget": "365c827182221f1f1e515f002b8a9982def1ad36f66673705b9a95cce7a8a26e",
}
EXPECTED_F32_SHA256 = {
    "attn_gain": "9232f5f62d266931854881b108339eb942ca8b8cd4ff51c7a8762603e8086f1f",
    "attn_forget": "aba6ce326510967d1d13312c9e8123cd64ef483754717d01d37f3ec52cff74e0",
    "k_gain": "967065d653cfdc5f5ec0c9c0a9daa1cf270e586a9c4f8a0cb4a61b7dd518688a",
    "k_forget": "8ddf9a2f2092b435aeae9617634c7d54b57f0cf1ce0d086dad934083e7b04e8f",
    "v_gain": "11773b2790b887ad77a19e13e6c6a67267f30f895ad7631cec5b2247df910c6f",
    "v_forget": "52db1394e3b05bc0dcb3130d6227c93a042f01d328aa1dc4030cc827c63e15c4",
}
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
NEW_FILES = [
    "ATTN_LOOP_CONTROLLER_F32.json",
    "check_attn_loop_controller_f32.py",
    "test_attn_loop_controller_f32.py",
    "ATTN_LOOP_CONTROLLER_F32.md",
    "M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "ATTN_LOOP_CONTROLLER_F32.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def write_contract(root, payload):
    checker.attn_write_json(root / checker.CONTRACT_REL, payload)


def tamper_contract(root, mutate):
    payload = checker.attn_load_json(root / checker.CONTRACT_REL)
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


class AttnGateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.attn_load_json(AUDIT_DIR / "ATTN_LOOP_CONTROLLER_F32.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.attn_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.attn_run_check(self.root)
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
        self.assertEqual(c["layer"], 6)
        self.assertEqual(c["scope"], checker.NOTE)
        self.assertEqual(c["note"], checker.NOTE)
        self.assertEqual(c["description"], checker.DESCRIPTION)
        self.assertEqual(c["doc_note"], checker.DOC_NOTE)
        self.assertEqual(c["cycle_audit_required"], checker.CYCLE_AUDIT_REQUIRED)
        self.assertEqual(c["summary_path"], "tools/audit/M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.attn_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "ATTN_LOOP_CONTROLLER_F32.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        for name in SLICE_NAMES:
            self.assertEqual(getattr(checker, name.upper() + "_RAW_SHA256"), EXPECTED_BLOB_SHA256[name])
            self.assertEqual(getattr(checker, name.upper() + "_F32_SHA256"), EXPECTED_F32_SHA256[name])
            self.assertEqual(self.contract["slice"][name]["slice_sha256"], EXPECTED_BLOB_SHA256[name])
            self.assertEqual(self.contract["reference"]["output_sha256"][name], EXPECTED_F32_SHA256[name])
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.TENSOR_MAPPING_SHA256, EXPECTED_MAPPING_SHA256)
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_LAZY_SHA256)
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        expected = {
            "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
            "embedded_slice_blobs", "slice_identity", "frozen_header_provenance",
            "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
            "constants_live_sha256", "lazy_live_sha256", "dependency_pins",
            "converter_needles", "mapped_names_live", "forced_quant_f32_live",
            "bf16_f32_roundtrip", "finite_values", "scope_flags", "summary_expectations",
            "no_network", "no_probe_read", "sentinel_write", "run_completed",
            "summary_shape", "committed_summary_authentic", "committed_summary_digest",
        }
        for name in SLICE_NAMES:
            expected |= {
                name + "_torch_f32_digest", name + "_python_f32_digest", name + "_bit_exact",
            }
        self.assertEqual(set(checker.CHECK_NAMES), expected)
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), 30)

    def test_embedded_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["slice"]
        raw = {name: base64.b64decode(entry["base64"], validate=True) for name, entry in section.items()}
        self.assertEqual(set(raw), set(SLICE_NAMES))
        for name, data in raw.items():
            self.assertEqual(len(data), 1024)
            self.assertEqual(checker.attn_sha256_bytes(data), section[name]["slice_sha256"])
            self.assertEqual(len(data), section[name]["slice_bytes"])
            f32 = checker.attn_python_bf16_to_f32(data)
            self.assertEqual(checker.attn_sha256_bytes(f32), EXPECTED_F32_SHA256[name])
            self.assertTrue(checker.attn_bf16_f32_roundtrip(data, f32))
        self.assertTrue(checker.attn_check_embedded_slice_blobs(self.contract))

    def test_slice_offsets_derived_from_header_base(self):
        header = self.contract["header"]
        section = self.contract["slice"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        for name in SLICE_NAMES:
            entry = section[name]
            start, stop = entry["data_offsets"]
            self.assertEqual(header["data_base"] + start, entry["absolute_start"])
            self.assertEqual(stop - start, 294912)
            self.assertEqual(entry["row_slice"], [0, 8, 1])
            self.assertEqual(entry["shape"], [2304, 64])
        for gain, forget in (
            ("attn_gain", "attn_forget"), ("k_gain", "k_forget"), ("v_gain", "v_forget"),
        ):
            self.assertEqual(section[gain]["data_offsets"][0], section[forget]["data_offsets"][1])
        self.assertTrue(checker.attn_check_slice_identity(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        text = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.CONTROLLER_NEEDLES), 3)
        for needle in checker.CONTROLLER_NEEDLES:
            self.assertIn(needle, text)
        self.assertIn("_ctrl_gain.weight", checker.CONTROLLER_NEEDLES[1])
        self.assertIn("_ctrl_forget.weight", checker.CONTROLLER_NEEDLES[1])
        self.assertTrue(checker.attn_check_live_hash(
            REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256,
        ))
        self.assertTrue(checker.attn_check_converter_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.attn_check_dependency_pins(self.contract))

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
        self.assertTrue(checker.attn_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])
        self.assertIn("M50 covered the FFN/mlp stream", self.contract["note"])

    def test_real_converter_apis_produce_frozen_names_and_f32(self):
        module = checker.attn_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH.INKLING2_LOOP, 24)
        for name in SLICE_NAMES:
            raw = self.contract["slice"][name]["source_tensor"]
            normalized, _ = cls.filter_tensors((raw, lambda: None))
            self.assertEqual(normalized, raw.replace("model.llm.", "model."))
            mapped = tensor_map.get_name(normalized) + ".weight"
            self.assertEqual(mapped, self.contract["slice"][name]["mapped_name"])
            forced = cls.tensor_force_quant(None, raw, mapped, None, 2)
            self.assertEqual(forced, gguf.GGMLQuantizationType.F32)

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.attn_run_check(self.root)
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
        for name in SLICE_NAMES:
            self.assertEqual(summary[name + "_f32_sha256"], EXPECTED_F32_SHA256[name])
        self.assertEqual(summary["differing_bytes"], {name: 0 for name in SLICE_NAMES})
        self.assertEqual(summary["summary_path"], "tools/audit/M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.attn_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("512 values per slice", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("internal regression invariant", info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.attn_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.attn_run_check(self.root)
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
        self.assertIn("counts: 44/44 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: attn_gain 0, attn_forget 0, k_gain 0, k_forget 0, v_gain 0, v_forget 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "ATTN_LOOP_CONTROLLER_F32.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 44, "passed": 44, "failed": 0})
        self.assertEqual(summary["differing_bytes"], {name: 0 for name in SLICE_NAMES})
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.attn_fail_closed_summary()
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
        self.assertEqual(sentinel["differing_bytes"], {name: 0 for name in SLICE_NAMES})

    def test_no_go_sentinel_is_written_before_checks(self):
        original = checker.attn_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "attn_write_json", tracking):
            summary = checker.attn_run_check(self.root)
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
        checker.attn_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        written = read_summary(self.root)
        self.assertNotEqual(written, stale)
        self.assertEqual(written, summary)
        self.assertIs(written["checks"]["frozen_contract"], False)
        self.assertIs(written["checks"]["committed_summary_authentic"], False)
        self.assertIs(written["checks"]["summary_shape"], True)
        self.assertGreaterEqual(written["check_counts"]["failed"], 3)

    def test_missing_canonical_summary_fails_closed(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("verdict: NO_GO", result.stdout)
        canonical.unlink()
        summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertNotEqual(summary["blocker"], "")
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written["verdict"], "NO_GO")

    def test_bootstrap_generates_canonical_bytes_from_out(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("counts: 44/44 passed, 0 failed", result.stdout)
        self.assertIn("bootstrap opt-in", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIn(checker.BOOTSTRAP_INFO, summary["info"])
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), EXPECTED_SUMMARY_SHA256)
        self.assertEqual(out.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes())
        self.assertFalse(canonical.exists())

    def test_tampered_blob_bytes_force_no_go(self):
        for name in SLICE_NAMES:
            with self.subTest(name=name):
                self.setUp()

                def mutate(c, key=name):
                    entry = c["slice"][key]
                    encoded = entry["base64"]
                    entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

                tamper_contract(self.root, mutate)
                self.assert_no_go("embedded_slice_blobs")

    def test_tampered_blob_digest_forces_no_go(self):
        for name in SLICE_NAMES:
            with self.subTest(name=name):
                self.setUp()
                tamper_contract(
                    self.root,
                    lambda c, k=name: c["slice"][k].__setitem__("slice_sha256", "0" * 64),
                )
                self.assert_no_go("embedded_slice_blobs", "frozen_contract")

    def test_tampered_f32_digest_forces_no_go(self):
        for name in SLICE_NAMES:
            with self.subTest(name=name):
                self.setUp()
                tamper_contract(
                    self.root,
                    lambda c, k=name: c["reference"]["output_sha256"].__setitem__(k, "0" * 64),
                )
                self.assert_no_go("frozen_contract", name + "_torch_f32_digest", name + "_python_f32_digest")

    def test_wrong_shape_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["k_gain"].__setitem__("shape", [2304, 65]),
        )
        self.assert_no_go("embedded_slice_blobs", "slice_identity", "frozen_contract")

    def test_wrong_tensor_offset_forces_no_go(self):
        start = self.contract["slice"]["v_forget"]["data_offsets"][0]
        tamper_contract(
            self.root,
            lambda c, s=start: c["slice"]["v_forget"].__setitem__("data_offsets", [s + 1, s + 294912]),
        )
        self.assert_no_go("slice_identity", "frozen_contract", "embedded_slice_blobs")

    def test_wrong_mapped_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["attn_gain"].__setitem__("mapped_name", "blk.6.loop_ffn_ctrl_down.weight"),
        )
        self.assert_no_go("mapped_names_live", "embedded_slice_blobs", "frozen_contract")

    def test_wrong_absolute_start_forces_no_go(self):
        start = self.contract["slice"]["k_gain"]["absolute_start"]
        tamper_contract(
            self.root,
            lambda c, s=start: c["slice"]["k_gain"].__setitem__("absolute_start", s + 1),
        )
        self.assert_no_go("slice_identity", "frozen_contract")

    def test_changed_layer_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("layer", 7))
        self.assert_no_go("slice_identity", "frozen_contract")

    def test_changed_source_tensor_forces_no_go(self):
        def mutate(c):
            c["slice"]["v_gain"]["source_tensor"] = "model.llm.layers.6.controllers.mlp.gain_weight"

        tamper_contract(self.root, mutate)
        self.assert_no_go("mapped_names_live", "frozen_contract", "embedded_slice_blobs")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONTROLLER_NEEDLES[1]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles")

    def test_drifted_converter_hash_pin_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["converter"].__setitem__("sha256", "1" * 64))
        self.assert_no_go("frozen_contract")

    def test_missing_converter_forces_no_go(self):
        (self.root / checker.CONVERTER_REL).unlink()
        self.assert_no_go("converter_live_sha256", "converter_needles", "run_completed")

    def test_drifted_gguf_pin_forces_no_go(self):
        for key in ("gguf_tensor_mapping", "gguf_constants", "gguf_lazy"):
            with self.subTest(key=key):
                self.setUp()
                tamper_contract(self.root, lambda c, k=key: c["dependencies"][k].__setitem__("sha256", "0" * 64))
                self.assert_no_go("dependency_pins", "frozen_contract")

    def test_tampered_gguf_dependency_forces_no_go(self):
        path = self.root / checker.CONSTANTS_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        self.assert_no_go("constants_live_sha256")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["attn_gain_bit_exact"] = False
        payload["check_counts"] = {"total": 44, "passed": 43, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.attn_json_bytes(payload))
        summary = checker.attn_run_check(self.root)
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
        summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bit_exact_failure_forces_no_go(self):
        with mock.patch.object(checker, "attn_python_bf16_to_f32", return_value=b"\x00" * 2048):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        for name in SLICE_NAMES:
            self.assertIs(summary["checks"][name + "_bit_exact"], False)
        self.assertIn("attn_gain_bit_exact", summary["blocker"])

    def test_roundtrip_failure_forces_no_go(self):
        with mock.patch.object(checker, "attn_bf16_f32_roundtrip", return_value=False):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["bf16_f32_roundtrip"], False)
        self.assertIn("bf16_f32_roundtrip", summary["blocker"])

    def test_finite_failure_forces_no_go(self):
        nan_bytes = b"".join([b"\x00\x00\xc0\x7f"] * 512)
        with mock.patch.object(checker, "attn_python_bf16_to_f32", return_value=nan_bytes):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["finite_values"], False)
        self.assertIn("finite_values", summary["blocker"])

    def test_finite_aggregation_requires_every_slice(self):
        facts = {"reference": {"output_sha256": {name: "0" * 64 for name in SLICE_NAMES}}}
        blobs = {name: b"\x00\x00" * 512 for name in SLICE_NAMES}
        computed_ok, _ = checker.attn_run_f32_checks(facts, blobs)
        self.assertIs(computed_ok["finite_values"], True)
        self.assertIs(computed_ok["bf16_f32_roundtrip"], True)
        blobs["v_forget"] = b"\x00\x00\xc0\x7f" * 256
        computed_bad, _ = checker.attn_run_f32_checks(facts, blobs)
        self.assertIs(computed_bad["finite_values"], False)

    def test_forced_quant_failure_forces_no_go(self):
        fake = {"mapped_names_live": True, "forced_quant_f32_live": False}
        with mock.patch.object(checker, "attn_run_real_code_checks", return_value=fake):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["forced_quant_f32_live"], False)
        self.assertIn("forced_quant_f32_live", summary["blocker"])

    def test_mapped_name_failure_forces_no_go(self):
        fake = {"mapped_names_live": False, "forced_quant_f32_live": True}
        with mock.patch.object(checker, "attn_run_real_code_checks", return_value=fake):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["mapped_names_live"], False)
        self.assertIn("mapped_names_live", summary["blocker"])

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.attn_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "attn_write_json", side_effect=OSError("write disabled")):
            summary = checker.attn_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_all_write_primitives_fail_warns_instead_of_claiming_cleanup(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.attn_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "attn_write_json", side_effect=OSError("write disabled")):
            with mock.patch.object(Path, "unlink", side_effect=OSError("unlink disabled")):
                with mock.patch.object(Path, "write_bytes", side_effect=OSError("write disabled")):
                    summary = checker.attn_run_check(self.root)
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        rc = checker.attn_main(["--root", str(self.root)])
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
                checker.attn_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker.os, "replace", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.attn_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "attn_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.attn_main([]), 1)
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
        self.assertTrue(checker.attn_check_no_network())
        self.assertTrue(checker.attn_check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIs(self.contract["reference"]["roundtrip_internal_regression"], True)
        self.assertIn("_m55_conv_", source)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
        summary = checker.attn_load_json(AUDIT_DIR / "M55_ATTN_LOOP_CONTROLLER_F32_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
