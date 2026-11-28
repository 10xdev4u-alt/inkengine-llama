"""Behavior tests for the offline real-weight cross-pass message query export gate."""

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
CHECKER = AUDIT_DIR / "check_cross_pass_query.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_cross_pass_query as checker

EXPECTED_TOTAL_CHECKS = 35
EXPECTED_SUMMARY_KEYS = 32
EXPECTED_CHECKER_SHA256 = "e35d9bb41c9f5ee502f74f780b784a7ac2b5f35c01f1d6ecfa80ee86670a85d9"
EXPECTED_CONTRACT_SHA256 = "4ac00e5243da7a29660b0e77cbbfa3fe3f19b91f562065db760cb7372966d41b"
EXPECTED_SUMMARY_SHA256 = "1be2c2a5615d5f7f0e13a948628b13cf1da5187f07ca9946244fe0c397a8c0e8"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_Q_BLOB_SHA256 = "da3070b3c2795d39aaa57ae07f6b306663b3696c3176ce8729c6d334c90f41e8"
EXPECTED_KV_BLOB_SHA256 = "64d72809775a32e8daa72a4f8aa2a4ad4d1dcfb2cea07c998ad359f01462213b"
EXPECTED_STACK_SHA256 = "8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
NEW_FILES = [
    "CROSS_PASS_QUERY.json",
    "check_cross_pass_query.py",
    "test_cross_pass_query.py",
    "CROSS_PASS_QUERY.md",
    "M54_CROSS_PASS_QUERY_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "CROSS_PASS_QUERY.json", root / checker.CONTRACT_REL)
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


def fake_live_result(**overrides):
    result = {name: True for name in checker.LIVE_CHECK_NAMES}
    result.update(overrides)
    return result


class GateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.load_json(AUDIT_DIR / "CROSS_PASS_QUERY.json")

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
        self.assertEqual(c["summary_path"], "tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "CROSS_PASS_QUERY.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        self.assertEqual(checker.Q_RAW_SHA256, EXPECTED_Q_BLOB_SHA256)
        self.assertEqual(checker.KV_RAW_SHA256, EXPECTED_KV_BLOB_SHA256)
        self.assertEqual(checker.STACK_SHA256, EXPECTED_STACK_SHA256)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.TENSOR_MAPPING_SHA256, EXPECTED_MAPPING_SHA256)
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_LAZY_SHA256)
        for name, digest in (("q", EXPECTED_Q_BLOB_SHA256), ("kv", EXPECTED_KV_BLOB_SHA256)):
            self.assertEqual(self.contract["slice"][name]["slice_sha256"], digest)
        self.assertEqual(self.contract["reference"]["output_sha256"], EXPECTED_STACK_SHA256)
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
                "converter_needles", "loop_config_live", "query_kinds_live",
                "filter_names_live", "format_and_quant_live",
                "emitted_names_shapes_live", "shape_validator_rejects_mismatch_live",
                "block6_numpy_stack_digest", "block6_torch_stack_digest",
                "stack_cross_reference_bit_exact", "block6_live_export_bit_exact",
                "block6_live_export_digest", "block6_finite_values",
                "zero_padding_is_zero", "scope_flags", "summary_expectations",
                "no_network", "no_probe_read", "sentinel_write", "run_completed",
                "summary_shape", "committed_summary_authentic", "committed_summary_digest",
            },
        )

    def test_embedded_blobs_decode_to_frozen_lengths_digests_and_stack(self):
        section = self.contract["slice"]
        raw = {name: base64.b64decode(entry["base64"], validate=True) for name, entry in section.items()}
        for name, data in raw.items():
            self.assertEqual(len(data), 18432)
            self.assertEqual(checker.sha256_bytes(data), section[name]["slice_sha256"])
            self.assertEqual(len(data), section[name]["slice_bytes"])
        np_out = checker.numpy_stack_from_blobs(raw["q"], raw["kv"])
        torch_out = checker.torch_stack_from_blobs(raw["q"], raw["kv"])
        self.assertEqual(np_out.shape, (4, 2304))
        self.assertEqual(np_out.dtype, np.dtype("<f4"))
        self.assertEqual(torch_out.shape, (4, 2304))
        self.assertEqual(checker.sha256_bytes(np_out.tobytes()), EXPECTED_STACK_SHA256)
        self.assertEqual(checker.sha256_bytes(torch_out.numpy().tobytes()), EXPECTED_STACK_SHA256)
        self.assertEqual(np_out.tobytes(), torch_out.numpy().tobytes())
        self.assertTrue(checker.check_embedded_slice_blobs(self.contract))

    def test_slice_offsets_derived_from_header_base(self):
        header = self.contract["header"]
        section = self.contract["slice"]
        prov = self.contract["provenance"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(prov["n_tensors"], 1244)
        self.assertEqual(prov["json_key_count"], 1245)
        self.assertIn("1245 keys", prov["note"])
        self.assertIn("__metadata__", prov["note"])
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        self.assertEqual(section["q"]["data_offsets"], [770208, 991392])
        self.assertEqual(section["kv"]["data_offsets"], [549024, 770208])
        for name in ("q", "kv"):
            entry = section[name]
            start, stop = entry["data_offsets"]
            self.assertEqual(header["data_base"] + start, entry["absolute_start"])
            self.assertEqual(stop - start, 24 * 2304 * 4)
            self.assertEqual(
                prov["slice_ranges"][name],
                "bytes=%d-%d" % (entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1),
            )
        self.assertEqual(section["q"]["absolute_start"], 918624)
        self.assertEqual(section["kv"]["absolute_start"], 697440)
        self.assertEqual(section["q"]["row_slice"], [0, 2, 1])
        self.assertEqual(section["q"]["zero_padded_rows"], "2:24")
        self.assertEqual(self.contract["export"]["first_name"], "blk.6.loop_msg_query.weight")
        self.assertEqual(self.contract["export"]["last_name"], "blk.17.loop_msg_query.weight")
        self.assertEqual(self.contract["export"]["block_count"], 12)
        self.assertTrue(checker.check_slice_identity(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.CONVERTER_NEEDLES), 7)
        self.assertEqual(len(checker.ALL_NEEDLES), 7)
        for needle in checker.ALL_NEEDLES:
            self.assertIn(needle, converter)
        self.assertIn("cross_pass_queries", checker.ALL_NEEDLES[1])
        self.assertIn("cross_pass_kv_queries", checker.ALL_NEEDLES[2])
        self.assertTrue(checker.check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.check_converter_needles(REPO_ROOT, self.contract))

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

    def test_real_converter_apis_produce_frozen_names_and_query(self):
        module = checker.load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        dummy, gguf, cls = checker.make_minimal_instance(module)
        self.assertIs(type(dummy), cls)
        self.assertEqual(dummy._fp8_e4m3_preserved, set())
        self.assertIs(dummy._fp8_as_q8, False)
        self.assertEqual(dummy._fp8_dequantized, set())
        self.assertEqual(dummy._packed_experts, {})
        self.assertEqual(dummy._queries, {})
        self.assertEqual(dummy.loop, checker.EXPECTED_LOOP)
        self.assertIsInstance(dummy.tensor_map, gguf.TensorNameMap)
        fq, _ = cls.filter_tensors((checker.EXPECTED_SLICES["q"]["source_tensor"], lambda: None))
        fkv, _ = cls.filter_tensors((checker.EXPECTED_SLICES["kv"]["source_tensor"], lambda: None))
        self.assertEqual(fq, checker.EXPECTED_SLICES["q"]["filtered_tensor"])
        self.assertEqual(fkv, checker.EXPECTED_SLICES["kv"]["filtered_tensor"])
        self.assertEqual(cls._query_kinds, self.contract["query_kinds"])
        self.assertEqual(cls._query_kinds[fq], "q")
        self.assertEqual(cls._query_kinds[fkv], "kv")
        qname = dummy.format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, 6, ".weight")
        self.assertEqual(qname, "blk.6.loop_msg_query.weight")
        quant = dummy.tensor_force_quant(fq, qname, 6, 2)
        self.assertEqual(quant, gguf.GGMLQuantizationType.F32)
        self.assertEqual(int(quant), 0)
        q_full = checker.build_full_tensor(b"\x00" * checker.SLICE_BYTES)
        kv_full = checker.build_full_tensor(b"\x00" * checker.SLICE_BYTES)
        self.assertEqual(tuple(q_full.shape), (24, 2304))
        self.assertEqual(list(dummy.modify_tensors(q_full, fq, None)), [])
        emitted = list(dummy.modify_tensors(kv_full, fkv, None))
        self.assertEqual(len(emitted), 12)
        self.assertEqual(emitted[0][0], "blk.6.loop_msg_query.weight")
        self.assertEqual(emitted[-1][0], "blk.17.loop_msg_query.weight")
        for name, tensor in emitted:
            self.assertEqual(tuple(tensor.shape), (4, 2304))
            self.assertEqual(tensor.dtype, checker.torch.float32)
            self.assertIs(tensor.dtype.is_floating_point, True)
        bad, _, _ = checker.make_minimal_instance(module)
        list(bad.modify_tensors(q_full[:22], fq, None))
        with self.assertRaises(ValueError):
            list(bad.modify_tensors(kv_full[:22], fkv, None))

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
        self.assertEqual(summary["q_slice_sha256"], EXPECTED_Q_BLOB_SHA256)
        self.assertEqual(summary["kv_slice_sha256"], EXPECTED_KV_BLOB_SHA256)
        self.assertEqual(summary["block6_export_sha256"], EXPECTED_STACK_SHA256)
        self.assertEqual(summary["block6_numpy_stack_sha256"], EXPECTED_STACK_SHA256)
        self.assertEqual(summary["block6_torch_stack_sha256"], EXPECTED_STACK_SHA256)
        self.assertEqual(summary["block6_finite_values"], 9216)
        self.assertEqual(summary["emitted_tensor_count"], 12)
        self.assertEqual(summary["zero_padding_rows"], "2:24")
        self.assertEqual(summary["differing_bytes"], {
            "block6_live_vs_numpy": 0, "block6_live_vs_torch": 0, "numpy_vs_torch": 0,
        })
        self.assertEqual(summary["summary_path"], "tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("36864 bytes sha256", info)
        self.assertIn("1244 tensors (1245 JSON keys including __metadata__)", info)
        self.assertIn("9216/9216 F32 values finite", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("padding honesty", info)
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
        self.assertIn("counts: 35/35 passed, 0 failed", result.stdout)
        self.assertIn("emitted_tensors: 12", result.stdout)
        self.assertIn("differing_bytes: block6_live_vs_numpy 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "CROSS_PASS_QUERY.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 35, "passed": 35, "failed": 0})
        self.assertEqual(summary["differing_bytes"], {
            "block6_live_vs_numpy": 0, "block6_live_vs_torch": 0, "numpy_vs_torch": 0,
        })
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
        self.assertIn("counts: 35/35 passed, 0 failed", result.stdout)
        self.assertIn("bootstrap opt-in", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertIn(checker.BOOTSTRAP_INFO, summary["info"])
        self.assertTrue(any(
            line.startswith("BOOTSTRAP PASS (uncommitted):") for line in summary["info"]
        ))
        self.assertIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        self.assertFalse(canonical.exists())

    def test_canonical_bootstrap_regenerates_committed_bytes(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("counts: 35/35 passed, 0 failed", result.stdout)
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

    def test_tampered_q_blob_bytes_force_no_go(self):
        def mutate(c):
            entry = c["slice"]["q"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go("embedded_slice_blobs", "block6_numpy_stack_digest",
                          "block6_torch_stack_digest", "block6_live_export_digest")

    def test_tampered_kv_blob_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["kv"].__setitem__("slice_sha256", "0" * 64),
        )
        self.assert_no_go("embedded_slice_blobs", "frozen_contract")

    def test_wrong_export_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["export"].__setitem__("first_name", "blk.6.loop_msg_query.bias"),
        )
        self.assert_no_go("emitted_names_shapes_live", "frozen_contract",
                          "slice_identity")

    def test_wrong_source_tensor_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["kv"].__setitem__(
                "source_tensor", "model.llm.middle_cycle_cross_pass_queries"
            ),
        )
        self.assert_no_go("filter_names_live", "embedded_slice_blobs",
                          "frozen_contract", "slice_identity")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONVERTER_NEEDLES[4]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles")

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
        payload["checks"]["block6_live_export_bit_exact"] = False
        payload["check_counts"] = {"total": 35, "passed": 34, "failed": 1}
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

    def test_wrong_summary_verdict_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["verdict"] = "NO_GO"
        path.write_bytes(checker.json_bytes(payload))
        self.assert_no_go("committed_summary_authentic")

    def test_summary_speed_claim_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["speed_claim"] = "1.5x"
        path.write_bytes(checker.json_bytes(payload))
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIsNone(read_summary(self.root)["speed_claim"])

    def test_summary_blocker_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["blocker"] = "fabricated"
        path.write_bytes(checker.json_bytes(payload))
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertEqual(read_summary(self.root)["blocker"], summary["blocker"])

    def test_missing_summary_key_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("check_counts")
        path.write_bytes(checker.json_bytes(payload))
        self.assert_no_go("committed_summary_authentic")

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

    def test_numpy_stack_failure_forces_no_go(self):
        zeros = np.zeros((4, 2304), dtype="<f4")
        with mock.patch.object(checker, "numpy_stack_from_blobs", return_value=zeros):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["block6_numpy_stack_digest"], False)
        self.assertIs(summary["checks"]["stack_cross_reference_bit_exact"], False)
        self.assertIn("block6_numpy_stack_digest", summary["blocker"])

    def test_torch_stack_failure_forces_no_go(self):
        zeros = np.zeros((4, 2304), dtype="<f4")
        with mock.patch.object(checker, "torch_stack_from_blobs", return_value=zeros):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["block6_torch_stack_digest"], False)
        self.assertIn("block6_torch_stack_digest", summary["blocker"])

    def test_live_export_failure_forces_no_go(self):
        zeros = checker.torch.zeros((24, 2304), dtype=checker.torch.float32)
        with mock.patch.object(checker, "build_full_tensor", return_value=zeros):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["block6_live_export_bit_exact"], False)
        self.assertIs(summary["checks"]["block6_live_export_digest"], False)
        self.assertIs(summary["checks"]["zero_padding_is_zero"], False)
        self.assertIn("block6_live_export_bit_exact", summary["blocker"])

    def test_live_code_failure_forces_no_go(self):
        fake = (fake_live_result(query_kinds_live=False), {
            "block6_live_vs_numpy": 0, "block6_live_vs_torch": 0, "numpy_vs_torch": 0,
        }, 9216, {"numpy": EXPECTED_STACK_SHA256, "torch": EXPECTED_STACK_SHA256,
                  "live": EXPECTED_STACK_SHA256}, 12)
        with mock.patch.object(checker, "run_real_code_checks", return_value=fake):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["query_kinds_live"], False)
        self.assertIn("query_kinds_live", summary["blocker"])

    def test_shape_validator_failure_forces_no_go(self):
        fake = (fake_live_result(shape_validator_rejects_mismatch_live=False), {
            "block6_live_vs_numpy": 0, "block6_live_vs_torch": 0, "numpy_vs_torch": 0,
        }, 9216, {"numpy": EXPECTED_STACK_SHA256, "torch": EXPECTED_STACK_SHA256,
                  "live": EXPECTED_STACK_SHA256}, 12)
        with mock.patch.object(checker, "run_real_code_checks", return_value=fake):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["shape_validator_rejects_mismatch_live"], False)
        self.assertIn("shape_validator_rejects_mismatch_live", summary["blocker"])

    def test_bootstrap_cannot_bypass_committed_digest(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["verdict"] = "PASS"
        payload["info"].append("BYPASS ATTEMPT")
        path.write_bytes(checker.json_bytes(payload))
        result = run_cli(self.root, bootstrap=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("verdict: NO_GO", result.stdout)
        written = read_summary(self.root)
        self.assertEqual(written["verdict"], "NO_GO")
        self.assertNotIn("BYPASS ATTEMPT", " ".join(written["info"]))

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
        target = self.root / "tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json"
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
        self.assertIs(self.contract["reference"]["numpy_and_torch_agree"], True)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
        summary = checker.load_json(AUDIT_DIR / "M54_CROSS_PASS_QUERY_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
