"""Behavior tests for the offline real-weight attention-residual query export gate."""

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
CHECKER = AUDIT_DIR / "check_attn_res_query.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_attn_res_query as checker

SLICE_NAMES = checker.SLICE_NAMES
EXPECTED_TOTAL_CHECKS = 40
EXPECTED_CHECKER_SHA256 = "1a2885c496c8901f6ff0a3a8b9b5f4add65cb976080eae50e40417a82a80f90d"
EXPECTED_CONTRACT_SHA256 = "100e4d4e5f25ad252e5b081120a322b3c8be7c307b161f504c0e6809ff0c0066"
EXPECTED_SUMMARY_SHA256 = "e82fc9728812a965ad318d7514c1470e7ca68453202496e9d69cc6e94c897f15"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_BLOB_SHA256 = {
    "attn22": "bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff",
    "attn6": "a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37",
    "mlp6": "98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4",
    "outq": "9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411",
}
EXPECTED_SHAPE = {
    "attn22": [3, 2304],
    "attn6": [2304],
    "mlp6": [2304],
    "outq": [2304],
}
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
NEW_FILES = [
    "ATTN_RES_QUERY.json",
    "check_attn_res_query.py",
    "test_attn_res_query.py",
    "ATTN_RES_QUERY.md",
    "M57_ATTN_RES_QUERY_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "ATTN_RES_QUERY.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def write_contract(root, payload):
    checker.arq_write_json(root / checker.CONTRACT_REL, payload)


def tamper_contract(root, mutate):
    payload = checker.arq_load_json(root / checker.CONTRACT_REL)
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


class AttnResQueryGateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.arq_load_json(AUDIT_DIR / "ATTN_RES_QUERY.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.arq_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.arq_run_check(self.root)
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
        self.assertEqual(len(c), 18)
        self.assertEqual(c["schema_version"], 1)
        self.assertEqual(c["frozen_on"], "2026-11-29")
        self.assertEqual(c["scope"], checker.NOTE)
        self.assertEqual(c["note"], checker.NOTE)
        self.assertEqual(c["description"], checker.DESCRIPTION)
        self.assertEqual(c["doc_note"], checker.DOC_NOTE)
        self.assertEqual(c["cycle_audit_required"], checker.CYCLE_AUDIT_REQUIRED)
        self.assertEqual(c["summary_path"], "tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.arq_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "ATTN_RES_QUERY.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        for name in SLICE_NAMES:
            self.assertEqual(getattr(checker, name.upper() + "_RAW_SHA256"), EXPECTED_BLOB_SHA256[name])
            self.assertEqual(self.contract["slice"][name]["slice_sha256"], EXPECTED_BLOB_SHA256[name])
            self.assertEqual(self.contract["slice"][name]["shape"], EXPECTED_SHAPE[name])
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
            "converter_needles", "filtered_names_live", "mapped_names_live",
            "force_quant_f32_live", "modify_tensors_passthrough_live",
            "struct_bit_exact", "finite_values", "scope_flags", "summary_expectations",
            "no_network", "no_probe_read", "sentinel_write", "run_completed",
            "summary_shape", "committed_summary_authentic", "committed_summary_digest",
        }
        for name in SLICE_NAMES:
            expected |= {
                name + "_torch_f32_digest", name + "_python_f32_digest", name + "_bit_exact",
            }
        self.assertEqual(set(checker.CHECK_NAMES), expected)
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), 28)

    def test_embedded_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["slice"]
        raw = {name: base64.b64decode(entry["base64"], validate=True) for name, entry in section.items()}
        self.assertEqual(set(raw), set(SLICE_NAMES))
        for name, data in raw.items():
            self.assertEqual(len(data), 1024)
            self.assertEqual(checker.arq_sha256_bytes(data), section[name]["slice_sha256"])
            self.assertEqual(len(data), section[name]["slice_bytes"])
            python_bytes = checker.arq_python_struct_roundtrip(data)
            torch_bytes = checker.arq_torch_f32_bytes(data)
            self.assertEqual(python_bytes, data)
            self.assertEqual(torch_bytes, data)
            self.assertEqual(checker.arq_count_differing_bytes(python_bytes, torch_bytes), 0)
        self.assertTrue(checker.arq_check_embedded_slice_blobs(self.contract))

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
            span = 1
            for dim in entry["shape"]:
                span *= dim
            self.assertEqual(stop - start, span * 4)
            self.assertEqual(entry["dtype"], "F32")
            self.assertEqual(entry["slice_bytes"], 1024)
        self.assertEqual(section["attn22"]["data_offsets"], [175104, 202752])
        self.assertEqual(section["attn22"]["absolute_start"], 323520)
        self.assertEqual(section["attn22"]["shape"], [3, 2304])
        starts = [section[name]["data_offsets"][0] for name in checker.SLICE_NAMES]
        self.assertEqual(starts, sorted(set(starts)))
        self.assertTrue(checker.arq_check_slice_identity(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        text = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.CONVERTER_NEEDLES), 4)
        for needle in checker.CONVERTER_NEEDLES:
            self.assertIn(needle, text)
        self.assertIn("+ 1", checker.CONVERTER_NEEDLES[1])
        self.assertIn("_res_query.weight", checker.CONVERTER_NEEDLES[2])
        self.assertTrue(checker.arq_check_live_hash(
            REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256,
        ))
        self.assertTrue(checker.arq_check_converter_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.arq_check_dependency_pins(self.contract))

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
        self.assertTrue(checker.arq_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])
        self.assertIn("attn_queries.i", self.contract["note"])
        self.assertIn("[3,2304]", self.contract["note"])

    def test_real_converter_apis_produce_frozen_names_and_passthrough(self):
        import torch
        module = checker.arq_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH.INKLING2_LOOP, 24)
        dummy, _, _ = checker.arq_make_minimal_instance(module)
        import tempfile as _tmp
        with _tmp.TemporaryDirectory() as d:
            blobs = checker.arq_decode_slices(self.contract)
            for name in SLICE_NAMES:
                entry = self.contract["slice"][name]
                raw = entry["source_tensor"]
                filtered, _ = cls.filter_tensors((raw, lambda: None))
                self.assertEqual(filtered, entry["filtered_tensor"])
                mapped = tensor_map.get_name(filtered) + ".weight"
                self.assertEqual(mapped, entry["mapped_name"])
                forced = dummy.tensor_force_quant(raw, mapped, None, 2)
                self.assertEqual(forced, gguf.GGMLQuantizationType.F32)
                self.assertEqual(int(forced), 0)
                shape = tuple(entry["shape"])
                full = torch.zeros(shape, dtype=torch.float32)
                values = torch.frombuffer(bytearray(blobs[name]), dtype=torch.float32).clone()
                full.view(-1)[:256].copy_(values)
                emitted = list(dummy.modify_tensors(full, filtered, None))
                self.assertEqual(len(emitted), 1)
                self.assertEqual(emitted[0][0], entry["mapped_name"])
                tensor = emitted[0][1]
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertEqual(tuple(tensor.shape), shape)
                out = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                self.assertEqual(out[:1024], blobs[name])

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.arq_run_check(self.root)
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
            self.assertEqual(summary[name + "_f32_sha256"], EXPECTED_BLOB_SHA256[name])
        self.assertEqual(summary["differing_bytes"], {name: 0 for name in SLICE_NAMES})
        self.assertEqual(summary["summary_path"], "tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.arq_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("256 values per slice", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertIn("bit-exact: torch F32 interpretation", info)
        self.assertIn("needles:", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.arq_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.arq_run_check(self.root)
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
        self.assertIn("counts: 40/40 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: attn22 0, attn6 0, mlp6 0, outq 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "ATTN_RES_QUERY.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 40, "passed": 40, "failed": 0})
        self.assertEqual(summary["differing_bytes"], {name: 0 for name in SLICE_NAMES})
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.arq_fail_closed_summary()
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
        original = checker.arq_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "arq_write_json", tracking):
            summary = checker.arq_run_check(self.root)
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
        checker.arq_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.arq_run_check(self.root)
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
        summary = checker.arq_run_check(self.root)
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
        self.assertIn("counts: 40/40 passed, 0 failed", result.stdout)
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
                self.assert_no_go("embedded_slice_blobs", "frozen_contract", name + "_torch_f32_digest")

    def test_wrong_mapped_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["attn22"].__setitem__("mapped_name", "blk.23.ffn_res_query.weight"),
        )
        self.assert_no_go("mapped_names_live", "embedded_slice_blobs", "frozen_contract", "slice_identity")

    def test_wrong_filtered_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["attn6"].__setitem__("filtered_tensor", "model.layers.6.attention_input.query"),
        )
        self.assert_no_go("filtered_names_live", "slice_identity", "frozen_contract", "embedded_slice_blobs")

    def test_wrong_shape_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["attn22"].__setitem__("shape", [3, 2305]),
        )
        self.assert_no_go("embedded_slice_blobs", "slice_identity", "frozen_contract")

    def test_wrong_tensor_offset_forces_no_go(self):
        start = self.contract["slice"]["outq"]["data_offsets"][0]
        tamper_contract(
            self.root,
            lambda c, s=start: c["slice"]["outq"].__setitem__("data_offsets", [s + 1, s + 9216]),
        )
        self.assert_no_go("slice_identity", "frozen_contract", "embedded_slice_blobs")

    def test_wrong_absolute_start_forces_no_go(self):
        start = self.contract["slice"]["attn6"]["absolute_start"]
        tamper_contract(
            self.root,
            lambda c, s=start: c["slice"]["attn6"].__setitem__("absolute_start", s + 1),
        )
        self.assert_no_go("slice_identity", "frozen_contract")

    def test_changed_source_tensor_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["outq"].__setitem__("source_tensor", "model.llm.attn_res.attn_queries.6"),
        )
        self.assert_no_go(
            "filtered_names_live", "mapped_names_live", "frozen_contract", "embedded_slice_blobs",
            "modify_tensors_passthrough_live", "slice_identity",
        )

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONVERTER_NEEDLES[2]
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
        payload["checks"]["attn22_bit_exact"] = False
        payload["check_counts"] = {"total": 40, "passed": 39, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.arq_json_bytes(payload))
        summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotIn("FABRICATED EVIDENCE", " ".join(written["info"]))
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)

    def test_summary_pin_drift_forces_no_go(self):
        with mock.patch.object(checker, "EXPECTED_SUMMARY_SHA256", "0" * 64):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIs(summary["checks"]["committed_summary_digest"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])

    def test_checker_hash_drift_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("checker_sha256", "0" * 64))
        self.assert_no_go("frozen_checker_sha256")

    def test_extra_top_level_key_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("extra_unknown_key", "hello"))
        self.assert_no_go("frozen_contract")

    def test_malformed_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).write_text("{not json\n", encoding="utf-8")
        summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bit_exact_failure_forces_no_go(self):
        with mock.patch.object(checker, "arq_torch_f32_bytes", return_value=b"\x00" * 1024):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        for name in SLICE_NAMES:
            self.assertIs(summary["checks"][name + "_bit_exact"], False)
        self.assertIn("attn22_bit_exact", summary["blocker"])

    def test_nan_bytes_force_no_go(self):
        nan_bytes = b"\x00\x00\xc0\x7f" * 256
        with mock.patch.object(checker, "arq_python_struct_roundtrip", return_value=nan_bytes):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["finite_values"], False)
        self.assertIs(summary["checks"]["struct_bit_exact"], False)
        self.assertIn("finite_values", summary["blocker"])

    def test_force_quant_failure_forces_no_go(self):
        fake = {
            "filtered_names_live": True, "mapped_names_live": True,
            "force_quant_f32_live": False, "modify_tensors_passthrough_live": True,
        }
        with mock.patch.object(checker, "arq_run_real_code_checks", return_value=fake):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["force_quant_f32_live"], False)
        self.assertIn("force_quant_f32_live", summary["blocker"])

    def test_passthrough_failure_forces_no_go(self):
        fake = {
            "filtered_names_live": True, "mapped_names_live": True,
            "force_quant_f32_live": True, "modify_tensors_passthrough_live": False,
        }
        with mock.patch.object(checker, "arq_run_real_code_checks", return_value=fake):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["modify_tensors_passthrough_live"], False)
        self.assertIn("modify_tensors_passthrough_live", summary["blocker"])

    def _assert_modify_byte_flip_detected(self, flat_index):
        import torch
        module = checker.arq_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        blobs = checker.arq_decode_slices(self.contract)
        real_factory = checker.arq_make_minimal_instance

        def factory(mod):
            dummy, gguf, cls = real_factory(mod)
            original = dummy.modify_tensors

            def flipping(data_torch, name, bid):
                for out_name, tensor in original(data_torch, name, bid):
                    changed = tensor.clone()
                    changed.view(torch.uint8)[flat_index] ^= 1
                    yield out_name, changed

            dummy.modify_tensors = flipping
            return dummy, gguf, cls

        with mock.patch.object(checker, "arq_make_minimal_instance", side_effect=factory):
            result = checker.arq_run_real_code_checks(self.contract, module, blobs, [])
        self.assertIs(result["modify_tensors_passthrough_live"], False)
        self.assertIs(result["filtered_names_live"], True)
        self.assertIs(result["mapped_names_live"], True)
        self.assertIs(result["force_quant_f32_live"], True)

    def test_modify_tensors_real_slice_byte_flip_is_detected(self):
        self._assert_modify_byte_flip_detected(0)

    def test_modify_tensors_tail_byte_flip_is_detected(self):
        self._assert_modify_byte_flip_detected(-1)

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.arq_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "arq_write_json", side_effect=OSError("write disabled")):
            summary = checker.arq_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_all_write_primitives_fail_warns_instead_of_claiming_cleanup(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.arq_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "arq_write_json", side_effect=OSError("write disabled")):
            with mock.patch.object(Path, "unlink", side_effect=OSError("unlink disabled")):
                with mock.patch.object(Path, "write_bytes", side_effect=OSError("write disabled")):
                    summary = checker.arq_run_check(self.root)
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        rc = checker.arq_main(["--root", str(self.root)])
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
                checker.arq_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker.os, "replace", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.arq_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "arq_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.arq_main([]), 1)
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
        self.assertTrue(checker.arq_check_no_network())
        self.assertTrue(checker.arq_check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIn("_m57_conv_", source)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
            self.assertNotIn(b"\r\n", raw)
            self.assertNotIn(b"\r", raw)
        summary = checker.arq_load_json(AUDIT_DIR / "M57_ATTN_RES_QUERY_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
