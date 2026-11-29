"""Behavior tests for the offline all-core-layer rank-64 loop controller gate."""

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
CHECKER = AUDIT_DIR / "check_loop_ctrl_all.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_loop_ctrl_all as checker

EXPECTED_TOTAL_CHECKS = 35
EXPECTED_SUMMARY_KEYS = 31
EXPECTED_CHECKER_SHA256 = "d4f094784c665ca322d5cbbb79e67b2a3a94a4e1dbf914ddffe98c35074a3f88"
EXPECTED_CONTRACT_SHA256 = "ceb0332ba66e58ce479211a0806d8ff9ae499390dc3bbaf2b655a62f1b815aca"
EXPECTED_SUMMARY_SHA256 = "02446f052f4b19d0c89182f86777c4c40fe8da041e8b2f8b810c96ee7586c1b0"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SLICES = 144
NEW_FILES = [
    "LOOP_CTRL_ALL.json",
    "check_loop_ctrl_all.py",
    "test_loop_ctrl_all.py",
    "LOOP_CTRL_ALL.md",
    "M62_LOOP_CTRL_ALL_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "LOOP_CTRL_ALL.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def tamper_contract(root, mutate):
    payload = checker.lcz_load_json(root / checker.CONTRACT_REL)
    mutate(payload)
    checker.lcz_write_json(root / checker.CONTRACT_REL, payload)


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
    "for _n in ('__main__', 'check_loop_ctrl_all'):\n"
    "    _m = sys.modules.get(_n)\n"
    "    if _m is not None and hasattr(_m, 'lcz_verdict_counts'):\n"
    "        _m.lcz_verdict_counts = lambda checks: ('PASS', '', "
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
        self.contract = checker.lcz_load_json(AUDIT_DIR / "LOOP_CTRL_ALL.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.lcz_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertNotEqual(summary["blocker"], "")
        for name in failed:
            self.assertIs(summary["checks"][name], False, name)
            self.assertIn(name, summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotEqual(written, stale)
        self.assertIsNone(written["speed_claim"])
        self.assertIs(written["real_controller_slice"], True)
        self.assertIs(written["full_checkpoint"], False)
        self.assertIs(written["no_engine_run"], True)
        self.assertIs(written["no_graph_execution"], True)
        self.assertIs(written["no_timing"], True)
        self.assertEqual(written["item_b"], "NO_GO_BLOCKED")
        self.assertEqual(written["layer_count"], 12)
        self.assertEqual(written["slice_count"], EXPECTED_SLICES)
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
        self.assertEqual(c["m50_relationship"], checker.M50_RELATIONSHIP)
        self.assertEqual(c["cycle_audit_required"], checker.CYCLE_AUDIT_REQUIRED)
        self.assertEqual(c["summary_path"], "tools/audit/M62_LOOP_CTRL_ALL_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertEqual(c["layer_start"], 6)
        self.assertEqual(c["layer_end"], 17)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.lcz_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "LOOP_CTRL_ALL.json").read_bytes()).hexdigest(),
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
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_MAPPING_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_LAZY_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)
        self.assertEqual(self.contract["header"]["sha256"], EXPECTED_HEADER_SHA256)

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), EXPECTED_SUMMARY_KEYS)
        self.assertEqual(
            set(checker.CHECK_NAMES),
            {
                "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
                "layer_coverage", "embedded_slice_blobs", "slice_identity",
                "frozen_header_provenance", "transitive_source_pins",
                "converter_live_sha256", "base_live_sha256",
                "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
                "dependency_pins", "converter_needles", "base_f32_needles",
                "mapped_names_live", "f32_requirement_live", "modify_tensors_live",
                "torch_f32_digests", "python_f32_digests", "bit_exact",
                "bf16_f32_roundtrip", "finite_values", "differing_bytes_zero",
                "scope_flags", "summary_expectations", "no_network", "no_probe_read",
                "sentinel_write", "run_completed", "summary_shape",
                "committed_summary_authentic", "committed_summary_digest",
                "verdict_integrity",
            },
        )

    def test_is_int_rejects_bool(self):
        self.assertTrue(checker.lcz_is_int(0))
        self.assertTrue(checker.lcz_is_int(144))
        self.assertFalse(checker.lcz_is_int(False))
        self.assertFalse(checker.lcz_is_int(True))

    def test_all_144_blobs_decode_to_frozen_lengths_and_digests(self):
        section = self.contract["layers"]
        self.assertEqual(set(section), set(checker.LAYER_KEYS))
        total = 0
        for layer in checker.LAYER_KEYS:
            self.assertEqual(set(section[layer]), set(checker.KINDS))
            for kind in checker.KINDS:
                entry = section[layer][kind]
                raw = base64.b64decode(entry["base64"], validate=True)
                self.assertEqual(len(raw), entry["slice_bytes"])
                self.assertEqual(checker.lcz_sha256_bytes(raw), entry["slice_sha256"])
                self.assertEqual(
                    checker.lcz_sha256_bytes(raw),
                    checker.EXPECTED_LAYERS[layer][kind]["slice_sha256"],
                )
                f32 = checker.lcz_python_bf16_to_f32(raw)
                self.assertEqual(checker.lcz_sha256_bytes(f32), entry["f32_sha256"])
                self.assertEqual(len(f32), entry["f32_bytes"])
                self.assertTrue(checker.lcz_bf16_f32_roundtrip(raw, f32))
                total += len(raw)
        self.assertEqual(total, 144 * 1024)
        self.assertTrue(checker.lcz_check_embedded_slice_blobs(self.contract))

    def test_layer6_digests_reproduce_m55_m56_and_m50(self):
        l6 = checker.EXPECTED_LAYERS["6"]
        expected = {
            "attn_gain": "28ba56eb49c4c97fbf0660fd83987af206f79aa6386ca34715aee10881b36dd9",
            "attn_forget": "342db9d223d41526872e67a675374b0a26582c2475fdc77d24c6c19bd5aadc74",
            "k_gain": "b0210751029db1921af52498e4ed4776487309765d56afed4b91289a0fc0040e",
            "k_forget": "3b973db23fc8f7de1178a20ddd1f5bfcdb08d7c9dc642dea60a0d3a66529db7b",
            "v_gain": "8fb2fb7e4e7b99f45898be7dc2439ae75bea51b05f54d1212a17ca8f565a4669",
            "v_forget": "365c827182221f1f1e515f002b8a9982def1ad36f66673705b9a95cce7a8a26e",
            "attn_down": "243811cd6ee85c9d6dd01b101db3bf22dee53e7c8992072616ef04a59b510199",
            "k_down": "f4fd81b6094f2a350644d307c2f2d20084f05acebf3ffa12aecb4744d340c223",
            "v_down": "0874f57e1921e174ce3e11e928c00134e71d6890df9054db2617f7fb8d79bd7f",
            "mlp_down": "9c45c4aa69170b63684236cd052dd954d934111f9dfb2d288b29102aa2610078",
            "mlp_gain": "e7f515df0b8bcc3127dc7cb95c9551afd96830e7d43ff1086de77f5d0b8d0db6",
            "mlp_forget": "41d291394f49afb48ffd2078648d65772aeaf81d858c14f35ebdc5c0862f92c8",
        }
        self.assertEqual(set(expected), set(checker.KINDS))
        for kind, digest in expected.items():
            self.assertEqual(l6[kind]["slice_sha256"], digest)

    def test_slice_offsets_derived_from_header_base_for_every_layer(self):
        header = self.contract["header"]
        section = self.contract["layers"]
        prov = self.contract["provenance"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        for layer in checker.LAYER_KEYS:
            for kind in checker.KINDS:
                entry = section[layer][kind]
                start, stop = entry["data_offsets"]
                self.assertEqual(header["data_base"] + start, entry["absolute_start"])
                self.assertGreater(stop, start)
                self.assertEqual(
                    prov["slice_ranges"][layer][kind],
                    "bytes=%d-%d" % (entry["absolute_start"], entry["absolute_start"] + 1023),
                )
        self.assertTrue(checker.lcz_check_slice_identity(self.contract))
        self.assertTrue(checker.lcz_check_layer_coverage(self.contract))

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        base = (REPO_ROOT / checker.BASE_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.CONVERTER_NEEDLES), 3)
        self.assertEqual(len(checker.F32_NEEDLES), 2)
        self.assertEqual(len(checker.ALL_NEEDLES), 5)
        for needle in checker.CONVERTER_NEEDLES:
            self.assertIn(needle, converter)
        for needle in checker.F32_NEEDLES:
            self.assertIn(needle, base)
        self.assertTrue(checker.lcz_check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.lcz_check_converter_needles(REPO_ROOT, self.contract))
        self.assertTrue(checker.lcz_check_base_f32_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256),
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_MAPPING_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_LAZY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.lcz_check_dependency_pins(self.contract))

    def test_transitive_source_pins_cover_all_python_sources(self):
        pins = self.contract["transitive_source_pins"]
        self.assertEqual(len(pins["files"]), 148)
        self.assertEqual(pins["file_count"], 148)
        self.assertEqual(pins["roots"], ["conversion", "gguf-py/gguf"])
        self.assertEqual(pins["files"], checker.EXPECTED_TRANSITIVE_SOURCES)
        self.assertTrue(checker.lcz_check_transitive_source_pins(REPO_ROOT, self.contract))
        ok, snapshot = checker.lcz_collect_source_snapshot(REPO_ROOT, self.contract)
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
        self.assertTrue(flags["real_controller_slice"] is True)
        self.assertFalse(flags["full_checkpoint"] is True)
        self.assertTrue(flags["no_engine_run"] is True)
        self.assertTrue(flags["no_graph_execution"] is True)
        self.assertTrue(flags["no_timing"] is True)
        self.assertIsNone(flags["speed_claim"])
        self.assertEqual(flags["item_b"], "NO_GO_BLOCKED")
        self.assertIs(flags["full_checkpoint_parity_claimed"], False)
        self.assertIs(flags["tensor_or_logits_parity_claimed"], False)
        self.assertIs(flags["speedup_claimed"], False)
        self.assertIs(flags["core_layers_6_through_17"], True)
        self.assertTrue(checker.lcz_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])

    def test_real_converter_apis_produce_frozen_names_and_f32_requirement(self):
        ok, snapshot = checker.lcz_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        module = checker.lcz_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL, snapshot)
        dummy, gguf, cls = checker.lcz_make_minimal_instance(module)
        self.assertIs(type(dummy), cls)
        self.assertEqual(dummy._fp8_e4m3_preserved, set())
        self.assertIs(dummy._fp8_as_q8, False)
        self.assertEqual(dummy._fp8_dequantized, set())
        self.assertIsInstance(dummy.tensor_map, gguf.TensorNameMap)
        for layer in checker.LAYER_KEYS:
            n = int(layer)
            for kind in checker.KINDS:
                expected = checker.EXPECTED_LAYERS[layer][kind]
                filtered, _ = cls.filter_tensors((expected["source_tensor"], lambda: None))
                self.assertEqual(filtered, expected["filtered_tensor"])
                self.assertEqual(dummy.tensor_map.get_name(filtered), expected["tensor_map_name"])
                self.assertEqual(dummy.map_tensor_name(filtered), expected["base_map_name"])
                quant = dummy.tensor_force_quant(
                    expected["source_tensor"], expected["mapped_name"], n, expected["n_dims"]
                )
                self.assertIs(quant, gguf.GGMLQuantizationType.F32)
                self.assertTrue(checker.lcz_strict_f32_quant(quant, gguf))

    def test_strict_f32_quant_rejects_bool_and_plain_int(self):
        ok, snapshot = checker.lcz_collect_source_snapshot(REPO_ROOT, self.contract)
        self.assertTrue(ok)
        module = checker.lcz_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL, snapshot)
        gguf = module.gguf
        f32 = gguf.GGMLQuantizationType.F32
        self.assertTrue(checker.lcz_strict_f32_quant(f32, gguf))
        for stand_in in (False, True, 0, int(f32)):
            self.assertFalse(checker.lcz_strict_f32_quant(stand_in, gguf))
        self.assertEqual(f32, 0)
        self.assertIsNot(f32, False)

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.lcz_run_check(self.root)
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
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["finite_values"], 144 * 512)
        self.assertEqual(summary["layer_count"], 12)
        self.assertEqual(summary["slice_count"], EXPECTED_SLICES)
        self.assertEqual(summary["layers_checked"], "6..17")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.lcz_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("144 slices", info)
        self.assertIn("73728 values", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("internal regression invariant", info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.lcz_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.lcz_run_check(self.root)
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
        self.assertIn("PASS 35/35", result.stdout)
        self.assertIn("counts: 35/35 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes: 0", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "LOOP_CTRL_ALL.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 35, "passed": 35, "failed": 0})
        self.assertEqual(summary["differing_bytes"], 0)
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)

    def test_real_tree_run_restores_canonical_summary_bytes(self):
        canonical = REPO_ROOT / checker.SUMMARY_REL
        original = canonical.read_bytes()
        try:
            summary = checker.lcz_run_check(REPO_ROOT)
            self.assertEqual(summary["verdict"], "PASS")
            self.assertEqual(summary["blocker"], "")
            self.assertEqual(canonical.read_bytes(), original)
        finally:
            canonical.write_bytes(original)

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.lcz_fail_closed_summary()
        self.assertEqual(sentinel["verdict"], "NO_GO")
        self.assertIs(sentinel["sentinel"], True)
        self.assertEqual(set(sentinel["checks"]), set(checker.CHECK_NAMES))
        self.assertFalse(any(sentinel["checks"].values()))
        self.assertEqual(
            sentinel["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": 0, "failed": EXPECTED_TOTAL_CHECKS},
        )
        self.assertIsNone(sentinel["speed_claim"])
        self.assertIs(sentinel["real_controller_slice"], True)
        self.assertIs(sentinel["no_graph_execution"], True)

    def test_no_go_sentinel_is_written_before_checks(self):
        original = checker.lcz_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "lcz_write_json", tracking):
            summary = checker.lcz_run_check(self.root)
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
        checker.lcz_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.lcz_run_check(self.root)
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
        summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertNotEqual(summary["blocker"], "")
        self.assertIn("committed_summary_authentic", summary["blocker"])
        self.assertEqual(read_summary(self.root)["verdict"], "NO_GO")

    def test_noncanonical_bootstrap_is_labeled_uncommitted(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        out = Path(self._tmp.name) / "bootstrap" / "summary.json"
        result = run_cli(self.root, out=out, bootstrap=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS 35/35", result.stdout)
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
        self.assertIn("PASS 35/35", result.stdout)
        self.assertNotIn("BOOTSTRAP PASS (uncommitted):", result.stdout)
        summary = json.loads(canonical.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(
            canonical.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes()
        )
        self.assertEqual(hashlib.sha256(canonical.read_bytes()).hexdigest(), EXPECTED_SUMMARY_SHA256)

    def test_tampered_weight_blob_bytes_force_no_go(self):
        def mutate(c):
            entry = c["layers"]["6"]["attn_gain"]
            encoded = entry["base64"]
            entry["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

        tamper_contract(self.root, mutate)
        self.assert_no_go(
            "embedded_slice_blobs", "torch_f32_digests", "python_f32_digests",
        )

    def test_tampered_down_blob_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["17"]["mlp_down"].__setitem__("slice_sha256", "0" * 64),
        )
        self.assert_no_go("embedded_slice_blobs", "frozen_contract")

    def test_wrong_mapped_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["6"]["attn_gain"].__setitem__(
                "mapped_name", "blk.6.loop_q_ctrl_gain.bias"
            ),
        )
        self.assert_no_go(
            "modify_tensors_live", "embedded_slice_blobs", "frozen_contract", "slice_identity",
        )

    def test_wrong_source_tensor_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["17"]["mlp_gain"].__setitem__(
                "source_tensor", "model.llm.layers.17.controllers.mlp.forget_weight"
            ),
        )
        self.assert_no_go(
            "mapped_names_live", "embedded_slice_blobs", "frozen_contract", "slice_identity",
        )

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONVERTER_NEEDLES[1]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles", "transitive_source_pins")

    def test_missing_base_f32_needle_forces_no_go(self):
        path = self.root / checker.BASE_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.F32_NEEDLES[1]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("base_live_sha256", "base_f32_needles", "transitive_source_pins")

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
        path = self.root / "conversion" / "m62_unpinned.py"
        path.write_text("VALUE = 1\n", encoding="utf-8")
        self.assert_no_go("transitive_source_pins")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["bit_exact"] = False
        payload["check_counts"] = {"total": 35, "passed": 34, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.lcz_json_bytes(payload))
        summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIn("committed_summary_authentic", summary["blocker"])
        written = read_summary(self.root)
        self.assertEqual(written, summary)
        self.assertNotIn("FABRICATED EVIDENCE", " ".join(written["info"]))
        self.assertEqual(run_cli(self.root).returncode, 1)

    def test_checker_hash_drift_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("checker_sha256", "0" * 64))
        self.assert_no_go("frozen_checker_sha256")

    def test_extra_top_level_key_forces_no_go(self):
        tamper_contract(self.root, lambda c: c.__setitem__("extra_unknown_key", "hello"))
        self.assert_no_go("frozen_contract")

    def test_malformed_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).write_text("{not json\n", encoding="utf-8")
        summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bit_exact_failure_forces_no_go(self):
        with mock.patch.object(checker, "lcz_python_bf16_to_f32", return_value=b"\x00" * 2048):
            summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["bit_exact"], False)
        self.assertIs(summary["checks"]["python_f32_digests"], False)
        self.assertIn("bit_exact", summary["blocker"])

    def test_bool_as_f32_subcheck_failure_forces_no_go(self):
        fake = {
            "mapped_names_live": True, "f32_requirement_live": False,
            "modify_tensors_live": True,
        }
        with mock.patch.object(checker, "lcz_run_real_code_checks", return_value=fake):
            summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["f32_requirement_live"], False)
        self.assertIn("f32_requirement_live", summary["blocker"])

    def test_mapped_name_failure_forces_no_go(self):
        fake = {
            "mapped_names_live": False, "f32_requirement_live": True,
            "modify_tensors_live": True,
        }
        with mock.patch.object(checker, "lcz_run_real_code_checks", return_value=fake):
            summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["mapped_names_live"], False)

    def test_modify_tensors_failure_forces_no_go(self):
        fake = {
            "mapped_names_live": True, "f32_requirement_live": True,
            "modify_tensors_live": False,
        }
        with mock.patch.object(checker, "lcz_run_real_code_checks", return_value=fake):
            summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["modify_tensors_live"], False)

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.lcz_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "lcz_write_json", side_effect=OSError("write disabled")):
            summary = checker.lcz_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_final_write_failure_removes_target_and_raises(self):
        target = self.root / checker.SUMMARY_REL
        real_write = checker.lcz_write_json
        calls = []

        def write_twice(path, payload):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("final write failed")
            return real_write(path, payload)

        with mock.patch.object(checker, "lcz_write_json", write_twice):
            with self.assertRaisesRegex(OSError, "final write failed"):
                checker.lcz_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M62_LOOP_CTRL_ALL_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "_TRUSTED_OS_REPLACE", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.lcz_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "lcz_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.lcz_main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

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
        self.assertTrue(checker.lcz_check_no_network())
        self.assertTrue(checker.lcz_check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIs(self.contract["reference"]["roundtrip_internal_regression"], True)

    def test_forged_pyc_technique_is_non_vacuous(self):
        victim = Path(self._tmp.name) / "victim.py"
        victim.write_text("VALUE = 0\n", encoding="utf-8")
        payload = "M62_FORGED_PYC_RAN = True\n"
        cache = plant_forged_pyc(victim, payload)
        self.assertTrue(cache.is_file())
        header = importlib.util.MAGIC_NUMBER + struct.pack(
            "<III", 0, int(victim.stat().st_mtime), victim.stat().st_size & 0xFFFFFFFF
        )
        self.assertEqual(cache.read_bytes()[:len(header)], header)
        spec = importlib.util.spec_from_file_location("m62_victim", victim)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(getattr(module, "M62_FORGED_PYC_RAN", False), True)

    def test_forged_converter_pyc_cannot_force_pass(self):
        tamper_contract(
            self.root,
            lambda c: c["layers"]["6"]["attn_gain"].__setitem__("slice_sha256", "0" * 64),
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
            lambda c: c["layers"]["17"]["mlp_down"].__setitem__("slice_sha256", "0" * 64),
        )
        cache = plant_forged_pyc(self.root / checker.LAZY_REL)
        self.assertTrue(cache.is_file())
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertIn("embedded_slice_blobs", result.stdout)

    def test_snapshot_loader_ignores_post_pinning_disk_mutation(self):
        ok, snapshot = checker.lcz_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        converter = self.root / checker.CONVERTER_REL
        converter.write_text(converter.read_text(encoding="utf-8") + "\n# TOCTOU\n", encoding="utf-8")
        self.assertNotIn(b"TOCTOU", snapshot[str(converter.resolve())])
        module = checker.lcz_load_converter_module(self.root, converter, snapshot)
        self.assertIsNotNone(module.Inkling2LoopModel)
        self.assertFalse(hasattr(module, "TOCTOU"))

    def test_snapshot_finder_refuses_unpinned_module(self):
        ok, snapshot = checker.lcz_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        finder, _, _ = checker.lcz_install_snapshot_loader(
            self.root, snapshot, self.root / checker.CONVERTER_REL
        )
        try:
            with self.assertRaisesRegex(ImportError, "unpinned module"):
                finder.find_spec("m62_not_pinned", None, None)
        finally:
            checker.lcz_remove_snapshot_loader(finder)

    def test_new_audit_files_are_ascii_only_without_tabs_or_crlf(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw, name)
            self.assertNotIn(b"\r", raw, name)
        summary = checker.lcz_load_json(AUDIT_DIR / "M62_LOOP_CTRL_ALL_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
