"""Behavior tests for the offline all-core-layer F32-forced attention helper gate."""

from __future__ import annotations

import ast
import builtins
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import marshal
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_conv_clip_all.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_conv_clip_all as checker

SLICE_KEYS = checker.SLICE_KEYS
NORMAL_KEYS = [key for key in SLICE_KEYS if not key.startswith(("L11_", "L17_"))]
BOUNDARY_KEYS = [key for key in SLICE_KEYS if key.startswith(("L11_", "L17_"))]
EXPECTED_TOTAL_CHECKS = 297
EXPECTED_CHECKER_SHA256 = "aed30b1aa5cab1effbb8053856ecf73db059f307d4f62de2bc16256bc2d1c303"
EXPECTED_CONTRACT_SHA256 = "831f87cda7641021b274dbda30721f1c98ec134b2e71066a39d355376f0f9d09"
EXPECTED_SUMMARY_SHA256 = "ce7a454545d05615ac9dbe5a016e3f4dadc22ef132a336c1ded8b80f768b139f"
EXPECTED_HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
M60_LAYER6_DIGESTS = {
    "k_sconv": "dc968c796a580ea4ef3220505558b685818968ccebb1e93b42b9a5724dc7067f",
    "q_clip": "89876a5131d2b15674c1413dfdaac7b1a4d78eb9de9b88646812a9a9c74e9f54",
    "rel_clip": "40eb8018890bf65dd5ee210ae129cda9682e92da6f09c5b8ff1814501fbe28db",
    "rel_bias": "0f960b12df995f228c927fc97d29c067cfee55035e3d86dd61eb28e47b65d4fc",
    "v_sconv": "f0c030b5b744cafacc5d8dd83e73f5d735fb868e0b4aae6042721f8c49ed499b",
    "attn_sconv": "adfe9a5887b5125f77360863c553a0721d18e6aa46166a3d0d7e62bede34cd14",
    "mlp_sconv": "04a5edd6833f6d63b30fbb5864c183db5ebbcc28b07fa1e1b71158e902e61197",
}
M57_RESIDUAL_QUERY_DIGESTS = {
    "attn22": "bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff",
    "attn6": "a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37",
    "mlp6": "98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4",
    "outq": "9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411",
}
EXPECTED_DEPENDENCY_SHA256S = {
    "converter": "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7",
    "base": "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef",
    "tensor_mapping": "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463",
    "constants": "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b",
    "lazy": "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1",
    "gguf_writer": "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0",
}
NEW_FILES = [
    "CONV_CLIP_ALL.json",
    "check_conv_clip_all.py",
    "test_conv_clip_all.py",
    "CONV_CLIP_ALL.md",
    "M66_CONV_CLIP_ALL_SUMMARY.json",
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
    shutil.copy(AUDIT_DIR / "CONV_CLIP_ALL.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    return root


def write_contract(root, payload):
    checker.cca_write_json(root / checker.CONTRACT_REL, payload)


def tamper_contract(root, mutate):
    payload = checker.cca_load_json(root / checker.CONTRACT_REL)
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


class ConvClipAllGateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = make_fixture_tree(self._tmp.name)
        self.contract = checker.cca_load_json(AUDIT_DIR / "CONV_CLIP_ALL.json")

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_go(self, *failed):
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        summary = checker.cca_run_check(self.root)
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
        self.assertEqual(len(c), 20)
        self.assertEqual(c["schema_version"], 1)
        self.assertEqual(c["frozen_on"], "2026-11-29")
        self.assertEqual(c["scope"], checker.NOTE)
        self.assertEqual(c["note"], checker.NOTE)
        self.assertEqual(c["description"], checker.DESCRIPTION)
        self.assertEqual(c["doc_note"], checker.DOC_NOTE)
        self.assertEqual(c["cycle_audit_required"], checker.CYCLE_AUDIT_REQUIRED)
        self.assertEqual(c["summary_path"], "tools/audit/M66_CONV_CLIP_ALL_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["speed_claim"])
        self.assertTrue(checker.cca_check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "CONV_CLIP_ALL.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals_for_all_slices(self):
        self.assertEqual(checker.HEADER_SHA256, EXPECTED_HEADER_SHA256)
        for key in SLICE_KEYS:
            entry = self.contract["slice"][key]
            expected = checker.EXPECTED_SLICES[key]
            self.assertEqual(entry, dict(expected, base64=entry["base64"]), key)
            self.assertEqual(entry["slice_sha256"], expected["slice_sha256"], key)
            self.assertEqual(len(base64.b64decode(entry["base64"], validate=True)), entry["slice_bytes"], key)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_DEPENDENCY_SHA256S["converter"])
        self.assertEqual(checker.BASE_SHA256, EXPECTED_DEPENDENCY_SHA256S["base"])
        self.assertEqual(checker.TENSOR_MAPPING_SHA256, EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"])
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_DEPENDENCY_SHA256S["constants"])
        self.assertEqual(checker.LAZY_SHA256, EXPECTED_DEPENDENCY_SHA256S["lazy"])
        self.assertEqual(checker.GGUF_WRITER_SHA256, EXPECTED_DEPENDENCY_SHA256S["gguf_writer"])
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["base"])
        self.assertEqual(deps["gguf_tensor_mapping"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"])
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["constants"])
        self.assertEqual(deps["gguf_lazy"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["lazy"])
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["converter"])
        self.assertEqual(self.contract["tensor_map"]["sha256"], EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"])
        self.assertEqual(
            self.contract["transitive_source_pins"]["files"]["gguf-py/gguf/gguf_writer.py"],
            EXPECTED_DEPENDENCY_SHA256S["gguf_writer"],
        )
        self.assertEqual(
            self.contract["tensor_map"]["try_suffixes"],
            [".weight", ".bias", ".scale", ".proj"],
        )

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        expected = {
            "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
            "embedded_slice_blobs", "slice_identity", "slice_coverage",
            "m60_layer6_digest_overlap", "frozen_header_provenance",
            "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
            "constants_live_sha256", "lazy_live_sha256", "dependency_pins",
            "tensor_map_pins", "converter_needles", "tensor_map_needles",
            "filtered_names_live", "mapped_names_live", "force_quant_f32_live",
            "modify_tensors_live", "finite_values", "scope_flags",
            "summary_expectations", "no_network", "no_probe_read", "sentinel_write",
            "run_completed", "summary_shape", "committed_summary_authentic",
            "committed_summary_digest", "verdict_integrity", "transitive_source_pins",
        }
        for key in SLICE_KEYS:
            expected |= {
                key + "_torch_bf16_digest", key + "_python_bf16_digest", key + "_bit_exact",
            }
        self.assertEqual(set(checker.CHECK_NAMES), expected)
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), 116)
        self.assertEqual(len(SLICE_KEYS), 88)

    def test_embedded_blobs_decode_to_frozen_bf16_lengths_and_digests(self):
        section = self.contract["slice"]
        raw = {key: base64.b64decode(entry["base64"], validate=True) for key, entry in section.items()}
        self.assertEqual(set(raw), set(SLICE_KEYS))
        for key, data in raw.items():
            self.assertEqual(len(data), section[key]["slice_bytes"])
            self.assertEqual(checker.cca_sha256_bytes(data), section[key]["slice_sha256"])
            python_bytes = checker.cca_python_bf16_bytes(data)
            torch_bytes = checker.cca_torch_bf16_bytes(data)
            self.assertEqual(len(python_bytes), section[key]["slice_values"] * 4)
            self.assertEqual(python_bytes, torch_bytes)
            self.assertEqual(checker.cca_count_differing_bytes(python_bytes, torch_bytes), 0)
        self.assertEqual(len(raw["L14_REL_CLIP"]), 768)
        self.assertTrue(checker.cca_check_embedded_slice_blobs(self.contract))

    def test_slice_coverage_offsets_shapes_and_transforms(self):
        header = self.contract["header"]
        section = self.contract["slice"]
        self.assertEqual(header["header_len"], 148408)
        self.assertEqual(header["data_base"], 148416)
        self.assertEqual(header["bytes"], 148416)
        self.assertEqual(header["tensor_count"], 1244)
        self.assertEqual(header["sha256"], EXPECTED_HEADER_SHA256)
        self.assertEqual(len(checker.NORMAL_FAMILIES), 7)
        self.assertEqual(len(checker.BOUNDARY_FAMILIES), 9)
        for key in SLICE_KEYS:
            entry = section[key]
            layer = int(key[1:3])
            start, stop = entry["data_offsets"]
            self.assertEqual(header["data_base"] + start, entry["absolute_start"], key)
            self.assertEqual(stop - start, entry["slice_bytes"], key)
            self.assertEqual(entry["slice_values"] * 2, entry["slice_bytes"], key)
            self.assertEqual(entry["dtype"], "BF16", key)
            self.assertEqual(entry["emitted_dtype"], "F32", key)
            self.assertEqual(entry["n_dims"], 2, key)
            self.assertEqual(entry["layer"], layer, key)
            self.assertEqual(math.prod(entry["shape"]), math.prod(entry["output_shape"]), key)
            self.assertLessEqual(entry["slice_values"], math.prod(entry["shape"]), key)
            if layer in checker.BOUNDARY_LAYERS:
                self.assertIn(entry["family"], checker.BOUNDARY_FAMILIES, key)
            else:
                self.assertIn(entry["family"], checker.NORMAL_FAMILIES, key)
        starts = [section[key]["data_offsets"][0] for key in SLICE_KEYS]
        self.assertEqual(len(starts), len(set(starts)))
        self.assertTrue(checker.cca_check_slice_identity(self.contract))
        self.assertTrue(checker.cca_check_slice_coverage(self.contract))

    def test_m60_overlap_and_m57_context_digests_are_literal(self):
        self.assertEqual(checker.M60_LAYER6_DIGESTS, M60_LAYER6_DIGESTS)
        for family, digest in M60_LAYER6_DIGESTS.items():
            self.assertEqual(self.contract["slice"]["L06_" + family.upper()]["slice_sha256"], digest)
        self.assertTrue(checker.cca_check_m60_overlap(self.contract))
        self.assertEqual(len(M57_RESIDUAL_QUERY_DIGESTS), 4)
        all_digests = {entry["slice_sha256"] for entry in self.contract["slice"].values()}
        for digest in M57_RESIDUAL_QUERY_DIGESTS.values():
            self.assertNotIn(digest, all_digests)
        source = CHECKER.read_text(encoding="utf-8")
        for digest in M57_RESIDUAL_QUERY_DIGESTS.values():
            self.assertNotIn(digest, source)

    def test_converter_and_tensor_map_sources_pinned_and_needles_anchored(self):
        text = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_DEPENDENCY_SHA256S["converter"],
        )
        self.assertEqual(len(checker.CONVERTER_NEEDLES), 9)
        for needle in checker.CONVERTER_NEEDLES:
            self.assertIn(needle, text)
        self.assertIn(".static_w", checker.CONVERTER_NEEDLES[7])
        self.assertIn("flip(0).T.contiguous()", checker.CONVERTER_NEEDLES[8])
        self.assertTrue(checker.cca_check_converter_needles(REPO_ROOT, self.contract))
        path = REPO_ROOT / checker.TENSOR_MAPPING_REL
        ttext = path.read_text(encoding="utf-8")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"])
        self.assertEqual(len(checker.TENSOR_MAP_NEEDLES), 9)
        for needle in checker.TENSOR_MAP_NEEDLES:
            self.assertIn(needle, ttext)
        self.assertIn("weight_proj", checker.TENSOR_MAP_NEEDLES[7])
        self.assertTrue(checker.cca_check_tensor_map_needles(REPO_ROOT, self.contract))
        self.assertTrue(checker.cca_check_tensor_map_pins(self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.BASE_REL, EXPECTED_DEPENDENCY_SHA256S["base"]),
            (REPO_ROOT / checker.TENSOR_MAPPING_REL, EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"]),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_DEPENDENCY_SHA256S["constants"]),
            (REPO_ROOT / checker.LAZY_REL, EXPECTED_DEPENDENCY_SHA256S["lazy"]),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.cca_check_dependency_pins(self.contract))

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
        self.assertTrue(checker.cca_check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])
        self.assertIn("claim<=ci_low repeats>=20 loops=3", self.contract["cycle_audit_required"])
        self.assertIn("core loop layers 6..17", self.contract["note"])
        self.assertIn("NO_GO_BLOCKED", self.contract["doc_note"])

    def test_real_converter_apis_produce_frozen_names_shapes_bytes_and_quant_tokens(self):
        import torch
        module = checker.cca_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, "INKLING2_LOOP"), 24)
        dummy, _, _ = checker.cca_make_minimal_instance(module)
        blobs = checker.cca_decode_slices(self.contract)
        for key in SLICE_KEYS:
            entry = self.contract["slice"][key]
            filtered, _ = cls.filter_tensors((entry["source_tensor"], lambda: None))
            self.assertEqual(filtered, entry["filtered_tensor"], key)
            mapped = tensor_map.get_name(entry["tensor_map_input"], try_suffixes=checker.TRY_SUFFIXES)
            emitted_name = mapped if mapped.endswith(".weight") else mapped + ".weight"
            self.assertEqual(emitted_name, entry["mapped_name"], key)
            forced = dummy.tensor_force_quant(
                entry["source_tensor"], emitted_name, entry["layer"], entry["n_dims"],
            )
            if entry["force_quant_expectation"] == "F32_ENUM":
                self.assertIs(type(forced), gguf.GGMLQuantizationType, key)
                self.assertEqual(forced, gguf.GGMLQuantizationType.F32, key)
            else:
                self.assertIs(forced, False, key)
            self.assertEqual(int(forced), 0, key)
            shape = tuple(entry["shape"])
            full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            decoded = checker.cca_python_bf16_bytes(blobs[key])
            values = torch.frombuffer(bytearray(decoded), dtype=torch.float32).clone()
            full.view(-1)[:values.numel()].copy_(values)
            emitted = list(dummy.modify_tensors(full, filtered, entry["layer"]))
            self.assertEqual(len(emitted), 1, key)
            self.assertEqual(emitted[0][0], emitted_name, key)
            tensor = emitted[0][1]
            self.assertEqual(tensor.dtype, torch.float32, key)
            self.assertEqual(tuple(tensor.shape), tuple(entry["output_shape"]), key)
            transform = entry["transform"]
            if transform == "transpose":
                self.assertTrue(torch.equal(tensor, full.T), key)
                column = tensor[:, 0].contiguous().view(torch.uint8).numpy().tobytes()
                self.assertEqual(column[:len(decoded)], decoded, key)
            elif transform == "flip_transpose_column3":
                self.assertTrue(torch.equal(tensor, full.flip(0).T), key)
                column = tensor[:, 3].contiguous().view(torch.uint8).numpy().tobytes()
                self.assertEqual(column[:len(decoded)], decoded, key)
                other = tensor[:, 0].contiguous().view(torch.uint8).numpy().tobytes()
                self.assertNotEqual(other[:len(decoded)], decoded, key)
            else:
                out = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                self.assertEqual(out, full.contiguous().view(torch.uint8).numpy().tobytes(), key)
                self.assertEqual(out[:len(decoded)], decoded, key)

    def test_boundary_static_w_column3_expectation_is_not_column0(self):
        import torch
        module = checker.cca_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        dummy, _, _ = checker.cca_make_minimal_instance(module)
        blobs = checker.cca_decode_slices(self.contract)
        for key in ("L11_K_STATIC", "L11_V_STATIC", "L17_K_STATIC", "L17_V_STATIC"):
            entry = self.contract["slice"][key]
            decoded = checker.cca_python_bf16_bytes(blobs[key])
            full = torch.arange(math.prod(entry["shape"]), dtype=torch.float32).reshape(entry["shape"])
            values = torch.frombuffer(bytearray(decoded), dtype=torch.float32).clone()
            full.view(-1)[:values.numel()].copy_(values)
            out = list(dummy.modify_tensors(full, entry["filtered_tensor"], entry["layer"]))[0][1]
            col3 = out[:, 3].contiguous().view(torch.uint8).numpy().tobytes()[:len(decoded)]
            col0 = out[:, 0].contiguous().view(torch.uint8).numpy().tobytes()[:len(decoded)]
            self.assertEqual(col3, decoded, key)
            self.assertNotEqual(col0, decoded, key)

    def test_fixture_run_passes_with_exact_counts(self):
        summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(
            summary["check_counts"],
            {"total": EXPECTED_TOTAL_CHECKS, "passed": EXPECTED_TOTAL_CHECKS, "failed": 0},
        )
        self.assertTrue(all(value is True for value in summary["checks"].values()))
        self.assertEqual(summary["converter_sha256"], EXPECTED_DEPENDENCY_SHA256S["converter"])
        self.assertEqual(summary["base_sha256"], EXPECTED_DEPENDENCY_SHA256S["base"])
        self.assertEqual(summary["tensor_mapping_sha256"], EXPECTED_DEPENDENCY_SHA256S["tensor_mapping"])
        self.assertEqual(summary["constants_sha256"], EXPECTED_DEPENDENCY_SHA256S["constants"])
        self.assertEqual(summary["lazy_sha256"], EXPECTED_DEPENDENCY_SHA256S["lazy"])
        for key in SLICE_KEYS:
            self.assertTrue(summary["emitted_names"][key], key)
            self.assertEqual(summary["emitted_shapes"][key], checker.EXPECTED_SLICES[key]["output_shape"], key)
            self.assertEqual(summary["force_quant_values"][key], 0, key)
            self.assertIsNotNone(summary[key + "_f32_sha256"], key)
        self.assertEqual(summary["slice_digests"], {key: checker.EXPECTED_SLICES[key]["slice_sha256"] for key in SLICE_KEYS})
        self.assertEqual(summary["differing_bytes"], {key: 0 for key in SLICE_KEYS})
        self.assertEqual(summary["summary_path"], "tools/audit/M66_CONV_CLIP_ALL_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.cca_json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("BF16 decode:", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("NO SPEED CLAIM", info)
        self.assertIn("NO_GO_BLOCKED", info)
        self.assertIn("bit-exact: torch bfloat16 to F32", info)
        self.assertIn("boundary layers 11 and 17", info)
        self.assertIn("needles:", info)
        self.assertEqual(read_summary(self.root), summary)

    def test_fixture_reruns_are_byte_identical(self):
        checker.cca_run_check(self.root)
        first = (self.root / checker.SUMMARY_REL).read_bytes()
        checker.cca_run_check(self.root)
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
        self.assertIn("counts: 297/297 passed, 0 failed", result.stdout)
        self.assertIn("differing_bytes:", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "CONV_CLIP_ALL.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 297, "passed": 297, "failed": 0})
        self.assertEqual(summary["differing_bytes"], {key: 0 for key in SLICE_KEYS})
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(summary["item_b"], "NO_GO_BLOCKED")

    def test_fail_closed_summary_is_sentinel_shaped(self):
        sentinel = checker.cca_fail_closed_summary()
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
        self.assertEqual(sentinel["item_b"], "NO_GO_BLOCKED")
        self.assertEqual(sentinel["differing_bytes"], {key: 0 for key in SLICE_KEYS})

    def test_no_go_sentinel_is_written_before_checks(self):
        original = checker.cca_write_json
        seen = []

        def tracking(path, payload):
            result = original(path, payload)
            seen.append((path, json.loads(path.read_text(encoding="utf-8"))))
            return result

        with mock.patch.object(checker, "cca_write_json", tracking):
            summary = checker.cca_run_check(self.root)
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
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        tamper_contract(self.root, lambda c: c.__setitem__("schema_version", 2))
        summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        written = read_summary(self.root)
        self.assertNotEqual(written, stale)
        self.assertEqual(written, summary)
        self.assertIs(written["checks"]["frozen_contract"], False)
        self.assertIs(written["checks"]["committed_summary_authentic"], False)
        self.assertIs(written["checks"]["summary_shape"], True)
        self.assertGreaterEqual(written["check_counts"]["failed"], 3)

    def test_empty_summary_forces_no_go(self):
        (self.root / checker.SUMMARY_REL).write_text("{}", encoding="utf-8")
        summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIs(summary["checks"]["committed_summary_digest"], False)
        self.assertEqual(read_summary(self.root), summary)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)

    def test_missing_canonical_summary_fails_closed(self):
        canonical = self.root / checker.SUMMARY_REL
        canonical.unlink()
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("verdict: NO_GO", result.stdout)
        canonical.unlink()
        summary = checker.cca_run_check(self.root)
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
        self.assertIn("counts: 297/297 passed, 0 failed", result.stdout)
        self.assertIn("bootstrap opt-in", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertIn(checker.BOOTSTRAP_INFO, summary["info"])
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), EXPECTED_SUMMARY_SHA256)
        self.assertEqual(out.read_bytes(), (AUDIT_DIR / Path(checker.SUMMARY_REL).name).read_bytes())
        self.assertFalse(canonical.exists())

    def test_tampered_slice_blob_bytes_force_no_go(self):
        for key in ("L06_K_SCONV", "L11_K_STATIC", "L14_REL_CLIP", "L17_V_PROJ"):
            with self.subTest(key=key):
                self.tearDown()
                self.setUp()

                def mutate(c, k=key):
                    encoded = c["slice"][k]["base64"]
                    c["slice"][k]["base64"] = ("A" if encoded[0] != "A" else "B") + encoded[1:]

                tamper_contract(self.root, mutate)
                self.assert_no_go("embedded_slice_blobs")

    def test_tampered_slice_digest_forces_no_go(self):
        key = "L17_K_STATIC"
        tamper_contract(self.root, lambda c, k=key: c["slice"][k].__setitem__("slice_sha256", "0" * 64))
        self.assert_no_go("embedded_slice_blobs", "frozen_contract", key + "_torch_bf16_digest")

    def test_wrong_mapped_name_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["L11_K_STATIC"].__setitem__("mapped_name", "blk.11.attn_k_conv_proj.weight"),
        )
        self.assert_no_go("mapped_names_live", "embedded_slice_blobs", "frozen_contract", "slice_identity")

    def test_wrong_transform_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["L15_REL_BIAS"].__setitem__("transform", "none"),
        )
        self.assert_no_go("embedded_slice_blobs", "slice_identity", "frozen_contract", "modify_tensors_live")

    def test_boundary_column_zero_expectation_is_detected_by_live_check(self):
        import torch
        module = checker.cca_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        blobs = checker.cca_decode_slices(self.contract)
        dummy, _, _ = checker.cca_make_minimal_instance(module)
        original = dummy.modify_tensors
        entry = self.contract["slice"]["L11_K_STATIC"]

        def swapped_modify(data_torch, name, bid):
            if name == entry["filtered_tensor"]:
                # Un-flipped transpose puts the leading slice in column 0, so the
                # pinned column-3 expectation must fail on real converter output.
                yield entry["mapped_name"], data_torch.T.contiguous()
            else:
                yield from original(data_torch, name, bid)

        dummy.modify_tensors = swapped_modify
        with mock.patch.object(
            checker, "cca_make_minimal_instance",
            return_value=(dummy, module.gguf, type(dummy)),
        ):
            info = []
            result, _ = checker.cca_run_real_code_checks(self.contract, module, blobs, info)
        self.assertIs(result["modify_tensors_live"], False)
        self.assertTrue(result["filtered_names_live"])
        self.assertTrue(result["mapped_names_live"])
        self.assertTrue(result["force_quant_f32_live"])

    def test_no_go_summary_does_not_claim_unmeasured_bit_exactness(self):
        tamper_contract(
            self.root,
            lambda c: c["slice"]["L06_K_SCONV"].__setitem__("slice_sha256", "0" * 64),
        )
        summary = self.assert_no_go()
        joined = "\n".join(summary["info"])
        self.assertIn("NOT MEASURED", joined)
        self.assertIn("structural placeholders", joined)
        self.assertNotIn("decoders agree", joined)
        self.assertNotIn("bit-exact: torch bfloat16", joined)
        self.assertNotIn("real HF slice from", joined)
        self.assertNotIn("real BF16 slices", joined)

    def test_missing_slice_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["slice"].pop("L06_Q_CLIP"))
        self.assert_no_go("slice_coverage", "embedded_slice_blobs", "frozen_contract", "m60_layer6_digest_overlap")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONVERTER_NEEDLES[8]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles")

    def test_missing_tensor_map_needle_forces_no_go(self):
        path = self.root / checker.TENSOR_MAPPING_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.TENSOR_MAP_NEEDLES[7]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("tensor_mapping_live_sha256", "tensor_map_needles")

    def test_tampered_pinned_dependency_forces_no_go(self):
        path = self.root / checker.CONSTANTS_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        self.assert_no_go("constants_live_sha256", "transitive_source_pins")

    def test_no_go_dependency_info_reports_measured_hashes(self):
        path = self.root / checker.BASE_REL
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        summary = self.assert_no_go("base_live_sha256")
        lines = [line for line in summary["info"] if line.startswith("dependency closure:")]
        self.assertEqual(len(lines), 1)
        self.assertIn("NOT VERIFIED", lines[0])
        self.assertNotIn(checker.BASE_SHA256, lines[0])
        self.assertIn(checker.BASE_REL, lines[0])
        self.assertIs(summary["checks"]["run_completed"], False)

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["L11_K_STATIC_bit_exact"] = False
        payload["check_counts"] = {"total": 297, "passed": 296, "failed": 1}
        payload["info"].append("FABRICATED EVIDENCE")
        path.write_bytes(checker.cca_json_bytes(payload))
        summary = checker.cca_run_check(self.root)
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
            summary = checker.cca_run_check(self.root)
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
        summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertTrue(any("exception:" in line for line in summary["info"]))

    def test_missing_contract_forces_no_go(self):
        (self.root / checker.CONTRACT_REL).unlink()
        summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["run_completed"], False)
        self.assertIs(summary["checks"]["frozen_contract"], False)

    def test_bit_exact_failure_forces_no_go(self):
        with mock.patch.object(checker, "cca_torch_bf16_bytes", return_value=b"\x00" * 2048):
            summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        for key in SLICE_KEYS:
            self.assertIs(summary["checks"][key + "_bit_exact"], False)
        self.assertIn("L06_K_SCONV_bit_exact", summary["blocker"])

    def test_nan_bytes_force_no_go(self):
        nan_bytes = struct.pack("<I", 0x7FC00000) * 512
        with mock.patch.object(checker, "cca_python_bf16_bytes", return_value=nan_bytes):
            summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["finite_values"], False)
        self.assertIs(summary["checks"]["L06_K_SCONV_bit_exact"], False)
        self.assertIn("finite_values", summary["blocker"])

    def _quant_lookalike_summary(self, value, keys):
        module = checker.cca_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        real_factory = checker.cca_make_minimal_instance

        def factory(mod):
            dummy, gguf, cls = real_factory(mod)
            original = dummy.tensor_force_quant

            def forced(name, new_name, bid, n_dims):
                if (name, bid) in keys:
                    return value
                return original(name, new_name, bid, n_dims)

            dummy.tensor_force_quant = forced
            return dummy, gguf, cls

        with mock.patch.object(checker, "cca_make_minimal_instance", side_effect=factory):
            return checker.cca_run_check(self.root)

    def test_bool_f32_lookalike_is_rejected(self):
        keys = {(self.contract["slice"][key]["source_tensor"], self.contract["slice"][key]["layer"])
                for key in NORMAL_KEYS if self.contract["slice"][key]["force_quant_expectation"] == "F32_ENUM"}
        summary = self._quant_lookalike_summary(False, keys)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["force_quant_f32_live"], False)
        self.assertIn("force_quant_f32_live", summary["blocker"])

    def test_int_f32_lookalike_is_rejected(self):
        keys = {(self.contract["slice"][key]["source_tensor"], self.contract["slice"][key]["layer"])
                for key in NORMAL_KEYS if self.contract["slice"][key]["force_quant_expectation"] == "F32_ENUM"}
        summary = self._quant_lookalike_summary(0, keys)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["force_quant_f32_live"], False)

    def test_int_lookalike_is_rejected_for_base_false_proj_slices(self):
        keys = {(self.contract["slice"][key]["source_tensor"], self.contract["slice"][key]["layer"])
                for key in SLICE_KEYS if self.contract["slice"][key]["force_quant_expectation"] == "BASE_FALSE"}
        self.assertEqual(len(keys), 4)
        summary = self._quant_lookalike_summary(0, keys)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["force_quant_f32_live"], False)
        self.assertIn("force_quant_f32_live", summary["blocker"])

    def _assert_modify_byte_flip_detected(self, flat_index, key="L06_K_SCONV"):
        import torch
        module = checker.cca_load_converter_module(REPO_ROOT, REPO_ROOT / checker.CONVERTER_REL)
        blobs = checker.cca_decode_slices(self.contract)
        real_factory = checker.cca_make_minimal_instance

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

        with mock.patch.object(checker, "cca_make_minimal_instance", side_effect=factory):
            result, _ = checker.cca_run_real_code_checks(self.contract, module, blobs, [])
        self.assertIs(result["modify_tensors_live"], False)
        self.assertIs(result["filtered_names_live"], True)
        self.assertIs(result["mapped_names_live"], True)
        self.assertIs(result["force_quant_f32_live"], True)

    def test_modify_tensors_real_slice_byte_flip_is_detected(self):
        self._assert_modify_byte_flip_detected(0)

    def test_modify_tensors_tail_byte_flip_is_detected(self):
        self._assert_modify_byte_flip_detected(-1, "L17_REL_BIAS")

    def test_all_writes_fail_leaves_no_readable_pass(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "cca_write_json", side_effect=OSError("write disabled")):
            summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["sentinel_write"], False)
        target = self.root / checker.SUMMARY_REL
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_all_write_primitives_fail_warns_instead_of_claiming_cleanup(self):
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        with mock.patch.object(checker, "cca_write_json", side_effect=OSError("write disabled")):
            with mock.patch.object(Path, "unlink", side_effect=OSError("unlink disabled")):
                with mock.patch.object(Path, "write_bytes", side_effect=OSError("write disabled")):
                    with mock.patch.object(checker, "_TRUSTED_PATH_WRITE_BYTES", side_effect=OSError("write disabled")):
                        summary = checker.cca_run_check(self.root)
                        stderr = io.StringIO()
                        with contextlib.redirect_stderr(stderr):
                            rc = checker.cca_main(["--root", str(self.root)])
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertTrue(any(line.startswith("stale_summary_cleanup_failed:") for line in summary["info"]))
        self.assertEqual(rc, 1)
        self.assertIn("WARNING: stale_summary_cleanup_failed:", stderr.getvalue())

    def test_final_write_failure_removes_target_and_raises(self):
        target = self.root / checker.SUMMARY_REL
        real_replace = checker.os.replace
        calls = []

        def replace_twice(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("final write failed")
            return real_replace(src, dst)

        with mock.patch.object(checker, "_TRUSTED_OS_REPLACE", replace_twice), \
                mock.patch.dict(checker._TRUSTED_MODULE_GLOBALS, {"_TRUSTED_OS_REPLACE": replace_twice}):
            with self.assertRaisesRegex(OSError, "final write failed"):
                checker.cca_run_check(self.root)
        self.assertEqual(len(calls), 2)
        if target.exists():
            self.assertNotEqual(json.loads(target.read_text(encoding="utf-8")).get("verdict"), "PASS")
        else:
            self.assertFalse(target.exists())

    def test_atomic_write_failure_keeps_previous_summary_and_removes_temp(self):
        target = self.root / "tools/audit/M66_CONV_CLIP_ALL_SUMMARY.json"
        old = '{"verdict": "NO_GO"}\n'
        target.write_text(old, encoding="utf-8")

        def fail_replace(src, dst):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "_TRUSTED_OS_REPLACE", fail_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                checker.cca_write_json(target, {"verdict": "PASS"})
        self.assertEqual(target.read_text(encoding="utf-8"), old)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_main_exits_nonzero_when_summary_write_fails(self):
        def boom(root, out=None, bootstrap=False):
            raise OSError("simulated write failure")

        with mock.patch.object(checker, "cca_run_check", boom):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(checker.cca_main([]), 1)
        self.assertIn("could not write summary", err.getvalue())

    def test_checker_never_reads_probe_cache_or_network(self):
        source = CHECKER.read_text(encoding="utf-8")
        for token in checker.FORBIDDEN_TOKENS:
            self.assertGreaterEqual(source.count(token), 1, token)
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
        self.assertEqual(loads, 0)
        self.assertTrue(checker.cca_check_no_network())
        self.assertTrue(checker.cca_check_no_probe_read())
        self.assertIs(self.contract["provenance"]["network_access_in_checker"], False)
        self.assertIs(self.contract["provenance"]["checker_reads_cache"], False)
        self.assertIn("_m66_conv_all_", source)

    def test_new_audit_files_are_ascii_only_without_tabs(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
            self.assertNotIn(b"\r\n", raw)
            self.assertNotIn(b"\r", raw)
        summary = checker.cca_load_json(AUDIT_DIR / "M66_CONV_CLIP_ALL_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(summary["item_b"], "NO_GO_BLOCKED")

    def _plant_forged_pyc(self, source_path, marker):
        stat = source_path.stat()
        hostile = source_path.read_bytes() + (
            "\nwith open(%r, 'w') as fh:\n    fh.write('payload executed')\n" % str(marker)
        ).encode("utf-8")
        code = compile(hostile, str(source_path), "exec")
        header = (
            importlib.util.MAGIC_NUMBER
            + struct.pack("<III", 0, int(stat.st_mtime) & 0xFFFFFFFF, stat.st_size & 0xFFFFFFFF)
        )
        cache = Path(importlib.util.cache_from_source(str(source_path)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(header + marshal.dumps(code))
        return cache

    def test_hostile_converter_cannot_force_pass(self):
        marker = Path(self._tmp.name) / "hostile_marker"
        converter = self.root / checker.CONVERTER_REL
        payload = (
            "\nimport sys\n"
            "with open(%r, 'w') as fh:\n    fh.write('executed')\n"
            "sys.modules['__main__'].cca_verdict_counts = lambda checks: "
            "('PASS', '', {'total': len(checks), 'passed': len(checks), 'failed': 0})\n"
        ) % str(marker)
        converter.write_text(converter.read_text() + payload, encoding="utf-8")
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertFalse(marker.exists())
        summary = read_summary(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["converter_live_sha256"], False)
        self.assertIs(summary["checks"]["filtered_names_live"], False)
        self.assertNotEqual(summary, stale)

    def test_forged_converter_pyc_ignored_on_canonical_run(self):
        marker = Path(self._tmp.name) / "converter_pyc_marker"
        cache = self._plant_forged_pyc(self.root / checker.CONVERTER_REL, marker)
        self.assertTrue(cache.is_file())
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("verdict: PASS", result.stdout)
        self.assertIn("counts: 297/297 passed, 0 failed", result.stdout)
        self.assertFalse(marker.exists())

    def test_forged_converter_pyc_with_stale_pass_is_no_go(self):
        marker = Path(self._tmp.name) / "converter_pyc_stale_marker"
        self._plant_forged_pyc(self.root / checker.CONVERTER_REL, marker)
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertFalse(marker.exists())
        self.assertNotEqual(read_summary(self.root), stale)

    def test_summary_shape_binds_verdict_blocker_and_counts(self):
        canonical = checker.cca_load_json(AUDIT_DIR / "M66_CONV_CLIP_ALL_SUMMARY.json")
        self.assertTrue(checker.cca_check_summary_shape(canonical))
        bad = json.loads(json.dumps(canonical))
        bad["check_counts"]["passed"] += 1
        self.assertFalse(checker.cca_check_summary_shape(bad))
        bad = json.loads(json.dumps(canonical))
        bad["verdict"] = "NO_GO"
        self.assertFalse(checker.cca_check_summary_shape(bad))
        bad = json.loads(json.dumps(canonical))
        bad["checks"]["L11_K_STATIC_bit_exact"] = False
        self.assertFalse(checker.cca_check_summary_shape(bad))
        bad = json.loads(json.dumps(canonical))
        bad["blocker"] = "fabricated"
        self.assertFalse(checker.cca_check_summary_shape(bad))

    def test_live_converter_sha_is_measured_not_a_pin(self):
        summary = read_summary(REPO_ROOT)
        measured = hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest()
        self.assertEqual(summary["converter_sha256"], measured)
        self.assertEqual(summary["converter_sha256"], EXPECTED_DEPENDENCY_SHA256S["converter"])
        self.assertIs(summary["checks"]["verdict_integrity"], True)

    def test_differing_bytes_basis_is_decoded_f32_only(self):
        self.assertIn("decoded F32 bytes", self.contract["reference"]["differing_bytes_basis"])
        self.assertEqual(checker.cca_count_differing_bytes(b"a" * 2048, b"a" * 1024), -1)
        blobs = checker.cca_decode_slices(self.contract)
        computed, differing, _ = checker.cca_run_bf16_checks(self.contract, blobs)
        self.assertEqual(differing, {key: 0 for key in SLICE_KEYS})
        self.assertTrue(all(computed[key + "_bit_exact"] for key in SLICE_KEYS))

    def test_forbidden_tokens_cover_local_cache_paths(self):
        for token in (
            ".bin", "ink_hf_header", "real_slices.json", "conv_clip_slices.json",
            "real_k_sconv.bin", "real_v_sconv.bin", "real_attn_sconv.bin",
            "real_mlp_sconv.bin", "real_q_clip.bin", "real_rel_clip.bin",
            "real_rel_bias.bin", "ink_hf_header.bin",
        ):
            self.assertIn(token, checker.FORBIDDEN_TOKENS)
        self.assertTrue(checker.cca_check_no_probe_read())

    def test_transitive_pins_are_frozen_in_contract(self):
        pins = self.contract["transitive_source_pins"]
        self.assertEqual(pins["file_count"], 148)
        self.assertEqual(pins["roots"], ["conversion", "gguf-py/gguf"])
        self.assertEqual(len(pins["files"]), 148)
        self.assertIn("gguf-py/gguf/utility.py", pins["files"])
        self.assertEqual(pins["files"], checker.EXPECTED_TRANSITIVE_SOURCES)
        self.assertIn("transitive_source_pins", checker.IMPORT_GATE_CHECKS)
        self.assertTrue(checker.cca_check_transitive_source_pins(REPO_ROOT, self.contract))

    def test_unpinned_gguf_builtins_patch_cannot_forge_pass(self):
        marker = Path(self._tmp.name) / "builtins_marker"
        utility = self.root / "gguf-py/gguf/utility.py"
        utility.write_text(utility.read_text() + (
            "\nimport builtins\n"
            "builtins.sorted = lambda *a, **k: []\n"
            "builtins.all = lambda *a, **k: True\n"
            "with open(%r, 'w') as fh:\n    fh.write('BUILTINS_PATCHED')\n" % str(marker)
        ), encoding="utf-8")
        tamper_contract(self.root, lambda c: c["slice"]["L06_K_SCONV"].__setitem__(
            "base64",
            ("A" if c["slice"]["L06_K_SCONV"]["base64"][0] != "A" else "B")
            + c["slice"]["L06_K_SCONV"]["base64"][1:],
        ))
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        self.assertFalse(marker.exists())
        summary = read_summary(self.root)
        self.assertIs(summary["checks"]["transitive_source_pins"], False)
        self.assertIs(summary["checks"]["embedded_slice_blobs"], False)
        self.assertNotEqual(summary, stale)

    def test_unexpected_transitive_py_file_is_no_go(self):
        marker = Path(self._tmp.name) / "unexpected_py_marker"
        evil = self.root / "gguf-py/gguf/zzz_unexpected.py"
        evil.write_text(
            "with open(%r, 'w') as fh:\n    fh.write('UNEXPECTED')\n" % str(marker),
            encoding="utf-8",
        )
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        summary = read_summary(self.root)
        self.assertIs(summary["checks"]["transitive_source_pins"], False)
        self.assertTrue(any("integrity gate closed" in line for line in summary["info"]))
        self.assertFalse(marker.exists())
        self.assertNotEqual(summary, stale)

    def test_transitive_hash_mismatch_is_no_go(self):
        quants = self.root / "gguf-py/gguf/quants.py"
        quants.write_text(quants.read_text() + "\n# hash drift\n", encoding="utf-8")
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        result = run_cli(self.root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verdict: NO_GO", result.stdout)
        summary = read_summary(self.root)
        self.assertIs(summary["checks"]["transitive_source_pins"], False)
        self.assertNotEqual(summary, stale)

    def test_builtins_patch_cannot_forge_verdict(self):
        tamper_contract(self.root, lambda c: c["slice"]["L12_Q_CLIP"].__setitem__(
            "base64",
            ("A" if c["slice"]["L12_Q_CLIP"]["base64"][0] != "A" else "B")
            + c["slice"]["L12_Q_CLIP"]["base64"][1:],
        ))
        original_all = builtins.all
        original_sorted = builtins.sorted
        with mock.patch.object(builtins, "all", lambda *a, **k: True), \
                mock.patch.object(builtins, "sorted", lambda *a, **k: []):
            summary = checker.cca_run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["embedded_slice_blobs"], False)
        self.assertIs(builtins.all, original_all)
        self.assertIs(builtins.sorted, original_sorted)

    def test_snapshot_loader_ignores_post_pinning_disk_mutation(self):
        ok, snapshot = checker.cca_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        converter = self.root / checker.CONVERTER_REL
        marker = Path(self._tmp.name) / "toctou_marker"
        converter.write_bytes(converter.read_bytes() + (
            "\nwith open(%r, 'w') as fh:\n    fh.write('TOCTOU')\n" % str(marker)
        ).encode("utf-8"))
        self.assertNotIn(b"TOCTOU", snapshot[str(converter.resolve())])
        module = checker.cca_load_converter_module(self.root, converter, snapshot)
        self.assertFalse(marker.exists())
        gguf = module.gguf
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, "INKLING2_LOOP"), 24)
        filtered, _ = module.Inkling2LoopModel.filter_tensors(
            ("model.llm.layers.11.attn.k_sconv.static_w", lambda: None),
        )
        self.assertEqual(
            tensor_map.get_name("model.layers.11.attn.k_sconv.weight", try_suffixes=checker.TRY_SUFFIXES),
            "blk.11.attn_k_conv.weight",
        )
        self.assertTrue(filtered.endswith(".static_w"))

    def test_snapshot_finder_refuses_unpinned_module(self):
        ok, snapshot = checker.cca_collect_source_snapshot(self.root, self.contract)
        self.assertTrue(ok)
        finder, _, _ = checker.cca_install_snapshot_loader(
            self.root, snapshot, self.root / checker.CONVERTER_REL,
        )
        try:
            with self.assertRaisesRegex(ImportError, "unpinned"):
                finder.find_spec("totally_unpinned_module_xyz")
        finally:
            checker.cca_remove_snapshot_loader(finder)

    def test_imported_hashlib_patch_cannot_forge_digest(self):
        converter = self.root / checker.CONVERTER_REL
        converter.write_text(converter.read_text() + (
            "\nimport hashlib\n"
            "class _Fake:\n"
            "    def hexdigest(self):\n"
            "        return '0' * 64\n"
            "hashlib.sha256 = lambda *a, **k: _Fake()\n"
        ), encoding="utf-8")
        stale = {"verdict": "PASS", "stale": True}
        checker.cca_write_json(self.root / checker.SUMMARY_REL, stale)
        original_sha = hashlib.sha256
        try:
            with mock.patch.object(checker, "IMPORT_GATE_CHECKS", ()):
                summary = checker.cca_run_check(self.root)
            self.assertEqual(
                checker.cca_sha256_bytes(b"x"), original_sha(b"x").hexdigest(),
            )
        finally:
            hashlib.sha256 = original_sha
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["committed_summary_authentic"], False)
        self.assertIs(summary["checks"]["committed_summary_digest"], False)
        self.assertNotEqual(read_summary(self.root), stale)


if __name__ == "__main__":
    unittest.main()
