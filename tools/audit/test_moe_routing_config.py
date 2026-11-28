"""Behavior tests for the offline MoE routing and 3-pass loop contract gate."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CHECKER = AUDIT_DIR / "check_moe_routing_config.py"
sys.path.insert(0, str(AUDIT_DIR))

import check_moe_routing_config as checker

EXPECTED_TOTAL_CHECKS = 29
EXPECTED_SUMMARY_KEYS = 25
EXPECTED_CHECKER_SHA256 = "f5af14582990a69e5600f0f5cc8e964180a9b6cdfe2ef6460125ee3a14eed816"
EXPECTED_CONTRACT_SHA256 = "f10f7d46aeef7a29ab0a79b516df84146f847152972c4b6e68c164a63bc85e14"
EXPECTED_SUMMARY_SHA256 = "895b70852cebe520ad98472daf705e2e7c8e65ba6a8320c0919ec892ba4ba00e"
EXPECTED_HF_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
EXPECTED_CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
EXPECTED_BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
EXPECTED_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
EXPECTED_CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
EXPECTED_PREMISE_SHA256 = "f2dd8abb5592920602e6a8c15cfdb0dbcef94e3506285a9abc8a84af810c3935"
EXPECTED_TOML_SHA256 = "8be0e650f90cb490af15057768fbe1d7cc9538f23f36edeb11ccd7c31d3a89eb"
EXPECTED_CAPTURED_CALLS = 37
NEW_FILES = [
    "MOE_ROUTING_CONFIG.json",
    "check_moe_routing_config.py",
    "test_moe_routing_config.py",
    "MOE_ROUTING_CONFIG.md",
    "M59_MOE_ROUTING_CONFIG_SUMMARY.json",
]
PARITY_CLAIMS = (
    "match frozen pins", "match the frozen call sequence",
    "match the frozen contract", "confirmed by anchored needles",
)


def make_fake_module(mode):
    """Fake converter module for negative controls; emits real-shaped but wrong calls."""
    class FakeLoopModel:
        def set_gguf_parameters(self):
            writer = self.gguf_writer
            for call in checker.EXPECTED_CALLS_DATA:
                name = call["method"]
                if mode == "missing" and name == "add_loop_varying":
                    continue
                if mode == "missing_expert_count" and name == "add_expert_count":
                    continue
                if mode == "missing_used_count" and name == "add_expert_used_count":
                    continue
                value = call["value"]
                if mode == "wrong" and name == "add_expert_weights_scale":
                    value = 9.0
                if mode == "wrong_expert_count" and name == "add_expert_count":
                    value = 127
                if mode == "wrong_used_count" and name == "add_expert_used_count":
                    value = 7
                getattr(writer, name)(value)
    return types.SimpleNamespace(
        Inkling2LoopModel=FakeLoopModel,
        gguf=types.SimpleNamespace(LlamaFileType=types.SimpleNamespace(MOSTLY_BF16=32)),
    )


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
    shutil.copy(AUDIT_DIR / "MOE_ROUTING_CONFIG.json", root / checker.CONTRACT_REL)
    shutil.copy(AUDIT_DIR / Path(checker.SUMMARY_REL).name, root / checker.SUMMARY_REL)
    shutil.copy(AUDIT_DIR / "OUTLIER_PREMISE.json", root / checker.OUTLIER_PREMISE_REL)
    shutil.copytree(REPO_ROOT / "conversion", root / "conversion")
    shutil.copytree(REPO_ROOT / "gguf-py", root / "gguf-py")
    toml_dst = root / checker.LOOPKIT_TOML_REL
    toml_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / checker.LOOPKIT_TOML_REL, toml_dst)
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
        self.contract = checker.load_json(AUDIT_DIR / "MOE_ROUTING_CONFIG.json")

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
        self.assertEqual(c["summary_path"], "tools/audit/M59_MOE_ROUTING_CONFIG_SUMMARY.json")
        self.assertEqual(c["checker_sha256"], EXPECTED_CHECKER_SHA256)
        self.assertIsNone(c["scope_flags"]["speed_claim"])
        self.assertTrue(checker.check_frozen_contract(c))
        self.assertEqual(
            hashlib.sha256((AUDIT_DIR / "MOE_ROUTING_CONFIG.json").read_bytes()).hexdigest(),
            EXPECTED_CONTRACT_SHA256,
        )
        self.assertEqual(checker.EXPECTED_SUMMARY_SHA256, EXPECTED_SUMMARY_SHA256)

    def test_expected_digest_literals(self):
        self.assertEqual(checker.HF_CONFIG_SHA256, EXPECTED_HF_CONFIG_SHA256)
        self.assertEqual(checker.CONVERTER_SHA256, EXPECTED_CONVERTER_SHA256)
        self.assertEqual(checker.BASE_SHA256, EXPECTED_BASE_SHA256)
        self.assertEqual(checker.GGUF_WRITER_SHA256, EXPECTED_WRITER_SHA256)
        self.assertEqual(checker.CONSTANTS_SHA256, EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(checker.OUTLIER_PREMISE_SHA256, EXPECTED_PREMISE_SHA256)
        self.assertEqual(checker.LOOPKIT_TOML_SHA256, EXPECTED_TOML_SHA256)
        self.assertEqual(self.contract["hf_config"]["sha256"], EXPECTED_HF_CONFIG_SHA256)
        self.assertEqual(self.contract["converter"]["sha256"], EXPECTED_CONVERTER_SHA256)
        deps = self.contract["dependencies"]
        self.assertEqual(deps["conversion_base"]["sha256"], EXPECTED_BASE_SHA256)
        self.assertEqual(deps["gguf_writer"]["sha256"], EXPECTED_WRITER_SHA256)
        self.assertEqual(deps["gguf_constants"]["sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(deps["outlier_premise"]["sha256"], EXPECTED_PREMISE_SHA256)
        self.assertEqual(self.contract["local_toml"]["sha256"], EXPECTED_TOML_SHA256)

    def test_check_names_unique_and_complete(self):
        self.assertEqual(len(checker.CHECK_NAMES), EXPECTED_TOTAL_CHECKS)
        self.assertEqual(len(checker.CHECK_NAMES), len(set(checker.CHECK_NAMES)))
        self.assertEqual(len(checker.EXPECTED_SUMMARY_KEYS), EXPECTED_SUMMARY_KEYS)
        self.assertEqual(
            set(checker.CHECK_NAMES),
            {
                "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
                "embedded_config_bytes", "embedded_config_json", "hf_config_metadata",
                "converter_live_sha256", "base_live_sha256", "gguf_writer_live_sha256",
                "constants_live_sha256", "outlier_premise_live_sha256",
                "loopkit_toml_live_sha256", "dependency_pins", "converter_needles",
                "loopkit_toml_needles", "captured_calls_exact", "routing_calls_exact",
                "no_extra_routing_call", "expert_counts_from_config", "scope_flags",
                "summary_expectations", "no_network", "no_probe_read",
                "file_read_allowlist", "sentinel_write", "run_completed",
                "summary_shape", "committed_summary_authentic", "committed_summary_digest",
            },
        )

    def test_embedded_config_bytes_and_json(self):
        section = self.contract["hf_config"]
        raw = section["content"].encode("utf-8")
        self.assertEqual(len(raw), 2722)
        self.assertEqual(checker.sha256_bytes(raw), EXPECTED_HF_CONFIG_SHA256)
        parsed = json.loads(section["content"])
        text = parsed["text_config"]
        self.assertEqual(text["n_routed_experts"], 128)
        self.assertEqual(text["num_experts_per_tok"], 8)
        self.assertEqual(text["route_scale"], 8.0)
        self.assertEqual(text["mlp_gate_softcap"], 4.0)
        self.assertEqual(text["mlp_up_softcap"], 25.0)
        self.assertEqual(text["n_layers_per_attn_res_block"], 6)
        self.assertEqual(text["loop_config"], {
            "core_start": 6, "core_end": 18, "num_passes": 3,
            "gate_rank": 64, "is_varloop": False,
        })
        self.assertTrue(checker.check_embedded_config_bytes(self.contract))
        self.assertTrue(checker.check_embedded_config_json(self.contract))
        self.assertTrue(checker.check_hf_config_metadata(self.contract))

    def test_routing_expectations_frozen(self):
        self.assertEqual(self.contract["routing_expectations"], checker.ROUTING_EXPECTATIONS)
        self.assertEqual(self.contract["routing_expectations"]["expert_weights_scale"], 8.0)
        self.assertEqual(self.contract["routing_expectations"]["loop_gate_rank"], 64)
        self.assertIs(self.contract["routing_expectations"]["loop_varying"], False)
        self.assertEqual(len(checker.EXPECTED_CALLS), EXPECTED_CAPTURED_CALLS)
        self.assertEqual(len(self.contract["expected_calls"]), EXPECTED_CAPTURED_CALLS)
        self.assertEqual(self.contract["expected_calls"], checker.EXPECTED_CALLS_DATA)

    def test_converter_source_pinned_and_needles_anchored(self):
        converter = (REPO_ROOT / checker.CONVERTER_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.CONVERTER_REL).read_bytes()).hexdigest(),
            EXPECTED_CONVERTER_SHA256,
        )
        self.assertEqual(len(checker.CONVERTER_NEEDLES), 11)
        for needle in checker.CONVERTER_NEEDLES:
            self.assertIn(needle, converter)
        self.assertTrue(checker.check_live_hash(REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256))
        self.assertTrue(checker.check_converter_needles(REPO_ROOT, self.contract))

    def test_local_toml_pinned_and_needles_anchored(self):
        toml = (REPO_ROOT / checker.LOOPKIT_TOML_REL).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / checker.LOOPKIT_TOML_REL).read_bytes()).hexdigest(),
            EXPECTED_TOML_SHA256,
        )
        self.assertEqual(len(checker.TOML_NEEDLES), 6)
        for needle in checker.TOML_NEEDLES:
            self.assertIn(needle, toml)
        self.assertIn("UNVERIFIED LOCAL HYPOTHESIS", toml)
        self.assertTrue(checker.check_loopkit_toml_needles(REPO_ROOT, self.contract))

    def test_dependency_closure_is_pinned_and_live(self):
        for path, expected in (
            (REPO_ROOT / checker.CONVERTER_REL, EXPECTED_CONVERTER_SHA256),
            (REPO_ROOT / checker.BASE_REL, EXPECTED_BASE_SHA256),
            (REPO_ROOT / checker.GGUF_WRITER_REL, EXPECTED_WRITER_SHA256),
            (REPO_ROOT / checker.CONSTANTS_REL, EXPECTED_CONSTANTS_SHA256),
            (REPO_ROOT / checker.OUTLIER_PREMISE_REL, EXPECTED_PREMISE_SHA256),
            (REPO_ROOT / checker.LOOPKIT_TOML_REL, EXPECTED_TOML_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertTrue(checker.check_dependency_pins(self.contract))

    def test_checker_source_is_literally_pinned(self):
        digest = hashlib.sha256(CHECKER.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_CHECKER_SHA256)
        self.assertEqual(digest, self.contract["checker_sha256"])

    def test_scope_honesty_literals(self):
        flags = self.contract["scope_flags"]
        self.assertIs(flags["full_checkpoint"], False)
        self.assertIs(flags["no_engine_run"], True)
        self.assertIs(flags["no_network_call"], True)
        self.assertIs(flags["no_weights"], True)
        self.assertIs(flags["no_kaggle"], True)
        self.assertIs(flags["outlier_dim_is_unverified"], True)
        self.assertIs(flags["file_type_is_harness_placeholder"], True)
        self.assertIs(flags["rope_parameters_are_harness_placeholder"], True)
        self.assertIs(flags["add_file_type_gated"], False)
        self.assertIsNone(flags["speed_claim"])
        self.assertEqual(flags["item_b"], "NO_GO_BLOCKED")
        self.assertEqual(flags["speedup_claimed"], False)
        self.assertEqual(self.contract["local_toml"]["outlier_dim_status"], "UNVERIFIED_LOCAL_HYPOTHESIS")
        self.assertTrue(checker.check_scope_flags(self.contract))
        self.assertIn("NO SPEED CLAIM", self.contract["cycle_audit_required"])

    def test_real_converter_capture_produces_frozen_calls(self):
        facts = checker.load_json(AUDIT_DIR / "MOE_ROUTING_CONFIG.json")
        calls = checker.run_converter_capture(facts, REPO_ROOT, [])
        self.assertEqual(len(calls), EXPECTED_CAPTURED_CALLS)
        self.assertTrue(checker.check_calls_exact(calls))
        self.assertTrue(checker.check_routing_calls_exact(calls, facts))
        self.assertTrue(checker.check_no_extra_routing_call(calls))
        names = [name for name, _args, _kwargs in calls]
        self.assertEqual(names.count("add_loop_start"), 1)
        self.assertEqual(names.count("add_loop_varying"), 1)
        self.assertEqual(names.count("add_expert_weights_scale"), 1)
        self.assertEqual(names.count("add_expert_count"), 1)
        self.assertEqual(names.count("add_expert_used_count"), 1)
        self.assertEqual(names.count("add_file_type"), 1)
        data = checker.captured_as_data(calls)
        file_type = [entry["value"] for entry in data if entry["method"] == "add_file_type"]
        self.assertEqual(file_type, ["LlamaFileType.MOSTLY_BF16"])
        routing = dict((checker.CALL_TO_EXPECTATION[name], args[0])
                       for name, args, _kwargs in calls
                       if name in checker.CALL_TO_EXPECTATION)
        self.assertEqual(routing["n_routed_experts"], 128)
        self.assertEqual(routing["num_experts_per_tok"], 8)
        self.assertEqual(routing["expert_weights_scale"], 8.0)
        self.assertEqual(routing["expert_feed_forward_length"], 1152)
        self.assertEqual(routing["loop_start"], 6)
        self.assertEqual(routing["loop_end"], 18)
        self.assertEqual(routing["loop_count"], 3)
        self.assertEqual(routing["loop_gate_rank"], 64)
        self.assertIs(routing["loop_varying"], False)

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
        self.assertEqual(summary["gguf_writer_sha256"], EXPECTED_WRITER_SHA256)
        self.assertEqual(summary["constants_sha256"], EXPECTED_CONSTANTS_SHA256)
        self.assertEqual(summary["outlier_premise_sha256"], EXPECTED_PREMISE_SHA256)
        self.assertEqual(summary["loopkit_toml_sha256"], EXPECTED_TOML_SHA256)
        self.assertEqual(summary["hf_config_byte_count"], 2722)
        self.assertEqual(summary["hf_config_sha256"], EXPECTED_HF_CONFIG_SHA256)
        self.assertEqual(len(summary["captured_calls"]), EXPECTED_CAPTURED_CALLS)
        self.assertEqual(summary["routing_expectations"], checker.ROUTING_EXPECTATIONS)
        self.assertEqual(summary["summary_path"], "tools/audit/M59_MOE_ROUTING_CONFIG_SUMMARY.json")
        self.assertIsNone(summary["speed_claim"])
        self.assertEqual(
            hashlib.sha256(checker.json_bytes(summary)).hexdigest(),
            EXPECTED_SUMMARY_SHA256,
        )
        info = " ".join(summary["info"])
        self.assertIn("2722 bytes", info)
        self.assertIn("37 GGUF metadata calls", info)
        self.assertIn("harness placeholders", info)
        self.assertIn(checker.BOOTSTRAP_INFO, info)
        self.assertIn("UNVERIFIED LOCAL HYPOTHESIS", info)
        self.assertIn("NO SPEED CLAIM", info)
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
        self.assertIn("counts: 29/29 passed, 0 failed", result.stdout)
        self.assertIn("captured_calls: 37", result.stdout)
        summary = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["summary_path"], str(out))
        self.assertNotEqual(summary["summary_path"], checker.SUMMARY_REL)
        self.assertEqual(canonical.read_bytes(), original)

    def test_real_tree_frozen_files_are_read_only_consistent(self):
        for path, expected in (
            (AUDIT_DIR / "MOE_ROUTING_CONFIG.json", EXPECTED_CONTRACT_SHA256),
            (CHECKER, EXPECTED_CHECKER_SHA256),
            (REPO_ROOT / checker.SUMMARY_REL, EXPECTED_SUMMARY_SHA256),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = read_summary(REPO_ROOT)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["blocker"], "")
        self.assertEqual(summary["check_counts"], {"total": 29, "passed": 29, "failed": 0})
        self.assertEqual(len(summary["captured_calls"]), EXPECTED_CAPTURED_CALLS)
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
        self.assertEqual(sentinel["captured_calls"], [])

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
        self.assertIn("counts: 29/29 passed, 0 failed", result.stdout)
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
        self.assertIn("counts: 29/29 passed, 0 failed", result.stdout)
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
        self.assertTrue(checker.check_file_read_allowlist())

    def test_tampered_embedded_config_bytes_force_no_go(self):
        def mutate(c):
            entry = c["hf_config"]["content"]
            c["hf_config"]["content"] = entry.replace('"route_scale": 8.0', '"route_scale": 9.0')

        tamper_contract(self.root, mutate)
        self.assert_no_go("embedded_config_bytes", "embedded_config_json",
                          "captured_calls_exact", "routing_calls_exact")

    def test_tampered_hf_config_digest_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["hf_config"].__setitem__("sha256", "0" * 64),
        )
        self.assert_no_go("frozen_contract", "hf_config_metadata")

    def test_wrong_routing_value_in_contract_forces_no_go(self):
        tamper_contract(
            self.root,
            lambda c: c["routing_expectations"].__setitem__("expert_weights_scale", 9.0),
        )
        self.assert_no_go("frozen_contract", "routing_calls_exact")

    def test_missing_converter_needle_forces_no_go(self):
        path = self.root / checker.CONVERTER_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.CONVERTER_NEEDLES[0]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("converter_live_sha256", "converter_needles")

    def test_missing_toml_needle_forces_no_go(self):
        path = self.root / checker.LOOPKIT_TOML_REL
        text = path.read_text(encoding="utf-8")
        needle = checker.TOML_NEEDLES[2]
        self.assertIn(needle, text)
        path.write_text(text.replace(needle, "REMOVED"), encoding="utf-8")
        self.assert_no_go("loopkit_toml_live_sha256", "loopkit_toml_needles")

    def test_tampered_live_sources_force_no_go(self):
        cases = (
            (checker.CONVERTER_REL, "converter_live_sha256"),
            (checker.BASE_REL, "base_live_sha256"),
            (checker.GGUF_WRITER_REL, "gguf_writer_live_sha256"),
            (checker.CONSTANTS_REL, "constants_live_sha256"),
            (checker.OUTLIER_PREMISE_REL, "outlier_premise_live_sha256"),
            (checker.LOOPKIT_TOML_REL, "loopkit_toml_live_sha256"),
        )
        for rel, check_name in cases:
            with self.subTest(rel=rel):
                self.setUp()
                path = self.root / rel
                path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
                self.assert_no_go(check_name)

    def test_drifted_hash_pin_forces_no_go(self):
        tamper_contract(self.root, lambda c: c["converter"].__setitem__("sha256", "1" * 64))
        self.assert_no_go("frozen_contract")

    def test_drifted_dependency_pin_forces_no_go(self):
        for key in ("gguf_writer", "gguf_constants", "conversion_base", "outlier_premise"):
            with self.subTest(key=key):
                self.setUp()
                tamper_contract(
                    self.root,
                    lambda c, k=key: c["dependencies"][k].__setitem__("sha256", "0" * 64),
                )
                self.assert_no_go("dependency_pins", "frozen_contract")

    def test_tampered_committed_summary_forces_no_go(self):
        path = self.root / checker.SUMMARY_REL
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checks"]["captured_calls_exact"] = False
        payload["check_counts"] = {"total": 29, "passed": 28, "failed": 1}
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

    def test_fake_converter_wrong_routing_call_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("wrong")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)
        self.assertIn("routing_calls_exact", summary["blocker"])

    def test_fake_converter_missing_routing_call_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("missing")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)

    def test_fake_converter_wrong_expert_count_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("wrong_expert_count")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)
        self.assertIn("routing_calls_exact", summary["blocker"])

    def test_fake_converter_missing_expert_count_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("missing_expert_count")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)

    def test_fake_converter_wrong_used_count_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("wrong_used_count")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)
        self.assertIn("routing_calls_exact", summary["blocker"])

    def test_fake_converter_missing_used_count_forces_no_go(self):
        with mock.patch.object(checker, "load_converter_module", return_value=make_fake_module("missing_used_count")):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIs(summary["checks"]["routing_calls_exact"], False)

    def test_add_file_type_value_is_recorded_but_not_gated(self):
        calls = [tuple(call) for call in checker.EXPECTED_CALLS]
        index = next(i for i, call in enumerate(calls) if call[0] == "add_file_type")
        calls[index] = ("add_file_type", ("OTHER_VALUE",), {})
        with mock.patch.object(checker, "run_converter_capture", return_value=calls):
            summary = checker.run_check(self.root)
        self.assertIs(summary["checks"]["captured_calls_exact"], True)
        self.assertIs(summary["checks"]["routing_calls_exact"], True)
        self.assertEqual(
            [entry["value"] for entry in summary["captured_calls"]
             if entry["method"] == "add_file_type"],
            ["OTHER_VALUE"],
        )

    def test_captured_calls_exact_failure_forces_no_go(self):
        calls = [(name, args, kwargs) for name, args, kwargs in checker.EXPECTED_CALLS]
        calls[0] = ("add_vocab_size", (1,), {})
        with mock.patch.object(checker, "run_converter_capture", return_value=calls):
            summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        self.assertIs(summary["checks"]["captured_calls_exact"], False)
        self.assertIn("captured_calls_exact", summary["blocker"])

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
        target = self.root / "tools/audit/M59_MOE_ROUTING_CONFIG_SUMMARY.json"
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
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module.split(".")[0], checker.NETWORK_MODULES)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, checker.NETWORK_CALLS)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "spec_from_file_location":
                    loads += 1
        self.assertEqual(loads, 1)
        self.assertTrue(checker.check_no_network())
        self.assertTrue(checker.check_no_probe_read())
        self.assertTrue(checker.check_file_read_allowlist())

    def test_no_go_info_never_claims_parity(self):
        tamper_contract(
            self.root,
            lambda c: c["routing_expectations"].__setitem__("expert_weights_scale", 9.0),
        )
        summary = checker.run_check(self.root)
        self.assertEqual(summary["verdict"], "NO_GO")
        info = " ".join(summary["info"])
        for claim in PARITY_CLAIMS:
            self.assertNotIn(claim, info, claim)
        self.assertIn("FAILED", info)

    def test_new_audit_files_are_ascii_only_without_tabs_or_crlf(self):
        for name in NEW_FILES:
            raw = (AUDIT_DIR / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), name)
            self.assertNotIn(b"\t", raw)
            self.assertNotIn(b"\r", raw)
        summary = checker.load_json(AUDIT_DIR / "M59_MOE_ROUTING_CONFIG_SUMMARY.json")
        self.assertEqual(summary["verdict"], "PASS")
        self.assertIsNone(summary["speed_claim"])


if __name__ == "__main__":
    unittest.main()
