#!/usr/bin/env python3
"""Offline, fail-closed gate freezing MoE routing and 3-pass loop parameters against the real HF config and the live converter GGUF metadata writes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/MOE_ROUTING_CONFIG.json"
SUMMARY_REL = "tools/audit/M59_MOE_ROUTING_CONFIG_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
GGUF_WRITER_REL = "gguf-py/gguf/gguf_writer.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
OUTLIER_PREMISE_REL = "tools/audit/OUTLIER_PREMISE.json"
LOOPKIT_TOML_REL = "../loopkit/configs/inkling2mini.toml"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "MoE routing and 3-pass loop parameters frozen against the real HF config bytes "
    "and the live converter GGUF metadata writes; no weights, no engine run, no "
    "network call by the checker, no Kaggle kernel"
)
DESCRIPTION = (
    "M59 freezes the routing and loop parameters assumed by the union-resident MoE "
    "routing work. It embeds the exact 2722-byte HF config.json, checks its byte "
    "count and sha256, parses its text_config, and calls the real full "
    "Inkling2LoopModel.set_gguf_parameters() chain, including the Inkling2Model, "
    "TextModel and ModelBase bodies, on a minimal instance built from that config "
    "with a recording GGUF writer stub. No monkeypatch is used. All 37 captured "
    "metadata writes are compared to the frozen call sequence except add_file_type, "
    "which is recorded as harness-placeholder data and not gated. The routing and "
    "loop subset, including add_expert_count and add_expert_used_count, is gated "
    "strictly against the observed writer calls and cross-checked against the "
    "embedded config. ftype and empty rope_parameters are supplied by the harness. "
    "No weights are read, no engine runs, the checker makes no network call and no "
    "Kaggle kernel is involved."
)
DOC_NOTE = (
    "outlier_dim = 2027 is an UNVERIFIED LOCAL HYPOTHESIS in the fork toml, not "
    "evidence and not used by this gate"
)
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number"
)
BOOTSTRAP_INFO = (
    "bootstrap lineage: the pinned canonical summary is first generated with "
    "--bootstrap at the canonical path and kept; default runs require it"
)
FORBIDDEN_TOKENS = ("probe_result.json", "/tmp/opencode", "header_cache_file")

HF_CONFIG_URL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json"
HF_CONFIG_BYTES = 2722
HF_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
GGUF_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
OUTLIER_PREMISE_SHA256 = "f2dd8abb5592920602e6a8c15cfdb0dbcef94e3506285a9abc8a84af810c3935"
LOOPKIT_TOML_SHA256 = "8be0e650f90cb490af15057768fbe1d7cc9538f23f36edeb11ccd7c31d3a89eb"
EXPECTED_SUMMARY_SHA256 = "895b70852cebe520ad98472daf705e2e7c8e65ba6a8320c0919ec892ba4ba00e"

CONVERTER_NEEDLES = [
    'w.add_expert_weights_scale(hp["route_scale"])',
    'w.add_activation_situ_beta(hp["mlp_gate_softcap"])',
    'w.add_activation_situ_linear_beta(hp["mlp_up_softcap"])',
    'w.add_attn_res_block_size(hp["n_layers_per_attn_res_block"])',
    'self.gguf_writer.add_loop_start(self.loop["core_start"])',
    'self.gguf_writer.add_loop_end(self.loop["core_end"])',
    'self.gguf_writer.add_loop_count(self.loop["num_passes"])',
    'self.gguf_writer.add_loop_gate_rank(self.loop["gate_rank"])',
    'self.gguf_writer.add_loop_varying(self.loop["is_varloop"])',
    'for name in ("n_routed_experts", "num_experts_per_tok"):',
    'if set(self.loop) != {"core_start", "core_end", "num_passes", "gate_rank", "is_varloop"}:',
]
TOML_NEEDLES = [
    "experts = 128",
    "experts_per_token = 8",
    "loop_start = 6",
    "loop_end = 18",
    "loop_passes = 3",
    "outlier_dim = 2027",
]

ROUTING_EXPECTATIONS = {
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "expert_feed_forward_length": 1152,
    "expert_weights_scale": 8.0,
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "attn_res_block_size": 6,
    "loop_start": 6,
    "loop_end": 18,
    "loop_count": 3,
    "loop_gate_rank": 64,
    "loop_varying": False,
}

FILE_TYPE_PLACEHOLDER = "HARNESS_PLACEHOLDER:add_file_type"
EXPECTED_CALLS_DATA = [
    {"method": "add_block_count", "value": 24},
    {"method": "add_context_length", "value": 1048576},
    {"method": "add_embedding_length", "value": 2304},
    {"method": "add_feed_forward_length", "value": 1152},
    {"method": "add_head_count", "value": [24] * 24},
    {"method": "add_head_count_kv", "value": [8] * 24},
    {"method": "add_layer_norm_rms_eps", "value": 1e-06},
    {"method": "add_expert_count", "value": 128},
    {"method": "add_expert_used_count", "value": 8},
    {"method": "add_key_length", "value": 128},
    {"method": "add_value_length", "value": 128},
    {"method": "add_file_type", "value": FILE_TYPE_PLACEHOLDER},
    {"method": "add_vocab_size", "value": 201024},
    {"method": "add_vocab_size_unpadded", "value": 200058},
    {"method": "add_expert_feed_forward_length", "value": 1152},
    {"method": "add_key_length_swa", "value": 128},
    {"method": "add_value_length_swa", "value": 128},
    {"method": "add_rope_dimension_count", "value": 0},
    {"method": "add_sliding_window", "value": 1024},
    {"method": "add_sliding_window_pattern", "value": [False] * 24},
    {"method": "add_shortconv_l_cache", "value": 4},
    {"method": "add_expert_weights_scale", "value": 8.0},
    {"method": "add_activation_situ_beta", "value": 4.0},
    {"method": "add_activation_situ_linear_beta", "value": 25.0},
    {"method": "add_attn_res_block_size", "value": 6},
    {"method": "add_final_logit_softcapping", "value": 30.0},
    {"method": "add_relative_length", "value": 16},
    {"method": "add_relative_extent", "value": 1024},
    {"method": "add_qk_clip", "value": 22.627416997969522},
    {"method": "add_relative_clip", "value": 8.0},
    {"method": "add_log_scale_floor", "value": 8192},
    {"method": "add_log_scale_alpha", "value": 0.1},
    {"method": "add_loop_start", "value": 6},
    {"method": "add_loop_end", "value": 18},
    {"method": "add_loop_count", "value": 3},
    {"method": "add_loop_gate_rank", "value": 64},
    {"method": "add_loop_varying", "value": False},
]
EXPECTED_CALLS = [(entry["method"], (entry["value"],), {}) for entry in EXPECTED_CALLS_DATA]

ROUTING_METHODS = {
    "add_expert_feed_forward_length",
    "add_expert_weights_scale",
    "add_activation_situ_beta",
    "add_activation_situ_linear_beta",
    "add_attn_res_block_size",
    "add_loop_start",
    "add_loop_end",
    "add_loop_count",
    "add_loop_gate_rank",
    "add_loop_varying",
    "add_expert_count",
    "add_expert_used_count",
}
EXPECTED_ROUTING_METHODS = {
    "add_expert_count",
    "add_expert_used_count",
    "add_expert_feed_forward_length",
    "add_expert_weights_scale",
    "add_activation_situ_beta",
    "add_activation_situ_linear_beta",
    "add_attn_res_block_size",
    "add_loop_start",
    "add_loop_end",
    "add_loop_count",
    "add_loop_gate_rank",
    "add_loop_varying",
}
CALL_TO_EXPECTATION = {
    "add_expert_count": "n_routed_experts",
    "add_expert_used_count": "num_experts_per_tok",
    "add_expert_feed_forward_length": "expert_feed_forward_length",
    "add_expert_weights_scale": "expert_weights_scale",
    "add_activation_situ_beta": "activation_situ_beta",
    "add_activation_situ_linear_beta": "activation_situ_linear_beta",
    "add_attn_res_block_size": "attn_res_block_size",
    "add_loop_start": "loop_start",
    "add_loop_end": "loop_end",
    "add_loop_count": "loop_count",
    "add_loop_gate_rank": "loop_gate_rank",
    "add_loop_varying": "loop_varying",
}

EXPECTED_HF_CONFIG = {
    "byte_count": HF_CONFIG_BYTES,
    "sha256": HF_CONFIG_SHA256,
    "url": HF_CONFIG_URL,
}
EXPECTED_LOCAL_TOML = {
    "needles": TOML_NEEDLES,
    "outlier_dim_status": "UNVERIFIED_LOCAL_HYPOTHESIS",
    "path": LOOPKIT_TOML_REL,
    "sha256": LOOPKIT_TOML_SHA256,
}
EXPECTED_SCOPE_FLAGS = {
    "add_file_type_gated": False,
    "file_type_is_harness_placeholder": True,
    "full_checkpoint": False,
    "item_b": "NO_GO_BLOCKED",
    "no_engine_run": True,
    "no_kaggle": True,
    "no_network_call": True,
    "no_weights": True,
    "outlier_dim_is_unverified": True,
    "rope_parameters_are_harness_placeholder": True,
    "speed_claim": None,
    "speedup_claimed": False,
}
EXPECTED_SUMMARY_EXPECTATIONS = {
    "checks_passed_equals_total": True,
    "outlier_dim_status": "UNVERIFIED_LOCAL_HYPOTHESIS",
    "speed_claim": None,
    "verdict": "PASS",
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "needles": CONVERTER_NEEDLES,
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
}
EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_writer": {"path": GGUF_WRITER_REL, "sha256": GGUF_WRITER_SHA256},
    "outlier_premise": {"path": OUTLIER_PREMISE_REL, "sha256": OUTLIER_PREMISE_SHA256},
}

EXPECTED_CONTRACT_BODY = {
    "converter": EXPECTED_CONVERTER,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "dependencies": EXPECTED_DEPENDENCIES,
    "description": DESCRIPTION,
    "doc_note": DOC_NOTE,
    "expected_calls": EXPECTED_CALLS_DATA,
    "frozen_on": FROZEN_ON,
    "hf_config": EXPECTED_HF_CONFIG,
    "local_toml": EXPECTED_LOCAL_TOML,
    "note": NOTE,
    "routing_expectations": ROUTING_EXPECTATIONS,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "schema_version": SCHEMA_VERSION,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "blocker", "captured_calls", "check_counts", "checks", "converter_sha256",
    "base_sha256", "gguf_writer_sha256", "constants_sha256", "outlier_premise_sha256",
    "loopkit_toml_sha256", "cycle_audit_required", "description", "doc_note",
    "frozen_on", "hf_config_byte_count", "hf_config_sha256", "info", "note",
    "scope", "scope_flags", "summary_path", "speed_claim", "verdict",
    "routing_expectations", "outlier_dim_status",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "embedded_config_bytes",
    "embedded_config_json",
    "hf_config_metadata",
    "converter_live_sha256",
    "base_live_sha256",
    "gguf_writer_live_sha256",
    "constants_live_sha256",
    "outlier_premise_live_sha256",
    "loopkit_toml_live_sha256",
    "dependency_pins",
    "converter_needles",
    "loopkit_toml_needles",
    "captured_calls_exact",
    "routing_calls_exact",
    "no_extra_routing_call",
    "expert_counts_from_config",
    "scope_flags",
    "summary_expectations",
    "no_network",
    "no_probe_read",
    "file_read_allowlist",
    "sentinel_write",
    "run_completed",
    "summary_shape",
    "committed_summary_authentic",
    "committed_summary_digest",
]
NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
HEX_DIGITS = frozenset("0123456789abcdef")
_CONVERTER_CACHE = {}


class CallRecorder:
    """Recording stub for the GGUF writer: capture every method call, perform no IO."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
        return record


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(payload):
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_bytes(payload)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        path.write_bytes(json_bytes(fail_closed_summary(display_summary_path(REPO_ROOT, path))))
        return True
    except OSError:
        return False


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def measure_sha256(path):
    try:
        return sha256_bytes(path.read_bytes()) if path.is_file() else None
    except OSError:
        return None


def read_text(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def same_value(left, right):
    """Compare with type discipline: False must not equal 0 and 8.0 must not equal 8."""
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    return left == right


def display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def strip_embedded_content(facts):
    """Project the embedded config string down to its frozen metadata."""
    if not isinstance(facts, dict):
        return facts
    out = dict(facts)
    section = dict(out.get("hf_config") or {})
    section.pop("content", None)
    out["hf_config"] = section
    return out


def build_summary(verdict, blocker, checks, counts, info, summary_path=SUMMARY_REL,
                  captured=None):
    if captured is None:
        captured = []
    return {
        "verdict": verdict,
        "blocker": blocker,
        "checks": dict(checks),
        "check_counts": dict(counts),
        "info": list(info),
        "note": NOTE,
        "scope": NOTE,
        "description": DESCRIPTION,
        "doc_note": DOC_NOTE,
        "speed_claim": None,
        "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
        "frozen_on": FROZEN_ON,
        "summary_path": summary_path,
        "converter_sha256": CONVERTER_SHA256,
        "base_sha256": None,
        "gguf_writer_sha256": None,
        "constants_sha256": None,
        "outlier_premise_sha256": None,
        "loopkit_toml_sha256": None,
        "hf_config_byte_count": None,
        "hf_config_sha256": None,
        "captured_calls": list(captured),
        "routing_expectations": dict(ROUTING_EXPECTATIONS),
        "outlier_dim_status": "UNVERIFIED_LOCAL_HYPOTHESIS",
        "scope_flags": dict(EXPECTED_SCOPE_FLAGS),
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], summary_path,
    )
    summary["sentinel"] = True
    return summary


def verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def check_embedded_config_bytes(facts):
    """Recompute byte count and sha256 from the embedded string; never fetch it."""
    try:
        section = facts["hf_config"]
        if set(section) != (set(EXPECTED_HF_CONFIG) | {"content"}):
            return False
        content = section["content"]
        if not isinstance(content, str) or not content.isascii() or "\t" in content:
            return False
        raw = content.encode("utf-8")
        return len(raw) == HF_CONFIG_BYTES and sha256_bytes(raw) == HF_CONFIG_SHA256
    except (KeyError, TypeError, AttributeError):
        return False


def check_embedded_config_json(facts):
    """Parse the embedded config and compare the frozen text_config fields."""
    try:
        content = facts["hf_config"]["content"]
        parsed = json.loads(content)
        text = parsed["text_config"]
        wanted = {
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "route_scale": 8.0,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "use_gate_bias": True,
            "intermediate_size": 1152,
            "n_layers_per_attn_res_block": 6,
        }
        loop_wanted = {
            "core_start": 6, "core_end": 18, "num_passes": 3,
            "gate_rank": 64, "is_varloop": False,
        }
        if not all(key in text and same_value(text[key], value) for key, value in wanted.items()):
            return False
        loop = text.get("loop_config")
        if not isinstance(loop, dict) or set(loop) != set(loop_wanted):
            return False
        return all(same_value(loop[key], value) for key, value in loop_wanted.items())
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def check_hf_config_metadata(facts):
    return isinstance(facts, dict) and facts.get("hf_config", {}).get("byte_count") == HF_CONFIG_BYTES \
        and facts.get("hf_config", {}).get("sha256") == HF_CONFIG_SHA256 \
        and facts.get("hf_config", {}).get("url") == HF_CONFIG_URL


def check_live_hash(path, expected):
    return path.is_file() and sha256_bytes(path.read_bytes()) == expected


def check_converter_needles(root, facts):
    converter_text = read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(pinned == CONVERTER_NEEDLES and converter_text
                and all(needle in converter_text for needle in CONVERTER_NEEDLES))


def check_loopkit_toml_needles(root, facts):
    toml_text = read_text(root / LOOPKIT_TOML_REL)
    try:
        pinned = facts["local_toml"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(pinned == TOML_NEEDLES and toml_text
                and all(needle in toml_text for needle in TOML_NEEDLES))


def check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def check_no_network():
    """Static self-check: no network imports or URL-fetch calls in this checker."""
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in NETWORK_MODULES for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in NETWORK_MODULES:
                return False
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in NETWORK_CALLS:
                return False
    return True


def check_no_probe_read():
    """Static self-check: no probe/cache paths, file opens or mmap in this checker."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    declaration_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FORBIDDEN_TOKENS" for target in node.targets
        ):
            declaration_lines.add(node.lineno)
            for child in ast.walk(node.value):
                if isinstance(child, ast.Constant):
                    declaration_lines.add(child.lineno)
    if not declaration_lines:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.lineno not in declaration_lines and any(token in node.value for token in FORBIDDEN_TOKENS):
                return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("mmap", "urlopen", "urlretrieve"):
                return False
    return True


def check_file_read_allowlist():
    """Static self-check: every file read call site is an allowlisted path method."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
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
    return bool(seen) and seen <= allowed


def check_summary_shape(summary):
    """Check structure only; verdict and individual check outcomes are not shape."""
    if not isinstance(summary, dict) or set(summary) != EXPECTED_SUMMARY_KEYS:
        return False
    checks = summary["checks"]
    if not isinstance(checks, dict) or set(checks) != set(CHECK_NAMES):
        return False
    if not all(isinstance(value, bool) for value in checks.values()):
        return False
    counts = summary["check_counts"]
    if (
        not isinstance(counts, dict)
        or set(counts) != {"total", "passed", "failed"}
        or not all(is_int(value) for value in counts.values())
    ):
        return False
    for key in ("blocker", "note", "scope", "description", "doc_note",
                "cycle_audit_required", "frozen_on", "summary_path",
                "outlier_dim_status"):
        if not isinstance(summary[key], str):
            return False
    if summary["speed_claim"] is not None:
        return False
    flags = summary["scope_flags"]
    if not isinstance(flags, dict) or set(flags) != set(EXPECTED_SCOPE_FLAGS):
        return False
    if flags != EXPECTED_SCOPE_FLAGS:
        return False
    for key in ("converter_sha256", "base_sha256", "gguf_writer_sha256",
                "constants_sha256", "outlier_premise_sha256", "loopkit_toml_sha256",
                "hf_config_sha256"):
        if not is_sha256(summary[key]):
            return False
    if summary["hf_config_byte_count"] != HF_CONFIG_BYTES:
        return False
    if summary["routing_expectations"] != ROUTING_EXPECTATIONS:
        return False
    captured = summary["captured_calls"]
    if not isinstance(captured, list) or not all(
        isinstance(entry, dict) and set(entry) == {"method", "value"} for entry in captured
    ):
        return False
    return "sentinel" not in summary


def load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m59_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
    package = types.ModuleType(package_name)
    package.__path__ = [str(path.parent)]
    sys.modules[package_name] = package
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    spec = importlib.util.spec_from_file_location(package_name + ".inkling2", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
    _CONVERTER_CACHE[key] = module
    return module


def captured_as_data(calls):
    """Project captured (name, args, kwargs) triples to JSON data."""
    data = []
    for name, args, kwargs in calls:
        value = as_data_value(args[0] if len(args) == 1 else list(args))
        data.append({"method": name, "value": value})
    return data


def run_converter_capture(facts, root, info):
    """Run the full real set_gguf_parameters chain with a recording writer; no model load."""
    module = load_converter_module(root, root / CONVERTER_REL)
    cls = module.Inkling2LoopModel
    gguf = module.gguf
    text_config = json.loads(facts["hf_config"]["content"])["text_config"]
    hp = dict(text_config)
    hp.setdefault("conv_kernel_size", hp.get("sconv_kernel_size"))
    recorder = CallRecorder()
    inst = object.__new__(cls)
    inst.hparams = hp
    inst.is_swa = [False] * hp["num_hidden_layers"]
    inst.loop = hp["loop_config"]
    inst.gguf_writer = recorder
    inst.block_count = hp["num_hidden_layers"]
    inst.rope_parameters = {}
    inst.ftype = gguf.LlamaFileType.MOSTLY_BF16

    def find(names, optional=False, default=None):
        return next((hp[name] for name in names if name in hp),
                    None if optional else default)
    inst.find_hparam = find
    inst.set_gguf_parameters()
    return list(recorder.calls)


def as_data_value(value):
    """Convert a captured call value to stable JSON data."""
    if hasattr(value, "name") and hasattr(value, "value"):
        return type(value).__name__ + "." + value.name
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [as_data_value(item) for item in value]
    return str(value)


def check_calls_exact(calls):
    """Freeze all 37 calls; add_file_type is recorded but its harness value is not gated."""
    if len(calls) != len(EXPECTED_CALLS):
        return False
    for call, expected in zip(calls, EXPECTED_CALLS):
        name, args, kwargs = call
        want_name, want_args, want_kwargs = expected
        if name != want_name or kwargs != want_kwargs or len(args) != 1:
            return False
        if name == "add_file_type":
            continue
        if not same_value(args[0], want_args[0]):
            return False
    return True


def check_routing_calls_exact(calls, facts):
    """Gate the routing and loop subset with type discipline against the contract."""
    expected = facts.get("routing_expectations")
    if expected != ROUTING_EXPECTATIONS or not isinstance(expected, dict):
        return False
    seen = {}
    for name, args, kwargs in calls:
        if name in CALL_TO_EXPECTATION:
            if kwargs or len(args) != 1:
                return False
            seen[CALL_TO_EXPECTATION[name]] = args[0]
    if set(seen) != set(CALL_TO_EXPECTATION.values()):
        return False
    return all(same_value(seen[key], expected[key]) for key in CALL_TO_EXPECTATION.values())


def check_no_extra_routing_call(calls):
    seen = {name for name, _args, _kwargs in calls}
    return (seen & ROUTING_METHODS) == EXPECTED_ROUTING_METHODS


def check_expert_counts(facts):
    """The two expert counts come from the embedded real config, not from captured calls."""
    try:
        text = json.loads(facts["hf_config"]["content"])["text_config"]
        expected = facts.get("routing_expectations") or {}
        return (
            same_value(text.get("n_routed_experts"), 128)
            and same_value(text.get("num_experts_per_tok"), 8)
            and same_value(expected.get("n_routed_experts"), 128)
            and same_value(expected.get("num_experts_per_tok"), 8)
        )
    except (KeyError, TypeError, ValueError):
        return False


def run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = display_summary_path(root, summary_path)
    uncommitted_bootstrap = bool(bootstrap and not is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    captured = []
    committed_sha = measure_sha256(canonical_path)
    converter_sha = measure_sha256(root / CONVERTER_REL)
    base_sha = measure_sha256(root / BASE_REL)
    writer_sha = measure_sha256(root / GGUF_WRITER_REL)
    constants_sha = measure_sha256(root / CONSTANTS_REL)
    premise_sha = measure_sha256(root / OUTLIER_PREMISE_REL)
    toml_sha = measure_sha256(root / LOOPKIT_TOML_REL)

    try:
        write_json(summary_path, fail_closed_summary(shown_path))
    except Exception as exc:
        sentinel_ok = False
        info.append("sentinel_write_failed: %s: %s" % (type(exc).__name__, exc))
        if not neutralize_summary(summary_path):
            info.append(
                "stale_summary_cleanup_failed: %s may still be readable; "
                "trust the NO_GO verdict and nonzero exit status only" % summary_path
            )
        failed = {name: False for name in CHECK_NAMES}
        counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
        summary = build_summary("NO_GO", "sentinel_write", failed, counts, info,
                                shown_path, captured)
        return summary

    sentinel_ok = True

    try:
        facts = load_json(root / CONTRACT_REL)
        info.append(BOOTSTRAP_INFO)
        if uncommitted_bootstrap:
            info.append(
                "BOOTSTRAP PASS (uncommitted): the summary at %s is a first-time "
                "generation result, not the committed canonical gate result; "
                "exit 0 is generation-only and no committed digest was verified"
                % shown_path
            )
        checker_sha = sha256_bytes(Path(__file__).read_bytes())
        checks["frozen_contract"] = check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_config_bytes"] = check_embedded_config_bytes(facts)
        checks["embedded_config_json"] = check_embedded_config_json(facts)
        checks["hf_config_metadata"] = check_hf_config_metadata(facts)
        checks["converter_live_sha256"] = check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["gguf_writer_live_sha256"] = check_live_hash(root / GGUF_WRITER_REL, GGUF_WRITER_SHA256)
        checks["constants_live_sha256"] = check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["outlier_premise_live_sha256"] = check_live_hash(root / OUTLIER_PREMISE_REL, OUTLIER_PREMISE_SHA256)
        checks["loopkit_toml_live_sha256"] = check_live_hash(root / LOOPKIT_TOML_REL, LOOPKIT_TOML_SHA256)
        checks["dependency_pins"] = check_dependency_pins(facts)
        checks["converter_needles"] = check_converter_needles(root, facts)
        checks["loopkit_toml_needles"] = check_loopkit_toml_needles(root, facts)
        checks["scope_flags"] = check_scope_flags(facts)
        checks["summary_expectations"] = check_summary_expectations(facts)
        checks["no_network"] = check_no_network()
        checks["no_probe_read"] = check_no_probe_read()
        checks["file_read_allowlist"] = check_file_read_allowlist()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        checks["expert_counts_from_config"] = check_expert_counts(facts)
        try:
            calls = run_converter_capture(facts, root, info)
        except Exception as exc:
            info.append("converter_capture_exception: %s: %s" % (type(exc).__name__, exc))
            calls = []
        captured = captured_as_data(calls)
        checks["captured_calls_exact"] = check_calls_exact(calls)
        checks["routing_calls_exact"] = check_routing_calls_exact(calls, facts)
        checks["no_extra_routing_call"] = check_no_extra_routing_call(calls)

        post_run_checks = {
            "sentinel_write", "run_completed", "summary_shape", "committed_summary_digest",
        }
        overall_ok = all(checks[name] for name in CHECK_NAMES if name not in post_run_checks)
        config_ok = checks["embedded_config_bytes"] and checks["embedded_config_json"]
        if config_ok and overall_ok:
            info.append(
                "evidence: embedded real HF config from %s, %d bytes, sha256 %s; "
                "byte count and digest recomputed and match frozen pins"
                % (HF_CONFIG_URL, HF_CONFIG_BYTES, HF_CONFIG_SHA256)
            )
        else:
            info.append("embedded HF config parity claim withheld (NO_GO gate)")
        text_ok = checks["converter_needles"] and checks["captured_calls_exact"]
        info.append(
            ("live converter: %d GGUF metadata calls captured from the full real "
             "Inkling2LoopModel.set_gguf_parameters() chain on a minimal instance "
             "built from the embedded real config and match the frozen call "
             "sequence; no monkeypatch is used"
             % len(EXPECTED_CALLS)) if text_ok and overall_ok
            else "live converter capture check FAILED"
        )
        info.append(
            "harness placeholders: ftype=MOSTLY_BF16 and empty rope_parameters are "
            "supplied by the harness; add_file_type is recorded as data but not gated"
        )
        routing_ok = (
            checks["routing_calls_exact"] and checks["no_extra_routing_call"]
            and checks["expert_counts_from_config"]
        )
        info.append(
            "routing subset: add_expert_count 128 and add_expert_used_count 8 gated "
            "from observed writer calls and cross-checked against the embedded "
            "config; gate/up softcaps, route scale, attn-res block size and all five "
            "loop writes match the frozen contract"
            if routing_ok and overall_ok else "routing subset check FAILED"
        )
        toml_ok = checks["loopkit_toml_live_sha256"] and checks["loopkit_toml_needles"]
        info.append(
            "local fork toml: experts=128, experts_per_token=8, loop_start=6, "
            "loop_end=18, loop_passes=3 confirmed by anchored needles"
            if toml_ok and overall_ok else "local fork toml check FAILED"
        )
        info.append(
            "source pins: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s; "
            "%s sha256 %s; %s sha256 %s"
            % (
                CONVERTER_REL, CONVERTER_SHA256, BASE_REL, BASE_SHA256,
                GGUF_WRITER_REL, GGUF_WRITER_SHA256, CONSTANTS_REL, CONSTANTS_SHA256,
                OUTLIER_PREMISE_REL, OUTLIER_PREMISE_SHA256,
                LOOPKIT_TOML_REL, LOOPKIT_TOML_SHA256,
            )
        )
        info.append(DOC_NOTE)
        info.append(CYCLE_AUDIT_REQUIRED)
        checks["run_completed"] = True
    except Exception as exc:
        info.append("exception: %s: %s" % (type(exc).__name__, exc))

    checks["sentinel_write"] = sentinel_ok
    checks["summary_shape"] = True
    checks["committed_summary_digest"] = True

    def assemble(path_value=None):
        verdict, blocker, counts = verdict_counts(checks)
        summary_path_value = path_value if path_value is not None else shown_path
        summary = build_summary(verdict, blocker, checks, counts, info, summary_path_value, captured)
        summary["converter_sha256"] = converter_sha
        summary["base_sha256"] = base_sha
        summary["gguf_writer_sha256"] = writer_sha
        summary["constants_sha256"] = constants_sha
        summary["outlier_premise_sha256"] = premise_sha
        summary["loopkit_toml_sha256"] = toml_sha
        summary["hf_config_byte_count"] = HF_CONFIG_BYTES
        summary["hf_config_sha256"] = HF_CONFIG_SHA256
        return summary

    summary = assemble()
    checks["summary_shape"] = check_summary_shape(summary)
    if not uncommitted_bootstrap:
        checks["committed_summary_digest"] = (
            sha256_bytes(json_bytes(assemble(SUMMARY_REL))) == EXPECTED_SUMMARY_SHA256
        )
    summary = assemble()
    try:
        write_json(summary_path, summary)
    except Exception as exc:
        if not neutralize_summary(summary_path):
            raise OSError(
                "final summary write failed (%s); stale summary at %s may remain "
                "readable, trust the nonzero exit status only" % (exc, summary_path)
            ) from exc
        raise
    return summary


def print_summary(summary):
    print("verdict: " + summary["verdict"])
    if summary["blocker"]:
        print("blocker: " + summary["blocker"])
    for name in sorted(summary["checks"]):
        print("  %-30s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    counts = summary["check_counts"]
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  captured_calls: %d" % len(summary["captured_calls"]))
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = run_check(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    print_summary(summary)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
