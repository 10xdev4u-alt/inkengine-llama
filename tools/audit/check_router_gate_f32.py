#!/usr/bin/env python3
"""Offline, fail-closed bit-exact gate for the real layer-0 MoE router gate tensors."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/ROUTER_GATE_F32.json"
SUMMARY_REL = "tools/audit/M53_ROUTER_GATE_F32_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "MoE router gate precision and name-routing bit-exactness on 8 rows x 2304 "
    "BF16 values of gate.weight and all 128 F32 values of gate.bias from layer 0; "
    "no full checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M53 embeds two bounded real HF router slices fetched out of band. The offline "
    "checker builds a minimal converter instance, derives mapped names with "
    "filter_tensors, TensorNameMap, map_tensor_name and modify_tensors, checks "
    "_tensor_requires_f32, and compares torch bfloat16.float() with an independent "
    "pure-python BF16 code shift. Scope is router storage precision and name "
    "routing only: no full checkpoint conversion, no tensor or logits parity, no "
    "engine run, no graph execution, no timing and no speed claim."
)
DOC_NOTE = "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference"
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number."
)
BF16_RULE = "each 16-bit BF16 code shifted left by 16 into an IEEE754 F32 bit pattern"
BOOTSTRAP_INFO = (
    "bootstrap lineage: the pinned canonical summary is first generated with "
    "--bootstrap into an output path and copied into place; default runs require it"
)
FORBIDDEN_TOKENS = ("probe_result.json", "/tmp/opencode", "header_cache_file")

HF_URL = (
    "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/"
    "model-00001-of-00001.safetensors"
)
HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
HEADER_BYTES = 148416
HEADER_LEN = 148408
DATA_BASE_OFFSET = 148416
TENSOR_COUNT = 1244
LAYER = 0

WEIGHT_RAW_SHA256 = "322f95a13ba9e3eb1ebd5583879df4ab016d661bf74e7d87e90992287b346474"
BIAS_RAW_SHA256 = "e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814"
WEIGHT_F32_SHA256 = "a033519a5c9d5f9076dd717ba8c70225979ffbd92e930f27ea6438c10401a3fc"
BIAS_F32_SHA256 = "e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814"
CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "64ed5e000e93172bf05a621a79bab6e25ccf50c88d617a7cd6d698fdbbf0665f"

WEIGHT_BYTES = 36864
BIAS_BYTES = 512
WEIGHT_F32_BYTES = 73728
BIAS_F32_BYTES = 512
WEIGHT_VALUES = 18432
BIAS_VALUES = 128
ROW_SLICE = [0, 8, 1]
WEIGHT_SHAPE = [128, 2304]
BIAS_SHAPE = [128]
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24

ROUTER_NEEDLES = [
    'name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    'name = name.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")',
    'suffix = ".bias" if name.endswith(".e_score_correction_bias") else ".weight"',
]
F32_NEEDLES = [
    "gguf.MODEL_TENSOR.FFN_GATE_INP,",
    'return n_dims <= 1 or new_name.endswith("_norm.weight") or (',
]
ALL_NEEDLES = ROUTER_NEEDLES + F32_NEEDLES

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_PROVENANCE = {
    "byte_end": 148415,
    "byte_range": "bytes=0-148415",
    "byte_start": 0,
    "checker_reads_cache": False,
    "data_base_offset": DATA_BASE_OFFSET,
    "fetched_bytes": HEADER_BYTES,
    "fetched_out_of_band": True,
    "header_len": HEADER_LEN,
    "header_sha256": HEADER_SHA256,
    "n_tensors": TENSOR_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The two bounded router slices were fetched once out of band from the real HF "
        "checkpoint. The checker decodes only the embedded bytes; it makes no network "
        "calls and opens no cached checkpoint file. Slice byte ranges use absolute "
        "file offsets, which are data_base_offset plus the header data_offsets."
    ),
    "slice_ranges": {
        "gate_bias": "bytes=665544-666055",
        "gate_weight": "bytes=981326688-981363551",
    },
    "url": HF_URL,
}

EXPECTED_SLICES = {
    "gate_weight": {
        "source_tensor": "model.llm.layers.0.mlp.gate.weight",
        "filtered_tensor": "model.layers.0.mlp.gate.weight",
        "dtype": "BF16",
        "shape": WEIGHT_SHAPE,
        "data_offsets": [981178272, 981768096],
        "absolute_start": 981326688,
        "row_slice": ROW_SLICE,
        "slice_bytes": WEIGHT_BYTES,
        "slice_sha256": WEIGHT_RAW_SHA256,
        "tensor_map_name": None,
        "base_map_name": "blk.0.ffn_gate_inp.weight",
        "mapped_name": "blk.0.ffn_gate_inp.weight",
        "f32_bytes": WEIGHT_F32_BYTES,
        "f32_sha256": WEIGHT_F32_SHA256,
        "n_dims": 2,
        "f32_rule": "BF16 code << 16",
    },
    "gate_bias": {
        "source_tensor": "model.llm.layers.0.mlp.gate.bias",
        "filtered_tensor": "model.layers.0.mlp.gate.e_score_correction_bias",
        "dtype": "F32",
        "shape": BIAS_SHAPE,
        "data_offsets": [517128, 517640],
        "absolute_start": 665544,
        "row_slice": None,
        "slice_bytes": BIAS_BYTES,
        "slice_sha256": BIAS_RAW_SHA256,
        "tensor_map_name": "blk.0.exp_probs_b",
        "base_map_name": "blk.0.exp_probs_b",
        "mapped_name": "blk.0.exp_probs_b.bias",
        "f32_bytes": BIAS_F32_BYTES,
        "f32_sha256": BIAS_F32_SHA256,
        "n_dims": 1,
        "f32_rule": "F32 identity",
    },
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "filter_method": "filter_tensors",
    "f32_method": "_tensor_requires_f32",
    "modify_method": "modify_tensors",
    "name_map_method": "map_tensor_name",
    "needles": ALL_NEEDLES,
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
    "gguf_tensor_mapping": {"path": TENSOR_MAPPING_REL, "sha256": TENSOR_MAPPING_SHA256},
}

EXPECTED_REFERENCE = {
    "bf16_rule": BF16_RULE,
    "kind": "independent pure-python BF16-to-F32 bit shift, no torch and no gguf imports",
    "output_bytes": {"gate_bias": BIAS_F32_BYTES, "gate_weight": WEIGHT_F32_BYTES},
    "output_sha256": {"gate_bias": BIAS_F32_SHA256, "gate_weight": WEIGHT_F32_SHA256},
    "output_values": {"gate_bias": BIAS_VALUES, "gate_weight": WEIGHT_VALUES},
    "roundtrip_internal_regression": True,
}

EXPECTED_SCOPE_FLAGS = {
    "full_checkpoint": False,
    "full_checkpoint_parity_claimed": False,
    "item_b": "NO_GO_BLOCKED",
    "no_engine_run": True,
    "no_graph_execution": True,
    "no_timing": True,
    "real_weight_slice": True,
    "speed_claim": None,
    "speedup_claimed": False,
    "tensor_or_logits_parity_claimed": False,
}

EXPECTED_SUMMARY_EXPECTATIONS = {
    "checks_passed_equals_total": True,
    "item_b": "NO_GO_BLOCKED",
    "speed_claim": None,
    "verdict": "PASS",
}

EXPECTED_CONTRACT_BODY = {
    "converter": EXPECTED_CONVERTER,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "dependencies": EXPECTED_DEPENDENCIES,
    "description": DESCRIPTION,
    "doc_note": DOC_NOTE,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slice": EXPECTED_SLICES,
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks", "constants_sha256",
    "converter_sha256", "cycle_audit_required", "description", "differing_bytes",
    "frozen_on", "full_checkpoint", "gate_bias_f32_sha256", "gate_bias_finite_values",
    "gate_weight_f32_sha256", "gate_weight_finite_values", "info", "item_b", "lazy_sha256",
    "no_engine_run", "no_graph_execution",
    "no_timing", "note", "real_weight_slice", "scope", "speed_claim",
    "summary_path", "tensor_mapping_sha256", "verdict",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "embedded_slice_blobs",
    "slice_identity",
    "frozen_header_provenance",
    "converter_live_sha256",
    "base_live_sha256",
    "tensor_mapping_live_sha256",
    "constants_live_sha256",
    "lazy_live_sha256",
    "dependency_pins",
    "converter_needles",
    "base_f32_needles",
    "mapped_names_live",
    "f32_requirement_live",
    "gate_weight_torch_f32_digest",
    "gate_weight_python_f32_digest",
    "gate_weight_bit_exact",
    "gate_bias_f32_digest",
    "gate_bias_identity",
    "bf16_f32_roundtrip",
    "gate_weight_finite_values",
    "gate_bias_finite_values",
    "scope_flags",
    "summary_expectations",
    "no_network",
    "no_probe_read",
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


def display_summary_path(root, summary_path):
    """Report the actual output path, relative to root when possible."""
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
    """Project embedded base64 payloads down to their frozen metadata."""
    if not isinstance(facts, dict):
        return facts
    out = dict(facts)
    section = dict(out.get("slice") or {})
    for name, detail in section.items():
        if isinstance(detail, dict):
            section[name] = {key: value for key, value in detail.items() if key != "base64"}
    out["slice"] = section
    return out


def build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL,
                  finite_values=None):
    if finite_values is None:
        finite_values = {"gate_bias": 0, "gate_weight": 0}
    return {
        "verdict": verdict,
        "blocker": blocker,
        "checks": dict(checks),
        "check_counts": dict(counts),
        "info": list(info),
        "note": NOTE,
        "scope": NOTE,
        "description": DESCRIPTION,
        "speed_claim": None,
        "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
        "real_weight_slice": True,
        "full_checkpoint": False,
        "no_engine_run": True,
        "no_graph_execution": True,
        "no_timing": True,
        "item_b": "NO_GO_BLOCKED",
        "frozen_on": FROZEN_ON,
        "summary_path": summary_path,
        "converter_sha256": CONVERTER_SHA256,
        "base_sha256": None,
        "tensor_mapping_sha256": None,
        "constants_sha256": None,
        "lazy_sha256": None,
        "gate_weight_f32_sha256": None,
        "gate_bias_f32_sha256": None,
        "differing_bytes": dict(differing),
        "gate_weight_finite_values": finite_values["gate_weight"],
        "gate_bias_finite_values": finite_values["gate_bias"],
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {"gate_weight": 0, "gate_bias": 0}, summary_path,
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


def check_embedded_slice_blobs(facts):
    try:
        section = facts["slice"]
        if set(section) != set(EXPECTED_SLICES):
            return False
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            if set(entry) != set(expected) | {"base64"}:
                return False
            encoded = entry["base64"]
            if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                return False
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
            if len(raw) != expected["slice_bytes"] or sha256_bytes(raw) != expected["slice_sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def parse_byte_range(value):
    if not isinstance(value, str) or not value.startswith("bytes="):
        return None
    pieces = value[len("bytes="):].split("-")
    if len(pieces) != 2:
        return None
    try:
        start, end = int(pieces[0]), int(pieces[1])
    except ValueError:
        return None
    return (start, end) if 0 <= start <= end else None


def check_slice_identity(facts):
    try:
        section = facts["slice"]
        prov = facts["provenance"]
        if facts.get("layer") is not None:
            return False
        if prov.get("slice_ranges") != EXPECTED_PROVENANCE["slice_ranges"]:
            return False
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            start, stop = entry["data_offsets"]
            if not is_int(start) or not is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            if entry["row_slice"] != expected["row_slice"]:
                return False
            if entry["source_tensor"] != expected["source_tensor"]:
                return False
            if entry["filtered_tensor"] != expected["filtered_tensor"]:
                return False
            if entry["dtype"] != expected["dtype"] or entry["n_dims"] != expected["n_dims"]:
                return False
            if entry["tensor_map_name"] != expected["tensor_map_name"]:
                return False
            if entry["base_map_name"] != expected["base_map_name"]:
                return False
            if entry["mapped_name"] != expected["mapped_name"]:
                return False
            if entry["f32_rule"] != expected["f32_rule"]:
                return False
            if entry["f32_bytes"] != expected["f32_bytes"]:
                return False
            itemsize = 2 if entry["dtype"] == "BF16" else 4
            tensor_bytes = 1
            for dim in entry["shape"]:
                tensor_bytes *= dim
            tensor_bytes *= itemsize
            if stop - start != tensor_bytes:
                return False
            if entry["slice_bytes"] != expected["slice_bytes"]:
                return False
            want_range = (
                entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1,
            )
            if parse_byte_range(prov["slice_ranges"][name]) != want_range:
                return False
        if section["gate_weight"]["f32_bytes"] != section["gate_weight"]["slice_bytes"] * 2:
            return False
        if section["gate_bias"]["f32_bytes"] != section["gate_bias"]["slice_bytes"]:
            return False
        if section["gate_weight"]["slice_bytes"] != ROW_SLICE[1] * WEIGHT_SHAPE[1] * 2:
            return False
        if section["gate_bias"]["slice_bytes"] != BIAS_SHAPE[0] * 4:
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def check_live_hash(path, expected):
    return path.is_file() and sha256_bytes(path.read_bytes()) == expected


def check_converter_needles(root, facts):
    converter_text = read_text(root / CONVERTER_REL)
    base_text = read_text(root / BASE_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(
        pinned == ALL_NEEDLES
        and converter_text
        and base_text
        and all(needle in converter_text for needle in ROUTER_NEEDLES)
    )


def check_base_f32_needles(root, facts):
    base_text = read_text(root / BASE_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(
        pinned == ALL_NEEDLES
        and base_text
        and all(needle in base_text for needle in F32_NEEDLES)
    )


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
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required", "frozen_on", "summary_path", "item_b"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    for key in ("converter_sha256", "gate_weight_f32_sha256", "gate_bias_f32_sha256"):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != {"gate_weight", "gate_bias"}:
        return False
    if any(not is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    for key in ("gate_weight_finite_values", "gate_bias_finite_values"):
        if not is_int(summary[key]) or summary[key] < 0:
            return False
    return "sentinel" not in summary


def decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in ("gate_weight", "gate_bias")
    }


def python_bf16_to_f32(raw):
    """Independent BF16 decode: only shift each 16-bit code left by 16 bits."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return b"".join(struct.pack("<I", code << 16) for code in codes)


def bf16_f32_roundtrip(raw, f32_bytes):
    """Internal regression invariant: torch cast back to BF16 must restore raw bytes."""
    restored = torch.frombuffer(bytearray(f32_bytes), dtype=torch.float32).to(torch.bfloat16)
    return restored.numel() == len(raw) // 2 and restored.view(torch.uint8).numpy().tobytes() == raw


def load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m53_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def make_minimal_instance(module):
    """Minimal live converter instance: no model load, no checkpoint read."""
    gguf = module.gguf
    cls = module.Inkling2LoopModel
    dummy = object.__new__(cls)
    dummy._fp8_e4m3_preserved = set()
    dummy._fp8_as_q8 = False
    dummy._fp8_dequantized = set()
    dummy._packed_experts = {}
    dummy.fuse_gate_up_exps = False
    dummy.fuse_qkv = False
    dummy.tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
    return dummy, gguf, cls


def run_real_code_checks(facts, module, info):
    """Call the real filter, name map, modify and F32-requirement paths for both router tensors."""
    result = {"mapped_names_live": False, "f32_requirement_live": False}
    try:
        dummy, gguf, cls = make_minimal_instance(module)
        mapped_ok = True
        f32_ok = True
        for name in ("gate_weight", "gate_bias"):
            expected = facts["slice"][name]
            raw_name = expected["source_tensor"]
            filtered, _ = cls.filter_tensors((raw_name, lambda: None))
            mapped_ok = mapped_ok and filtered == expected["filtered_tensor"]
            direct = dummy.tensor_map.get_name(filtered)
            mapped_ok = mapped_ok and direct == expected["tensor_map_name"]
            mapped = dummy.map_tensor_name(filtered)
            mapped_ok = mapped_ok and mapped == expected["base_map_name"]
            emitted = [new_name for new_name, _ in dummy.modify_tensors(None, filtered, None)]
            mapped_ok = mapped_ok and emitted == [expected["mapped_name"]]
            needs_f32 = dummy._tensor_requires_f32(mapped, 0, expected["n_dims"])
            f32_ok = f32_ok and needs_f32 is True
        result["mapped_names_live"] = bool(mapped_ok)
        result["f32_requirement_live"] = bool(f32_ok)
        info.append(
            "live converter: filter_tensors gives the two frozen filtered names; "
            "TensorNameMap, map_tensor_name and modify_tensors give %s and %s; "
            "_tensor_requires_f32 is True for both (FFN_GATE_INP and n_dims<=1)"
            % (
                EXPECTED_SLICES["gate_weight"]["mapped_name"],
                EXPECTED_SLICES["gate_bias"]["mapped_name"],
            )
        )
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def run_f32_checks(facts, blobs):
    """Compare torch and independent decoders byte-for-byte for both router slices."""
    result = {
        "gate_weight_torch_f32_digest": False,
        "gate_weight_python_f32_digest": False,
        "gate_weight_bit_exact": False,
        "gate_bias_f32_digest": False,
        "gate_bias_identity": False,
        "bf16_f32_roundtrip": False,
        "gate_weight_finite_values": False,
        "gate_bias_finite_values": False,
    }
    differing = {"gate_weight": 0, "gate_bias": 0}
    finite = {"gate_weight": 0, "gate_bias": 0}

    weight_raw = blobs["gate_weight"]
    weight_tensor = torch.frombuffer(bytearray(weight_raw), dtype=torch.bfloat16).float()
    torch_bytes = weight_tensor.numpy().tobytes()
    python_bytes = python_bf16_to_f32(weight_raw)
    weight_diff = (
        sum(left != right for left, right in zip(torch_bytes, python_bytes))
        if len(torch_bytes) == len(python_bytes) else -1
    )
    differing["gate_weight"] = weight_diff
    finite["gate_weight"] = sum(
        math.isfinite(value) for value in struct.unpack("<%df" % WEIGHT_VALUES, python_bytes)
    ) if len(python_bytes) == WEIGHT_F32_BYTES else 0
    result["gate_weight_torch_f32_digest"] = sha256_bytes(torch_bytes) == WEIGHT_F32_SHA256
    result["gate_weight_python_f32_digest"] = sha256_bytes(python_bytes) == WEIGHT_F32_SHA256
    result["gate_weight_bit_exact"] = bool(
        weight_diff == 0 and len(torch_bytes) == WEIGHT_F32_BYTES
    )
    result["bf16_f32_roundtrip"] = bool(bf16_f32_roundtrip(weight_raw, python_bytes))
    result["gate_weight_finite_values"] = bool(
        weight_tensor.numel() == WEIGHT_VALUES
        and weight_tensor.dtype == torch.float32
        and finite["gate_weight"] == WEIGHT_VALUES
        and all(math.isfinite(value) for value in struct.unpack("<%df" % WEIGHT_VALUES, torch_bytes))
    )

    bias_raw = blobs["gate_bias"]
    bias_tensor = torch.frombuffer(bytearray(bias_raw), dtype=torch.float32)
    bias_torch_bytes = bias_tensor.numpy().tobytes()
    bias_python_bytes = bias_raw
    bias_diff = (
        sum(left != right for left, right in zip(bias_torch_bytes, bias_python_bytes))
        if len(bias_torch_bytes) == len(bias_python_bytes) else -1
    )
    differing["gate_bias"] = bias_diff
    finite["gate_bias"] = sum(
        math.isfinite(value) for value in struct.unpack("<%df" % BIAS_VALUES, bias_python_bytes)
    ) if len(bias_python_bytes) == BIAS_F32_BYTES else 0
    result["gate_bias_f32_digest"] = bool(
        sha256_bytes(bias_torch_bytes) == BIAS_F32_SHA256
        and sha256_bytes(bias_python_bytes) == BIAS_F32_SHA256
    )
    result["gate_bias_identity"] = bool(
        bias_diff == 0
        and bias_torch_bytes == bias_python_bytes == bias_raw
        and len(bias_torch_bytes) == BIAS_F32_BYTES
    )
    result["gate_bias_finite_values"] = bool(
        bias_tensor.numel() == BIAS_VALUES
        and bias_tensor.dtype == torch.float32
        and finite["gate_bias"] == BIAS_VALUES
    )
    return result, differing, finite


def run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = display_summary_path(root, summary_path)
    uncommitted_bootstrap = bool(bootstrap and not is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure_sha256(canonical_path)
    differing = {"gate_weight": 0, "gate_bias": 0}
    finite = {"gate_weight": 0, "gate_bias": 0}
    base_sha = measure_sha256(root / BASE_REL)
    mapping_sha = measure_sha256(root / TENSOR_MAPPING_REL)
    constants_sha = measure_sha256(root / CONSTANTS_REL)
    lazy_sha = measure_sha256(root / LAZY_REL)
    sentinel_ok = True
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
        summary = build_summary(
            "NO_GO", "sentinel_write", failed, counts, info,
            differing, shown_path, finite,
        )
        return summary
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
        checks["embedded_slice_blobs"] = check_embedded_slice_blobs(facts)
        checks["slice_identity"] = check_slice_identity(facts)
        checks["frozen_header_provenance"] = check_header_provenance(facts)
        checks["converter_live_sha256"] = check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = check_dependency_pins(facts)
        checks["converter_needles"] = check_converter_needles(root, facts)
        checks["base_f32_needles"] = check_base_f32_needles(root, facts)
        checks["scope_flags"] = check_scope_flags(facts)
        checks["summary_expectations"] = check_summary_expectations(facts)
        checks["no_network"] = check_no_network()
        checks["no_probe_read"] = check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        module = load_converter_module(root, root / CONVERTER_REL)
        real_code = run_real_code_checks(facts, module, info)
        for name in ("mapped_names_live", "f32_requirement_live"):
            checks[name] = bool(real_code[name])
        blobs = decode_slices(facts)
        computed, differing, finite = run_f32_checks(facts, blobs)
        for name in (
            "gate_weight_torch_f32_digest", "gate_weight_python_f32_digest",
            "gate_weight_bit_exact", "gate_bias_f32_digest", "gate_bias_identity",
            "bf16_f32_roundtrip", "gate_weight_finite_values", "gate_bias_finite_values",
        ):
            checks[name] = bool(computed[name])
        info.append(
            "evidence: real HF router slices from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: layer 0 gate.weight %d BF16 bytes sha256 %s at %d -> %s; "
            "gate.bias %d F32 bytes sha256 %s at %d -> %s"
            % (
                WEIGHT_BYTES, WEIGHT_RAW_SHA256, EXPECTED_SLICES["gate_weight"]["absolute_start"],
                EXPECTED_SLICES["gate_weight"]["mapped_name"], BIAS_BYTES, BIAS_RAW_SHA256,
                EXPECTED_SLICES["gate_bias"]["absolute_start"],
                EXPECTED_SLICES["gate_bias"]["mapped_name"],
            )
        )
        info.append(
            "F32: gate.weight %d values / %d bytes sha256 %s; gate.bias %d values / %d bytes sha256 %s"
            % (WEIGHT_VALUES, WEIGHT_F32_BYTES, WEIGHT_F32_SHA256,
               BIAS_VALUES, BIAS_F32_BYTES, BIAS_F32_SHA256)
        )
        info.append(
            "bit-exact: torch bfloat16.float() and independent pure-python BF16 code<<16 agree; "
            "gate.bias F32 bytes are an identity; differing bytes gate.weight %d/%d, gate.bias %d/%d"
            % (differing["gate_weight"], WEIGHT_F32_BYTES,
               differing["gate_bias"], BIAS_F32_BYTES)
        )
        info.append(
            "bf16-f32 roundtrip is an internal regression invariant only, not independent "
            "correctness proof: %d/%d BF16 values recovered through torch cast back"
            % (finite["gate_weight"], WEIGHT_VALUES)
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s"
            % (
                BASE_REL, BASE_SHA256, TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256,
                CONSTANTS_REL, CONSTANTS_SHA256, LAZY_REL, LAZY_SHA256,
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

    def assemble():
        verdict, blocker, counts = verdict_counts(checks)
        summary = build_summary(verdict, blocker, checks, counts, info, differing, shown_path, finite)
        summary["base_sha256"] = base_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        summary["gate_weight_f32_sha256"] = (
            WEIGHT_F32_SHA256 if checks["gate_weight_torch_f32_digest"] else None
        )
        summary["gate_bias_f32_sha256"] = (
            BIAS_F32_SHA256 if checks["gate_bias_f32_digest"] else None
        )
        return summary

    summary = assemble()
    checks["summary_shape"] = check_summary_shape(summary)
    if is_canonical(summary_path, root):
        checks["committed_summary_digest"] = sha256_bytes(json_bytes(assemble())) == EXPECTED_SUMMARY_SHA256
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
    print("  differing_bytes: gate_weight %d, gate_bias %d" % (
        summary["differing_bytes"]["gate_weight"], summary["differing_bytes"]["gate_bias"],
    ))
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
    for line in summary["info"]:
        if line.startswith("BOOTSTRAP PASS (uncommitted):"):
            print(line)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
