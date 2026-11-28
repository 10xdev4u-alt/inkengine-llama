#!/usr/bin/env python3
"""Offline, fail-closed BF16->F32 gate for the layer 6 Q/K/V/FFN down controllers."""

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

import torch

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/CTRL_DOWN_F32.json"
SUMMARY_REL = "tools/audit/M56_CTRL_DOWN_F32_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "BF16 to F32 upcast bit-exactness on the leading 512 BF16 codes (1024 bytes) of "
    "the rank-64 down controllers of layer 6 for the attn (Q), K, V and FFN (mlp) "
    "streams; closes the *_ctrl_down.weight gap left out of M55; no full checkpoint, "
    "no engine run, no timing"
)

DESCRIPTION = (
    "M56 embeds four bounded real HF down-controller slices fetched out of band. "
    "The offline checker loads the real converter class, derives mapped names with "
    "filter_tensors and TensorNameMap, checks tensor_force_quant returns F32, and "
    "compares torch bfloat16.float() with an independent pure-python BF16 code "
    "shift. Scope is storage precision only: no full checkpoint conversion, no "
    "tensor or logits parity, no engine run, no graph execution, no timing and no "
    "speed claim."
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
LAYER = 6

ATTN_DOWN_RAW_SHA256 = "243811cd6ee85c9d6dd01b101db3bf22dee53e7c8992072616ef04a59b510199"
K_DOWN_RAW_SHA256 = "f4fd81b6094f2a350644d307c2f2d20084f05acebf3ffa12aecb4744d340c223"
V_DOWN_RAW_SHA256 = "0874f57e1921e174ce3e11e928c00134e71d6890df9054db2617f7fb8d79bd7f"
MLP_DOWN_RAW_SHA256 = "9c45c4aa69170b63684236cd052dd954d934111f9dfb2d288b29102aa2610078"
ATTN_DOWN_F32_SHA256 = "9ce869bca29695366b5444179285d6da8682facedcd6c141d6cea38ac32d5041"
K_DOWN_F32_SHA256 = "e991b5e68c4375dfd0bebbe636559d5cef7fabedc3b492c6a31d7dc2667dde2d"
V_DOWN_F32_SHA256 = "e615108c85b67ef776b079828f54595da2a8ce669917e9f954b3d28b8d5b6434"
MLP_DOWN_F32_SHA256 = "fee801063a8efc6eefdf736818cc30b592363ec9382885328c3e9328371ff857"

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "d9d3b7c61519cfedcd147022970385ea5a99629ab94ad0e9752ff3cdc7353e65"

SLICE_BYTES = 1024
F32_BYTES = 2048
VALUES_PER_SLICE = 512
ROW_SLICE = [0, 1, 1]
COLUMN_SLICE = [0, 512, 1]
SHAPE = [64, 4608]
TENSOR_BYTES = 589824
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
SLICE_NAMES = ["attn_down", "k_down", "mlp_down", "v_down"]
SLICE_F32_SHA256 = {
    "attn_down": ATTN_DOWN_F32_SHA256,
    "k_down": K_DOWN_F32_SHA256,
    "mlp_down": MLP_DOWN_F32_SHA256,
    "v_down": V_DOWN_F32_SHA256,
}

CONTROLLER_NEEDLES = [
    'name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        if new_name.endswith(("loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight")):',
    "            return gguf.GGMLQuantizationType.F32",
]

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_PROVENANCE = {
    "checker_reads_cache": False,
    "fetched_out_of_band": True,
    "network_access_in_checker": False,
    "note": (
        "The four bounded slices were fetched once out of band from the real HF "
        "checkpoint. The checker decodes only the embedded bytes; it makes no "
        "network calls and opens no cached checkpoint file."
    ),
    "source_url": HF_URL,
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "filter_method": "filter_tensors",
    "function": "tensor_force_quant",
    "needles": CONTROLLER_NEEDLES,
    "path": CONVERTER_REL,
    "quant_value": "F32",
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
    "output_bytes": F32_BYTES,
    "output_sha256": dict(SLICE_F32_SHA256),
    "output_values": VALUES_PER_SLICE,
    "roundtrip_internal_regression": True,
}

EXPECTED_SLICES = {
    "attn_down": {
        "absolute_start": 2109822816,
        "column_slice": COLUMN_SLICE,
        "data_offsets": [2109674400, 2110264224],
        "dtype": "BF16",
        "mapped_name": "blk.6.loop_q_ctrl_down.weight",
        "row_slice": ROW_SLICE,
        "shape": SHAPE,
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": ATTN_DOWN_RAW_SHA256,
        "source_tensor": "model.llm.layers.6.controllers.attn.down_weight",
    },
    "k_down": {
        "absolute_start": 2111002464,
        "column_slice": COLUMN_SLICE,
        "data_offsets": [2110854048, 2111443872],
        "dtype": "BF16",
        "mapped_name": "blk.6.loop_k_ctrl_down.weight",
        "row_slice": ROW_SLICE,
        "shape": SHAPE,
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": K_DOWN_RAW_SHA256,
        "source_tensor": "model.llm.layers.6.controllers.k.down_weight",
    },
    "mlp_down": {
        "absolute_start": 2112182112,
        "column_slice": COLUMN_SLICE,
        "data_offsets": [2112033696, 2112623520],
        "dtype": "BF16",
        "mapped_name": "blk.6.loop_ffn_ctrl_down.weight",
        "row_slice": ROW_SLICE,
        "shape": SHAPE,
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": MLP_DOWN_RAW_SHA256,
        "source_tensor": "model.llm.layers.6.controllers.mlp.down_weight",
    },
    "v_down": {
        "absolute_start": 2113361760,
        "column_slice": COLUMN_SLICE,
        "data_offsets": [2113213344, 2113803168],
        "dtype": "BF16",
        "mapped_name": "blk.6.loop_v_ctrl_down.weight",
        "row_slice": ROW_SLICE,
        "shape": SHAPE,
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": V_DOWN_RAW_SHA256,
        "source_tensor": "model.llm.layers.6.controllers.v.down_weight",
    },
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
    "layer": LAYER,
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
    "frozen_on", "full_checkpoint", "info", "item_b", "lazy_sha256",
    "no_engine_run", "no_graph_execution", "no_timing", "note",
    "real_weight_slice", "scope", "speed_claim", "summary_path",
    "tensor_mapping_sha256", "verdict",
} | {name + "_f32_sha256" for name in SLICE_NAMES}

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
    "mapped_names_live",
    "forced_quant_f32_live",
]
for _slice_name in SLICE_NAMES:
    CHECK_NAMES += [
        _slice_name + "_torch_f32_digest",
        _slice_name + "_python_f32_digest",
        _slice_name + "_bit_exact",
    ]
CHECK_NAMES += [
    "bf16_f32_roundtrip",
    "finite_values",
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


def down_load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def down_json_bytes(payload):
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def down_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = down_json_bytes(payload)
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


def down_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        path.write_bytes(down_json_bytes(down_fail_closed_summary(down_display_summary_path(REPO_ROOT, path))))
        return True
    except OSError:
        return False


def down_sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def down_measure_sha256(path):
    try:
        return down_sha256_bytes(path.read_bytes()) if path.is_file() else None
    except OSError:
        return None


def down_read_text(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def down_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def down_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def down_display_summary_path(root, summary_path):
    """Report the actual output path, relative to root when possible."""
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def down_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def down_strip_embedded_content(facts):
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


def down_build_summary(verdict, blocker, checks, counts, info, differing_bytes, summary_path=SUMMARY_REL):
    summary = {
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
        "differing_bytes": dict(differing_bytes),
    }
    for name in SLICE_NAMES:
        summary[name + "_f32_sha256"] = None
    return summary


def down_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = down_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {name: 0 for name in SLICE_NAMES}, summary_path,
    )
    summary["sentinel"] = True
    return summary


def down_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def down_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = down_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def down_check_embedded_slice_blobs(facts):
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
            if len(raw) != expected["slice_bytes"] or down_sha256_bytes(raw) != expected["slice_sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def down_check_slice_identity(facts):
    try:
        section = facts["slice"]
        if facts.get("layer") != LAYER:
            return False
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            start, stop = entry["data_offsets"]
            if not down_is_int(start) or not down_is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            if (
                entry["row_slice"] != ROW_SLICE
                or entry["column_slice"] != COLUMN_SLICE
                or entry["shape"] != SHAPE
            ):
                return False
            span = (ROW_SLICE[1] - ROW_SLICE[0]) * (COLUMN_SLICE[1] - COLUMN_SLICE[0]) * 2
            if entry["slice_bytes"] != span:
                return False
            if entry["dtype"] != "BF16":
                return False
        starts = [section[name]["data_offsets"][0] for name in SLICE_NAMES]
        if starts != sorted(set(starts)):
            return False
        for name in SLICE_NAMES:
            start, stop = section[name]["data_offsets"]
            if stop != start + TENSOR_BYTES:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def down_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
    )


def down_check_live_hash(path, expected):
    return path.is_file() and down_sha256_bytes(path.read_bytes()) == expected


def down_check_converter_needles(root, facts):
    text = down_read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == CONTROLLER_NEEDLES and all(needle in text for needle in pinned)


def down_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def down_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def down_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def down_check_no_network():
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


def down_check_no_probe_read():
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


def down_check_summary_shape(summary):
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
        or not all(down_is_int(value) for value in counts.values())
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
    for key in ("converter_sha256",) + tuple(name + "_f32_sha256" for name in SLICE_NAMES):
        if not down_is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not down_is_sha256(summary[key]):
            return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != set(SLICE_NAMES):
        return False
    if any(not down_is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    return "sentinel" not in summary


def down_decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in SLICE_NAMES
    }


def down_python_bf16_to_f32(raw):
    """Independent BF16 decode: only shift each 16-bit code left by 16 bits."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return b"".join(struct.pack("<I", code << 16) for code in codes)


def down_bf16_f32_roundtrip(raw, f32_bytes):
    """Internal regression invariant: torch cast back to BF16 must restore raw bytes."""
    restored = torch.frombuffer(bytearray(f32_bytes), dtype=torch.float32).to(torch.bfloat16)
    return restored.numel() == len(raw) // 2 and restored.view(torch.uint8).numpy().tobytes() == raw


def down_load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = down_sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m56_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def down_run_real_code_checks(facts, module, info):
    """Call the real filter, name map and force-quant paths for all four controllers."""
    result = {"mapped_names_live": False, "forced_quant_f32_live": False}
    try:
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        arch = getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME)
        tensor_map = gguf.TensorNameMap(arch, N_BLOCKS)
        mapped_ok = True
        quant_ok = True
        for name in SLICE_NAMES:
            raw_name = facts["slice"][name]["source_tensor"]
            normalized, _ = cls.filter_tensors((raw_name, lambda: None))
            mapped = tensor_map.get_name(normalized) + ".weight"
            mapped_ok = mapped_ok and mapped == facts["slice"][name]["mapped_name"]
            quant = cls.tensor_force_quant(None, raw_name, mapped, None, 2)
            quant_ok = quant_ok and quant == gguf.GGMLQuantizationType.F32
        result["mapped_names_live"] = bool(mapped_ok)
        result["forced_quant_f32_live"] = bool(quant_ok)
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def down_run_f32_checks(facts, blobs):
    """Compare torch and independent decoders byte-for-byte for all four slices."""
    result = {}
    for name in SLICE_NAMES:
        result[name + "_torch_f32_digest"] = False
        result[name + "_python_f32_digest"] = False
        result[name + "_bit_exact"] = False
    result["bf16_f32_roundtrip"] = True
    result["finite_values"] = True
    differing = {name: 0 for name in SLICE_NAMES}
    for name in SLICE_NAMES:
        raw = blobs[name]
        expected = facts["reference"]["output_sha256"][name]
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
        torch_bytes = tensor.numpy().tobytes()
        python_bytes = down_python_bf16_to_f32(raw)
        finite = (
            tensor.numel() == VALUES_PER_SLICE
            and tensor.dtype == torch.float32
            and all(math.isfinite(value) for value in struct.unpack("<%df" % VALUES_PER_SLICE, torch_bytes))
            and all(math.isfinite(value) for value in struct.unpack("<%df" % VALUES_PER_SLICE, python_bytes))
        )
        diff = sum(left != right for left, right in zip(torch_bytes, python_bytes)) if len(torch_bytes) == len(python_bytes) else -1
        differing[name] = diff
        result[name + "_torch_f32_digest"] = down_sha256_bytes(torch_bytes) == expected
        result[name + "_python_f32_digest"] = down_sha256_bytes(python_bytes) == expected
        result[name + "_bit_exact"] = bool(diff == 0 and len(torch_bytes) == F32_BYTES)
        result["bf16_f32_roundtrip"] = result["bf16_f32_roundtrip"] and down_bf16_f32_roundtrip(raw, python_bytes)
        result["finite_values"] = result["finite_values"] and finite
    return result, differing


def down_run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = SUMMARY_REL if bootstrap else down_display_summary_path(root, summary_path)
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = down_measure_sha256(canonical_path)
    differing = {name: 0 for name in SLICE_NAMES}
    base_sha = down_measure_sha256(root / BASE_REL)
    mapping_sha = down_measure_sha256(root / TENSOR_MAPPING_REL)
    constants_sha = down_measure_sha256(root / CONSTANTS_REL)
    lazy_sha = down_measure_sha256(root / LAZY_REL)
    sentinel_ok = True
    try:
        down_write_json(summary_path, down_fail_closed_summary(shown_path))
    except Exception as exc:
        sentinel_ok = False
        info.append("sentinel_write_failed: %s: %s" % (type(exc).__name__, exc))
        if not down_neutralize_summary(summary_path):
            info.append(
                "stale_summary_cleanup_failed: %s may still be readable; "
                "trust the NO_GO verdict and nonzero exit status only" % summary_path
            )
        failed = {name: False for name in CHECK_NAMES}
        counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
        summary = down_build_summary("NO_GO", "sentinel_write", failed, counts, info, differing, shown_path)
        return summary
    try:
        facts = down_load_json(root / CONTRACT_REL)
        info.append(BOOTSTRAP_INFO)
        checker_sha = down_sha256_bytes(Path(__file__).read_bytes())
        checks["frozen_contract"] = down_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            down_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_slice_blobs"] = down_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = down_check_slice_identity(facts)
        checks["frozen_header_provenance"] = down_check_header_provenance(facts)
        checks["converter_live_sha256"] = down_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = down_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = down_check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = down_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = down_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = down_check_dependency_pins(facts)
        checks["converter_needles"] = down_check_converter_needles(root, facts)
        checks["scope_flags"] = down_check_scope_flags(facts)
        checks["summary_expectations"] = down_check_summary_expectations(facts)
        checks["no_network"] = down_check_no_network()
        checks["no_probe_read"] = down_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        module = down_load_converter_module(root, root / CONVERTER_REL)
        real_code = down_run_real_code_checks(facts, module, info)
        for name in ("mapped_names_live", "forced_quant_f32_live"):
            checks[name] = bool(real_code[name])
        blobs = down_decode_slices(facts)
        computed, differing = down_run_f32_checks(facts, blobs)
        for name in SLICE_NAMES:
            for suffix in ("_torch_f32_digest", "_python_f32_digest", "_bit_exact"):
                checks[name + suffix] = bool(computed[name + suffix])
        for name in ("bf16_f32_roundtrip", "finite_values"):
            checks[name] = bool(computed[name])
        info.append(
            "evidence: real HF slice from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: layer 6 Q/K/V/FFN down controllers, %d BF16 bytes per slice; %s"
            % (
                SLICE_BYTES,
                ", ".join(
                    "%s sha256 %s at %d -> %s"
                    % (
                        name, EXPECTED_SLICES[name]["slice_sha256"],
                        EXPECTED_SLICES[name]["absolute_start"], EXPECTED_SLICES[name]["mapped_name"],
                    )
                    for name in SLICE_NAMES
                ),
            )
        )
        all_bit_exact = all(differing[name] == 0 for name in SLICE_NAMES) and all(
            computed[name + "_bit_exact"] for name in SLICE_NAMES
        )
        real_code_ok = bool(real_code["mapped_names_live"] and real_code["forced_quant_f32_live"])
        info.append(
            "F32: %d values per slice, %d bytes per slice; %s"
            % (
                VALUES_PER_SLICE, F32_BYTES,
                ", ".join("%s sha256 %s" % (name, SLICE_F32_SHA256[name]) for name in SLICE_NAMES),
            )
        )
        differing_line = ", ".join("%s %d/%d" % (name, differing[name], F32_BYTES) for name in SLICE_NAMES)
        info.append(
            ("bit-exact: torch bfloat16.float() and independent pure-python BF16 code<<16 agree; "
             if all_bit_exact else "bit-exact check FAILED; ")
            + "differing bytes " + differing_line
        )
        info.append(
            ("bf16-f32 roundtrip is an internal regression invariant only, not independent "
             "correctness proof: %d/%d BF16 values recovered per slice through torch cast back"
             % (VALUES_PER_SLICE, VALUES_PER_SLICE)) if computed["bf16_f32_roundtrip"]
            else "bf16-f32 roundtrip check FAILED"
        )
        info.append(
            ("real converter: filter_tensors + TensorNameMap give the frozen mapped names; "
             "tensor_force_quant returns F32 for all four controllers") if real_code_ok
            else "real converter name or force-quant check FAILED"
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
        verdict, blocker, counts = down_verdict_counts(checks)
        summary = down_build_summary(verdict, blocker, checks, counts, info, differing, shown_path)
        summary["base_sha256"] = base_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        for name in SLICE_NAMES:
            digest_check = name + "_torch_f32_digest"
            summary[name + "_f32_sha256"] = SLICE_F32_SHA256[name] if checks[digest_check] else None
        return summary

    summary = assemble()
    checks["summary_shape"] = down_check_summary_shape(summary)
    if down_is_canonical(summary_path, root):
        checks["committed_summary_digest"] = down_sha256_bytes(down_json_bytes(assemble())) == EXPECTED_SUMMARY_SHA256
    summary = assemble()
    try:
        down_write_json(summary_path, summary)
    except Exception as exc:
        if not down_neutralize_summary(summary_path):
            raise OSError(
                "final summary write failed (%s); stale summary at %s may remain "
                "readable, trust the nonzero exit status only" % (exc, summary_path)
            ) from exc
        raise
    return summary


def down_print_summary(summary):
    print("verdict: " + summary["verdict"])
    if summary["blocker"]:
        print("blocker: " + summary["blocker"])
    for name in sorted(summary["checks"]):
        print("  %-34s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    counts = summary["check_counts"]
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %s" % ", ".join(
        "%s %d" % (name, summary["differing_bytes"][name]) for name in SLICE_NAMES
    ))
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def down_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def down_main(argv=None):
    args = down_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = down_run_check(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    down_print_summary(summary)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(down_main())
