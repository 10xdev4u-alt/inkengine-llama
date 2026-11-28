#!/usr/bin/env python3
"""Offline, fail-closed real-weight attention-residual query bank export gate."""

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
CONTRACT_REL = "tools/audit/ATTN_RES_QUERY.json"
SUMMARY_REL = "tools/audit/M57_ATTN_RES_QUERY_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "F32 byte pass-through of the real attention-residual query bank on bounded "
    "slices: the +1 block-index shift for attn_queries.i, the [3,2304] three-pass "
    "tail bank, and force-quant F32 on real HF bytes; no full checkpoint, no "
    "engine run, no timing"
)
DESCRIPTION = (
    "M57 embeds four bounded real HF F32 slices fetched out of band. The offline "
    "checker loads the real converter class, derives filtered and mapped names with "
    "filter_tensors and TensorNameMap, checks tensor_force_quant returns F32, and "
    "checks modify_tensors emits one byte-identical F32 tensor per slice. It also "
    "compares a torch F32 interpretation with an independent pure-python struct "
    "round-trip. Scope is storage and export byte pass-through only: no full "
    "checkpoint conversion, no tensor or logits parity, no engine run, no graph "
    "execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and "
    "an independent ModelOpt reference"
)
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number."
)
F32_RULE = (
    "each embedded slice is little-endian IEEE754 F32; torch interpretation and "
    "struct '<256f' unpack/pack must reproduce the raw bytes unchanged"
)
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

ATTN22_RAW_SHA256 = "bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff"
ATTN6_RAW_SHA256 = "a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37"
MLP6_RAW_SHA256 = "98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4"
OUTQ_RAW_SHA256 = "9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411"

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "e82fc9728812a965ad318d7514c1470e7ca68453202496e9d69cc6e94c897f15"

SLICE_BYTES = 1024
VALUES_PER_SLICE = 256
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
SLICE_NAMES = ["attn22", "attn6", "mlp6", "outq"]

CONVERTER_NEEDLES = [
    '        name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        name = re.sub(r"attn_res\\.attn_queries\\.(\\d+)", lambda m: f"layers.{int(m[1]) + 1}.attention_input.query", name)',
    '        if new_name.endswith(("_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight")):',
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
    "modify_method": "modify_tensors",
    "needles": CONVERTER_NEEDLES,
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
    "kind": "independent pure-python struct '<256f' unpack/pack round-trip, no torch and no gguf imports",
    "output_bytes": SLICE_BYTES,
    "output_values": VALUES_PER_SLICE,
    "rule": F32_RULE,
    "torch_rule": "torch.frombuffer(bytearray(raw), dtype=torch.float32).numpy().tobytes()",
}

EXPECTED_SLICES = {
    "attn22": {
        "absolute_start": 323520,
        "data_offsets": [175104, 202752],
        "dtype": "F32",
        "filtered_tensor": "model.layers.23.attention_input.query",
        "mapped_name": "blk.23.attn_res_query.weight",
        "shape": [3, 2304],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": ATTN22_RAW_SHA256,
        "source_tensor": "model.llm.attn_res.attn_queries.22",
    },
    "attn6": {
        "absolute_start": 397248,
        "data_offsets": [248832, 258048],
        "dtype": "F32",
        "filtered_tensor": "model.layers.7.attention_input.query",
        "mapped_name": "blk.7.attn_res_query.weight",
        "shape": [2304],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": ATTN6_RAW_SHA256,
        "source_tensor": "model.llm.attn_res.attn_queries.6",
    },
    "mlp6": {
        "absolute_start": 618432,
        "data_offsets": [470016, 479232],
        "dtype": "F32",
        "filtered_tensor": "model.attn_res.mlp_queries.6",
        "mapped_name": "blk.6.ffn_res_query.weight",
        "shape": [2304],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": MLP6_RAW_SHA256,
        "source_tensor": "model.llm.attn_res.mlp_queries.6",
    },
    "outq": {
        "absolute_start": 655296,
        "data_offsets": [506880, 516096],
        "dtype": "F32",
        "filtered_tensor": "model.attn_res.output_query",
        "mapped_name": "output_res_query.weight",
        "shape": [2304],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": OUTQ_RAW_SHA256,
        "source_tensor": "model.llm.attn_res.output_query",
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
    "filtered_names_live",
    "mapped_names_live",
    "force_quant_f32_live",
    "modify_tensors_passthrough_live",
]
for _slice_name in SLICE_NAMES:
    CHECK_NAMES += [
        _slice_name + "_torch_f32_digest",
        _slice_name + "_python_f32_digest",
        _slice_name + "_bit_exact",
    ]
CHECK_NAMES += [
    "struct_bit_exact",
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
LIVE_CHECK_NAMES = (
    "filtered_names_live", "mapped_names_live", "force_quant_f32_live",
    "modify_tensors_passthrough_live",
)
_CONVERTER_CACHE = {}


def arq_load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arq_json_bytes(payload):
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def arq_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = arq_json_bytes(payload)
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


def arq_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        path.write_bytes(arq_json_bytes(arq_fail_closed_summary(arq_display_summary_path(REPO_ROOT, path))))
        return True
    except OSError:
        return False


def arq_sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def arq_measure_sha256(path):
    try:
        return arq_sha256_bytes(path.read_bytes()) if path.is_file() else None
    except OSError:
        return None


def arq_read_text(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def arq_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def arq_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def arq_display_summary_path(root, summary_path):
    """Report the actual output path, relative to root when possible."""
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def arq_strip_embedded_content(facts):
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


def arq_build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL):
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
        "differing_bytes": dict(differing),
    }
    for name in SLICE_NAMES:
        summary[name + "_f32_sha256"] = None
    return summary


def arq_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = arq_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {name: 0 for name in SLICE_NAMES}, summary_path,
    )
    summary["sentinel"] = True
    return summary


def arq_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def arq_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = arq_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def arq_check_embedded_slice_blobs(facts):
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
            if len(raw) != expected["slice_bytes"] or arq_sha256_bytes(raw) != expected["slice_sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def arq_check_slice_identity(facts):
    try:
        section = facts["slice"]
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            start, stop = entry["data_offsets"]
            if not arq_is_int(start) or not arq_is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            shape = entry["shape"]
            if (
                not isinstance(shape, list)
                or len(shape) == 0
                or not all(arq_is_int(dim) and dim > 0 for dim in shape)
                or shape != expected["shape"]
            ):
                return False
            span = 1
            for dim in shape:
                span *= dim
            if entry["slice_bytes"] != VALUES_PER_SLICE * 4 or entry["dtype"] != "F32":
                return False
            if stop - start != span * 4 or entry["filtered_tensor"] != expected["filtered_tensor"]:
                return False
            if entry["mapped_name"] != expected["mapped_name"] or entry["source_tensor"] != expected["source_tensor"]:
                return False
        starts = [section[name]["data_offsets"][0] for name in SLICE_NAMES]
        if starts != sorted(set(starts)):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def arq_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
    )


def arq_check_live_hash(path, expected):
    return path.is_file() and arq_sha256_bytes(path.read_bytes()) == expected


def arq_check_converter_needles(root, facts):
    text = arq_read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == CONVERTER_NEEDLES and all(needle in text for needle in pinned)


def arq_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def arq_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def arq_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def arq_check_no_network():
    """Static self-check: no network imports or URL-fetch calls in this checker."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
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


def arq_check_no_probe_read():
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


def arq_check_summary_shape(summary):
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
        or not all(arq_is_int(value) for value in counts.values())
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
        if not arq_is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not arq_is_sha256(summary[key]):
            return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != set(SLICE_NAMES):
        return False
    if any(not arq_is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    return "sentinel" not in summary


def arq_decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in SLICE_NAMES
    }


def arq_torch_f32_bytes(raw):
    """Torch interpretation of the embedded F32 bytes."""
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    return tensor.numpy().tobytes()


def arq_python_struct_roundtrip(raw):
    """Independent F32 decode: struct.unpack followed by struct.pack, no torch."""
    values = struct.unpack("<%df" % (len(raw) // 4), raw)
    return struct.pack("<%df" % len(values), *values)


def arq_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(a != b for a, b in zip(left, right))


def arq_load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = arq_sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m57_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def arq_make_minimal_instance(module):
    """Minimal live converter instance: no model load and no checkpoint read."""
    gguf = module.gguf
    cls = module.Inkling2LoopModel
    dummy = object.__new__(cls)
    dummy.model_arch = getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME)
    dummy.tensor_map = gguf.TensorNameMap(dummy.model_arch, N_BLOCKS)
    dummy._fp8_e4m3_preserved = set()
    dummy._fp8_dequantized = set()
    dummy._fp8_as_q8 = False
    dummy.fuse_gate_up_exps = False
    dummy.fuse_qkv = False
    dummy._unfusable_gate_up_layers = set()
    dummy._fusable_qkv_bias_layers = set()
    dummy._fusable_qkv_weight_layers = set()
    dummy._packed_experts = {}
    dummy._expert_quant = {}
    dummy._qkv_bias = {}
    dummy._qkv_weight = {}
    dummy._gate_up_bias = {}
    dummy._gate_up_weight = {}
    return dummy, gguf, cls


def arq_run_real_code_checks(facts, module, blobs, info):
    """Call the real filter, name map, force-quant and modify paths for all four slices."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    try:
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
        dummy, _, _ = arq_make_minimal_instance(module)
        filtered_ok = True
        mapped_ok = True
        quant_ok = True
        passthrough_ok = True
        for name in SLICE_NAMES:
            entry = facts["slice"][name]
            raw_name = entry["source_tensor"]
            filtered, _ = cls.filter_tensors((raw_name, lambda: None))
            filtered_ok = filtered_ok and filtered == entry["filtered_tensor"]
            mapped = tensor_map.get_name(filtered) + ".weight"
            mapped_ok = mapped_ok and mapped == entry["mapped_name"]
            quant = dummy.tensor_force_quant(raw_name, mapped, None, 2)
            quant_ok = (
                quant_ok
                and quant == gguf.GGMLQuantizationType.F32
                and int(quant) == 0
            )
            shape = tuple(entry["shape"])
            full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            values = torch.frombuffer(bytearray(blobs[name]), dtype=torch.float32).clone()
            full.view(-1)[:VALUES_PER_SLICE].copy_(values)
            emitted = list(dummy.modify_tensors(full, filtered, None))
            emitted_ok = len(emitted) == 1 and emitted[0][0] == entry["mapped_name"]
            if emitted_ok:
                emitted_tensor = emitted[0][1]
                emitted_ok = (
                    emitted_tensor.dtype == torch.float32
                    and tuple(emitted_tensor.shape) == shape
                    and emitted_tensor.numel() == full.numel()
                )
            if emitted_ok:
                emitted_bytes = emitted_tensor.contiguous().view(torch.uint8).numpy().tobytes()
                full_bytes = full.contiguous().view(torch.uint8).numpy().tobytes()
                emitted_ok = (
                    emitted_bytes == full_bytes
                    and emitted_bytes[:SLICE_BYTES] == blobs[name]
                )
            passthrough_ok = passthrough_ok and emitted_ok
        result["filtered_names_live"] = bool(filtered_ok)
        result["mapped_names_live"] = bool(mapped_ok)
        result["force_quant_f32_live"] = bool(quant_ok)
        result["modify_tensors_passthrough_live"] = bool(passthrough_ok)
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def arq_run_f32_checks(facts, blobs):
    """Compare torch and independent struct decoders byte-for-byte for all four slices."""
    result = {
        name + suffix: False
        for name in SLICE_NAMES
        for suffix in ("_torch_f32_digest", "_python_f32_digest", "_bit_exact")
    }
    result["struct_bit_exact"] = True
    result["finite_values"] = True
    differing = {name: 0 for name in SLICE_NAMES}
    for name in SLICE_NAMES:
        raw = blobs[name]
        expected = facts["slice"][name]["slice_sha256"]
        torch_bytes = arq_torch_f32_bytes(raw)
        python_bytes = arq_python_struct_roundtrip(raw)
        diff = max(
            arq_count_differing_bytes(torch_bytes, python_bytes),
            arq_count_differing_bytes(torch_bytes, raw),
            arq_count_differing_bytes(python_bytes, raw),
        )
        differing[name] = diff
        finite = (
            len(torch_bytes) == SLICE_BYTES
            and len(python_bytes) == SLICE_BYTES
            and len(raw) == SLICE_BYTES
            and all(math.isfinite(value) for value in struct.unpack("<%df" % VALUES_PER_SLICE, torch_bytes))
            and all(math.isfinite(value) for value in struct.unpack("<%df" % VALUES_PER_SLICE, python_bytes))
        )
        result[name + "_torch_f32_digest"] = (
            torch_bytes == raw and arq_sha256_bytes(torch_bytes) == expected
        )
        result[name + "_python_f32_digest"] = (
            python_bytes == raw and arq_sha256_bytes(python_bytes) == expected
        )
        result[name + "_bit_exact"] = bool(
            diff == 0 and torch_bytes == raw and python_bytes == raw
        )
        result["struct_bit_exact"] = result["struct_bit_exact"] and python_bytes == raw
        result["finite_values"] = result["finite_values"] and finite
    result["struct_bit_exact"] = bool(result["struct_bit_exact"])
    result["finite_values"] = bool(result["finite_values"])
    return result, differing


def arq_run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = SUMMARY_REL if bootstrap else arq_display_summary_path(root, summary_path)
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = arq_measure_sha256(canonical_path)
    differing = {name: 0 for name in SLICE_NAMES}
    base_sha = arq_measure_sha256(root / BASE_REL)
    mapping_sha = arq_measure_sha256(root / TENSOR_MAPPING_REL)
    constants_sha = arq_measure_sha256(root / CONSTANTS_REL)
    lazy_sha = arq_measure_sha256(root / LAZY_REL)
    sentinel_ok = True
    try:
        arq_write_json(summary_path, arq_fail_closed_summary(shown_path))
    except Exception as exc:
        sentinel_ok = False
        info.append("sentinel_write_failed: %s: %s" % (type(exc).__name__, exc))
        if not arq_neutralize_summary(summary_path):
            info.append(
                "stale_summary_cleanup_failed: %s may still be readable; "
                "trust the NO_GO verdict and nonzero exit status only" % summary_path
            )
        failed = {name: False for name in CHECK_NAMES}
        counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
        return arq_build_summary(
            "NO_GO", "sentinel_write", failed, counts, info, differing, shown_path,
        )
    try:
        facts = arq_load_json(root / CONTRACT_REL)
        info.append(BOOTSTRAP_INFO)
        checker_sha = arq_sha256_bytes(Path(__file__).read_bytes())
        checks["frozen_contract"] = arq_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            arq_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_slice_blobs"] = arq_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = arq_check_slice_identity(facts)
        checks["frozen_header_provenance"] = arq_check_header_provenance(facts)
        checks["converter_live_sha256"] = arq_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = arq_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = arq_check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = arq_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = arq_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = arq_check_dependency_pins(facts)
        checks["converter_needles"] = arq_check_converter_needles(root, facts)
        checks["scope_flags"] = arq_check_scope_flags(facts)
        checks["summary_expectations"] = arq_check_summary_expectations(facts)
        checks["no_network"] = arq_check_no_network()
        checks["no_probe_read"] = arq_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        module = arq_load_converter_module(root, root / CONVERTER_REL)
        blobs = arq_decode_slices(facts)
        real_code = arq_run_real_code_checks(facts, module, blobs, info)
        for name in LIVE_CHECK_NAMES:
            checks[name] = bool(real_code[name])
        computed, differing = arq_run_f32_checks(facts, blobs)
        for name in SLICE_NAMES:
            for suffix in ("_torch_f32_digest", "_python_f32_digest", "_bit_exact"):
                checks[name + suffix] = bool(computed[name + suffix])
        for name in ("struct_bit_exact", "finite_values"):
            checks[name] = bool(computed[name])
        info.append(
            "evidence: real HF slice from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: attention-residual query bank, %d F32 bytes per slice; %s"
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
        info.append(
            "F32: %d values per slice, %d bytes per slice; %s"
            % (
                VALUES_PER_SLICE, SLICE_BYTES,
                ", ".join("%s sha256 %s" % (name, EXPECTED_SLICES[name]["slice_sha256"]) for name in SLICE_NAMES),
            )
        )
        differing_line = ", ".join(
            "%s %d/%d" % (name, differing[name], SLICE_BYTES) for name in SLICE_NAMES
        )
        info.append(
            ("bit-exact: torch F32 interpretation and independent struct round-trip agree; "
             if all(differing[name] == 0 for name in SLICE_NAMES) else "bit-exact check FAILED; ")
            + "differing bytes " + differing_line
        )
        real_code_ok = all(real_code[name] for name in LIVE_CHECK_NAMES)
        info.append(
            ("real converter: filter_tensors and TensorNameMap give the frozen filtered and "
             "mapped names; tensor_force_quant returns F32 and modify_tensors passes bytes "
             "through unchanged for all four slices") if real_code_ok
            else "real converter name, force-quant or pass-through check FAILED"
        )
        info.append(
            "needles: converter source pins the normalization, the +1 block-index shift and "
            "the _res_query.weight F32 rule"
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

    def assemble(path_value=None):
        verdict, blocker, counts = arq_verdict_counts(checks)
        shown = shown_path if path_value is None else path_value
        summary = arq_build_summary(verdict, blocker, checks, counts, info, differing, shown)
        summary["base_sha256"] = base_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        for name in SLICE_NAMES:
            summary[name + "_f32_sha256"] = (
                EXPECTED_SLICES[name]["slice_sha256"]
                if checks[name + "_torch_f32_digest"] and checks[name + "_python_f32_digest"]
                else None
            )
        return summary

    summary = assemble()
    checks["summary_shape"] = arq_check_summary_shape(summary)
    checks["committed_summary_digest"] = (
        arq_sha256_bytes(arq_json_bytes(assemble(SUMMARY_REL))) == EXPECTED_SUMMARY_SHA256
    )
    summary = assemble()
    try:
        arq_write_json(summary_path, summary)
    except Exception as exc:
        if not arq_neutralize_summary(summary_path):
            raise OSError(
                "final summary write failed (%s); stale summary at %s may remain "
                "readable, trust the nonzero exit status only" % (exc, summary_path)
            ) from exc
        raise
    return summary


def arq_print_summary(summary):
    print("verdict: " + summary["verdict"])
    if summary["blocker"]:
        print("blocker: " + summary["blocker"])
    for name in sorted(summary["checks"]):
        print("  %-38s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    counts = summary["check_counts"]
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %s" % ", ".join(
        "%s %d" % (name, summary["differing_bytes"][name]) for name in SLICE_NAMES
    ))
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def arq_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def arq_main(argv=None):
    args = arq_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = arq_run_check(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    arq_print_summary(summary)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(arq_main())
