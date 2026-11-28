#!/usr/bin/env python3
"""Offline, fail-closed MXFP8 expert dequant gate over one real weight slice."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/MXFP8_EXPERT_DEQUANT.json"
SUMMARY_REL = "tools/audit/M51_MXFP8_EXPERT_DEQUANT_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
CONVERTER_FUNCTION = "_dequant_expert_chunk"

FROZEN_ON = "2026-11-28"
SCHEMA_VERSION = 1
NOTE = (
    "MXFP8 E4M3 weight / UE8M0 scale dequant bit-exactness on 8 rows x 2304 "
    "values from one expert of layer 20 only; no full checkpoint, no engine run, "
    "no timing"
)
DESCRIPTION = (
    "M51 embeds a bounded real HF weight slice fetched out of band. The offline "
    "checker calls the real converter MXFP8 dequant function on that slice with "
    "amax=None and denominator=None and compares its float32 bytes with an "
    "independent E4M3/UE8M0 reference. Scope is dequant math only: no full "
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
N_TENSORS = 1245
WEIGHT_SHA256 = "65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf"
WEIGHT_BYTES = 18432
WEIGHT_ABS = 4683688032
SCALE_SHA256 = "337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba"
SCALE_BYTES = 576
SCALE_ABS = 15831361632
OUTPUT_SHA256 = "5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4"
OUTPUT_ROWS = 8
OUTPUT_COLS = 2304
OUTPUT_VALUES = 18432
OUTPUT_BYTES = 73728
CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "77101ba7003898ed14c774e4407bcc775403fd2118454cb9f359d86bea01508d"

E4M3_RULE = (
    "independent per-byte decode: sign bit 7, exponent bits 6:3, mantissa bits "
    "2:0; exponent 0 gives mantissa * 2^-9, exponent 15 with mantissa 7 is NaN, "
    "otherwise (1 + mantissa/8) * 2^(exponent-7) with the sign applied"
)
UE8M0_RULE = (
    "UE8M0 scale byte b decodes to 2^(b-127) via "
    "np.ldexp(np.ones(shape, dtype=np.float32), scales.astype(np.int32) - 127); "
    "byte 255 is rejected as NaN"
)

DEQUANT_NEEDLES = [
    "    if amax is not None:",
    "        if np.any(scales == 255):",
    '            raise ValueError(f"Inkling2: {name}_scale expert {expert}: UE8M0 byte 255 is NaN")',
    "        values = _E4M3[packed]",
    "        block_scale = np.ldexp(np.ones(scales.shape, dtype=np.float32), scales.astype(np.int32) - 127)",
    "            values.reshape(values.shape[0], -1, 32)[:] *= block_scale[:, :, None]",
    "    if not np.isfinite(values).all():",
]

EXPECTED_PROVENANCE = {
    "byte_end": 148415,
    "byte_range": "bytes=0-148415",
    "byte_ranges": {
        "scale": "bytes=15831361632-15831362207",
        "weight": "bytes=4683688032-4683706463",
    },
    "byte_start": 0,
    "checker_reads_cache": False,
    "data_base_offset": DATA_BASE_OFFSET,
    "fetched_bytes": HEADER_BYTES,
    "fetched_out_of_band": True,
    "header_len": HEADER_LEN,
    "header_sha256": HEADER_SHA256,
    "n_tensors": N_TENSORS,
    "network_access_in_checker": False,
    "note": (
        "The bounded slice was fetched once out of band from the real HF checkpoint. "
        "The checker decodes only the embedded bytes; it makes no network calls and "
        "opens no cached checkpoint file."
    ),
    "url": HF_URL,
}

EXPECTED_TENSOR_METADATA = {
    "prefix": "model.llm.layers.20.mlp.experts.",
    "w13_weight": {
        "dtype": "F8_E4M3",
        "shape": [128, 2304, 2304],
        "data_offsets": [4683539616, 5363016864],
    },
    "w13_weight_scale": {
        "dtype": "U8",
        "shape": [128, 2304, 72],
        "data_offsets": [15831213216, 15852446880],
    },
}

EXPECTED_BLOBS = {
    "weight": {
        "absolute_offset": WEIGHT_ABS,
        "bytes": WEIGHT_BYTES,
        "dtype": "F8_E4M3",
        "sha256": WEIGHT_SHA256,
        "shape": [OUTPUT_ROWS, OUTPUT_COLS],
    },
    "scale": {
        "absolute_offset": SCALE_ABS,
        "bytes": SCALE_BYTES,
        "dtype": "U8",
        "sha256": SCALE_SHA256,
        "shape": [OUTPUT_ROWS, OUTPUT_COLS // 32],
    },
}

EXPECTED_SLICE = {
    "blobs": EXPECTED_BLOBS,
    "expert": 0,
    "layer": 20,
    "rows": {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS},
    "tensor": "w13_weight",
}

EXPECTED_CONVERTER = {
    "amax": None,
    "denominator": None,
    "expert": 0,
    "fake_scale_shape": [1, OUTPUT_ROWS, OUTPUT_COLS // 32],
    "fake_weight_shape": [1, OUTPUT_ROWS, OUTPUT_COLS],
    "function": CONVERTER_FUNCTION,
    "layer": 20,
    "name": "w13_weight",
    "needles": DEQUANT_NEEDLES,
    "output_dtype": "float32",
    "output_sha256": OUTPUT_SHA256,
    "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
    "path": CONVERTER_REL,
    "rows": {"start": 0, "stop": 8, "step": 1},
    "sha256": CONVERTER_SHA256,
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
}

EXPECTED_REFERENCE = {
    "block": 32,
    "e4m3_rule": E4M3_RULE,
    "kind": "independent numpy E4M3 decode, no converter table import",
    "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
    "output_values": OUTPUT_VALUES,
    "output_sha256": OUTPUT_SHA256,
    "ue8m0_rule": UE8M0_RULE,
}

EXPECTED_SCOPE_FLAGS = {
    "real_weight_slice": True,
    "full_checkpoint": False,
    "no_engine_run": True,
    "no_graph_execution": True,
    "no_timing": True,
    "speed_claim": None,
    "item_b": "NO_GO_BLOCKED",
    "full_checkpoint_parity_claimed": False,
    "tensor_or_logits_parity_claimed": False,
    "speedup_claimed": False,
}

EXPECTED_SUMMARY_EXPECTATIONS = {
    "verdict": "PASS",
    "checks_passed_equals_total": True,
    "speed_claim": None,
    "item_b": "NO_GO_BLOCKED",
}

EXPECTED_CONTRACT_BODY = {
    "schema_version": SCHEMA_VERSION,
    "frozen_on": FROZEN_ON,
    "scope": NOTE,
    "note": NOTE,
    "description": DESCRIPTION,
    "summary_path": SUMMARY_REL,
    "provenance": EXPECTED_PROVENANCE,
    "tensor_metadata": EXPECTED_TENSOR_METADATA,
    "slice": EXPECTED_SLICE,
    "converter": EXPECTED_CONVERTER,
    "dependencies": EXPECTED_DEPENDENCIES,
    "reference": EXPECTED_REFERENCE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "doc_note": DOC_NOTE,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "speed_claim": None,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "verdict", "blocker", "checks", "check_counts", "info", "note", "scope",
    "description", "speed_claim", "cycle_audit_required", "real_weight_slice",
    "full_checkpoint", "no_engine_run", "no_graph_execution", "no_timing",
    "item_b", "frozen_on", "summary_path", "converter_sha256", "base_sha256",
    "lazy_sha256", "reference_output_sha256", "differing_bytes",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "embedded_slice_blobs",
    "slice_tensor_metadata",
    "slice_offsets",
    "slice_identity",
    "frozen_header_provenance",
    "converter_live_sha256",
    "base_live_sha256",
    "lazy_live_sha256",
    "converter_needles",
    "dependency_pins",
    "scope_flags",
    "summary_expectations",
    "no_network",
    "no_probe_read",
    "scale_no_nan_byte",
    "converter_output_shape",
    "converter_output_digest",
    "reference_output_digest",
    "converter_ref_bit_exact",
    "finite_values",
    "run_completed",
    "sentinel_write",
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
    blobs = section.get("blobs")
    if isinstance(blobs, dict):
        section["blobs"] = {
            name: {key: value for key, value in detail.items() if key != "base64"}
            for name, detail in blobs.items()
        }
    out["slice"] = section
    return out


def build_summary(verdict, blocker, checks, counts, info, differing_bytes=0, summary_path=SUMMARY_REL):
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
        "lazy_sha256": None,
        "reference_output_sha256": OUTPUT_SHA256,
        "differing_bytes": differing_bytes,
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], 0, summary_path,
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
        blobs = facts["slice"]["blobs"]
        if set(blobs) != set(EXPECTED_BLOBS):
            return False
        for name, expected in EXPECTED_BLOBS.items():
            entry = blobs[name]
            if set(entry) != set(expected) | {"base64"}:
                return False
            encoded = entry["base64"]
            if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                return False
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
            if len(raw) != expected["bytes"] or sha256_bytes(raw) != expected["sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def check_slice_tensor_metadata(facts):
    try:
        meta = facts["tensor_metadata"]
        if meta != EXPECTED_TENSOR_METADATA:
            return False
        for name, entry in meta.items():
            if name == "prefix":
                continue
            start, stop = entry["data_offsets"]
            if not is_int(start) or not is_int(stop) or not 0 <= start < stop:
                return False
        return True
    except (KeyError, TypeError):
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


def check_slice_offsets(facts):
    try:
        prov = facts["provenance"]
        meta = facts["tensor_metadata"]
        blobs = facts["slice"]["blobs"]
        rows = facts["slice"]["rows"]
        if not (prov["header_len"] < prov["data_base_offset"] and prov["data_base_offset"] % 8 == 0):
            return False
        if rows != {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS}:
            return False
        if parse_byte_range(prov["byte_range"]) != (0, HEADER_BYTES - 1):
            return False
        mapping = (
            ("weight", "w13_weight"),
            ("scale", "w13_weight_scale"),
        )
        for name, tensor_name in mapping:
            start, stop = meta[tensor_name]["data_offsets"]
            expected_offset = prov["data_base_offset"] + start
            if blobs[name]["absolute_offset"] != expected_offset:
                return False
            if blobs[name]["bytes"] > stop - start:
                return False
            if parse_byte_range(prov["byte_ranges"][name]) != (expected_offset, expected_offset + blobs[name]["bytes"] - 1):
                return False
        logical_cols = meta["w13_weight"]["shape"][2]
        scale_cols = meta["w13_weight_scale"]["shape"][2]
        return bool(
            logical_cols % 32 == 0
            and scale_cols == logical_cols // 32
            and blobs["weight"]["bytes"] == OUTPUT_ROWS * logical_cols
            and blobs["scale"]["bytes"] == OUTPUT_ROWS * scale_cols
        )
    except (KeyError, TypeError, ValueError):
        return False


def check_slice_identity(facts):
    """Converter call parameters must come from the same frozen slice identity."""
    try:
        section = facts["slice"]
        converter = facts["converter"]
        meta = facts["tensor_metadata"]
        rows = section["rows"]
        return bool(
            section["layer"] == converter["layer"] == 20
            and section["expert"] == converter["expert"] == 0
            and section["tensor"] == converter["name"] == "w13_weight"
            and rows == {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS}
            and converter["rows"] == {"start": 0, "stop": 8, "step": 1}
            and converter["amax"] is None
            and converter["denominator"] is None
            and converter["fake_weight_shape"] == [1, rows["stop"], meta["w13_weight"]["shape"][2]]
            and converter["fake_scale_shape"] == [1, rows["stop"], meta["w13_weight_scale"]["shape"][2]]
            and converter["output_shape"] == [OUTPUT_ROWS, OUTPUT_COLS]
            and converter["output_dtype"] == "float32"
        )
    except (KeyError, TypeError):
        return False


def check_header_provenance(facts):
    return isinstance(facts, dict) and facts.get("provenance") == EXPECTED_PROVENANCE


def check_live_hash(path, expected):
    return path.is_file() and sha256_bytes(path.read_bytes()) == expected


def check_converter_needles(root, facts):
    text = read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == DEQUANT_NEEDLES and all(needle in text for needle in pinned)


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
    for key in ("converter_sha256", "reference_output_sha256"):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "lazy_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    if not is_int(summary["differing_bytes"]) or summary["differing_bytes"] != 0:
        return False
    return "sentinel" not in summary


def decode_blobs(facts):
    blobs = facts["slice"]["blobs"]
    return {
        name: base64.b64decode(blobs[name]["base64"].encode("ascii"), validate=True)
        for name in ("weight", "scale")
    }


def load_converter_module(root, path):
    """Load the real converter function from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m51_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def make_fake_tensors(blobs, facts):
    """Build eager inputs from the validated slice identity, not from constants."""
    converter = facts["converter"]
    weight_shape = tuple(converter["fake_weight_shape"])
    scale_shape = tuple(converter["fake_scale_shape"])
    weight = torch.frombuffer(bytearray(blobs["weight"]), dtype=torch.uint8).clone().reshape(weight_shape).view(torch.float8_e4m3fn)
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(scale_shape)
    call_name = converter["name"]
    call_expert = converter["expert"]
    call_rows = slice(converter["rows"]["start"], converter["rows"]["stop"], converter["rows"]["step"])
    return weight, scale, call_name, call_expert, call_rows


def independent_e4m3_table():
    """Decode E4M3 bytes from the format definition, with no converter table."""
    table = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exponent = (code >> 3) & 0x0F
        mantissa = code & 0x07
        if exponent == 0:
            value = float(np.ldexp(float(mantissa), -9))
        elif exponent == 15 and mantissa == 7:
            value = float("nan")
        else:
            value = float(np.ldexp(1.0 + mantissa / 8.0, exponent - 7))
        table[code] = np.float32(sign * value)
    return table


def independent_reference(blobs):
    """Independent E4M3/UE8M0 decode of the bounded 8-row MXFP8 expert slice."""
    packed = np.frombuffer(blobs["weight"], dtype=np.uint8).reshape(OUTPUT_ROWS, OUTPUT_COLS)
    stored_scales = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(OUTPUT_ROWS, OUTPUT_COLS // 32)
    if np.any(stored_scales == 255):
        raise ValueError("independent reference: UE8M0 byte 255 is NaN")
    table = independent_e4m3_table()
    values = table[packed]
    if np.isnan(values).any():
        raise ValueError("independent reference: NaN E4M3 weight")
    block_scale = np.ldexp(np.ones(stored_scales.shape, dtype=np.float32), stored_scales.astype(np.int32) - 127)
    with np.errstate(over="ignore", invalid="ignore"):
        values.reshape(OUTPUT_ROWS, -1, 32)[:] *= block_scale[:, :, None]
    return values


def run_dequant_checks(root, facts, scale_arr):
    blobs = decode_blobs(facts)
    weight, scale, name, expert, rows = make_fake_tensors(blobs, facts)
    module = load_converter_module(root, root / CONVERTER_REL)
    converted = module._dequant_expert_chunk(
        lambda: weight, lambda: scale, None, None, name, expert, rows,
    )
    reference = independent_reference(blobs)
    converted_bytes = converted.tobytes()
    reference_bytes = reference.tobytes()
    differing = (
        sum(left != right for left, right in zip(converted_bytes, reference_bytes))
        if len(converted_bytes) == len(reference_bytes) else -1
    )
    return {
        "converter_output_shape": bool(
            converted.dtype == np.float32 and list(converted.shape) == [OUTPUT_ROWS, OUTPUT_COLS]
        ),
        "converter_output_digest": sha256_bytes(converted_bytes) == OUTPUT_SHA256,
        "reference_output_digest": sha256_bytes(reference_bytes) == OUTPUT_SHA256,
        "converter_ref_bit_exact": converted_bytes == reference_bytes,
        "finite_values": bool(
            converted.size == OUTPUT_VALUES and np.isfinite(converted).all()
            and reference.size == OUTPUT_VALUES and np.isfinite(reference).all()
        ),
    }, differing


def run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = SUMMARY_REL if bootstrap else display_summary_path(root, summary_path)
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure_sha256(canonical_path)
    base_sha = measure_sha256(root / BASE_REL)
    lazy_sha = measure_sha256(root / LAZY_REL)
    sentinel_ok = True
    differing = 0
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
        summary = build_summary("NO_GO", "sentinel_write", failed, counts, info, differing, shown_path)
        return summary
    try:
        facts = load_json(root / CONTRACT_REL)
        info.append(BOOTSTRAP_INFO)
        checker_sha = sha256_bytes(Path(__file__).read_bytes())
        checks["frozen_contract"] = check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_slice_blobs"] = check_embedded_slice_blobs(facts)
        checks["slice_tensor_metadata"] = check_slice_tensor_metadata(facts)
        checks["slice_offsets"] = check_slice_offsets(facts)
        checks["slice_identity"] = check_slice_identity(facts)
        checks["frozen_header_provenance"] = check_header_provenance(facts)
        checks["converter_live_sha256"] = check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["lazy_live_sha256"] = check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["converter_needles"] = check_converter_needles(root, facts)
        checks["dependency_pins"] = check_dependency_pins(facts)
        checks["scope_flags"] = check_scope_flags(facts)
        checks["summary_expectations"] = check_summary_expectations(facts)
        checks["no_network"] = check_no_network()
        checks["no_probe_read"] = check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        blobs = decode_blobs(facts)
        scale_arr = np.frombuffer(blobs["scale"], dtype=np.uint8)
        checks["scale_no_nan_byte"] = bool(
            scale_arr.size == SCALE_BYTES and not np.any(scale_arr == 255)
        )
        computed, differing = run_dequant_checks(root, facts, scale_arr)
        for name in (
            "converter_output_shape", "converter_output_digest",
            "reference_output_digest", "converter_ref_bit_exact", "finite_values",
        ):
            checks[name] = bool(computed[name])
        info.append(
            "evidence: real HF slice from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, N_TENSORS)
        )
        info.append(
            "slice: layer 20 expert 0 w13_weight rows 0:8:1, weight %d F8_E4M3 bytes sha256 %s at %d, "
            "scale %d U8 bytes sha256 %s at %d"
            % (WEIGHT_BYTES, WEIGHT_SHA256, WEIGHT_ABS, SCALE_BYTES, SCALE_SHA256, SCALE_ABS)
        )
        info.append(
            "bit-exact: converter and independent E4M3/UE8M0 reference both produce shape 8x2304 "
            "float32 sha256 %s over %d finite values; differing bytes %d/%d"
            % (OUTPUT_SHA256, OUTPUT_VALUES, differing, OUTPUT_BYTES)
        )
        info.append(
            "decode rules: %s; %s; the checker never imports the converter E4M3 table"
            % (E4M3_RULE, UE8M0_RULE)
        )
        info.append(
            "scale bytes: min %d max %d, no byte 255 NaN"
            % (int(scale_arr.min()), int(scale_arr.max()))
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s"
            % (BASE_REL, BASE_SHA256, LAZY_REL, LAZY_SHA256)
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
        summary = build_summary(verdict, blocker, checks, counts, info, differing, shown_path)
        summary["base_sha256"] = base_sha
        summary["lazy_sha256"] = lazy_sha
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
    print("  differing_bytes: %d" % summary["differing_bytes"])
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
