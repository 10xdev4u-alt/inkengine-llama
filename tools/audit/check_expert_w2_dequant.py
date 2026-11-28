#!/usr/bin/env python3
"""Offline, fail-closed w2 (down-projection) dequant gate over two real weight slices."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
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
CONTRACT_REL = "tools/audit/EXPERT_W2_DEQUANT.json"
SUMMARY_REL = "tools/audit/M52_EXPERT_W2_DEQUANT_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
CONVERTER_FUNCTION = "_dequant_expert_chunk"

FROZEN_ON = "2026-11-28"
SCHEMA_VERSION = 1
NOTE = (
    "w2 (down-projection) dequant bit-exactness on 8 rows x 1152 values from "
    "expert 0 of layer 0 (NVFP4) and expert 0 of layer 20 (MXFP8); no full "
    "checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M52 embeds two bounded real HF weight slices fetched out of band. The "
    "offline checker calls the real converter w2 dequant path on each slice and "
    "compares its float32 bytes with an independent E2M1/E4M3 reference and an "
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
CORRECTION_NOTE = (
    "pre-pin correction: the first probe used raw safetensors data_offsets as if they "
    "were absolute file offsets and captured the tail of w13, not real w2 weights; "
    "before any pins were frozen the offsets were corrected by adding data_base 148416, "
    "the six slices were re-fetched from the corrected absolute ranges and re-verified "
    "byte-for-byte against the real converter and independent references"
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

NV_WEIGHT_SHA256 = "f97516aba06e7d9528e25395b3eade0ea451106d4dae0920ba45a20c37f49a9d"
NV_SCALE_SHA256 = "a41c95429167a9b2c061ce9c0c3c70021bed585a8ff152d28a6b8dd38c4bc588"
NV_AMAX_SHA256 = "5982aa60db55b4d189a62ddc3fd6e64abff8744084a53d092ccc1e2c194270b9"
NV_DENOM_SHA256 = "0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa"
NV_AMAX_VALUE = 0.2416560798883438
NV_DENOM_VALUE = 2688.0
NV_WEIGHT_BYTES = 4608
NV_SCALE_BYTES = 576
NV_AMAX_BYTES = 4
NV_DENOM_BYTES = 4
NV_OUTPUT_SHA256 = "ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c"

MX_WEIGHT_SHA256 = "561ceb522547fce4f353fe37c37090138398db9c4ebbb8ee2fe54b19efc6c5d3"
MX_SCALE_SHA256 = "a13a526447a37504effc53ee15f397354607663bec2bb9f6cf0d0655f21dcf38"
MX_WEIGHT_BYTES = 9216
MX_SCALE_BYTES = 288
MX_OUTPUT_SHA256 = "a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32"

OUTPUT_ROWS = 8
OUTPUT_COLS = 1152
OUTPUT_VALUES = OUTPUT_ROWS * OUTPUT_COLS
OUTPUT_BYTES = OUTPUT_VALUES * 4
CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "468c48c3794839016760635e2123897cb2d5dcd8982db32cec2aa2f51e97df26"

E2M1_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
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
    "        block_scale = _E4M3[scales]",
    "        values[:, 0::2] = _E2M1[packed & 15]",
    "        values[:, 1::2] = _E2M1[packed >> 4]",
    "        values.reshape(values.shape[0], -1, 16)[:] *= block_scale[:, :, None]",
    "        a = LazyTorchTensor.to_eager(amax()[expert]).item()",
    "            values *= np.float32(a) / np.float32(d)",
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
        "mxfp8.scale": "bytes=15852595296-15852595583",
        "mxfp8.weight": "bytes=5363165280-5363174495",
        "nvfp4.amax": "bytes=665028-665031",
        "nvfp4.denominator": "bytes=665540-665543",
        "nvfp4.scale": "bytes=3898042464-3898043039",
        "nvfp4.weight": "bytes=9546197088-9546201695",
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
        "The corrected slices were re-fetched once out of band from the real HF checkpoint "
        "after a pre-pin offset correction: the first probe used raw data_offsets as absolute "
        "offsets and captured the tail of w13, not real w2 weights. The checker decodes only "
        "the embedded corrected bytes; it makes no network calls and opens no cached "
        "checkpoint file. Blob data_offset fields are the header-relative safetensors offsets; "
        "absolute_offset is data_base_offset plus data_offset, matching the M49/M51 convention."
    ),
    "url": HF_URL,
}

EXPECTED_NV_METADATA = {
    "prefix": "model.llm.layers.0.mlp.experts.",
    "w2_weight": {"dtype": "U8", "shape": [128, 2304, 576], "data_offsets": [9546048672, 9715917984]},
    "w2_weight_scale": {"dtype": "F8_E4M3", "shape": [128, 2304, 72], "data_offsets": [3897894048, 3919127712]},
    "w2_weight_amax": {"dtype": "F32", "shape": [128], "data_offsets": [516612, 517124]},
    "w2_weight_outer_scale_denominator": {"dtype": "F32", "shape": [1], "data_offsets": [517124, 517128]},
}

EXPECTED_MX_METADATA = {
    "prefix": "model.llm.layers.20.mlp.experts.",
    "w2_weight": {"dtype": "F8_E4M3", "shape": [128, 2304, 1152], "data_offsets": [5363016864, 5702755488]},
    "w2_weight_scale": {"dtype": "U8", "shape": [128, 2304, 36], "data_offsets": [15852446880, 15863063712]},
}

EXPECTED_NV_BLOBS = {
    "weight": {
        "data_offset": 9546048672, "absolute_offset": 9546197088, "bytes": NV_WEIGHT_BYTES,
        "sha256": NV_WEIGHT_SHA256, "dtype": "U8", "shape": [8, 576],
    },
    "scale": {
        "data_offset": 3897894048, "absolute_offset": 3898042464, "bytes": NV_SCALE_BYTES,
        "sha256": NV_SCALE_SHA256, "dtype": "F8_E4M3", "shape": [8, 72],
    },
    "amax": {
        "data_offset": 516612, "absolute_offset": 665028, "bytes": NV_AMAX_BYTES,
        "sha256": NV_AMAX_SHA256, "dtype": "F32", "shape": [1], "value": NV_AMAX_VALUE,
    },
    "denominator": {
        "data_offset": 517124, "absolute_offset": 665540, "bytes": NV_DENOM_BYTES,
        "sha256": NV_DENOM_SHA256, "dtype": "F32", "shape": [1], "value": NV_DENOM_VALUE,
    },
}

EXPECTED_MX_BLOBS = {
    "weight": {
        "data_offset": 5363016864, "absolute_offset": 5363165280, "bytes": MX_WEIGHT_BYTES,
        "sha256": MX_WEIGHT_SHA256, "dtype": "F8_E4M3", "shape": [8, 1152],
    },
    "scale": {
        "data_offset": 15852446880, "absolute_offset": 15852595296, "bytes": MX_SCALE_BYTES,
        "sha256": MX_SCALE_SHA256, "dtype": "U8", "shape": [8, 36],
    },
}

EXPECTED_NV_SLICE = {
    "layer": 0,
    "expert": 0,
    "tensor": "w2_weight",
    "rows": {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS},
    "tensor_metadata": EXPECTED_NV_METADATA,
    "blobs": EXPECTED_NV_BLOBS,
    "converter": {
        "name": "w2_weight", "layer": 0, "expert": 0,
        "rows": {"start": 0, "stop": 8, "step": 1},
        "uses_amax": True,
        "fake_weight_shape": [1, 8, 576],
        "fake_scale_shape": [1, 8, 72],
        "fake_amax_shape": [1],
        "fake_denominator_shape": [1],
        "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
        "output_dtype": "float32",
        "output_sha256": NV_OUTPUT_SHA256,
    },
    "reference": {
        "kind": "independent numpy E2M1/E4M3 decode, no converter table import",
        "block": 16,
        "scale_row_step": 1,
        "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
        "output_values": OUTPUT_VALUES,
        "output_sha256": NV_OUTPUT_SHA256,
    },
}

EXPECTED_MX_SLICE = {
    "layer": 20,
    "expert": 0,
    "tensor": "w2_weight",
    "rows": {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS},
    "tensor_metadata": EXPECTED_MX_METADATA,
    "blobs": EXPECTED_MX_BLOBS,
    "converter": {
        "name": "w2_weight", "layer": 20, "expert": 0,
        "rows": {"start": 0, "stop": 8, "step": 1},
        "uses_amax": False,
        "fake_weight_shape": [1, 8, 1152],
        "fake_scale_shape": [1, 8, 36],
        "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
        "output_dtype": "float32",
        "output_sha256": MX_OUTPUT_SHA256,
    },
    "reference": {
        "kind": "independent numpy E4M3/UE8M0 decode, no converter table import",
        "block": 32,
        "output_shape": [OUTPUT_ROWS, OUTPUT_COLS],
        "output_values": OUTPUT_VALUES,
        "output_sha256": MX_OUTPUT_SHA256,
    },
}

EXPECTED_SLICES = {"nvfp4": EXPECTED_NV_SLICE, "mxfp8": EXPECTED_MX_SLICE}

EXPECTED_CONVERTER = {
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
    "function": CONVERTER_FUNCTION,
    "needles": DEQUANT_NEEDLES,
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
}

EXPECTED_REFERENCE = {
    "e2m1_levels": E2M1_LEVELS,
    "e4m3_rule": E4M3_RULE,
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
    "slices": EXPECTED_SLICES,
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
    "lazy_sha256", "differing_bytes", "nv_output_sha256", "mx_output_sha256",
    "nv_finite_values", "mx_finite_values",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "source_pins",
    "converter_needles",
    "scope_flags",
    "no_network",
    "no_probe_read",
    "nv_embedded_blobs",
    "nv_tensor_metadata",
    "nv_slice_offsets",
    "nv_slice_identity",
    "nv_scale_no_nan",
    "nv_converter_output_shape",
    "nv_converter_output_digest",
    "nv_reference_output_digest",
    "nv_converter_ref_bit_exact",
    "nv_finite_values",
    "mx_embedded_blobs",
    "mx_tensor_metadata",
    "mx_slice_offsets",
    "mx_slice_identity",
    "mx_scale_no_nan_byte",
    "mx_converter_output_shape",
    "mx_converter_output_digest",
    "mx_reference_output_digest",
    "mx_converter_ref_bit_exact",
    "mx_finite_values",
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
    slices = dict(out.get("slices") or {})
    for key, section in slices.items():
        section = dict(section or {})
        blobs = section.get("blobs")
        if isinstance(blobs, dict):
            section["blobs"] = {
                name: {k: v for k, v in detail.items() if k != "base64"}
                for name, detail in blobs.items()
            }
        slices[key] = section
    out["slices"] = slices
    return out


def build_summary(verdict, blocker, checks, counts, info, differing=0, summary_path=SUMMARY_REL,
                  nv_output_sha256=None, mx_output_sha256=None, nv_finite_values=0, mx_finite_values=0):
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
        "differing_bytes": differing,
        "nv_output_sha256": nv_output_sha256,
        "mx_output_sha256": mx_output_sha256,
        "nv_finite_values": nv_finite_values,
        "mx_finite_values": mx_finite_values,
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


def check_embedded_slice_blobs(facts, key):
    expected_map = {"nvfp4": EXPECTED_NV_BLOBS, "mxfp8": EXPECTED_MX_BLOBS}
    try:
        blobs = facts["slices"][key]["blobs"]
        expected_all = expected_map[key]
        if set(blobs) != set(expected_all):
            return False
        for name, expected in expected_all.items():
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
            if "value" in expected and struct.unpack("<f", raw)[0] != expected["value"]:
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def check_tensor_metadata(facts, key):
    expected = EXPECTED_NV_METADATA if key == "nvfp4" else EXPECTED_MX_METADATA
    try:
        meta = facts["slices"][key]["tensor_metadata"]
        if meta != expected:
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


def check_slice_offsets(facts, key):
    try:
        prov = facts["provenance"]
        section = facts["slices"][key]
        meta = section["tensor_metadata"]
        blobs = section["blobs"]
        rows = section["rows"]
        if not (prov["header_len"] < prov["data_base_offset"] and prov["data_base_offset"] % 8 == 0):
            return False
        if rows != {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS}:
            return False
        mapping = (
            ("weight", "w2_weight"),
            ("scale", "w2_weight_scale"),
        )
        if key == "nvfp4":
            mapping += (
                ("amax", "w2_weight_amax"),
                ("denominator", "w2_weight_outer_scale_denominator"),
            )
        for name, tensor_name in mapping:
            start, stop = meta[tensor_name]["data_offsets"]
            expected_offset = prov["data_base_offset"] + start
            if blobs[name]["data_offset"] != start:
                return False
            if blobs[name]["absolute_offset"] != expected_offset:
                return False
            if blobs[name]["bytes"] > stop - start:
                return False
            want = (expected_offset, expected_offset + blobs[name]["bytes"] - 1)
            if parse_byte_range(prov["byte_ranges"][key + "." + name]) != want:
                return False
        if parse_byte_range(prov["byte_range"]) != (0, HEADER_BYTES - 1):
            return False
        weight_cols = meta["w2_weight"]["shape"][2]
        scale_cols = meta["w2_weight_scale"]["shape"][2]
        if blobs["weight"]["bytes"] != OUTPUT_ROWS * weight_cols:
            return False
        return bool(blobs["scale"]["bytes"] == OUTPUT_ROWS * scale_cols and scale_cols > 0)
    except (KeyError, TypeError, ValueError):
        return False


def check_slice_identity(facts, key):
    """Converter call parameters must come from the same frozen slice identity."""
    expected = EXPECTED_SLICES[key]
    try:
        section = facts["slices"][key]
        converter = section["converter"]
        meta = section["tensor_metadata"]
        rows = section["rows"]
        return bool(
            section["layer"] == converter["layer"] == expected["layer"]
            and section["expert"] == converter["expert"] == 0
            and section["tensor"] == converter["name"] == "w2_weight"
            and rows == {"start": 0, "stop": 8, "step": 1, "logical_rows": OUTPUT_ROWS}
            and converter["rows"] == {"start": 0, "stop": 8, "step": 1}
            and converter["uses_amax"] is expected["converter"]["uses_amax"]
            and converter["fake_weight_shape"] == [1, rows["stop"], meta["w2_weight"]["shape"][2]]
            and converter["fake_scale_shape"] == [1, rows["stop"], meta["w2_weight_scale"]["shape"][2]]
            and converter["output_shape"] == [OUTPUT_ROWS, OUTPUT_COLS]
            and converter["output_dtype"] == "float32"
            and converter["output_sha256"] == expected["converter"]["output_sha256"]
        )
    except (KeyError, TypeError):
        return False


def check_live_hash(path, expected):
    return path.is_file() and sha256_bytes(path.read_bytes()) == expected


def check_source_pins(root):
    return bool(
        check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        and check_live_hash(root / BASE_REL, BASE_SHA256)
        and check_live_hash(root / LAZY_REL, LAZY_SHA256)
    )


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
    for key in ("converter_sha256", "nv_output_sha256", "mx_output_sha256"):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "lazy_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    for key in ("differing_bytes", "nv_finite_values", "mx_finite_values"):
        if not is_int(summary[key]):
            return False
    if summary["differing_bytes"] != 0:
        return False
    return "sentinel" not in summary


def decode_blobs(facts, key):
    blobs = facts["slices"][key]["blobs"]
    return {
        name: base64.b64decode(blobs[name]["base64"].encode("ascii"), validate=True)
        for name in blobs
    }


def load_converter_module(root, path):
    """Load the real converter function from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m52_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def make_fake_tensors(blobs, facts, key):
    """Build eager inputs from the validated slice identity, not from constants."""
    section = facts["slices"][key]
    converter = section["converter"]
    meta = section["tensor_metadata"]
    rows = converter["rows"]
    start, stop, step = rows["start"], rows["stop"], rows["step"]
    logical_rows = section["rows"]["logical_rows"]
    weight_cols = meta["w2_weight"]["shape"][2]
    weight_shape = tuple(converter["fake_weight_shape"])
    scale_shape = tuple(converter["fake_scale_shape"])
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(scale_shape)
    if converter["uses_amax"]:
        packed = torch.frombuffer(bytearray(blobs["weight"]), dtype=torch.uint8).clone().reshape(logical_rows, weight_cols)
        weight = torch.zeros(weight_shape, dtype=torch.uint8)
        weight[0, start::step, :] = packed
        amax = torch.frombuffer(bytearray(blobs["amax"]), dtype=torch.float32).clone().reshape(
            tuple(converter["fake_amax_shape"])
        )
        denominator = torch.frombuffer(bytearray(blobs["denominator"]), dtype=torch.float32).clone().reshape(
            tuple(converter["fake_denominator_shape"])
        )
    else:
        weight = torch.frombuffer(bytearray(blobs["weight"]), dtype=torch.uint8).clone().reshape(
            weight_shape
        ).view(torch.float8_e4m3fn)
        amax = None
        denominator = None
    call_name = converter["name"]
    call_expert = converter["expert"]
    call_rows = slice(start, stop, step)
    return weight, scale, amax, denominator, call_name, call_expert, call_rows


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


def independent_nvfp4_reference(blobs):
    """Independent E2M1/E4M3 decode of the bounded 8-row NVFP4 w2 slice."""
    levels = np.array(E2M1_LEVELS, dtype=np.float32)
    table = independent_e4m3_table()
    packed = np.frombuffer(blobs["weight"], dtype=np.uint8).reshape(OUTPUT_ROWS, 576)
    stored_scales = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(OUTPUT_ROWS, 72)
    if np.isnan(table[stored_scales]).any():
        raise ValueError("independent reference: NaN E4M3 block scale")
    values = np.empty((OUTPUT_ROWS, OUTPUT_COLS), dtype=np.float32)
    values[:, 0::2] = levels[packed & 15]
    values[:, 1::2] = levels[packed >> 4]
    with np.errstate(over="ignore", invalid="ignore"):
        values.reshape(OUTPUT_ROWS, -1, 16)[:] *= table[stored_scales][:, :, None]
    amax = np.float32(struct.unpack("<f", blobs["amax"])[0])
    denominator = np.float32(struct.unpack("<f", blobs["denominator"])[0])
    values *= np.float32(amax) / np.float32(denominator)
    return values


def independent_mxfp8_reference(blobs):
    """Independent E4M3/UE8M0 decode of the bounded 8-row MXFP8 w2 slice."""
    packed = np.frombuffer(blobs["weight"], dtype=np.uint8).reshape(OUTPUT_ROWS, OUTPUT_COLS)
    stored_scales = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(OUTPUT_ROWS, 36)
    if np.any(stored_scales == 255):
        raise ValueError("independent reference: UE8M0 byte 255 is NaN")
    table = independent_e4m3_table()
    values = table[packed]
    if np.isnan(values).any():
        raise ValueError("independent reference: NaN E4M3 weight")
    block_scale = np.ldexp(
        np.ones(stored_scales.shape, dtype=np.float32), stored_scales.astype(np.int32) - 127
    )
    with np.errstate(over="ignore", invalid="ignore"):
        values.reshape(OUTPUT_ROWS, -1, 32)[:] *= block_scale[:, :, None]
    return values


def run_dequant_checks(root, facts, key):
    blobs = decode_blobs(facts, key)
    weight, scale, amax, denominator, name, expert, rows = make_fake_tensors(blobs, facts, key)
    module = load_converter_module(root, root / CONVERTER_REL)
    converted = module._dequant_expert_chunk(
        lambda: weight, lambda: scale,
        (lambda: amax) if amax is not None else None,
        (lambda: denominator) if denominator is not None else None,
        name, expert, rows,
    )
    reference = independent_nvfp4_reference(blobs) if key == "nvfp4" else independent_mxfp8_reference(blobs)
    converted_bytes = converted.tobytes()
    reference_bytes = reference.tobytes()
    differing = (
        sum(left != right for left, right in zip(converted_bytes, reference_bytes))
        if len(converted_bytes) == len(reference_bytes) else -1
    )
    prefix = "nv" if key == "nvfp4" else "mx"
    result = {
        prefix + "_converter_output_shape": bool(
            converted.dtype == np.float32 and list(converted.shape) == [OUTPUT_ROWS, OUTPUT_COLS]
        ),
        prefix + "_converter_output_digest": sha256_bytes(converted_bytes) == (
            NV_OUTPUT_SHA256 if key == "nvfp4" else MX_OUTPUT_SHA256
        ),
        prefix + "_reference_output_digest": sha256_bytes(reference_bytes) == (
            NV_OUTPUT_SHA256 if key == "nvfp4" else MX_OUTPUT_SHA256
        ),
        prefix + "_converter_ref_bit_exact": converted_bytes == reference_bytes,
        prefix + "_finite_values": bool(
            converted.size == OUTPUT_VALUES and np.isfinite(converted).all()
            and reference.size == OUTPUT_VALUES and np.isfinite(reference).all()
        ),
    }
    finite_count = int(np.count_nonzero(np.isfinite(converted)))
    return result, differing, finite_count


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
    differing_total = 0
    nv_digest = None
    mx_digest = None
    nv_finite = 0
    mx_finite = 0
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
            "NO_GO", "sentinel_write", failed, counts, info, 0, shown_path,
            NV_OUTPUT_SHA256, MX_OUTPUT_SHA256, 0, 0,
        )
        return summary
    try:
        facts = load_json(root / CONTRACT_REL)
        info.append(BOOTSTRAP_INFO)
        checker_sha = sha256_bytes(Path(__file__).read_bytes())
        checks["frozen_contract"] = check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["source_pins"] = check_source_pins(root)
        checks["converter_needles"] = check_converter_needles(root, facts)
        checks["scope_flags"] = check_scope_flags(facts)
        checks["no_network"] = check_no_network()
        checks["no_probe_read"] = check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )

        checks["nv_embedded_blobs"] = check_embedded_slice_blobs(facts, "nvfp4")
        checks["nv_tensor_metadata"] = check_tensor_metadata(facts, "nvfp4")
        checks["nv_slice_offsets"] = check_slice_offsets(facts, "nvfp4")
        checks["nv_slice_identity"] = check_slice_identity(facts, "nvfp4")
        nv_blobs = decode_blobs(facts, "nvfp4")
        nv_scale = np.frombuffer(nv_blobs["scale"], dtype=np.uint8)
        table = independent_e4m3_table()
        checks["nv_scale_no_nan"] = bool(
            nv_scale.size == NV_SCALE_BYTES and not np.isnan(table[nv_scale]).any()
        )
        nv_computed, nv_diff, nv_finite = run_dequant_checks(root, facts, "nvfp4")
        for name in (
            "nv_converter_output_shape", "nv_converter_output_digest",
            "nv_reference_output_digest", "nv_converter_ref_bit_exact", "nv_finite_values",
        ):
            checks[name] = bool(nv_computed[name])
        nv_digest = NV_OUTPUT_SHA256
        differing_total += nv_diff

        checks["mx_embedded_blobs"] = check_embedded_slice_blobs(facts, "mxfp8")
        checks["mx_tensor_metadata"] = check_tensor_metadata(facts, "mxfp8")
        checks["mx_slice_offsets"] = check_slice_offsets(facts, "mxfp8")
        checks["mx_slice_identity"] = check_slice_identity(facts, "mxfp8")
        mx_blobs = decode_blobs(facts, "mxfp8")
        mx_scale = np.frombuffer(mx_blobs["scale"], dtype=np.uint8)
        checks["mx_scale_no_nan_byte"] = bool(
            mx_scale.size == MX_SCALE_BYTES and not np.any(mx_scale == 255)
        )
        mx_computed, mx_diff, mx_finite = run_dequant_checks(root, facts, "mxfp8")
        for name in (
            "mx_converter_output_shape", "mx_converter_output_digest",
            "mx_reference_output_digest", "mx_converter_ref_bit_exact", "mx_finite_values",
        ):
            checks[name] = bool(mx_computed[name])
        mx_digest = MX_OUTPUT_SHA256
        differing_total += mx_diff

        info.append(
            "evidence: real HF slices from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, N_TENSORS)
        )
        info.append(
            "nvfp4 w2: layer 0 expert 0 rows 0:8:1, weight %d U8 bytes sha256 %s at data_offset %d "
            "(absolute %d), scale %d F8_E4M3 bytes sha256 %s at data_offset %d (absolute %d), "
            "amax %r sha256 %s, denominator %r sha256 %s"
            % (
                NV_WEIGHT_BYTES, NV_WEIGHT_SHA256, EXPECTED_NV_BLOBS["weight"]["data_offset"],
                EXPECTED_NV_BLOBS["weight"]["absolute_offset"], NV_SCALE_BYTES, NV_SCALE_SHA256,
                EXPECTED_NV_BLOBS["scale"]["data_offset"], EXPECTED_NV_BLOBS["scale"]["absolute_offset"],
                NV_AMAX_VALUE, NV_AMAX_SHA256, NV_DENOM_VALUE, NV_DENOM_SHA256,
            )
        )
        info.append(
            "mxfp8 w2: layer 20 expert 0 rows 0:8:1, weight %d F8_E4M3 bytes sha256 %s at data_offset %d "
            "(absolute %d), scale %d U8 bytes sha256 %s at data_offset %d (absolute %d)"
            % (
                MX_WEIGHT_BYTES, MX_WEIGHT_SHA256, EXPECTED_MX_BLOBS["weight"]["data_offset"],
                EXPECTED_MX_BLOBS["weight"]["absolute_offset"], MX_SCALE_BYTES, MX_SCALE_SHA256,
                EXPECTED_MX_BLOBS["scale"]["data_offset"], EXPECTED_MX_BLOBS["scale"]["absolute_offset"],
            )
        )
        nv_ok = all(checks[name] for name in (
            "nv_converter_output_shape", "nv_converter_output_digest",
            "nv_reference_output_digest", "nv_converter_ref_bit_exact", "nv_finite_values",
        ))
        if nv_ok:
            info.append(
                "bit-exact nvfp4: converter and independent E2M1/E4M3 reference both produce shape 8x1152 "
                "float32 sha256 %s over %d finite values; differing bytes %d/%d"
                % (NV_OUTPUT_SHA256, nv_finite, nv_diff, OUTPUT_BYTES)
            )
        else:
            info.append(
                "nvfp4 dequant parity FAILED: converter/reference differing bytes %d/%d; "
                "the verdict is NO_GO and the digest checks are authoritative"
                % (nv_diff, OUTPUT_BYTES)
            )
        mx_ok = all(checks[name] for name in (
            "mx_converter_output_shape", "mx_converter_output_digest",
            "mx_reference_output_digest", "mx_converter_ref_bit_exact", "mx_finite_values",
        ))
        if mx_ok:
            info.append(
                "bit-exact mxfp8: converter and independent E4M3/UE8M0 reference both produce shape 8x1152 "
                "float32 sha256 %s over %d finite values; differing bytes %d/%d"
                % (MX_OUTPUT_SHA256, mx_finite, mx_diff, OUTPUT_BYTES)
            )
        else:
            info.append(
                "mxfp8 dequant parity FAILED: converter/reference differing bytes %d/%d; "
                "the verdict is NO_GO and the digest checks are authoritative"
                % (mx_diff, OUTPUT_BYTES)
            )
        info.append(
            "decode rules: E2M1 levels %s; %s; %s; the checker never imports converter tables"
            % (str(E2M1_LEVELS), E4M3_RULE, UE8M0_RULE)
        )
        info.append(
            "scale bytes: nvfp4 E4M3 decodes to no NaN; mxfp8 UE8M0 min %d max %d, no byte 255 NaN"
            % (int(mx_scale.min()), int(mx_scale.max()))
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s"
            % (BASE_REL, BASE_SHA256, LAZY_REL, LAZY_SHA256)
        )
        info.append(CORRECTION_NOTE)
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
        summary = build_summary(
            verdict, blocker, checks, counts, info, differing_total, shown_path,
            nv_digest, mx_digest, nv_finite, mx_finite,
        )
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
