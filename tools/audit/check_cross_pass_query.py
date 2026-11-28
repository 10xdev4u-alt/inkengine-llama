#!/usr/bin/env python3
"""Offline, fail-closed bit-exact gate for the real-weight cross-pass message query export."""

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
CONTRACT_REL = "tools/audit/CROSS_PASS_QUERY.json"
SUMMARY_REL = "tools/audit/M54_CROSS_PASS_QUERY_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "real-weight cross-pass message query export bit-exactness on rows 0:2 of q and "
    "kv from the 3-pass loop; rows 2:24 are zero padding, not real weights; no full "
    "checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M54 embeds two bounded real HF cross-pass query slices fetched out of band. The "
    "offline checker builds a minimal converter instance with the real 3-pass loop "
    "config, derives filtered names with filter_tensors, consumes both modify_tensors "
    "generators, checks _query_kinds, format_tensor_name and tensor_force_quant, and "
    "compares the block 6 exported query with independent numpy.stack and torch.stack "
    "references. Only rows 0:2 are real; rows 2:24 are zero padding required by the "
    "whole-tensor shape validator and are not claimed as real weights. Scope is the "
    "i=0 export bit-exactness plus all 12 emitted names and shapes for the real "
    "topology: no full checkpoint conversion, no tensor or logits parity, no engine "
    "run, no graph execution, no timing and no speed claim."
)
DOC_NOTE = "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and an independent ModelOpt reference"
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
TENSOR_COUNT = 1244
JSON_KEY_COUNT = 1245

Q_RAW_SHA256 = "da3070b3c2795d39aaa57ae07f6b306663b3696c3176ce8729c6d334c90f41e8"
KV_RAW_SHA256 = "64d72809775a32e8daa72a4f8aa2a4ad4d1dcfb2cea07c998ad359f01462213b"
STACK_SHA256 = "8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda"
Q_ABS_START = 918624
KV_ABS_START = 697440
Q_DATA_OFFSETS = [770208, 991392]
KV_DATA_OFFSETS = [549024, 770208]
SLICE_BYTES = 18432
SLICE_VALUES = 4608
FULL_ROWS = 24
HIDDEN = 2304
FULL_TENSOR_BYTES = 221184
EXPORT_SHAPE = [4, 2304]
EXPORT_BYTES = 36864
EXPORT_VALUES = 9216

CORE_START = 6
CORE_END = 18
NUM_PASSES = 3
GATE_RANK = 64
IS_VARLOOP = False
N_BLOCKS = 24
BLOCK_COUNT = 12
FIRST_BLOCK = 6
LAST_BLOCK = 17
MODEL_ARCH_NAME = "INKLING2_LOOP"
ZERO_PADDED_ROWS = "2:24"

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "1be2c2a5615d5f7f0e13a948628b13cf1da5187f07ca9946244fe0c397a8c0e8"

CONVERTER_NEEDLES = [
    'name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '"model.middle_cycle_cross_pass_queries": "q",',
    '"model.middle_cycle_cross_pass_kv_queries": "kv",',
    'if new_name.endswith(("loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight")):',
    'query = torch.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])',
    'yield self.format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, start + i, ".weight"), query',
    'if q.shape[0] != 2 * (self.loop["core_end"] - start) or kv.shape != q.shape:',
]
ALL_NEEDLES = list(CONVERTER_NEEDLES)

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_LOOP = {
    "core_start": CORE_START,
    "core_end": CORE_END,
    "num_passes": NUM_PASSES,
    "gate_rank": GATE_RANK,
    "is_varloop": IS_VARLOOP,
}

EXPECTED_QUERY_KINDS = {
    "model.middle_cycle_cross_pass_queries": "q",
    "model.middle_cycle_cross_pass_kv_queries": "kv",
    "model.cross_pass_messages.queries": "q",
    "model.cross_pass_messages.kv_queries": "kv",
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
    "json_key_count": JSON_KEY_COUNT,
    "n_tensors": TENSOR_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The two bounded cross-pass query slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded bytes; it makes "
        "no network calls and opens no cached checkpoint file. Slice byte ranges use "
        "absolute file offsets, which are data_base_offset plus the header data_offsets. "
        "Rows 2:24 of both full tensors are zero padding for the converter shape "
        "validator, not real weights and not verified. The header JSON has 1245 keys, "
        "one of which is __metadata__, so the actual tensor count is 1244."
    ),
    "slice_ranges": {
        "q": "bytes=918624-937055",
        "kv": "bytes=697440-715871",
    },
    "url": HF_URL,
}

EXPECTED_SLICES = {
    "q": {
        "absolute_start": Q_ABS_START,
        "data_offsets": Q_DATA_OFFSETS,
        "dtype": "F32",
        "export_kind": "q",
        "filtered_tensor": "model.middle_cycle_cross_pass_queries",
        "n_dims": 2,
        "row_slice": [0, 2, 1],
        "shape": [FULL_ROWS, HIDDEN],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": Q_RAW_SHA256,
        "source_tensor": "model.llm.middle_cycle_cross_pass_queries",
        "zero_padded_rows": ZERO_PADDED_ROWS,
    },
    "kv": {
        "absolute_start": KV_ABS_START,
        "data_offsets": KV_DATA_OFFSETS,
        "dtype": "F32",
        "export_kind": "kv",
        "filtered_tensor": "model.middle_cycle_cross_pass_kv_queries",
        "n_dims": 2,
        "row_slice": [0, 2, 1],
        "shape": [FULL_ROWS, HIDDEN],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": KV_RAW_SHA256,
        "source_tensor": "model.llm.middle_cycle_cross_pass_kv_queries",
        "zero_padded_rows": ZERO_PADDED_ROWS,
    },
}

EXPECTED_EXPORT = {
    "block_count": BLOCK_COUNT,
    "bytes_per_tensor": EXPORT_BYTES,
    "dtype": "F32",
    "first_block": FIRST_BLOCK,
    "first_name": "blk.6.loop_msg_query.weight",
    "force_quant_int": 0,
    "force_quant_name": "F32",
    "format_key": "LOOP_MSG_QUERY",
    "last_block": LAST_BLOCK,
    "last_name": "blk.17.loop_msg_query.weight",
    "name_pattern": "blk.{bid}.loop_msg_query.weight",
    "real_stack_order": "q0, kv0, kv1, q1",
    "shape": EXPORT_SHAPE,
    "values_per_tensor": EXPORT_VALUES,
    "verified_block": FIRST_BLOCK,
}

EXPECTED_REFERENCE = {
    "kind": "independent numpy.stack and torch.stack of q[0], kv[0], kv[1], q[1] from the embedded real rows",
    "numpy_and_torch_agree": True,
    "output_bytes": EXPORT_BYTES,
    "output_sha256": STACK_SHA256,
    "output_values": EXPORT_VALUES,
    "padding_note": (
        "rows 2:24 of q and kv are zero padding for the converter shape validator, "
        "not real weights and not verified"
    ),
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "filter_method": "filter_tensors",
    "format_method": "format_tensor_name",
    "modify_method": "modify_tensors",
    "needles": ALL_NEEDLES,
    "path": CONVERTER_REL,
    "quant_method": "tensor_force_quant",
    "query_kinds_attr": "_query_kinds",
    "sha256": CONVERTER_SHA256,
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
    "gguf_tensor_mapping": {"path": TENSOR_MAPPING_REL, "sha256": TENSOR_MAPPING_SHA256},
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
    "export": EXPECTED_EXPORT,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "loop": EXPECTED_LOOP,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "query_kinds": EXPECTED_QUERY_KINDS,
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
    "base_sha256", "block6_export_sha256", "block6_finite_values",
    "block6_numpy_stack_sha256", "block6_torch_stack_sha256", "blocker",
    "check_counts", "checks", "constants_sha256", "converter_sha256",
    "cycle_audit_required", "description", "differing_bytes", "emitted_tensor_count",
    "frozen_on", "full_checkpoint", "info", "item_b", "kv_slice_sha256",
    "lazy_sha256", "no_engine_run", "no_graph_execution", "no_timing", "note",
    "q_slice_sha256", "real_weight_slice", "scope", "speed_claim", "summary_path",
    "tensor_mapping_sha256", "verdict", "zero_padding_rows",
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
    "loop_config_live",
    "query_kinds_live",
    "filter_names_live",
    "format_and_quant_live",
    "emitted_names_shapes_live",
    "shape_validator_rejects_mismatch_live",
    "block6_numpy_stack_digest",
    "block6_torch_stack_digest",
    "stack_cross_reference_bit_exact",
    "block6_live_export_bit_exact",
    "block6_live_export_digest",
    "block6_finite_values",
    "zero_padding_is_zero",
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
LIVE_CHECK_NAMES = [
    "loop_config_live", "query_kinds_live", "filter_names_live",
    "format_and_quant_live", "emitted_names_shapes_live",
    "shape_validator_rejects_mismatch_live", "block6_numpy_stack_digest",
    "block6_torch_stack_digest", "stack_cross_reference_bit_exact",
    "block6_live_export_bit_exact", "block6_live_export_digest",
    "block6_finite_values", "zero_padding_is_zero",
]
DIFF_KEYS = ("block6_live_vs_numpy", "block6_live_vs_torch", "numpy_vs_torch")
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
                  finite_values=0, digests=None, emitted_count=0):
    if digests is None:
        digests = {"numpy": None, "torch": None, "live": None}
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
        "q_slice_sha256": Q_RAW_SHA256,
        "kv_slice_sha256": KV_RAW_SHA256,
        "block6_export_sha256": digests["live"],
        "block6_numpy_stack_sha256": digests["numpy"],
        "block6_torch_stack_sha256": digests["torch"],
        "block6_finite_values": finite_values,
        "emitted_tensor_count": emitted_count,
        "zero_padding_rows": ZERO_PADDED_ROWS,
        "differing_bytes": dict(differing),
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {key: 0 for key in DIFF_KEYS}, summary_path,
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
        if facts.get("export") != EXPECTED_EXPORT:
            return False
        if facts.get("loop") != EXPECTED_LOOP:
            return False
        if facts.get("query_kinds") != EXPECTED_QUERY_KINDS:
            return False
        if facts.get("reference") != EXPECTED_REFERENCE:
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
            if stop - start != FULL_TENSOR_BYTES:
                return False
            if entry["row_slice"] != expected["row_slice"]:
                return False
            if entry["source_tensor"] != expected["source_tensor"]:
                return False
            if entry["filtered_tensor"] != expected["filtered_tensor"]:
                return False
            if entry["export_kind"] != expected["export_kind"]:
                return False
            if entry["dtype"] != "F32" or entry["n_dims"] != 2:
                return False
            if entry["shape"] != [FULL_ROWS, HIDDEN]:
                return False
            if entry["slice_bytes"] != SLICE_BYTES:
                return False
            if entry["zero_padded_rows"] != ZERO_PADDED_ROWS:
                return False
            want_range = (
                entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1,
            )
            if parse_byte_range(prov["slice_ranges"][name]) != want_range:
                return False
        if SLICE_BYTES != 2 * HIDDEN * 4 or EXPORT_BYTES != 4 * HIDDEN * 4:
            return False
        if EXPORT_BYTES != EXPECTED_EXPORT["bytes_per_tensor"]:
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
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(pinned == ALL_NEEDLES and converter_text and all(needle in converter_text for needle in ALL_NEEDLES))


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
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required", "frozen_on", "summary_path", "item_b", "zero_padding_rows"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    for key in ("converter_sha256", "q_slice_sha256", "kv_slice_sha256"):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256",
                "block6_export_sha256", "block6_numpy_stack_sha256", "block6_torch_stack_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != set(DIFF_KEYS):
        return False
    if any(not is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    for key in ("block6_finite_values", "emitted_tensor_count"):
        if not is_int(summary[key]) or summary[key] < 0:
            return False
    return "sentinel" not in summary


def decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in ("q", "kv")
    }


def build_full_tensor(raw_slice):
    """Full [24,2304] F32 tensor: embedded real rows 0:2 plus honest zero padding."""
    real = torch.frombuffer(bytearray(raw_slice), dtype=torch.float32).reshape(2, HIDDEN)
    padding = torch.zeros((FULL_ROWS - 2, HIDDEN), dtype=torch.float32)
    return torch.cat((real, padding), dim=0)


def numpy_stack_from_blobs(q_bytes, kv_bytes):
    """Independent reference: no torch, no converter, no gguf."""
    q = np.frombuffer(q_bytes, dtype="<f4").reshape(2, HIDDEN)
    kv = np.frombuffer(kv_bytes, dtype="<f4").reshape(2, HIDDEN)
    return np.stack([q[0], kv[0], kv[1], q[1]])


def torch_stack_from_blobs(q_bytes, kv_bytes):
    """Second independent reference through torch only."""
    q = torch.frombuffer(bytearray(q_bytes), dtype=torch.float32).reshape(2, HIDDEN)
    kv = torch.frombuffer(bytearray(kv_bytes), dtype=torch.float32).reshape(2, HIDDEN)
    return torch.stack([q[0], kv[0], kv[1], q[1]])


def count_differing_bytes(left, right):
    return sum(a != b for a, b in zip(left, right)) if len(left) == len(right) else -1


def load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m54_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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


def make_minimal_instance(module, loop=None):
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
    dummy._queries = {}
    dummy.loop = dict(EXPECTED_LOOP if loop is None else loop)
    dummy.tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
    return dummy, gguf, cls


def run_real_code_checks(facts, module, blobs, info):
    """Call the real query paths and compare the block 6 export with independent stacks."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    differing = {key: 0 for key in DIFF_KEYS}
    finite = 0
    digests = {"numpy": None, "torch": None, "live": None}
    emitted_count = 0
    try:
        dummy, gguf, cls = make_minimal_instance(module)
        filtered_q, _ = cls.filter_tensors((facts["slice"]["q"]["source_tensor"], lambda: None))
        filtered_kv, _ = cls.filter_tensors((facts["slice"]["kv"]["source_tensor"], lambda: None))
        result["filter_names_live"] = bool(
            filtered_q == facts["slice"]["q"]["filtered_tensor"]
            and filtered_kv == facts["slice"]["kv"]["filtered_tensor"]
        )
        kinds = cls._query_kinds
        result["query_kinds_live"] = bool(
            kinds == facts["query_kinds"] == EXPECTED_QUERY_KINDS
            and kinds.get(filtered_q) == "q" and kinds.get(filtered_kv) == "kv"
        )
        result["loop_config_live"] = bool(
            dummy.loop == facts["loop"] == EXPECTED_LOOP
            and dummy.loop["num_passes"] == NUM_PASSES
            and dummy.loop["is_varloop"] is False
            and dummy.loop["core_end"] - dummy.loop["core_start"] == BLOCK_COUNT
        )
        qname = dummy.format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, FIRST_BLOCK, ".weight")
        quant = dummy.tensor_force_quant(filtered_q, qname, FIRST_BLOCK, 2)
        result["format_and_quant_live"] = bool(
            qname == facts["export"]["first_name"] == EXPECTED_EXPORT["first_name"]
            and quant == gguf.GGMLQuantizationType.F32
            and int(quant) == facts["export"]["force_quant_int"] == 0
        )

        q_full = build_full_tensor(blobs["q"])
        kv_full = build_full_tensor(blobs["kv"])
        first_emitted = list(dummy.modify_tensors(q_full, filtered_q, None))
        second_emitted = list(dummy.modify_tensors(kv_full, filtered_kv, None))
        emitted = first_emitted + second_emitted
        emitted_count = len(emitted)
        names = [name for name, _ in emitted]
        expected_names = [
            "blk.%d.loop_msg_query.weight" % (FIRST_BLOCK + i) for i in range(BLOCK_COUNT)
        ]
        result["emitted_names_shapes_live"] = bool(
            first_emitted == []
            and names == expected_names
            and names[0] == facts["export"]["first_name"]
            and names[-1] == facts["export"]["last_name"]
            and all(
                tuple(tensor.shape) == tuple(EXPORT_SHAPE) and tensor.dtype == torch.float32
                for _, tensor in second_emitted
            )
        )

        bad, _, _ = make_minimal_instance(module)
        list(bad.modify_tensors(torch.zeros((FULL_ROWS - 2, HIDDEN), dtype=torch.float32), filtered_q, None))
        rejected = False
        try:
            list(bad.modify_tensors(torch.zeros((FULL_ROWS - 2, HIDDEN), dtype=torch.float32), filtered_kv, None))
        except ValueError:
            rejected = True
        result["shape_validator_rejects_mismatch_live"] = rejected

        np_out = numpy_stack_from_blobs(blobs["q"], blobs["kv"])
        torch_out = torch_stack_from_blobs(blobs["q"], blobs["kv"])
        np_bytes = np_out.astype("<f4", copy=False).tobytes()
        torch_bytes = torch_out.numpy().tobytes()
        live_tensor = second_emitted[0][1] if second_emitted else None
        live_bytes = live_tensor.numpy().tobytes() if live_tensor is not None else b""
        digests["numpy"] = sha256_bytes(np_bytes)
        digests["torch"] = sha256_bytes(torch_bytes)
        digests["live"] = sha256_bytes(live_bytes)
        differing["block6_live_vs_numpy"] = count_differing_bytes(live_bytes, np_bytes)
        differing["block6_live_vs_torch"] = count_differing_bytes(live_bytes, torch_bytes)
        differing["numpy_vs_torch"] = count_differing_bytes(np_bytes, torch_bytes)
        finite = int(np.isfinite(np_out).sum()) if np_out.shape == tuple(EXPORT_SHAPE) else 0
        result["block6_numpy_stack_digest"] = bool(
            digests["numpy"] == STACK_SHA256 == facts["reference"]["output_sha256"]
        )
        result["block6_torch_stack_digest"] = digests["torch"] == STACK_SHA256
        result["stack_cross_reference_bit_exact"] = bool(
            differing["numpy_vs_torch"] == 0 and len(np_bytes) == len(torch_bytes) == EXPORT_BYTES
        )
        result["block6_live_export_bit_exact"] = bool(
            differing["block6_live_vs_numpy"] == 0
            and differing["block6_live_vs_torch"] == 0
            and len(live_bytes) == EXPORT_BYTES
        )
        result["block6_live_export_digest"] = digests["live"] == STACK_SHA256
        result["block6_finite_values"] = bool(
            finite == EXPORT_VALUES
            and bool(torch.isfinite(torch_out).all().item())
            and live_tensor is not None
            and tuple(live_tensor.shape) == tuple(EXPORT_SHAPE)
            and live_tensor.dtype == torch.float32
            and bool(torch.isfinite(live_tensor).all().item())
        )
        result["zero_padding_is_zero"] = bool(
            int(torch.count_nonzero(q_full[2:]).item()) == 0
            and int(torch.count_nonzero(kv_full[2:]).item()) == 0
            and int(torch.count_nonzero(q_full[:2]).item()) > 0
            and int(torch.count_nonzero(kv_full[:2]).item()) > 0
        )
        info.append(
            "live converter: filter_tensors gives %s and %s; both are keys of the real "
            "_query_kinds with values q and kv; format_tensor_name(LOOP_MSG_QUERY, 6, "
            ".weight) gives %s; tensor_force_quant returns F32 with integer value 0"
            % (filtered_q, filtered_kv, qname)
        )
        info.append(
            "topology: loop core 6..18 gives 12 layers, num_passes=3, gate_rank=64, "
            "is_varloop=False; both generators consumed in order q then kv emitted "
            "blk.6.loop_msg_query.weight through blk.17.loop_msg_query.weight, each [4,2304] F32"
        )
        info.append(
            "padding honesty: rows 2:24 of q and kv are zero padding for the whole-tensor "
            "shape validator, not real weights and not verified; only the i=0 block 6 "
            "export is checked against real bytes while all 12 emitted names and shapes "
            "are checked for the real topology"
        )
        info.append(
            "bit-exact: numpy.stack and torch.stack of q0, kv0, kv1, q1 agree with the live "
            "block 6 export; 36864 bytes sha256 %s; differing bytes live/numpy %d/%d, "
            "live/torch %d/%d, numpy/torch %d/%d"
            % (STACK_SHA256, differing["block6_live_vs_numpy"], EXPORT_BYTES,
               differing["block6_live_vs_torch"], EXPORT_BYTES,
               differing["numpy_vs_torch"], EXPORT_BYTES)
        )
        info.append("finite: %d/%d F32 values finite in the block 6 export" % (finite, EXPORT_VALUES))
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result, differing, finite, digests, emitted_count


def run_check(root, out=None, bootstrap=False):
    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = display_summary_path(root, summary_path)
    uncommitted_bootstrap = bool(bootstrap and not is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure_sha256(canonical_path)
    differing = {key: 0 for key in DIFF_KEYS}
    finite = 0
    digests = {"numpy": None, "torch": None, "live": None}
    emitted_count = 0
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
            differing, shown_path, finite, digests, emitted_count,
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
        checks["scope_flags"] = check_scope_flags(facts)
        checks["summary_expectations"] = check_summary_expectations(facts)
        checks["no_network"] = check_no_network()
        checks["no_probe_read"] = check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        module = load_converter_module(root, root / CONVERTER_REL)
        blobs = decode_slices(facts)
        real_code, differing, finite, digests, emitted_count = run_real_code_checks(facts, module, blobs, info)
        for name in LIVE_CHECK_NAMES:
            checks[name] = bool(real_code[name])
        info.append(
            "evidence: real HF cross-pass query slices from %s, header len %d, data base %d, "
            "sha256 %s, %d tensors (%d JSON keys including __metadata__); checker decodes "
            "embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT, JSON_KEY_COUNT)
        )
        info.append(
            "slices: q 18432 F32 bytes sha256 %s at %d; kv 18432 F32 bytes sha256 %s at %d"
            % (Q_RAW_SHA256, Q_ABS_START, KV_RAW_SHA256, KV_ABS_START)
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
        summary = build_summary(
            verdict, blocker, checks, counts, info, differing, shown_path,
            finite, digests, emitted_count,
        )
        summary["base_sha256"] = base_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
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
        print("  %-44s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    counts = summary["check_counts"]
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  emitted_tensors: %d" % summary["emitted_tensor_count"])
    print("  differing_bytes: " + ", ".join(
        "%s %d" % (key, summary["differing_bytes"][key]) for key in DIFF_KEYS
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
