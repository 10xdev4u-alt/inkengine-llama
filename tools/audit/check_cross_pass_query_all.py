#!/usr/bin/env python3
"""Offline, fail-closed bit-exact gate for all 12 real-weight cross-pass query exports."""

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
CONTRACT_REL = "tools/audit/CROSS_PASS_QUERY_ALL.json"
SUMMARY_REL = "tools/audit/M58_CROSS_PASS_QUERY_ALL_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "all 12 LOOP_MSG_QUERY exports compared against real F32 checkpoint bytes; "
    "extends M54 which verified only block 6; no full checkpoint, no engine run, "
    "no timing"
)
SCOPE = (
    "real-weight cross-pass message query export bit-exactness on all 12 core "
    "layers (blocks 6..17) of q and kv from the 3-pass loop; no full checkpoint, "
    "no engine run, no timing"
)
DESCRIPTION = (
    "M58 embeds two bounded real HF cross-pass query banks (all 24 rows each, "
    "221184 bytes per bank) fetched out of band. The offline checker builds a "
    "minimal converter instance with the real 3-pass loop config, derives filtered "
    "names with filter_tensors, consumes both modify_tensors generators in q-then-kv "
    "order, checks _query_kinds, format_tensor_name and tensor_force_quant, and "
    "compares all 12 emitted LOOP_MSG_QUERY tensors (blocks 6..17) with independent "
    "numpy.stack and torch.stack references. This closes M54's explicit residual: "
    "M54 verified only the i=0 block 6 export against real bytes and checked blocks "
    "7..17 for names/shapes/dtype only. Scope is the 12-export bit-exactness on real "
    "bytes: no full checkpoint conversion, no tensor or logits parity, no engine run, "
    "no graph execution, no timing and no speed claim."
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

Q_RAW_SHA256 = "4eb20daee3ddc16eda2d22bc3f6230a69d740c63438b389b6f7e3dc1a15e1b3e"
KV_RAW_SHA256 = "b47a4cb44926ab091354e42edd3262b8935eb8acaedf303fd2e22cace87b07cc"
Q_ABS_START = 918624
KV_ABS_START = 697440
Q_DATA_OFFSETS = [770208, 991392]
KV_DATA_OFFSETS = [549024, 770208]
SLICE_BYTES = 221184
FULL_ROWS = 24
HIDDEN = 2304
EXPORT_SHAPE = [4, 2304]
EXPORT_BYTES = 36864
EXPORT_VALUES = 9216
COMBINED_BYTES = 442368
COMBINED_VALUES = 110592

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
REAL_ROWS = "0:24"

PER_BLOCK_SHA256 = [
    "8661d1d5ea806751da2bbc1f94bca8b4c02b9f0dae08f208691e2e0d9cce1fda",
    "db6f9196148d82cfb90367accb689b7da284b593bd3650126ddbfc662f113381",
    "da1cc7a952fc274663d76da5f7b1e657e5a7b830acdcad74c7db465a165e7c28",
    "47274342b688626fdd933514c7484c8d67083cd2591596e37d23bb7a522d306c",
    "82e22019e5e7de66601a5f4b027e5bec09299c4f62a0df9216541f491cc46fe1",
    "cfd0c639805644755ad7ab03c7aa9500f9a66d14a46b92c95c20fc5ba6d671cc",
    "d2a4f1e0a2147486e0e75eed297a1eb5bcec4f941a8cffccb0180f4b4391211e",
    "c21579b835ff6f44d7abce1dd1d39222fb43fa45088efca524b571e44658291e",
    "2741929dd8a77131ecf0853f5305da87250130a74260d75caa1ed7d7ca433b64",
    "a7b5b35c9404bf94e22f4329885e50c1380d68ebb6a6a926bfae61b64ba89463",
    "71724fdf52427cb58d15c1c474e16e12e99190c710a9c3e3dbd1316112a275b5",
    "a96e3151364d026ea524e5ccc7c8710b34ccde428628576d41b44cf95cbd4cb2",
]
COMBINED_OUTPUT_SHA256 = "583b63f469b4174ffc14e7daaef0c6bc21e29b7e2e36d5847a6878b411cbfe47"

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "f422ef6dc8b719d31d47aad185bdf05ab7f5cfa222884ff650e2d9e4ffec3549"

CONVERTER_NEEDLES = [
    'name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '"model.middle_cycle_cross_pass_queries": "q",',
    '"model.middle_cycle_cross_pass_kv_queries": "kv",',
    'if new_name.endswith(("loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight")):',
    'query = torch.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])',
    'yield self.format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, start + i, ".weight"), query',
    'if q.shape[0] != 2 * (self.loop["core_end"] - start) or kv.shape != q.shape:',
    'for i in range(q.shape[0] // 2):',
]
ALL_NEEDLES = list(CONVERTER_NEEDLES)

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "json_key_count": JSON_KEY_COUNT,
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
    "checker_reads_cache": False,
    "data_base_offset": DATA_BASE_OFFSET,
    "fetched_out_of_band": True,
    "header_range": "bytes=0-148415",
    "header_sha256": HEADER_SHA256,
    "json_key_count": JSON_KEY_COUNT,
    "kv_range": "bytes=697440-918623",
    "n_tensors": TENSOR_COUNT,
    "network_access_in_checker": False,
    "note": (
        "Both full cross-pass query banks were fetched once out of band from the "
        "real HF checkpoint with bounded HTTP range reads. Absolute offsets are "
        "data_base_offset plus the header data_offsets. The checker decodes only "
        "embedded bytes; it makes no network calls and opens no cached checkpoint. "
        "The header JSON has 1245 keys including __metadata__, so the tensor count "
        "is 1244."
    ),
    "q_range": "bytes=918624-1139807",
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
        "row_slice": [0, 24, 1],
        "shape": [FULL_ROWS, HIDDEN],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": Q_RAW_SHA256,
        "source_tensor": "model.llm.middle_cycle_cross_pass_queries",
    },
    "kv": {
        "absolute_start": KV_ABS_START,
        "data_offsets": KV_DATA_OFFSETS,
        "dtype": "F32",
        "export_kind": "kv",
        "filtered_tensor": "model.middle_cycle_cross_pass_kv_queries",
        "n_dims": 2,
        "row_slice": [0, 24, 1],
        "shape": [FULL_ROWS, HIDDEN],
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": KV_RAW_SHA256,
        "source_tensor": "model.llm.middle_cycle_cross_pass_kv_queries",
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
    "real_stack_order": "q[2i], kv[2i], kv[2i+1], q[2i+1]",
    "shape": EXPORT_SHAPE,
    "total_export_bytes": COMBINED_BYTES,
    "total_export_values": COMBINED_VALUES,
    "values_per_tensor": EXPORT_VALUES,
    "verified_blocks": list(range(FIRST_BLOCK, LAST_BLOCK + 1)),
}

EXPECTED_PER_BLOCK = [
    {
        "block": FIRST_BLOCK + i,
        "bytes": EXPORT_BYTES,
        "finite": EXPORT_VALUES,
        "name": "blk.%d.loop_msg_query.weight" % (FIRST_BLOCK + i),
        "sha256": PER_BLOCK_SHA256[i],
        "values": EXPORT_VALUES,
    }
    for i in range(BLOCK_COUNT)
]

EXPECTED_REFERENCE = {
    "combined_output_bytes": COMBINED_BYTES,
    "combined_output_sha256": COMBINED_OUTPUT_SHA256,
    "kind": "independent numpy.stack and torch.stack of q[2i], kv[2i], kv[2i+1], q[2i+1] for i=0..11 from the embedded real banks",
    "numpy_and_torch_agree": True,
    "output_bytes_per_block": EXPORT_BYTES,
    "output_values_per_block": EXPORT_VALUES,
    "per_block": EXPECTED_PER_BLOCK,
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
    "scope": SCOPE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slice": EXPECTED_SLICES,
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "verdict", "blocker", "checks", "check_counts", "info", "note", "scope",
    "description", "speed_claim", "cycle_audit_required", "real_weight_slice",
    "no_weights", "full_checkpoint", "no_engine_run", "no_graph_execution",
    "no_timing", "item_b", "frozen_on", "summary_path", "converter_sha256",
    "base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256",
    "q_slice_sha256", "kv_slice_sha256", "bank_bytes", "real_rows",
    "per_block_digests", "combined_output_sha256", "finite_values",
    "emitted_tensor_count", "verified_blocks", "differing_bytes",
    "per_block_differing_bytes",
}

STATIC_CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "embedded_bank_blobs",
    "bank_identity",
    "frozen_header_provenance",
    "converter_live_sha256",
    "base_live_sha256",
    "tensor_mapping_live_sha256",
    "constants_live_sha256",
    "lazy_live_sha256",
    "dependency_pins",
    "converter_needles",
]
LIVE_CHECK_NAMES = [
    "loop_config_live",
    "query_kinds_live",
    "filter_names_live",
    "format_and_quant_live",
    "emitted_names_shapes_live",
    "shape_validator_rejects_mismatch_live",
    "per_block_numpy_digests",
    "per_block_torch_digests",
    "stack_cross_reference_bit_exact",
    "all_live_exports_bit_exact",
    "all_live_exports_digest",
    "all_finite_values",
    "combined_output_bit_exact",
    "combined_output_digest",
] + ["block%d_bit_exact" % bid for bid in range(FIRST_BLOCK, LAST_BLOCK + 1)]
TAIL_CHECK_NAMES = [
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
CHECK_NAMES = STATIC_CHECK_NAMES + LIVE_CHECK_NAMES + TAIL_CHECK_NAMES
DIFF_KEYS = ("all_live_vs_numpy", "all_live_vs_torch", "numpy_vs_torch")
BLOCK_DIFF_KEYS = ("live_vs_numpy", "live_vs_torch", "numpy_vs_torch")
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


def build_summary(verdict, blocker, checks, counts, info, differing, per_block_differing,
                  finite, finite_blocks, digests, emitted_count, summary_path=SUMMARY_REL):
    numpy_digests = digests.get("numpy", [])
    torch_digests = digests.get("torch", [])
    live_digests = digests.get("live", [])
    combined = digests.get("combined", {"numpy": None, "torch": None, "live": None})
    blocks = []
    for i in range(BLOCK_COUNT):
        blocks.append({
            "block": FIRST_BLOCK + i,
            "live_sha256": live_digests[i] if i < len(live_digests) else None,
            "numpy_sha256": numpy_digests[i] if i < len(numpy_digests) else None,
            "torch_sha256": torch_digests[i] if i < len(torch_digests) else None,
            "frozen_sha256": PER_BLOCK_SHA256[i],
            "finite_values": finite_blocks[i] if i < len(finite_blocks) else 0,
        })
    return {
        "verdict": verdict,
        "blocker": blocker,
        "checks": dict(checks),
        "check_counts": dict(counts),
        "info": list(info),
        "note": NOTE,
        "scope": SCOPE,
        "description": DESCRIPTION,
        "speed_claim": None,
        "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
        "real_weight_slice": True,
        "no_weights": False,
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
        "bank_bytes": SLICE_BYTES,
        "real_rows": REAL_ROWS,
        "per_block_digests": blocks,
        "combined_output_sha256": combined.get("live"),
        "finite_values": finite,
        "emitted_tensor_count": emitted_count,
        "verified_blocks": list(range(FIRST_BLOCK, LAST_BLOCK + 1)),
        "differing_bytes": dict(differing),
        "per_block_differing_bytes": [dict(entry) for entry in per_block_differing],
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    differing = {key: 0 for key in DIFF_KEYS}
    per_block = [{key: 0 for key in BLOCK_DIFF_KEYS} for _ in range(BLOCK_COUNT)]
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], differing, per_block,
        0, [0] * BLOCK_COUNT, {}, 0, summary_path,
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
        if prov.get("header_range") != EXPECTED_PROVENANCE["header_range"]:
            return False
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            start, stop = entry["data_offsets"]
            if not is_int(start) or not is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            if stop - start != SLICE_BYTES:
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
            want_range = (
                entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1,
            )
            if parse_byte_range(prov[expected["export_kind"] + "_range"]) != want_range:
                return False
        if SLICE_BYTES != FULL_ROWS * HIDDEN * 4 or EXPORT_BYTES != 4 * HIDDEN * 4:
            return False
        if COMBINED_BYTES != BLOCK_COUNT * EXPORT_BYTES:
            return False
        if COMBINED_VALUES != BLOCK_COUNT * EXPORT_VALUES:
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and parse_byte_range(EXPECTED_PROVENANCE["header_range"]) == (0, HEADER_BYTES - 1)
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
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required", "frozen_on",
                "summary_path", "item_b", "real_rows"):
        if not isinstance(summary[key], str):
            return False
    if summary["real_weight_slice"] is not True or summary["no_weights"] is not False:
        return False
    for key in ("no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    if summary["item_b"] != "NO_GO_BLOCKED" or summary["real_rows"] != REAL_ROWS:
        return False
    for key in ("converter_sha256", "q_slice_sha256", "kv_slice_sha256", "combined_output_sha256"):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    if summary["bank_bytes"] != SLICE_BYTES or summary["emitted_tensor_count"] != BLOCK_COUNT:
        return False
    if summary["finite_values"] != COMBINED_VALUES:
        return False
    if summary["verified_blocks"] != list(range(FIRST_BLOCK, LAST_BLOCK + 1)):
        return False
    blocks = summary["per_block_digests"]
    if not isinstance(blocks, list) or len(blocks) != BLOCK_COUNT:
        return False
    for i, entry in enumerate(blocks):
        if set(entry) != {"block", "live_sha256", "numpy_sha256", "torch_sha256", "frozen_sha256", "finite_values"}:
            return False
        if entry["block"] != FIRST_BLOCK + i or entry["finite_values"] != EXPORT_VALUES:
            return False
        if entry["frozen_sha256"] != PER_BLOCK_SHA256[i]:
            return False
        for key in ("live_sha256", "numpy_sha256", "torch_sha256"):
            if entry[key] is not None and not is_sha256(entry[key]):
                return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != set(DIFF_KEYS):
        return False
    if any(not is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    per_block_diffs = summary["per_block_differing_bytes"]
    if not isinstance(per_block_diffs, list) or len(per_block_diffs) != BLOCK_COUNT:
        return False
    for entry in per_block_diffs:
        if not isinstance(entry, dict) or set(entry) != set(BLOCK_DIFF_KEYS):
            return False
        if any(not is_int(entry[key]) or entry[key] != 0 for key in BLOCK_DIFF_KEYS):
            return False
    return "sentinel" not in summary


def decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in ("q", "kv")
    }


def build_full_tensor(raw_slice):
    """Full [24,2304] F32 bank built from the embedded real checkpoint bytes."""
    return torch.frombuffer(bytearray(raw_slice), dtype=torch.float32).reshape(FULL_ROWS, HIDDEN)


def numpy_stack_from_blobs(q_bytes, kv_bytes):
    """Independent references for all 12 blocks: no torch, no converter, no gguf."""
    q = np.frombuffer(q_bytes, dtype="<f4").reshape(FULL_ROWS, HIDDEN)
    kv = np.frombuffer(kv_bytes, dtype="<f4").reshape(FULL_ROWS, HIDDEN)
    return np.stack([
        np.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
        for i in range(BLOCK_COUNT)
    ])


def torch_stack_from_blobs(q_bytes, kv_bytes):
    """Second independent reference through torch only."""
    q = torch.frombuffer(bytearray(q_bytes), dtype=torch.float32).reshape(FULL_ROWS, HIDDEN)
    kv = torch.frombuffer(bytearray(kv_bytes), dtype=torch.float32).reshape(FULL_ROWS, HIDDEN)
    return torch.stack([
        torch.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
        for i in range(BLOCK_COUNT)
    ])


def count_differing_bytes(left, right):
    return sum(a != b for a, b in zip(left, right)) if len(left) == len(right) else -1


def load_converter_module(root, path):
    """Load the real converter class from the checked root, never from a cache file."""
    sha = sha256_bytes(path.read_bytes())
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m58_conv_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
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
    """Call the real query paths and compare all 12 exports with independent stacks."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    differing = {key: 0 for key in DIFF_KEYS}
    per_block_differing = [{key: -1 for key in BLOCK_DIFF_KEYS} for _ in range(BLOCK_COUNT)]
    finite = 0
    finite_blocks = [0] * BLOCK_COUNT
    digests = {
        "numpy": [], "torch": [], "live": [],
        "combined": {"numpy": None, "torch": None, "live": None},
    }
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
        list(bad.modify_tensors(q_full[:FULL_ROWS - 2], filtered_q, None))
        rejected = False
        try:
            list(bad.modify_tensors(kv_full, filtered_kv, None))
        except ValueError:
            rejected = True
        result["shape_validator_rejects_mismatch_live"] = rejected

        np_out = numpy_stack_from_blobs(blobs["q"], blobs["kv"])
        torch_out = torch_stack_from_blobs(blobs["q"], blobs["kv"])
        np_bytes = [np_out[i].astype("<f4", copy=False).tobytes() for i in range(BLOCK_COUNT)]
        torch_bytes = [torch_out[i].numpy().tobytes() for i in range(BLOCK_COUNT)]
        live_tensors = [tensor for _, tensor in second_emitted]
        live_bytes = [
            tensor.numpy().tobytes() if isinstance(tensor, torch.Tensor) else b""
            for tensor in live_tensors
        ]
        digests["numpy"] = [sha256_bytes(data) for data in np_bytes]
        digests["torch"] = [sha256_bytes(data) for data in torch_bytes]
        digests["live"] = [sha256_bytes(data) for data in live_bytes]
        combined_np = b"".join(np_bytes)
        combined_torch = b"".join(torch_bytes)
        combined_live = b"".join(live_bytes)
        digests["combined"] = {
            "numpy": sha256_bytes(combined_np),
            "torch": sha256_bytes(combined_torch),
            "live": sha256_bytes(combined_live),
        }

        for i in range(BLOCK_COUNT):
            per_block_differing[i] = {
                "live_vs_numpy": count_differing_bytes(live_bytes[i], np_bytes[i]),
                "live_vs_torch": count_differing_bytes(live_bytes[i], torch_bytes[i]),
                "numpy_vs_torch": count_differing_bytes(np_bytes[i], torch_bytes[i]),
            }
            finite_ok = bool(
                np_out.shape == (BLOCK_COUNT,) + tuple(EXPORT_SHAPE)
                and torch_out.shape == (BLOCK_COUNT,) + tuple(EXPORT_SHAPE)
                and bool(torch.isfinite(torch_out[i]).all().item())
                and live_tensors[i].shape == torch.Size(EXPORT_SHAPE)
                and live_tensors[i].dtype == torch.float32
                and bool(torch.isfinite(live_tensors[i]).all().item())
            )
            finite_blocks[i] = (
                int(np.isfinite(np_out[i]).sum()) if finite_ok else 0
            )
            bid = FIRST_BLOCK + i
            frozen_entry = facts["reference"]["per_block"][i]
            result["block%d_bit_exact" % bid] = bool(
                all(value == 0 for value in per_block_differing[i].values())
                and len(live_bytes[i]) == EXPORT_BYTES
                and digests["numpy"][i] == PER_BLOCK_SHA256[i]
                and digests["torch"][i] == PER_BLOCK_SHA256[i]
                and digests["live"][i] == PER_BLOCK_SHA256[i]
                and frozen_entry == EXPECTED_PER_BLOCK[i]
                and frozen_entry["sha256"] == PER_BLOCK_SHA256[i]
                and finite_blocks[i] == EXPORT_VALUES
            )
        finite = sum(finite_blocks)
        for key, block_key in zip(DIFF_KEYS, BLOCK_DIFF_KEYS):
            counts = [entry[block_key] for entry in per_block_differing]
            differing[key] = -1 if any(count < 0 for count in counts) else sum(counts)
        if not all(
            len(item) == COMBINED_BYTES
            for item in (combined_np, combined_torch, combined_live)
        ):
            differing["all_live_vs_numpy"] = -1
            differing["all_live_vs_torch"] = -1
            differing["numpy_vs_torch"] = -1

        result["per_block_numpy_digests"] = bool(digests["numpy"] == PER_BLOCK_SHA256)
        result["per_block_torch_digests"] = bool(digests["torch"] == PER_BLOCK_SHA256)
        result["stack_cross_reference_bit_exact"] = bool(
            differing["numpy_vs_torch"] == 0
            and len(combined_np) == len(combined_torch) == COMBINED_BYTES
        )
        result["all_live_exports_bit_exact"] = bool(
            differing["all_live_vs_numpy"] == 0
            and differing["all_live_vs_torch"] == 0
            and len(combined_live) == COMBINED_BYTES
        )
        result["all_live_exports_digest"] = bool(
            digests["live"] == PER_BLOCK_SHA256
            and all(
                entry["sha256"] == PER_BLOCK_SHA256[i]
                for i, entry in enumerate(facts["reference"]["per_block"])
            )
        )
        result["all_finite_values"] = bool(
            finite == COMBINED_VALUES and all(value == EXPORT_VALUES for value in finite_blocks)
        )
        result["combined_output_bit_exact"] = bool(
            combined_np == combined_torch == combined_live
            and len(combined_live) == COMBINED_BYTES
        )
        result["combined_output_digest"] = bool(
            digests["combined"]["numpy"] == COMBINED_OUTPUT_SHA256
            and digests["combined"]["torch"] == COMBINED_OUTPUT_SHA256
            and digests["combined"]["live"] == COMBINED_OUTPUT_SHA256
            and facts["reference"]["combined_output_sha256"] == COMBINED_OUTPUT_SHA256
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
        bit_exact_ok = (
            differing["all_live_vs_numpy"] == 0
            and differing["all_live_vs_torch"] == 0
            and differing["numpy_vs_torch"] == 0
            and digests["numpy"] == PER_BLOCK_SHA256
            and digests["torch"] == PER_BLOCK_SHA256
            and digests["live"] == PER_BLOCK_SHA256
            and digests["combined"]["numpy"] == COMBINED_OUTPUT_SHA256
            and digests["combined"]["torch"] == COMBINED_OUTPUT_SHA256
            and digests["combined"]["live"] == COMBINED_OUTPUT_SHA256
        )
        info.append(
            ("weight honesty: both 24x2304 F32 banks are real checkpoint rows, not padding; "
             "no zero padding is used and no full checkpoint is converted")
            if bit_exact_ok else
            "weight honesty check FAILED: embedded banks do not reproduce the frozen digests; "
            "no real-weight claim is made"
        )
        info.append(
            ("bit-exact: numpy.stack and torch.stack of q[2i], kv[2i], kv[2i+1], q[2i+1] "
             "agree byte-for-byte with all 12 live exports; each block has 36864 bytes with "
             "its own frozen sha256, and the concatenated 442368 bytes have sha256 %s; "
             if bit_exact_ok else
             "bit-exact check FAILED: stacks/live exports do not match the frozen digests; "
             "measured combined sha256 live %s, expected %s; ")
            % ((COMBINED_OUTPUT_SHA256,) if bit_exact_ok
               else (digests["combined"]["live"] or "unavailable", COMBINED_OUTPUT_SHA256))
            + "differing bytes live/numpy %d, live/torch %d, numpy/torch %d"
            % (differing["all_live_vs_numpy"], differing["all_live_vs_torch"],
               differing["numpy_vs_torch"])
        )
        info.append("finite: %d/%d F32 values finite across all 12 exports" % (finite, COMBINED_VALUES))
        info.append(
            ("M54 closure: all 12 core-layer exports are verified against real bytes; "
             "M54 verified only block 6 and checked blocks 7..17 for names/shapes/dtype")
            if bit_exact_ok else
            "M54 closure check FAILED: all 12 core-layer exports are not verified against real bytes"
        )
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result, differing, per_block_differing, finite, finite_blocks, digests, emitted_count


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
    per_block_differing = [{key: 0 for key in BLOCK_DIFF_KEYS} for _ in range(BLOCK_COUNT)]
    finite = 0
    finite_blocks = [0] * BLOCK_COUNT
    digests = {}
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
            differing, per_block_differing, finite, finite_blocks, digests,
            emitted_count, shown_path,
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
        checks["embedded_bank_blobs"] = check_embedded_slice_blobs(facts)
        checks["bank_identity"] = check_slice_identity(facts)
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
        (real_code, differing, per_block_differing, finite, finite_blocks,
         digests, emitted_count) = run_real_code_checks(facts, module, blobs, info)
        for name in LIVE_CHECK_NAMES:
            checks[name] = bool(real_code[name])
        info.append(
            "evidence: real HF cross-pass query banks from %s, header len %d, data base %d, "
            "sha256 %s, %d tensors (%d JSON keys including __metadata__); checker decodes "
            "embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT, JSON_KEY_COUNT)
        )
        info.append(
            "banks: q 221184 F32 bytes sha256 %s at %d; kv 221184 F32 bytes sha256 %s at %d"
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
            verdict, blocker, checks, counts, info, differing, per_block_differing,
            finite, finite_blocks, digests, emitted_count, shown_path,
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
    for entry in summary["per_block_digests"]:
        print("  block%d sha256 %s" % (entry["block"], entry["live_sha256"]))
    print("  combined sha256: %s" % summary["combined_output_sha256"])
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
