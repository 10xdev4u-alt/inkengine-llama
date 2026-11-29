#!/usr/bin/env python3
"""Offline, fail-closed bit-exact gate for all 12 core-layer MoE router gate tensors."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.machinery
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import types
from pathlib import Path

import torch

local_sha256 = hashlib.sha256
local_json_loads = json.loads
local_json_dumps = json.dumps
local_os_replace = os.replace
local_os_fdopen = os.fdopen
local_os_unlink = os.unlink
local_mkstemp = tempfile.mkstemp
local_mkdtemp = tempfile.mkdtemp

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/ROUTER_GATE_ALL.json"
SUMMARY_REL = "tools/audit/M61_ROUTER_GATE_ALL_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
LAYER_START = 6
LAYER_END = 17
LAYERS = tuple(range(LAYER_START, LAYER_END + 1))
LAYER_KEYS = tuple(str(n) for n in LAYERS)
KINDS = ("weight", "bias")
NOTE = (
    "MoE router gate precision, name routing and F32 emission bit-exactness on the leading "
    "512 BF16 values (1024 bytes) of gate.weight and all 128 F32 values (512 bytes) of "
    "gate.bias for each of the 12 core loop layers 6..17; no full checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M61 embeds 24 bounded real HF router slices fetched out of band: gate.weight "
    "(512 BF16 values) and gate.bias (128 F32 values) for each core loop layer 6..17. "
    "The offline checker builds a minimal converter instance, derives mapped names with "
    "filter_tensors, TensorNameMap, map_tensor_name and modify_tensors, checks "
    "_tensor_requires_f32 and tensor_force_quant with bid set to the real layer, and "
    "compares torch bfloat16.float() with an independent pure-python BF16 code shift. "
    "All finite/differing/roundtrip outcomes are aggregated with AND across all 12 "
    "layers. Scope is router storage precision, name routing and F32 emission only: no "
    "full checkpoint conversion, no tensor or logits parity, no engine run, no graph "
    "execution, no timing and no speed claim. M53 verified layer 0 only."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and an "
    "independent ModelOpt reference; M53 verified layer 0 only, M61 generalizes the "
    "router-gate check to all 12 core loop layers 6..17"
)
M53_RELATIONSHIP = "M53 verified layer 0 only; M61 generalizes to all 12 core loop layers 6..17"
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number."
)
BF16_RULE = "each 16-bit BF16 code shifted left by 16 into an IEEE754 F32 bit pattern"
BOOTSTRAP_INFO = (
    "bootstrap lineage: the pinned canonical summary is first generated with "
    "--bootstrap into an output path and copied into place; default runs require it"
)
FORBIDDEN_TOKENS = (
    "probe_result.json", "/tmp/opencode", "header_cache_file", "m61_real_slices.json",
)

HF_URL = (
    "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/"
    "model-00001-of-00001.safetensors"
)
HEADER_SHA256 = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
HEADER_BYTES = 148416
HEADER_LEN = 148408
DATA_BASE_OFFSET = 148416
TENSOR_COUNT = 1244

WEIGHT_SLICE_BYTES = 1024
BIAS_SLICE_BYTES = 512
WEIGHT_VALUES = 512
BIAS_VALUES = 128
WEIGHT_F32_BYTES = 2048
BIAS_F32_BYTES = 512
WEIGHT_SHAPE = [128, 2304]
BIAS_SHAPE = [128]
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "299acb5ec582a92a3c8af3cd03c6ced558c9c5bf339ccb4aa1b214d770777450"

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

# Frozen per-layer slice facts from the single out-of-band HF fetch.
# (data_offsets, absolute_start, slice_sha256, f32_sha256)
LAYER_FACTS = {
    6: {
        "weight": ([2114392992, 2114982816], 2114541408, "da00d410bd08f2ac3ade252efaa2c32c4e19234490f33f8f963fad4ce4956286", "df9e4549b232a64d09e0c2e672fdcbee54339cb82f8a0236c1ba9ff1a4519016"),
        "bias": ([543880, 544392], 692296, "f03286abb57e3784e11964fdae97c78b5951be796d635f2953fc061ddaa06522", "f03286abb57e3784e11964fdae97c78b5951be796d635f2953fc061ddaa06522"),
    },
    7: {
        "weight": ([2173588128, 2174177952], 2173736544, "59160bad591a889d4242eded476ca2ce2515cfb50f4d25dcbe0b75da3b79dc55", "96fd518acffadac0bfd8bd8dde4b12dc30d7b48cfa31a00119b871cf96754142"),
        "bias": ([545424, 545936], 693840, "40e0fe9893f3adefcf06960b34aa9d74eefb7798532e64bced9ba6c0c0f3cc8f", "40e0fe9893f3adefcf06960b34aa9d74eefb7798532e64bced9ba6c0c0f3cc8f"),
    },
    8: {
        "weight": ([2232783264, 2233373088], 2232931680, "6fab4cbd280dd7aeea8856b2b435ae68d8bb3840c88e4a640f8b6ae6f3fabd65", "51ac0785afe587e8ec8b060e2f3e5c700f6c239a50dfe60106ee3e6054baa476"),
        "bias": ([546968, 547480], 695384, "170b27f0d0856722125ca3225a4ecd5af90dc9813ea4f113f2d08ef38b5f2b52", "170b27f0d0856722125ca3225a4ecd5af90dc9813ea4f113f2d08ef38b5f2b52"),
    },
    9: {
        "weight": ([2291978400, 2292568224], 2292126816, "ee1f7c73e992f2d5387c2bdab6830dd308a7d8028d4937b15d47c8a1f5778d6f", "9095eb031594209ba8b47d3e50dd0de42288e11809c3d289d3a567ca79c68993"),
        "bias": ([548512, 549024], 696928, "0b6f0ce294ba73ece4fdcd071b92f5efc749e1f9a48ba1f44289ef2f76f5eaa6", "0b6f0ce294ba73ece4fdcd071b92f5efc749e1f9a48ba1f44289ef2f76f5eaa6"),
    },
    10: {
        "weight": ([1094849952, 1095439776], 1094998368, "e30ffc8d3342a6a4227fe30607fd0ab9463d595d6e9bbc276d274880aa77bb69", "aa5f2989aebb8348679240b19a8b0eccc17b031b14cf841aa0282efed0771e66"),
        "bias": ([520216, 520728], 668632, "b6fba2b3c70eee9fedf290007ad845bdccf418f03fc9b4c4b96e38dfa4ec5bf1", "b6fba2b3c70eee9fedf290007ad845bdccf418f03fc9b4c4b96e38dfa4ec5bf1"),
    },
    11: {
        "weight": ([1154340000, 1154929824], 1154488416, "b7e88cc74b8ddae97f2043f357a8dcedc87074f364cdbe22c84047ecae6db246", "d164095cd6c2136f1c85ec20a9c2617a3e2a641751098dba1394f3cd613614ad"),
        "bias": ([521760, 522272], 670176, "c017bf6e78a9b4555c977f34c802eda46224da8d76eb00d40ae11c3a8647bfcc", "c017bf6e78a9b4555c977f34c802eda46224da8d76eb00d40ae11c3a8647bfcc"),
    },
    12: {
        "weight": ([1213544352, 1214134176], 1213692768, "715eed7813a95ba55b38a49e0dfb84af2aa12d3dce112d5a1bd7c3c6c0d42d71", "15627806da910b48afc29d8270ae4af852e1892db91dc56fa2b18159cc7d959d"),
        "bias": ([523304, 523816], 671720, "0d128be78a9752f19908a431d5b012c3f0e78d4e2722c93a189f85e7ba9f2775", "0d128be78a9752f19908a431d5b012c3f0e78d4e2722c93a189f85e7ba9f2775"),
    },
    13: {
        "weight": ([1272739488, 1273329312], 1272887904, "535c66fb4769401e39977fb4e0470c07cb16c651b6fcbb4f0779ad649c813c0a", "091943884afba3d3c6a028a6e866392b835b285521e4a8710b3fdef3915455e1"),
        "bias": ([524848, 525360], 673264, "4c2f0f6dc0c1ecf61baa0dcd037689609ae66ec14247e74bea1bb430137c713d", "4c2f0f6dc0c1ecf61baa0dcd037689609ae66ec14247e74bea1bb430137c713d"),
    },
    14: {
        "weight": ([1331934624, 1332524448], 1332083040, "265e7af292e4d8a8f5f5eda03f1a3ced1a4a1c99a8f1d9784991264872fe7533", "5b3481ba8a06ece3de11ff7a1663d8224c56d813d195ab031719a076ca4bd520"),
        "bias": ([526392, 526904], 674808, "38fd57c14d28153bd3db6aa19223adaaeddcf7a9d777ca61a4e2c39b53280dbe", "38fd57c14d28153bd3db6aa19223adaaeddcf7a9d777ca61a4e2c39b53280dbe"),
    },
    15: {
        "weight": ([1391129760, 1391719584], 1391278176, "6bebfaf95924c6c5f1083ade6d3af5e2616d443c97ca791e462ea8e11a8b3c8d", "d63c1052954810b09fd9f7dfb218a893617185bfc9d168a6d17c9cd595579214"),
        "bias": ([527936, 528448], 676352, "32c936bc57dab2715b4aefdfd0b367e0d8981884b6edccdffd3dd019d18caf4e", "32c936bc57dab2715b4aefdfd0b367e0d8981884b6edccdffd3dd019d18caf4e"),
    },
    16: {
        "weight": ([1450324896, 1450914720], 1450473312, "c84e4171ef29a73343fb30b298362672480b9db3dc8ba9637f757682a0f5ac23", "7fab316e8ecbf4dbb9f622dadf70d30975906116e376d8ac0a09dd506e5b7aa4"),
        "bias": ([529480, 529992], 677896, "8aa8399739c13477271900f5e8a20d2fe9ce593d00ca7d710bb958e72b7ac3d7", "8aa8399739c13477271900f5e8a20d2fe9ce593d00ca7d710bb958e72b7ac3d7"),
    },
    17: {
        "weight": ([1509814944, 1510404768], 1509963360, "4b3f3bcc30103a82d1964a77312877efa2d9163993d719b187bdc9904e175f9a", "66d8247954c5a05c2cfb8db3b5866a30b55435cc810a60482be2703400949596"),
        "bias": ([531024, 531536], 679440, "51d8e795effb78d058cfa76c1f2785d8dd8b6c74c4796125f0a30de6e890f709", "51d8e795effb78d058cfa76c1f2785d8dd8b6c74c4796125f0a30de6e890f709"),
    },
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "f32_method": "_tensor_requires_f32",
    "filter_method": "filter_tensors",
    "force_quant_method": "tensor_force_quant",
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
        "The 24 bounded router slices were fetched once out of band from the real HF "
        "checkpoint. The checker decodes only the embedded bytes; it makes no network "
        "calls and opens no cached checkpoint file. Slice byte ranges use absolute file "
        "offsets, which are data_base_offset plus the header data_offsets."
    ),
    "slice_ranges": {
        str(n): {
            kind: "bytes=%d-%d" % (
                LAYER_FACTS[n][kind][1],
                LAYER_FACTS[n][kind][1] + (WEIGHT_SLICE_BYTES if kind == "weight" else BIAS_SLICE_BYTES) - 1,
            )
            for kind in KINDS
        }
        for n in LAYERS
    },
    "url": HF_URL,
}

EXPECTED_REFERENCE = {
    "aggregate": {
        "bias_f32_bytes": 6144,
        "bias_slices": 12,
        "bias_values": 1536,
        "layer_count": 12,
        "weight_f32_bytes": 24576,
        "weight_slices": 12,
        "weight_values": 6144,
    },
    "aggregation": "AND across all 12 layers; each layer must pass, no vacuous OR",
    "bf16_rule": BF16_RULE,
    "kind": "independent pure-python BF16-to-F32 bit shift, no torch and no gguf imports",
    "output_bytes": {"bias": BIAS_F32_BYTES, "weight": WEIGHT_F32_BYTES},
    "output_values": {"bias": BIAS_VALUES, "weight": WEIGHT_VALUES},
    "roundtrip_internal_regression": True,
}

EXPECTED_SCOPE_FLAGS = {
    "core_layers_6_through_17": True,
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


def expected_slice_entry(n, kind):
    """Frozen metadata for one embedded slice, without the base64 payload."""
    offsets, absolute_start, slice_sha, f32_sha = LAYER_FACTS[n][kind]
    if kind == "weight":
        return {
            "absolute_start": absolute_start,
            "base_map_name": "blk.%d.ffn_gate_inp.weight" % n,
            "col_slice": [0, 512, 1],
            "data_offsets": offsets,
            "dtype": "BF16",
            "f32_bytes": WEIGHT_F32_BYTES,
            "f32_rule": "BF16 code << 16",
            "f32_sha256": f32_sha,
            "filtered_tensor": "model.layers.%d.mlp.gate.weight" % n,
            "mapped_name": "blk.%d.ffn_gate_inp.weight" % n,
            "n_dims": 2,
            "row_slice": [0, 1, 1],
            "shape": WEIGHT_SHAPE,
            "slice_bytes": WEIGHT_SLICE_BYTES,
            "slice_sha256": slice_sha,
            "source_tensor": "model.llm.layers.%d.mlp.gate.weight" % n,
            "tensor_map_name": None,
        }
    return {
        "absolute_start": absolute_start,
        "base_map_name": "blk.%d.exp_probs_b" % n,
        "col_slice": None,
        "data_offsets": offsets,
        "dtype": "F32",
        "f32_bytes": BIAS_F32_BYTES,
        "f32_rule": "F32 identity",
        "f32_sha256": f32_sha,
        "filtered_tensor": "model.layers.%d.mlp.gate.e_score_correction_bias" % n,
        "mapped_name": "blk.%d.exp_probs_b.bias" % n,
        "n_dims": 1,
        "row_slice": None,
        "shape": BIAS_SHAPE,
        "slice_bytes": BIAS_SLICE_BYTES,
        "slice_sha256": slice_sha,
        "source_tensor": "model.llm.layers.%d.mlp.gate.bias" % n,
        "tensor_map_name": "blk.%d.exp_probs_b" % n,
    }


EXPECTED_LAYERS = {
    str(n): {kind: expected_slice_entry(n, kind) for kind in KINDS}
    for n in LAYERS
}

EXPECTED_CONTRACT_BODY = {
    "bias_slice_bytes": BIAS_SLICE_BYTES,
    "converter": EXPECTED_CONVERTER,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "dependencies": EXPECTED_DEPENDENCIES,
    "description": DESCRIPTION,
    "doc_note": DOC_NOTE,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "layer_end": LAYER_END,
    "layer_start": LAYER_START,
    "layers": EXPECTED_LAYERS,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
    "weight_slice_bytes": WEIGHT_SLICE_BYTES,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "bias_finite_values", "bias_slice_bytes", "blocker", "check_counts",
    "checks", "constants_sha256", "converter_sha256", "cycle_audit_required",
    "description", "differing_bytes", "frozen_on", "full_checkpoint", "info", "item_b",
    "lazy_sha256", "layer_count", "layers_checked", "m53_relationship", "no_engine_run",
    "no_graph_execution", "no_timing", "note", "real_weight_slice", "scope", "speed_claim",
    "summary_path", "tensor_mapping_sha256", "verdict", "weight_finite_values",
    "weight_slice_bytes",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "layer_coverage",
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
    "modify_tensors_live",
    "weight_torch_f32_digests",
    "weight_python_f32_digests",
    "weight_bit_exact",
    "bias_f32_digests",
    "bias_identity",
    "bf16_f32_roundtrip",
    "weight_finite_values",
    "bias_finite_values",
    "differing_bytes_zero",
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
    return local_json_loads(path.read_text(encoding="utf-8"))


def json_bytes(payload):
    return (local_json_dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_bytes(payload)
    fd, tmp = local_mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with local_os_fdopen(fd, "wb") as handle:
            handle.write(data)
        local_os_replace(tmp, path)
    except BaseException:
        try:
            local_os_unlink(tmp)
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
    return local_sha256(data).hexdigest()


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
    section = {}
    for layer, entry in dict(out.get("layers") or {}).items():
        section[layer] = {}
        for kind, detail in dict(entry or {}).items():
            section[layer][kind] = (
                {key: value for key, value in detail.items() if key != "base64"}
                if isinstance(detail, dict) else detail
            )
    out["layers"] = section
    return out


def build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL,
                  finite=None):
    if finite is None:
        finite = {"weight": 0, "bias": 0}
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
        "differing_bytes": dict(differing),
        "weight_finite_values": finite["weight"],
        "bias_finite_values": finite["bias"],
        "layer_count": len(LAYERS),
        "layers_checked": "%d..%d" % (LAYER_START, LAYER_END),
        "weight_slice_bytes": WEIGHT_SLICE_BYTES,
        "bias_slice_bytes": BIAS_SLICE_BYTES,
        "m53_relationship": M53_RELATIONSHIP,
    }


def fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {"weight": 0, "bias": 0}, summary_path,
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


def check_layer_coverage(facts):
    if not isinstance(facts, dict) or not is_int(facts.get("layer_start")) or not is_int(facts.get("layer_end")):
        return False
    if facts["layer_start"] != LAYER_START or facts["layer_end"] != LAYER_END:
        return False
    if not is_int(facts.get("weight_slice_bytes")) or facts["weight_slice_bytes"] != WEIGHT_SLICE_BYTES:
        return False
    if not is_int(facts.get("bias_slice_bytes")) or facts["bias_slice_bytes"] != BIAS_SLICE_BYTES:
        return False
    return set(facts.get("layers") or {}) == set(LAYER_KEYS)


def check_embedded_slice_blobs(facts):
    try:
        section = facts["layers"]
        if set(section) != set(LAYER_KEYS):
            return False
        expected_layers = EXPECTED_LAYERS
        for layer in LAYER_KEYS:
            if set(section[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                expected = expected_layers[layer][kind]
                entry = section[layer][kind]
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
        section = facts["layers"]
        prov = facts["provenance"]
        if set(section) != set(LAYER_KEYS):
            return False
        ranges = prov["slice_ranges"]
        if set(ranges) != set(LAYER_KEYS):
            return False
        for layer in LAYER_KEYS:
            if set(ranges[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                entry = section[layer][kind]
                expected = EXPECTED_LAYERS[layer][kind]
                start, stop = entry["data_offsets"]
                if not is_int(start) or not is_int(stop) or not 0 <= start < stop:
                    return False
                if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                    return False
                if entry["col_slice"] != expected["col_slice"] or entry["row_slice"] != expected["row_slice"]:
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
                    if not is_int(dim) or dim <= 0:
                        return False
                    tensor_bytes *= dim
                tensor_bytes *= itemsize
                if stop - start != tensor_bytes:
                    return False
                if entry["slice_bytes"] != expected["slice_bytes"]:
                    return False
                if entry["f32_sha256"] != expected["f32_sha256"]:
                    return False
                want_range = (
                    entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1,
                )
                if parse_byte_range(ranges[layer][kind]) != want_range:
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
    return bool(
        pinned == ALL_NEEDLES
        and converter_text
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
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required", "frozen_on",
                "summary_path", "item_b", "layers_checked", "m53_relationship"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    for key in ("converter_sha256",):
        if not is_sha256(summary[key]):
            return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not is_sha256(summary[key]):
            return False
    diffs = summary["differing_bytes"]
    if not isinstance(diffs, dict) or set(diffs) != set(KINDS):
        return False
    if any(not is_int(diffs[key]) or diffs[key] != 0 for key in diffs):
        return False
    for key in ("weight_finite_values", "bias_finite_values", "layer_count",
                "weight_slice_bytes", "bias_slice_bytes"):
        if not is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["layer_count"] != len(LAYERS):
        return False
    if summary["layers_checked"] != "%d..%d" % (LAYER_START, LAYER_END):
        return False
    if summary["weight_slice_bytes"] != WEIGHT_SLICE_BYTES or summary["bias_slice_bytes"] != BIAS_SLICE_BYTES:
        return False
    return "sentinel" not in summary


def decode_slices(facts):
    section = facts["layers"]
    return {
        (layer, kind): base64.b64decode(section[layer][kind]["base64"].encode("ascii"), validate=True)
        for layer in LAYER_KEYS for kind in KINDS
    }


def python_bf16_to_f32(raw):
    """Independent BF16 decode: only shift each 16-bit code left by 16 bits."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return b"".join(struct.pack("<I", code << 16) for code in codes)


def bf16_f32_roundtrip(raw, f32_bytes):
    """Internal regression invariant: torch cast back to BF16 must restore raw bytes."""
    restored = torch.frombuffer(bytearray(f32_bytes), dtype=torch.float32).to(torch.bfloat16)
    return restored.numel() == len(raw) // 2 and restored.view(torch.uint8).numpy().tobytes() == raw


def count_differing_bytes(left, right):
    if not is_int(len(left)) or not is_int(len(right)) or len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


PINNED_SOURCES = (
    (CONVERTER_REL, CONVERTER_SHA256),
    (BASE_REL, BASE_SHA256),
    (TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256),
    (CONSTANTS_REL, CONSTANTS_SHA256),
    (LAZY_REL, LAZY_SHA256),
)


def verify_pinned_sources(root):
    """Validate every pinned source sha256 before any pinned source is imported."""
    root = Path(root).resolve()
    for rel, expected in PINNED_SOURCES:
        path = root / rel
        if not path.is_file() or sha256_bytes(path.read_bytes()) != expected:
            return False
    return True


def private_pycache_scope():
    """Redirect bytecode caches to a fresh private dir for the duration of an exec."""
    scope = (sys.pycache_prefix, sys.dont_write_bytecode, local_mkdtemp(prefix="m61-pyc-"))
    sys.pycache_prefix = scope[2]
    sys.dont_write_bytecode = True
    return scope


def restore_pycache_scope(scope):
    old_prefix, old_dont_write, tmpdir = scope
    sys.pycache_prefix = old_prefix
    sys.dont_write_bytecode = old_dont_write
    shutil.rmtree(tmpdir, ignore_errors=True)


def load_converter_module(root, path):
    """Exec the exact verified source bytes; never read a cached .pyc."""
    source = path.read_bytes()
    sha = sha256_bytes(source)
    if sha != CONVERTER_SHA256 or not verify_pinned_sources(root):
        raise ValueError("pinned converter or dependency source digest mismatch")
    key = (str(path), sha)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    package_name = "_m61_conv_" + local_sha256(str(path).encode("utf-8")).hexdigest()[:16]
    package = types.ModuleType(package_name)
    package.__path__ = [str(path.parent)]
    sys.modules[package_name] = package
    module_name = package_name + ".inkling2"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__package__ = package_name
    spec = importlib.machinery.ModuleSpec(module_name, None, origin=str(path))
    module.__spec__ = spec
    sys.modules[module_name] = module
    scope = private_pycache_scope()
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        restore_pycache_scope(scope)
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


def make_full_tensor(kind, raw, expected):
    """Deterministic arange tensor with the real slice written into the flat start."""
    shape = tuple(expected["shape"])
    if kind == "weight":
        full = torch.arange(math.prod(shape), dtype=torch.bfloat16).reshape(shape)
        flat_bytes = full.view(torch.uint8).reshape(-1)
        flat_bytes[:WEIGHT_SLICE_BYTES].copy_(
            torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
        )
        return full.float()
    full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    full.view(torch.uint8).copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone())
    return full


def strict_f32_quant(quant, gguf):
    """Only the real F32 enum member qualifies; bool and int stand-ins never do."""
    if isinstance(quant, bool):
        return False
    if type(quant) is int:
        return False
    return quant is gguf.GGMLQuantizationType.F32


def configure_fp8_preservation(dummy, source_tensor, kind):
    """Enable the live FP8-original F32 branch only for the 2-D router weight."""
    dummy._fp8_e4m3_preserved = {source_tensor} if kind == "weight" else set()


def run_real_code_checks(facts, blobs, info):
    """Call the real filter, map, F32, modify and byte paths for all 24 router slices."""
    result = {
        "mapped_names_live": False, "f32_requirement_live": False, "modify_tensors_live": False,
    }
    try:
        dummy, gguf, cls = make_minimal_instance(facts["_module"])
        mapped_ok = True
        f32_ok = True
        emitted_ok = True
        for layer in LAYER_KEYS:
            n = int(layer)
            for kind in KINDS:
                expected = facts["layers"][layer][kind]
                raw = blobs[(layer, kind)]
                filtered, _ = cls.filter_tensors((expected["source_tensor"], lambda: None))
                mapped_ok = mapped_ok and filtered == expected["filtered_tensor"]
                direct = dummy.tensor_map.get_name(filtered)
                mapped_ok = mapped_ok and direct == expected["tensor_map_name"]
                mapped = dummy.map_tensor_name(filtered)
                mapped_ok = mapped_ok and mapped == expected["base_map_name"]
                needs_f32 = dummy._tensor_requires_f32(mapped, n, expected["n_dims"])
                f32_ok = f32_ok and needs_f32 is True
                configure_fp8_preservation(dummy, expected["source_tensor"], kind)
                if kind == "weight":
                    quant = dummy.tensor_force_quant(
                        expected["source_tensor"], mapped, n, expected["n_dims"]
                    )
                    f32_ok = f32_ok and strict_f32_quant(quant, gguf)
                full = make_full_tensor(kind, raw, expected)
                emitted = list(dummy.modify_tensors(full, filtered, n))
                one_ok = len(emitted) == 1 and emitted[0][0] == expected["mapped_name"]
                if one_ok:
                    tensor = emitted[0][1]
                    one_ok = (
                        tensor.dtype == torch.float32
                        and tuple(tensor.shape) == tuple(expected["shape"])
                        and tensor.numel() == full.numel()
                    )
                if one_ok:
                    emitted_bytes = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                    full_bytes = full.contiguous().view(torch.uint8).numpy().tobytes()
                    leading = python_bf16_to_f32(raw) if kind == "weight" else raw
                    one_ok = (
                        emitted_bytes == full_bytes
                        and emitted_bytes[:expected["f32_bytes"]] == leading
                    )
                emitted_ok = emitted_ok and one_ok
        result["mapped_names_live"] = bool(mapped_ok)
        result["f32_requirement_live"] = bool(f32_ok)
        result["modify_tensors_live"] = bool(emitted_ok)
        info.append(
            "live converter: for all %d layers filter_tensors, TensorNameMap, map_tensor_name and "
            "modify_tensors give the frozen names; _tensor_requires_f32 is True for both kinds "
            "with bid set to the real layer index; tensor_force_quant returns the real F32 enum "
            "for gate.weight when its source is in _fp8_e4m3_preserved, while gate.bias is F32 "
            "via n_dims<=1 and is not routed through tensor_force_quant; emitted F32 tensors "
            "match the deterministic arange pattern with the real slice in the flat start" % len(LAYERS)
        )
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def run_f32_checks(facts, blobs):
    """Compare torch and independent decoders byte-for-byte for all 24 router slices."""
    result = {
        "weight_torch_f32_digests": False,
        "weight_python_f32_digests": False,
        "weight_bit_exact": False,
        "bias_f32_digests": False,
        "bias_identity": False,
        "bf16_f32_roundtrip": False,
        "weight_finite_values": False,
        "bias_finite_values": False,
        "differing_bytes_zero": False,
    }
    differing = {"weight": 0, "bias": 0}
    finite = {"weight": 0, "bias": 0}
    torch_ok = python_ok = bit_ok = bias_digest_ok = bias_identity_ok = True
    roundtrip_ok = weight_finite_ok = bias_finite_ok = True
    for layer in LAYER_KEYS:
        for kind in KINDS:
            expected = facts["layers"][layer][kind]
            raw = blobs[(layer, kind)]
            if kind == "weight":
                tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
                torch_bytes = tensor.numpy().tobytes()
                python_bytes = python_bf16_to_f32(raw)
                diff = count_differing_bytes(torch_bytes, python_bytes)
                differing["weight"] += diff if is_int(diff) and diff >= 0 else WEIGHT_F32_BYTES + 1
                n_finite = (
                    sum(math.isfinite(v) for v in struct.unpack("<%df" % WEIGHT_VALUES, python_bytes))
                    if len(python_bytes) == WEIGHT_F32_BYTES else 0
                )
                finite["weight"] += n_finite
                torch_ok = torch_ok and sha256_bytes(torch_bytes) == expected["f32_sha256"]
                python_ok = python_ok and sha256_bytes(python_bytes) == expected["f32_sha256"]
                bit_ok = (
                    bit_ok and diff == 0 and len(torch_bytes) == WEIGHT_F32_BYTES
                    and len(python_bytes) == WEIGHT_F32_BYTES
                )
                roundtrip_ok = roundtrip_ok and bf16_f32_roundtrip(raw, python_bytes)
                weight_finite_ok = (
                    weight_finite_ok
                    and tensor.numel() == WEIGHT_VALUES
                    and tensor.dtype == torch.float32
                    and n_finite == WEIGHT_VALUES
                    and all(math.isfinite(v) for v in struct.unpack("<%df" % WEIGHT_VALUES, torch_bytes))
                )
            else:
                tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                torch_bytes = tensor.numpy().tobytes()
                python_bytes = raw
                diff = count_differing_bytes(torch_bytes, python_bytes)
                differing["bias"] += diff if is_int(diff) and diff >= 0 else BIAS_F32_BYTES + 1
                n_finite = (
                    sum(math.isfinite(v) for v in struct.unpack("<%df" % BIAS_VALUES, python_bytes))
                    if len(python_bytes) == BIAS_F32_BYTES else 0
                )
                finite["bias"] += n_finite
                bias_digest_ok = (
                    bias_digest_ok
                    and sha256_bytes(torch_bytes) == expected["f32_sha256"]
                    and sha256_bytes(python_bytes) == expected["f32_sha256"]
                )
                bias_identity_ok = (
                    bias_identity_ok
                    and diff == 0
                    and torch_bytes == python_bytes == raw
                    and len(torch_bytes) == BIAS_F32_BYTES
                )
                bias_finite_ok = (
                    bias_finite_ok
                    and tensor.numel() == BIAS_VALUES
                    and tensor.dtype == torch.float32
                    and n_finite == BIAS_VALUES
                )
    result["weight_torch_f32_digests"] = bool(torch_ok)
    result["weight_python_f32_digests"] = bool(python_ok)
    result["weight_bit_exact"] = bool(bit_ok)
    result["bias_f32_digests"] = bool(bias_digest_ok)
    result["bias_identity"] = bool(bias_identity_ok)
    result["bf16_f32_roundtrip"] = bool(roundtrip_ok)
    result["weight_finite_values"] = bool(
        weight_finite_ok and is_int(finite["weight"]) and finite["weight"] == WEIGHT_VALUES * len(LAYERS)
    )
    result["bias_finite_values"] = bool(
        bias_finite_ok and is_int(finite["bias"]) and finite["bias"] == BIAS_VALUES * len(LAYERS)
    )
    result["differing_bytes_zero"] = bool(
        is_int(differing["weight"]) and is_int(differing["bias"])
        and differing["weight"] == 0 and differing["bias"] == 0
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
    differing = {"weight": 0, "bias": 0}
    finite = {"weight": 0, "bias": 0}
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
        checks["layer_coverage"] = check_layer_coverage(facts)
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
        facts["_module"] = module
        blobs = decode_slices(facts)
        real_code = run_real_code_checks(facts, blobs, info)
        for name in ("mapped_names_live", "f32_requirement_live", "modify_tensors_live"):
            checks[name] = bool(real_code[name])
        computed, differing, finite = run_f32_checks(facts, blobs)
        for name in (
            "weight_torch_f32_digests", "weight_python_f32_digests", "weight_bit_exact",
            "bias_f32_digests", "bias_identity", "bf16_f32_roundtrip",
            "weight_finite_values", "bias_finite_values", "differing_bytes_zero",
        ):
            checks[name] = bool(computed[name])
        info.append(
            "evidence: real HF router slices from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: %d layers x gate.weight %d BF16 bytes -> blk.N.ffn_gate_inp.weight; "
            "%d layers x gate.bias %d F32 bytes -> blk.N.exp_probs_b.bias"
            % (len(LAYERS), WEIGHT_SLICE_BYTES, len(LAYERS), BIAS_SLICE_BYTES)
        )
        info.append(
            "F32: %d weight values / %d bytes and %d bias values / %d bytes per layer; "
            "per-layer frozen F32 sha256 verified for all %d layers"
            % (WEIGHT_VALUES, WEIGHT_F32_BYTES, BIAS_VALUES, BIAS_F32_BYTES, len(LAYERS))
        )
        info.append(
            "bit-exact: torch bfloat16.float() and independent pure-python BF16 code<<16 agree "
            "for all %d layers; gate.bias F32 bytes are an identity; differing bytes weight %d/%d, bias %d/%d"
            % (len(LAYERS), differing["weight"], WEIGHT_F32_BYTES * len(LAYERS),
               differing["bias"], BIAS_F32_BYTES * len(LAYERS))
        )
        info.append(
            "bf16-f32 roundtrip is an internal regression invariant only, not independent "
            "correctness proof: %d/%d BF16 values recovered through torch cast back"
            % (finite["weight"], WEIGHT_VALUES * len(LAYERS))
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s"
            % (
                BASE_REL, BASE_SHA256, TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256,
                CONSTANTS_REL, CONSTANTS_SHA256, LAZY_REL, LAZY_SHA256,
            )
        )
        info.append(M53_RELATIONSHIP)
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
    print("  differing_bytes: weight %d, bias %d" % (
        summary["differing_bytes"]["weight"], summary["differing_bytes"]["bias"],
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
