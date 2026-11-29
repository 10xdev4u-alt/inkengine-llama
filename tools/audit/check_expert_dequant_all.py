#!/usr/bin/env python3
"""Offline fail-closed NVFP4 expert dequant gate for all 12 core loop layers."""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
import hashlib
import importlib.machinery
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

# Capture security-relevant callables before any external code can run.
_TRUSTED_SHA256 = hashlib.sha256
_TRUSTED_JSON_LOADS = json.loads
_TRUSTED_JSON_DUMPS = json.dumps
_TRUSTED_OS_REPLACE = os.replace
_TRUSTED_OS_FDOPEN = os.fdopen
_TRUSTED_OS_UNLINK = os.unlink
_TRUSTED_PATH_READ_BYTES = Path.read_bytes
_TRUSTED_PATH_WRITE_BYTES = Path.write_bytes
_TRUSTED_PATH_READ_TEXT = Path.read_text
_TRUSTED_MKSTEMP = tempfile.mkstemp

# Load these before the snapshot loader is installed so it can refuse every
# unpinned module without breaking the real converter or gguf import.
EXTERNAL_PRELOAD_MODULES = (
    "abc", "argparse", "ast", "base64", "builtins", "collections",
    "collections.abc", "contextlib", "copy", "dataclasses", "enum",
    "functools", "hashlib", "io", "itertools", "json", "logging",
    "math", "numpy", "numpy.typing", "os", "pathlib", "re", "shutil",
    "string", "struct", "sys", "tempfile", "textwrap", "time", "typing",
    "warnings", "yaml", "transformers", "torch",
)

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
CONTRACT_REL = "tools/audit/EXPERT_DEQUANT_ALL.json"
SUMMARY_REL = "tools/audit/M63_EXPERT_DEQUANT_ALL_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONVERTER_FUNCTION = "_dequant_expert_chunk"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
LAYER_START = 6
LAYER_END = 18
LAYERS = tuple(range(LAYER_START, LAYER_END))
LAYER_KEYS = tuple(str(n) for n in LAYERS)
KINDS = ("w13", "w2")
BLOBS = ("packed", "scale", "amax", "denominator")
SLICE_KEYS = tuple((layer, kind) for layer in LAYER_KEYS for kind in KINDS)

NOTE = (
    "fail-closed bit-exact NVFP4 expert dequant gate for 24 w13/w2 slices on "
    "all 12 core loop layers 6..17; no full checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M63 embeds 24 bounded real HF expert weight slices fetched out of band: "
    "w13 rows 0:16:2 (8 logical rows x 2304 columns) and w2 rows 0:8:1 "
    "(8 rows x 1152 columns) for each core loop layer 6..17. The offline "
    "checker calls the real converter _dequant_expert_chunk on each slice and "
    "compares float32 bytes with an independent E2M1/E4M3 reference, the "
    "frozen output digest and an internal nibble-regression invariant. "
    "M49 verified w13 dequant on layer 0 only and M52 verified w2 dequant on "
    "layer 0 only; M63 generalizes both to all 12 core loop layers. Scope is "
    "dequant math only: no full checkpoint conversion, no tensor or logits "
    "parity, no engine run, no graph execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint "
    "and an independent ModelOpt reference; M49 verified w13 and M52 verified "
    "w2 on layer 0 only, M63 generalizes both to all 12 core loop layers 6..17"
)
M49_RELATIONSHIP = (
    "M49 verified w13 dequant and M52 verified w2 dequant on layer 0 only; "
    "M63 generalizes both to all 12 core loop layers 6..17"
)
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number."
)
BOOTSTRAP_INFO = (
    "bootstrap lineage: the pinned canonical summary is first generated with "
    "--bootstrap into an output path and copied into place; default runs require it"
)
FORBIDDEN_TOKENS = (
    "probe_result.json", "/tmp/opencode", "header_cache_file",
    "m63_real_slices.json", "m63_digests.json",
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
JSON_KEY_COUNT = 1245

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
M49_OUTPUT_SHA256 = "9547aea0c06faaac021399f73c1f6ce4b556f57fc7615d220beaf00df84b0150"
M52_OUTPUT_SHA256 = "ffaf1d546f8e744ba1e1a5500f6493663e2f00d7eac9ee80b44b275375b0933c"
REFERENCE_OUTPUT_SHA256 = "9e2844cc7f46ad69614113394fbdc62889919997357853afe9efac6ed1205621"
EXPECTED_SUMMARY_SHA256 = "816a47a24ee5e415db580651d73a68816a5e7502ce1379f89269e905746418ed"

TOTAL_OUTPUT_VALUES = 331776
E2M1_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
E4M3_RULE = (
    "independent per-byte decode: sign bit 7, exponent bits 6:3, mantissa bits "
    "2:0; exponent 0 gives mantissa * 2^-9, exponent 15 with mantissa 7 is NaN, "
    "otherwise (1 + mantissa/8) * 2^(exponent-7) with the sign applied"
)
DEQUANT_NEEDLES = [
    "def _dequant_expert_chunk(weight: Callable[[], Tensor], scale: Callable[[], Tensor], amax: Callable[[], Tensor] | None, denominator: Callable[[], Tensor] | None, name: str, expert: int, rows: slice) -> np.ndarray:",
    "packed = LazyTorchTensor.to_eager(weight().view(torch.uint8)[expert, rows]).numpy()",
    "scales = LazyTorchTensor.to_eager(scale().view(torch.uint8)[expert, rows]).numpy()",
    "block_scale = _E4M3[scales]",
    "values[:, 0::2] = _E2M1[packed & 15]",
    "values[:, 1::2] = _E2M1[packed >> 4]",
    "values.reshape(values.shape[0], -1, 16)[:] *= block_scale[:, :, None]",
    "a = LazyTorchTensor.to_eager(amax()[expert]).item()",
    "values *= np.float32(a) / np.float32(d)",
    "if not np.isfinite(values).all():",
]

FROZEN_BLOBS = {
    ('10', 'w13', 'amax'): (4, '5c754ffdf5c5bb356b91a63db1e23020fd815e416b0395cce92881c7127090b3', 667600, 519184, 519696, 'model.llm.layers.10.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('10', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 668112, 519696, 519700, 'model.llm.layers.10.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('10', 'w13', 'packed'): (9216, '7ca6bd012ac3f1330bb25e8f21fc36738bcb9f6fc92b064e991982708646cc62', 10225674336, 10225525920, 10565264544, 'model.llm.layers.10.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('10', 'w13', 'scale'): (2304, '1bf3f83f1db2c29ac884a04164bba32ac77829a5bcf34889067f0af0e786359b', 3982977120, 3982828704, 4025296032, 'model.llm.layers.10.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('10', 'w2', 'amax'): (4, 'ca535e91435b056aed62af2781d61aac986035cee8cc1c74bd5abd3959f06baf', 668116, 519700, 520212, 'model.llm.layers.10.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('10', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 668628, 520212, 520216, 'model.llm.layers.10.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('10', 'w2', 'packed'): (4608, 'b1bc406b5fdcf0ddc413b1db1951ac5b6720c1e367f56b3e81fe068165d90e41', 10565412960, 10565264544, 10735133856, 'model.llm.layers.10.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('10', 'w2', 'scale'): (576, 'e647b817ef0715d5ae2fc2f2a48eb80188ba58b80d024d91589c32ab328e4b87', 4025444448, 4025296032, 4046529696, 'model.llm.layers.10.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('11', 'w13', 'amax'): (4, 'ebbfe2c0a6a7563eda34acf5fc44d8d430d1893fb3d6841dd10e6f5be41100a8', 669144, 520728, 521240, 'model.llm.layers.11.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('11', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 669656, 521240, 521244, 'model.llm.layers.11.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('11', 'w13', 'packed'): (9216, '48e2d9f5e36a4d4f55bda5b33fa4356b2708bf0319a8cd274925b45031bbc758', 10735282272, 10735133856, 11074872480, 'model.llm.layers.11.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('11', 'w13', 'scale'): (2304, 'e1526593046b99c2d8ac1b6cdba9622f0dc173e3278b772fe6ae974b7172b5e5', 4046678112, 4046529696, 4088997024, 'model.llm.layers.11.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('11', 'w2', 'amax'): (4, '1a3d3b30d605bcbb58eb8fe6076bbe3bae0b32f01e3eb982d8ed56cd63747ab4', 669660, 521244, 521756, 'model.llm.layers.11.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('11', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 670172, 521756, 521760, 'model.llm.layers.11.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('11', 'w2', 'packed'): (4608, '16f670f5724ea49e32c0b01568aa114605a2a5558995db8f12b7f68a5fd742e4', 11075020896, 11074872480, 11244741792, 'model.llm.layers.11.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('11', 'w2', 'scale'): (576, '15def863a64864ff1824c2f3fb9fff62703842ea14cc8a0c51c63b80fa77ae6b', 4089145440, 4088997024, 4110230688, 'model.llm.layers.11.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('12', 'w13', 'amax'): (4, '7279c89bdff82220df3a84902cac610c035d59d01a1eb6aeeebc5e05c6968095', 670688, 522272, 522784, 'model.llm.layers.12.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('12', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 671200, 522784, 522788, 'model.llm.layers.12.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('12', 'w13', 'packed'): (9216, '96cf1941b13471def19505d92a0854c394898553821ad51c6730425812010643', 11244890208, 11244741792, 11584480416, 'model.llm.layers.12.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('12', 'w13', 'scale'): (2304, '4e903db06c07e4201034780586bb2fb244962b0090ef9f64d6ab33afe406bd62', 4110379104, 4110230688, 4152698016, 'model.llm.layers.12.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('12', 'w2', 'amax'): (4, 'e1d01276ef2003bc46258eb0ef4c9d3e2e71dd2b9aad0b78aa3857c9e442d28f', 671204, 522788, 523300, 'model.llm.layers.12.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('12', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 671716, 523300, 523304, 'model.llm.layers.12.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('12', 'w2', 'packed'): (4608, '3e0fc9a3ad2ddb4f0b2e930cebcd27b43b875171771c58114b7cee16bb29ef61', 11584628832, 11584480416, 11754349728, 'model.llm.layers.12.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('12', 'w2', 'scale'): (576, '5e74c521ad7625cafa4e2f618dd7991bd09b0bb6d958d7d204d5eb05fa49a81b', 4152846432, 4152698016, 4173931680, 'model.llm.layers.12.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('13', 'w13', 'amax'): (4, '8de1b2d4a358e1316812b0e8875fba6c61dc79f46909d1bb5cd407a2c88383d8', 672232, 523816, 524328, 'model.llm.layers.13.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('13', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 672744, 524328, 524332, 'model.llm.layers.13.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('13', 'w13', 'packed'): (9216, '5ef46509efd923df5544b6096be63b5baef9a01962e4f4ae86f13a600d79eb89', 11754498144, 11754349728, 12094088352, 'model.llm.layers.13.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('13', 'w13', 'scale'): (2304, '3a84d5d849d235a2858751f6fd3460720d904236a1ecbef580cb42318be93970', 4174080096, 4173931680, 4216399008, 'model.llm.layers.13.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('13', 'w2', 'amax'): (4, '6277e510ee3bd9ccec5ac4dd222e7565a4e137677b166853619150802cc95387', 672748, 524332, 524844, 'model.llm.layers.13.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('13', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 673260, 524844, 524848, 'model.llm.layers.13.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('13', 'w2', 'packed'): (4608, '1a2c3a0ff7ba18ad5ca0f4845c05241bcf4dfef5fb65ea591af57b4cd90a702c', 12094236768, 12094088352, 12263957664, 'model.llm.layers.13.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('13', 'w2', 'scale'): (576, '1ffc76db8238d356ea286a259a5a13511b8cd711294ceebaf51f27e94f219900', 4216547424, 4216399008, 4237632672, 'model.llm.layers.13.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('14', 'w13', 'amax'): (4, '120c658ac664c4d86d30ab4703616fe665c3d59050cf2e01c2df24625d645a71', 673776, 525360, 525872, 'model.llm.layers.14.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('14', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 674288, 525872, 525876, 'model.llm.layers.14.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('14', 'w13', 'packed'): (9216, 'd1b8b322f70831b8bac7d8471d8f08598996cfc187780a01c4972af41bfbd75e', 12264106080, 12263957664, 12603696288, 'model.llm.layers.14.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('14', 'w13', 'scale'): (2304, '57dd9cf01e0c98bc2ec05d261de79bab12864cfaabca1a34f426e4bcfb20dda3', 4237781088, 4237632672, 4280100000, 'model.llm.layers.14.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('14', 'w2', 'amax'): (4, 'f43d1756c1bed544c63797f5a3769f293a388874d2d9d7e05c07078ef6213107', 674292, 525876, 526388, 'model.llm.layers.14.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('14', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 674804, 526388, 526392, 'model.llm.layers.14.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('14', 'w2', 'packed'): (4608, '3be0b2615a56f7436a5c051046957c7977b47d3a43b8514600d816b4c612efc3', 12603844704, 12603696288, 12773565600, 'model.llm.layers.14.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('14', 'w2', 'scale'): (576, 'f0a53fea14ece571d275a0eac42d2d529bc04cddb61a9cd21b018c15e123e89d', 4280248416, 4280100000, 4301333664, 'model.llm.layers.14.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('15', 'w13', 'amax'): (4, '3b0bad4bfb80375b55046846e4a14e8fc0dfd246dccd6677ad4a0a4ba9b832b0', 675320, 526904, 527416, 'model.llm.layers.15.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('15', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 675832, 527416, 527420, 'model.llm.layers.15.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('15', 'w13', 'packed'): (9216, '1f4ecfb78097e10edf7816ff9df5246ca69d7e3f17359c0228521bccbefa748f', 12773714016, 12773565600, 13113304224, 'model.llm.layers.15.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('15', 'w13', 'scale'): (2304, '213c3cfc60c04d550a1ccb42b68cb9ae777094065c7a367f9aac0e7716d3d9a7', 4301482080, 4301333664, 4343800992, 'model.llm.layers.15.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('15', 'w2', 'amax'): (4, '49b59e73107677731a095e6bb66e34d737c6892dc4105c30ef169eeb1f4d9076', 675836, 527420, 527932, 'model.llm.layers.15.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('15', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 676348, 527932, 527936, 'model.llm.layers.15.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('15', 'w2', 'packed'): (4608, '8c4342553d44564f158cc801fcca4eb7ab18b261bc863f0a99822a680e685536', 13113452640, 13113304224, 13283173536, 'model.llm.layers.15.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('15', 'w2', 'scale'): (576, 'eae3d92b2c1546ea418488cc6bce90aade64c14a417f9be93f2410d5c41819d3', 4343949408, 4343800992, 4365034656, 'model.llm.layers.15.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('16', 'w13', 'amax'): (4, '79eecddbc04aef99857695cd27395e8e9243748147f65a54a90da176f9188bda', 676864, 528448, 528960, 'model.llm.layers.16.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('16', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 677376, 528960, 528964, 'model.llm.layers.16.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('16', 'w13', 'packed'): (9216, '20206a45002195bfd82a07b1b2df6eae2777eb521d90c7f40de2170ad7f7c92d', 13283321952, 13283173536, 13622912160, 'model.llm.layers.16.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('16', 'w13', 'scale'): (2304, 'db2ae54104adbcad980000738a7db56764427c585e7135c2ffd8256a215c017d', 4365183072, 4365034656, 4407501984, 'model.llm.layers.16.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('16', 'w2', 'amax'): (4, '17c8e878beba2c4282693f815f9a387c39a67568e817732abb6473d242c0ad38', 677380, 528964, 529476, 'model.llm.layers.16.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('16', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 677892, 529476, 529480, 'model.llm.layers.16.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('16', 'w2', 'packed'): (4608, 'd8bd4ab11eb191c30b3a32e25c8c00c6eba63607c3e71824db7db9e804d4d9eb', 13623060576, 13622912160, 13792781472, 'model.llm.layers.16.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('16', 'w2', 'scale'): (576, '62f14d82ca4aab6df0758a07a4ab996fee18cc8944891039053fc7f35637d8a4', 4407650400, 4407501984, 4428735648, 'model.llm.layers.16.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('17', 'w13', 'amax'): (4, '2c286b08eebccd46df9c9854ec3235ba0390d838e888c8cc7880d52688dee22c', 678408, 529992, 530504, 'model.llm.layers.17.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('17', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 678920, 530504, 530508, 'model.llm.layers.17.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('17', 'w13', 'packed'): (9216, '64231b562a9c0df81509368657d90d2afd3e45a429cfe2cde7d76f2c8b538509', 13792929888, 13792781472, 14132520096, 'model.llm.layers.17.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('17', 'w13', 'scale'): (2304, '68b15e75324e92979a22d40fcad81726cc06ca71dafa04550b0cf5715746efd3', 4428884064, 4428735648, 4471202976, 'model.llm.layers.17.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('17', 'w2', 'amax'): (4, '287ac0f702427b97e18cd096485d73447d99d70dfaf49c722aec8cfdce614cd7', 678924, 530508, 531020, 'model.llm.layers.17.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('17', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 679436, 531020, 531024, 'model.llm.layers.17.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('17', 'w2', 'packed'): (4608, 'a02859dc5049830e56ed0517262999a1149bb3cad97d1e442907d952b985a3ca', 14132668512, 14132520096, 14302389408, 'model.llm.layers.17.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('17', 'w2', 'scale'): (576, '788c968c360694955af737f89b57bb51f5ca889bea846cdb5ef7987032fe2eb1', 4471351392, 4471202976, 4492436640, 'model.llm.layers.17.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('6', 'w13', 'amax'): (4, '2f196e0fb28ef432a7552bbcfc153963cb356c125c5e3f940278819d509f0b73', 691264, 542848, 543360, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('6', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('6', 'w13', 'packed'): (9216, '3064fa13a64824f22079f8c29b23d1bd7e24db215b5233b049563ba322cf70bd', 17487587424, 17487439008, 17827177632, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('6', 'w13', 'scale'): (2304, '60dff06c4c02a5dddc122b0780eb2622eef236e61edde2d39cea3ec15ed7af85', 8951654496, 8951506080, 8993973408, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('6', 'w2', 'amax'): (4, '723c67dbf3d0a42fdc4a4f0d2deed19449c6eb27340db38f2a12533cab4964ca', 691780, 543364, 543876, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('6', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('6', 'w2', 'packed'): (4608, '630641589880a11e31fc926df753840b30ab42987f6de5d7478a34cb11d906ae', 17827326048, 17827177632, 17997046944, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('6', 'w2', 'scale'): (576, '91733096c5f56f4d3f9a27c21541425770c503f20470f8daa815f51046d7b4f0', 8994121824, 8993973408, 9015207072, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('7', 'w13', 'amax'): (4, '8f0163249fe720909753b350f76ff8d8edc57d3efd83a31a306ee7da8b3bf7d3', 692808, 544392, 544904, 'model.llm.layers.7.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('7', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 693320, 544904, 544908, 'model.llm.layers.7.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('7', 'w13', 'packed'): (9216, 'c02b1adec882d9ea3424d11e28c45e2ba26331ecc51b4d5c7bc89a37bb531c0d', 17997195360, 17997046944, 18336785568, 'model.llm.layers.7.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('7', 'w13', 'scale'): (2304, '419470d929a87e66f1e0cb40e7a1f7a996aab769530a8c6c1f2ed0018d8b8a78', 9015355488, 9015207072, 9057674400, 'model.llm.layers.7.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('7', 'w2', 'amax'): (4, 'c3d3c0df049f9beb11ccf411d0cb2ce151aa7bf2390abd43e66da1f73885cc0a', 693324, 544908, 545420, 'model.llm.layers.7.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('7', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 693836, 545420, 545424, 'model.llm.layers.7.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('7', 'w2', 'packed'): (4608, 'f39d532ffa5a631a35e0db6a9463f6e769e070bcaa2569d8eeb4b7f7c3c33e18', 18336933984, 18336785568, 18506654880, 'model.llm.layers.7.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('7', 'w2', 'scale'): (576, 'f6a401e339d2126fb326f77e84be04e90b46085c75623da4908e99ff57341137', 9057822816, 9057674400, 9078908064, 'model.llm.layers.7.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('8', 'w13', 'amax'): (4, '0ed8374ecd23a9dbd7e15de41c8300cb9db5cfdce7845e6cc9cf4fa12184b1be', 694352, 545936, 546448, 'model.llm.layers.8.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('8', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 694864, 546448, 546452, 'model.llm.layers.8.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('8', 'w13', 'packed'): (9216, '9ae83b2dccbecaa8439fbf7705db56ed579ebf91add8b90c1fb479e4666d0a8a', 18506803296, 18506654880, 18846393504, 'model.llm.layers.8.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('8', 'w13', 'scale'): (2304, '355e6479bcb00083438d24f90eda2019dc7a15499e404c7502964d9592f26acf', 9079056480, 9078908064, 9121375392, 'model.llm.layers.8.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('8', 'w2', 'amax'): (4, 'f88903758ab0fcb3ae3100783c92d3a8106f5798c9e49aeb8fa99142225823a8', 694868, 546452, 546964, 'model.llm.layers.8.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('8', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 695380, 546964, 546968, 'model.llm.layers.8.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('8', 'w2', 'packed'): (4608, 'f56dc783816f2a144fcc8f3318d48f61448b3b87a2c3f48f003ad33d91632fac', 18846541920, 18846393504, 19016262816, 'model.llm.layers.8.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('8', 'w2', 'scale'): (576, '29c517f3dfd11f0356ebed8cc7517b94c8e29c2288714790916638592f4c6dad', 9121523808, 9121375392, 9142609056, 'model.llm.layers.8.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
    ('9', 'w13', 'amax'): (4, '58a2c3cfd964b9b0ed0bdfcd6af722ab0d9538f4681783274f429442f67caec6', 695896, 547480, 547992, 'model.llm.layers.9.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('9', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 696408, 547992, 547996, 'model.llm.layers.9.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('9', 'w13', 'packed'): (9216, '358bd8d1627d6ad902b60c6488613de5394a351174ea0c36624964dc88ec25c8', 19016411232, 19016262816, 19356001440, 'model.llm.layers.9.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('9', 'w13', 'scale'): (2304, 'cd9e236e2120e5a4f89ffb169dde66b406e0de090b84d73e65ef5a3d60b7fe47', 9142757472, 9142609056, 9185076384, 'model.llm.layers.9.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('9', 'w2', 'amax'): (4, 'de5eec6b6d1aa05065320d0f87abdb67dc4ae7923533f0e99473f1296fcafa16', 696412, 547996, 548508, 'model.llm.layers.9.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('9', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 696924, 548508, 548512, 'model.llm.layers.9.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('9', 'w2', 'packed'): (4608, '832275f1aae930f3973277a8e0904780f08f3b6252e913264b9bbd5d4e369dc5', 19356149856, 19356001440, 19525870752, 'model.llm.layers.9.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('9', 'w2', 'scale'): (576, '3205096fa8e28e5e3af5c30d78c0dea75f3861d295195e92434c9a5c3eea0e71', 9185224800, 9185076384, 9206310048, 'model.llm.layers.9.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
}

FROZEN_OUTPUTS = {
    ('10', 'w13'): ((8, 2304), 'c847810c33e4da7164ca00cf13017725bf13d8ba682526cdcc468b831d192e0d', 18432, True),
    ('10', 'w2'): ((8, 1152), 'af72b4eb8a0ddb9f334ece86eef59e26bb58931a2c698beb11a4a9b3506cf5a0', 9216, True),
    ('11', 'w13'): ((8, 2304), '99ae0f1e1610cee1f74561376bd8bfe861e0b974e14d8cd50812fb495fcb3645', 18432, True),
    ('11', 'w2'): ((8, 1152), 'e4511da85479fd4a62b448014aec31f459854bd2a101e51e7b5c51784657b02c', 9216, True),
    ('12', 'w13'): ((8, 2304), '2d54c294396dae217d184bd47b89076a4631a9a987eb8e62b85be1f81a4bb55b', 18432, True),
    ('12', 'w2'): ((8, 1152), 'd3a09dc8b52310402826a463ee070e58e36b97794fb7f0ed85db9123a26cb73b', 9216, True),
    ('13', 'w13'): ((8, 2304), '80fc9459303247bcf830f22b6026b18f94707d4bf9f576c66106b4b3b7c84920', 18432, True),
    ('13', 'w2'): ((8, 1152), '046f900b2094499d514a720ec7917f7a2ac936f5daffda7c0d8fed9d68dda51f', 9216, True),
    ('14', 'w13'): ((8, 2304), 'deba99c420a0a1b8c38f8f56aa275e736ffc5337675ea907ee7056fd03c817df', 18432, True),
    ('14', 'w2'): ((8, 1152), 'aefc81cb03bbfd8fab95f2ff21efb9241998620d49fa8b1b49ceba10d2f631d1', 9216, True),
    ('15', 'w13'): ((8, 2304), 'b250ede7db2b1869e034b4395c1419bf63f6d78f6c6ae49a5fffa705e1cd9679', 18432, True),
    ('15', 'w2'): ((8, 1152), '26e4b3c1e4c5547d994cb6fe3ea98ba17dcf634222a60efee8ed825103154e35', 9216, True),
    ('16', 'w13'): ((8, 2304), '1d3e7f72ecfffd07c1fc359ffaff547fb66719c9c1c8155363504af8c9630df2', 18432, True),
    ('16', 'w2'): ((8, 1152), '8827feb21e91a8d55b1812852e4e4b9e3132065f98259478b5f4be5b73eb58fd', 9216, True),
    ('17', 'w13'): ((8, 2304), '6c913e8b20c1d61efb7be4247acafa5f9566d8706d7122d5e52278844ed09cb4', 18432, True),
    ('17', 'w2'): ((8, 1152), 'a17da39cbc2e9aa71f0751c7183e71c696d7a205820cc8b567efe7143af602f5', 9216, True),
    ('6', 'w13'): ((8, 2304), 'e4977a9adc460cbf51314fe86cfddf857a9672e5cf98422f46810169620e2624', 18432, True),
    ('6', 'w2'): ((8, 1152), '66452c9105dc5993e1c2361939b12fb3a9180deb6e5547991b1c99d7ac156621', 9216, True),
    ('7', 'w13'): ((8, 2304), '4cc13e13217b7b1ff935f689043e4c43982cf1969cb5d9bf36bc4ccf899009d2', 18432, True),
    ('7', 'w2'): ((8, 1152), '4e4679b5eeb2ac80f2a76b218d6ba9e24520888e9793fbb3ba9334a328530039', 9216, True),
    ('8', 'w13'): ((8, 2304), '9bfbe74e4d6f9e77e943a4be1aa130a280ed60a7b7e8ce6b5f579828316ed343', 18432, True),
    ('8', 'w2'): ((8, 1152), 'd681e4364e07f107aaf032be197682b1858f003c6adc9f7136917dd911e801cd', 9216, True),
    ('9', 'w13'): ((8, 2304), '4095f3039c7944433e189ee5c5f0534598703d208152e21343133fdeeee45c8e', 18432, True),
    ('9', 'w2'): ((8, 1152), '8180cfe9bfd7c2bdea5e5a660bfce4082beb90fc559152d5296f5ea6e0736a74', 9216, True),
}

FROZEN_CROSS_BLOBS = {
    ('w13', 'amax'): (4, '84316527041dd399bbe1cfd8be01ad777229f59021ba827e325ce9e373972bc0', 664512, 516096, 516608, 'model.llm.layers.0.mlp.experts.w13_weight_amax', 'F32', (128,)),
    ('w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 665024, 516608, 516612, 'model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator', 'F32', (1,)),
    ('w13', 'packed'): (9216, '7974f9e95fd1027cf9277434f2f4d18eb6f2f5998f29a946eb8b073a66e8e041', 9206458464, 9206310048, 9546048672, 'model.llm.layers.0.mlp.experts.w13_weight', 'U8', (128, 2304, 1152)),
    ('w13', 'scale'): (2304, 'ff0597548d78a0ef504e32dc19a74a32f68bccce45886cb660f4f62000c6bf9a', 3855575136, 3855426720, 3897894048, 'model.llm.layers.0.mlp.experts.w13_weight_scale', 'F8_E4M3', (128, 2304, 144)),
    ('w2', 'amax'): (4, '5982aa60db55b4d189a62ddc3fd6e64abff8744084a53d092ccc1e2c194270b9', 665028, 516612, 517124, 'model.llm.layers.0.mlp.experts.w2_weight_amax', 'F32', (128,)),
    ('w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 665540, 517124, 517128, 'model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator', 'F32', (1,)),
    ('w2', 'packed'): (4608, 'f97516aba06e7d9528e25395b3eade0ea451106d4dae0920ba45a20c37f49a9d', 9546197088, 9546048672, 9715917984, 'model.llm.layers.0.mlp.experts.w2_weight', 'U8', (128, 2304, 576)),
    ('w2', 'scale'): (576, 'a41c95429167a9b2c061ce9c0c3c70021bed585a8ff152d28a6b8dd38c4bc588', 3898042464, 3897894048, 3919127712, 'model.llm.layers.0.mlp.experts.w2_weight_scale', 'F8_E4M3', (128, 2304, 72)),
}

FROZEN_TRANSITIVE_FILES = {'conversion/__init__.py': '01674d45212a46afe040497f35c38d877cd6929dcf1106c39bf4580e7f13f699',
 'conversion/afmoe.py': 'd1d91663fd703614b242ddcd6c4f14907068e19539113d5dde7db87258cb46ae',
 'conversion/arctic.py': '0f81fda5dfdcca4859c6955270d2d7c352ffd20c0a64c4fc4f557cb24d40b556',
 'conversion/baichuan.py': '698f48eab3fffb30226ef8ccd69fd4544ca7cac070fb44e50e70e60d235aae1d',
 'conversion/bailingmoe.py': '719ea7b699d1df9351fb67af5041a188705540a94d84aa554322493c33dcc163',
 'conversion/bailingmoe3.py': '6a29102ec553d62596a74516df27b26392626f6a525f821b684cd596d10773d0',
 'conversion/base.py': '614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef',
 'conversion/beam.py': '95c98b589ce5894f62f3bf97eb244d7b3e4469243d218956582b211e705c184e',
 'conversion/bert.py': '13d46d473f62f766adc68297516d7a29f3b401f17e0d4b293c561bbba1d33faf',
 'conversion/bitnet.py': '175b64e46105466314e0382ecafb02ebc73db732b8c582604f20ee4f9ab6caa5',
 'conversion/bloom.py': 'cf17a9c8717c45121c843112dfce7a2fd2aeab060158fb6349f50397f4963c1d',
 'conversion/chameleon.py': '96db50d7987eaeb7ac720680577aa1fc97616afc5cb1dbcbf24bd29991a18d34',
 'conversion/chatglm.py': '29022b2ce9b177beef8a18e50e56f983b1a5e7b660d3b06cd3bfad10604bdaa1',
 'conversion/chatterbox.py': 'a922a6dbb2243c7e1f77d9223f66f064aba711274deb18021551fac8eba3cf2a',
 'conversion/clef.py': 'b8d3729aa734c9a91e1fcb31487677dc8a3dfd37e6d109045e548cc067032543',
 'conversion/clover.py': '975125388ad8935686967c6945c7f28cc0da9cac38cdc223c3a2a40d962862c9',
 'conversion/codeshell.py': 'd717e5059b63090878ec1db6fb2e50cd9cdc6980111e9b3e89e89b00e8b95a00',
 'conversion/cogvlm.py': '4d0349fd3276f318a11423a2b6349176dbf3a2dd7bfd76dfe69bae6a26ce22dd',
 'conversion/command_r.py': 'cb71ea9bf998cf069334ac1c726792cd4bc4e781ae9bcdd197d6b03662829829',
 'conversion/dbrx.py': '7b28f1384af62bde5e009c0f90f5f0bf26409af447ad6ce91c8511f8eb5b42d4',
 'conversion/deci.py': '1feb845f3430f023f4e9d47777dda5a783eff6c325fba6fb3dce1d1effa1672a',
 'conversion/deepseek.py': '329bf3a75e49945965d576b03fc1c310bad3a7c198d74a9f66c16978d0843fa8',
 'conversion/deepseek41.py': '579f2eeaebde7582ea8cc4d48715d47bf230ed597df6d0fcd3f771a1b647bb59',
 'conversion/domynedge.py': '107b033391f61d72f0818f82dc3435fe61a16c0c4119f98ee87aafcfe1bbf76a',
 'conversion/dots1.py': 'e730b03e8fdff313907876c8e7a56f405a97009b2bbf0c951e6c0362b9696b54',
 'conversion/dots3.py': 'eb2bc5dc58fab2069e17a45343d61fa201b25b86573fc54ffcdd3f890d00a2b4',
 'conversion/dotsocr.py': 'cdd09c97f594b8c411e6df727c71df51df28c8d722c35bd78fdcdd8ffb108d83',
 'conversion/drama3.py': '85b2f12b0cc87d4f5a4c094cbe6df6fa64e6c7483ee3c7eb7c16c86a7b7e2d7d',
 'conversion/dream.py': '1554ba66921a90c4a76eec4ff1644e99a3dd982e5db11573c2738f8cf1003a0b',
 'conversion/ernie.py': '828db416eef663c28610bf64e6c0d81529558bee16d8fce97d3e54b6157b2519',
 'conversion/exaone.py': '9f3dd7859cf59bcf6e900560954fb094e931d603cd3d8b1300ec664ad778b356',
 'conversion/falcon.py': '57697368f41af0ddca9278d2fde3c1d200f92efe9296aa61c51bbd7d217b6a42',
 'conversion/falcon_h1.py': '950a28acfdf998c0b3c5dca7fc715f342300fd96040f58aa429d5b9d6bbab4d4',
 'conversion/fish_s2.py': 'f9b993d411f5d18be07ba5554e09d6683c1d0e53c9fce494281c4b8696e8b94c',
 'conversion/flint.py': '21b58e5d0d68e23bb02a46957b07e4262d505505a20d6dcfa730a3fbc76b92d1',
 'conversion/gemma.py': 'e0704e560cdbedea9a89a7d5b49a570e7482971301dc80389ce39ac9ac3c9aac',
 'conversion/glm.py': '0754351ff3285a04f8d0f2e2c2e73967ad2d3d9b61a3f65f944cc36daa14fa45',
 'conversion/gpt2.py': 'b6c57b549c5545fb228b28e863e29a8b449e59d8370f94f0c3c781d40806e03b',
 'conversion/gpt_oss.py': 'a8f2be2e48fa2c11a0e4c0c5e060f212f7b29d294b8adf4715b29efa4c4d0083',
 'conversion/gptneox.py': '63e06a691f471828e1cd2671b6dd0749953bb347aab525a260ad4c0b2b81e6c2',
 'conversion/granite.py': '1066782187ed1251b9d61660cd290d623e02b30808ada9b4a389d416f3f6fda1',
 'conversion/grok.py': '7784cb4ad5860e0ddc9667a4379e0dafbf11700553249d87fb5b9819354b1fd1',
 'conversion/grovemoe.py': '1a20e35f996016fcaf8dfdaa18ee1e1167001ae13e067ac5c0dd45b7e8525e69',
 'conversion/h2o_lightning.py': 'e5171baf2a0d8469f5c59c3e13fd2b319531c9eac21be0a533353402c46aabc8',
 'conversion/higgs_audio.py': '36fd2c815cc811296f38ce019943d0aa459079fcfc380074514252ac5338ace4',
 'conversion/hrm_text.py': '01f6d22c1a626db41d256cac0e43afbab4c80884bf08e8fe2013ba954091da1a',
 'conversion/hunyuan.py': 'b7e22e8227822595c1e43c5dc5c4b7ac9fe4da5ba1c1dec52f0648a18442c59f',
 'conversion/hy_v4.py': '0958cc54309901322dd951809cc57a1f9ed33a1aa12cb86653e45ee8e18ca7d0',
 'conversion/inkling2.py': 'aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7',
 'conversion/internlm.py': '62eac8f39d3fb9d0d5b9e27f7ddd0a7261fedb1b124047ef3614a32589a1989d',
 'conversion/internvl.py': '275186d2ea58e4504fe643190037bb158ea5390e631de43327bcf00f464d95b0',
 'conversion/jais.py': '752f826b35c2217019c1ce98dfcd42255cac34a0ad8870d31bdc0aa7da588b39',
 'conversion/jamba.py': '1a66ca03190d682a55311c650869299d384227f55cadde7c0d6dc4caa03afbcb',
 'conversion/januspro.py': '0ca502908248bacb54a94df515945d2863a9b3174247bcdf046748b45a203280',
 'conversion/k2_horizon.py': '171243a1a972598eaae619f4a1c81a4df2e9f386aac879ec1ceac64a1823f465',
 'conversion/kimi_k3.py': '8ceedfad232a2b3c7c2ca92d5d93fab8e05ab2306fb03865ff775f3bfeb56853',
 'conversion/kimi_linear.py': 'e88472df4e0dbfe46f3ac45b676c659c18c4421e3148c7bdab5dc4fc766a26df',
 'conversion/kimivl.py': '843c9caa5f2bff3e7dc87dba5b8c4cb24e0f2b163bc24b41d5e18908865056f3',
 'conversion/kokoro.py': '7b1657a8491fa872e0378c249e304f43ac6628139cbf5a91b6c92d99ae9d6f63',
 'conversion/kolibri1.py': 'bc8a76e24d6cd5c1b1ec762f09da4c832a4836e0863e8e67dbd8af0113d04604',
 'conversion/laguna.py': 'b4535ecd0bfb90f70cd4fa9897ba1116e8d7e8c539c42b75bb9f6037eb5bc392',
 'conversion/lev.py': 'df51f36c8ffb38ebe1786c482c919ba8b3dddb557ff29417363270b1d6c1ffc7',
 'conversion/lfm2.py': '8dceb8a5e513434ebaabc6ccbb646f0bbe54db016337988cfa62d4f148425be1',
 'conversion/lfm3.py': 'f5130c3d484bbcf418c61c823a6299c11ef90a8055b3d1be86fe11d49956753e',
 'conversion/lighton_ocr.py': 'df7f8030f4469eaa10aac0b70dda8af2a22b2ddfc6af6f41112e03795ed58c77',
 'conversion/limite.py': '767bba0cb165d93f8217221e7ed601099b4b4817e32e4871658326d6af155e07',
 'conversion/llada.py': 'cf15eddeafcdf09583d3bca5892aaeed9a6827d40af3c3351fd8167e07d8fcd6',
 'conversion/llama.py': '33d3068838f923bdb3f3aea8113ad43bdbe932a25e4554f35fb80ee278c1dde2',
 'conversion/llama4.py': 'a39647bb645f2a667effa2998d6be8a71bdbf412f71b8e095b45a7594f20fbbc',
 'conversion/llava.py': '1010252e27f817c407b23536e0e9b36f462fe47aab3c822b9a651aaaf925e5e6',
 'conversion/magevl.py': '0c51a72ced5ef89b46ee9a80756324fb4d3a90b7fd211d57f9244a940c34fbc1',
 'conversion/maincoder.py': '7ce3968578f4dfd62e6b1639d1ab4aa012b9a3f33b78063a7692be79a682e715',
 'conversion/mamba.py': '8e11ee0c94754f0471762a6770d953c988bbf3744b6734e669a325460492059d',
 'conversion/maple.py': 'f82105b61d8479cfd2af2a45107e9340dc78b1ee459ae2bfb50f3b5bfc0eab02',
 'conversion/mellum.py': '74229c11266afd41e58ae71a2bf1cf1a4166560b3b48fad86abc52f4c8e2ae0b',
 'conversion/metis.py': '25ec765acd99552b5c43c7828ea0150671151ba2a573831f22bf055b6dbef2ca',
 'conversion/mimo.py': 'f0ab957609eb1807d1d9a4c75d4fff26e2c3f82c7e34224499d99aa247a51b75',
 'conversion/minicpm.py': '622ea05dc959596a1cb07991323bcc7305309f123f20a71414b13e91e14de374',
 'conversion/minimax.py': '011e2294dacdaa0aae5a6eabf0fdccb3e472d114b37e0cd26b32dcdefd3f15e8',
 'conversion/minimax_music3.py': 'ccfe17f8a7aa0f2a96fe8cf684cf3c34b445909c08836603f6a7e0b16863d6de',
 'conversion/mistral.py': '8b34e2663ee4964e29aa3a28d6c1e565e087453767da370172d3afe2c3fc36d8',
 'conversion/mistral3.py': '99460e8f5f9cec21db47b121aaed9af6f8372958f8804ded4d4ef35c85d5dadd',
 'conversion/mistral4.py': 'f589d8d86fe9e12e407b450a1c754abacfd925891d2a0e04350eaf56be1f8e34',
 'conversion/moshi.py': 'decc6aef1bee78e73ff3800860c8e3a5d1325834f22f3aba23906e3354578700',
 'conversion/mpt.py': '07513d08befc56233d5520714876bfcf43fdece0f8c8f934249db8dcfe2bae99',
 'conversion/muse_glimmer.py': 'df2620d93e2fd5a952a71715830e2d4155be817df35a8ec8655cfb87a11260ee',
 'conversion/muse_spark.py': '4da483a876ea0a6840bce18c1addb8a6d16566afc9707a7c6742a5c47f9b21cc',
 'conversion/nanbeige.py': 'a3256dfb8253eaff6f5f16f36ec03bb072392599829404d1c97ef1df59b9db58',
 'conversion/nemotron.py': '481c279b8274f465aace7283b143de9c79a502888272e0809278137597c44a29',
 'conversion/olmo.py': 'd97ad239165f720f7c393374cd04d4d1bf7bba55d27ef2111bfa632ccc7cf6b9',
 'conversion/openelm.py': 'bf93fe8be8611a7d5bdc5ee0a1a724db80f69a2045bbab74debb0e99b02cb73c',
 'conversion/orion.py': '1b072a79944a52290b4299b047c0a7f91f7bcb131d332239caa5be86c032802a',
 'conversion/pangu.py': '3c69073f05db63a812735d5a94c8ca75f3eb74916f61ed1b3c72c9752bae408e',
 'conversion/phi.py': 'c8b05d9c91db3a60496b38ffdc2e085e67dec226d15047ab7b1fcf9c0890498c',
 'conversion/pixtral.py': 'ad39d0eb893e05aaa025d520d92834c6645c186398553ffb396ea5fec079a0fd',
 'conversion/plamo.py': 'd577815a1e69c21b26d010a695b281a6da6fbab686c7bdfa7acb20c6912907a3',
 'conversion/plm.py': 'f11eeb8836b675dd26d2f8bb429860821f59fd202a1a36dee1d07179f9b0423e',
 'conversion/pockettts.py': 'fd378e293ed000eda7ece2fcc16bd6938c8895c88ed94284e032153786e56517',
 'conversion/pplx_decider.py': '5f70ed71685c2017181da25647ac2438954a7af4def7eb3923bdac8a405b795f',
 'conversion/qwen.py': '2f62b62fb1527c7693a8e178ca39fae6f04578dd089fb609725e1fce99b5c0cf',
 'conversion/qwen3tts.py': 'dc49821a971f2bf8a8e0dabbc7a5e8b06045b7a9ebf8ee664ee373c82e705484',
 'conversion/qwen3vl.py': '4edd52812d8fece0d2858d9b9275f5ca4d73b81b6c6936f1a5ca1a3ad650804f',
 'conversion/qwen4exp.py': '82f489c339995fa4a33d244e8b1f0756a9ce92e779ab76a7e555f063ae7c2dd8',
 'conversion/qwenvl.py': 'ec8fb850a2ebf19191893a861f18f9db4cfc23ff059543036b7227e5feda73ea',
 'conversion/refact.py': 'af232c6d49ab59e507d5bf672fb34780ff1e1b753402eefb68789d986d94822b',
 'conversion/ricursive.py': '4ca74eff2fa13033dae36a8d99317b0894b602e3341826a368c72e8545f042fe',
 'conversion/rwkv.py': '0d9c40c1966c5eff5f90c088c42bd7e36ad0a9d789d558b9069d0209743a057e',
 'conversion/sarashina2.py': 'fd2a42fbe127c4e6c20afa1640f8e9736a8d825e301e8bc12a156cb303a0c0a0',
 'conversion/sensenova_u1.py': 'cf337638bc93b162b2e1fbf052729214df4f7f5e4cce7e4da2a6f139165791ef',
 'conversion/smallthinker.py': 'e976485465e39adcfd794764111d5c51bf051cdc7aca888c4790938c2ddb7636',
 'conversion/smolvlm.py': '4f069f17c96876ca940fa027fe7a79d05bcb3d18b47694d78d497b3aa8516f53',
 'conversion/soprano.py': '42886478daf5a0a8b438dad07fccb7bc5a0732b46b88b003eafbde1c02b5c236',
 'conversion/spark2_5.py': 'dfe5873de23884e1686619d6743cfaeca3368ce4687f055f0ad5a23549b89e40',
 'conversion/stablelm.py': 'd5d382d98299484f3dc5308419bfd67c49cf44e55431f98ea7e68b8392112685',
 'conversion/starcoder.py': 'd6b83fba5ad11f03d2f904f44ac0e0bac122ef5a392be446bc5dd8ca2ebdc14e',
 'conversion/step3.py': '594ae4b97df840ea6790d6cba3710f4454f38675de6c9d064102a23e5e3f62b4',
 'conversion/t5.py': 'ff1d091d856fca44f33b5a55a7e0ce1e4fe1e116e8794e7a0ce14c9cd58fe6ce',
 'conversion/talkie.py': 'ab06701e8ccba86cae232e8f377d9d877dfe00a84288ec641ae73886241bd48c',
 'conversion/tiny_voca.py': 'ea5a0c01afd040e443b78d7cd7d78f175d6ed27fb9bc91c609d72a9b1c694af3',
 'conversion/ultravox.py': 'aabb7d8065727248b01d68f7d585f176f1ad03dbaa419465a3d66658067b02d2',
 'conversion/vibevoice_asr.py': 'cfa56c88cc0bebeedcdb0594dc0312c29559f10da768a22d9086dcb4c2ae36ab',
 'conversion/vllm_d3.py': '933e1af99f494655433ad5d7ae8df4f77e77e0362ce3759341adb107761fcc94',
 'conversion/vllm_decision2.py': '2a45f421e6810a3efc064d40d0fef9ab69a8a8661eabe94fd652c27bd9581984',
 'conversion/voxcpm.py': '024effa8bf5cc473942eab47c52591531c2fc35a073f6fb9daaadb9fae3ec9ed',
 'conversion/wavtokenizer.py': 'cc6c6fd91cb17070593b37175624c769e904bde584b3e7024906809cfb25a1d8',
 'conversion/xing.py': 'ac7dc6d64dd8cf7577e429a69f7863182a4540f2a9ca628988fed020cb3aa59a',
 'conversion/xverse.py': '3138dbd23ef5b5295520260ff3ed8ee9b2df03d1a0a03a12e11021cd1b2635aa',
 'conversion/youtuvl.py': 'e93fb9ebeff14d11efcfeac22bfd408921a67a8b57f12b499d11cd2c368be60e',
 'conversion/yue2.py': '0e3155eacdadd642e28e1c211da42245af16911bc45033fb6a454fc1e89bdb9d',
 'conversion/zaya1.py': '10494246efe58f2c2b89d0cdc6f264bbb4095146d51ca949616019fceacf2872',
 'conversion/zonos3.py': '569f3e923e8ded4da4cd50cec5656c2452dbe2a8b5df8d3dd05a490444a2337a',
 'gguf-py/gguf/__init__.py': '3ccfc0104cd7ea88c6028743b7bf3f2c89b5f474425de03a217a6072320d7c2f',
 'gguf-py/gguf/constants.py': 'f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b',
 'gguf-py/gguf/gguf.py': 'f0c0eeedad0911784b52ffed8e162a0eb5ae6d535ce35705bc16196e46597a72',
 'gguf-py/gguf/gguf_reader.py': '9501f9df1f81ba5697600e5ee668c82588945d558e0974e506011af64cd76e7c',
 'gguf-py/gguf/gguf_writer.py': '695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0',
 'gguf-py/gguf/lazy.py': 'dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1',
 'gguf-py/gguf/metadata.py': '7cedac3b8457271a3f58e5531a7e6958fdecb9ea072f7895ba5d7f6693c9db29',
 'gguf-py/gguf/quants.py': 'f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84',
 'gguf-py/gguf/scripts/gguf_convert_endian.py': '6ecc8d50c30fa0f3056c666795bcb23ed1de82aad45f86433b9855ce9b546c31',
 'gguf-py/gguf/scripts/gguf_dump.py': 'd8b8fc28e96d15d8a4d6f05cdff4a747f5a06f31172efee9dfc971998ed0203f',
 'gguf-py/gguf/scripts/gguf_editor_gui.py': '6e9d70e850268fff5d4108d9ecbc2b4d90e70b61f08e71f7d37ac20916d854bb',
 'gguf-py/gguf/scripts/gguf_hash.py': '9f277c9338d12a73857a4e54683d7da4d5de01531751f14401267c9289e4197f',
 'gguf-py/gguf/scripts/gguf_new_metadata.py': '972499d35957b4721b9243828d5547d1c84def8d4e6fc641887c6578bf765255',
 'gguf-py/gguf/scripts/gguf_set_metadata.py': 'c8612a7109428a677ea55976dd5eeed6088934ddef7ef01246a5bc7a6e585b3b',
 'gguf-py/gguf/tensor_mapping.py': 'c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463',
 'gguf-py/gguf/utility.py': 'da920e2c62166ec9f30e407e9fb35ec29fda671310ffbf0f8ce856b62f1c70d7',
 'gguf-py/gguf/vocab.py': 'fce519b621f873213973c8186b010d7c41d6bb22134e411c8d47bf3a3e63f807'}

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "json_key_count": JSON_KEY_COUNT,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_PROVENANCE = {
    "byte_end": HEADER_BYTES - 1,
    "byte_range": "bytes=0-%d" % (HEADER_BYTES - 1),
    "byte_start": 0,
    "checker_reads_cache": False,
    "data_base_offset": DATA_BASE_OFFSET,
    "fetched_bytes": HEADER_BYTES,
    "fetched_out_of_band": True,
    "header_len": HEADER_LEN,
    "header_sha256": HEADER_SHA256,
    "json_key_count": JSON_KEY_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The 24 bounded expert slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded "
        "bytes; it makes no network calls and opens no cached checkpoint "
        "file. Slice byte ranges use absolute file offsets, which are "
        "data_base_offset plus the header data_offsets."
    ),
    "tensor_count": TENSOR_COUNT,
    "url": HF_URL,
}

EXPECTED_CONVERTER = {
    "expert": 0,
    "function": CONVERTER_FUNCTION,
    "kinds": {
        "w13": {
            "logical_rows": 8,
            "name": "w13_weight",
            "output_cols": 2304,
            "rows": {"start": 0, "step": 2, "stop": 16},
        },
        "w2": {
            "logical_rows": 8,
            "name": "w2_weight",
            "output_cols": 1152,
            "rows": {"start": 0, "step": 1, "stop": 8},
        },
    },
    "needles": DEQUANT_NEEDLES,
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
    "aggregate": (
        "AND across all 24 expert slices; every slice must pass, no "
        "vacuous OR and no skip on missing"
    ),
    "block": 16,
    "e2m1_levels": E2M1_LEVELS,
    "e4m3_rule": E4M3_RULE,
    "kind": "independent numpy E2M1/E4M3 decode, no converter table import",
    "roundtrip_internal_regression": True,
    "slice_count": 24,
}

EXPECTED_BLOB_KEYS = {
    "absolute_start", "base64", "data_offsets", "dtype", "sha256",
    "shape", "slice_bytes", "source",
}
EXPECTED_OUTPUT_KEYS = {"finite", "sha256", "shape", "values"}


def m63_blob_facts(tuple_value):
    """Rebuild the pinned blob metadata from its compact frozen tuple."""
    size, sha, absolute, start, stop, source, dtype, shape = tuple_value
    return {
        "absolute_start": absolute,
        "data_offsets": [start, stop],
        "dtype": dtype,
        "sha256": sha,
        "shape": list(shape),
        "slice_bytes": size,
        "source": source,
    }


EXPECTED_LAYERS = {
    layer: {
        kind: dict(
            {blob: m63_blob_facts(FROZEN_BLOBS[(layer, kind, blob)]) for blob in BLOBS},
            output={
                "finite": FROZEN_OUTPUTS[(layer, kind)][3],
                "sha256": FROZEN_OUTPUTS[(layer, kind)][1],
                "shape": list(FROZEN_OUTPUTS[(layer, kind)][0]),
                "values": FROZEN_OUTPUTS[(layer, kind)][2],
            },
        )
        for kind in KINDS
    }
    for layer in LAYER_KEYS
}

EXPECTED_CROSS = {
    "layer": 0,
    "m49_w13_output_sha256": M49_OUTPUT_SHA256,
    "m52_w2_output_sha256": M52_OUTPUT_SHA256,
    "blob_digests": {
        "w13": {blob: FROZEN_CROSS_BLOBS[("w13", blob)][1] for blob in BLOBS},
        "w2": {blob: FROZEN_CROSS_BLOBS[("w2", blob)][1] for blob in BLOBS},
    },
    "slices": {
        kind: {blob: m63_blob_facts(FROZEN_CROSS_BLOBS[(kind, blob)]) for blob in BLOBS}
        for kind in KINDS
    },
    "status": "REPRODUCED",
}

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": len(FROZEN_TRANSITIVE_FILES),
    "files": FROZEN_TRANSITIVE_FILES,
    "roots": list(TRANSITIVE_SOURCE_ROOTS),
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

EXPECTED_CONTRACT_BODY = {
    "converter": EXPECTED_CONVERTER,
    "cross_check": EXPECTED_CROSS,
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
    "transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

STATIC_CHECK_NAMES = [
    "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
    "layer_coverage", "slice_coverage", "frozen_header_provenance",
    "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
    "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
    "dependency_pins", "converter_needles", "reference_spec",
    "embedded_slice_blobs", "slice_identity", "output_digest_pins",
    "cross_check_identity", "cross_check_reproduction",
]
SLICE_CHECK_NAMES = ["slice_%s_%s" % (layer, kind) for layer, kind in SLICE_KEYS]
AGGREGATE_CHECK_NAMES = [
    "aggregate_slice_digests", "aggregate_bit_exact",
    "finite_values", "nibble_roundtrip",
]
TAIL_CHECK_NAMES = [
    "scope_flags", "summary_expectations", "no_network", "no_probe_read",
    "sentinel_write", "run_completed", "summary_shape",
    "committed_summary_authentic", "committed_summary_digest",
    "verdict_integrity",
]
CHECK_NAMES = STATIC_CHECK_NAMES + SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES + TAIL_CHECK_NAMES

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks",
    "codebook_witness_sha256", "constants_sha256", "converter_sha256",
    "cross_check_output_sha256", "cycle_audit_required", "description",
    "differing_bytes", "finite_values", "frozen_on", "full_checkpoint",
    "info", "item_b", "lazy_sha256", "layer_count", "layers_checked",
    "no_engine_run", "no_graph_execution", "no_timing", "note",
    "real_weight_slice", "reference_output_sha256", "scope",
    "slice_check_counts", "slice_count", "speed_claim", "summary_path",
    "tensor_mapping_sha256", "verdict",
}
NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
HEX_DIGITS = frozenset("0123456789abcdef")
IMPORT_GATE_CHECKS = (
    "frozen_contract", "frozen_checker_sha256", "converter_live_sha256",
    "base_live_sha256", "tensor_mapping_live_sha256", "constants_live_sha256",
    "lazy_live_sha256", "dependency_pins", "converter_needles",
    "committed_summary_authentic", "transitive_source_pins",
)
_CONVERTER_CACHE = {}


def m63_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def m63_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def m63_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = m63_json_bytes(payload)
    fd, tmp = _TRUSTED_MKSTEMP(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with _TRUSTED_OS_FDOPEN(fd, "wb") as handle:
            handle.write(data)
        _TRUSTED_OS_REPLACE(tmp, path)
    except BaseException:
        try:
            _TRUSTED_OS_UNLINK(tmp)
        except OSError:
            pass
        raise


def m63_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(
            path, m63_json_bytes(m63_fail_closed_summary(m63_display_summary_path(REPO_ROOT, path)))
        )
        return True
    except OSError:
        return False


def m63_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def m63_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def m63_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def m63_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def m63_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def m63_strip_embedded_content(facts):
    """Project embedded base64 payloads down to their frozen metadata."""
    if not isinstance(facts, dict):
        return facts
    out = dict(facts)
    layers = {}
    for layer, entry in dict(out.get("layers") or {}).items():
        layers[layer] = {}
        for kind, detail in dict(entry or {}).items():
            if isinstance(detail, dict):
                layers[layer][kind] = {
                    key: ({b: {k: v for k, v in blob.items() if k != "base64"}
                           for b, blob in value.items()} if key == "slices" and isinstance(value, dict)
                          else ({k: v for k, v in value.items() if k != "base64"}
                                if isinstance(value, dict) else value))
                    for key, value in detail.items()
                }
            else:
                layers[layer][kind] = detail
    out["layers"] = layers
    cross = dict(out.get("cross_check") or {})
    if isinstance(cross.get("slices"), dict):
        cross["slices"] = {
            kind: {blob: {k: v for k, v in item.items() if k != "base64"}
                   for blob, item in detail.items()}
            for kind, detail in cross["slices"].items()
        }
        out["cross_check"] = cross
    return out


def m63_build_summary(verdict, blocker, checks, counts, info, differing, finite,
                      summary_path=SUMMARY_REL):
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
        "reference_output_sha256": REFERENCE_OUTPUT_SHA256,
        "base_sha256": None,
        "lazy_sha256": None,
        "constants_sha256": None,
        "tensor_mapping_sha256": None,
        "codebook_witness_sha256": None,
        "cross_check_output_sha256": M49_OUTPUT_SHA256 + ":" + M52_OUTPUT_SHA256,
        "layers_checked": "%d..%d" % (LAYER_START, LAYER_END - 1),
        "layer_count": len(LAYERS),
        "slice_count": len(SLICE_KEYS),
        "slice_check_counts": {
            "total": len(SLICE_CHECK_NAMES), "passed": 0, "failed": len(SLICE_CHECK_NAMES),
        },
        "differing_bytes": differing,
        "finite_values": finite,
    }


def m63_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = m63_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], 0, 0, summary_path,
    )
    summary["sentinel"] = True
    return summary


def m63_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def m63_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = m63_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def m63_check_layer_coverage(facts):
    if not isinstance(facts, dict):
        return False
    for key, want in (("layer_start", LAYER_START), ("layer_end", LAYER_END)):
        if not m63_is_int(facts.get(key)) or facts[key] != want:
            return False
    section = facts.get("layers")
    if not isinstance(section, dict) or set(section) != set(LAYER_KEYS):
        return False
    return all(set(section[layer] or {}) == set(KINDS) for layer in LAYER_KEYS)


def m63_check_slice_coverage(checks):
    return all(name in checks and isinstance(checks[name], bool) for name in SLICE_CHECK_NAMES)


def m63_check_embedded_slice_blobs(facts):
    try:
        section = facts["layers"]
        if set(section) != set(LAYER_KEYS):
            return False
        for layer in LAYER_KEYS:
            if set(section[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                entry = section[layer][kind]
                if set(entry) != (set(BLOBS) | {"output"}):
                    return False
                for blob in BLOBS:
                    detail = entry[blob]
                    if set(detail) != EXPECTED_BLOB_KEYS:
                        return False
                    encoded = detail["base64"]
                    if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                        return False
                    raw = base64.b64decode(encoded.encode("ascii"), validate=True)
                    if len(raw) != detail["slice_bytes"] or m63_sha256_bytes(raw) != detail["sha256"]:
                        return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def m63_check_slice_identity(facts):
    try:
        section = facts["layers"]
        if set(section) != set(LAYER_KEYS):
            return False
        for layer, kind in SLICE_KEYS:
            entry = section[layer][kind]
            for blob in BLOBS:
                detail = entry[blob]
                want = m63_blob_facts(FROZEN_BLOBS[(layer, kind, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                start, stop = detail["data_offsets"]
                if not m63_is_int(start) or not m63_is_int(stop) or not 0 <= start < stop:
                    return False
                if detail["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                    return False
                if detail["slice_bytes"] > stop - start:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def m63_check_output_pins(facts):
    try:
        section = facts["layers"]
        for layer, kind in SLICE_KEYS:
            output = section[layer][kind]["output"]
            if set(output) != EXPECTED_OUTPUT_KEYS:
                return False
            want = FROZEN_OUTPUTS[(layer, kind)]
            if output != {
                "finite": want[3], "sha256": want[1],
                "shape": list(want[0]), "values": want[2],
            }:
                return False
            if not output["finite"] or not m63_is_sha256(output["sha256"]):
                return False
            if output["values"] != want[2] or output["values"] <= 0:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def m63_check_cross_identity(facts):
    try:
        cross = facts["cross_check"]
        if set(cross) != set(EXPECTED_CROSS):
            return False
        for key in ("layer", "m49_w13_output_sha256", "m52_w2_output_sha256", "status"):
            if cross[key] != EXPECTED_CROSS[key]:
                return False
        digests = cross["blob_digests"]
        if set(digests) != set(KINDS):
            return False
        for kind in KINDS:
            if set(digests[kind]) != set(BLOBS):
                return False
            for blob in BLOBS:
                if digests[kind][blob] != FROZEN_CROSS_BLOBS[(kind, blob)][1]:
                    return False
        slices = cross["slices"]
        if set(slices) != set(KINDS):
            return False
        for kind in KINDS:
            if set(slices[kind]) != set(BLOBS):
                return False
            for blob in BLOBS:
                detail = slices[kind][blob]
                want = m63_blob_facts(FROZEN_CROSS_BLOBS[(kind, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                raw = base64.b64decode(detail["base64"].encode("ascii"), validate=True)
                if len(raw) != detail["slice_bytes"] or m63_sha256_bytes(raw) != detail["sha256"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def m63_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and m63_parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def m63_parse_byte_range(value):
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


def m63_check_live_hash(path, expected):
    return path.is_file() and m63_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def m63_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def m63_check_needles(root, facts, needles, path):
    text = m63_read_text(root / path)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == DEQUANT_NEEDLES and all(needle in text for needle in needles)


def m63_check_converter_needles(root, facts):
    return m63_check_needles(root, facts, DEQUANT_NEEDLES, CONVERTER_REL)


def m63_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def m63_check_reference_spec(facts):
    return isinstance(facts, dict) and facts.get("reference") == EXPECTED_REFERENCE


def m63_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def m63_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def m63_check_no_network():
    """Static self-check: no network imports or URL-fetch calls in this checker."""
    tree = ast.parse(_TRUSTED_PATH_READ_TEXT(Path(__file__), encoding="utf-8"))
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


def m63_check_no_probe_read():
    """Static self-check: no probe/cache paths, file opens or mmap in this checker."""
    tree = ast.parse(_TRUSTED_PATH_READ_TEXT(Path(__file__), encoding="utf-8"))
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


def m63_check_summary_shape(summary):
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
        or not all(m63_is_int(value) for value in counts.values())
    ):
        return False
    slice_counts = summary["slice_check_counts"]
    if (
        not isinstance(slice_counts, dict)
        or set(slice_counts) != {"total", "passed", "failed"}
        or not all(m63_is_int(value) for value in slice_counts.values())
        or slice_counts["total"] != len(SLICE_CHECK_NAMES)
    ):
        return False
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required",
                "frozen_on", "summary_path", "item_b", "layers_checked",
                "reference_output_sha256", "cross_check_output_sha256"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    if summary["codebook_witness_sha256"] is not None:
        return False
    for key in ("base_sha256", "lazy_sha256", "constants_sha256", "tensor_mapping_sha256"):
        if not m63_is_sha256(summary[key]):
            return False
    if not m63_is_sha256(summary["converter_sha256"]):
        return False
    if summary["reference_output_sha256"] != REFERENCE_OUTPUT_SHA256:
        return False
    for key in ("differing_bytes", "finite_values", "layer_count", "slice_count"):
        if not m63_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["layer_count"] != len(LAYERS) or summary["slice_count"] != len(SLICE_KEYS):
        return False
    if summary["layers_checked"] != "%d..%d" % (LAYER_START, LAYER_END - 1):
        return False
    return "sentinel" not in summary


def m63_collect_source_snapshot(root, facts):
    """Read every pinned source once and return (ok, immutable abs-path -> bytes map)."""
    try:
        pinned = facts["transitive_source_pins"]
    except (KeyError, TypeError):
        return False, None
    if pinned != EXPECTED_TRANSITIVE_PIN_META:
        return False, None
    root = Path(root).resolve()
    found = {}
    snapshot = {}
    for relroot in TRANSITIVE_SOURCE_ROOTS:
        base = root / relroot
        if not base.is_dir():
            return False, None
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            if not path.is_file():
                return False, None
            data = _TRUSTED_PATH_READ_BYTES(path)
            found[path.relative_to(root).as_posix()] = m63_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != FROZEN_TRANSITIVE_FILES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def m63_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = m63_collect_source_snapshot(root, facts)
    return ok


def m63_decode_slices(facts):
    section = facts["layers"]
    blobs = {}
    for layer, kind in SLICE_KEYS:
        detail = section[layer][kind]
        blobs[(layer, kind)] = {
            name: base64.b64decode(detail[name]["base64"].encode("ascii"), validate=True)
            for name in BLOBS
        }
    cross = facts["cross_check"]["slices"]
    for kind in KINDS:
        blobs[("cross", kind)] = {
            name: base64.b64decode(cross[kind][name]["base64"].encode("ascii"), validate=True)
            for name in BLOBS
        }
    return blobs


class _M63SnapshotLoader:
    """Execute exact bytes from the immutable source snapshot, never from disk."""

    def __init__(self, fullname, source, origin):
        self._fullname = fullname
        self._source = source
        self._origin = origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = self._origin
        code = compile(self._source, self._origin, "exec", dont_inherit=True)
        exec(code, module.__dict__)


class _M63SnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M63: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _M63SnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _m63_preload_external_modules():
    for name in EXTERNAL_PRELOAD_MODULES:
        try:
            __import__(name)
        except ImportError:
            pass
    try:
        import transformers as _m63_tf
        getattr(_m63_tf, "AutoConfig", None)
    except Exception:
        pass


def m63_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m63_conv_" + m63_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
    module_map = {}
    for abspath, data in snapshot.items():
        path = Path(abspath)
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            continue
        if rel.startswith("conversion/"):
            parts = rel[len("conversion/"):].split("/")
            base = prefix
        elif rel.startswith("gguf-py/gguf/"):
            parts = rel[len("gguf-py/gguf/"):].split("/")
            base = "gguf"
        else:
            continue
        if parts[-1] == "__init__.py":
            name = base if len(parts) == 1 else base + "." + ".".join(parts[:-1])
            is_package = True
        else:
            name = base + "." + ".".join(parts[:-1] + [parts[-1][:-3]])
            is_package = False
        module_map[name] = (data, abspath, is_package)
    return module_map, prefix


def m63_install_snapshot_loader(root, snapshot, converter_path):
    _m63_preload_external_modules()
    module_map, prefix = m63_build_module_map(root, snapshot, converter_path)
    finder = _M63SnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def m63_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def m63_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = m63_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M63: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M63: converter source is not in the pinned snapshot")
    key = (str(path), m63_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = m63_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _M63SnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        m63_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def m63_make_inputs(blobs, facts, kind):
    """Build eager fake tensors from the validated slice spec."""
    converter = facts["converter"]
    spec = converter["kinds"][kind]
    start, stop, step = spec["rows"]["start"], spec["rows"]["stop"], spec["rows"]["step"]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    weight_cols = out_cols // 2
    scale_cols = out_cols // 16
    packed = torch.frombuffer(bytearray(blobs["packed"]), dtype=torch.uint8).clone().reshape(
        logical_rows, weight_cols
    )
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(
        1, stop, scale_cols
    )
    amax = torch.frombuffer(bytearray(blobs["amax"]), dtype=torch.float32).clone().reshape(1)
    denominator = torch.frombuffer(bytearray(blobs["denominator"]), dtype=torch.float32).clone().reshape(1)
    weight = torch.zeros((1, stop, weight_cols), dtype=torch.uint8)
    weight[0, start::step, :] = packed
    rows = slice(start, stop, step)
    return weight, scale, amax, denominator, spec["name"], converter["expert"], rows


def m63_independent_e4m3_table():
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


def m63_independent_reference(blobs, facts, kind):
    """Independent E2M1/E4M3 decode of the bounded expert slice."""
    spec = facts["converter"]["kinds"][kind]
    start, stop, step = spec["rows"]["start"], spec["rows"]["stop"], spec["rows"]["step"]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    levels = np.array(E2M1_LEVELS, dtype=np.float32)
    table = m63_independent_e4m3_table()
    packed = np.frombuffer(blobs["packed"], dtype=np.uint8).reshape(logical_rows, out_cols // 2)
    stored = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(stop, out_cols // 16)
    scales = stored[start::step]
    if np.isnan(table[scales]).any():
        raise ValueError("independent reference: NaN E4M3 block scale")
    values = np.empty((logical_rows, out_cols), dtype=np.float32)
    values[:, 0::2] = levels[packed & 15]
    values[:, 1::2] = levels[packed >> 4]
    values.reshape(logical_rows, -1, 16)[:] *= table[scales][:, :, None]
    amax = np.float32(struct.unpack("<f", blobs["amax"])[0])
    denominator = np.float32(struct.unpack("<f", blobs["denominator"])[0])
    values *= np.float32(amax) / np.float32(denominator)
    return values, table[scales], amax / denominator


def m63_recover_nibbles(values, block_scales, factor):
    """Internal regression invariant: re-encode using the reference block factor."""
    positive_levels = np.array(E2M1_LEVELS[:8], dtype=np.float32)
    divided = values / (np.repeat(block_scales, 16, axis=1) * factor)
    magnitude = np.abs(divided)
    index = np.zeros(magnitude.shape, dtype=np.int64)
    for level in range(1, len(positive_levels)):
        mid = np.float32((positive_levels[level - 1] + positive_levels[level]) / np.float32(2.0))
        index += (magnitude > mid).astype(np.int64)
    return index + 8 * np.signbit(divided).astype(np.int64)


def m63_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


def m63_original_nibbles(blobs, facts, kind):
    spec = facts["converter"]["kinds"][kind]
    rows, out_cols = spec["logical_rows"], spec["output_cols"]
    packed = np.frombuffer(blobs["packed"], dtype=np.uint8).reshape(rows, out_cols // 2)
    original = np.empty((rows, out_cols), dtype=np.uint8)
    original[:, 0::2] = packed & 15
    original[:, 1::2] = packed >> 4
    return original


def m63_run_slice_checks(facts, module, blobs, info):
    """Call the live converter and independent reference on all 24 slices."""
    result = {name: False for name in SLICE_CHECK_NAMES}
    for name in AGGREGATE_CHECK_NAMES:
        result[name] = False
    differing = 0
    finite = 0
    digest_ok = True
    exact_ok = True
    finite_ok = True
    roundtrip_ok = True
    try:
        for layer, kind in SLICE_KEYS:
            raw = blobs[(layer, kind)]
            output = facts["layers"][layer][kind]["output"]
            weight, scale, amax, denominator, name, expert, rows = m63_make_inputs(raw, facts, kind)
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, lambda: amax, lambda: denominator,
                name, expert, rows,
            )
            reference, block_scales, factor = m63_independent_reference(raw, facts, kind)
            converted_bytes = converted.tobytes()
            reference_bytes = reference.tobytes()
            diff = m63_count_differing_bytes(converted_bytes, reference_bytes)
            differing += diff if m63_is_int(diff) and diff >= 0 else 10 ** 9
            n_finite = int(np.count_nonzero(np.isfinite(converted)))
            finite += n_finite
            nibbles = m63_recover_nibbles(converted, block_scales, factor)
            original = m63_original_nibbles(raw, facts, kind)
            recovered = int(np.count_nonzero(nibbles == original))
            slice_ok = bool(
                converted.dtype == np.float32
                and list(converted.shape) == output["shape"]
                and converted.size == output["values"]
                and m63_sha256_bytes(converted_bytes) == output["sha256"]
                and m63_sha256_bytes(reference_bytes) == output["sha256"]
                and converted_bytes == reference_bytes
                and diff == 0
                and n_finite == output["values"]
                and bool(np.isfinite(reference).all())
                and recovered == output["values"]
            )
            result["slice_%s_%s" % (layer, kind)] = slice_ok
            digest_ok = digest_ok and m63_sha256_bytes(converted_bytes) == output["sha256"]
            digest_ok = digest_ok and m63_sha256_bytes(reference_bytes) == output["sha256"]
            exact_ok = exact_ok and converted_bytes == reference_bytes and diff == 0
            finite_ok = finite_ok and n_finite == output["values"] and bool(np.isfinite(reference).all())
            roundtrip_ok = roundtrip_ok and recovered == output["values"]
        aggregate_digest = m63_reference_aggregate_digest(facts)
        result["aggregate_slice_digests"] = bool(digest_ok and aggregate_digest == REFERENCE_OUTPUT_SHA256)
        result["aggregate_bit_exact"] = bool(exact_ok and differing == 0)
        result["finite_values"] = bool(finite_ok and finite == TOTAL_OUTPUT_VALUES)
        result["nibble_roundtrip"] = bool(roundtrip_ok)
        info.append(
            "live dequant: %d layers x %d kinds = %d slices; converter and independent "
            "E2M1/E4M3 reference agree byte-for-byte on every slice"
            % (len(LAYERS), len(KINDS), len(SLICE_KEYS))
        )
        info.append(
            "digests: %d/%d per-slice converter and reference outputs match the frozen "
            "F32 digests; aggregate output digest %s"
            % (len(SLICE_KEYS), len(SLICE_KEYS), REFERENCE_OUTPUT_SHA256)
        )
        info.append(
            "finite: %d/%d F32 values finite; differing converter/reference bytes %d/%d"
            % (finite, TOTAL_OUTPUT_VALUES, differing, TOTAL_OUTPUT_VALUES * 4)
        )
        info.append(
            "nibble roundtrip is an internal regression invariant only, not independent "
            "correctness proof: %d/%d nibbles recovered"
            % (finite, TOTAL_OUTPUT_VALUES)
        )
    except Exception as exc:
        info.append("slice_checks_exception: %s: %s" % (type(exc).__name__, exc))
    return result, differing, finite


def m63_reference_aggregate_digest(facts):
    """Digest of the ordered per-slice output digests, pinned for the whole gate."""
    blob = "".join(
        "%s:%s:%s\n" % (layer, kind, facts["layers"][layer][kind]["output"]["sha256"])
        for layer, kind in SLICE_KEYS
    )
    return m63_sha256_bytes(blob.encode("ascii"))


def m63_run_cross_check(facts, module, info):
    """Reproduce the frozen M49 w13 and M52 w2 layer-0 output digests."""
    try:
        raw_blobs = m63_decode_slices(facts)
        for kind, expected in (("w13", M49_OUTPUT_SHA256), ("w2", M52_OUTPUT_SHA256)):
            raw = raw_blobs[("cross", kind)]
            weight, scale, amax, denominator, name, expert, rows = m63_make_inputs(raw, facts, kind)
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, lambda: amax, lambda: denominator,
                name, expert, rows,
            )
            reference, _, _ = m63_independent_reference(raw, facts, kind)
            if m63_sha256_bytes(converted.tobytes()) != expected:
                return False
            if m63_sha256_bytes(reference.tobytes()) != expected:
                return False
            if converted.tobytes() != reference.tobytes():
                return False
            if not bool(np.isfinite(converted).all()):
                return False
        info.append(
            "cross_check: layer-0 converter outputs reproduce the frozen M49 w13 digest %s "
            "and M52 w2 digest %s byte-for-byte"
            % (M49_OUTPUT_SHA256, M52_OUTPUT_SHA256)
        )
        return True
    except Exception as exc:
        info.append("cross_check_exception: %s: %s" % (type(exc).__name__, exc))
        return False


def m63_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = m63_verdict_counts
    trusted_build_summary = m63_build_summary
    trusted_json_bytes = m63_json_bytes
    trusted_write_json = m63_write_json
    trusted_sha256_bytes = m63_sha256_bytes
    trusted_check_summary_shape = m63_check_summary_shape
    trusted_fail_closed_summary = m63_fail_closed_summary
    trusted_neutralize_summary = m63_neutralize_summary
    trusted_display_path = m63_display_summary_path
    trusted_load_module = m63_load_converter_module
    trusted_run_slices = m63_run_slice_checks
    trusted_run_cross = m63_run_cross_check
    trusted_restore = _m63_restore_trusted_state
    trusted_check_transitive = m63_check_transitive_source_pins
    trusted_collect_snapshot = m63_collect_source_snapshot
    trusted_slice_coverage = m63_check_slice_coverage
    trusted_sha256 = hashlib.sha256
    trusted_json_loads = json.loads
    trusted_read_bytes = Path.read_bytes
    trusted_read_text = Path.read_text

    def measure(path):
        return trusted_sha256(trusted_read_bytes(path)).hexdigest() if path.is_file() else None

    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = trusted_display_path(root, summary_path)
    uncommitted_bootstrap = bool(bootstrap and not m63_is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure(canonical_path)
    converter_sha = measure(root / CONVERTER_REL)
    base_sha = measure(root / BASE_REL)
    mapping_sha = measure(root / TENSOR_MAPPING_REL)
    constants_sha = measure(root / CONSTANTS_REL)
    lazy_sha = measure(root / LAZY_REL)
    differing = 0
    finite = 0
    checks["verdict_integrity"] = True
    sentinel_ok = True
    try:
        trusted_write_json(summary_path, trusted_fail_closed_summary(shown_path))
    except Exception as exc:
        sentinel_ok = False
        info.append("sentinel_write_failed: %s: %s" % (type(exc).__name__, exc))
        if not trusted_neutralize_summary(summary_path):
            info.append(
                "stale_summary_cleanup_failed: %s may still be readable; "
                "trust the NO_GO verdict and nonzero exit status only" % summary_path
            )
        failed = {name: False for name in CHECK_NAMES}
        counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
        return trusted_build_summary(
            "NO_GO", "sentinel_write", failed, counts, info, 0, 0, shown_path,
        )
    try:
        facts = trusted_json_loads(trusted_read_text(root / CONTRACT_REL, encoding="utf-8"))
        info.append(BOOTSTRAP_INFO)
        if uncommitted_bootstrap:
            info.append(
                "BOOTSTRAP PASS (uncommitted): the summary at %s is a first-time "
                "generation result, not the committed canonical gate result; "
                "exit 0 is generation-only and no committed digest was verified"
                % shown_path
            )
        checker_sha = trusted_sha256(trusted_read_bytes(Path(__file__))).hexdigest()
        checks["frozen_contract"] = m63_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            m63_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["layer_coverage"] = m63_check_layer_coverage(facts)
        checks["slice_coverage"] = trusted_slice_coverage(checks)
        checks["frozen_header_provenance"] = m63_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = m63_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = m63_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = m63_check_live_hash(
            root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256
        )
        checks["constants_live_sha256"] = m63_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = m63_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = m63_check_dependency_pins(facts)
        checks["converter_needles"] = m63_check_converter_needles(root, facts)
        checks["reference_spec"] = m63_check_reference_spec(facts)
        checks["embedded_slice_blobs"] = m63_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = m63_check_slice_identity(facts)
        checks["output_digest_pins"] = m63_check_output_pins(facts)
        checks["cross_check_identity"] = m63_check_cross_identity(facts)
        checks["scope_flags"] = m63_check_scope_flags(facts)
        checks["summary_expectations"] = m63_check_summary_expectations(facts)
        checks["no_network"] = m63_check_no_network()
        checks["no_probe_read"] = m63_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        if integrity_ok:
            ok, source_snapshot = trusted_collect_snapshot(root, facts)
            checks["transitive_source_pins"] = ok
            if ok:
                module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
                blobs = m63_decode_slices(facts)
                computed, differing, finite = trusted_run_slices(facts, module, blobs, info)
                for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES:
                    checks[name] = bool(computed[name])
                checks["cross_check_reproduction"] = bool(trusted_run_cross(facts, module, info))
            else:
                info.append("transitive source pins failed; no external module was imported")
        else:
            info.append(
                "integrity gate closed: external converter and gguf modules were "
                "not imported; all live checks are False"
            )
        trusted_restore()
        info.append(
            "evidence: real HF expert slices from %s, header len %d, data base %d, "
            "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: %d layers x %d kinds (w13 rows 0:16:2 -> 8x2304, w2 rows "
            "0:8:1 -> 8x1152), %d bounded expert slices embedded as base64"
            % (len(LAYERS), len(KINDS), len(SLICE_KEYS))
        )
        info.append(
            "pin closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s; "
            "%s sha256 %s"
            % (
                CONVERTER_REL, CONVERTER_SHA256, BASE_REL, BASE_SHA256,
                TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256, CONSTANTS_REL, CONSTANTS_SHA256,
                LAZY_REL, LAZY_SHA256,
            )
        )
        info.append(
            "transitive source pins: %d Python files under conversion/ and gguf-py/gguf/ "
            "are frozen and verified before any import; no bytecode cache is read or written"
            % len(FROZEN_TRANSITIVE_FILES)
        )
        info.append(M49_RELATIONSHIP)
        info.append(DOC_NOTE)
        info.append(CYCLE_AUDIT_REQUIRED)
        checks["run_completed"] = True
    except Exception as exc:
        info.append("exception: %s: %s" % (type(exc).__name__, exc))

    checks["sentinel_write"] = sentinel_ok
    checks["summary_shape"] = True
    checks["committed_summary_digest"] = True

    def assemble(path_value=None):
        verdict, blocker, counts = trusted_verdict_counts(checks)
        shown = shown_path if path_value is None else path_value
        summary = trusted_build_summary(
            verdict, blocker, checks, counts, info, differing, finite, shown,
        )
        summary["base_sha256"] = base_sha
        summary["converter_sha256"] = converter_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        passed_slices = sum(1 for name in SLICE_CHECK_NAMES if checks[name] is True)
        summary["slice_check_counts"] = {
            "total": len(SLICE_CHECK_NAMES),
            "passed": passed_slices,
            "failed": len(SLICE_CHECK_NAMES) - passed_slices,
        }
        return summary

    trusted_restore()
    summary = assemble()
    checks["summary_shape"] = trusted_check_summary_shape(summary)
    if m63_is_canonical(summary_path, root) and not bootstrap:
        checks["committed_summary_digest"] = (
            trusted_sha256_bytes(trusted_json_bytes(assemble(SUMMARY_REL))) == EXPECTED_SUMMARY_SHA256
        )
    summary = assemble()

    # Fail closed even if external code mutated module globals during the import.
    failed = sorted(name for name, ok in checks.items() if not ok)
    expected_verdict = "PASS" if not failed else "NO_GO"
    expected_blocker = "" if not failed else ", ".join(failed)
    expected_counts = {
        "total": len(checks),
        "passed": len(checks) - len(failed),
        "failed": len(failed),
    }
    integrity_ok = (
        summary["verdict"] == expected_verdict
        and summary["blocker"] == expected_blocker
        and summary["check_counts"] == expected_counts
        and summary["verdict"] == ("PASS" if all(checks.values()) else "NO_GO")
    )
    checks["verdict_integrity"] = integrity_ok
    summary = assemble()
    try:
        trusted_write_json(summary_path, summary)
    except Exception as exc:
        if not trusted_neutralize_summary(summary_path):
            raise OSError(
                "final summary write failed (%s); stale summary at %s may remain "
                "readable, trust the nonzero exit status only" % (exc, summary_path)
            ) from exc
        raise
    return summary


def m63_print_summary(summary):
    counts = summary["check_counts"]
    slices = summary["slice_check_counts"]
    print("%s %d/%d" % (summary["verdict"], counts["passed"], counts["total"]))
    print("verdict: " + summary["verdict"])
    print("blocker: " + summary["blocker"])
    print("slice checks: %d/%d" % (slices["passed"], slices["total"]))
    for name in sorted(summary["checks"]):
        print("  %-32s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %d" % summary["differing_bytes"])
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def m63_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def m63_main(argv=None):
    trusted_run = m63_run_check
    trusted_print = m63_print_summary
    args = m63_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = trusted_run(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    trusted_print(summary)
    for line in summary["info"]:
        if line.startswith("BOOTSTRAP PASS (uncommitted):"):
            print(line)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


_TRUSTED_BUILTINS_SNAPSHOT = dict(vars(builtins))
_TRUSTED_GLOBAL_NAMES = (
    "m63_verdict_counts", "m63_build_summary", "m63_json_bytes", "m63_sha256_bytes",
    "m63_check_summary_shape", "m63_write_json", "m63_fail_closed_summary",
    "m63_neutralize_summary", "m63_display_summary_path", "m63_load_json",
    "m63_is_sha256", "m63_is_int", "m63_check_frozen_contract",
    "m63_check_layer_coverage", "m63_check_slice_coverage",
    "m63_check_embedded_slice_blobs", "m63_check_slice_identity",
    "m63_check_output_pins", "m63_check_cross_identity",
    "m63_check_header_provenance", "m63_parse_byte_range", "m63_check_live_hash",
    "m63_check_needles", "m63_check_converter_needles",
    "m63_check_dependency_pins", "m63_check_reference_spec",
    "m63_check_scope_flags", "m63_check_summary_expectations",
    "m63_check_no_network", "m63_check_no_probe_read",
    "m63_check_transitive_source_pins", "m63_collect_source_snapshot",
    "m63_decode_slices", "m63_make_inputs", "m63_independent_e4m3_table",
    "m63_independent_reference", "m63_recover_nibbles", "m63_original_nibbles",
    "m63_count_differing_bytes", "m63_reference_aggregate_digest",
    "m63_load_converter_module", "m63_build_module_map",
    "m63_install_snapshot_loader", "m63_remove_snapshot_loader",
    "_m63_preload_external_modules", "m63_run_slice_checks", "m63_run_cross_check",
    "m63_blob_facts", "m63_read_text", "m63_strip_embedded_content",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _m63_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(m63_main())
