#!/usr/bin/env python3
"""Offline fail-closed NVFP4 dequant gate for all 128 experts on core layer 6."""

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

# Bind security-relevant callables before converter or gguf code is executed.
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
CONTRACT_REL = "tools/audit/EXPERT_DEQUANT_ALL128.json"
SUMMARY_REL = "tools/audit/M67_EXPERT_DEQUANT_ALL128_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONVERTER_FUNCTION = "_dequant_expert_chunk"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
LAYER = 6
EXPERT_COUNT = 128
ROW = 0
EXPERT_KEYS = tuple(str(n) for n in range(EXPERT_COUNT))
KINDS = ("w13", "w2")
BLOBS = ("packed", "scale", "amax", "denominator")
SLICE_KEYS = tuple((e, k) for e in EXPERT_KEYS for k in KINDS)

NOTE = (
    "fail-closed bit-exact NVFP4 dequant gate for the leading logical row of "
    "all 128 routed experts on core loop layer 6; no full checkpoint, no engine "
    "run, no timing, no speed claim"
)
DESCRIPTION = (
    "M67 embeds 256 bounded real HF expert weight slices fetched out of band: "
    "the leading logical row (row 0) of both w13 and w2 for each of the 128 "
    "routed experts of core loop layer 6. The offline checker calls the real "
    "converter _dequant_expert_chunk on each slice with rows=slice(0,1,1) and "
    "compares float32 bytes with an independent E2M1/E4M3 reference, the frozen "
    "output digest and an internal nibble-regression invariant. M63 verified "
    "expert 0 of core layer 6 plus all 12 layers at expert 0. M67 generalizes "
    "expert coverage to all 128 routed experts on layer 6 only, which is the "
    "evidence needed for union-resident MoE routing: any expert the router "
    "selects must dequantize bit-exactly. Scope is dequant math only: no full "
    "checkpoint conversion, no tensor or logits parity, no engine run, no graph "
    "execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint "
    "and an independent ModelOpt reference; M63 verified expert 0 of layer 6 "
    "and all 12 layers at expert 0, M67 generalizes to all 128 experts on "
    "layer 6 row 0 only"
)
M63_RELATIONSHIP = (
    "M63 verified expert 0 of core layer 6 plus all 12 layers at expert 0; "
    "M67 generalizes to all 128 routed experts on layer 6 row 0 only"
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
    "m67_real_slices.json", "m67_digests.json",
)

HF_URL = 'https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors'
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
M63_W13_OUTPUT_SHA256 = "e4977a9adc460cbf51314fe86cfddf857a9672e5cf98422f46810169620e2624"
M63_W2_OUTPUT_SHA256 = "66452c9105dc5993e1c2361939b12fb3a9180deb6e5547991b1c99d7ac156621"
REFERENCE_OUTPUT_SHA256 = "2fc260e8048865776bf6a58ec5dcc731221ba948cbc94309b67739bc44548a2c"
EXPECTED_SUMMARY_SHA256 = "4a4d2380cf25b6ec9293090545b4789aed1dace442342ac57056f60a2ed07bb3"
FETCHED_UTC = "2026-11-29T07:56:47Z"

TOTAL_OUTPUT_VALUES = 128 * (2304 + 1152)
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
    "if name in self._packed_experts:",
    "target = name.replace(\".w13_weight\", \".gate_up_proj\").replace(\".w2_weight\", \".down_proj\")",
    "yield self.map_tensor_name(target, try_suffixes=()) + \".weight\", cast(\"Tensor\", self._packed_experts[name])",
]

FROZEN_BLOBS = {
    ('0', 'w13', 'packed'): (1152, 'c4b89c910470489ccf219c4c1c759611ec4515eb04cf940ca3e7cd416c3f69bf', 17487587424, 17487439008, 17487440160, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('0', 'w13', 'scale'): (144, '311dcfd4f72a3ccfb89a8339efb36743569120c96a9e825f7c772d8f02addfa4', 8951654496, 8951506080, 8951506224, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('0', 'w13', 'amax'): (4, '2f196e0fb28ef432a7552bbcfc153963cb356c125c5e3f940278819d509f0b73', 691264, 542848, 542852, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('0', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('0', 'w2', 'packed'): (576, '9eb71c8f84553b9dc364dc300a64972de2bd13ca95ad6978a19579cd8ab9fe0c', 17827326048, 17827177632, 17827178208, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('0', 'w2', 'scale'): (72, '8bcbadeb94812945d6d81522394286eba283d97af2c5cbbba9c2cc581739be38', 8994121824, 8993973408, 8993973480, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('0', 'w2', 'amax'): (4, '723c67dbf3d0a42fdc4a4f0d2deed19449c6eb27340db38f2a12533cab4964ca', 691780, 543364, 543368, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('0', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('1', 'w13', 'packed'): (1152, '877d9037c7f40cb164a4401949dc084ce2c57e3c30ce488fc61db6ded0c7cc0b', 17490241632, 17490093216, 17490094368, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('1', 'w13', 'scale'): (144, '648e7640523b0548f9bbe1ce1c709cf6c9c0d772c41a1350f8d20a46e8830adf', 8951986272, 8951837856, 8951838000, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('1', 'w13', 'amax'): (4, 'ba39825a5d8af44032463fce062fac43fb968a521708f61103e0ba2f31556113', 691268, 542852, 542856, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('1', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('1', 'w2', 'packed'): (576, '74161d323699db1b8ffee98039ab1f5bd994f1bb4b261c435913e9d941fdd7fd', 17828653152, 17828504736, 17828505312, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('1', 'w2', 'scale'): (72, '3a47ddf3c2a7cbd595d725b716b95b8bc5aac6d7a59ecbb9ed6f1811c5a178b7', 8994287712, 8994139296, 8994139368, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('1', 'w2', 'amax'): (4, '8af8dafa3db48d75754aa0e54d1ed9ee17f98de1cca0b3a8b488c1f2e4bdfef3', 691784, 543368, 543372, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('1', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('2', 'w13', 'packed'): (1152, '7426d21d379bc8809314c6a3e5951afc6a59530234094a916c16ce40f4a9e1d5', 17492895840, 17492747424, 17492748576, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('2', 'w13', 'scale'): (144, '16d05f73cb39e5756f0857145ac0e20078de71226aa0ff94fc5c361bcedeb78c', 8952318048, 8952169632, 8952169776, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('2', 'w13', 'amax'): (4, 'bdeed0e9f9740ca2e1db9b111f8913271f1dbbdc1b5c944d27590162065c4aab', 691272, 542856, 542860, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('2', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('2', 'w2', 'packed'): (576, 'c1efc7629cf9bf6e389db9710a9625ebc6f742020e2bd308bd89ceee64840cff', 17829980256, 17829831840, 17829832416, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('2', 'w2', 'scale'): (72, '6a8eebc3a9df4a0146ca899c2eb3941be77b20ed6efa930365f0068d6d34a51d', 8994453600, 8994305184, 8994305256, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('2', 'w2', 'amax'): (4, 'b758219d29338f43c378fe88577f85aac78b7e2752410d5093de7283fa458e63', 691788, 543372, 543376, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('2', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('3', 'w13', 'packed'): (1152, 'fb4861482df27d1a4c2c28ac6e20cb5a7981016158e7b94dc7209b7fd9066902', 17495550048, 17495401632, 17495402784, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('3', 'w13', 'scale'): (144, 'ed0246effa598bd6500f3f46e1a23895ada5dc77d0f52a4089014668218bc591', 8952649824, 8952501408, 8952501552, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('3', 'w13', 'amax'): (4, '4abffffac3baa7e50c809a790ff04be6b9e9dafff3a1a29761ebe6857c538f56', 691276, 542860, 542864, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('3', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('3', 'w2', 'packed'): (576, '0bfcebff7665c50f34e45bafb2dd4921e93b71a72c46e0c64e48bd7b12e14e02', 17831307360, 17831158944, 17831159520, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('3', 'w2', 'scale'): (72, 'ccd0cff3978be6e4e2cf161a07192bc6d6660f1ee9b0558d1d27b1fe14e4eb61', 8994619488, 8994471072, 8994471144, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('3', 'w2', 'amax'): (4, '7d0420645b401ceb2dbd2877630a8bcecfc660463c3ae6fad3dc91d98cfaf3e1', 691792, 543376, 543380, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('3', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('4', 'w13', 'packed'): (1152, '1f80478834657eda99da80f5b8a3d2fa5ce8345b35daf2ebd97c9ae6f3992174', 17498204256, 17498055840, 17498056992, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('4', 'w13', 'scale'): (144, 'f68b0121124699724748ec73c7a83cd2d4a33eb16706a534f1bf028ce6e0a733', 8952981600, 8952833184, 8952833328, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('4', 'w13', 'amax'): (4, '9312d2f6476959f4d41f8ceef1089415ec5345af2c6ac37b2fb01a1c2373a270', 691280, 542864, 542868, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('4', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('4', 'w2', 'packed'): (576, 'd06803f99ecbf2f1cd1daa966aa92dadd49c1d4afe7de37161ef612598e5592a', 17832634464, 17832486048, 17832486624, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('4', 'w2', 'scale'): (72, '58c7a0ebd26f10d03462bb5062e9bdc72e0bf2173ef468581b6f39f632be71fa', 8994785376, 8994636960, 8994637032, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('4', 'w2', 'amax'): (4, '27db1b63959d711a07f5a15cc2f51b1b825ba507f40b741ef083bf36499415aa', 691796, 543380, 543384, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('4', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('5', 'w13', 'packed'): (1152, '73f2fe05975b553a6df8da60d32096fc3fc159230990e6c78f29e2abd095e716', 17500858464, 17500710048, 17500711200, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('5', 'w13', 'scale'): (144, '678424adb569a70533fa97e42584d81a52e34eecfefe0e7f8555710b29003c8b', 8953313376, 8953164960, 8953165104, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('5', 'w13', 'amax'): (4, '7e9c73518a93bca0ac4c8aa67ec546633ce7b1aaba994a9d147169f970779b66', 691284, 542868, 542872, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('5', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('5', 'w2', 'packed'): (576, '35640fce2011a367db89cf141c966c13ebcea18c14ab45745fade90fadac0174', 17833961568, 17833813152, 17833813728, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('5', 'w2', 'scale'): (72, 'e372d6a988357aa6d4f936fb99d548ac136266b6c57d8b917676b2571c40a573', 8994951264, 8994802848, 8994802920, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('5', 'w2', 'amax'): (4, '13ad153b3f8e7789b2dc87c9e6effeafb4c1a82971b9b49d80a753168abf1474', 691800, 543384, 543388, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('5', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('6', 'w13', 'packed'): (1152, '283e43b8c614fd704db9a0e711975111332004fe1e98d620e9e6d41b2af5cc14', 17503512672, 17503364256, 17503365408, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('6', 'w13', 'scale'): (144, 'ed90adfe18752841413a1a88320e225a4670e8fc8271113bd1d5d5dd56d2fa63', 8953645152, 8953496736, 8953496880, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('6', 'w13', 'amax'): (4, '55d26cc50f9faec18e517936aba3b9c9ae96f4a3222ce324a28c324c503130bd', 691288, 542872, 542876, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('6', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('6', 'w2', 'packed'): (576, '04104d6dd508e42be30d533fe0017188f8559b78d617638900c1d0c4c1e74188', 17835288672, 17835140256, 17835140832, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('6', 'w2', 'scale'): (72, '3ec7d7aafbb6a866e844350575992e64800a89bd0674d0b18a57a3a51a3deccd', 8995117152, 8994968736, 8994968808, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('6', 'w2', 'amax'): (4, '2421ad100e7a2705629f8cb4bddfcc0a3a1508711757b1c66720c59e560da56f', 691804, 543388, 543392, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('6', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('7', 'w13', 'packed'): (1152, '08b7c2f75400ef35d1e87d320890ca5e283b1fc976b8c1f5324042d16942b601', 17506166880, 17506018464, 17506019616, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('7', 'w13', 'scale'): (144, '58db090ef8c082afcc8f7102d223aff5b1aecbbc7d9394edae405572aa3392da', 8953976928, 8953828512, 8953828656, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('7', 'w13', 'amax'): (4, '0452abd7d2a874764abf35b291e378873bbd0fccca41f466d0dd9c1384c5ee6d', 691292, 542876, 542880, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('7', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('7', 'w2', 'packed'): (576, '5e9f3b4b87fbc0131645a675982d2714e4d1c3d3a8320ea4af6ec2dbdd7d3a63', 17836615776, 17836467360, 17836467936, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('7', 'w2', 'scale'): (72, '4aa588aa1aacaaebe7bc4ae6433b3a0422181648245d3113de9cd25d3629245d', 8995283040, 8995134624, 8995134696, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('7', 'w2', 'amax'): (4, '67bf0098167baa4ed98c5cf8564f39d5f7deb15b1857b473831a11be1bc40e1d', 691808, 543392, 543396, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('7', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('8', 'w13', 'packed'): (1152, '491eca54d79d42248226b0175e4703865bf31cfc78f3222477b12dec37a81921', 17508821088, 17508672672, 17508673824, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('8', 'w13', 'scale'): (144, '043edee38dd82df5cf8f938527ee995ce754a0a7a96413dc1ca2935786d757de', 8954308704, 8954160288, 8954160432, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('8', 'w13', 'amax'): (4, '556936a146479e2daf2b6b9605246b98b9106978c658e0474710b8c646bb5e70', 691296, 542880, 542884, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('8', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('8', 'w2', 'packed'): (576, 'a1e87f59288d72dede127bf8a9eea24283a0e3aee76eee8d7afa7a1bc3649499', 17837942880, 17837794464, 17837795040, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('8', 'w2', 'scale'): (72, '7a065569d9dbe48f55728504802a859edaacd0841ae85db02ff6215c4277dbdf', 8995448928, 8995300512, 8995300584, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('8', 'w2', 'amax'): (4, 'e443b739fd3b8fd3e9275ddb83557ac11569f1845fb1166703923302e6c9c1d7', 691812, 543396, 543400, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('8', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('9', 'w13', 'packed'): (1152, 'e37a71ed6cde76d964bf5b1b8cff0301f822e145156a48e9ed52dbeac5a56c4a', 17511475296, 17511326880, 17511328032, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('9', 'w13', 'scale'): (144, '3080152dfe7bd0dc62d13f183b180db996fa896d41cc6b185413c04566f6e2df', 8954640480, 8954492064, 8954492208, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('9', 'w13', 'amax'): (4, '8f91a91b900efc5bd9f6794f20fa578627994d7d5c54abd0bd45ec6e4b17b381', 691300, 542884, 542888, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('9', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('9', 'w2', 'packed'): (576, 'c4c9523b46fb114274711a8d002e59130d32ec785560ef0a0caf40d2c1fe9a93', 17839269984, 17839121568, 17839122144, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('9', 'w2', 'scale'): (72, '8572432d978e15363355181a7701676defdd726d9afac2dd864cc088a4487838', 8995614816, 8995466400, 8995466472, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('9', 'w2', 'amax'): (4, '8b662a7d1ed70c70482d21c7a0f7ea30eac7cf630db08ef07b8d1fb8ea105774', 691816, 543400, 543404, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('9', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('10', 'w13', 'packed'): (1152, '894207ddc547fe621b2e3ba926c8deae4449e21b0534d0e654ebc4a93eceffcc', 17514129504, 17513981088, 17513982240, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('10', 'w13', 'scale'): (144, '564ab1f298ac21941f3878cb427dc47c96c5faa70a3d444d200285536b7fd6d2', 8954972256, 8954823840, 8954823984, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('10', 'w13', 'amax'): (4, '5c0110888875e666f048a7b808ddf39685e489a608a507431cf0564a33e7a360', 691304, 542888, 542892, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('10', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('10', 'w2', 'packed'): (576, '4b3e5488cc6a7c8b237b7defc619675bde6f8a3cd32e87448275150d2661ce64', 17840597088, 17840448672, 17840449248, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('10', 'w2', 'scale'): (72, '4f707b7d9c7b158950e75b2b2dc9983227cbdf3ddfe96e2a8e9b64ac5593a1f5', 8995780704, 8995632288, 8995632360, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('10', 'w2', 'amax'): (4, '198a226dfd87296b3d45c8550e46e186d61c01425fabca2506f63abc3fefb0dd', 691820, 543404, 543408, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('10', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('11', 'w13', 'packed'): (1152, '970403cba866388c170ea4367039d0bd47467dc90774b516cdd18f1900f7ba23', 17516783712, 17516635296, 17516636448, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('11', 'w13', 'scale'): (144, '2a98ff6b8750a393ae4fb4df736073ac20f4ef9145ab0c7ff88f9431e29038f4', 8955304032, 8955155616, 8955155760, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('11', 'w13', 'amax'): (4, '6d4ee016ff01cdacd12d5a0b733d4743bb89b47fb6c5e014751c9ed119a53ccb', 691308, 542892, 542896, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('11', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('11', 'w2', 'packed'): (576, '17e6f3c970525077ed8a0e719400ceeb173246ae656cdd2a528c9582a2e6caab', 17841924192, 17841775776, 17841776352, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('11', 'w2', 'scale'): (72, '39fd87d5899b66f8bd256b57b246db8c16504111542cba2cb03289ace675d094', 8995946592, 8995798176, 8995798248, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('11', 'w2', 'amax'): (4, '69881db911b4978e914ce8510568b5917ef1a2558fba94e4b61af636323c425d', 691824, 543408, 543412, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('11', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('12', 'w13', 'packed'): (1152, '5e43b991f670cd00f55f874045034750d218171ceaf3a082c1a5de0bad7991fa', 17519437920, 17519289504, 17519290656, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('12', 'w13', 'scale'): (144, '9beb39c41ac7321b706d5dff49cf488b9390217a026e954939cf64bf1ac57ba6', 8955635808, 8955487392, 8955487536, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('12', 'w13', 'amax'): (4, '073d83e3b7fbb7c66aa59e479a09324d2770955b5315837c84642543a9bd42a6', 691312, 542896, 542900, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('12', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('12', 'w2', 'packed'): (576, '37dc26c4036372bacdd313b445ed56bfc63188b164bd7e19179f1d45d1a78d4a', 17843251296, 17843102880, 17843103456, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('12', 'w2', 'scale'): (72, '76ce17805cb2205b0ffaa8a49b6fd2dd42e71624a1bd39d357f49f68142ddc5f', 8996112480, 8995964064, 8995964136, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('12', 'w2', 'amax'): (4, 'd73d9e30ce407bdb584bb8444f9d7d4ec710b5af6dc1c2dc1ade3eaaed7c6b7f', 691828, 543412, 543416, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('12', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('13', 'w13', 'packed'): (1152, 'd89eb611b17f7a6bd5d48e43536ff66b12c9153aed1d0a110f84d6e7c6cd8310', 17522092128, 17521943712, 17521944864, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('13', 'w13', 'scale'): (144, '0b2c83d29ee623d09881f22f027d842b32c8f538ad746d6293febf02c77060dd', 8955967584, 8955819168, 8955819312, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('13', 'w13', 'amax'): (4, '280279c2143ed40195e190080ff12ea7765e3e153f35f700aa8a5a5e5454d652', 691316, 542900, 542904, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('13', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('13', 'w2', 'packed'): (576, '163293aa8914d23ddf7c45299b6ed3294aecbb8d03e78caa451e86de1b0cdec1', 17844578400, 17844429984, 17844430560, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('13', 'w2', 'scale'): (72, '1d60f35f049f9f1ce2dd4a65c265172053e7741a938d5f25a377c08a63f3cba6', 8996278368, 8996129952, 8996130024, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('13', 'w2', 'amax'): (4, '42e33622f8d48ed8eb43bb9efc2a32789eb9f8890b520374ee4de74edfe0427c', 691832, 543416, 543420, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('13', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('14', 'w13', 'packed'): (1152, '310fb07f435ed953d7c489af7a73911a0b88ce1f379a6d5432f301dd34526269', 17524746336, 17524597920, 17524599072, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('14', 'w13', 'scale'): (144, '3203edda5e003f2abf21db40bbd61eb489ab127e73a1140219f90c352ba5ead2', 8956299360, 8956150944, 8956151088, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('14', 'w13', 'amax'): (4, '8a72a606ef5d3a17da3dcdc9782ed7b78cd0724bc872f07bb9060c1eb27be587', 691320, 542904, 542908, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('14', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('14', 'w2', 'packed'): (576, '46c7677ad1ffb1dcfab14cc205d24f3e8e2f9f0910df275286135d19bf68f3cd', 17845905504, 17845757088, 17845757664, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('14', 'w2', 'scale'): (72, '031c9555ace0b4561771afbbb1446dede88957bd3502819b923ce15f3d954e82', 8996444256, 8996295840, 8996295912, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('14', 'w2', 'amax'): (4, 'bb6cde5cafab2b14ef270d2db7c5e538feab2dd90c0351623d2399290f0c7252', 691836, 543420, 543424, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('14', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('15', 'w13', 'packed'): (1152, 'c872be1acbe8d62fe047d5f3ea388ca2632d3d5d2ae751f5d4b38a0f03dc896c', 17527400544, 17527252128, 17527253280, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('15', 'w13', 'scale'): (144, '35382752fad884b5a37ee5e66c7e298efe75bded93816c8f026f2f98f492f4fa', 8956631136, 8956482720, 8956482864, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('15', 'w13', 'amax'): (4, 'c62f8ecddb64afb6944a701d42663d3d47d20d1ef13eb70b3cf883374404cf82', 691324, 542908, 542912, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('15', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('15', 'w2', 'packed'): (576, 'c7d6d4bd343c74ef3757a8d481cb0e5ef2f428dd16aac42c782deba1b53eadc5', 17847232608, 17847084192, 17847084768, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('15', 'w2', 'scale'): (72, '683ca3acaa5ed59aa53e269cff85556f3bbe11d8bfaca44f9ad33789e84658cb', 8996610144, 8996461728, 8996461800, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('15', 'w2', 'amax'): (4, '62f5a24ed5de2e03018c721d0e96d604c1c8f058a091eaebd4d4eccc2f37da97', 691840, 543424, 543428, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('15', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('16', 'w13', 'packed'): (1152, '831d668ac3841e05955df162925f943adfa32b13b10a0730529e018a1f3ee8ff', 17530054752, 17529906336, 17529907488, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('16', 'w13', 'scale'): (144, '6a89e511094ab6535ae792a4001bbdfd023289ab86c668ff4cded0e66cc5a96c', 8956962912, 8956814496, 8956814640, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('16', 'w13', 'amax'): (4, '0031f8746a8dffcb1bf179df746593c6cce4afa6d011cbe19c658128aba3dba0', 691328, 542912, 542916, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('16', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('16', 'w2', 'packed'): (576, 'f1993633acdc9fea9f9e386a5c2ef862f93226a08b54b828d1f76c4810515d73', 17848559712, 17848411296, 17848411872, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('16', 'w2', 'scale'): (72, 'f9e5544fab5469361071f30f79c581c51addd192dd0e1f6ff33b2273a03d8fd8', 8996776032, 8996627616, 8996627688, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('16', 'w2', 'amax'): (4, '53c42f0c0b1c410a005d33efc81e3afcbfe5a5774ea2cc87e67db5fd336c589b', 691844, 543428, 543432, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('16', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('17', 'w13', 'packed'): (1152, '82a8973aeced1a6e9881bf157f506c73504c79bfe5d956982e2ec9fa52ee0aac', 17532708960, 17532560544, 17532561696, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('17', 'w13', 'scale'): (144, '58e46531d498fe54e5d30e24bdd3d9de53b0f7e0e716a5d41bb8663a72b0c7b3', 8957294688, 8957146272, 8957146416, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('17', 'w13', 'amax'): (4, '47c1e16c6f5bf7b20eaa75283f2d0b81c2276fdab6f44a7b8eb589cac57225c8', 691332, 542916, 542920, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('17', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('17', 'w2', 'packed'): (576, '15f38221aae2d58789dff4d5b3e1e670b6c0d7dede968f8526a2149826a98856', 17849886816, 17849738400, 17849738976, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('17', 'w2', 'scale'): (72, '46943ef8040541e4f95c29b825ef9206c32b81e613cb8094f1cc8f125fcbf353', 8996941920, 8996793504, 8996793576, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('17', 'w2', 'amax'): (4, 'a55dc72f8e9dea0eb270999667d88950be839af3c0d620c4521b079fdb8d670f', 691848, 543432, 543436, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('17', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('18', 'w13', 'packed'): (1152, '1de61139fa970e0ea358967791bc64dce11564a1c4fe603136d2f7e73bfe059b', 17535363168, 17535214752, 17535215904, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('18', 'w13', 'scale'): (144, '7799e5cfc8e0c7f2442ab0544fe2c30e7df84d2beab17d8c7ac930e2b507e7af', 8957626464, 8957478048, 8957478192, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('18', 'w13', 'amax'): (4, 'c6f8940db2944218cb615d305bea2d8d6ab6f3230565604c5abb09c3adecc490', 691336, 542920, 542924, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('18', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('18', 'w2', 'packed'): (576, 'd1cd257ed1e5483b25712853feb7eb4991aff39695bd1026cd3ad59fff2c8d25', 17851213920, 17851065504, 17851066080, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('18', 'w2', 'scale'): (72, '79ac3725b5ee3dff0c10a34f54f0fc7c6203427dff67108e30b03ed6b81c33fe', 8997107808, 8996959392, 8996959464, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('18', 'w2', 'amax'): (4, '444e304ffe236a4e9489bfd7a55c1200f31832b4d27af40c31e9757d8fedfb43', 691852, 543436, 543440, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('18', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('19', 'w13', 'packed'): (1152, '8b8f31970eea9b452ef356c6fa0f5842226b187f2e99ea001ac05b3475fed990', 17538017376, 17537868960, 17537870112, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('19', 'w13', 'scale'): (144, 'b376ffece1b014f336be5364b27bb953328ee98db3fabdc0ec3d56f829305f85', 8957958240, 8957809824, 8957809968, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('19', 'w13', 'amax'): (4, '3b78dc3d67f0c9fa4344b0ed98803e186900f438177b97a23269f1b8e24ab90f', 691340, 542924, 542928, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('19', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('19', 'w2', 'packed'): (576, '56cc24494182ace9b9bf2cf4faa064081b729934f9650748f4c505148fc1326f', 17852541024, 17852392608, 17852393184, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('19', 'w2', 'scale'): (72, '1203090175b27cbfaa593e8ce592395b64769b7d80f4e4ce624e1288092dbcc7', 8997273696, 8997125280, 8997125352, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('19', 'w2', 'amax'): (4, '1eb999c687bec77ed298f492ab7fc44497665656e5d4f585f36e176cdb0ee70e', 691856, 543440, 543444, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('19', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('20', 'w13', 'packed'): (1152, 'f18f5936d0909a810dac0c7b1938ec72e847d13bf560f9a89257f9e70e601d9d', 17540671584, 17540523168, 17540524320, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('20', 'w13', 'scale'): (144, '06c8da9d9b5dc9c824d087b305ab06b98b759364a20ee97335342bc2ff031261', 8958290016, 8958141600, 8958141744, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('20', 'w13', 'amax'): (4, 'e9f4bcd947c23f23adf9b3b998bda7572dc7d635c3eaac51e81598705851c170', 691344, 542928, 542932, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('20', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('20', 'w2', 'packed'): (576, '0725436497f9a9d275f3861f19c40468a997bb2bbe0e4a8a383658df39f47951', 17853868128, 17853719712, 17853720288, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('20', 'w2', 'scale'): (72, 'edbfe7cbcb8bfadef955c7d39d15d97330fd410ae056b38ec42817dc519ca126', 8997439584, 8997291168, 8997291240, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('20', 'w2', 'amax'): (4, '19fdca1b7989eee92b2e67e5ab916694441a1235aa293820a781796e8b99868f', 691860, 543444, 543448, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('20', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('21', 'w13', 'packed'): (1152, '122a341358cf50abcbfbb37103a794f571c4322093eb6df11afb8875e8209121', 17543325792, 17543177376, 17543178528, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('21', 'w13', 'scale'): (144, '059832b7b179fabb8c51ac636c719560b8e5ee9bfcd29b84002ea21329bfacfb', 8958621792, 8958473376, 8958473520, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('21', 'w13', 'amax'): (4, 'ac3fc892c3650c5ba935ba1f2434753dc8fecc0700293df62e85cfc88ae30a72', 691348, 542932, 542936, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('21', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('21', 'w2', 'packed'): (576, '537575d4bfcc37286b32dcf46ee76fa715b1af4d6a8c851e6c381cd5dec0aea5', 17855195232, 17855046816, 17855047392, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('21', 'w2', 'scale'): (72, '6979c7d95d80cbebc69491240bcb66699983fc24e2611c944278315af1208370', 8997605472, 8997457056, 8997457128, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('21', 'w2', 'amax'): (4, 'c6b3a22af60604f7c981c90f939dba8d3b2b07b83301b9ef32ab67ec4acedd91', 691864, 543448, 543452, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('21', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('22', 'w13', 'packed'): (1152, 'd76804664c266e64a3d7a003d7e1498c02ae3483bbaa93d89e1d9d59cf4d7651', 17545980000, 17545831584, 17545832736, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('22', 'w13', 'scale'): (144, '1aa132fd72ae064a5491532a4cf7e51f5d330e85c89d3e9c96438c345f13cdbb', 8958953568, 8958805152, 8958805296, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('22', 'w13', 'amax'): (4, '92b47e53fe64930f1c4404a924c7551b02f6c89f81ecbef28bbb1f3f55379a32', 691352, 542936, 542940, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('22', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('22', 'w2', 'packed'): (576, '285b571f79d5a1305081a8c1b7f7f2f6ead6d18660c3d0bec9482c5be82e7aa1', 17856522336, 17856373920, 17856374496, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('22', 'w2', 'scale'): (72, 'eb860ac2305e0af41bc3a8cd34095c70e2117538df41f7f6e395285a49286a51', 8997771360, 8997622944, 8997623016, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('22', 'w2', 'amax'): (4, 'b2d71ab9e385f67e16c658540668cccc5b00c94f7cd747d3c8f94a537281c366', 691868, 543452, 543456, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('22', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('23', 'w13', 'packed'): (1152, '4a8598cc31e35f8b8e3d88aba4179af45ee1907fe8dd705255fffd8e7fe4e408', 17548634208, 17548485792, 17548486944, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('23', 'w13', 'scale'): (144, '7e8104459dd21cc546085d3956b9daf262496997e17e14acd2bd7caa1955126c', 8959285344, 8959136928, 8959137072, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('23', 'w13', 'amax'): (4, '0668cc43c59002150fefab97ca6b1dd47d1d34ef9540e13b60eea921854fb4f2', 691356, 542940, 542944, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('23', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('23', 'w2', 'packed'): (576, '15d3cfdca2fc37d9ca5c6b726f85fe3751fd1aeba6d6c8c250e99f745b66a95e', 17857849440, 17857701024, 17857701600, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('23', 'w2', 'scale'): (72, 'f4ca029e4295a6cfc95b53707255d311f924083f733034ee05cdca6cf17feedf', 8997937248, 8997788832, 8997788904, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('23', 'w2', 'amax'): (4, '534b5585d608c458755759cf2f1a7fde58b2a30d3ac76eb5951dbe959486f72e', 691872, 543456, 543460, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('23', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('24', 'w13', 'packed'): (1152, '4e89302fc193e1dafa70201326cef793b6692dd14c052a8bfe6cfe4a16bb4ac9', 17551288416, 17551140000, 17551141152, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('24', 'w13', 'scale'): (144, '4e76ba5f89638eaf224f36c16ec5f7a5028a7475ea88a87eca529102b0418277', 8959617120, 8959468704, 8959468848, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('24', 'w13', 'amax'): (4, '93cdb0f5b405785c9a5107db47cf38f913e553fe97a0acea42465cd412f4b5e5', 691360, 542944, 542948, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('24', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('24', 'w2', 'packed'): (576, '16b2a1efcd5195c478c87463771af49a99b2bd707dce286ae1d682160944e069', 17859176544, 17859028128, 17859028704, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('24', 'w2', 'scale'): (72, '54fa27ecca493df58c67276ed7184b7d3937f27b7f5c7a9484090875fa7fc2f6', 8998103136, 8997954720, 8997954792, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('24', 'w2', 'amax'): (4, '0be7fb73508fce8f52a848aa7400aec8caa67c59e2035abe5876c96d46490a7e', 691876, 543460, 543464, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('24', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('25', 'w13', 'packed'): (1152, '50c7d032e006925ec9e2f6a7c22314871f43ba2612437eb65daa25d590c01b72', 17553942624, 17553794208, 17553795360, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('25', 'w13', 'scale'): (144, '30dec4e24f2deb8633055c1d9350512173ff7527ca77e7d31c5dbcee5c352b4e', 8959948896, 8959800480, 8959800624, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('25', 'w13', 'amax'): (4, '577dd9f920ed30be8176631c9cb27d4a4dc9284dbc797cd9110ac6b7fc14df60', 691364, 542948, 542952, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('25', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('25', 'w2', 'packed'): (576, '0ff1cc1fbe011ff421d41832edef5e745d8dd7fe454cbc2feaab20c30dbd2607', 17860503648, 17860355232, 17860355808, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('25', 'w2', 'scale'): (72, '8fd5378de9e417b069f460ac281b96152a84ea60e62358aa52225fcef6b6ed59', 8998269024, 8998120608, 8998120680, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('25', 'w2', 'amax'): (4, '5abd64a466210f2be76576b7da65823ac3ebafd3cab9d617b4a21f9abc6602da', 691880, 543464, 543468, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('25', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('26', 'w13', 'packed'): (1152, '9d5953db88fea8120474c7a07c68db0cb17bd01eaf02a4eb907f4ab0b2bc468b', 17556596832, 17556448416, 17556449568, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('26', 'w13', 'scale'): (144, 'fe58300417d93ac1f6949d2c09f5a0a76c67eb691bf53e4dc81bd49b518948e2', 8960280672, 8960132256, 8960132400, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('26', 'w13', 'amax'): (4, '723cbce67d0cc48c6a59f917d112d417b3955654608cc3bda555c737b6f851f8', 691368, 542952, 542956, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('26', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('26', 'w2', 'packed'): (576, '3c4cab95e0c7ef4398264301ac17c567688aa526760a884356e1a276ecda2a48', 17861830752, 17861682336, 17861682912, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('26', 'w2', 'scale'): (72, '2d7f5facce969a19c412dc557bb82bd655ec74f9a52703add51fed21103ef33d', 8998434912, 8998286496, 8998286568, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('26', 'w2', 'amax'): (4, 'c815af4f1a2cfb6b0383e9f1ec2ec8c79bb450b31bc8165ec83790ea9eb79427', 691884, 543468, 543472, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('26', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('27', 'w13', 'packed'): (1152, '58cad6e6098b4b9ed097da5c33c48a3ea4a8700a4407b9b86adb30c1420e4f94', 17559251040, 17559102624, 17559103776, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('27', 'w13', 'scale'): (144, '82b6adafb5b8107ff66345e42b233b0b97eb49838f93d37577d80718665a56c1', 8960612448, 8960464032, 8960464176, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('27', 'w13', 'amax'): (4, 'f700be490dc0043dc473d59835af04b05eb88c9457877ac764b64a78283dc6bf', 691372, 542956, 542960, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('27', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('27', 'w2', 'packed'): (576, '28fc75a7dcf76adc2fcde5d4a7df22384c62014e310ecc4fc86a27fb4230dca1', 17863157856, 17863009440, 17863010016, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('27', 'w2', 'scale'): (72, '43265289d7f50c84c2ecbc60d450010eb2b989c08a404e84821f62ed9d039077', 8998600800, 8998452384, 8998452456, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('27', 'w2', 'amax'): (4, '07fc21150abf08b6a9770cad2c9d880438d6634ddfffe434965ef5d072e74210', 691888, 543472, 543476, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('27', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('28', 'w13', 'packed'): (1152, 'd8aa6c336400f53113feacfc01c772177e735d3b694594a9732be7e687c89af5', 17561905248, 17561756832, 17561757984, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('28', 'w13', 'scale'): (144, 'c04fab4e13c362a6db4e6b2eea186477407d9aa7e7c8283fc4c5411f4fb130c0', 8960944224, 8960795808, 8960795952, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('28', 'w13', 'amax'): (4, '22f6c54213e96a9bd83570a480d6090e0326c24efcf329d8db2e6c77746f00ea', 691376, 542960, 542964, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('28', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('28', 'w2', 'packed'): (576, '036bbc3723499c17702e1c57b0b8e295ca42194ed1c317df18aa51d99c8b7ca4', 17864484960, 17864336544, 17864337120, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('28', 'w2', 'scale'): (72, '26618e3c81c371c2708e989f5795bc4fa757d62b640945b3676a1850d358a6a8', 8998766688, 8998618272, 8998618344, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('28', 'w2', 'amax'): (4, 'f3106de0e84908cc6c4be0599776258b2fff9878d7f1e5a061d9d075b31398a9', 691892, 543476, 543480, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('28', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('29', 'w13', 'packed'): (1152, '909cd0b791ac8d83f8d573304eedf93d1ece53f9e5c07670588340f54d036cb6', 17564559456, 17564411040, 17564412192, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('29', 'w13', 'scale'): (144, 'c5de5cd90c28f5fb9f92c88af9f149d9da655b6d1ff959bbf3ec75c4ef35e05c', 8961276000, 8961127584, 8961127728, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('29', 'w13', 'amax'): (4, '8390c0bfa31d75a2755cbf2c74ee3fd5910872c416874899f9b32d8baee0b3c1', 691380, 542964, 542968, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('29', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('29', 'w2', 'packed'): (576, 'bea4db3147e3d7deb6a31bbb819c337d3689423753fb522ac8d00ebaf9bbc772', 17865812064, 17865663648, 17865664224, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('29', 'w2', 'scale'): (72, 'f9562211beed1d2721508e57b05e625798c1fbdddd9ea52e8ba2786e1d34fc91', 8998932576, 8998784160, 8998784232, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('29', 'w2', 'amax'): (4, '1bc31499e1aea4ed14831156e0fe28fbfee056bc17132682a4b7b4318b6fd9a4', 691896, 543480, 543484, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('29', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('30', 'w13', 'packed'): (1152, '7ecda695209679804ea8e9f5645149cd5edb89eb03419b7469cef4ffd133c53b', 17567213664, 17567065248, 17567066400, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('30', 'w13', 'scale'): (144, 'b58d8784dc5b931d8e4a77e154c4140fd511d74830a9e2f2d1ab29f938dfa757', 8961607776, 8961459360, 8961459504, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('30', 'w13', 'amax'): (4, '8e54b8f0500712f36f6aea4a5b28de5fe034610308de4cec28b14ae3de7acf8e', 691384, 542968, 542972, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('30', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('30', 'w2', 'packed'): (576, 'e579c7d3f6385241882455b4371a972e6776add7e79867f36aa6ae741bdf3092', 17867139168, 17866990752, 17866991328, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('30', 'w2', 'scale'): (72, '22368daa35694299ee424a9ff15e96be022c089f3f69be2bf879045ad3a66103', 8999098464, 8998950048, 8998950120, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('30', 'w2', 'amax'): (4, '1ff0e8a631bb3cf3e8a363c6e0ff95abd9b47c78cb23663de2bdb47e28d4ec39', 691900, 543484, 543488, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('30', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('31', 'w13', 'packed'): (1152, 'c6cfc2f5f8a6fce33c0dd9fc474a8e8810073ccd7f6245da153c1c24239f380c', 17569867872, 17569719456, 17569720608, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('31', 'w13', 'scale'): (144, '6f2bcfd0a58aa8c5b81942753ef8b57459a419c3a0c40d2825c337e32ef7d4ab', 8961939552, 8961791136, 8961791280, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('31', 'w13', 'amax'): (4, '5128564f6c01ac221186c15773b6e15f46f20513340a9d1c83173c32ead2cf9b', 691388, 542972, 542976, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('31', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('31', 'w2', 'packed'): (576, 'a396b320bfbd830a8968376aa26fcff3870b63e4a1efce8dc3a161866e453009', 17868466272, 17868317856, 17868318432, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('31', 'w2', 'scale'): (72, '45eed2e846ee759a2903e75367af7b36a88d8f1e223a55246c34c91fde58c058', 8999264352, 8999115936, 8999116008, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('31', 'w2', 'amax'): (4, 'a8eb145b57f62231f5a0b6cc08ed42ff6d256eb4489d4ea5fa1a564050eeff25', 691904, 543488, 543492, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('31', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('32', 'w13', 'packed'): (1152, '542a605b65c3f447c52a67e1544a136df7def2d90be69c332897c302332796a9', 17572522080, 17572373664, 17572374816, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('32', 'w13', 'scale'): (144, '45001cef6e9b35459b442d94d0432d020d82561176d77a89ffbbd775d0185635', 8962271328, 8962122912, 8962123056, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('32', 'w13', 'amax'): (4, 'd276570d0ab0076ae50540bddde8deae3f1e0ef5bc3fa3267123c111f67ebaab', 691392, 542976, 542980, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('32', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('32', 'w2', 'packed'): (576, 'a11c80a9674b115ef39df8c341ceea07bad76778b2553174ec77c3362e086ed6', 17869793376, 17869644960, 17869645536, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('32', 'w2', 'scale'): (72, '541202f8ff23d419ffbb3b22c82bfc1874b9b3a996cb1d7229e977f54b853051', 8999430240, 8999281824, 8999281896, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('32', 'w2', 'amax'): (4, 'a9dac5cee52bae6057b0db87b5da7a7fa4e74c2aebbf520200a51177fede81d1', 691908, 543492, 543496, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('32', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('33', 'w13', 'packed'): (1152, '05278e979f3ad262ced11317fe550f673c9af5f22272f8533b6eec57c7640580', 17575176288, 17575027872, 17575029024, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('33', 'w13', 'scale'): (144, 'f474b180edf17afc61c4b020ccab9f936e0989e7f346e521fbd9a14fade50e89', 8962603104, 8962454688, 8962454832, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('33', 'w13', 'amax'): (4, '979a621274692d26376227f67f95a7df49e9a8f8bcb049171ef41e4641bb0a6a', 691396, 542980, 542984, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('33', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('33', 'w2', 'packed'): (576, 'af7504e2d00f99159a914dcca997f0bf49b9292a3a13a83676a1592391fe950c', 17871120480, 17870972064, 17870972640, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('33', 'w2', 'scale'): (72, '2a6b744e9dd5065ac13f5a789a2a911fbd3a48285125b74c45bd5e7bc3f6e649', 8999596128, 8999447712, 8999447784, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('33', 'w2', 'amax'): (4, 'a6d54e80a851c9a00098e254cb1c452fee6d1c0b2bdef7d46d9564269a780efc', 691912, 543496, 543500, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('33', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('34', 'w13', 'packed'): (1152, '2b500b92384b4a4594bd3608b55861663a1812736dfb01237785ebb711c14a82', 17577830496, 17577682080, 17577683232, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('34', 'w13', 'scale'): (144, 'c6b44b3223d26728946ac16b396e2f513e19bf37ff971895ccaad5f149f31dfc', 8962934880, 8962786464, 8962786608, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('34', 'w13', 'amax'): (4, 'ce4b53ecf3ab78e9f946569d62e8e9f6c56d5a93384d36a2bb45015d2bc84b9d', 691400, 542984, 542988, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('34', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('34', 'w2', 'packed'): (576, 'af417b19391bfb022fd1c497dcd7bb84b76b91f189d3167e3b81ca712f16ea80', 17872447584, 17872299168, 17872299744, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('34', 'w2', 'scale'): (72, 'd5b7ba4d83a1328a82bdbfdd5f95211491149762c1aac5be3d2853d16e49ed44', 8999762016, 8999613600, 8999613672, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('34', 'w2', 'amax'): (4, 'e2dc51ad4964b14d3bd4f28d5e2fd8e8ff37ebb609be3597d6ad4961d0a5af25', 691916, 543500, 543504, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('34', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('35', 'w13', 'packed'): (1152, '6eed914bb5e4e96f243ec00fc1966d176ac4694c289529ac423cd6ab7c33b2fa', 17580484704, 17580336288, 17580337440, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('35', 'w13', 'scale'): (144, 'e4abb65da755aa0467ccad729a2982bdacc31a3064cd8e5a9f0685fa6066c2f2', 8963266656, 8963118240, 8963118384, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('35', 'w13', 'amax'): (4, '690b3cefc3585eb8e7e6ac321dbb28c6dc79dca9af1c53a76bf1e9854100461f', 691404, 542988, 542992, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('35', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('35', 'w2', 'packed'): (576, '556dbaac7912471d3d8f3bf650f035ab07ba973994bbba735d05cfd0dac2d130', 17873774688, 17873626272, 17873626848, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('35', 'w2', 'scale'): (72, 'b9c0a306b1d10b928ffa9db368a153df130e892369793e4dfb776fe4df41b50f', 8999927904, 8999779488, 8999779560, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('35', 'w2', 'amax'): (4, '162e52c8afbe9d90131aaba4695776b63f7fe59e5bd614212e0167f7a30eeb9c', 691920, 543504, 543508, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('35', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('36', 'w13', 'packed'): (1152, 'b20993e90866d1f6353668bc8532968bd11bce0ac193a39365cd154929d55245', 17583138912, 17582990496, 17582991648, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('36', 'w13', 'scale'): (144, '46962517924ad0bdd636b0f38ee3dbc9cb71995ebf80ccb950f7fa3e931a880b', 8963598432, 8963450016, 8963450160, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('36', 'w13', 'amax'): (4, 'a19cb59c76f608a81fdb3136052472274e48e1ae2ca2fd541d09aa60666fcf09', 691408, 542992, 542996, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('36', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('36', 'w2', 'packed'): (576, '33c4ac85a523597f65cb840a4f7173e57e013edc093a9a5fd4180a142302c431', 17875101792, 17874953376, 17874953952, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('36', 'w2', 'scale'): (72, '3db65f4d561b1694230a1df910662dff86937456278e6856dc17a0461edb31e7', 9000093792, 8999945376, 8999945448, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('36', 'w2', 'amax'): (4, '82edae07782b60364b1ce182e419528d5f9db504014fa1e07832b63ac14e65e7', 691924, 543508, 543512, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('36', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('37', 'w13', 'packed'): (1152, '69dd8b2353d0bac7a34f932ef1385d5ef392e9e24f8ddbe5f55ade546aca8152', 17585793120, 17585644704, 17585645856, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('37', 'w13', 'scale'): (144, '914e81f6d61013d0ea33fa93fa63d6f94908b262f337c0d780a059466807ebbf', 8963930208, 8963781792, 8963781936, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('37', 'w13', 'amax'): (4, 'c3fa0058f980bbe46bffcbfbe3a2aa5e0c4aa3073aac25d8140aa24ef119ce27', 691412, 542996, 543000, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('37', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('37', 'w2', 'packed'): (576, '8136a305a091f0a9421140c2872c8fd8c70e0d591f37a4eb8c372c7467034769', 17876428896, 17876280480, 17876281056, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('37', 'w2', 'scale'): (72, '3dd245501564220cf8c9396d067c1af94149d53c2a1593695506a2f5f4fb57c7', 9000259680, 9000111264, 9000111336, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('37', 'w2', 'amax'): (4, 'e34d8866c7720b26990d7f958bb485b49bba300a2979474ad7ff5999c2cc4405', 691928, 543512, 543516, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('37', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('38', 'w13', 'packed'): (1152, '94e24aef986c2d99875ec693344356bbac91f37e6b39643ee799881847d87205', 17588447328, 17588298912, 17588300064, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('38', 'w13', 'scale'): (144, '5cab7c02c7ee6f6a9aa5a8e5cfaa624b39b6e779917104ee768d82aeb5900c83', 8964261984, 8964113568, 8964113712, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('38', 'w13', 'amax'): (4, '522395124417326330a165d9b293629fb65640e3830c15bc48b54487233cb393', 691416, 543000, 543004, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('38', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('38', 'w2', 'packed'): (576, '8458cf55f6d463ac95c94d347c0f0b90c066806aabfffae85b396f8a9c05f182', 17877756000, 17877607584, 17877608160, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('38', 'w2', 'scale'): (72, 'd1d7205d5b90ce4324f2d6af005c227453c1240fabff0e9fead170beea0adcfb', 9000425568, 9000277152, 9000277224, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('38', 'w2', 'amax'): (4, 'd8898b3b8172e7adb248ecb3b349684ff92f95239951963ce457159939b5ddfb', 691932, 543516, 543520, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('38', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('39', 'w13', 'packed'): (1152, '6838a7205be51ba64b24b63108450d6eb2f5daa4c0e1380409378673c9f21d82', 17591101536, 17590953120, 17590954272, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('39', 'w13', 'scale'): (144, '1ab5cc4e6b8c30db183307131e9886ed5cad49111a0ac744d99f62f3dd66d37c', 8964593760, 8964445344, 8964445488, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('39', 'w13', 'amax'): (4, '05461957341967a2da32ed37db67310b7e1379f83c7c5a015efc2351c0f33ffc', 691420, 543004, 543008, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('39', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('39', 'w2', 'packed'): (576, 'dd19b6914015f7c2ba5e4ae7d1885cdfb6d3d5631b7fd743b25d6cfb5f968017', 17879083104, 17878934688, 17878935264, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('39', 'w2', 'scale'): (72, '34fd044a59434f27138e3c638b2d384bed221b977d42a83177cee8a68074503d', 9000591456, 9000443040, 9000443112, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('39', 'w2', 'amax'): (4, '2d4f390bd945f07985d4a427b7c57844372909cadc749995402ae170ee313bd6', 691936, 543520, 543524, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('39', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('40', 'w13', 'packed'): (1152, '3daba04e5669759abe72754a1fe03d73a48296f3261f761e5596958af3b5b38b', 17593755744, 17593607328, 17593608480, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('40', 'w13', 'scale'): (144, 'cbe87ae827b7b3b12cab4c8943aa388bda95c24722cc20a07ebd073d62857c42', 8964925536, 8964777120, 8964777264, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('40', 'w13', 'amax'): (4, '73bbfbce0489be73f9baf8ab3fc9708eee58f285530e2d41fe196336814a7430', 691424, 543008, 543012, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('40', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('40', 'w2', 'packed'): (576, 'f33d73357f0c324d2f10897005cdd247118e73b1905058d5fb77d6662d0b0efd', 17880410208, 17880261792, 17880262368, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('40', 'w2', 'scale'): (72, '0f03142ec11f3a52590e52a17f843e225b498aecee189299a53e70d5b739346e', 9000757344, 9000608928, 9000609000, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('40', 'w2', 'amax'): (4, '21967e2facd25ffbe8aaa0ad7a1743224bf72d8ca230c54459812daa6da643c4', 691940, 543524, 543528, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('40', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('41', 'w13', 'packed'): (1152, '0ea071c48257951f30951ae9bbc825c96d57ed92ed3f1b385ddfa72377299552', 17596409952, 17596261536, 17596262688, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('41', 'w13', 'scale'): (144, 'c31f7d431b319841e48ad82807efd2d02cd09b0f84369ee75f86b479f5807314', 8965257312, 8965108896, 8965109040, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('41', 'w13', 'amax'): (4, '3405c25b44ac47af9055446ad840757d3b2e375ff7c4e92aa92a4d3c0f1354d2', 691428, 543012, 543016, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('41', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('41', 'w2', 'packed'): (576, 'fc00bc3f4a6f029d2391b3bad11da1215e8fd32e586c0725d572a99a9e4fc0b2', 17881737312, 17881588896, 17881589472, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('41', 'w2', 'scale'): (72, 'd70f595e0ba543bf82d31c18ae5d5d2c7b180af3746e56a55dc49149e295cfe4', 9000923232, 9000774816, 9000774888, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('41', 'w2', 'amax'): (4, '4ab65d6181e5fbadc33854668bf28fd2d78c3bb0dfab626abb7cb3bc58fd5857', 691944, 543528, 543532, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('41', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('42', 'w13', 'packed'): (1152, '5dc1663d42aa2f22061cbb6f2715bc9ab315213b3191a5d5b2f0d473f51d093d', 17599064160, 17598915744, 17598916896, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('42', 'w13', 'scale'): (144, 'dbbdbc23772a64f90e17e0b56991b4b35ed3b0027c2160e88a3ee4503495ee11', 8965589088, 8965440672, 8965440816, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('42', 'w13', 'amax'): (4, 'd99db9c6034328180fac6f7c5befb2f9fc467aa9c7c1db897db3d2fb3c78ff69', 691432, 543016, 543020, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('42', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('42', 'w2', 'packed'): (576, '0dfdb1758d865c47b81671a1de1a1beca954a9a42c12484fa3f79a16fd5f2ff0', 17883064416, 17882916000, 17882916576, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('42', 'w2', 'scale'): (72, '9724d85268a1a4da48ac1a46c08a53ac2962cb08f7ef4869f026c4ca43980e74', 9001089120, 9000940704, 9000940776, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('42', 'w2', 'amax'): (4, 'a7acf09a730a21d503bef1b73cdaa51bbfc9df35d7a679eb280e8f8aa58ddfa9', 691948, 543532, 543536, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('42', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('43', 'w13', 'packed'): (1152, '82dfa80f1e01502122b313f95d895844005dd302474dd657e82d8525730cfe70', 17601718368, 17601569952, 17601571104, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('43', 'w13', 'scale'): (144, 'd269e4e34d9f21e2477a80440697f41a4f39d52357659d8b87aea287a5cc2e15', 8965920864, 8965772448, 8965772592, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('43', 'w13', 'amax'): (4, '89041ebe8a8999de8292b36f7001c860fc9683eeb82a655225143c24ff3e0619', 691436, 543020, 543024, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('43', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('43', 'w2', 'packed'): (576, 'a5c8f9be5952a36b04726c80001b3c0917b619081c5170c3394b5f4f73811025', 17884391520, 17884243104, 17884243680, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('43', 'w2', 'scale'): (72, '664b42d916d4f0149f688fd4fa4aafc1327f7da1b9c3ad9e2c83fa2c11e19b2e', 9001255008, 9001106592, 9001106664, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('43', 'w2', 'amax'): (4, 'c5624670da289a50695b26f8c2aea1b34c4f7056ec5fa69bdb08d711ff9630ab', 691952, 543536, 543540, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('43', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('44', 'w13', 'packed'): (1152, '136e17ef9a6f4a8cbd746a36b8ed5f97485714f0873c66a9161b8209844a850e', 17604372576, 17604224160, 17604225312, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('44', 'w13', 'scale'): (144, '421a6545fd309ac502d3b6bcf7f73dfe7bf0949952f5da4630801516b0390f60', 8966252640, 8966104224, 8966104368, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('44', 'w13', 'amax'): (4, 'fd13523f7be5addc331d513079122f0c891019b561da61ceaaa9b70504e74a79', 691440, 543024, 543028, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('44', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('44', 'w2', 'packed'): (576, 'e47f6d824bd2b29f16b98a0ca2e6637af1feecf7e5af4b46c8cfbe5e68986f44', 17885718624, 17885570208, 17885570784, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('44', 'w2', 'scale'): (72, 'ffd74f7e3b662313676bca84d0d2a5d559caa0e54c35467315496264411ef7d0', 9001420896, 9001272480, 9001272552, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('44', 'w2', 'amax'): (4, '314a18473d6c6a0a2c23fc783112372bc4ed6f9a5797e0ad88233fd7add7166d', 691956, 543540, 543544, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('44', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('45', 'w13', 'packed'): (1152, '72c54515421145b20a303a5de3de4874c8b87d15014fd63b61649062d5e18a08', 17607026784, 17606878368, 17606879520, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('45', 'w13', 'scale'): (144, '5e44dcb70ac601055b43e3f6cf48039e5e7a8dd693ff1044abab80c2f00510c4', 8966584416, 8966436000, 8966436144, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('45', 'w13', 'amax'): (4, 'c332ee610deaaac963f9e1e9c6f6d082ff5424dbdfd39ef9ecd2c2f9f10d4a4f', 691444, 543028, 543032, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('45', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('45', 'w2', 'packed'): (576, '89d14325eb27a05c394d697d3cad8432c458ecb79ea714c18ca552c2e7dc5f70', 17887045728, 17886897312, 17886897888, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('45', 'w2', 'scale'): (72, 'cb4ff022e6009a3f76725b48db9ccbfd42148148fb781e38698fd375f0074ac3', 9001586784, 9001438368, 9001438440, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('45', 'w2', 'amax'): (4, '76005ec94f84e1cc5ba5d83910c74edc67489bb9e7cc2cb9ffc693f108535859', 691960, 543544, 543548, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('45', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('46', 'w13', 'packed'): (1152, '98999785971b8942fb0f89f552230ad894dc78e89327d5e6d80aa66a1d1fe985', 17609680992, 17609532576, 17609533728, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('46', 'w13', 'scale'): (144, '275f0ca0965e21671a5667fbdc08ddef08be007ce76d100ec588ecc150d2cf88', 8966916192, 8966767776, 8966767920, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('46', 'w13', 'amax'): (4, '3994f5a9b6463cc4fc467f2772363e3bef5ebf28c074fc8831edf5b19a50cb64', 691448, 543032, 543036, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('46', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('46', 'w2', 'packed'): (576, 'd2abccfabaf7b2c1e19f1c6ac6eb6ee29ef721c4889578a4c23641464e7e0cd9', 17888372832, 17888224416, 17888224992, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('46', 'w2', 'scale'): (72, 'f82edaceef2bd298130373fa14acfda7278de60f4f53edb988cfed2572dd2db2', 9001752672, 9001604256, 9001604328, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('46', 'w2', 'amax'): (4, 'f7ccd63d1eb9a6d3c062d1175528712b663ce854f806d50990d5acbc9acaa4d4', 691964, 543548, 543552, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('46', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('47', 'w13', 'packed'): (1152, '60de62cec93f85710cbef593f21fbc8258b9d13fc5c1a9eb39567d483d95e5db', 17612335200, 17612186784, 17612187936, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('47', 'w13', 'scale'): (144, 'fe035604734213de3098dc4b6dffe4233b9c7a4489da319a89e2d322a3520f8b', 8967247968, 8967099552, 8967099696, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('47', 'w13', 'amax'): (4, '47d7518d08f66b8dd2fd1844e51d144ed2230fb70fecb26bab96d141e84b5f4f', 691452, 543036, 543040, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('47', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('47', 'w2', 'packed'): (576, 'b6f280d25affe168d05aa95c9764f7e7f283bf683691f4e6d5746024a5ea65c9', 17889699936, 17889551520, 17889552096, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('47', 'w2', 'scale'): (72, '5f41bee17a1717b1f58623c1057c4621dbb2d4caaeb331c548b21080c64a1a47', 9001918560, 9001770144, 9001770216, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('47', 'w2', 'amax'): (4, '2782c239124d91dc4dd1c7c4b86d3ad6ea7f5cb8c00e43cbe79e1db8db79bafe', 691968, 543552, 543556, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('47', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('48', 'w13', 'packed'): (1152, '5ae7656bfc9ed48e7176a0859e1b05fce68c1b3d2f80ba790c6660bb641c19c4', 17614989408, 17614840992, 17614842144, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('48', 'w13', 'scale'): (144, 'd95647984c98b747d1afd5295bd0a843f012a990cf98d5320b6413716674f7a4', 8967579744, 8967431328, 8967431472, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('48', 'w13', 'amax'): (4, '474f75d56a58902ea8559e6e466444d0a4808ef5e175ab98b12fe168b8625adc', 691456, 543040, 543044, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('48', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('48', 'w2', 'packed'): (576, 'ed2f32123c3e21afd94ac540c319c33f2fae7ca808fc1e36153a5bf6fc229752', 17891027040, 17890878624, 17890879200, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('48', 'w2', 'scale'): (72, '24671c5e83cc8cea2fe6059c7300fc39e91adb841a10747bb9f73d1804c7aeda', 9002084448, 9001936032, 9001936104, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('48', 'w2', 'amax'): (4, '5af5423bb86182b9c5ba65bca8cfd103e92d976dd6de331bf25762a4f865011a', 691972, 543556, 543560, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('48', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('49', 'w13', 'packed'): (1152, 'f38631724475c0035e30948db9be3e8d1bc1599855ff8c906b0dc89cbba62321', 17617643616, 17617495200, 17617496352, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('49', 'w13', 'scale'): (144, '960e8e404f82bd8fce648ddd21dca6edfde1a565f83a08ac08a21aed6bd92838', 8967911520, 8967763104, 8967763248, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('49', 'w13', 'amax'): (4, '0cb71684d8266593eb083b1a5df8f6b9c6df38ce335b655b15ea7e6bb4262bc4', 691460, 543044, 543048, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('49', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('49', 'w2', 'packed'): (576, '4fe651944ab50a54fda8b245916b5567adea9c3af0e37c7f55e239e3b5eedf41', 17892354144, 17892205728, 17892206304, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('49', 'w2', 'scale'): (72, 'bed6c99e3e1f8473af805590e50a355123cfbc5b05f91dc1d05b2b9611d6af8a', 9002250336, 9002101920, 9002101992, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('49', 'w2', 'amax'): (4, '9cf953ba01029c711add160903168264d7250a468b8e10b7b1be849035a25557', 691976, 543560, 543564, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('49', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('50', 'w13', 'packed'): (1152, 'd07eb86136c8f03a3fa5276d6f4d000a0430ce9a010c35f26608b8b0a0dc1140', 17620297824, 17620149408, 17620150560, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('50', 'w13', 'scale'): (144, '8c4cf07f458d7236e68a331b17a8a401fc7855bc74931f9938ebd7302e680543', 8968243296, 8968094880, 8968095024, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('50', 'w13', 'amax'): (4, 'a478e6f52112aee5dc280f7f8f9a68853084c5911ea0e6e64244b31a3e287d00', 691464, 543048, 543052, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('50', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('50', 'w2', 'packed'): (576, 'e4c032eb7d43a743a10a29561205063680c230ecba172b543d91c93b997c1de2', 17893681248, 17893532832, 17893533408, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('50', 'w2', 'scale'): (72, '76cab5591361204c1bff20e8e9cb36631da3a9e64103a2f5624c1229390dbeef', 9002416224, 9002267808, 9002267880, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('50', 'w2', 'amax'): (4, '0f72e69adc4305a10e9b945b00c031187bf90de9f8182dfcb10f93950b0ae7cc', 691980, 543564, 543568, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('50', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('51', 'w13', 'packed'): (1152, '6a17d3eaf501a8e6e6913c2f00e4385900432b3c5ca1e6a30ebe0b17ba8468d5', 17622952032, 17622803616, 17622804768, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('51', 'w13', 'scale'): (144, 'e0758dda6eec1a20d19658c347274d29e892beb32138ca683b2319067752c826', 8968575072, 8968426656, 8968426800, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('51', 'w13', 'amax'): (4, 'ca142035b04bbbcc863feb56ea94b11a03811d290f00534f793357310c5e1b1d', 691468, 543052, 543056, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('51', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('51', 'w2', 'packed'): (576, '2498ddd8e19bb38bd7a7de34986ea0c1ee644dc5f28656f4c0fe25be216ed7d2', 17895008352, 17894859936, 17894860512, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('51', 'w2', 'scale'): (72, 'fb347e286ddbc5dd96bd4f5a97eaa342d8c2116fa22dcd8d4081d14fa875b52a', 9002582112, 9002433696, 9002433768, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('51', 'w2', 'amax'): (4, '5fe3f2cdadf0820aa35c6d989ccdd69929b5edba255d22240b313450fde78e71', 691984, 543568, 543572, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('51', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('52', 'w13', 'packed'): (1152, '16b180433743e029586fa6ff7fb2ab2bcc407face8803fec64d6687a74e1bcfc', 17625606240, 17625457824, 17625458976, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('52', 'w13', 'scale'): (144, 'b28bdcd55080f4852b49e85f3aae287f30f92ac7df334c931fb84cff408247cf', 8968906848, 8968758432, 8968758576, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('52', 'w13', 'amax'): (4, '2290ab3f11ca91bb13046bfb804c8e0aa57736064bb909e984ba050e84eca428', 691472, 543056, 543060, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('52', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('52', 'w2', 'packed'): (576, '9366de6704131d6b68609a59d34af1c4f5b54e9169c38ed2e5e19cdc00db9ffe', 17896335456, 17896187040, 17896187616, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('52', 'w2', 'scale'): (72, 'b2ff4af2c1b0889013ae2e5a35b3235b8bf36c8e01fb042215d9226dbabf15cb', 9002748000, 9002599584, 9002599656, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('52', 'w2', 'amax'): (4, '157090f97a23395454bb39322184e516140dbdf1b444434585bcc4a46480c9f9', 691988, 543572, 543576, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('52', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('53', 'w13', 'packed'): (1152, '55f9bc552cadfa06c7f072b493c0814d3b2c894071329d9afa12258dfceae2ad', 17628260448, 17628112032, 17628113184, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('53', 'w13', 'scale'): (144, 'c04f46775367cb8b8f73538c728b911978aff01118c130d46127c3559678b488', 8969238624, 8969090208, 8969090352, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('53', 'w13', 'amax'): (4, '453bc29a8ff447724fcba4d184a2743e2a3e83fc6f9f4e91a199a4627a5d5807', 691476, 543060, 543064, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('53', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('53', 'w2', 'packed'): (576, '848b25586085de94edc090cd5303a033c19377accb759c65d7176607cce47065', 17897662560, 17897514144, 17897514720, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('53', 'w2', 'scale'): (72, '37d29f22731f08caff1764f86786ceff462c330eb487c210232b0a49f2db4b38', 9002913888, 9002765472, 9002765544, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('53', 'w2', 'amax'): (4, '012de09118e930ee92caa8194b8d71a71e8df6945008478664c4fba85eb2054f', 691992, 543576, 543580, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('53', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('54', 'w13', 'packed'): (1152, 'cb89e66a4546c484ccc468ebef6041313de716d19a2b5a98776f1db0ad6bb9b2', 17630914656, 17630766240, 17630767392, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('54', 'w13', 'scale'): (144, '155ad3e30c98569d450cbac1ccb84951f9c5ff5c824272218d45ae6d03513bc3', 8969570400, 8969421984, 8969422128, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('54', 'w13', 'amax'): (4, '214d53c52a3cb3f2bb60973bf1c745d26b41414b77e6c1f156d77044b75abf5d', 691480, 543064, 543068, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('54', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('54', 'w2', 'packed'): (576, '6d3c4e9629aa5429ed733c22b886125192f2d695669a9a400cabefe8fee9829e', 17898989664, 17898841248, 17898841824, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('54', 'w2', 'scale'): (72, '21a0a1d3a9b61a0853b92b7f07d6f2b4e7dc6d1187300c2fbf203c2b1566d2ae', 9003079776, 9002931360, 9002931432, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('54', 'w2', 'amax'): (4, 'bb0a5cec38cd006fed11db297e6529055b021c5b9f13a75f88e9e9a93d25bdcb', 691996, 543580, 543584, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('54', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('55', 'w13', 'packed'): (1152, 'bb936adaed09aa403caffc0cf50f639786cb4f4cdf69069f4c48fd8afc7d3085', 17633568864, 17633420448, 17633421600, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('55', 'w13', 'scale'): (144, '5b7e56e466f7611fb59686c97c2ad80063986c3ff95874ccac3f95b72593cfcc', 8969902176, 8969753760, 8969753904, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('55', 'w13', 'amax'): (4, 'da5e274592777806512a6f51d2ea1b9bb10cfdc727bbb41aeef5bc27bd9fb4dd', 691484, 543068, 543072, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('55', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('55', 'w2', 'packed'): (576, 'fbccd93ab0e032eaf4b4cdc6477afa610bb39ff040f7ac1b2c59c8a3e20d897e', 17900316768, 17900168352, 17900168928, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('55', 'w2', 'scale'): (72, '1d6b16d9c1fdf927ae58fbf137931f57de890152dac65b73b208cda7f806b5d7', 9003245664, 9003097248, 9003097320, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('55', 'w2', 'amax'): (4, 'b5d2fd89afd7c8a75836f4c702cc60a6c64b3d6750da018ed349b9272ca12425', 692000, 543584, 543588, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('55', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('56', 'w13', 'packed'): (1152, 'e0669ec762455386227628a264e0b82a73f6dc0a75c03bb29189333dfea16181', 17636223072, 17636074656, 17636075808, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('56', 'w13', 'scale'): (144, '42878b6c9de4622a88d72b96ec4f0cb068e3efb457141a78001280fc7062a214', 8970233952, 8970085536, 8970085680, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('56', 'w13', 'amax'): (4, '1cfc9e73cb6cbf4c15fc2f174fadd8e8e85311bb666102a535b4e6a6166436d7', 691488, 543072, 543076, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('56', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('56', 'w2', 'packed'): (576, '404c0c75578ca38cf5d6b88432e3b36197276a9c383cc43eceaf697257113297', 17901643872, 17901495456, 17901496032, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('56', 'w2', 'scale'): (72, 'e2371ab4945e399413638c3764774c19c5835b8b92b841e130312e0b23d4540a', 9003411552, 9003263136, 9003263208, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('56', 'w2', 'amax'): (4, 'fa8a209c1bcf82ad5bb550351f6ef55707972426dcf5c1b35441e2aa3d84d677', 692004, 543588, 543592, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('56', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('57', 'w13', 'packed'): (1152, '09276b1e6e176f91d3ae1d5555c9b54cf84f4ff64b422957ad7648a880c956a4', 17638877280, 17638728864, 17638730016, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('57', 'w13', 'scale'): (144, '3564c95af7b7ee6f0abc768cf4685bf5c41be247300e000a89a68854e4ff212c', 8970565728, 8970417312, 8970417456, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('57', 'w13', 'amax'): (4, '8362697a35fc4ff98a8f4d612973b7384929d6f6fae4772f4c2c722fefa7a130', 691492, 543076, 543080, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('57', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('57', 'w2', 'packed'): (576, 'd298c4ab3468a4ceb888695e77cc2034472e9531249c5abddcb7d6af179052c7', 17902970976, 17902822560, 17902823136, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('57', 'w2', 'scale'): (72, 'deddd550a576b555f0f6f05ebb6b2c5f34ba4eea1386c6a8fa995cf29ec7769d', 9003577440, 9003429024, 9003429096, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('57', 'w2', 'amax'): (4, '8af342b2ac8ce0d9236711d9bb8e59c0f6ffe6357c8851c48c425fb18c3ee9bc', 692008, 543592, 543596, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('57', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('58', 'w13', 'packed'): (1152, '005cd62775544898fd4a08fc5da7dff588bb5782efcf444ac2dcc4d2abbd3925', 17641531488, 17641383072, 17641384224, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('58', 'w13', 'scale'): (144, '6f79e0b0f46b583e61cb8c47ff61cc3c064ca6ab9c502a2a0abd7159e3e8deb1', 8970897504, 8970749088, 8970749232, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('58', 'w13', 'amax'): (4, 'f78c38631d9bc393d31e4541bd0208969ddc4dc3cb0ef4a999b9257dc7a84156', 691496, 543080, 543084, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('58', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('58', 'w2', 'packed'): (576, '871486ea69ccb593d5a98ff890cc5feb37bdeada503b63e08498375c5d24d755', 17904298080, 17904149664, 17904150240, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('58', 'w2', 'scale'): (72, '9d90e8c3230b27d159f88d68c430ded6b4f715170b1b4d75af3d68226e15c0dc', 9003743328, 9003594912, 9003594984, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('58', 'w2', 'amax'): (4, '6429b66504cd23ac76cc1779c459555990970733e5f91708c797af88b9054546', 692012, 543596, 543600, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('58', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('59', 'w13', 'packed'): (1152, '4b954b83e40702d2db555f216aa0aa3fb7bc4b784d078739adf42c728a219020', 17644185696, 17644037280, 17644038432, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('59', 'w13', 'scale'): (144, '491cc7717d29e0c985c9c8fa3112544a1ea8d43f9ac74e20a87b8ffbc066a53f', 8971229280, 8971080864, 8971081008, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('59', 'w13', 'amax'): (4, '6bd0a906c8939c601449b6cf24cc2225cccc101dd452311b81c0e65cf9b46fb6', 691500, 543084, 543088, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('59', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('59', 'w2', 'packed'): (576, '387083f1e305b28f2d9492ba35c5a7a9304e6741c6314be400e340588613124c', 17905625184, 17905476768, 17905477344, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('59', 'w2', 'scale'): (72, '4a6b3e4e81fad52ebeb2a47e5347947946d78a575ee09ce7a6d1310b51a5d5dd', 9003909216, 9003760800, 9003760872, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('59', 'w2', 'amax'): (4, '0a5f9064db2b505a07b1e50d3cd4879ed5687e7db54ff8f1867d75398538bf7c', 692016, 543600, 543604, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('59', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('60', 'w13', 'packed'): (1152, 'c4142c7ca810263555c5d418cf102f8cbe091de93c7870c0a3dd296f88935c57', 17646839904, 17646691488, 17646692640, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('60', 'w13', 'scale'): (144, 'e1c830f66dc23cfc09f2d69a4ff46965eb4398695110910388edcff5b0f58aac', 8971561056, 8971412640, 8971412784, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('60', 'w13', 'amax'): (4, '449759cdcac5ba10ca23df754c2d417f1dd1b76f23f45d5146ad256605e047dc', 691504, 543088, 543092, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('60', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('60', 'w2', 'packed'): (576, '2bc086c11c894f37e3434911ba3dae8bade294bd9f09e88c8ebae1741a866bb2', 17906952288, 17906803872, 17906804448, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('60', 'w2', 'scale'): (72, 'b5fb244954af9ddd9a6b56870c5be787dafa4ba22aecbe5328850c1f734c1039', 9004075104, 9003926688, 9003926760, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('60', 'w2', 'amax'): (4, '8d6309f3f91af9bef8941d8b90a9ea09099a926f7c507772e3c45c1a866b2ef1', 692020, 543604, 543608, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('60', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('61', 'w13', 'packed'): (1152, 'b86500b094d222de031162785e76c0027a70c83fe850511f61fc36002b3e722c', 17649494112, 17649345696, 17649346848, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('61', 'w13', 'scale'): (144, 'f519a2e1cc6dcec4f839e450b55f0a23017d04e8970be19cb793f71a55b4537b', 8971892832, 8971744416, 8971744560, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('61', 'w13', 'amax'): (4, '901e5188ac54a011d140062a5819be22a4a8f17f574fcbfc35954417d6db45c3', 691508, 543092, 543096, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('61', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('61', 'w2', 'packed'): (576, '315f7d4fcab21e127ada4541dd2bb3402dcecab09333996bd575ff427322b560', 17908279392, 17908130976, 17908131552, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('61', 'w2', 'scale'): (72, 'f33e763162e323c76115303c82dc3ef5517a80440df82aa17a8680da00840650', 9004240992, 9004092576, 9004092648, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('61', 'w2', 'amax'): (4, 'b4f5f65e03324c7923c208a5e0fb60d6561ab801d5c2558053fde90f58960912', 692024, 543608, 543612, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('61', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('62', 'w13', 'packed'): (1152, '278c220b6ce9335b6ab55384d70be18491b02f16383b6366cf7d46fb337231ac', 17652148320, 17651999904, 17652001056, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('62', 'w13', 'scale'): (144, '2281fbb769e4eb5cfe170933746d4fed7d5d878acecc25046c1d8fe9de3010e1', 8972224608, 8972076192, 8972076336, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('62', 'w13', 'amax'): (4, 'a82477e3ed1500d6edd5707c5cd73e349352caacef669a19af49d1dd60a855a1', 691512, 543096, 543100, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('62', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('62', 'w2', 'packed'): (576, '42c3658df1c8508eeaf179066e2843b8e2ce0111ceef1ad470c14d8871ce26d8', 17909606496, 17909458080, 17909458656, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('62', 'w2', 'scale'): (72, '7b3027fbdcc2e57d93186397360bc235e71326356718299809e26b306d9ef307', 9004406880, 9004258464, 9004258536, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('62', 'w2', 'amax'): (4, '9a1db63da339f36d827fd1291df0191b1a0e2fb2c940753e620a1f96b4a3f7c7', 692028, 543612, 543616, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('62', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('63', 'w13', 'packed'): (1152, 'f50d1ad03e163148e3833a94a433aee7d1de2d93f606257bd59966c3bce4de7b', 17654802528, 17654654112, 17654655264, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('63', 'w13', 'scale'): (144, '6eb3b75c972c0c979e260a66aae65cde9f0fdf3a0b716e08f363263351ef436c', 8972556384, 8972407968, 8972408112, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('63', 'w13', 'amax'): (4, '65809c1f6e60156dc1d4c073d9bc06ce93369f43d7d1f13dd49101cf91b335f4', 691516, 543100, 543104, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('63', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('63', 'w2', 'packed'): (576, '6b12a1af355c275cfe1a10b4c7cd5b0f0b3ff68fa2b2ba17ba8c609a0dd5c187', 17910933600, 17910785184, 17910785760, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('63', 'w2', 'scale'): (72, '6144813b68cc1f25557ac8a3aaaa07157378e6894efbad2b3674c3dcf7fbf468', 9004572768, 9004424352, 9004424424, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('63', 'w2', 'amax'): (4, '67ca7eaa3d565bc329e7487a9203a88332eb0f8a23a0e8f93a3e2234c92286b4', 692032, 543616, 543620, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('63', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('64', 'w13', 'packed'): (1152, 'a8fdf05bd2518a2da07ebb582d9b9a19ea084230cfc27ba0f1f9d4a2841fdc97', 17657456736, 17657308320, 17657309472, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('64', 'w13', 'scale'): (144, 'ff123d6dc2f9b97d53a883663dffa0902a8ccde2b3ebb9291f96b07c6d6510ce', 8972888160, 8972739744, 8972739888, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('64', 'w13', 'amax'): (4, 'e2bace447470fb1905cb254d3c64e47fba45b29d708b3ee9ee0b9ab1274f5745', 691520, 543104, 543108, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('64', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('64', 'w2', 'packed'): (576, '3324bdc7828a7b87ae089e75c61bf8064215fb561ca7b87a90306743d3b91bd5', 17912260704, 17912112288, 17912112864, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('64', 'w2', 'scale'): (72, '8a80ca715e2857d06e4bdeb5f099e0d0bcc5f028ce49a037c3548de42fcddff7', 9004738656, 9004590240, 9004590312, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('64', 'w2', 'amax'): (4, '0d5ef2f3b8e27ee5429f546a9321b051dc508b2218e40a6d45117edec3d271b1', 692036, 543620, 543624, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('64', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('65', 'w13', 'packed'): (1152, 'c417edd04656dbe57ac5fe37b2793c34342bf2fa34e19ef6b8450e26db8da7db', 17660110944, 17659962528, 17659963680, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('65', 'w13', 'scale'): (144, '0d81f4de2c4bde3424a333826e7c84bd24dad4a03ed8bd03e99259c26850eb41', 8973219936, 8973071520, 8973071664, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('65', 'w13', 'amax'): (4, '0cba8dcd42c582542b0327400d69193f5834b10cacbb2ce08ed661e3944c8faa', 691524, 543108, 543112, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('65', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('65', 'w2', 'packed'): (576, '7669abf83f932e8631119bda82158dbf38e91d771486df5ee79fdec0a38e6e9c', 17913587808, 17913439392, 17913439968, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('65', 'w2', 'scale'): (72, 'f5d38a77000949b196fe9c23aa87a1f02decccd4b28875cd77e107824b943795', 9004904544, 9004756128, 9004756200, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('65', 'w2', 'amax'): (4, 'fd5506c475db04cc8ca285787612ac285fbf9c186793d6b36da08fa0ecd9bd50', 692040, 543624, 543628, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('65', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('66', 'w13', 'packed'): (1152, '4af0a9184b520c9eb32ad3cb84f551ce380f863c8f9264dbc03276dfc5a563a8', 17662765152, 17662616736, 17662617888, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('66', 'w13', 'scale'): (144, '04a7d0299871cb2fba69f61f5abda3a1a935d8eaab7cea8ed92ff8b8fa982fc1', 8973551712, 8973403296, 8973403440, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('66', 'w13', 'amax'): (4, 'ebe4b40ec6707550450fda75e40232f7ad8863ea85a1c2137b21cdeee3869cbf', 691528, 543112, 543116, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('66', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('66', 'w2', 'packed'): (576, 'dc1ec11eb64f952e02d085fd69873fab47de6a36496152bd2e6db4711e321175', 17914914912, 17914766496, 17914767072, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('66', 'w2', 'scale'): (72, '87d8cdee4be23648bb49ef72e4e24f774654d57803f6c054d3b457375f2cc73e', 9005070432, 9004922016, 9004922088, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('66', 'w2', 'amax'): (4, 'c1b03104def78bbb6fbe66c136b6c7754c46aedeff6ecc675fb6f0396ba88a06', 692044, 543628, 543632, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('66', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('67', 'w13', 'packed'): (1152, 'a70238c658afce7c31f154a164090a128a2737296632d21b1d604129ac23b5dc', 17665419360, 17665270944, 17665272096, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('67', 'w13', 'scale'): (144, 'd7127d3aa340fc0e5999ef6a2bd2725c825c20969a49bddfc7842ce42676b4aa', 8973883488, 8973735072, 8973735216, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('67', 'w13', 'amax'): (4, '8de12e6075f3b2aa259bfb702667e89e1111a895314e62ab7ff7e6e3a1303ce9', 691532, 543116, 543120, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('67', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('67', 'w2', 'packed'): (576, '9821a20924b5bc2a9ac5e257cea2ad5740e84a79683acf95444db17676310c73', 17916242016, 17916093600, 17916094176, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('67', 'w2', 'scale'): (72, '8aae69ea356f334485a3750021d821f246f2e0cbc9dbae64e8d7b528e39a9e6b', 9005236320, 9005087904, 9005087976, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('67', 'w2', 'amax'): (4, '65b2ca706a1e419915e6d62ecced7472a725316099214450d11c7168ecee0c13', 692048, 543632, 543636, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('67', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('68', 'w13', 'packed'): (1152, '410fe46a08de079507036de69f22d736823d62d38d2fefb716a1387f0a5238d1', 17668073568, 17667925152, 17667926304, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('68', 'w13', 'scale'): (144, '599c51a675ce57f184b9ad8b0f3ebb8de7c172d387805db7f10c50b91f5d4999', 8974215264, 8974066848, 8974066992, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('68', 'w13', 'amax'): (4, '54181c8ef60b9efdd3387f24751967ea99df9c9b9b280c871fd5356a2d0bfdff', 691536, 543120, 543124, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('68', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('68', 'w2', 'packed'): (576, '1214301c0a57691e0430ee627c6227ce8c327f714b8e407534507d8db7f35647', 17917569120, 17917420704, 17917421280, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('68', 'w2', 'scale'): (72, 'c48bc752e86a4244af714a1a9e7c9b050adba6fea22a09abeaacbe713e224ace', 9005402208, 9005253792, 9005253864, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('68', 'w2', 'amax'): (4, '9fb35e66149d14c64d4782df748e1702665a67c0d1f8b89b3b4887e5d135706f', 692052, 543636, 543640, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('68', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('69', 'w13', 'packed'): (1152, '541d989bf4218d677c9d2e46b9d0461ec9cb669c4212d48a28c839d1bcbdf793', 17670727776, 17670579360, 17670580512, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('69', 'w13', 'scale'): (144, 'b3d522c005682b426e6078e7491764bbba6f231c3eac587e38cfc0b9ad7420f8', 8974547040, 8974398624, 8974398768, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('69', 'w13', 'amax'): (4, 'd11bcc8456f603e066f4255182a36748b508fdf26266d47887313acf5509901c', 691540, 543124, 543128, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('69', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('69', 'w2', 'packed'): (576, 'ba32beb1a873fcb9db86ad8cf2b2144e7a6d33718402d8e47fccdc8ae782db76', 17918896224, 17918747808, 17918748384, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('69', 'w2', 'scale'): (72, '94110d75cdc2f3ec9b581eed08c73cf7ff2d226f9dc9fc74c7838d92b1b4b3b9', 9005568096, 9005419680, 9005419752, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('69', 'w2', 'amax'): (4, 'f3574e6a2b3f2eaeae4c3eb18b180115bfe2571cd93cfbb6a73ba94d1a69f510', 692056, 543640, 543644, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('69', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('70', 'w13', 'packed'): (1152, '6ca60b6616704c9487aa521fb1c413459ab8b17d817db2649fdc2eb892b6a312', 17673381984, 17673233568, 17673234720, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('70', 'w13', 'scale'): (144, '9c0b0000e30d9d2b741c2d71a4230b564fc3490048dfbf98f81a228f23b97304', 8974878816, 8974730400, 8974730544, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('70', 'w13', 'amax'): (4, '024a0b4b3eceb2dd058f80c3c324fe27fcc7c1f93391a1066a06fb1a4fa494af', 691544, 543128, 543132, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('70', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('70', 'w2', 'packed'): (576, 'fc12f529099d87a40fd15da6c192eb608a6bf8eee6544c7b9b42faceaeaa8173', 17920223328, 17920074912, 17920075488, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('70', 'w2', 'scale'): (72, 'fc277c602db89f7ef122d8c32a3e1036ce5d326854c74e677536e888d5eec6e9', 9005733984, 9005585568, 9005585640, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('70', 'w2', 'amax'): (4, 'd824e98722ea0366c9205cb741886d611956d903de16f158f34505d547cc55e0', 692060, 543644, 543648, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('70', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('71', 'w13', 'packed'): (1152, '3dd44c318e3aebdc49a818ce57ec7ecde8678ef20162e75fa711005244317358', 17676036192, 17675887776, 17675888928, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('71', 'w13', 'scale'): (144, '7c7a9e7bdfb5318ed85b5c43751bbbab976daf94bbcc3dc711ee3fb66a97fd21', 8975210592, 8975062176, 8975062320, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('71', 'w13', 'amax'): (4, '8b5445ff6536fdcd0ac97af861415fbb31dd5819c62ac362b29ac661efc37ae6', 691548, 543132, 543136, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('71', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('71', 'w2', 'packed'): (576, 'e68bae54f3d38ac4f8861bb2be507de89d78f54bf6ad729f1b0f71a717c49d80', 17921550432, 17921402016, 17921402592, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('71', 'w2', 'scale'): (72, '7a8420500c7747a8462d0f540b06a70a0898830646c53e2fab5a855bc7595016', 9005899872, 9005751456, 9005751528, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('71', 'w2', 'amax'): (4, '9c1ce77271c5d3ef5a7a419eaadd193c53f33889aed2d4d0e1b23af726690cef', 692064, 543648, 543652, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('71', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('72', 'w13', 'packed'): (1152, '5442a97073305f60f042d1e49c9d7064672bafc601d7f8ac779c4a01a9d7c8e6', 17678690400, 17678541984, 17678543136, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('72', 'w13', 'scale'): (144, 'eddc3fb58dea280cc4c5025fccc15b014e7acabb42519e03e56f718373c55e90', 8975542368, 8975393952, 8975394096, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('72', 'w13', 'amax'): (4, '92df23a1e1ef5148a1ebeb4be06aaac8c91e6a05c7e81d34bf6f401842557096', 691552, 543136, 543140, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('72', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('72', 'w2', 'packed'): (576, 'ad63349bdb5e4ee5d454938d12c0acd00e377b9340bda1d0d6e1ae55d1d87c6d', 17922877536, 17922729120, 17922729696, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('72', 'w2', 'scale'): (72, 'e014150ffacec82a5cbd66807ed0ee99e556e1dc0860e8d9a9d2994ee370d362', 9006065760, 9005917344, 9005917416, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('72', 'w2', 'amax'): (4, '6caeec034e7ec6496b8d0f350797ea1b38ccceff2c13dbff012b425e5d05498c', 692068, 543652, 543656, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('72', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('73', 'w13', 'packed'): (1152, '05b5e9f28154510d4888352c616410b3da5a8b3e96b98e5b421fca72b6f358c9', 17681344608, 17681196192, 17681197344, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('73', 'w13', 'scale'): (144, '5bceed38229539065b550cd25eaddd97b9b998f081ef29a0ce1eb79f838f8893', 8975874144, 8975725728, 8975725872, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('73', 'w13', 'amax'): (4, 'f0d0396f93b3ba2f0505967110604bccadc7f22cb32207d2243206b683035556', 691556, 543140, 543144, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('73', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('73', 'w2', 'packed'): (576, 'd6ce2b0f277407bf0082d25f7ef76dd6db607bb9bf3f5942f973e91efc0bdf7b', 17924204640, 17924056224, 17924056800, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('73', 'w2', 'scale'): (72, '82181bcd54427438ee2fa56b086ee21802148b7764a4e3f216d03f610cc0ce34', 9006231648, 9006083232, 9006083304, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('73', 'w2', 'amax'): (4, 'f5a80a0a115df8dc0e3ddd30fbac6b99ead6d708ecc8ad8a6ba6a3a528c6b5c2', 692072, 543656, 543660, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('73', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('74', 'w13', 'packed'): (1152, '4ad36e003feef1ca5c0359855622cb87816ce90fe45362300195299972bf4658', 17683998816, 17683850400, 17683851552, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('74', 'w13', 'scale'): (144, '58fec8b64a4299792d6940e553a4ca2a927704a5e433914b3242b3f3c8496b94', 8976205920, 8976057504, 8976057648, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('74', 'w13', 'amax'): (4, '91045a7d41ca56bc6a422aab0c48bf59dec4991ec8963f84664baf4d7502024e', 691560, 543144, 543148, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('74', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('74', 'w2', 'packed'): (576, '73e4a996592f65e44db7df4faf6583974d5bbd28296059a702a2d9655c01a8d6', 17925531744, 17925383328, 17925383904, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('74', 'w2', 'scale'): (72, '4ccdf3ace6f222f9d220bf522e7275088a74f1f048d2ac29e98a3fba55e9b25c', 9006397536, 9006249120, 9006249192, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('74', 'w2', 'amax'): (4, '50e53f87f39a201d8085b243896e709f77179ae911f4fbf313c2fc0dfbf465af', 692076, 543660, 543664, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('74', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('75', 'w13', 'packed'): (1152, '1ff7eb31846fc5a3f0be3c7c99ed31d5f0831940355188b982656ff95cf0e4ae', 17686653024, 17686504608, 17686505760, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('75', 'w13', 'scale'): (144, '54eab0673bd070cf6efa2ca757776b19829db6413722512e703575c22717b49b', 8976537696, 8976389280, 8976389424, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('75', 'w13', 'amax'): (4, 'e80eeb3eb42f50c6873828b6a48804fdd2e445090b9cc06447692d1e0fbf354d', 691564, 543148, 543152, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('75', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('75', 'w2', 'packed'): (576, '57a9568f28dac743a1c7da2d817a04dd0bff5f8345c86d6f972a3d81eadf442b', 17926858848, 17926710432, 17926711008, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('75', 'w2', 'scale'): (72, '36f4944290deab933020d7213c978a80a2bdc8041751739696c9c51a5fdae063', 9006563424, 9006415008, 9006415080, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('75', 'w2', 'amax'): (4, 'e29e60f7de0ed3914c5c97c0302326fc209a95859dc867624e806d4a49374ee8', 692080, 543664, 543668, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('75', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('76', 'w13', 'packed'): (1152, '880fcbd34540def8003bb5ed99c4006fe37bd5e397e0ecab69c513017b21cd12', 17689307232, 17689158816, 17689159968, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('76', 'w13', 'scale'): (144, '198e31634dc3aeb42db85c1f5defb6e60219d11d8d140f7335628e14eba1bad5', 8976869472, 8976721056, 8976721200, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('76', 'w13', 'amax'): (4, 'a709218efeebd3e704acd59c9916f5d8123d24d403e9e74de4d5adac44946b83', 691568, 543152, 543156, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('76', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('76', 'w2', 'packed'): (576, 'd2aba167eb66fe3df659410939ac5da33bace73d00deb0274075b03debb52905', 17928185952, 17928037536, 17928038112, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('76', 'w2', 'scale'): (72, '6d31d4a3caad97b7b055752210debc3608c443622a2263135e28105b1303cfd6', 9006729312, 9006580896, 9006580968, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('76', 'w2', 'amax'): (4, 'b526ad070558ca90cf412fd4b23f403f4f2e6cd0bc78b7e958a28092852e3347', 692084, 543668, 543672, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('76', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('77', 'w13', 'packed'): (1152, '63307d69b544b7e64881ddd7db19d415b57d6e75399277c4d79a1205eeaffd10', 17691961440, 17691813024, 17691814176, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('77', 'w13', 'scale'): (144, '1d141578be22669d2f1939d8053b6b6c36717e4ee62291dc360856361d363713', 8977201248, 8977052832, 8977052976, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('77', 'w13', 'amax'): (4, '4e367fdccc6157509d825741b765bd7fbf721fb54438ea2ec2a3a4ac203d424b', 691572, 543156, 543160, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('77', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('77', 'w2', 'packed'): (576, '9ba13d0b0af7ca5bf49610ed91440d7d2c1c045ea724347dc2758560879e89d1', 17929513056, 17929364640, 17929365216, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('77', 'w2', 'scale'): (72, '19ee7d22cefbffef0c6ef4fdc6940ddd423198c2cee24302c37d8686a5b8d0dd', 9006895200, 9006746784, 9006746856, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('77', 'w2', 'amax'): (4, 'd2c3ca7c634732cc6cf9f6f2182b741e9a028929505933f14f932fc1626be9b5', 692088, 543672, 543676, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('77', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('78', 'w13', 'packed'): (1152, 'fcc1a0db43b1b6045f334f79e0e9b62cc7ac89c08ef78ecc19133639490fc447', 17694615648, 17694467232, 17694468384, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('78', 'w13', 'scale'): (144, '1a5f63bd9f9ba94a3b0db5f5601c67603078615aa3afed9f54956e40adbb106e', 8977533024, 8977384608, 8977384752, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('78', 'w13', 'amax'): (4, 'd42d022ba17a09a15d5de5b2d1b2a23962892b7dd688a001425506b2c14b0b8e', 691576, 543160, 543164, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('78', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('78', 'w2', 'packed'): (576, '98d4e360913ae710c9794f1aa4185762dfa727f8438079052b5e6594097250cc', 17930840160, 17930691744, 17930692320, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('78', 'w2', 'scale'): (72, '1b5a0e7d1fd66b618a5271c2f2c6b27ccea0f26a9934e944c628ad53ae0ac070', 9007061088, 9006912672, 9006912744, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('78', 'w2', 'amax'): (4, 'e336f2f11812ce7f396889b623412ebeed3fa3de5114de6def7c17d0e253e70c', 692092, 543676, 543680, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('78', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('79', 'w13', 'packed'): (1152, 'daa56c4e6c94d24cd6f1de6466235097e46af41cedc51a67d6dd6bcdd47468bf', 17697269856, 17697121440, 17697122592, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('79', 'w13', 'scale'): (144, '22dcc5380f44e7e25dc0de8b1c120d78a82fc21805c6a2eb99940950097eb1f2', 8977864800, 8977716384, 8977716528, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('79', 'w13', 'amax'): (4, '54a587547bd7a75a8181e77a240a1963fa04e4882cbfa820f18499bcbd3fc93c', 691580, 543164, 543168, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('79', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('79', 'w2', 'packed'): (576, 'fc1ada1651cc55541ad97d70204705305c1baf15eb09fa5ef555e1aa20820426', 17932167264, 17932018848, 17932019424, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('79', 'w2', 'scale'): (72, 'b4ebd73f3238435f3a1fb75feaf4ef8a0e07e6949febbfaaaa5c7655df2b1bd0', 9007226976, 9007078560, 9007078632, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('79', 'w2', 'amax'): (4, '6d711aa80a14d2611c90d6df60fb24c94961f99b8466b6af80e2733d7fc8cbf1', 692096, 543680, 543684, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('79', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('80', 'w13', 'packed'): (1152, '84568fbbb29f63405fcdb73c61ac2314fcea6c94af09ad75a58bc6e107ceaea9', 17699924064, 17699775648, 17699776800, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('80', 'w13', 'scale'): (144, '1111d29fdcea166da6032958cf57c36f952757f51ef4f833774b1ff6623dbced', 8978196576, 8978048160, 8978048304, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('80', 'w13', 'amax'): (4, '0ea34b401f5db13de9da9b8fd446eb409158031bb0c79964e73b4cab86903438', 691584, 543168, 543172, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('80', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('80', 'w2', 'packed'): (576, 'fa934600d2bffdeef4bfa117c423d4bcd871c537b34c0b7bc96052fb338f7e61', 17933494368, 17933345952, 17933346528, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('80', 'w2', 'scale'): (72, '80251c85d94e538746ef91f2d121a23129b54df7efb857f11a2667c33accc03d', 9007392864, 9007244448, 9007244520, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('80', 'w2', 'amax'): (4, 'd587bb3bd64c79a951b63867441963b7fc586d0194d080a8b13d80cff9cc8597', 692100, 543684, 543688, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('80', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('81', 'w13', 'packed'): (1152, 'e6cf40e5dd315acd514d48b69c9ea2e212b248cbeaff11562cb2a5740060a2f4', 17702578272, 17702429856, 17702431008, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('81', 'w13', 'scale'): (144, '065c1482044e09e80ebb2118be0a371d7baf424055b5a3f60d63e8863d62aa0c', 8978528352, 8978379936, 8978380080, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('81', 'w13', 'amax'): (4, '5f9c99675d52e136fe18ab5af3404d02dc933beb55a4b788d0926d9d0858302a', 691588, 543172, 543176, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('81', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('81', 'w2', 'packed'): (576, '60c8c28f8e2e5ab32892542e2b7b84a722cf6674466c4de54377e74a51af132c', 17934821472, 17934673056, 17934673632, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('81', 'w2', 'scale'): (72, '7d73c368eb9a7b09461181fa0f7397f1b16840b1ba66a292b2988e76e0528239', 9007558752, 9007410336, 9007410408, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('81', 'w2', 'amax'): (4, '641da456a252129a9554e66551da2ea1cc7dfdcc07d7ac734b413f6d237bdeed', 692104, 543688, 543692, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('81', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('82', 'w13', 'packed'): (1152, 'a42a00ffd97e1d036d6a6cdd11a9b71ac40c751d60d65e6c19ce5df5ec73471d', 17705232480, 17705084064, 17705085216, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('82', 'w13', 'scale'): (144, '8773ee22cf45fe0c5a7f19e52566b16919544ebca4fa1bed0d58507be065cbd0', 8978860128, 8978711712, 8978711856, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('82', 'w13', 'amax'): (4, '57116e0a417bcaacf3a710a83048fa5da1bf12d9843022fdbb3c4f1636bc5912', 691592, 543176, 543180, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('82', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('82', 'w2', 'packed'): (576, 'e38f276662ec206c33b4ca956129544c2e97cb4428e7995f325a26c876123769', 17936148576, 17936000160, 17936000736, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('82', 'w2', 'scale'): (72, '84abdec98f40569cfecd16eac9782be42892dda17602bd6cf3ef5d73c8a24e03', 9007724640, 9007576224, 9007576296, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('82', 'w2', 'amax'): (4, 'f9bd2b2038c46aef75f5e048020fadac3371cb5631b77199b75b99dbd382b6ac', 692108, 543692, 543696, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('82', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('83', 'w13', 'packed'): (1152, 'f3102b1168e3fa55419d75092bf9a84081d0287a9e6315f014c7bbfe172d6faa', 17707886688, 17707738272, 17707739424, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('83', 'w13', 'scale'): (144, 'b73f3856f095ddc463ab657303a55d966551c9a19fd4aece37638ef621a47365', 8979191904, 8979043488, 8979043632, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('83', 'w13', 'amax'): (4, '39c169b050282aab3abd1498c01a201693878b508e2abf97b5cc12345bb6036d', 691596, 543180, 543184, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('83', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('83', 'w2', 'packed'): (576, '481ecf2a7ec2c78bea0b7d0adac44dc29f8aba9f8be121fd4c5635ce14b73ef2', 17937475680, 17937327264, 17937327840, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('83', 'w2', 'scale'): (72, '38f41ad0b1cd096fa41cbae399c309c922210073ff9801f39ebf0ace6a87843b', 9007890528, 9007742112, 9007742184, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('83', 'w2', 'amax'): (4, 'd06b32d6441e27ede793486d3b26737e991236386aff7df6bd7f126a2f799cff', 692112, 543696, 543700, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('83', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('84', 'w13', 'packed'): (1152, '2a2e01f324e26f13892228c559f0ad41a6ecae1a05564f15f6604f920c111b88', 17710540896, 17710392480, 17710393632, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('84', 'w13', 'scale'): (144, '23b7b077f0ac7c5c5d4501c980a263beb5aced55984632c52c5515cc99722530', 8979523680, 8979375264, 8979375408, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('84', 'w13', 'amax'): (4, 'b87bbf975856d2218ad75008aad0566955d2bc45bae11d39078bb5bc24980e56', 691600, 543184, 543188, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('84', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('84', 'w2', 'packed'): (576, 'df35bf5d03b8ed25ffb22a258db4542c26ec41226e68871846ab87e07e9a3691', 17938802784, 17938654368, 17938654944, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('84', 'w2', 'scale'): (72, '184aa8ccce77f12569cbea51a8d767a82891d3a0348d83dec1d4b8ad905419b8', 9008056416, 9007908000, 9007908072, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('84', 'w2', 'amax'): (4, '478fd918ec59db7ab7ea8dfacb292235efeb845eb61667bb51e21f9d40879c0f', 692116, 543700, 543704, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('84', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('85', 'w13', 'packed'): (1152, '9ada75c9f73151801804cc66ab5ff03b05ef16846c338dbe25014f2a7487f2ac', 17713195104, 17713046688, 17713047840, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('85', 'w13', 'scale'): (144, 'bf5718d314de13884e8b337238dd4d2542cb25d901314cc396b15a3125c1e9a4', 8979855456, 8979707040, 8979707184, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('85', 'w13', 'amax'): (4, 'fd10e6672c75182fe7514e768a85ccd5aeb8fd0d9fb9b2f182435088a3dcc34e', 691604, 543188, 543192, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('85', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('85', 'w2', 'packed'): (576, 'a265cbe724a336c56717cd363dd7389558132229d3b06b77bddceb146a455552', 17940129888, 17939981472, 17939982048, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('85', 'w2', 'scale'): (72, 'd4f9c982de97508dab0092eb4babcda8ff2d4d1b4d1ae9cec4d875769f9af9df', 9008222304, 9008073888, 9008073960, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('85', 'w2', 'amax'): (4, '245d3a174a50b0598245a824f7d262ab7d8f3e50c1dbff07cfdbb0f397a79337', 692120, 543704, 543708, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('85', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('86', 'w13', 'packed'): (1152, '2db174421fc4ac5f3b7ea757b16d679336e7133036f7c0d7a2329e35968f15c5', 17715849312, 17715700896, 17715702048, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('86', 'w13', 'scale'): (144, 'fb339375b3ab3c47810bcba81bf9d6d6fb6ded84818f9d0269810df9e31b16a0', 8980187232, 8980038816, 8980038960, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('86', 'w13', 'amax'): (4, 'eaadc1b81db77c822d521ef3f658fe3dee66d73c3bd27d683c551d10d476cf01', 691608, 543192, 543196, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('86', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('86', 'w2', 'packed'): (576, '04b4aaaee8c77dbc92552e6867601538b474c8c4fc02606fd587d473ea60f89e', 17941456992, 17941308576, 17941309152, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('86', 'w2', 'scale'): (72, '72c54ce2f901b0c41e4d3e2fa9ba9ca1d46c91a5e905aec65a65c7f7a7b2bde0', 9008388192, 9008239776, 9008239848, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('86', 'w2', 'amax'): (4, '4e956dafdd18996f0c8e89fee7a06684021b7c08614d015986243f5d953e45c5', 692124, 543708, 543712, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('86', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('87', 'w13', 'packed'): (1152, '648446fe49af2be36002a1e358ed2975593969a1529a6b69e5212ada203618bd', 17718503520, 17718355104, 17718356256, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('87', 'w13', 'scale'): (144, '7f6cab988932f7e6f8fdb778546b15d045515b18ded8beffa9486ce07e0c30de', 8980519008, 8980370592, 8980370736, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('87', 'w13', 'amax'): (4, '0c10807fefbcb658e6f5700319c87013355effc13966a4167c877ed15baa0875', 691612, 543196, 543200, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('87', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('87', 'w2', 'packed'): (576, '052acec6fd1fd7e5e6829cbabc5ff07f9aaa6ac9d2aa63225bee7118e04d1fde', 17942784096, 17942635680, 17942636256, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('87', 'w2', 'scale'): (72, 'c8c2239935c1c740a587eb1e28cc88ce89e2d411c90381bc4a302cc41152c0c8', 9008554080, 9008405664, 9008405736, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('87', 'w2', 'amax'): (4, '73fb796bc9c6b311f6821d016b1a21f2050c04de0e3144816f74fa64d0af0db0', 692128, 543712, 543716, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('87', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('88', 'w13', 'packed'): (1152, 'cbc8283ff0990f764ad37ef132dc4f3b7d38847cb4530de5f873c7b33036faa1', 17721157728, 17721009312, 17721010464, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('88', 'w13', 'scale'): (144, '4b68986730db8d044c690967ee7f517bce6d72a302628245728b0b336f0e5faa', 8980850784, 8980702368, 8980702512, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('88', 'w13', 'amax'): (4, '27ccaa723ecfba891097ab0b1fceb36717a05128a29d8ce5a2754d56795e9276', 691616, 543200, 543204, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('88', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('88', 'w2', 'packed'): (576, '036a37576784a0fb682524d4cf4593f429a68a08043cb4aeb232af5e2dc2d501', 17944111200, 17943962784, 17943963360, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('88', 'w2', 'scale'): (72, '4c14970ac42bd46572d217cd0edf893c4649b9eb3cb80b8412a736e75198c882', 9008719968, 9008571552, 9008571624, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('88', 'w2', 'amax'): (4, 'a273b4bd1def454d2c96d7ef4cb775e6ecd690d818af9663f7b6a567545195ae', 692132, 543716, 543720, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('88', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('89', 'w13', 'packed'): (1152, '4000a36d74cf497aa291a7c81e91356ae564c7e322c0d208209a43b14cf4130e', 17723811936, 17723663520, 17723664672, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('89', 'w13', 'scale'): (144, '1d37780c781354a8404b9a4263a91419ee86042c77f022cc1852d48286b2c810', 8981182560, 8981034144, 8981034288, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('89', 'w13', 'amax'): (4, '21879f898df5a9005e792daf4859484fe809cfabf5ec703455193b0ac5a14353', 691620, 543204, 543208, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('89', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('89', 'w2', 'packed'): (576, 'ae9887d0ebc1c255a31e5a28d7926a5c93702e72ecbfc2092b2464a0f1468c0e', 17945438304, 17945289888, 17945290464, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('89', 'w2', 'scale'): (72, 'a7347a689916512feff9cb8197affb68460f021e9b9a2f67638c88b1c396a1de', 9008885856, 9008737440, 9008737512, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('89', 'w2', 'amax'): (4, '9be665829de0810e0c4e36a6ad80c54438932de3f36c2979ab65fa7dc05cfbec', 692136, 543720, 543724, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('89', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('90', 'w13', 'packed'): (1152, '8c660da2fdd3c96a9558565741a1c5c794690fd2872312a2d75fa1c663592dd3', 17726466144, 17726317728, 17726318880, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('90', 'w13', 'scale'): (144, 'e665a8903b58c0a6716bd9698edb3dc213d37366aca86e1a72be59af24d3158e', 8981514336, 8981365920, 8981366064, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('90', 'w13', 'amax'): (4, 'c2f5c1b1b3e89bd50d9e2b66a881d20411b08f0e4721b40ea5d574c5f22a3f56', 691624, 543208, 543212, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('90', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('90', 'w2', 'packed'): (576, '79be1cf8e0015f15104c3343b926ed071e018bf4ae93b7b7608ff676301c095f', 17946765408, 17946616992, 17946617568, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('90', 'w2', 'scale'): (72, 'e5a29b532049f6b580c2315d2b398e876a83c138ec4c7ed3fb4df386e9d038b9', 9009051744, 9008903328, 9008903400, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('90', 'w2', 'amax'): (4, 'dc51ae4028c788cf011ab40779ff12e4d266bd5a3b76b23bd189dbb1b27ec9ee', 692140, 543724, 543728, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('90', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('91', 'w13', 'packed'): (1152, 'e171fce3e782d83db61b657483f88b8efa381eb9569b63c74693b934521444b6', 17729120352, 17728971936, 17728973088, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('91', 'w13', 'scale'): (144, '7ccdfaaf7b7ffb4c31892788b920a4d87022c91a1a0ef256b6f65d5bfe085698', 8981846112, 8981697696, 8981697840, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('91', 'w13', 'amax'): (4, 'd33da6e38f5067bf445677c27bf406f2f1f78ec45650d355f27f31f7cbd36676', 691628, 543212, 543216, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('91', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('91', 'w2', 'packed'): (576, '47106fba6870880abfc93af78599754e12a365e7d0b3be2963c6813e94150d01', 17948092512, 17947944096, 17947944672, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('91', 'w2', 'scale'): (72, '33f97a6165da4f3796d6fa4dba4cd413d73629ff1ead39d4cc5ea99c887ba80b', 9009217632, 9009069216, 9009069288, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('91', 'w2', 'amax'): (4, 'efab64ccc661cbead23617671474376f7a3e04e14fcb05da74f948f3f6450506', 692144, 543728, 543732, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('91', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('92', 'w13', 'packed'): (1152, '2c8e068fdb56b1f2786172f080347558a75353c1a39266e18af8790e84355c2a', 17731774560, 17731626144, 17731627296, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('92', 'w13', 'scale'): (144, '1487d43fc999636ed7cab0b70c9360338f43fd036ccf08b92021b0030cc7f6e4', 8982177888, 8982029472, 8982029616, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('92', 'w13', 'amax'): (4, '919ad575f90f2365c53c484a0278db076dad526d84e2caaebd0ef0ca829b451a', 691632, 543216, 543220, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('92', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('92', 'w2', 'packed'): (576, '6d0fe1112466111146cde91339904dcf820781457e3b8a8f436e6de550734d47', 17949419616, 17949271200, 17949271776, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('92', 'w2', 'scale'): (72, '5eec9a7bc6ec01055fce89d74015ee8b137247cf1f01909c5e787e59bc0481bc', 9009383520, 9009235104, 9009235176, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('92', 'w2', 'amax'): (4, 'b9608c77e3779b91c8cf913ad21d027d30a6e75e7a6cd16164381164183204a3', 692148, 543732, 543736, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('92', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('93', 'w13', 'packed'): (1152, '45003f047366bd0ac91d8e4768fcae467b2561c7ee588cf14db9b17724d77735', 17734428768, 17734280352, 17734281504, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('93', 'w13', 'scale'): (144, '8b4f010fb6088ec9edf1a851aef39a29ece23e64c3bbf79d8bc93575e8eb4ad6', 8982509664, 8982361248, 8982361392, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('93', 'w13', 'amax'): (4, '26b6b6212366c8c3a421447029369ff7019cbaa0d14f95fd31cd4d2962d33488', 691636, 543220, 543224, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('93', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('93', 'w2', 'packed'): (576, '948a52b0b265816a530b76965f49dd33e9c2dc989847db046a91483d50e27ce6', 17950746720, 17950598304, 17950598880, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('93', 'w2', 'scale'): (72, 'f2ff8406b9e2fa321237558de2bd4d3d325a4602d997cfe9b5616fdf2b3576eb', 9009549408, 9009400992, 9009401064, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('93', 'w2', 'amax'): (4, '7dfe1f7317bb6660565be1a269840b8830681f221232a9f434a5b7e6924a6da1', 692152, 543736, 543740, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('93', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('94', 'w13', 'packed'): (1152, 'd2cd33d33bd18dd0fb8be09c74a0639ddd29a323bcbf0aabe608533d9400d3c8', 17737082976, 17736934560, 17736935712, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('94', 'w13', 'scale'): (144, 'a91af120e4b8ffdd13180cc8db16f29971cba2c7fe4b9a74546873545a60e600', 8982841440, 8982693024, 8982693168, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('94', 'w13', 'amax'): (4, '81c898bc5e20ba3bb2aac8ea9f94e3138293be455610f0129af882315e2dd59e', 691640, 543224, 543228, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('94', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('94', 'w2', 'packed'): (576, '81ce7bff3ee4944b9b2add164f83b2e39661e3aa1bc8053326c0e71bb84b6c02', 17952073824, 17951925408, 17951925984, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('94', 'w2', 'scale'): (72, '1519bb5eb2e76e9f0ae4fba9c34abd8760524bf0b8d76398799a9fc5fd291934', 9009715296, 9009566880, 9009566952, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('94', 'w2', 'amax'): (4, '6225189b50256979450fbb0560b3a7a2b60a4fc276ca4d8c7d8ceaafee08523a', 692156, 543740, 543744, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('94', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('95', 'w13', 'packed'): (1152, '24890773bf83537eb6e55fc7f62687087e4e793fc5cb489b96566b1ec42accac', 17739737184, 17739588768, 17739589920, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('95', 'w13', 'scale'): (144, '726316fe9f04d84b2030cefe5cf1074d32a2a6ce9e51005d976a3d25e1e79a08', 8983173216, 8983024800, 8983024944, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('95', 'w13', 'amax'): (4, '39becaf85cad89bb71e2a82376aa9408dedb1b0eec623b171e85e9ed8fa24126', 691644, 543228, 543232, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('95', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('95', 'w2', 'packed'): (576, '48f40d9a8644855c86fffb64f5c69d97ddd296d020e0c7020321727aba1a4706', 17953400928, 17953252512, 17953253088, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('95', 'w2', 'scale'): (72, '5f0a9476359f789b86e52965126d6d0370d8bcbbd610ff9380b963c21de0de0e', 9009881184, 9009732768, 9009732840, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('95', 'w2', 'amax'): (4, 'a237d87201f94a17bffbfd31daf48897892bacbaf4af15254098a3defda07277', 692160, 543744, 543748, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('95', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('96', 'w13', 'packed'): (1152, 'cb164cc18c4631f7e76a84c8551aa4efdf00e9b37d996b762dcf02de78611026', 17742391392, 17742242976, 17742244128, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('96', 'w13', 'scale'): (144, '11a2b28bc31f1949300a22ad5a3767ccdb69c6210c6911bd7841a41814cbef8d', 8983504992, 8983356576, 8983356720, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('96', 'w13', 'amax'): (4, '8289a9a9d5f7efa90eef9558c2e404308fcea9d9c81ee0497d0854d4df2f5070', 691648, 543232, 543236, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('96', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('96', 'w2', 'packed'): (576, 'e088fc10f865d24931deb25d37b6a8d52493ce6d6cf5e66c65486c9e9fdac996', 17954728032, 17954579616, 17954580192, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('96', 'w2', 'scale'): (72, '14affb211938741eb6737837850a99f5a0bc0550ef7d1557ee61e96c4f98fb79', 9010047072, 9009898656, 9009898728, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('96', 'w2', 'amax'): (4, '2470d45234ad6706f863baf30530fdfa16d10b58c099c6c27e00f4039de2e70a', 692164, 543748, 543752, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('96', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('97', 'w13', 'packed'): (1152, '99b3897f1ab37843d21b7dfbf2cfd930164847bfde78e669a6adc48d8ba8f5df', 17745045600, 17744897184, 17744898336, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('97', 'w13', 'scale'): (144, '390db4bdb6111ab2cd3a47bd3427b9722ad85da86d8e20292dd2773f73437c10', 8983836768, 8983688352, 8983688496, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('97', 'w13', 'amax'): (4, '8d6e2a1e5a3d452fc5e742a9c6aa2765a7211e9a9c063d453d4ebab1aa24bfc3', 691652, 543236, 543240, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('97', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('97', 'w2', 'packed'): (576, '3279480e1fc546b47f0f89156632c6cb736a3406e196cea292d49365bcb9ff1d', 17956055136, 17955906720, 17955907296, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('97', 'w2', 'scale'): (72, '8bc0c60b4a27e5b42b824723674f971f013069912dfeced90ea16e4e94f7bec5', 9010212960, 9010064544, 9010064616, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('97', 'w2', 'amax'): (4, '88a9ef6c15e57063e6514ebcc064de3d31e21b3ea20f36a2267a5c6b002bcd59', 692168, 543752, 543756, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('97', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('98', 'w13', 'packed'): (1152, 'f36c41ba408896bf5e7932cd02890d45aec4067012d8839f502def63486d5fd7', 17747699808, 17747551392, 17747552544, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('98', 'w13', 'scale'): (144, 'e0bfaf2bd381eb720adef8697593324e56e22a97916d73a32d4da2d12253b0fc', 8984168544, 8984020128, 8984020272, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('98', 'w13', 'amax'): (4, 'c888c8ffa8154d46719c8e3f9f92c9282c32f61df253a79ad5cae51b40cada6d', 691656, 543240, 543244, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('98', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('98', 'w2', 'packed'): (576, '06fae6f94f9f5cc3d772a66216e681286dcfa73eee1930b808ea2ae5e31ff4d1', 17957382240, 17957233824, 17957234400, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('98', 'w2', 'scale'): (72, '0cfb8d3a3ca1c94f357d41002eebda6dc8a2116c57d3b5b1f4d296c446ce6c50', 9010378848, 9010230432, 9010230504, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('98', 'w2', 'amax'): (4, '0def9d4c46e148d2f94408363609b6b7fef032e19a38ef82ca1d04073994b64a', 692172, 543756, 543760, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('98', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('99', 'w13', 'packed'): (1152, '7a8ffadb22704c3b978116e4db4e81fc3e8ce81d7f0cde852b63c2a1480b6838', 17750354016, 17750205600, 17750206752, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('99', 'w13', 'scale'): (144, '92e091def1d18e9bf52a2b67fee31401e2ba38ccd886468b67b36c518d016c8e', 8984500320, 8984351904, 8984352048, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('99', 'w13', 'amax'): (4, '38fd6cbb9f21c27a595dd51047445223c812fa6b973c00343e24328c0f2312fb', 691660, 543244, 543248, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('99', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('99', 'w2', 'packed'): (576, '640277aa2e26944136ef729bd6f8d7cb5893f4e6a6f80a4784c8cf568f4fb306', 17958709344, 17958560928, 17958561504, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('99', 'w2', 'scale'): (72, '3bb78fe12c15dd45b31f3e67e3aca668eb552de7ed5923e2c7b5a7e783614ffe', 9010544736, 9010396320, 9010396392, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('99', 'w2', 'amax'): (4, 'a5107bdb700445f4ce9154b9ed4b7c78f41e71042db5affc3ffdb7ea099dde2d', 692176, 543760, 543764, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('99', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('100', 'w13', 'packed'): (1152, 'e53f820a27c43708b54d71b0fe9a191ee36e6a621d3417f6e3ef5a89fad4dafe', 17753008224, 17752859808, 17752860960, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('100', 'w13', 'scale'): (144, '52c43f758ee5cee4c9cca894117425fcab3938b6993f47ac1dd8196b73f54dda', 8984832096, 8984683680, 8984683824, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('100', 'w13', 'amax'): (4, 'f1bac1571eb8aed021784db30268a59573509c67f2264a338e7fde85637bcb99', 691664, 543248, 543252, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('100', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('100', 'w2', 'packed'): (576, '94e05787dbbecbaede7bcc5e0172ad4a0f01aea8beda8d530509bcd218f74963', 17960036448, 17959888032, 17959888608, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('100', 'w2', 'scale'): (72, 'e10b7ccbb824c5bff37cf7cb311ba13b100e46f114bd5beaf98f7e326e629841', 9010710624, 9010562208, 9010562280, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('100', 'w2', 'amax'): (4, '85abe622bc7852921cf815a6848b7a430ef64cc4c87b428b4cf90ab9d26df9b9', 692180, 543764, 543768, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('100', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('101', 'w13', 'packed'): (1152, '6c8fcd113e7b18db8d886ac18bfcbcace0aa32111bfb9cf9fb73859ac07cfdb2', 17755662432, 17755514016, 17755515168, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('101', 'w13', 'scale'): (144, '909c6f203b1fcdd269f084d85d27c812c09e4f38b9593ef79c1f76d6a4653c4c', 8985163872, 8985015456, 8985015600, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('101', 'w13', 'amax'): (4, 'efa60daca5d0f7b9a3caa554dbcf738da9ae7036cd7d138813c5bfc415134ec7', 691668, 543252, 543256, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('101', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('101', 'w2', 'packed'): (576, '1b6495f8b8aba1c7ed439ccf76cb1c46d77a1e70751601c7bf5d665723b826a3', 17961363552, 17961215136, 17961215712, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('101', 'w2', 'scale'): (72, 'b57f4297eda2a2844e46b187a7ea478a8348bebdccaf6994623b17fb77f79779', 9010876512, 9010728096, 9010728168, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('101', 'w2', 'amax'): (4, '548e14779a3f2d3de430a464244c6edb1c000a02a04d0f03ea7a027348a71673', 692184, 543768, 543772, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('101', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('102', 'w13', 'packed'): (1152, '234167b31caf888a5d66fc845491715e2d772dc30d699096abaf49bf87206066', 17758316640, 17758168224, 17758169376, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('102', 'w13', 'scale'): (144, 'c7d13c8562e2bf28416bf7a521a7973e4e03f4885d7b6581cb97fd8b9be51144', 8985495648, 8985347232, 8985347376, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('102', 'w13', 'amax'): (4, '4f9fe79d09d3fb97d1e74ea0e750d6795bf1399e8c8130897005355b547d2c8e', 691672, 543256, 543260, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('102', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('102', 'w2', 'packed'): (576, '30c7db3a2545e33dd301d18a8d38697d61fee212745d19cf9dbbcc807f1a9db9', 17962690656, 17962542240, 17962542816, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('102', 'w2', 'scale'): (72, 'cd7f7f55d7c851882af7b6c833a2ae8503cd459b7cbf773cf0d2dfc55df3382f', 9011042400, 9010893984, 9010894056, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('102', 'w2', 'amax'): (4, '73a853e0016368d750c5f131cf3ffdc2a21c2792c6613cb711c6eec09336a53b', 692188, 543772, 543776, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('102', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('103', 'w13', 'packed'): (1152, 'f59c4560ced9d0d099d24382c8ecc6bed583588a9c412524cbf4ed377874a618', 17760970848, 17760822432, 17760823584, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('103', 'w13', 'scale'): (144, '113e50c770638d58634178702ed8e5e9391c651a1bc014252913336e9f11e829', 8985827424, 8985679008, 8985679152, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('103', 'w13', 'amax'): (4, 'ebd545b0d7b11e54c9bc2e5c341440917742cc2ab852f56a3d9ff16bf3ff2e4c', 691676, 543260, 543264, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('103', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('103', 'w2', 'packed'): (576, 'bf5748882be4407d14ec6b7903f3cb9898f53043a10d04cd2270e1991e1b36fb', 17964017760, 17963869344, 17963869920, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('103', 'w2', 'scale'): (72, '68fdaf4812f019ac57c3c95d771187efabe3eaacdc3f5437efd655f390a74d6f', 9011208288, 9011059872, 9011059944, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('103', 'w2', 'amax'): (4, '7334967a630e62d5185338d1d5785693fcedd942d09fd58c68e8a72b1646485c', 692192, 543776, 543780, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('103', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('104', 'w13', 'packed'): (1152, '9af0cff6472d535e4c8c3bdbf10c97bb33ff20129db53a6ff87304501e79a230', 17763625056, 17763476640, 17763477792, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('104', 'w13', 'scale'): (144, '7b5f419a6bc78050353c5758c4d86d14cef7a6aff8042408d45838fda462871b', 8986159200, 8986010784, 8986010928, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('104', 'w13', 'amax'): (4, '0ad936cb9c4db496fe68e73dc8be9b2981d0186dfb5978d8585b044fbd7436f1', 691680, 543264, 543268, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('104', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('104', 'w2', 'packed'): (576, '802304293d6e934968f97cd40aefa93046b008f18aa1e1e5b17cd74d7fcdb91b', 17965344864, 17965196448, 17965197024, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('104', 'w2', 'scale'): (72, '728d18c2ef2613ac2568eea9ada44fc69153e144985699542fd5be9ea270dcc2', 9011374176, 9011225760, 9011225832, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('104', 'w2', 'amax'): (4, '7434d81d92874eefb82339e0998c08c2a49da331e1de59a6ccc0957303fde353', 692196, 543780, 543784, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('104', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('105', 'w13', 'packed'): (1152, 'de79868b6e524a93695ba664c9ac63323d8e6effe8626edf61c56db12abb4c4f', 17766279264, 17766130848, 17766132000, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('105', 'w13', 'scale'): (144, 'ff27c46f4c5e35bfdb5a7c9896ea44586b32c725484329f159ce5acd833b83b4', 8986490976, 8986342560, 8986342704, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('105', 'w13', 'amax'): (4, '17ec7be3b51a7241d42b1571a3456fb8c67dafa6a6b7206982aa1bdd22186435', 691684, 543268, 543272, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('105', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('105', 'w2', 'packed'): (576, '3292e19903f1443031d8f8275b571dabff016117efcd9f2a93d566283ee28fd7', 17966671968, 17966523552, 17966524128, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('105', 'w2', 'scale'): (72, 'ba88220e60bf23f8582af3cc790d2053e35e335f18404eab48c569af226d0a23', 9011540064, 9011391648, 9011391720, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('105', 'w2', 'amax'): (4, '0a8338d9ea3c3c9e473342690bdb88477e93cd0abd0fa9757161774177f39edd', 692200, 543784, 543788, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('105', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('106', 'w13', 'packed'): (1152, '014651c731aa1c0b4c3aac8d99917f7d2d6f7872c60c88d3b7b5fce1b4249304', 17768933472, 17768785056, 17768786208, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('106', 'w13', 'scale'): (144, 'e45974e8eb9b0c1123c497b4c61be15b0cf4c4262a607b9d7b29b22d0332b178', 8986822752, 8986674336, 8986674480, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('106', 'w13', 'amax'): (4, '4284d5aa40169a5cfed5fd9d4230e6d9f7ee7fd63adf0e02d074a2660498e336', 691688, 543272, 543276, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('106', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('106', 'w2', 'packed'): (576, '212498dce891620850f6369676dcb8cbe5a97dca8b954402aaac6a24d4a7d1d4', 17967999072, 17967850656, 17967851232, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('106', 'w2', 'scale'): (72, '1a70cdae4a866c6c5b047c3c148f961d6d02cd3e26cb01a1827dc74c3cca94fc', 9011705952, 9011557536, 9011557608, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('106', 'w2', 'amax'): (4, 'dfe8ee186f63825fb2e5cad3f8baeeb6aef493c17df1b41f09d9e064fc803599', 692204, 543788, 543792, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('106', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('107', 'w13', 'packed'): (1152, '234007cf665d6af60e6a5fda0a945db23d6d5f44abc94dbd93f3cee4eb5db5ea', 17771587680, 17771439264, 17771440416, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('107', 'w13', 'scale'): (144, 'a7deca4cc4686b857e2f91b89f43a1635853557adf9253ed92b19f8895a61fe8', 8987154528, 8987006112, 8987006256, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('107', 'w13', 'amax'): (4, '0602c936096dd205b78a8396d162e542613dfb0f3e41370a53b4cceed76b82cb', 691692, 543276, 543280, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('107', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('107', 'w2', 'packed'): (576, '0e4c32fb2f1956b040c54027cfded53134f52394c4260f5cd30540540feb053e', 17969326176, 17969177760, 17969178336, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('107', 'w2', 'scale'): (72, 'ee79562a2a4c98068b873d055a64348d4ee02a5a53f7f85be8da850122545321', 9011871840, 9011723424, 9011723496, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('107', 'w2', 'amax'): (4, '93c6eac4d1ab132337e048f176b82b63b4ba1abf5a6a9813ea75487d14f94df1', 692208, 543792, 543796, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('107', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('108', 'w13', 'packed'): (1152, '01a85ee14f5bb8f72c7771d1054a5e58e35fb1cf356446df63eae915f60a33bb', 17774241888, 17774093472, 17774094624, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('108', 'w13', 'scale'): (144, 'c37a19c76cf26bdd58e4473673845fdd6172816706b9642faa1bc3107d08845b', 8987486304, 8987337888, 8987338032, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('108', 'w13', 'amax'): (4, '9dfe584353619c85db1c9e62236c4578eefb520ebc10236d36c98274a942ab6e', 691696, 543280, 543284, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('108', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('108', 'w2', 'packed'): (576, 'b5f6773dae114c396fb33a46863105608fa95f7e5a1b483833ec678771217245', 17970653280, 17970504864, 17970505440, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('108', 'w2', 'scale'): (72, 'e20dc6f322c5121c8d7666735de8355de318147a2367a1284ae97ba3b5353104', 9012037728, 9011889312, 9011889384, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('108', 'w2', 'amax'): (4, 'f764e1d65ef7611b7ba5462daa3f0ab2a9fb72b162fc0ee99cb4d29f0ec96ddd', 692212, 543796, 543800, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('108', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('109', 'w13', 'packed'): (1152, '64280e775087486e3b653aef09154fdcf282bf67c2e22f8e3434e90f3688f831', 17776896096, 17776747680, 17776748832, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('109', 'w13', 'scale'): (144, 'abde204f2bdf25d4ae853674e136af5a74c1944f7e14f94b36273aa679986060', 8987818080, 8987669664, 8987669808, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('109', 'w13', 'amax'): (4, '1ff9eba45eb2ea68817a3f8e87f1ae5512175090c421c4f6a19cfc68ea5da98c', 691700, 543284, 543288, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('109', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('109', 'w2', 'packed'): (576, '8fb5b4d4f85fe187a80b71f8ce82c7cdea21cbc53e7969f6434978d46cb0bd33', 17971980384, 17971831968, 17971832544, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('109', 'w2', 'scale'): (72, 'b6766ccf1ca879c15fd7d82a92a617a701defaaf5a832e7a9eb78cb66be72553', 9012203616, 9012055200, 9012055272, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('109', 'w2', 'amax'): (4, 'f0b14029ce3623bf1277d6000dfe7b1f0820913dc69e6742bf0f56ab95685893', 692216, 543800, 543804, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('109', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('110', 'w13', 'packed'): (1152, '22199df8714783bb01dac9e77e9b7ec2062bf435b32e5ecaeb47a5a1f094e1db', 17779550304, 17779401888, 17779403040, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('110', 'w13', 'scale'): (144, '97f776599040ed351b5ecd1966df9976b7f69e9e65b7eec7e246715d05be1d69', 8988149856, 8988001440, 8988001584, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('110', 'w13', 'amax'): (4, 'f40ef1cb93092f9075e09fe99409efd85fc085b06a09519ffe9f6794c0f0f56b', 691704, 543288, 543292, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('110', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('110', 'w2', 'packed'): (576, '163a38aa6c37fbf041503e99b2e55fa63c274b57b2bf0dd3872733422ac86531', 17973307488, 17973159072, 17973159648, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('110', 'w2', 'scale'): (72, '18ce750ed92fceb3c40113d20e9702fb5c2477c1c85d2f1d834ae848151c15d5', 9012369504, 9012221088, 9012221160, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('110', 'w2', 'amax'): (4, '379b7bb5c1dbfc7a5884818383c7f5b00b4bc1bbb54f5d58c38a7d02d901095d', 692220, 543804, 543808, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('110', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('111', 'w13', 'packed'): (1152, '3e5a2f5734607c9627eb2c2c3134303fcd0a69d8fa21f3e8dd95e9a4716c0cdf', 17782204512, 17782056096, 17782057248, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('111', 'w13', 'scale'): (144, '05a15ed4e3003cd11da6a976c3c73bd8745652decbc0de35e5bf22d635f69c89', 8988481632, 8988333216, 8988333360, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('111', 'w13', 'amax'): (4, '15707f4b9c9e95e15fbcf2f7dad5e2c71b59b2b8df014bd42ea088b7b6003121', 691708, 543292, 543296, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('111', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('111', 'w2', 'packed'): (576, '9ab2d46738fed8fa557d72bf6bfb490dcc5161ff1e8381f69ebfda8f6eb7f771', 17974634592, 17974486176, 17974486752, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('111', 'w2', 'scale'): (72, 'd811a8ea88b015f144540e7de3d7db718afb87174d9cd0559abe6a6a16a82562', 9012535392, 9012386976, 9012387048, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('111', 'w2', 'amax'): (4, '8c679456e4b9679fa54cea1d21ba342ede87bc515e0f6051a0c8c7d9991ae757', 692224, 543808, 543812, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('111', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('112', 'w13', 'packed'): (1152, 'f251bf7b6cbb1a52720336b814a319083668bd7df14d658522eb786e1d31e12c', 17784858720, 17784710304, 17784711456, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('112', 'w13', 'scale'): (144, 'e4407827e6d8d7545fa52a424f9e0b3a77af5df5fbe5aef9f25a952f02e39643', 8988813408, 8988664992, 8988665136, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('112', 'w13', 'amax'): (4, '9165589a6914c15d1f5794edc26f2503f27a08e1f8f4355e56f9872b0f20fab6', 691712, 543296, 543300, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('112', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('112', 'w2', 'packed'): (576, '49d0f3135f8b37af942a8bcdeb13cac1a644358f7a1411a43caaa7ae6bf7900f', 17975961696, 17975813280, 17975813856, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('112', 'w2', 'scale'): (72, '408c7294bfb88d45f188139ddc5d5af66de0f73664a5bbaab717adeb85c3b1cf', 9012701280, 9012552864, 9012552936, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('112', 'w2', 'amax'): (4, '873096e6f6679b70d09e51b2b83ef10a3505627e00f9d6f959dce1cecf25edbb', 692228, 543812, 543816, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('112', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('113', 'w13', 'packed'): (1152, 'b8dc068f019eaec6fde9170cad5c53ccd089a7acbcb380160878861812336d03', 17787512928, 17787364512, 17787365664, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('113', 'w13', 'scale'): (144, 'ca711f74e59cd9c649158cd414150a9390cecc6a97d29664972d4a9901ccbaa0', 8989145184, 8988996768, 8988996912, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('113', 'w13', 'amax'): (4, '1faa4a99d28ada2311a6d3a183d5ec852ba38164dafbbe81bc6f5661c861106d', 691716, 543300, 543304, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('113', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('113', 'w2', 'packed'): (576, '8894ebf48bcab7b035148c7937e4e03b678bf5e5902830458fb5c25734d9e868', 17977288800, 17977140384, 17977140960, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('113', 'w2', 'scale'): (72, 'a2b5d9fb872d197a892bf7019e0fafe79f0633375d22c18793aafd14a438b864', 9012867168, 9012718752, 9012718824, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('113', 'w2', 'amax'): (4, 'eb881dd07d1b405f6a95409f913b8024f82057af5263279268cc47ffb43dd21c', 692232, 543816, 543820, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('113', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('114', 'w13', 'packed'): (1152, '9180fb7c454bc7500e5291e97980c86ab44f65286e03ba67ec5047f812455b0a', 17790167136, 17790018720, 17790019872, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('114', 'w13', 'scale'): (144, 'fb82c984da2db81259b7ae7f22c48fb3856633415b89b8040a9a84820e27854c', 8989476960, 8989328544, 8989328688, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('114', 'w13', 'amax'): (4, 'bfb996171629267991022f94b14daea9ef640a4a315422c2107392aee9a76c1b', 691720, 543304, 543308, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('114', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('114', 'w2', 'packed'): (576, '389455474966492a25d924d2ac0c84863d48313c75c1a65637d4edf9a460d683', 17978615904, 17978467488, 17978468064, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('114', 'w2', 'scale'): (72, '74393453ef7a667b65de8f1306b24a02f77f542526c76337f8df3e8332d5edda', 9013033056, 9012884640, 9012884712, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('114', 'w2', 'amax'): (4, '874ebc719ce70a86cf6b92a3c5a183160524fd426dd5f549462f0f5214cb559f', 692236, 543820, 543824, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('114', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('115', 'w13', 'packed'): (1152, 'e8e24926c2db964d49a0b8c1b0d1bc000d146d2999dd0b167229b918c233bd16', 17792821344, 17792672928, 17792674080, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('115', 'w13', 'scale'): (144, 'f8a5bd9d1ee7f84947a2d81e07ba49a17e0a2b3c8b34a68b6e7943df2d2b8799', 8989808736, 8989660320, 8989660464, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('115', 'w13', 'amax'): (4, '86318ceb5e102d3dff7c1f6553303555becabe9bcd8390a2900134d030e9f274', 691724, 543308, 543312, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('115', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('115', 'w2', 'packed'): (576, '766416dae008c8ac34be49af8ed6495eff47197c4df52934bef1dbe2a5d8d5c1', 17979943008, 17979794592, 17979795168, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('115', 'w2', 'scale'): (72, '37b2de9dee5bbad3a55e4211a7b1b654ba0a046f0b87faeaf5a3b834930ac9ce', 9013198944, 9013050528, 9013050600, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('115', 'w2', 'amax'): (4, '707bae82cc888f8c885a04aa7e42bb509580a7678d365ab1e93b57bf8a7caae4', 692240, 543824, 543828, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('115', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('116', 'w13', 'packed'): (1152, 'b882184e9541ef8efe656cecfc642737f8dbbe72fc1382f0870876927d525902', 17795475552, 17795327136, 17795328288, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('116', 'w13', 'scale'): (144, 'f9a13a9461874908b561a9f6a67b986480a8148a49b099ff1520fed9025bb9d0', 8990140512, 8989992096, 8989992240, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('116', 'w13', 'amax'): (4, '614fa34ec7e0cef88f3c986c82dc7a7326d04b8076d40cdc531c5b28f4e3dde9', 691728, 543312, 543316, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('116', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('116', 'w2', 'packed'): (576, '063943a46c6b92afe92629933d8f1b6efb4836f1b7d8acb71bc30f9ac2f85514', 17981270112, 17981121696, 17981122272, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('116', 'w2', 'scale'): (72, '789c8148ac196761dd1658d58251f33e0d5af82639a7d10012e3e1dc422a46c1', 9013364832, 9013216416, 9013216488, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('116', 'w2', 'amax'): (4, 'bf830ee39bfc3dc0f447038551f47567f8aed452794e9a61e41d00de4ff7f18f', 692244, 543828, 543832, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('116', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('117', 'w13', 'packed'): (1152, 'd55965e525e499666660348362dd6bc869daa6c4e41c1f0cef6ed720dee503d5', 17798129760, 17797981344, 17797982496, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('117', 'w13', 'scale'): (144, '6d5820c44991d3e8c2ec2afd94ee76cb1ca04ee54b8c1e3222a1c591a0555e7b', 8990472288, 8990323872, 8990324016, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('117', 'w13', 'amax'): (4, '46b21614a2bc37cf5a3f26a5e7104450497708c24d1dca79c3c9adfae8ea1ef2', 691732, 543316, 543320, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('117', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('117', 'w2', 'packed'): (576, '23eeb8b363227047cce18e32a2a50bd783e68d5b857674691c451769c35771ac', 17982597216, 17982448800, 17982449376, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('117', 'w2', 'scale'): (72, '99f5320d89e1ee10fcf66d7c5365dd9baeeb4443ddf14e94709ae8c104199856', 9013530720, 9013382304, 9013382376, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('117', 'w2', 'amax'): (4, '7ce485012fcb37a2449e17b9d0ad7c51bcc07b29c47f236c0ee0776bc3559a0b', 692248, 543832, 543836, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('117', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('118', 'w13', 'packed'): (1152, '1d39480ace5454f558ddf01ec4098e42e326abb3d7e9e05347de1c42cf47dfeb', 17800783968, 17800635552, 17800636704, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('118', 'w13', 'scale'): (144, '2b3f90584458ff009e7108d486662068c3abd49939febb0c90e38c8af2837840', 8990804064, 8990655648, 8990655792, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('118', 'w13', 'amax'): (4, '3a4db6d3c0b6586d712f87c11e173f2a588a7121919d1de5bfbbce64fcf09e9b', 691736, 543320, 543324, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('118', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('118', 'w2', 'packed'): (576, 'bc1bd76ea5504a714c290dc3d8eb28ac97efddfa7958fe6920d7697801f4f805', 17983924320, 17983775904, 17983776480, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('118', 'w2', 'scale'): (72, 'b1c78802da01d2ac3cd21e348595f7b0f7abf7c114b63c4790f2a063d7f3960c', 9013696608, 9013548192, 9013548264, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('118', 'w2', 'amax'): (4, '59ddbacf528be909e3cb2ffc3277a7afff30fadf19eb77d336e843dc33d621dd', 692252, 543836, 543840, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('118', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('119', 'w13', 'packed'): (1152, '858f3aa80bca4c9b5317469eb4d873df0ca76293afd1ab56d98ab72867264c48', 17803438176, 17803289760, 17803290912, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('119', 'w13', 'scale'): (144, '3dc73dccd13a46a38a72455510775a6cf4fd424dcc7fe10ec7ab0389b6cfd53c', 8991135840, 8990987424, 8990987568, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('119', 'w13', 'amax'): (4, '0ee259909bdfb85a642d65910deeedcbe3a4d3d39befad8ac2cd05b4dd8ea8c1', 691740, 543324, 543328, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('119', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('119', 'w2', 'packed'): (576, 'b9c67d6bac7e72c842a35a90b2a6027d56dfb044e2237350f29b7ef4161544bd', 17985251424, 17985103008, 17985103584, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('119', 'w2', 'scale'): (72, 'c1c5eab27f9a93df1142aa018d3e934a8799e2989acf0fc2a864d4d36056d598', 9013862496, 9013714080, 9013714152, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('119', 'w2', 'amax'): (4, '3b57f5c575b34669d4bd053cc242fd78137dc9b37977e7220ef1f99156ea0bf1', 692256, 543840, 543844, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('119', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('120', 'w13', 'packed'): (1152, '6b52948f04c2b7fa49be37738da0612edbbbed146585f767c04c7b53c2337f6b', 17806092384, 17805943968, 17805945120, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('120', 'w13', 'scale'): (144, 'e95b643641c6904bfb79081b834194801d8ca7b6be02443c75f67666ad9b4bec', 8991467616, 8991319200, 8991319344, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('120', 'w13', 'amax'): (4, '24559d0bbce1d78366583f6662d3d8e56e5586fe043b3a8f9f83169b0bde0726', 691744, 543328, 543332, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('120', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('120', 'w2', 'packed'): (576, '178f6bf3f3c5316d27d3a1ac86b858be9c961f8ee9598d2b6b4a84f9d0823943', 17986578528, 17986430112, 17986430688, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('120', 'w2', 'scale'): (72, '7dfb9dd33b9b02d1e1d9e4653886ca0efa64318defff12cb1132afe1b2ae538c', 9014028384, 9013879968, 9013880040, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('120', 'w2', 'amax'): (4, '25471717231974916e7252a5fe0abcbae0140eab31e8a117c2c324e82983e740', 692260, 543844, 543848, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('120', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('121', 'w13', 'packed'): (1152, 'c9ebd526a98676208c882121c4b7ac013c932fa002fa45a072a9494ea9d522c0', 17808746592, 17808598176, 17808599328, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('121', 'w13', 'scale'): (144, 'f71e90bf330622ae9b1f3fd93e76c02d333a713417425dbb4485f8ce84caab66', 8991799392, 8991650976, 8991651120, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('121', 'w13', 'amax'): (4, 'b4f679d316081379391faeb95184b2322449d7f112eb10cfe8daf91cd5ce417d', 691748, 543332, 543336, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('121', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('121', 'w2', 'packed'): (576, '6f1ff9fe7d844c5d731d8d6ac97f1dc3090e11a04e93fae47a5384582779c8eb', 17987905632, 17987757216, 17987757792, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('121', 'w2', 'scale'): (72, '47814f7904224c4afe98bebf832249f9005bc447b87e5470ab298cee23d00027', 9014194272, 9014045856, 9014045928, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('121', 'w2', 'amax'): (4, 'ae57ff69d5375d60b386aecca7084bfa0a40e4b69bce831b6d87e90bf6972331', 692264, 543848, 543852, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('121', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('122', 'w13', 'packed'): (1152, 'c3df311db81ff9ccee082bbefbd2e1368f898102f638703d7d620609686fbb07', 17811400800, 17811252384, 17811253536, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('122', 'w13', 'scale'): (144, '003d9ad6c0fa092ae329eeccfe2951e6a2e920715e5f378f1b18fe59b5e66b25', 8992131168, 8991982752, 8991982896, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('122', 'w13', 'amax'): (4, 'eb82744f4abfb4941a95c3d2f4c1973f9946f7352e1027ed96db87187b6ddfd8', 691752, 543336, 543340, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('122', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('122', 'w2', 'packed'): (576, '3e9dc6dbf137b34c473ebe6ad3e9505118671f3e25f0018dbf0c1bcf24b89e17', 17989232736, 17989084320, 17989084896, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('122', 'w2', 'scale'): (72, 'f0418040a05e95d14bbf726fe2b7a96a5d179ae450799505ef9a41d287f21e4e', 9014360160, 9014211744, 9014211816, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('122', 'w2', 'amax'): (4, '12004aee799a615170728e0e36db873395e306ca749bfbcac6060b505bb51625', 692268, 543852, 543856, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('122', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('123', 'w13', 'packed'): (1152, '3e60b3440448ddc44b9db999eac5ec1c5449e7ad31c9707fa1e64a5bf4cf1e8b', 17814055008, 17813906592, 17813907744, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('123', 'w13', 'scale'): (144, '31521a6791f8917b4c530642097de09fdeacc4ca1ec93c734a8f9f75ea450743', 8992462944, 8992314528, 8992314672, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('123', 'w13', 'amax'): (4, 'a5c164253229ac5f6e2b6644472beacdc588c304895b11f2a29ec7ff97aeded4', 691756, 543340, 543344, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('123', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('123', 'w2', 'packed'): (576, '3569efbf6704ef2231fb9cb03b385b02ccc074e7421e906a535783ad6f8d0aea', 17990559840, 17990411424, 17990412000, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('123', 'w2', 'scale'): (72, '33d2ae96fa297f957e92d1b760934cd98f9af33f6cc3bc01403ab4b51cd1ee8a', 9014526048, 9014377632, 9014377704, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('123', 'w2', 'amax'): (4, '150d68b13f803091af6c467542a576b9aea6e7d31deed728ba0ac9f8a69aa249', 692272, 543856, 543860, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('123', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('124', 'w13', 'packed'): (1152, '943af95d57c652fafe1922431ced21de0254dff8157aac2a2c7fac36f9d6f5b1', 17816709216, 17816560800, 17816561952, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('124', 'w13', 'scale'): (144, '7782783a1fe3c1443cb1612d8830d6c58e125f9ad7b48986eaf26487d303c4d3', 8992794720, 8992646304, 8992646448, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('124', 'w13', 'amax'): (4, 'e47f06ee7580a614826e9cb7bd5fc0473c1588ab2fb9d02d5a96a5a60d66afa9', 691760, 543344, 543348, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('124', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('124', 'w2', 'packed'): (576, 'a2b5ff583e92885b17a1da2b32a7fd502d1445ff6d18774c699bf53e3c8dd3f6', 17991886944, 17991738528, 17991739104, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('124', 'w2', 'scale'): (72, '1216f019d1284f2ae328b23c4cc0efab19141aa7215a4257faf8a3ec88941c82', 9014691936, 9014543520, 9014543592, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('124', 'w2', 'amax'): (4, 'ba8f19ce0e394335ba995fc562d24f6245bcb56e692ee5550c3ac1ae0e9c31f8', 692276, 543860, 543864, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('124', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('125', 'w13', 'packed'): (1152, 'af5fd31d166c42a4eb8f5efd18ea1c42cfacfbe44a39ff5b644d65e112097733', 17819363424, 17819215008, 17819216160, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('125', 'w13', 'scale'): (144, '094d96bbb339e1aef15059ea385bb291f830037ba49840190812dcc7a6b72cb3', 8993126496, 8992978080, 8992978224, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('125', 'w13', 'amax'): (4, '7dd974844bb3f25fac0efbeaf78f4cad9f905801b08c67c5d6bda58233bd6b90', 691764, 543348, 543352, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('125', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('125', 'w2', 'packed'): (576, '33ce7b341233bcf3dbd4f38c0d7ff82c17f8b1278c501a27d9c10a187255094a', 17993214048, 17993065632, 17993066208, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('125', 'w2', 'scale'): (72, '1864e64cafeee2c21959c54610ec617d2d931a711fc14d882ae84dc17a1e613e', 9014857824, 9014709408, 9014709480, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('125', 'w2', 'amax'): (4, 'd06063707332b7e7aab989cf905722800d5726faf1232bdcd3520b03315a7a9a', 692280, 543864, 543868, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('125', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('126', 'w13', 'packed'): (1152, '12d09afc302fe5ee8fd841761b217b52f613639ce7fa03b30f60ea589b9c7f7e', 17822017632, 17821869216, 17821870368, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('126', 'w13', 'scale'): (144, '048f1f4bbaa3412cb75a72ae0f5e22b2868bbf0e83319a9c2329f108e4512b77', 8993458272, 8993309856, 8993310000, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('126', 'w13', 'amax'): (4, '446fc5c1612ece29da21a347d8c65df28f392d3e627a3e1e9f68de68a795af5a', 691768, 543352, 543356, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('126', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('126', 'w2', 'packed'): (576, 'cbd7b70be7751fb0ab491271cb507671351832e16a6822207ce7dc1cd5436f4e', 17994541152, 17994392736, 17994393312, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('126', 'w2', 'scale'): (72, 'a4b40d181b27973985d38e3a3571274972deb1c340c2b47f5ee0131e4c21b42a', 9015023712, 9014875296, 9014875368, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('126', 'w2', 'amax'): (4, 'ee97524b4f195e54e9f07ec2635c7adbafc487dd7901fb36dcc155eea517114c', 692284, 543868, 543872, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('126', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),
    ('127', 'w13', 'packed'): (1152, 'ac457b80801d5e6ae29048c06ed8c223e822b8dab311a5eb98a6e10c4fa9a4e2', 17824671840, 17824523424, 17824524576, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [2304, 1152]),
    ('127', 'w13', 'scale'): (144, 'a7bb9f3d609ea4d45d01096e09fb9fcdab33eb127f35146ead6827e9936ae1b4', 8993790048, 8993641632, 8993641776, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'U8', [2304, 144]),
    ('127', 'w13', 'amax'): (4, '977e8d0e2be685f7e449f45bba29bbdf597ab27d8231ed4bf039736395703a93', 691772, 543356, 543360, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', []),
    ('127', 'w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', []),
    ('127', 'w2', 'packed'): (576, '5f29856b9e493daaa7ceb823d2eb7b4dc4b3ea084473e8381a4d8c2b797ff832', 17995868256, 17995719840, 17995720416, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [2304, 576]),
    ('127', 'w2', 'scale'): (72, 'd1ae515e72358b436d258ef7eed6db297b7953c44433c03e3151ff4c5d2458d6', 9015189600, 9015041184, 9015041256, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'U8', [2304, 72]),
    ('127', 'w2', 'amax'): (4, '601699064c4f0fef53107e4726f025b5284b93ddd43dd7c3b299127b15967c7e', 692288, 543872, 543876, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', []),
    ('127', 'w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', []),}

FROZEN_OUTPUTS = {
    ('0', 'w13'): ((1, 2304), 'b37148f9400b301eb1f63db4e3a8352ebbabc18293025151bf57f6dd30c2ce4d', 2304, True),
    ('0', 'w2'): ((1, 1152), '502e51692c72f466d86c5f24a2739f8dc3520cbc9d4dbe23fd352e8098a51a06', 1152, True),
    ('1', 'w13'): ((1, 2304), 'a1a95da683e41ac721016cf434e222f2386acdd5db3268ea76977d536cfc9c02', 2304, True),
    ('1', 'w2'): ((1, 1152), '63ee5fa23c1db05caa3aabea27a2c2aa1771d726d13cdb8f1df544dd1d6e524f', 1152, True),
    ('2', 'w13'): ((1, 2304), '476de3658f4429362cca2bca79618f76c30aa5178a097c47fb5b68844cfff4bd', 2304, True),
    ('2', 'w2'): ((1, 1152), 'a0705235fefade242afff8d729b97104f368851db785bdbc9893614061382b81', 1152, True),
    ('3', 'w13'): ((1, 2304), '25634eaf7abd92ef0a1bfd8848d8d52716da5b1fffe0fe6aec1a1ea081cee630', 2304, True),
    ('3', 'w2'): ((1, 1152), '24dce3845b0b0f51d643cc40b2dc7deb14598f91088e02bfc47b884fdfa12d8f', 1152, True),
    ('4', 'w13'): ((1, 2304), '77219f3805d4fd2d34f3a3138806af8ebb01d7381044e5878618b444fb48f3c8', 2304, True),
    ('4', 'w2'): ((1, 1152), '8afc9a8e5dfd77d6591e08a931d632df10f26b4296f7aa31a29c82d61c3ed8a6', 1152, True),
    ('5', 'w13'): ((1, 2304), '2f619675e3fe16e2e6be099936eeb70399e9de4d770cd4ddf4db4815fe1ecdf5', 2304, True),
    ('5', 'w2'): ((1, 1152), 'c6952e06010c6f5b24411c99ebcdd150016fb6bada47cf1801f3098c6d1757db', 1152, True),
    ('6', 'w13'): ((1, 2304), 'd585eb02d0194938a459cd3d5fe60fbcb0d3b63c386405a75019f38206812b24', 2304, True),
    ('6', 'w2'): ((1, 1152), '51683f8d492715240ddaaa72d92c35b438bf2b4f4792dded691f77e239c7eedd', 1152, True),
    ('7', 'w13'): ((1, 2304), 'a730b14343fea47f932c9aeeb2c00ab9e79e242d1190e3ab884486091e7a0089', 2304, True),
    ('7', 'w2'): ((1, 1152), '9245dfc1dbb5e1db90bc3cadd1bb11ed29179febd267f33b745f5e093e7ad508', 1152, True),
    ('8', 'w13'): ((1, 2304), 'fab0d2c7cb7ff2647ccb48eb416c7a1d973319f47809b5a37dcf820a657791cf', 2304, True),
    ('8', 'w2'): ((1, 1152), '5ccb7c615abe9d57623db2d38f5d0f146fb1dd6b2677cfc1abcb78cb1d8c6592', 1152, True),
    ('9', 'w13'): ((1, 2304), '6fa5d284e9187b1ccd68245965e6344b1b0946176dab9fc8249fb6625b983f6b', 2304, True),
    ('9', 'w2'): ((1, 1152), 'd0ddcf8ff29ecb92b09a30c5828a7229f256c3307d41a1e28f6576ad84bcf146', 1152, True),
    ('10', 'w13'): ((1, 2304), 'b35f38168fff11cff963c162d75b01639b658aded23b18dd4d2c1ace6b77d844', 2304, True),
    ('10', 'w2'): ((1, 1152), '37dab7823fe07b398d14990c9de54041e48a5d146618d4a7c742e2fbde37bdef', 1152, True),
    ('11', 'w13'): ((1, 2304), 'd5a6e96aa1033429056f23cc239b23eb5d55373a10a1b89e6bb64ab9774aa437', 2304, True),
    ('11', 'w2'): ((1, 1152), 'bb82a5dd555cfb9489b25ba606ce22b7c3346d082717cf75f7e61521bc3dd620', 1152, True),
    ('12', 'w13'): ((1, 2304), '9ef41e67441b88e44e9cae54464efd103151b3ed2db4c5cc0707205d46449c14', 2304, True),
    ('12', 'w2'): ((1, 1152), 'b8fa36169bb4c904389303b26b98aed34a5fe9de3e3e8556b6d73a4a97eaff30', 1152, True),
    ('13', 'w13'): ((1, 2304), 'c5d95c274a11fea808214f1070c175bf175a8e7de3b951c98f384e933bcc32c8', 2304, True),
    ('13', 'w2'): ((1, 1152), '56ec4aa510e3adf927380eca56faa9a85c4c5cb67bb7f655f3ae9ab8186a7288', 1152, True),
    ('14', 'w13'): ((1, 2304), '446bf7c5b1e4873a0fc361c659e4aea5debe4c0191855d84244b36e5c318e7a5', 2304, True),
    ('14', 'w2'): ((1, 1152), '7a5af9cc8e3f620de114110098e81fb4665f9f13d28f4f065ed55355b585c288', 1152, True),
    ('15', 'w13'): ((1, 2304), '353cceac71630844ae930f34c0ddba5f602646f046c67f14779ee8e804c5c11d', 2304, True),
    ('15', 'w2'): ((1, 1152), 'e884ac47ef7aa5ea246ca09511f5c39f3f4aa205314589889f7385605b4c3d06', 1152, True),
    ('16', 'w13'): ((1, 2304), '069be3bcb2afc256e29a4d4d8e1e060009ff0c4ff869fda5ed8e8efcff007cba', 2304, True),
    ('16', 'w2'): ((1, 1152), 'f23c7ea190b1bd3dc33895e9f665ee44188b361cb41f611c7fe4a424650cbe14', 1152, True),
    ('17', 'w13'): ((1, 2304), 'f2d10c580f93be3c0085e33bbef24affb7efa805ec2d97618c4ce9733c3bebc6', 2304, True),
    ('17', 'w2'): ((1, 1152), '47d0ceddf0248e271d2605908cb053ca9ecd0652d216997fcfc1bcbda8206c72', 1152, True),
    ('18', 'w13'): ((1, 2304), '6fddbc57dafff471252ec1d2baa6e7999093e6a41d574a2b4ba38e13182f9dc1', 2304, True),
    ('18', 'w2'): ((1, 1152), '0cdd64e2ee9804ae80e73d2bce4f407a3a231a466b3f103bc88ee5aba7842aca', 1152, True),
    ('19', 'w13'): ((1, 2304), '47a2dfc8edb1f8975e6c1134bc6d0d6f92cd784c2eb3f303435ab3dda81b07e0', 2304, True),
    ('19', 'w2'): ((1, 1152), 'c7cc3e89b1c71ecce67acf4dab47bd4116415144ae90680141dde71cc5c26f36', 1152, True),
    ('20', 'w13'): ((1, 2304), 'c673569402b68de6f4f28532ec2eabc8d71c3a341f3787b59e0e17d31c2f9763', 2304, True),
    ('20', 'w2'): ((1, 1152), '2c76992f9d970594afcbffc939c03bdedae85a1626b9c533eb45adbcfeb1d8bc', 1152, True),
    ('21', 'w13'): ((1, 2304), 'f3eaf05cbeaa3fb09852e6b3aa3622b7deb6d22fec16ee6d898aa7522ea9b967', 2304, True),
    ('21', 'w2'): ((1, 1152), 'a31b9e25b3d27964c8d24f20094ec308b2e24a32f6251bab5aa55ab3744e881e', 1152, True),
    ('22', 'w13'): ((1, 2304), 'a0e90e8e040964168b16f4bb09197ccf1d8ebbc9aff1d28142993c50ec0a4e8c', 2304, True),
    ('22', 'w2'): ((1, 1152), 'f60df69be34d6aa34390962fe46c752f335b2fa89b8c614acf47325523e11d02', 1152, True),
    ('23', 'w13'): ((1, 2304), '1e283aed8e9ac9fda703ee845c5c85aec0413520f1425764049c362bdd723838', 2304, True),
    ('23', 'w2'): ((1, 1152), '13d3e888bf87d7f7dc4a81cfd69caa16f936a894752ae07347dd4bb148e48cf5', 1152, True),
    ('24', 'w13'): ((1, 2304), '82fbba5e1e5cf0ed8c9a599251fc09d439491125bd64624ca9cc34800e01ec22', 2304, True),
    ('24', 'w2'): ((1, 1152), 'fffa60ece71f8edcc6b09a4c779b1cdf945fffd7ce1322511a468b6e21bff66b', 1152, True),
    ('25', 'w13'): ((1, 2304), '8c0d67d613346a86c0e1d9e32de0fff0ae7134ea2125c946297b9d7cbc756473', 2304, True),
    ('25', 'w2'): ((1, 1152), '053cd7882e3058dae809cd5a7566af9de1c3cd6bbdbb4d48b8e6543127814c9a', 1152, True),
    ('26', 'w13'): ((1, 2304), 'f1dbff62d9090c6e1b414742f9a01ba06dc4ec971bba3738f581486de25562e1', 2304, True),
    ('26', 'w2'): ((1, 1152), '5f50e7c6d51fb1e3fe7bf822e1d22a2bba6fc742994f1d1cf04d36be3eec05a9', 1152, True),
    ('27', 'w13'): ((1, 2304), 'b0a04dd43135d320519976748eeaa6cfc974a346308e6b39c10c70f483996133', 2304, True),
    ('27', 'w2'): ((1, 1152), '5c732254bc49e5273af2e4337b0024311d4fd765b71692526cc3754af5312862', 1152, True),
    ('28', 'w13'): ((1, 2304), '92a02fb15b98d1dbd4cda6624fb0b8186235b8c1d7930d087bc7ca907e0c9c15', 2304, True),
    ('28', 'w2'): ((1, 1152), '552c198f928eb626d089db4ce6fa27696224e4d6139edf9b671554b3c7857043', 1152, True),
    ('29', 'w13'): ((1, 2304), 'a2c1b3da1cdc7a7ea63d08475732c9b9282c21ab83d6f6c4d680edf514d61cf2', 2304, True),
    ('29', 'w2'): ((1, 1152), '40b70f57f1fd58710aa327cbaa84195e6d26b4acd6709349e67697d948e15b67', 1152, True),
    ('30', 'w13'): ((1, 2304), '63666dde92d471c2720a20b9aedf6b69eeeb23d3c9f9b0c233e323dc0cbbf1d9', 2304, True),
    ('30', 'w2'): ((1, 1152), 'c41832e2c8b4e696a07086830b209dcd8cdc69943e84206622ff528d90413a70', 1152, True),
    ('31', 'w13'): ((1, 2304), '073f95fe4c8842d66b7302bb4812ab81a7c588c8f631dd14600041215158bcb6', 2304, True),
    ('31', 'w2'): ((1, 1152), 'c45d13769850ca58360045f805a6358ca002b847149b25aec6ed4a2bc08e3ab1', 1152, True),
    ('32', 'w13'): ((1, 2304), 'c5c748dacf1a0bc7082b598cc26c17f47962e8d2ccb27b040c8c8413f4d48aab', 2304, True),
    ('32', 'w2'): ((1, 1152), '76e32b8f753c8533a897c34d86ed131275898ac016d77529e1e6e3bc7e60e23c', 1152, True),
    ('33', 'w13'): ((1, 2304), 'ffc8b54649dfedb9a4fb6ec863325c53eba82d5c9726f04f25066233fecf95a9', 2304, True),
    ('33', 'w2'): ((1, 1152), 'db265646792d5915db5b5425e2c40d608928360dfe190ebaa3adf5452a1efcb2', 1152, True),
    ('34', 'w13'): ((1, 2304), 'd4bf092683cc21b9fe4ebd470376bbe4e675c4ec78310e3773df288cc5565c40', 2304, True),
    ('34', 'w2'): ((1, 1152), '973aab797e5bf21bb5a2163e0e9ac53339fd2e0b4f5f9ed1654a0fa602558154', 1152, True),
    ('35', 'w13'): ((1, 2304), 'abe5d8cdd60de37e017d65c26353e001b61078a9b74eaf8e245fecf2f5e607a4', 2304, True),
    ('35', 'w2'): ((1, 1152), '34eaf186a1e91939a2f1d7ac0f35846107bccd40fa6d42d1cfae7a4cee0ab6ee', 1152, True),
    ('36', 'w13'): ((1, 2304), 'bafc34c3d425906e103862e6686c99d3d41b37722a6f1bd2170f33bc4e5dd91f', 2304, True),
    ('36', 'w2'): ((1, 1152), '9bb4127e6ba097fdc126a6965b8f74074f803be120ce1ee85e4ce315741ca289', 1152, True),
    ('37', 'w13'): ((1, 2304), '30568d4fa0213fe0987978f7f221536c4a8f4a204c835fab9b16b74d05068bdc', 2304, True),
    ('37', 'w2'): ((1, 1152), 'd54db86f28b3fa9eaa415c2f97bb5c2c6880fce90ce5ba87722c575abdb7a816', 1152, True),
    ('38', 'w13'): ((1, 2304), '9c52098844ab41ae920b400dd1aa61f4ef269cabde32e9a98c9949b1cdce1152', 2304, True),
    ('38', 'w2'): ((1, 1152), '05bcf5ebf223940a82f2bae79f6dc1f491ab2519d010547b9e508b0a3bf6adf2', 1152, True),
    ('39', 'w13'): ((1, 2304), '0fdc23c7972159a9e12168c0be608f13cffcb80bdb8eb4a65808c97dc94cff46', 2304, True),
    ('39', 'w2'): ((1, 1152), '9107725ea6879b5755d2ed760cee43e676439e44a66d9fd4739116e4e8b31b1d', 1152, True),
    ('40', 'w13'): ((1, 2304), '80f93568b1d6957ce67bf4efd032fb126ac1c2a9ee2c2801f837688a30944f05', 2304, True),
    ('40', 'w2'): ((1, 1152), 'a3690c42dfdb6fe22d2f8de0c08e82127844acdcbb7aafe0a1153850ae2b063e', 1152, True),
    ('41', 'w13'): ((1, 2304), 'f406bb1da5de730ba3a9d9ef282eb34d1ce3978ce50450942ff8ef30e307dcd0', 2304, True),
    ('41', 'w2'): ((1, 1152), '88379696deb8d21f63791fd4036a27e2d0c3721aa6b3ec1c01e258d606b9cd8c', 1152, True),
    ('42', 'w13'): ((1, 2304), '25facf323046cb4f8e730f58f197bed26b70205734d5848c3577427c24ce53ad', 2304, True),
    ('42', 'w2'): ((1, 1152), '722495b6ec30eaaf88e0b112504c29fd9c793afa30cab1796e995f3d29c959f5', 1152, True),
    ('43', 'w13'): ((1, 2304), 'b1fe6d11aa10b9051fb84c3c18b92272df0120c1e893771cc512701ef5bbbc82', 2304, True),
    ('43', 'w2'): ((1, 1152), '3679d77ff6c78451fd8c57618ff164292737cf5eaa05a060f695bf4e414c1a1b', 1152, True),
    ('44', 'w13'): ((1, 2304), '4ceda1e34ffd8037d67086a85731b679172b475a60f7fc1cb860e28b98f1e27f', 2304, True),
    ('44', 'w2'): ((1, 1152), '855e64775a6714b739d13dcee82a47accd9bc006cd441171c6fa4cfa97f56d86', 1152, True),
    ('45', 'w13'): ((1, 2304), 'fc8ec71f7fbbd2f879bbaad54616f65a46f7efdd4d2b4148a7247474cfaa78c1', 2304, True),
    ('45', 'w2'): ((1, 1152), '2b39a56f93d69d676181e23c0fda57145761db72018fd195c4ced5221fc8e38d', 1152, True),
    ('46', 'w13'): ((1, 2304), '5a0cc63f6af6b0ad796fbf0c12c7e623eb822c1672044803a8f0750c0fd6bf1a', 2304, True),
    ('46', 'w2'): ((1, 1152), '1a8fe320ad9b443c73bc217ba8a0ba5b9d0a5b33b5ead0fc05a2a79c7197be5c', 1152, True),
    ('47', 'w13'): ((1, 2304), '2bf6883dd760bffeaeb2025aa86b06f3949ba2d703e494b7a70391c8c1f201d4', 2304, True),
    ('47', 'w2'): ((1, 1152), '3fee010b5b0a4ffadf55eaa28989b96505e3cd53e3bdc98263a5e5d538bf348c', 1152, True),
    ('48', 'w13'): ((1, 2304), '9027a0c359250507172a01d20b04b1bef890b9b54c9d086f9c93c71226d6a02b', 2304, True),
    ('48', 'w2'): ((1, 1152), '7b7919f25be662a11b87091ae8381b7cbdd079952eda469e89f22aaa9ba212cc', 1152, True),
    ('49', 'w13'): ((1, 2304), 'ecb5785a6ecd99be57a0e85461faf431d592ffc0f82d9a710d5fc6655d18377f', 2304, True),
    ('49', 'w2'): ((1, 1152), '40b47463972a29c732b5b16dfd0a1828754e627230f6476436d6b1ec275b0af5', 1152, True),
    ('50', 'w13'): ((1, 2304), '304147bf7797fd9b84beb6617b7c9f60bf5078cfddac16d648b8b42dad9b951c', 2304, True),
    ('50', 'w2'): ((1, 1152), '146460146472983ba0ba790ef6e573b796b1c274acb7256ff5263cd98f7abe30', 1152, True),
    ('51', 'w13'): ((1, 2304), 'caf6db3270ebadeb5b68431bf1248ecd20bf6a0446035c73d883729ff009a6ee', 2304, True),
    ('51', 'w2'): ((1, 1152), 'd22dbb4a5399f9b89819a9f1820e9d0e683b8327f8939c701408c6530f580be0', 1152, True),
    ('52', 'w13'): ((1, 2304), '4e81cd9da55e79a83f5a7b0108b1af2544456e1ca78354337c92ff26f4049c22', 2304, True),
    ('52', 'w2'): ((1, 1152), 'c115855374ee6f5325fefb5d7916e5e8022e23dcc88faefa3151e1de77a50577', 1152, True),
    ('53', 'w13'): ((1, 2304), '6d089de2f71b36e55dfc9ea40d5fbfbd4689c67c99dc239ddcbc2a3fdc6241b4', 2304, True),
    ('53', 'w2'): ((1, 1152), '9c4206adaf7c9f25ba64a372d7ada7307d3cc8a5b7b69324e1375993b89a2f62', 1152, True),
    ('54', 'w13'): ((1, 2304), '8ed65881de54b182104a03a366519fedf3c39a60d00ca46e127a8ac172e67307', 2304, True),
    ('54', 'w2'): ((1, 1152), 'd4b476d638f89de596bc5d081cdc5b653fc27fe6d1d6ad4223766bc77befca39', 1152, True),
    ('55', 'w13'): ((1, 2304), '5978182865cc44e93460b7291e63353e2bb42826924ab7d6bce9c362433bb465', 2304, True),
    ('55', 'w2'): ((1, 1152), '22fddaaa8482e6899103f97b2646b778bde324c5e2cc5cf79b8dc9da280d18d8', 1152, True),
    ('56', 'w13'): ((1, 2304), '272aed171288e46466dce723532077891847c11341977b634a998ee05478747f', 2304, True),
    ('56', 'w2'): ((1, 1152), '7d5b7eaafa260185320a22b0f7a4ce017f210bdaeedaa66fa4902e0697ffb650', 1152, True),
    ('57', 'w13'): ((1, 2304), 'a80d4e66a822576187f4c6d92661f4fce4db8eabca0c340b697f89414281e7e8', 2304, True),
    ('57', 'w2'): ((1, 1152), 'f0ec87f420829d6c28247648684115f13e1e846a4e03e69f9f5b88907b98d631', 1152, True),
    ('58', 'w13'): ((1, 2304), 'ba2366365b648a3515c4a10919288c56476e299f2fbc73b3a18fd59775ccb21f', 2304, True),
    ('58', 'w2'): ((1, 1152), '94aa9858159f825b42e5851cfbb2a54523cd895adcba265c40c09816fc08e89e', 1152, True),
    ('59', 'w13'): ((1, 2304), '98e95b5791ad5d55bfab92d454a2371a702430e7814ad6846bb5a5ad98203854', 2304, True),
    ('59', 'w2'): ((1, 1152), '87d0373f06238ee47188dc8453434ca13d1af1d44e52440b4086b8414d239935', 1152, True),
    ('60', 'w13'): ((1, 2304), '8fd3c24e2a4bc7d435be38e2e31a7cab245e7921ce52f3c4f72549a88a3a6a5e', 2304, True),
    ('60', 'w2'): ((1, 1152), '78c9e350458a1ea2cd2f4422530c555f6e4887bc0712f63f1ce01c6318875567', 1152, True),
    ('61', 'w13'): ((1, 2304), '1accc9e2d8d57089f871c06a7a235b563bdcf35cff337cbbadac0c31ee5b2944', 2304, True),
    ('61', 'w2'): ((1, 1152), '74e36b804e4699dd0ec73f2a9173ed59c544d1137f07428c499fd3392a7348e0', 1152, True),
    ('62', 'w13'): ((1, 2304), '345d8cf0e0841ef0dd5b043df5dea5dce57e69c5718da3180b56d809670e86e0', 2304, True),
    ('62', 'w2'): ((1, 1152), 'ec1d56c0c2cd1fbea59979f106b3feb44b375ac3e8e6751b4fdfb5f3e346b3f7', 1152, True),
    ('63', 'w13'): ((1, 2304), '5423308d5de3027fd6cc8bc6a64858d5973a1c140e0334aefd98c6b200eb3596', 2304, True),
    ('63', 'w2'): ((1, 1152), 'de474883947572bf1d10691f234bdb8c5b2462cd3670794096e0a2830ac77227', 1152, True),
    ('64', 'w13'): ((1, 2304), '6228cef1752deb65cccd9d523b733d648aff4d214383757c2627371ca8d602ba', 2304, True),
    ('64', 'w2'): ((1, 1152), '132f54c966e7dea4a8071baddc00cc7020c94f76bce02f7f33d4ff0944186162', 1152, True),
    ('65', 'w13'): ((1, 2304), '032f0506ff3376734fdcbdb60e8d7efa742bda6da6d4fdc39e3e44d37f414d1b', 2304, True),
    ('65', 'w2'): ((1, 1152), '8fba63a6a6cc07589561561b5cfe5d6321832fdf0cf92e5d2b6f58e814cd5301', 1152, True),
    ('66', 'w13'): ((1, 2304), '83c844928eb8332d19cf19d1afebbf675b6b56107be1b9925e0808197b6e6bb5', 2304, True),
    ('66', 'w2'): ((1, 1152), '217998e77954f7666de5ae58a83aedd3fcafde2aebaf0a5574f4c97b3f823fca', 1152, True),
    ('67', 'w13'): ((1, 2304), '28e5b458f5dcddcb108de426d7d40f73b1a46b862c66a8563101276d400f506b', 2304, True),
    ('67', 'w2'): ((1, 1152), '9280ee316a44b0ecca0d0d8738770a119ebdf196e20ee1cc7af1c13cd206a9d7', 1152, True),
    ('68', 'w13'): ((1, 2304), 'b55883b5180be847c1ff0621f2692808c9f1574812f89a6e5abdf843685f0b04', 2304, True),
    ('68', 'w2'): ((1, 1152), 'ecfc65c64855aca84fa3de92bbf31a5deef817251bca2ba1ab198eb07ad53c3c', 1152, True),
    ('69', 'w13'): ((1, 2304), '26090cdaf0e4a05e27cf6248a2e80cd202d5cf350c116585425e7b52ba69e72a', 2304, True),
    ('69', 'w2'): ((1, 1152), '037e3c32391f4c77cdda92bee9cb6b3af48d4ec3557191347c95c95acf3b93bf', 1152, True),
    ('70', 'w13'): ((1, 2304), '24351d02025dff73fe016bdaa6c8064737ef86272ef3af491fb096705504e50b', 2304, True),
    ('70', 'w2'): ((1, 1152), '637bd874b710634d7b7f17b662ad7c6d98932eebc7939ca867841cf484163e10', 1152, True),
    ('71', 'w13'): ((1, 2304), 'f400a8645d0d77566640900bdc3dc969e14545c3a8c669453fc03fddbf1ab9b5', 2304, True),
    ('71', 'w2'): ((1, 1152), '555cd62acf2524f069befc053c6e368b437c76db56f80efc3d899e342d4d80f6', 1152, True),
    ('72', 'w13'): ((1, 2304), '219ecb205d3d94da3b6ce5d0d8009b5d708a8eba9d17c32d050d62a6a1da5293', 2304, True),
    ('72', 'w2'): ((1, 1152), '057f0eb065da9fac70a2dfb7a59c86bf35f8fca7ecf252cc05bf51978a07e5e2', 1152, True),
    ('73', 'w13'): ((1, 2304), '3c605f54f10c212a02ed1be63cbcea9e6e0a7eb2de62814cfb11bdf650542e30', 2304, True),
    ('73', 'w2'): ((1, 1152), 'c25862d76da23dfafe3ea284bbdc0489e39b3927958de17a55eb84f40b26a006', 1152, True),
    ('74', 'w13'): ((1, 2304), '340f8ece5fa110266a2981163aa6ce07af32ff57acbaea6013e5da4ceeab7d2b', 2304, True),
    ('74', 'w2'): ((1, 1152), 'ab7dc9126eb6a1945beeb54188da57cf7a57785e305d611ac08e11096fad458e', 1152, True),
    ('75', 'w13'): ((1, 2304), '72a10f56910060aa527a4aba53c9b9d39936e07ed02c0edf2c2494ecfba164e7', 2304, True),
    ('75', 'w2'): ((1, 1152), 'a0df4fbb5c94d148f2973c34b818d3c66037c5b792abbf31502934e1b5f02e57', 1152, True),
    ('76', 'w13'): ((1, 2304), '84d0edd880d0c8fb5a7dedcc935715e8288a07aef0e6b1a60a46ee2ee3fa68c2', 2304, True),
    ('76', 'w2'): ((1, 1152), 'c440a8aabdd1676a8051c55a847bd52acec3064a72c2efd8890c2a8468e4c7dc', 1152, True),
    ('77', 'w13'): ((1, 2304), 'dae6e64c1170f15a0ff51362d2bd1443b337c6715062e5b7e9841d0ae31f8e14', 2304, True),
    ('77', 'w2'): ((1, 1152), '13bf09be1d50960ed4dbaac98ec695eee098b79a886225b058813a10d9033ca0', 1152, True),
    ('78', 'w13'): ((1, 2304), '7103e1fc2f175286d18d21440dce7572c562e1063bfcb885f694e76ad2ed98b3', 2304, True),
    ('78', 'w2'): ((1, 1152), '57e5db56858e38b471c7a49e67a032143563fa472b54980b86f611e90b0de8d2', 1152, True),
    ('79', 'w13'): ((1, 2304), '65b31530363bb5eb4512063fecd6149bf6018a060bf5f4647fac0bb4fe29b73b', 2304, True),
    ('79', 'w2'): ((1, 1152), 'a1dfbc5a0d0b61bbc1b9fd85f8c9364a9ced02b7a4de7732584a807ddc361501', 1152, True),
    ('80', 'w13'): ((1, 2304), '9fb8f64dfdfbcab963c13d65ffcbe3657c29d89f7f8a2754533557d200a3adfa', 2304, True),
    ('80', 'w2'): ((1, 1152), '7dfaa18b3751a0e1ffda3a4f069d377812b1391d279ec104fc5b6f7f5ec2734f', 1152, True),
    ('81', 'w13'): ((1, 2304), 'ce0a731f165a34cff7d5f5af6a4d8c2fa641e1fb418ee2bab3e128ef1698c598', 2304, True),
    ('81', 'w2'): ((1, 1152), '7604bda5a611f58d6aad420ae3d57ead871f24a46f5c3a7e0d0cbe6854e63c0b', 1152, True),
    ('82', 'w13'): ((1, 2304), 'd552695130485cde09303981a20313b5776a98dd211359efb0ea5a9a9e388e80', 2304, True),
    ('82', 'w2'): ((1, 1152), '3d17c5a4868bcf6f9c0d581b8de61414a33b6b972878910cba2db9d82358733b', 1152, True),
    ('83', 'w13'): ((1, 2304), '32ed97a65a55727283a60419d65a8bfaad44e15e76fce8a68b854dbfa33d3277', 2304, True),
    ('83', 'w2'): ((1, 1152), '2a78c92b80638cd4030df697477237aa294bcd98fa49ed72419d8302771eec61', 1152, True),
    ('84', 'w13'): ((1, 2304), '6b3f5a9a9eacbc8ccbca2ea0d709725e1024179a6b8c39dd4fe5b6eeffd36594', 2304, True),
    ('84', 'w2'): ((1, 1152), 'a1c066e3e7797422c2f15fcd671a3f1fa5e9e74955a214a28fd15b7a63570871', 1152, True),
    ('85', 'w13'): ((1, 2304), 'f70aee062468d2917a672a2ad83a7e7ad9918be473d7837934df40645cca8f36', 2304, True),
    ('85', 'w2'): ((1, 1152), 'f5ef3a0951ac1bdf7b30aced34aea1c32e4b6382d67a6ae3c48fc179634fd5c2', 1152, True),
    ('86', 'w13'): ((1, 2304), '8c8b95e926f69843c4976686619d53b9a09602f396cb51da4aec491342ed7c8a', 2304, True),
    ('86', 'w2'): ((1, 1152), '1c2d11035a6a875d228165ee13fdf8eb016e096bcfe816d952ac2cc890210ab5', 1152, True),
    ('87', 'w13'): ((1, 2304), '834cd66f2cb67836aa3eddd736fea6d6dc2a28538c00792c4e98cad862938bc8', 2304, True),
    ('87', 'w2'): ((1, 1152), '4306a62bb3d3317551e08086f8ac39986c794e2f7a11021f6ef27a29a1850a5e', 1152, True),
    ('88', 'w13'): ((1, 2304), '850a1a1b21a76e776666c4a0f2bffc84a56be385bffbf8ead74edaf28b99922d', 2304, True),
    ('88', 'w2'): ((1, 1152), '65d8f6fa60cbb1dc6e0e503d0ebfe2c076104c8045c8c0ecad716bf6f86224fa', 1152, True),
    ('89', 'w13'): ((1, 2304), '27f8dda5b2cdcf737806ad95006aebd4f6240639586ebe5908dd2cd61b60b868', 2304, True),
    ('89', 'w2'): ((1, 1152), '2994fa37aed044cce4b0ffd6c7d8a51843704a4b2cd96ff95550e85072e1607f', 1152, True),
    ('90', 'w13'): ((1, 2304), '70ceba4f89c03b178c55e61e08b612ce46f0836f7aaeece459435c49046ea7c7', 2304, True),
    ('90', 'w2'): ((1, 1152), '7765ea2e652153ea6189ef18df4467d2eb04ba214bbef9791bcf02c860aba45c', 1152, True),
    ('91', 'w13'): ((1, 2304), '14a78bd1998ac26f0e2e9b7d9342d49062f669cf8cd07950a24b82f603a56b86', 2304, True),
    ('91', 'w2'): ((1, 1152), 'c966e2b7fe0ce272aa58e4e62d1cc93810a54918d986435e244fb024744a6a5b', 1152, True),
    ('92', 'w13'): ((1, 2304), 'd1cec9df9395a2bfb34533af26c54fcfa17dadd668d97c64d38671c4b2b86155', 2304, True),
    ('92', 'w2'): ((1, 1152), 'cede1e7b239f948ef947c1ee343a76592f6e350a55b74b49beec8644ae10b4d5', 1152, True),
    ('93', 'w13'): ((1, 2304), 'c539685266c30b80a222e2fe574d806b0bb42b1911bcd629e3c80aa2066de4c1', 2304, True),
    ('93', 'w2'): ((1, 1152), '07cf09fdc74007f76cba2611490789400cdab3646d999c8612f83d44fba73049', 1152, True),
    ('94', 'w13'): ((1, 2304), '59ff93429ee11799d847e9fa9c4c7ad43639e541c626ca006fe451c46b4ea19d', 2304, True),
    ('94', 'w2'): ((1, 1152), 'b0c5d8163eb87e2285b74b88580f444c0b063df0514891d6dfeec38f7ecd8779', 1152, True),
    ('95', 'w13'): ((1, 2304), '938883a3bd8974341bd34096a4471c5ed03a03bfab73537c0fa66707297fcafb', 2304, True),
    ('95', 'w2'): ((1, 1152), '2a59984b8b1b1f1d0940d93b54e6499dd28eb48454d93daed698c9768531d62e', 1152, True),
    ('96', 'w13'): ((1, 2304), 'b0812fb727a0bc30d319423be3c6b4b985b80d98e17352e083270c5670681e56', 2304, True),
    ('96', 'w2'): ((1, 1152), 'f7aec34f196be0b2b8d58e68b971ed49fc35196bdf68d894d0d132b5e662a499', 1152, True),
    ('97', 'w13'): ((1, 2304), 'cc67be56eec163358dcccdf95d7959c2952b957f689858ad75c29c4bc38c2cfc', 2304, True),
    ('97', 'w2'): ((1, 1152), '08ec58ad2e26ed9001239ab0e5d333ea7ae241ed486e59031e0fdc4851c0e9c8', 1152, True),
    ('98', 'w13'): ((1, 2304), '1f7a5c2c35ea4c35e68a4a75d052d32cb081d3dcb7a168e2dadc0a30664dfbe8', 2304, True),
    ('98', 'w2'): ((1, 1152), '8e98a33788ec64a6f5e5f32e2c880ca5442bb9522fa06bafd71b26e34e6d5982', 1152, True),
    ('99', 'w13'): ((1, 2304), 'b7e1737fe682b8c1703587f943dc8578c78dbc0dc63f55a741467d661a57e7b3', 2304, True),
    ('99', 'w2'): ((1, 1152), '548ddacfbbfd8f592882fc55429538c217385a489e399ba5bbd4d888a66119d9', 1152, True),
    ('100', 'w13'): ((1, 2304), '230ce2740398900cf16780a1031c4603e5fff4b30213b3d1fa1f370f24c1be3c', 2304, True),
    ('100', 'w2'): ((1, 1152), 'c58192d1a752b422b272a9a4be2b308d5b9a3bfca6b2adea41f6b141f41b082c', 1152, True),
    ('101', 'w13'): ((1, 2304), 'c58d76b26b1ee318db727cdbbe3e2fba41a968eb5111004e9b244d5cc5ae4cce', 2304, True),
    ('101', 'w2'): ((1, 1152), 'bd1dea25bc979c1b438e320f9a8f79fd4795cfa4571764a2d7258d398e171e4e', 1152, True),
    ('102', 'w13'): ((1, 2304), '9486137e5abbc1c9a667209d6ed858b03e487cc1d902f12c4b647526cde88faa', 2304, True),
    ('102', 'w2'): ((1, 1152), '4c485360e5eb9798eb1371160117b8993b8a4ca0016c0c917400fdcbf5271ff0', 1152, True),
    ('103', 'w13'): ((1, 2304), 'fee594def5f3f2ebe8aaeed6ceb250b642fe25e648215bc0effa6da994e39cde', 2304, True),
    ('103', 'w2'): ((1, 1152), '41f955afbf8f2eef35953c93c514c3e80bbd9ef8c242eb3e0995280cbe446b3e', 1152, True),
    ('104', 'w13'): ((1, 2304), 'e127a8979e53902fee8dd9b70a4da824277d0049f7266a20c3826fd4379272e1', 2304, True),
    ('104', 'w2'): ((1, 1152), '677adc889fce26d50c6e564d11143115be9b3a226ccef1cb0fb48e2b3d02206f', 1152, True),
    ('105', 'w13'): ((1, 2304), '5db0df1d175dff34d416a47bb1f3971e828189587a933a8730d88c38cb4a39fe', 2304, True),
    ('105', 'w2'): ((1, 1152), 'cb8762e689d58761c08bd8ae1fd3527239432d0189f640dcf4ccdc85f4c62784', 1152, True),
    ('106', 'w13'): ((1, 2304), '4e85c977a52222ebee5331bff564d04bd0711ffaa3a54102c00606816fd85803', 2304, True),
    ('106', 'w2'): ((1, 1152), '5e7dade9b069cde82c4cfbd095a5b65a898fb5d2cf85e2e06f5d8c85ecfebd04', 1152, True),
    ('107', 'w13'): ((1, 2304), '9b53201b8fdafd7bc34e8bb3184b7b24579e1d4d9b2c406f7164e965ae50b674', 2304, True),
    ('107', 'w2'): ((1, 1152), '93d8c576f6d3a0729c338e7d10df5c0220e33b5c72d671538989970b2318ef35', 1152, True),
    ('108', 'w13'): ((1, 2304), '20301e53a0a527bab8a4d1a87f5509a0eecc09a32adba9fa1646069807deb122', 2304, True),
    ('108', 'w2'): ((1, 1152), '9738445e7ccc817352329478895fb5c8617515bd9b199fa5e05495ee90d7b2df', 1152, True),
    ('109', 'w13'): ((1, 2304), '5d143f8445c69443d48b214aac67126d8b2ab9d87bb7e5573c6683cc09e033ec', 2304, True),
    ('109', 'w2'): ((1, 1152), 'a21198ba6e9dd891e3adcd1a5a91d9e1ebf670bb0e93c192211a17483adaeae9', 1152, True),
    ('110', 'w13'): ((1, 2304), 'b1dfaecaff86bb81a8ed61affab83de75e4bf796a30afb2c4db323fbd58bef35', 2304, True),
    ('110', 'w2'): ((1, 1152), 'dda545473404e0c746bb8095d74b36a68587350bd75e96a62f2616277d70b00e', 1152, True),
    ('111', 'w13'): ((1, 2304), '75e671a3bf76aefad8048d577182098f44f104b869e8197aa5604b3c7b724b07', 2304, True),
    ('111', 'w2'): ((1, 1152), 'cd22e887449fc799e19feb5ce912292aebfc280b16e17022aaa6d07f93b7b990', 1152, True),
    ('112', 'w13'): ((1, 2304), '99a3839a212961edeafd8ec19844ad5de305cf99e3eefb64a2174ea7a44cadeb', 2304, True),
    ('112', 'w2'): ((1, 1152), 'a08f99072f1de28efa5a9ba669a97afa75e668de8bd6cb0dec350b21a980f98f', 1152, True),
    ('113', 'w13'): ((1, 2304), '38ab08c86625caeea60fe8e18f5458a45e4486d164cc12e1a8e5f83ce37a9a7e', 2304, True),
    ('113', 'w2'): ((1, 1152), '6ad38b40e8b36c37dbebee4ade396299e7907dc10a2ce9c56ad016b897bf4534', 1152, True),
    ('114', 'w13'): ((1, 2304), '119518f13ea0a3b48f1834f6c3e95ac061d031f4c9d267722dd1a097d383581e', 2304, True),
    ('114', 'w2'): ((1, 1152), 'd80e48dd4281e9f6951d74c7870bd8d856c7524f18bfe0830c9fabbdda58ad1a', 1152, True),
    ('115', 'w13'): ((1, 2304), '10c47db4139d318ada0e8520467dddfae159c447d0fe842f786505d13d214b9a', 2304, True),
    ('115', 'w2'): ((1, 1152), '673462c9bf6a1a77e27da26e6cc0da64f6c7cb3804070ab0e5f662a04d07d231', 1152, True),
    ('116', 'w13'): ((1, 2304), '3fe8438b25e4da55477355b6bbd7a27e150f503df2fa4d677c5b63d937117e9a', 2304, True),
    ('116', 'w2'): ((1, 1152), 'd476a53325adfff9f00d4b6f4f56ec5539fd12c315714875f477bbb3f99eefd7', 1152, True),
    ('117', 'w13'): ((1, 2304), '07927b2cca00be0332e2fa7710eb456ee9e1ac7212fbb3a85097176d202e4684', 2304, True),
    ('117', 'w2'): ((1, 1152), '89cbf654eab1192bb790a758562f9391df37f2659a6f1d33f1d241ab87a55cd9', 1152, True),
    ('118', 'w13'): ((1, 2304), 'b249b44ce7af9cbf116c8c95a4f92d056b84f8d2b71ac8dea226c0e5fbeb553f', 2304, True),
    ('118', 'w2'): ((1, 1152), 'cfe02a4d76d5bd9c8295c8dd44dae2524db39238580fe556a38eed2c8a35d228', 1152, True),
    ('119', 'w13'): ((1, 2304), '286aeeba3cc8b3f047bbcc9a75f04695e2d47d2e96c9b273685b9c746dba94f5', 2304, True),
    ('119', 'w2'): ((1, 1152), '952b643da296e3b9b86ab05e8ee23f552471f10752627c69edd13096963aa9d9', 1152, True),
    ('120', 'w13'): ((1, 2304), '20e66b463f273c1826b04eb40a49214d1579f3e70f7f62081d8fc1e90c34181c', 2304, True),
    ('120', 'w2'): ((1, 1152), '5b2ccb3cc7b97b9acc4b72425dd7916fcca582b2cfd577874712c2c858c57952', 1152, True),
    ('121', 'w13'): ((1, 2304), 'd591bd8fc77b1b1b5db62505cf829be15b9538fd4d415f58fd26104ac12f5466', 2304, True),
    ('121', 'w2'): ((1, 1152), '89a186268d56da840fdd04932f5be6d0693eec1644a392b7ece1982305980069', 1152, True),
    ('122', 'w13'): ((1, 2304), '2107803a321a0931d6149f91633ef64770f26a610985d18931a013db9b7106bf', 2304, True),
    ('122', 'w2'): ((1, 1152), '6b1871626a0d4d4574d0a0c501aecbbd429296795eb152ba0b665db47cee7631', 1152, True),
    ('123', 'w13'): ((1, 2304), '92d98ee6924b39e256396701e559327348429dad2b9f903bed33937766098735', 2304, True),
    ('123', 'w2'): ((1, 1152), '89017aad2d2e877c19ac8dc9d5ce24d0bbe6e412e3effd37e91bf849f4ee8668', 1152, True),
    ('124', 'w13'): ((1, 2304), 'a9000e0e909e01e140d25b34d1108611bc180604c332922a521f3a34ba090adb', 2304, True),
    ('124', 'w2'): ((1, 1152), '1fb892268dd1e732e57e06905e3c3e261bc8291346671a6972b2d4bc64a3d73f', 1152, True),
    ('125', 'w13'): ((1, 2304), 'b7a1a063ff16276271aad1cb253238100221fb228ae0dfffd845022119f42f44', 2304, True),
    ('125', 'w2'): ((1, 1152), '6ca2bb207c75df2b6e333b52d6f9fd97072a7eaf60f7bb3c58a247dc3c6852f3', 1152, True),
    ('126', 'w13'): ((1, 2304), '79fd0c2445350410413f9aeebacb4be019bbc875795bb2ca2553108614f14583', 2304, True),
    ('126', 'w2'): ((1, 1152), '37e83f6ba4ed27947c22ca9eb30fe410c454a6d40383f50dff0d09349d949089', 1152, True),
    ('127', 'w13'): ((1, 2304), '810dffb3618435c26f33d8906b47ce76ad2e725fcdf9b0513504c59d8d535f0a', 2304, True),
    ('127', 'w2'): ((1, 1152), '9b2cff9254517d79ab48a35a13c7cd57354a26c37d55da7b746e22b06f7a7d75', 1152, True),}

FROZEN_CROSS_BLOBS = {
    ('w13', 'packed'): (9216, '3064fa13a64824f22079f8c29b23d1bd7e24db215b5233b049563ba322cf70bd', 17487587424, 17487439008, 17827177632, 'model.llm.layers.6.mlp.experts.w13_weight', 'U8', [128, 2304, 1152]),
    ('w13', 'scale'): (2304, '60dff06c4c02a5dddc122b0780eb2622eef236e61edde2d39cea3ec15ed7af85', 8951654496, 8951506080, 8993973408, 'model.llm.layers.6.mlp.experts.w13_weight_scale', 'F8_E4M3', [128, 2304, 144]),
    ('w13', 'amax'): (4, '2f196e0fb28ef432a7552bbcfc153963cb356c125c5e3f940278819d509f0b73', 691264, 542848, 543360, 'model.llm.layers.6.mlp.experts.w13_weight_amax', 'F32', [128]),
    ('w13', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 691776, 543360, 543364, 'model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator', 'F32', [1]),
    ('w2', 'packed'): (4608, '630641589880a11e31fc926df753840b30ab42987f6de5d7478a34cb11d906ae', 17827326048, 17827177632, 17997046944, 'model.llm.layers.6.mlp.experts.w2_weight', 'U8', [128, 2304, 576]),
    ('w2', 'scale'): (576, '91733096c5f56f4d3f9a27c21541425770c503f20470f8daa815f51046d7b4f0', 8994121824, 8993973408, 9015207072, 'model.llm.layers.6.mlp.experts.w2_weight_scale', 'F8_E4M3', [128, 2304, 72]),
    ('w2', 'amax'): (4, '723c67dbf3d0a42fdc4a4f0d2deed19449c6eb27340db38f2a12533cab4964ca', 691780, 543364, 543876, 'model.llm.layers.6.mlp.experts.w2_weight_amax', 'F32', [128]),
    ('w2', 'denominator'): (4, '0e01e67b0bf055fde977279fdce52ba668a272747f16a688b8603eac9a049daa', 692292, 543876, 543880, 'model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator', 'F32', [1]),}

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
    "fetched_utc": FETCHED_UTC,
    "header_len": HEADER_LEN,
    "header_sha256": HEADER_SHA256,
    "json_key_count": JSON_KEY_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The 256 bounded expert slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded "
        "bytes; it makes no network calls and opens no cached checkpoint "
        "file. Slice byte ranges use absolute file offsets, which are "
        "data_base_offset plus the header data_offsets."
    ),
    "tensor_count": TENSOR_COUNT,
    "url": HF_URL,
}

EXPECTED_CONVERTER = {
    "expert_count": EXPERT_COUNT,
    "function": CONVERTER_FUNCTION,
    "kinds": {
        "w13": {
            "logical_rows": 1,
            "name": "w13_weight",
            "output_cols": 2304,
            "packed_bytes": 1152,
            "rows": {"start": 0, "step": 1, "stop": 1},
            "scale_bytes": 144,
        },
        "w2": {
            "logical_rows": 1,
            "name": "w2_weight",
            "output_cols": 1152,
            "packed_bytes": 576,
            "rows": {"start": 0, "step": 1, "stop": 1},
            "scale_bytes": 72,
        },
    },
    "layer": LAYER,
    "needles": DEQUANT_NEEDLES,
    "path": CONVERTER_REL,
    "row": ROW,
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
        "AND across all 256 expert slices; every slice must pass, no "
        "vacuous OR and no skip on missing"
    ),
    "block": 16,
    "e2m1_levels": E2M1_LEVELS,
    "e4m3_rule": E4M3_RULE,
    "kind": "independent numpy E2M1/E4M3 decode, no converter table import",
    "roundtrip_internal_regression": True,
    "slice_count": len(SLICE_KEYS),
}

EXPECTED_BLOB_KEYS = {
    "absolute_start", "base64", "data_offsets", "dtype", "sha256",
    "shape", "slice_bytes", "source",
}
EXPECTED_OUTPUT_KEYS = {"finite", "sha256", "shape", "values"}


def m67_blob_facts(tuple_value):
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


EXPECTED_SLICES = {
    "%s:%s" % (e, k): dict(
        {blob: m67_blob_facts(FROZEN_BLOBS[(e, k, blob)]) for blob in BLOBS},
        expert=int(e),
        kind=k,
        output={
            "finite": FROZEN_OUTPUTS[(e, k)][3],
            "sha256": FROZEN_OUTPUTS[(e, k)][1],
            "shape": list(FROZEN_OUTPUTS[(e, k)][0]),
            "values": FROZEN_OUTPUTS[(e, k)][2],
        },
    )
    for e, k in SLICE_KEYS
}

EXPECTED_CROSS = {
    "blob_digests": {
        kind: {blob: FROZEN_CROSS_BLOBS[(kind, blob)][1] for blob in BLOBS}
        for kind in KINDS
    },
    "expert": 0,
    "layer": LAYER,
    "m63_contract": "tools/audit/EXPERT_DEQUANT_ALL.json",
    "m63_output_digests": {
        "w13": M63_W13_OUTPUT_SHA256,
        "w2": M63_W2_OUTPUT_SHA256,
    },
    "prefix_lengths": {
        "w13": {"packed": 1152, "scale": 144, "amax": 4, "denominator": 4},
        "w2": {"packed": 576, "scale": 72, "amax": 4, "denominator": 4},
    },
    "slices": {
        kind: {blob: m67_blob_facts(FROZEN_CROSS_BLOBS[(kind, blob)]) for blob in BLOBS}
        for kind in KINDS
    },
    "status": "PREFIX_REPRODUCED",
}

EXPECTED_NAME_MAPPING = {
    "arch": "INKLING2_LOOP",
    "block_count": 24,
    "expert": 0,
    "kinds": {
        "w13": {
            "converter_target": "model.layers.6.mlp.experts.gate_up_proj",
            "emitted_name": "blk.6.ffn_gate_up_exps.weight",
            "filtered_name": "model.layers.6.mlp.experts.w13_weight",
            "raw_name": "model.llm.layers.6.mlp.experts.w13_weight",
        },
        "w2": {
            "converter_target": "model.layers.6.mlp.experts.down_proj",
            "emitted_name": "blk.6.ffn_down_exps.weight",
            "filtered_name": "model.layers.6.mlp.experts.w2_weight",
            "raw_name": "model.llm.layers.6.mlp.experts.w2_weight",
        },
    },
    "layer": LAYER,
    "note": (
        "the converter builds .gate_up_proj/.down_proj targets before "
        "map_tensor_name; the actual union-resident GGUF names are _exps, "
        "not _proj, as pinned by QUANT_LAYOUT.json"
    ),
    "status": "EMITTED_NAMES_VERIFIED",
}

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": len(FROZEN_TRANSITIVE_FILES),
    "files": FROZEN_TRANSITIVE_FILES,
    "roots": list(TRANSITIVE_SOURCE_ROOTS),
}

EXPECTED_SCOPE_FLAGS = {
    "all_128_routed_experts": True,
    "core_layer_6_only": True,
    "full_checkpoint": False,
    "full_checkpoint_parity_claimed": False,
    "item_b": "NO_GO_BLOCKED",
    "no_engine_run": True,
    "no_graph_execution": True,
    "no_timing": True,
    "real_weight_slice": True,
    "row_0_only": True,
    "speed_claim": None,
    "speedup_claimed": False,
    "tensor_or_logits_parity_claimed": False,
    "union_resident_moe": True,
}

EXPECTED_SUMMARY_EXPECTATIONS = {
    "checks_passed_equals_total": True,
    "generation_only": False,
    "item_b": "NO_GO_BLOCKED",
    "speed_claim": None,
    "verdict": "PASS",
}

EXPECTED_CONTRACT_BODY = {
    "aggregate_output_sha256": REFERENCE_OUTPUT_SHA256,
    "converter": EXPECTED_CONVERTER,
    "cross_check": EXPECTED_CROSS,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "dependencies": EXPECTED_DEPENDENCIES,
    "description": DESCRIPTION,
    "doc_note": DOC_NOTE,
    "expert_count": EXPERT_COUNT,
    "fetched_utc": FETCHED_UTC,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "layer": LAYER,
    "m63_relationship": M63_RELATIONSHIP,
    "name_mapping": EXPECTED_NAME_MAPPING,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "row": ROW,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slices": EXPECTED_SLICES,
    "source_offsets": {'w13_weight': [17487439008, 17827177632], 'w13_weight_amax': [542848, 543360], 'w13_weight_outer_scale_denominator': [543360, 543364], 'w13_weight_scale': [8951506080, 8993973408], 'w2_weight': [17827177632, 17997046944], 'w2_weight_amax': [543364, 543876], 'w2_weight_outer_scale_denominator': [543876, 543880], 'w2_weight_scale': [8993973408, 9015207072]},
    "source_shapes": {'w13_weight': [128, 2304, 1152], 'w13_weight_amax': [128], 'w13_weight_outer_scale_denominator': [1], 'w13_weight_scale': [128, 2304, 144], 'w2_weight': [128, 2304, 576], 'w2_weight_amax': [128], 'w2_weight_outer_scale_denominator': [1], 'w2_weight_scale': [128, 2304, 72]},
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
    "transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META,
    "url": HF_URL,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

STATIC_CHECK_NAMES = [
    "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
    "expert_coverage", "slice_coverage", "frozen_header_provenance",
    "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
    "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
    "dependency_pins", "converter_needles", "reference_spec",
    "embedded_slice_blobs", "slice_identity", "output_digest_pins",
    "cross_check_identity", "cross_check_reproduction", "moe_name_mapping",
]
SLICE_CHECK_NAMES = ["slice_%s_%s" % (e, k) for e, k in SLICE_KEYS]
AGGREGATE_CHECK_NAMES = [
    "aggregate_slice_digests", "aggregate_bit_exact",
    "finite_values", "nibble_roundtrip_internal_only",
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
    "differing_bytes", "expert_count", "experts_checked", "finite_values",
    "frozen_on", "full_checkpoint", "generation_only", "info", "item_b",
    "lazy_sha256", "layer", "no_engine_run", "no_graph_execution", "no_timing", "note",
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
_CONVERTER_CACHE = {}


def m67_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def m67_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def m67_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = m67_json_bytes(payload)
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


def m67_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(
            path, m67_json_bytes(m67_fail_closed_summary(m67_display_summary_path(REPO_ROOT, path)))
        )
        return True
    except OSError:
        return False


def m67_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def m67_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def m67_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def m67_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def m67_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def m67_strip_embedded_content(facts):
    """Project embedded base64 payloads down to their frozen metadata."""
    if not isinstance(facts, dict):
        return facts
    out = dict(facts)
    slices = {}
    for key, entry in dict(out.get("slices") or {}).items():
        slices[key] = {
            name: ({k: v for k, v in blob.items() if k != "base64"}
                   if isinstance(blob, dict) else blob)
            for name, blob in dict(entry or {}).items()
        }
    out["slices"] = slices
    cross = dict(out.get("cross_check") or {})
    if isinstance(cross.get("slices"), dict):
        cross["slices"] = {
            kind: {blob: {k: v for k, v in item.items() if k != "base64"}
                   for blob, item in detail.items()}
            for kind, detail in cross["slices"].items()
        }
        out["cross_check"] = cross
    return out

def m67_build_summary(verdict, blocker, checks, counts, info, differing, finite,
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
        "generation_only": False,
        "summary_path": summary_path,
        "converter_sha256": CONVERTER_SHA256,
        "reference_output_sha256": REFERENCE_OUTPUT_SHA256,
        "base_sha256": None,
        "lazy_sha256": None,
        "constants_sha256": None,
        "tensor_mapping_sha256": None,
        "codebook_witness_sha256": None,
        "cross_check_output_sha256": M63_W13_OUTPUT_SHA256 + ":" + M63_W2_OUTPUT_SHA256,
        "layer": LAYER,
        "expert_count": EXPERT_COUNT,
        "experts_checked": "0..%d" % (EXPERT_COUNT - 1),
        "slice_count": len(SLICE_KEYS),
        "slice_check_counts": {
            "total": len(SLICE_CHECK_NAMES), "passed": 0, "failed": len(SLICE_CHECK_NAMES),
        },
        "differing_bytes": differing,
        "finite_values": finite,
    }

def m67_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = m67_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup; parity NOT MEASURED / NOT VERIFIED"],
        0, 0, summary_path,
    )
    summary["sentinel"] = True
    return summary

def m67_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def m67_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = m67_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def m67_check_expert_coverage(facts):
    if not isinstance(facts, dict):
        return False
    for key, want in (("layer", LAYER), ("expert_count", EXPERT_COUNT), ("row", ROW)):
        if not m67_is_int(facts.get(key)) or facts[key] != want:
            return False
    section = facts.get("slices")
    if not isinstance(section, dict) or set(section) != set(
        "%s:%s" % (e, k) for e, k in SLICE_KEYS
    ):
        return False
    return all(
        m67_is_int(section[key].get("expert")) and section[key].get("kind") in KINDS
        for key in section
    )



def m67_check_slice_coverage(facts, checks):
    """Require all 256 contract keys and all 256 result slots, no missing slice."""
    if not isinstance(facts, dict):
        return False
    section = facts.get("slices")
    if not isinstance(section, dict) or set(section) != set(
        "%s:%s" % (e, k) for e, k in SLICE_KEYS
    ):
        return False
    return all(name in checks and isinstance(checks[name], bool) for name in SLICE_CHECK_NAMES)


def m67_check_embedded_slice_blobs(facts):
    try:
        section = facts["slices"]
        if set(section) != set("%s:%s" % (e, k) for e, k in SLICE_KEYS):
            return False
        for e, k in SLICE_KEYS:
            entry = section["%s:%s" % (e, k)]
            if set(entry) != (set(BLOBS) | {"expert", "kind", "output"}):
                return False
            if entry["expert"] != int(e) or entry["kind"] != k:
                return False
            for blob in BLOBS:
                detail = entry[blob]
                if set(detail) != EXPECTED_BLOB_KEYS:
                    return False
                encoded = detail["base64"]
                if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                    return False
                raw = base64.b64decode(encoded.encode("ascii"), validate=True)
                if len(raw) != detail["slice_bytes"] or m67_sha256_bytes(raw) != detail["sha256"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False

def m67_check_slice_identity(facts):
    try:
        section = facts["slices"]
        if set(section) != set("%s:%s" % (e, k) for e, k in SLICE_KEYS):
            return False
        for e, k in SLICE_KEYS:
            entry = section["%s:%s" % (e, k)]
            for blob in BLOBS:
                detail = entry[blob]
                want = m67_blob_facts(FROZEN_BLOBS[(e, k, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                start, stop = detail["data_offsets"]
                if not m67_is_int(start) or not m67_is_int(stop) or not 0 <= start < stop:
                    return False
                if detail["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                    return False
                if detail["slice_bytes"] > stop - start:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False

def m67_check_output_pins(facts):
    try:
        section = facts["slices"]
        for e, k in SLICE_KEYS:
            output = section["%s:%s" % (e, k)]["output"]
            if set(output) != EXPECTED_OUTPUT_KEYS:
                return False
            want = FROZEN_OUTPUTS[(e, k)]
            if output != {
                "finite": want[3], "sha256": want[1],
                "shape": list(want[0]), "values": want[2],
            }:
                return False
            if not output["finite"] or not m67_is_sha256(output["sha256"]):
                return False
            if output["values"] != want[2] or output["values"] <= 0:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False

def m67_check_cross_identity(facts):
    try:
        cross = facts["cross_check"]
        if set(cross) != set(EXPECTED_CROSS):
            return False
        for key in ("expert", "layer", "m63_contract", "status"):
            if cross[key] != EXPECTED_CROSS[key]:
                return False
        if cross["m63_output_digests"] != EXPECTED_CROSS["m63_output_digests"]:
            return False
        if cross["prefix_lengths"] != EXPECTED_CROSS["prefix_lengths"]:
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
                want = m67_blob_facts(FROZEN_CROSS_BLOBS[(kind, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                raw = base64.b64decode(detail["base64"].encode("ascii"), validate=True)
                if len(raw) != detail["slice_bytes"] or m67_sha256_bytes(raw) != detail["sha256"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False

def m67_check_name_mapping_identity(facts):
    return (
        isinstance(facts, dict)
        and facts.get("name_mapping") == EXPECTED_NAME_MAPPING
    )

def m67_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and m67_parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def m67_parse_byte_range(value):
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


def m67_check_live_hash(path, expected):
    return path.is_file() and m67_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def m67_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def m67_check_needles(root, facts, needles, path):
    text = m67_read_text(root / path)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == DEQUANT_NEEDLES and all(needle in text for needle in needles)


def m67_check_converter_needles(root, facts):
    return m67_check_needles(root, facts, DEQUANT_NEEDLES, CONVERTER_REL)


def m67_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def m67_check_reference_spec(facts):
    return isinstance(facts, dict) and facts.get("reference") == EXPECTED_REFERENCE


def m67_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def m67_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def m67_check_no_network():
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


def m67_check_no_probe_read():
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


def m67_check_summary_shape(summary):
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
        or not all(m67_is_int(value) for value in counts.values())
    ):
        return False
    slice_counts = summary["slice_check_counts"]
    if (
        not isinstance(slice_counts, dict)
        or set(slice_counts) != {"total", "passed", "failed"}
        or not all(m67_is_int(value) for value in slice_counts.values())
        or slice_counts["total"] != len(SLICE_CHECK_NAMES)
    ):
        return False
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required",
                "frozen_on", "summary_path", "item_b", "experts_checked",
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
    if not isinstance(summary["generation_only"], bool):
        return False
    for key in ("base_sha256", "lazy_sha256", "constants_sha256", "tensor_mapping_sha256"):
        if not m67_is_sha256(summary[key]):
            return False
    if not m67_is_sha256(summary["converter_sha256"]):
        return False
    if summary["reference_output_sha256"] != REFERENCE_OUTPUT_SHA256:
        return False
    for key in ("differing_bytes", "finite_values", "expert_count", "slice_count"):
        if not m67_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["expert_count"] != EXPERT_COUNT or summary["slice_count"] != len(SLICE_KEYS):
        return False
    if not m67_is_int(summary["layer"]) or summary["layer"] != LAYER:
        return False
    if summary["experts_checked"] != "0..%d" % (EXPERT_COUNT - 1):
        return False
    return "sentinel" not in summary

def m67_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = m67_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != FROZEN_TRANSITIVE_FILES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def m67_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = m67_collect_source_snapshot(root, facts)
    return ok


def m67_decode_slices(facts):
    section = facts["slices"]
    blobs = {}
    for e, k in SLICE_KEYS:
        entry = section["%s:%s" % (e, k)]
        blobs[(e, k)] = {
            name: base64.b64decode(entry[name]["base64"].encode("ascii"), validate=True)
            for name in BLOBS
        }
    return blobs


def m67_decode_cross(facts):
    cross = facts["cross_check"]["slices"]
    blobs = {}
    for kind in KINDS:
        blobs[("m63", kind)] = {
            name: base64.b64decode(cross[kind][name]["base64"].encode("ascii"), validate=True)
            for name in BLOBS
        }
    return blobs

class _M67SnapshotLoader:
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


class _M67SnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M67: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _M67SnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _m67_preload_external_modules():
    for name in EXTERNAL_PRELOAD_MODULES:
        try:
            __import__(name)
        except ImportError:
            pass
    try:
        import transformers as _m67_tf
        getattr(_m67_tf, "AutoConfig", None)
    except Exception:
        pass


def m67_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m67_conv_" + m67_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def m67_install_snapshot_loader(root, snapshot, converter_path):
    _m67_preload_external_modules()
    module_map, prefix = m67_build_module_map(root, snapshot, converter_path)
    finder = _M67SnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def m67_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def m67_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = m67_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M67: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M67: converter source is not in the pinned snapshot")
    key = (str(path), m67_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = m67_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _M67SnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        m67_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def m67_make_inputs(blobs, facts, kind, expert=0):
    """Build eager fake tensors from the validated slice spec; row 0 only."""
    converter = facts["converter"]
    spec = converter["kinds"][kind]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    weight_cols = out_cols // 2
    scale_cols = out_cols // 16
    packed = torch.frombuffer(bytearray(blobs["packed"]), dtype=torch.uint8).clone().reshape(
        logical_rows, weight_cols
    )
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(
        logical_rows, scale_cols
    )
    amax = torch.frombuffer(bytearray(blobs["amax"]), dtype=torch.float32).clone().reshape(1)
    denominator = torch.frombuffer(bytearray(blobs["denominator"]), dtype=torch.float32).clone().reshape(1)
    weight = torch.zeros((EXPERT_COUNT, logical_rows, weight_cols), dtype=torch.uint8)
    scales = torch.zeros((EXPERT_COUNT, logical_rows, scale_cols), dtype=torch.uint8)
    amaxes = torch.zeros(EXPERT_COUNT, dtype=torch.float32)
    weight[expert, 0, :] = packed
    scales[expert, 0, :] = scale
    amaxes[expert] = amax[0]
    rows = slice(spec["rows"]["start"], spec["rows"]["stop"], spec["rows"]["step"])
    return weight, scales, amaxes, denominator, spec["name"], expert, rows


def m67_make_m63_inputs(blobs, kind):
    """Fake tensors matching the frozen M63 layer-6 expert-0 slice spec."""
    logical_rows, out_cols, stop, step = {
        "w13": (8, 2304, 16, 2),
        "w2": (8, 1152, 8, 1),
    }[kind]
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
    weight[0, 0:stop:step, :] = packed
    rows = slice(0, stop, step)
    return weight, scale, amax, denominator, kind + "_weight", 0, rows

def m67_independent_e4m3_table():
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


def m67_independent_reference(blobs, facts, kind):
    """Independent E2M1/E4M3 decode of the leading row of an expert slice."""
    spec = facts["converter"]["kinds"][kind]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    levels = np.array(E2M1_LEVELS, dtype=np.float32)
    table = m67_independent_e4m3_table()
    packed = np.frombuffer(blobs["packed"], dtype=np.uint8).reshape(logical_rows, out_cols // 2)
    scales = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(logical_rows, out_cols // 16)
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

def m67_recover_nibbles(values, block_scales, factor):
    """Internal regression invariant: re-encode using the reference block factor."""
    positive_levels = np.array(E2M1_LEVELS[:8], dtype=np.float32)
    divided = values / (np.repeat(block_scales, 16, axis=1) * factor)
    magnitude = np.abs(divided)
    index = np.zeros(magnitude.shape, dtype=np.int64)
    for level in range(1, len(positive_levels)):
        mid = np.float32((positive_levels[level - 1] + positive_levels[level]) / np.float32(2.0))
        index += (magnitude > mid).astype(np.int64)
    return index + 8 * np.signbit(divided).astype(np.int64)


def m67_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


def m67_original_nibbles(blobs, facts, kind):
    spec = facts["converter"]["kinds"][kind]
    rows, out_cols = spec["logical_rows"], spec["output_cols"]
    packed = np.frombuffer(blobs["packed"], dtype=np.uint8).reshape(rows, out_cols // 2)
    original = np.empty((rows, out_cols), dtype=np.uint8)
    original[:, 0::2] = packed & 15
    original[:, 1::2] = packed >> 4
    return original

def m67_run_slice_checks(facts, module, blobs, info):
    """Call the live converter and independent reference on all 256 slices."""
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
        for e, k in SLICE_KEYS:
            raw = blobs[(e, k)]
            output = facts["slices"]["%s:%s" % (e, k)]["output"]
            weight, scale, amax, denominator, name, expert, rows = m67_make_inputs(raw, facts, k, int(e))
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, lambda: amax, lambda: denominator,
                name, expert, rows,
            )
            reference, block_scales, factor = m67_independent_reference(raw, facts, k)
            converted_bytes = converted.tobytes()
            reference_bytes = reference.tobytes()
            diff = m67_count_differing_bytes(converted_bytes, reference_bytes)
            differing += diff if m67_is_int(diff) and diff >= 0 else 10 ** 9
            n_finite = int(np.count_nonzero(np.isfinite(converted)))
            finite += n_finite
            nibbles = m67_recover_nibbles(converted, block_scales, factor)
            original = m67_original_nibbles(raw, facts, k)
            recovered = int(np.count_nonzero(nibbles == original))
            slice_ok = bool(
                converted.dtype == np.float32
                and list(converted.shape) == output["shape"]
                and converted.size == output["values"]
                and m67_sha256_bytes(converted_bytes) == output["sha256"]
                and m67_sha256_bytes(reference_bytes) == output["sha256"]
                and converted_bytes == reference_bytes
                and diff == 0
                and n_finite == output["values"]
                and bool(np.isfinite(reference).all())
                and recovered == output["values"]
            )
            result["slice_%s_%s" % (e, k)] = slice_ok
            digest_ok = digest_ok and m67_sha256_bytes(converted_bytes) == output["sha256"]
            digest_ok = digest_ok and m67_sha256_bytes(reference_bytes) == output["sha256"]
            exact_ok = exact_ok and converted_bytes == reference_bytes and diff == 0
            finite_ok = finite_ok and n_finite == output["values"] and bool(np.isfinite(reference).all())
            roundtrip_ok = roundtrip_ok and recovered == output["values"]
        aggregate_digest = m67_reference_aggregate_digest(facts)
        result["aggregate_slice_digests"] = bool(digest_ok and aggregate_digest == REFERENCE_OUTPUT_SHA256)
        result["aggregate_bit_exact"] = bool(exact_ok and differing == 0)
        result["finite_values"] = bool(finite_ok and finite == TOTAL_OUTPUT_VALUES)
        result["nibble_roundtrip_internal_only"] = bool(roundtrip_ok)
        all_ok = all(result[name] for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES)
        if all_ok:
            info.append(
                "live dequant: 128 experts x 2 kinds = 256 row-0 slices; converter and "
                "independent E2M1/E4M3 reference agree byte-for-byte on every slice"
            )
            info.append(
                "digests: 256/256 per-slice converter and reference outputs match the "
                "frozen F32 digests; aggregate output digest %s" % REFERENCE_OUTPUT_SHA256
            )
            info.append(
                "finite: %d/%d F32 values finite; differing converter/reference bytes "
                "%d/%d" % (finite, TOTAL_OUTPUT_VALUES, differing, TOTAL_OUTPUT_VALUES * 4)
            )
            info.append(
                "nibble roundtrip is an internal regression invariant only, not "
                "independent correctness proof: %d/%d nibbles recovered"
                % (finite, TOTAL_OUTPUT_VALUES)
            )
        else:
            info.append(
                "live dequant: NOT VERIFIED; some expert slices failed, no parity "
                "is asserted by this summary"
            )
    except Exception as exc:
        info.append("slice_checks_exception: %s: %s" % (type(exc).__name__, exc))
        info.append("live dequant: NOT MEASURED; no parity is asserted by this summary")
    return result, differing, finite

def m67_reference_aggregate_digest(facts):
    """Digest of the ordered per-slice output digests, pinned for the whole gate."""
    blob = "".join(
        "%s:%s:%s\n" % (e, k, facts["slices"]["%s:%s" % (e, k)]["output"]["sha256"])
        for e, k in SLICE_KEYS
    )
    return m67_sha256_bytes(blob.encode("ascii"))

def m67_run_cross_check(facts, module, info):
    """Verify M63 expert-0 prefix identity and reproduce M63's frozen outputs."""
    try:
        m67_blobs = m67_decode_slices(facts)
        m63_blobs = m67_decode_cross(facts)
        for kind in KINDS:
            for blob in BLOBS:
                short = m67_blobs[("0", kind)][blob]
                long = m63_blobs[("m63", kind)][blob]
                want_len = EXPECTED_CROSS["prefix_lengths"][kind][blob]
                if len(short) != want_len or not long.startswith(short):
                    info.append("cross_check: NOT VERIFIED; %s %s prefix mismatch" % (kind, blob))
                    return False
                if m67_sha256_bytes(short) != FROZEN_BLOBS[("0", kind, blob)][1]:
                    return False
                if m67_sha256_bytes(long) != FROZEN_CROSS_BLOBS[(kind, blob)][1]:
                    return False
        for kind, expected in (("w13", M63_W13_OUTPUT_SHA256), ("w2", M63_W2_OUTPUT_SHA256)):
            weight, scale, amax, denominator, name, expert, rows = m67_make_m63_inputs(
                m63_blobs[("m63", kind)], kind
            )
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, lambda: amax, lambda: denominator,
                name, expert, rows,
            )
            if m67_sha256_bytes(converted.tobytes()) != expected:
                info.append("cross_check: NOT VERIFIED; M63 %s output digest mismatch" % kind)
                return False
            if not bool(np.isfinite(converted).all()):
                return False
            first_row = converted[0:1]
            if m67_sha256_bytes(first_row.tobytes()) != FROZEN_OUTPUTS[("0", kind)][1]:
                info.append("cross_check: NOT VERIFIED; M67 row-0 digest mismatch for %s" % kind)
                return False
        info.append(
            "cross_check: M63 layer-6 expert-0 blobs contain the M67 row-0 blobs as "
            "exact byte prefixes and reproduce the frozen M63 w13 digest %s and w2 "
            "digest %s byte-for-byte; no parity beyond dequant is claimed"
            % (M63_W13_OUTPUT_SHA256, M63_W2_OUTPUT_SHA256)
        )
        return True
    except Exception as exc:
        info.append("cross_check_exception: %s: %s" % (type(exc).__name__, exc))
        info.append("cross_check: NOT MEASURED; no parity is asserted by this summary")
        return False

def m67_run_name_mapping(facts, module, info):
    """Lightweight live check of the converter's expert name mapping."""
    try:
        expected = facts["name_mapping"]
        if expected != EXPECTED_NAME_MAPPING:
            info.append("moe name mapping: NOT VERIFIED; contract identity mismatch")
            return False
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        dummy = object.__new__(cls)
        dummy.model_arch = getattr(gguf.MODEL_ARCH, expected["arch"])
        dummy.tensor_map = gguf.TensorNameMap(dummy.model_arch, expected["block_count"])
        dummy._packed_experts = {}
        for kind in KINDS:
            spec = expected["kinds"][kind]
            filtered, _ = cls.filter_tensors((spec["raw_name"], lambda: None))
            if filtered != spec["filtered_name"]:
                info.append("moe name mapping: NOT VERIFIED; %s filter mismatch" % kind)
                return False
            dummy._packed_experts[filtered] = lambda: torch.zeros(1, dtype=torch.float32)
            mapped = dummy.map_tensor_name(spec["converter_target"], try_suffixes=()) + ".weight"
            if mapped != spec["emitted_name"]:
                info.append("moe name mapping: NOT VERIFIED; %s target maps to %s" % (kind, mapped))
                return False
            emitted = list(dummy.modify_tensors(torch.empty(0), filtered, None))
            if len(emitted) != 1 or emitted[0][0] != spec["emitted_name"]:
                info.append("moe name mapping: NOT VERIFIED; %s modify_tensors name" % kind)
                return False
        info.append(
            "moe name mapping: layer-6 expert blobs map to blk.6.ffn_gate_up_exps.weight "
            "and blk.6.ffn_down_exps.weight (converter targets end in .gate_up_proj and "
            ".down_proj before map_tensor_name); no full tensor or engine run"
        )
        return True
    except Exception as exc:
        info.append("name_mapping_exception: %s: %s" % (type(exc).__name__, exc))
        info.append("moe name mapping: NOT MEASURED; no parity is asserted by this summary")
        return False

def m67_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = m67_verdict_counts
    trusted_build_summary = m67_build_summary
    trusted_json_bytes = m67_json_bytes
    trusted_write_json = m67_write_json
    trusted_sha256_bytes = m67_sha256_bytes
    trusted_check_summary_shape = m67_check_summary_shape
    trusted_fail_closed_summary = m67_fail_closed_summary
    trusted_neutralize_summary = m67_neutralize_summary
    trusted_display_path = m67_display_summary_path
    trusted_load_module = m67_load_converter_module
    trusted_run_slices = m67_run_slice_checks
    trusted_run_cross = m67_run_cross_check
    trusted_restore = _m67_restore_trusted_state
    trusted_check_transitive = m67_check_transitive_source_pins
    trusted_name_identity = m67_check_name_mapping_identity
    trusted_run_names = m67_run_name_mapping
    trusted_collect_snapshot = m67_collect_source_snapshot
    trusted_slice_coverage = m67_check_slice_coverage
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
    uncommitted_bootstrap = bool(bootstrap and not m67_is_canonical(summary_path, root))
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
        if uncommitted_bootstrap:
            info.append(
                "BOOTSTRAP PASS (uncommitted): the summary at %s is a first-time "
                "generation result, not the committed canonical gate result; "
                "exit 0 is generation-only and no committed digest was verified"
                % shown_path
            )
        if bootstrap:
            info.append(
                "generation-only: canonical committed-summary digest NOT VERIFIED; "
                "this bootstrap output authenticates no committed digest"
            )
        checker_sha = trusted_sha256(trusted_read_bytes(Path(__file__))).hexdigest()
        checks["frozen_contract"] = m67_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            m67_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["expert_coverage"] = m67_check_expert_coverage(facts)
        checks["slice_coverage"] = trusted_slice_coverage(facts, checks)
        checks["frozen_header_provenance"] = m67_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = m67_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = m67_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = m67_check_live_hash(
            root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256
        )
        checks["constants_live_sha256"] = m67_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = m67_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = m67_check_dependency_pins(facts)
        checks["converter_needles"] = m67_check_converter_needles(root, facts)
        checks["reference_spec"] = m67_check_reference_spec(facts)
        checks["embedded_slice_blobs"] = m67_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = m67_check_slice_identity(facts)
        checks["output_digest_pins"] = m67_check_output_pins(facts)
        checks["cross_check_identity"] = m67_check_cross_identity(facts)
        checks["moe_name_mapping"] = trusted_name_identity(facts)
        checks["scope_flags"] = m67_check_scope_flags(facts)
        checks["summary_expectations"] = m67_check_summary_expectations(facts)
        checks["no_network"] = m67_check_no_network()
        checks["no_probe_read"] = m67_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        if checks["committed_summary_authentic"]:
            info.append(BOOTSTRAP_INFO)
        else:
            info.append("bootstrap lineage: NOT VERIFIED on NO_GO; no lineage claim is asserted")
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        if integrity_ok:
            ok, source_snapshot = trusted_collect_snapshot(root, facts)
            checks["transitive_source_pins"] = ok
            if ok:
                module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
                blobs = m67_decode_slices(facts)
                computed, differing, finite = trusted_run_slices(facts, module, blobs, info)
                for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES:
                    checks[name] = bool(computed[name])
                checks["cross_check_reproduction"] = bool(trusted_run_cross(facts, module, info))
                checks["moe_name_mapping"] = bool(trusted_run_names(facts, module, info))
            else:
                info.append("transitive source pins failed; no external module was imported")
        else:
            info.append(
                "integrity gate closed: external converter and gguf modules were "
                "not imported; all live checks are False"
            )
        trusted_restore()
        evidence_ok = all(checks[name] for name in (
            "frozen_header_provenance", "frozen_contract", "embedded_slice_blobs", "no_network",
        ))
        if evidence_ok:
            info.append(
                "evidence: real HF expert slices from %s, header len %d, data base %d, "
                "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
                % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
            )
        else:
            info.append("provenance: NOT VERIFIED on NO_GO; no header or slice claim is asserted")
        if checks["embedded_slice_blobs"]:
            info.append(
                "slices: %d experts x %d kinds (w13 row 0 -> 1x2304, w2 row 0 -> "
                "1x1152), %d bounded expert slices embedded as base64"
                % (EXPERT_COUNT, len(KINDS), len(SLICE_KEYS))
            )
        else:
            info.append("slices: NOT VERIFIED on NO_GO; no embedded-slice claim is asserted")
        pins_ok = all(checks[name] for name in (
            "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
            "constants_live_sha256", "lazy_live_sha256", "dependency_pins", "converter_needles",
        ))
        if pins_ok:
            info.append(
                "pin closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s; "
                "%s sha256 %s"
                % (
                    CONVERTER_REL, CONVERTER_SHA256, BASE_REL, BASE_SHA256,
                    TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256, CONSTANTS_REL, CONSTANTS_SHA256,
                    LAZY_REL, LAZY_SHA256,
                )
            )
        else:
            info.append("pins: NOT VERIFIED on NO_GO; no dependency or converter claim is asserted")
        if checks["transitive_source_pins"]:
            info.append(
                "transitive source pins: %d Python files under conversion/ and gguf-py/gguf/ "
                "are frozen and verified before any import; no bytecode cache is read or "
                "written for pinned modules" % len(FROZEN_TRANSITIVE_FILES)
            )
        else:
            info.append(
                "transitive source pins: NOT VERIFIED on NO_GO; no source-snapshot claim is asserted"
            )
        m63_ok = bool(checks["cross_check_identity"] and checks["cross_check_reproduction"])
        if m63_ok:
            info.append(M63_RELATIONSHIP)
            info.append(DOC_NOTE)
        else:
            info.append("M63: NOT VERIFIED on NO_GO; no M63 cross-check claim is asserted")
            info.append(
                "scope: NOT VERIFIED on NO_GO; full section-3 item (b) remains NO_GO_BLOCKED"
            )
        info.append(CYCLE_AUDIT_REQUIRED)
        checks["run_completed"] = True
    except Exception as exc:
        info.append("exception: %s: %s" % (type(exc).__name__, exc))

    checks["sentinel_write"] = sentinel_ok
    checks["summary_shape"] = True
    checks["committed_summary_digest"] = True

    def assemble(path_value=None, generation_only_value=None):
        verdict, blocker, counts = trusted_verdict_counts(checks)
        shown = shown_path if path_value is None else path_value
        summary = trusted_build_summary(
            verdict, blocker, checks, counts, info, differing, finite, shown,
        )
        summary["generation_only"] = (
            bool(bootstrap) if generation_only_value is None else bool(generation_only_value)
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
    if summary["verdict"] != "PASS":
        info.append(
            "verdict NO_GO: parity NOT MEASURED / NOT VERIFIED; no engine run, "
            "no tensor or logits parity, no timing"
        )
    checks["summary_shape"] = trusted_check_summary_shape(summary)
    # Always measure the canonical-form (generation_only=false) summary digest.
    # It blocks non-bootstrap runs; bootstrap keeps it informational so a
    # first-time generation run can succeed before a digest pin exists.
    digest_ok = (
        trusted_sha256_bytes(
            trusted_json_bytes(assemble(SUMMARY_REL, generation_only_value=False))
        ) == EXPECTED_SUMMARY_SHA256
    )
    checks["committed_summary_digest"] = True if bootstrap else digest_ok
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


def m67_print_summary(summary):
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


def m67_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def m67_main(argv=None):
    trusted_run = m67_run_check
    trusted_print = m67_print_summary
    args = m67_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = trusted_run(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    trusted_print(summary)
    for line in summary["info"]:
        if line.startswith("BOOTSTRAP PASS (uncommitted):") or line.startswith("generation-only:"):
            print(line)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


_TRUSTED_BUILTINS_SNAPSHOT = dict(vars(builtins))
_TRUSTED_GLOBAL_NAMES = (
    "m67_verdict_counts", "m67_build_summary", "m67_json_bytes", "m67_sha256_bytes",
    "m67_check_summary_shape", "m67_write_json", "m67_fail_closed_summary",
    "m67_neutralize_summary", "m67_display_summary_path", "m67_load_json",
    "m67_is_sha256", "m67_is_int", "m67_check_frozen_contract",
    "m67_check_expert_coverage", "m67_check_slice_coverage",
    "m67_check_name_mapping_identity", "m67_run_name_mapping", "m67_decode_cross",
    "m67_make_m63_inputs",
    "m67_check_embedded_slice_blobs", "m67_check_slice_identity",
    "m67_check_output_pins", "m67_check_cross_identity",
    "m67_check_header_provenance", "m67_parse_byte_range", "m67_check_live_hash",
    "m67_check_needles", "m67_check_converter_needles",
    "m67_check_dependency_pins", "m67_check_reference_spec",
    "m67_check_scope_flags", "m67_check_summary_expectations",
    "m67_check_no_network", "m67_check_no_probe_read",
    "m67_check_transitive_source_pins", "m67_collect_source_snapshot",
    "m67_decode_slices", "m67_make_inputs", "m67_independent_e4m3_table",
    "m67_independent_reference", "m67_recover_nibbles", "m67_original_nibbles",
    "m67_count_differing_bytes", "m67_reference_aggregate_digest",
    "m67_load_converter_module", "m67_build_module_map",
    "m67_install_snapshot_loader", "m67_remove_snapshot_loader",
    "_m67_preload_external_modules", "m67_run_slice_checks", "m67_run_cross_check",
    "m67_blob_facts", "m67_read_text", "m67_strip_embedded_content",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _m67_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(m67_main())
