#!/usr/bin/env python3
"""Offline fail-closed MXFP8 w13/w2 dequant bit-exact gate for layers 20..23."""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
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
CONTRACT_REL = "tools/audit/MXFP8_DEQUANT_ALL128.json"
SUMMARY_REL = "tools/audit/M69_MXFP8_DEQUANT_ALL128_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
GGUF_WRITER_REL = "gguf-py/gguf/gguf_writer.py"
CONVERTER_FUNCTION = "_dequant_expert_chunk"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
LAYER_START = 20
LAYER_END = 24
LAYERS = tuple(range(LAYER_START, LAYER_END))
LAYER_KEYS = tuple(str(n) for n in LAYERS)
EXPERT_COUNT = 128
ROW = 0
EXPERT_KEYS = tuple(str(n) for n in range(EXPERT_COUNT))
KINDS = ("w13", "w2")
BLOBS = ("weight", "scale")
SLICE_KEYS = tuple(
    (layer, expert, kind) for layer in LAYER_KEYS for expert in EXPERT_KEYS for kind in KINDS
)

NOTE = (
    "fail-closed bit-exact MXFP8 expert dequant gate for the leading logical row "
    "of all 128 routed experts on all 4 MXFP8 layers 20..23; no full checkpoint, "
    "no engine run, no timing, no speed claim"
)
DESCRIPTION = (
    "M69 embeds 1024 bounded real HF MXFP8 expert weight slices fetched out of "
    "band: w13 row 0 (2304 F8_E4M3 weight bytes and 72 U8 scale bytes) and w2 "
    "row 0 (1152 weight bytes and 36 scale bytes) for each of the 128 routed "
    "experts on each of the 4 MXFP8 layers 20..23. The offline checker builds "
    "fake (128,1,cols) tensors, places the real row at the slice expert index, "
    "and calls the live converter _dequant_expert_chunk with that expert bound "
    "and rows=slice(0,1,1), amax=None and denominator=None. It compares float32 "
    "bytes with an independent E4M3/UE8M0 reference, the frozen output digest "
    "and an ordered aggregate digest. M64 verified expert 0 on all 4 layers; "
    "M51 and M52 verified layer-20 expert 0 w13/w2; M69 closes the cross "
    "product: all 128 experts on all 4 layers, row 0 only, which is evidence "
    "for union-resident MoE routing. Scope is dequant math only: no full "
    "checkpoint conversion, no tensor or logits parity, no engine run, no "
    "graph execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint "
    "and an independent ModelOpt reference; M64 verified expert 0 on all 4 "
    "layers, M51/M52 verified layer-20 expert 0, and M69 covers all 128 "
    "experts on all 4 MXFP8 layers row 0 only"
)
M64_RELATIONSHIP = (
    "M64 verified expert 0 on all 4 MXFP8 layers 20..23; M51 and M52 verified "
    "layer-20 expert 0 w13 and w2; M69 covers the cross product of all 128 "
    "experts on all 4 layers row 0 only"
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
    "m69_real_slices.json", "m69_digests.json",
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
GGUF_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
M51_OUTPUT_SHA256 = "5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4"
M52_OUTPUT_SHA256 = "a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32"
M64_OUTPUT_SHA256 = {
    ('20', 'w13'): '5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4',
    ('20', 'w2'): 'a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32',
    ('21', 'w13'): '97078edd339094567b089cfc96ee1c29ce0371af477b1fea2d4cd00a53c7fc9b',
    ('21', 'w2'): '5c5c17ccf3b24459294eab104f461f6d92d156984429b6511fec622c5fb74571',
    ('22', 'w13'): '4a5dc36d6d6f333c87973312fd97b450ed74de4f8c69fd7a07758ae07d192f14',
    ('22', 'w2'): '0bad2f027740df3c282ed00da899cea365aa00f93d885d2fe4f77e10e7de2655',
    ('23', 'w13'): '97032675f90063c51bb6a23ca95efec6baab72e4d1e8b884f112ef0804847010',
    ('23', 'w2'): 'a307e6a8e4270cf58cdbf815f5461789ef076a6fcc145af9f0a109272757ba87',
}

CROSS_CHECK_TARGET = (
    "target:" + ":".join(
        "%s:%s:%s" % (layer, kind, M64_OUTPUT_SHA256[(layer, kind)])
        for layer in LAYER_KEYS for kind in KINDS
    ) + ":" + M51_OUTPUT_SHA256 + ":" + M52_OUTPUT_SHA256
)
REFERENCE_OUTPUT_SHA256 = "7a16989b9ad64a5ba02b9f6254fa06b91abe2c87a18afd37fe475117a75e8eb1"
REFERENCE_TARGET = "target:" + REFERENCE_OUTPUT_SHA256
EXPECTED_SUMMARY_SHA256 = "c23786e19bdd6c6cfcca06fbc7d31363afe82e332cab035c62acc5e13a0e881f"
FETCHED_UTC = "2026-11-29T12:17:10.508712+00:00"

EXPECTED_AGGREGATE_ORDER = tuple(
    (layer, kind, expert)
    for layer in LAYER_KEYS for kind in KINDS for expert in EXPERT_KEYS
)

TOTAL_OUTPUT_VALUES = 1769472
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

FROZEN_BLOBS = {
    ('20', '0', 'w13', 'weight'): (2304, 'a7741e4345542b26c5ce54fb6efdb7c08fa6701267fbafaf87a9633eba751990', 4683688032, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '0', 'w13', 'scale'): (72, '98534bc137727ab5bab0f9837f0f46b78a5ee24c18b46b4426d945206769445e', 15831361632, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '1', 'w13', 'weight'): (2304, 'a45e3c75dc29112044a31b99f89db0acbb108fe08292395b5b1ebd93409201b0', 4688996448, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '1', 'w13', 'scale'): (72, 'ac3812edaa778453fceff6ed6085abbb5eab4494bb28e819f04c4126dd849cbb', 15831527520, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '2', 'w13', 'weight'): (2304, '76b4df4b776739d14cb362e6912da464c8ee99ee57a87db7390b9b154690f6b0', 4694304864, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '2', 'w13', 'scale'): (72, '4952092a33a11cb0465f7e48cd5784f3950650e2697dad7d9a3629f749e644ab', 15831693408, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '3', 'w13', 'weight'): (2304, '768fa1fb7c94c2b26b2f4158e5cedfbe1f74b7f010181da1f48ab8e986685445', 4699613280, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '3', 'w13', 'scale'): (72, 'b0e1ab9974277156d3552dc42be6ee3083f4626ad4ef1a4e65e883d73d36b409', 15831859296, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '4', 'w13', 'weight'): (2304, 'b4fdc0c5c9aa3b87b26e207ee381ed0ad9bd6f843247e3cdb04c291b584d3cfc', 4704921696, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '4', 'w13', 'scale'): (72, 'c6a726071471166be29c0ed52acdc5b1ed6e531c5a75a6a8d33af8548326f8f1', 15832025184, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '5', 'w13', 'weight'): (2304, 'f2b371a7b481499f2ad62858fdfe924131fd0aceb61e482916da7675de697eb8', 4710230112, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '5', 'w13', 'scale'): (72, 'f2782a4c0adfc3cb909283fee5ff14a15a30adc548ed770d331bf9ae29492937', 15832191072, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '6', 'w13', 'weight'): (2304, '4d286a58e14f0eadd6d08c698e0e9896fac12b9adac3b429f1d9c72a1961b559', 4715538528, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '6', 'w13', 'scale'): (72, 'b1b42036b8b6b751e4170f6342d30c49d43002eef93b8b416c15ce591bc42788', 15832356960, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '7', 'w13', 'weight'): (2304, '86b5e2f2742190b65eb50f0e83bd8306a2f7e15280e0d6432f3e56235f1d5363', 4720846944, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '7', 'w13', 'scale'): (72, '489b91dc9655d92ec5cc461ee46bba44175bdadee7339af823ad79a478568740', 15832522848, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '8', 'w13', 'weight'): (2304, '52becd6a083e848c2d61adbab046f869bd5fb64c771ebcd420e1afd7500e6fb4', 4726155360, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '8', 'w13', 'scale'): (72, 'f8f4775f51e67eccec96e519eceac6d6d0ed6a85c00f6919c63a6c5b38bdc5e4', 15832688736, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '9', 'w13', 'weight'): (2304, 'd2cf45e42e9ef6b2eb8fb6bfe2bed1f0a4898bfa227d7bef6764715a08f7d8d4', 4731463776, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '9', 'w13', 'scale'): (72, '445ddca1225d34fdcc55f3c4f128ff694aebbdc2a5d301cc54494e101c900894', 15832854624, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '10', 'w13', 'weight'): (2304, 'cc146906e349f6bd2d122adcd6f9a10ef62c9f30fe7eeb0b26b262518e265561', 4736772192, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '10', 'w13', 'scale'): (72, '63c64974f39f5b034e8eab24242494bb0de13922556a8fa7c46b14ed0f49b4d1', 15833020512, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '11', 'w13', 'weight'): (2304, '9bda216d23a6bd9dabdb33a33926b9f8be6dc88fdad58ba6b070d22d12197d6e', 4742080608, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '11', 'w13', 'scale'): (72, '1a38eac0a4faf4f996acfcc0f8e28914fa05c5ab1914390b745a563b93489b5a', 15833186400, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '12', 'w13', 'weight'): (2304, '56f1c6e9c7bf45c2e2f67529bf87e643be633246acb382cf3348a1d9fe529929', 4747389024, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '12', 'w13', 'scale'): (72, 'd5dfb87681311ec56be003cacb8f3314be08f4fa0f749e1ad82f4661d4dd4387', 15833352288, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '13', 'w13', 'weight'): (2304, '6ac89ec95bcc32fe40233aa7eb0a0377347f1cc39a5f6d6790abd326432aa895', 4752697440, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '13', 'w13', 'scale'): (72, '978f675d0e8fb17875540d19dda9aeefa96352987ee2b563258d667a999ece9c', 15833518176, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '14', 'w13', 'weight'): (2304, '36efefec9ad796dd4c3dcf279dc26e09f3942a3f9b788d651d175a8157fec40b', 4758005856, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '14', 'w13', 'scale'): (72, '1fe7dc6671aa71667bfcc09c719e25382b82f8d58f65d8910cca5cd89a0a5fa9', 15833684064, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '15', 'w13', 'weight'): (2304, '28e5deb856b02db40ec38fa26f6c95b798c09786d66759e71d21788c9bc2e02e', 4763314272, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '15', 'w13', 'scale'): (72, '64ad010f7924371c3aff2241c79dcf1534b37d3ec8b1521c0a74deec622ecdbb', 15833849952, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '16', 'w13', 'weight'): (2304, '4dc07559bc643471917c27e3589deb91ea590d5b4bb53aafab11f71906c60a0b', 4768622688, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '16', 'w13', 'scale'): (72, '623ecf409116d216c534dc95383fa05614aabe59d7f5d067c1e314dab7029df5', 15834015840, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '17', 'w13', 'weight'): (2304, '9e334423e79de9fb87678ca0a4939f544876f1448f7eaab4ee03427c6e8ca1aa', 4773931104, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '17', 'w13', 'scale'): (72, 'd169a3da47dbd97f2c9e41701c793da272e37fad3677cbc1c38cb37efdeaab31', 15834181728, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '18', 'w13', 'weight'): (2304, 'f695e06a3d6fae93dbc8ccc1cb12eb90433d954372a1b211e16b57929433bf9c', 4779239520, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '18', 'w13', 'scale'): (72, 'd949c20b03dfd5132b3914d072a837a06ae1ca88194c1a9983371c94573e223d', 15834347616, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '19', 'w13', 'weight'): (2304, 'a8a25999d1351336650c3ba5d9f9fd9e2eb1b4f027999f5a7f12fc94d7898c71', 4784547936, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '19', 'w13', 'scale'): (72, '5c5ddaf27c6518176f5992c9b0747c7b29bdaacb3827da82ad4a3e8367a03547', 15834513504, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '20', 'w13', 'weight'): (2304, '63d851c7ef96a2a1fe6fc9c55b499ad3b03dc038970fcfb86f31ab739e17fd8d', 4789856352, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '20', 'w13', 'scale'): (72, '7f44e7d10ae0f8b6a1f10091ba36ef20512d25c5d24829ff4c4abd7f30107664', 15834679392, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '21', 'w13', 'weight'): (2304, 'aa584b2f6d3b9f126fca43ea56eabcd4cc7ddc3f4d275ab463798fc024e1491a', 4795164768, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '21', 'w13', 'scale'): (72, 'e579689afb6b9efd00e34479d9dfa7fbf8eb2c14df974f7b2c6ce85bb8169f9c', 15834845280, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '22', 'w13', 'weight'): (2304, '713b07cd6869a3f023117a8d5356fbc7871dde0a1a349a9e4ffeb135cdb3caff', 4800473184, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '22', 'w13', 'scale'): (72, '35315c7045423a89c4ace33927d096b5c9719f05d2979384827021fec347b88b', 15835011168, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '23', 'w13', 'weight'): (2304, '00278aaebf0e8bc759669727432fc6ee1784a6b7d3ea14973a4d6de236b83574', 4805781600, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '23', 'w13', 'scale'): (72, '8d0963f6bbb429ef3e7db8547208c184d34d3f86e871d2e1c461c0debdc209d5', 15835177056, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '24', 'w13', 'weight'): (2304, '7a442441d09be3cc5bb34061919f963cb90cfd95ddf01bcf742b53a9591ed32a', 4811090016, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '24', 'w13', 'scale'): (72, '01e3fd86cc380d4e7ef66e5c37f5a45e6280af509d8e95a77b2a1c90c74e8fce', 15835342944, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '25', 'w13', 'weight'): (2304, 'c55de24282efa727577f5ad3a1bc93f85a0da4086eda4beeca3ca673b7f8efd2', 4816398432, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '25', 'w13', 'scale'): (72, '7121c2558d444ce3000bb73f0c2e5c4048b5949aec8b821efd0220f67647eb8e', 15835508832, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '26', 'w13', 'weight'): (2304, 'b8151ed4699932eef3e405b1d32ca38430fc93b316b5605d5674563221f9e5e6', 4821706848, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '26', 'w13', 'scale'): (72, 'f488c247468d99b78cb209ea602679f0162d7095a1f7a19a210bf39b98dc1944', 15835674720, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '27', 'w13', 'weight'): (2304, 'e6d7219b5b3a661d98dfa0440f99c7cd4f69b079a379f18e44bf1d9168ff2bb9', 4827015264, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '27', 'w13', 'scale'): (72, 'ae2b3259c3c12b451d5352603b932de4da3b1ef69e86dc1413d49b3e6142e394', 15835840608, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '28', 'w13', 'weight'): (2304, '668c968d46b0e5c62ae8fd0b4e19f5aaa72f5da9f9f59d14f6ca772ac0c84f00', 4832323680, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '28', 'w13', 'scale'): (72, 'b2cfad61df355337883486a579c9ab284124b388e083ba581b9ad60207709970', 15836006496, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '29', 'w13', 'weight'): (2304, '774338927abd04a6a2ea6ad769f50816b2f1024cfd3eaa9d8ae6883639a1557e', 4837632096, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '29', 'w13', 'scale'): (72, '5144e621c70168d8330e8fb8f4cf4d2e029cd04bb47daa6260ccc418725dbe58', 15836172384, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '30', 'w13', 'weight'): (2304, '8a1f6be4cd2f34f99068b3003b7d98200424926c7671d7cb6455dc634f48c39a', 4842940512, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '30', 'w13', 'scale'): (72, '3ae8a5841671ed3759c3d9eb53f89ac71389a798193a5e114512dd55157d31af', 15836338272, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '31', 'w13', 'weight'): (2304, '9261e0a164003f3bc9d491c005ebbec8472616f164333b4a6a1b9f53f88f5b58', 4848248928, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '31', 'w13', 'scale'): (72, 'aee324afde41515f3e198a92733b5c9633fcdcf67f681fdd75bdb039920019fb', 15836504160, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '32', 'w13', 'weight'): (2304, '84a5d4f81c84012088b928775906bbd0a4372fdfbcc8b3c659a8c1d33ee6e1e5', 4853557344, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '32', 'w13', 'scale'): (72, '05aa23cf1e8420844d746827e4700d5ad168d417a86d263776b72c67a37be4ec', 15836670048, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '33', 'w13', 'weight'): (2304, 'd5ef1ed5088c0da83934b03426111034d9e2d23cfcd57a627f93166f73912a75', 4858865760, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '33', 'w13', 'scale'): (72, '0bdfcc9bf40581c651deacb9c10f5a07a6f7c69fb33c45ae1a6b1562f18e32ec', 15836835936, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '34', 'w13', 'weight'): (2304, '7922517ddcd7f0ea0e742a32861603c8296da5232323a85a27afb12bab659903', 4864174176, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '34', 'w13', 'scale'): (72, 'f0f9f8da82104971635e77d016ab8387ddd9efdd56b886326d3b321fbed1ef51', 15837001824, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '35', 'w13', 'weight'): (2304, '0852c3039517f33ce71d34d2464b94537cbfbb6c663062435c7f8128a6eb0dfb', 4869482592, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '35', 'w13', 'scale'): (72, '08d6c33877959ce0ddbad6c76b9dc74d7759508c60adb61bceb67aa33559ff99', 15837167712, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '36', 'w13', 'weight'): (2304, 'b9f74238ac040a4002dcfef2794f35311153b213a3573c278970a901a40f4aa6', 4874791008, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '36', 'w13', 'scale'): (72, 'ac476b4680cb715478ea5e39086a80d22c17af874135af1e462289c0296d6550', 15837333600, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '37', 'w13', 'weight'): (2304, '23a02c9e12aa7a4c5cae6ac7c4425419649592cc8b25af6c19c8329f9f8f6d46', 4880099424, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '37', 'w13', 'scale'): (72, 'bd069844d07d655a822f1ddb6638dbec14fb7363a9859ed3e99b7e906fa751e3', 15837499488, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '38', 'w13', 'weight'): (2304, 'eb84990e148fac91739d7c0e3fe35e6112af59cc199e0293f274fdd5c038b000', 4885407840, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '38', 'w13', 'scale'): (72, '6e7f4b29a0c8cdeb76e9502cdb69d54b0685216709af5d469e75519ab3804c6f', 15837665376, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '39', 'w13', 'weight'): (2304, '5488e1bd543ede38eebe7778edc18102f3102936ad31bce5e1a383fa93418763', 4890716256, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '39', 'w13', 'scale'): (72, '0d1b3681a829f58a4c5ac4e056f17480aaad39aadd0fb13ed4cc260dc14bae34', 15837831264, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '40', 'w13', 'weight'): (2304, '93b280eaa45a68fc39db1432fa56c8c90f9ebc6c69370487598a94e2b2023214', 4896024672, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '40', 'w13', 'scale'): (72, 'a5489374993adba02593ac4b4b614de4e65d3c8fd069a312044db82ffad9aa60', 15837997152, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '41', 'w13', 'weight'): (2304, 'c87a5ceed3938da2fce8f6b61453579721bb7c16c67d16890d96d0c60537f703', 4901333088, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '41', 'w13', 'scale'): (72, 'bb5c926bfa8df8095c7236ae1ec1d2bdf059d6b9240a960014765ab7192849b5', 15838163040, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '42', 'w13', 'weight'): (2304, 'f25c5d31c5c9bf45c6d384a166ee2efcc2d3830b1004accb5f21af5cd98ef285', 4906641504, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '42', 'w13', 'scale'): (72, 'f44e26f46351ddd4604ba8c91f8d35ec6020f365f279a02ea155eccc5591d1e2', 15838328928, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '43', 'w13', 'weight'): (2304, '12978de2d9ab950262e455780e88dae570ffa0292297f3409ca08144356713aa', 4911949920, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '43', 'w13', 'scale'): (72, 'e018abe8215fe9c439aed088d09aa6003a6e8fe775e162f9845d0b8a55316677', 15838494816, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '44', 'w13', 'weight'): (2304, '2613eab145a1a3153077aee43498b29f2d5252698d2ee1ac8498c681505a589a', 4917258336, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '44', 'w13', 'scale'): (72, '1e8012a2adc15cc2660d48276f03ad98085e2c0cdd914639f5d832cd4cdd6366', 15838660704, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '45', 'w13', 'weight'): (2304, '6f27c8b6b663b9e82e232945e7400125bb92902414ae0360bc81ef642527c2ac', 4922566752, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '45', 'w13', 'scale'): (72, '36e01d06bdab3cdc4f98ec388698a8f2f0649d308fa3e9e1ca051449de7a8200', 15838826592, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '46', 'w13', 'weight'): (2304, '3fa3811a87ddad471db0e672ccca0e096d873352fe07db130e863a1b347c6c09', 4927875168, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '46', 'w13', 'scale'): (72, '2270926eb70972d5be0293f1008e2a1204f654fdd2d6ccd4ad6fbabde04ae3c4', 15838992480, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '47', 'w13', 'weight'): (2304, '915b8f8b2d8a249544a7c66634c03e8eb8eba3abc0c7319d23a65d5ef08b62aa', 4933183584, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '47', 'w13', 'scale'): (72, '1f097d2781917640ede8fb40b6df69fd0e40de9d9df3f3db801cad1846e8054d', 15839158368, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '48', 'w13', 'weight'): (2304, '9b8d0c4fb00dc3ae52f8fdf34137fac7cc728105d0edf390b7ad1c32a3d7a633', 4938492000, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '48', 'w13', 'scale'): (72, '6931415e227fc35c901c0e699f23651debd7ef42085a7bc92b2e312c81b6f182', 15839324256, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '49', 'w13', 'weight'): (2304, 'ab87777abe70fa7fcb75a12ea80754a5d77a76e2257323e673df222e8d985df9', 4943800416, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '49', 'w13', 'scale'): (72, 'b4d89c383f52e6fd919906f2661f2dc5d818055f29fdef1cf7588636fbde5dc3', 15839490144, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '50', 'w13', 'weight'): (2304, 'e4e41cc63cb17504e1494d7e5dde489095c07ef0fd9db19dd2a276c19b7a2a8f', 4949108832, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '50', 'w13', 'scale'): (72, 'e7077fce0e6f3a5725f8dedb7b57e0a590e8b03e32823fafd7cbf69dec785b53', 15839656032, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '51', 'w13', 'weight'): (2304, '51f200a70daa1377e3ecec0eec9610768abdb211539f953ca5d02e2e95322331', 4954417248, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '51', 'w13', 'scale'): (72, 'dd1e49f6b46303df08ea97f9ad7d9dec37fb1dfee933918d7e6ffc54434a094e', 15839821920, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '52', 'w13', 'weight'): (2304, '850c8042b62cf77ae59cf5ed0ebd575f6141794e7bd7f02c88624f7926450df7', 4959725664, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '52', 'w13', 'scale'): (72, '0ab8a8033954a4f0ab8ed57cb3d37ec2af0b3827d1553bb015094ba20c00c9d4', 15839987808, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '53', 'w13', 'weight'): (2304, 'c899d31774ef7b80e9b7888c2ae11d86011a8c7adbf95b82b03c9e5651345521', 4965034080, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '53', 'w13', 'scale'): (72, 'b46ffafd41f276d20c47a2b60fcfe2fb97631fd935ced6a25efcb658294ab546', 15840153696, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '54', 'w13', 'weight'): (2304, '8080d839259ce8da72f0c8a53af8814dae9b45ece2436464db053df3ffb2431c', 4970342496, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '54', 'w13', 'scale'): (72, '4ed32f549573d53c5270d600036d7a4275fc25101f02469956b1ae92d82610ed', 15840319584, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '55', 'w13', 'weight'): (2304, '43c429f22c55a401314b0ce4d43400d287a32a14c1d03c1ad393706ba74a73ab', 4975650912, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '55', 'w13', 'scale'): (72, 'b1b0e85ee9196a9850ed5c7a8da99e691d424834bfc34c4372c808e15490f829', 15840485472, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '56', 'w13', 'weight'): (2304, 'f75466c1a3e8ddbe11db29c9b34231ecb88830b66227ab481d40c99e18149e3a', 4980959328, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '56', 'w13', 'scale'): (72, '3781bce72ff75ec7be4115c8635a8016e6388abc799a48a3357559acdbe83391', 15840651360, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '57', 'w13', 'weight'): (2304, '36a2315d972db2599fed0eb5fa5e232464e9cb2c24c2995f17bcb3074e2c32df', 4986267744, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '57', 'w13', 'scale'): (72, 'addb87dceccdb9d426a875d8f36a3fe4b0ac0c9e63ab567a97db3f3afd9e9dba', 15840817248, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '58', 'w13', 'weight'): (2304, 'cfaa3f4b0ad46352080723afe5ad211b69a25564637a2cec912c517c91db03b9', 4991576160, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '58', 'w13', 'scale'): (72, 'b9af5759a8e888336a38c32615b8f246e64f5aac78b4a014a75dcb203fb09c26', 15840983136, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '59', 'w13', 'weight'): (2304, 'ba3b21c4922d1db98c38688f0430ea641e39aa6797c7fe457dcefe64654d4fd5', 4996884576, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '59', 'w13', 'scale'): (72, '106d19b79af7deaed8f63e8c826fb2378546f7d56ac5ceaa3aea3d401a038c2b', 15841149024, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '60', 'w13', 'weight'): (2304, '6ac802109f41772d61a39ea77af6147f1a44950d31dcc3d46302851b8c04174d', 5002192992, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '60', 'w13', 'scale'): (72, '6711f6df45f8cb3539b1641621094d28e47ebb688530ff7428f0f14660fb04b4', 15841314912, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '61', 'w13', 'weight'): (2304, '4410648aced360e761de0d7540578b48fd8c4afb8f600a4f282ed56f3659e93d', 5007501408, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '61', 'w13', 'scale'): (72, '13c008c3a8c3c518c6d5f6c1e6412c03942a0ee14157e7e8820540d59e1423a4', 15841480800, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '62', 'w13', 'weight'): (2304, '58322b9ceb5e6a7c620860ad86d7fc89ef08d19df6be6f89c37817671a03e51f', 5012809824, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '62', 'w13', 'scale'): (72, 'fea134b34860e748d6cbdacd170cce00f848da6e3e1499bbe3b420cc979b1906', 15841646688, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '63', 'w13', 'weight'): (2304, 'eb59cc4cae56708a49839728564df05c52c942cc2b62ea432881252cbeeb9c03', 5018118240, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '63', 'w13', 'scale'): (72, 'd6c1a739fea70178e02c28c02001ac4233821918c3217549d5ffadc0e29f44f3', 15841812576, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '64', 'w13', 'weight'): (2304, '6a85f5db97948e109269c2d504d83f0c3dc96871657d3dfd4636a570f9a0ee7c', 5023426656, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '64', 'w13', 'scale'): (72, '0f275bd5d69439f804bbfdafee543bbfc275a822aacb0f0bf78c64de674d7226', 15841978464, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '65', 'w13', 'weight'): (2304, 'c99e0392f486d1edefa007f918999bf29aa6207d90efdaddba0700414514bac1', 5028735072, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '65', 'w13', 'scale'): (72, '756bf72ea0c381018d56a7d6fcbd21c831ebf61019c20681f547ca752e8924aa', 15842144352, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '66', 'w13', 'weight'): (2304, 'bce56b6d4ebfa5d4d19aedda6f84d40fa5a1efaf62cd9cc58d250a4c3d05838e', 5034043488, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '66', 'w13', 'scale'): (72, '6d17e0ee2f150de0f4dcaf69e9ed54a7ed095d8917a8565a82f82e906c67ee9b', 15842310240, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '67', 'w13', 'weight'): (2304, '8f681be0c92faeb256ce1e1f69b97c30feabebe60e49ed99376578f0f90dc181', 5039351904, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '67', 'w13', 'scale'): (72, 'f389930078dff3d8e84f57ec68b79b2f66a021da9e899ee8d47c08c037dce598', 15842476128, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '68', 'w13', 'weight'): (2304, '613f529c0f4af860d19e3a387072505cbba3b66b576c9775c5ec996dcd064f97', 5044660320, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '68', 'w13', 'scale'): (72, 'b3013916483f7956561957529a344511d23f3803f1046699a6ad764465d49a7a', 15842642016, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '69', 'w13', 'weight'): (2304, 'fe39ada27531b712fe7b509c948794ce7a228e832674f6219c5c6a64f61b6d95', 5049968736, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '69', 'w13', 'scale'): (72, '7300a927f89ab380eca3bec6d62c4e25d6469bbff7df714fbde1a341bbe9b440', 15842807904, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '70', 'w13', 'weight'): (2304, '9aa35eba729dc7c2df956c274a02cf7fdccae63ead3b621efbe5188d26d6b225', 5055277152, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '70', 'w13', 'scale'): (72, 'fa61a1958ac45fca1c847cdbcfd4630601e44b71c1a96bc6e3c03a531288c1c9', 15842973792, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '71', 'w13', 'weight'): (2304, '70912dcf25ebc505b746ceca823ff9f6f60458b23620aaf78c1e104443495c27', 5060585568, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '71', 'w13', 'scale'): (72, '41e97f31a81a839baa3c7ae1fb3dd559b028d86cff71bb443ebde16932578031', 15843139680, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '72', 'w13', 'weight'): (2304, 'c1aca27fa1e0ba3358da49e8a96437885d6ee9ebf49c4107e4216cfd8666c5b3', 5065893984, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '72', 'w13', 'scale'): (72, 'f83926320a05a5c5d1f1055e1b73db5ea824e4725b53dd34b134aef2dcd8ad3b', 15843305568, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '73', 'w13', 'weight'): (2304, 'e05c3720f990c4fc05717432f6f449aa001852e79a0bef841316f5dc9b7ea520', 5071202400, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '73', 'w13', 'scale'): (72, '27ba586832412ef19b72459639f64e7a059ae70b009dbe46c21f9c6c0062e347', 15843471456, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '74', 'w13', 'weight'): (2304, 'b6db136fcfff0423628f19b98976bb6f02c846d4e7cda4b1e8ea75af4019742f', 5076510816, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '74', 'w13', 'scale'): (72, '714754d67765675f4beb8eec52b58d3014822db0300de2e1253f9553265609f5', 15843637344, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '75', 'w13', 'weight'): (2304, '9744710a8fa6d9b260dc36b625fef3a47f5036f3670bc13216c38e375aebbfd2', 5081819232, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '75', 'w13', 'scale'): (72, '8e2e0355d096a228664618a8c9cca1727867bdeab887573f37977835d253fe37', 15843803232, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '76', 'w13', 'weight'): (2304, '5a725991e58acb45bcc543323e6ada11f4143f9407dd3c68118d71fc6413ba9e', 5087127648, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '76', 'w13', 'scale'): (72, 'f88cf6c631835e422b38d76f674db37b50343c71b73204aa3005457196845e94', 15843969120, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '77', 'w13', 'weight'): (2304, '51298780663a22e1d1f1d409a6b3776c24681334358adf6227d706635ad35799', 5092436064, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '77', 'w13', 'scale'): (72, '836f4d5b2eef3206905f74caf39bb4084313718fbcea3ac385cfe0f4727b3fcc', 15844135008, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '78', 'w13', 'weight'): (2304, '502eb0a5a7409d3717fcf66e01efbc0a74b170210d34358573fb4b9ad1c3e5bc', 5097744480, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '78', 'w13', 'scale'): (72, 'c5e1faa9d4af7203538fd536e511731fcaf16be925f34a934a441e0d40035588', 15844300896, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '79', 'w13', 'weight'): (2304, '5422042f8fbe8df0d5bb0411bffebcf6fc4507db99ade1570934dbf4afcf590f', 5103052896, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '79', 'w13', 'scale'): (72, '4346fc2c9db12302d3e7863c8d5fa53572ae2e324be39a6706fdabe98d740577', 15844466784, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '80', 'w13', 'weight'): (2304, '4e1e89f07fa8aa0ea6707eed3407a1d05b58ef8c86c187befaefcbcf21c456ae', 5108361312, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '80', 'w13', 'scale'): (72, 'b0883140b0acc1ec53f084477b797000b9eed0a5334ea6cd355f972319cdcd8b', 15844632672, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '81', 'w13', 'weight'): (2304, '1ff00ddf9887c765e39272dfe95fb7a8c414eb3db9ecddff57319d84f78a44dd', 5113669728, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '81', 'w13', 'scale'): (72, '41141ed366491f19ca006c06a3442f08bf63b4062a1cce990ae4b04522758647', 15844798560, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '82', 'w13', 'weight'): (2304, '0a0cbc608176fcb3df5653ae4842e73c68870c341548895faddfa02443962b33', 5118978144, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '82', 'w13', 'scale'): (72, '0972345c6f66be21c997919afc5df7de1a2bb4e10e86c8bc8e60e8cbd5a42322', 15844964448, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '83', 'w13', 'weight'): (2304, 'f7a9baa704533973fd9bb1ab3a7cdfc0498fb44529416f1bad6d90bbb051057f', 5124286560, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '83', 'w13', 'scale'): (72, '519313a9237106ca4474af8d1f4c2135a3083ecb166f1d4100c6311d815169cf', 15845130336, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '84', 'w13', 'weight'): (2304, '4ca670493717b8db31f7c3c9cf8020e3db3e3581ec7b735b3fdd83f93ca1d49f', 5129594976, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '84', 'w13', 'scale'): (72, 'de9b2ab61274d5d5d65c64c63396cb22fec44208aa8e34127d5647ca6e08bf95', 15845296224, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '85', 'w13', 'weight'): (2304, '837bc1e63e574c4c6a6fab154b665624e9ff104845cd8406b51497ab6eca7226', 5134903392, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '85', 'w13', 'scale'): (72, 'e44f491538f35ba20a4b2b95fe2f2d7b7996103ec23de3a7d3952a5c843db787', 15845462112, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '86', 'w13', 'weight'): (2304, 'c50c98643c7abfa24931553a3c71203f9d7b854544825aa651896230d4e6df3e', 5140211808, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '86', 'w13', 'scale'): (72, 'b0f08f07e510c9740bd2660eeb939d34f37de276a05c826a337bda8c1648641c', 15845628000, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '87', 'w13', 'weight'): (2304, '69385c61def0279d8ca36128812d307875b09c7830c1ad9df7f4b186a47df86a', 5145520224, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '87', 'w13', 'scale'): (72, '7047f4513941368a5f9c5a37c9bc6a2a0401f07aaca561df28d334fbb3e4552e', 15845793888, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '88', 'w13', 'weight'): (2304, 'cebdebd6840d30a8f92277e8092c892d363b39c3353dcdc3fa2fc7921f96c164', 5150828640, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '88', 'w13', 'scale'): (72, '3917e6f5d9119720b6d58720a787945fe626500a52f3d7e69d862cb37b142694', 15845959776, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '89', 'w13', 'weight'): (2304, '11d21fe7a46a9488f3fce6f8ca70c157b85db2d89c87897c96893deecce6408b', 5156137056, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '89', 'w13', 'scale'): (72, 'be046220727e4dfb53ea3e7517eec175c627e17b5614d41da1af0d13730f63d3', 15846125664, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '90', 'w13', 'weight'): (2304, '21a65b2eac7eb55ad23b06199a0676f3cb0bf4a52bc8988e6b3c4ed22c804a30', 5161445472, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '90', 'w13', 'scale'): (72, 'a89e82fdecfc111b1316063e0252d2c1decbcf92e68d4334b56557155f55c7b8', 15846291552, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '91', 'w13', 'weight'): (2304, '336efbd0ded019160a8754e078b69c56b35fe8ef08394d4bdde472a7b031b9d9', 5166753888, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '91', 'w13', 'scale'): (72, 'e689c8576b84bfd9bab0324aa8cba29b7c672bdac3c262fb71e38ef1eb9d1b05', 15846457440, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '92', 'w13', 'weight'): (2304, '7e5cf420b7600e8cfe68e727c4c697910faf0d665ae71913492dbedbba616df7', 5172062304, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '92', 'w13', 'scale'): (72, '8049bb0b957f72e7b673dfc23e3976165764f078d77ecb3562a2f04e8a3b23b2', 15846623328, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '93', 'w13', 'weight'): (2304, '9c1d4862accc72ed3d11ccd4d92a7e031232efcc7994d0becdae387346a57a31', 5177370720, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '93', 'w13', 'scale'): (72, '86bc5de4f3c423014cda732ce8244d60dab0edfaa12016e7f5ca8338a54841e3', 15846789216, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '94', 'w13', 'weight'): (2304, 'fa55b16e375a2fd1a208572602593ea3234a96d154f4d0a3c7df9907b00fc80c', 5182679136, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '94', 'w13', 'scale'): (72, '07b5216b38f10e70ec0f7664be4160f5a8cf85457c0e41dba6282666e142e729', 15846955104, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '95', 'w13', 'weight'): (2304, 'dc5128fd96c96745e57338bfe95c9df0223078574fa6e3969bbdb118e2aaf97e', 5187987552, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '95', 'w13', 'scale'): (72, '762e4cd5764e686f1e24044bc4f9ee664899adde08314b28668525f55c74d695', 15847120992, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '96', 'w13', 'weight'): (2304, 'cf2651150249f4013dc3ad5ae4a182decf23f3c6df2a3f5a719a09e3f47ab69e', 5193295968, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '96', 'w13', 'scale'): (72, '875b346d6ac29cdc81ba93a3d9f49c00936fea5ce1b224cfde356ca243e5121c', 15847286880, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '97', 'w13', 'weight'): (2304, '1108d3b1adfdaed36b1143bab206b9eb57b44635982e4d41edb20a76bfb922ae', 5198604384, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '97', 'w13', 'scale'): (72, '2bb210e7d6364cc1ac73e890886be5d3cd05d184326edf36f3370899c8b1bd06', 15847452768, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '98', 'w13', 'weight'): (2304, '250aea9ca04da887c1765e0363f94296ea1263d558b34e8dbccfd154c1173e41', 5203912800, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '98', 'w13', 'scale'): (72, '0b8a09facf56535c6db9938bff2c5af0a31e15bc0bcd4d6a15aeface4cd06017', 15847618656, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '99', 'w13', 'weight'): (2304, '8ac16ffd3d469de5c750ee4ebfce233765d247859f0155a515e64e33606fe3c8', 5209221216, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '99', 'w13', 'scale'): (72, 'eefe9c28953ac48a3886f7d77682b96f09b5d75283a9e542faecf9e47863e8b0', 15847784544, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '100', 'w13', 'weight'): (2304, '12e65b0c5b042b3d938d7ceb4fb4d41c9c30fc42a3d323b40fa0a773627655ee', 5214529632, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '100', 'w13', 'scale'): (72, '6e24e5f50ea598f5ab1bae6dadb6289179e25f73c9cd4ffc2cd466d524bace13', 15847950432, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '101', 'w13', 'weight'): (2304, '97e3a48322b6de53e0a1fae621b7c794ea24dfb043b9a5de775767441fcd8851', 5219838048, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '101', 'w13', 'scale'): (72, '2aca3b98e170df59ca2104c57b07465d889f0b2ca6bc283a4865d6692cde8987', 15848116320, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '102', 'w13', 'weight'): (2304, '30571c782989934f1f7fcc09f7405517882f067e6a58a9f7d000b6935a7802f9', 5225146464, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '102', 'w13', 'scale'): (72, '8c91d3b198f05b4cef95e5b0c8365ab4bbafbe5a9cc36196f9a1cdc0a6c4da21', 15848282208, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '103', 'w13', 'weight'): (2304, '5e38b2b83bcd86cd581d566a7d18b41aa60094ce49b4b514927a7e1571b49575', 5230454880, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '103', 'w13', 'scale'): (72, '79aa3eb3c8943e38fb4c20071231651feae777311aa21ddbf1923a6230fef4f1', 15848448096, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '104', 'w13', 'weight'): (2304, '2f3f48bd95d677ae7dd5d150fb227c7d238a1149563390e1836d52d6be5be0cd', 5235763296, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '104', 'w13', 'scale'): (72, '0e8369b641d33d5f181e0ea3cadd6dc3de72474d0185297565bf9356ad6341eb', 15848613984, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '105', 'w13', 'weight'): (2304, 'fe56d6fdcd66366e5c19982c53c36fb070bca0567cfbdea4e53ec6f2598cbaec', 5241071712, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '105', 'w13', 'scale'): (72, '9d3468f6101f6750c4bd4273b5b3402da82c66208604b1dd9c8ebad5dbf06e89', 15848779872, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '106', 'w13', 'weight'): (2304, '6ccf78aff2ab9c55dffc90ffbba2c9196a063620217b3d7dd81817707186b049', 5246380128, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '106', 'w13', 'scale'): (72, '23e0ffb71c08ba4aafd5f70de3baced43d5b04678d89457e419176ae1df7c12d', 15848945760, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '107', 'w13', 'weight'): (2304, '9b7cc043bdaa1e09a65eb00ca6d5f3369f2adf2991aaf09debe27af60222fae7', 5251688544, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '107', 'w13', 'scale'): (72, 'a2a49241eeb5249ae8edf311050656a466cfba1380eb03333ae5b9dd7630fdf3', 15849111648, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '108', 'w13', 'weight'): (2304, '66d0cd9dc748e6ff72d659ac10e57d5a56524348938d528df232ab968a9cd71c', 5256996960, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '108', 'w13', 'scale'): (72, '786e070659d7296e55d30bf1d34860ac8d2fa2177a98a13c415d335363226bfd', 15849277536, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '109', 'w13', 'weight'): (2304, '28ec1ba0e483712146edb54fef007e4c3eef5ebd08f09c20df0a9cd4d8a39f0c', 5262305376, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '109', 'w13', 'scale'): (72, '2d3513e59399f8538eb05d3fbfe4f08a6c7439db7d4d7498d37f7c96abe526c2', 15849443424, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '110', 'w13', 'weight'): (2304, 'ed60ee46e90322de190c9e9c6b9fc9e3d1cbc52f33473e17c15fafe28b4654ba', 5267613792, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '110', 'w13', 'scale'): (72, '205f56aa1e6e73f198e243253454316f3994a033648fa9906fedf50cfb9c8f5f', 15849609312, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '111', 'w13', 'weight'): (2304, '3d79ceedd4bd982634387fc95a0e8b39cb6fcb78981d11e06c787434621a5a2d', 5272922208, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '111', 'w13', 'scale'): (72, '88b8d3077b9ff8960796c2d94ef51b65aa0c1e265d12c83d9950261b4fd7e6f8', 15849775200, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '112', 'w13', 'weight'): (2304, '83caaf31e3707bdcc7cec81b81d82934966b231307a009639eee1b3e66de3702', 5278230624, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '112', 'w13', 'scale'): (72, '0d8c3c48d61ca7d54482a120b29037d47647fbb308b2345c11f8f85cfc0449dd', 15849941088, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '113', 'w13', 'weight'): (2304, 'd4eae642aa3743ed7aa52fd29fbf2c3879870981f12838a6bfec288a03f6ffd4', 5283539040, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '113', 'w13', 'scale'): (72, '1f1f5f25f0aa152e7ca87ba11ff7bfd989d06bfb450ce9e30663403b42a9c1e8', 15850106976, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '114', 'w13', 'weight'): (2304, 'ec1cc13dcd5a208b564fe6bf460ee465f1de5ae023e1a1a7d2c3d441d860d525', 5288847456, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '114', 'w13', 'scale'): (72, 'd0e0436d4d2b19f9135e4d093e6fb6218aa0d121da4763496b13c14207640ddb', 15850272864, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '115', 'w13', 'weight'): (2304, '3cca80454f96d6ef9309195cf09cd58b5431a860d0c668e8a26530bc65129269', 5294155872, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '115', 'w13', 'scale'): (72, 'c997fa6a1e1451693889c4ad3f864c5aafa5c63d8520517ce481b358197839f5', 15850438752, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '116', 'w13', 'weight'): (2304, '8fead1ad786a7fe9063b02748549cd746ef1ea78eade4baf5c732c2173a52410', 5299464288, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '116', 'w13', 'scale'): (72, '8239f5fda38fc4b2f49672b4ba90591fa9dca43e9f0217e7568e54e89cfa45a0', 15850604640, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '117', 'w13', 'weight'): (2304, '55b0933be9d117f085527f5120a07a43af0ba31242254d52148de944c0b1072f', 5304772704, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '117', 'w13', 'scale'): (72, 'e85054574d9f4386132f745221b509cbb067dd5dfe643454acfe285a3a33c5a3', 15850770528, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '118', 'w13', 'weight'): (2304, 'bcd9212dd1b25d1daf01054b6b0476a7c9852d6a9c9d38f4b6525ab11f6ee006', 5310081120, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '118', 'w13', 'scale'): (72, '3a0735259a9eb14b294c19515ef1325ed63c90a95bc6d5d063355722ab5f8fe9', 15850936416, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '119', 'w13', 'weight'): (2304, 'af66701ef366ad0136d2d5e9a5adfb1c9675463ac887f1469e68cbcb0baf3364', 5315389536, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '119', 'w13', 'scale'): (72, '1154310e73a6bb02203f6344609f9d892174fdd79cb17cf8b20589ead7304529', 15851102304, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '120', 'w13', 'weight'): (2304, 'b26669acb1bda6d9f7ade57f840a154281544c1ffaebe96d77f905eb89bce1c8', 5320697952, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '120', 'w13', 'scale'): (72, '0a6b1d8080ba2b9f55e034b795f918ac0305cd6a2f9cc59689b0aed33fdff7da', 15851268192, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '121', 'w13', 'weight'): (2304, 'baa7528942313a65fb6e3e706774ff1e5b5ce067ef37e99ed536b28512d45010', 5326006368, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '121', 'w13', 'scale'): (72, '54c311ae5dd5f2a2c42ca39f5a93c40ad0a2539a433994f9ef0ffea4a84b56e1', 15851434080, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '122', 'w13', 'weight'): (2304, '137b7a033143575cd075ec8f0f769ddd2dd068206f39b0c91087440a1c41bd08', 5331314784, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '122', 'w13', 'scale'): (72, 'b1553d21e7c0b2d13ebd88870b7c4b6eb0fcd6f5eaa68add88c835c7791c1f36', 15851599968, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '123', 'w13', 'weight'): (2304, 'c68ff3142e77230044f71ddb0255cd5754dba319b81df99273af665704abfb4f', 5336623200, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '123', 'w13', 'scale'): (72, '8a49fac265438bb3faea81426d6e05a503d734507fe0a7ba39548275a3034c4a', 15851765856, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '124', 'w13', 'weight'): (2304, 'd6608793a2d2daa5d056a1e8534728c6aee1437190cea423c33da1addbe8e78e', 5341931616, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '124', 'w13', 'scale'): (72, 'e34201f9fa172be8b605c099c46f238fadcbb6341cedd7b5fd826685dcb8dfc8', 15851931744, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '125', 'w13', 'weight'): (2304, '8d484fe5bcbf24dc6d1084cb75354b7823c50cfb730fd31ba65f6c56800c4927', 5347240032, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '125', 'w13', 'scale'): (72, 'f9c61daa21e103297803ef60a38a443886d162197b79228b19cb745c5277d0e0', 15852097632, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '126', 'w13', 'weight'): (2304, '7cbae82f2b77b7516bbfa845e779cd2eeab7de269ca42fe1cc4a7906a5b34da8', 5352548448, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '126', 'w13', 'scale'): (72, 'd35fbe15902a2ff71b238417b3aa274d0243c59b1ec8ae24cd5bcdd0aa2f0c5a', 15852263520, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '127', 'w13', 'weight'): (2304, 'a55628fe709203635b57bf152df669a062267d0cb0f68dea83eaea55ab613834', 5357856864, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('20', '127', 'w13', 'scale'): (72, '37a5a3ebea427aef70b85d801994210a5be48c5e060856585c67ac6b6b42f658', 15852429408, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('20', '0', 'w2', 'weight'): (1152, 'cf78cdb3eaea063519995aceb4c21fca07067358c863ea9bc0a5f2c6fc43a885', 5363165280, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '0', 'w2', 'scale'): (36, '7fb300c0852491a98694440233769915660ae3869b4849fcfb721d7150719071', 15852595296, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '1', 'w2', 'weight'): (1152, '925029c89df8b5f2473664674cfe68c6fb535ee70ab8bd39a71533452f5d794a', 5365819488, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '1', 'w2', 'scale'): (36, '87277111e77a2cb4ae715a48c50284f4401fe814afcba4d0a43befa9dbb89218', 15852678240, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '2', 'w2', 'weight'): (1152, 'd24bf417359c09e27bbeb752ba61830f3ed399ec7fcfbfee5f95ab6c086dee74', 5368473696, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '2', 'w2', 'scale'): (36, '9ddc5e574e3b76e63e9a3715fee37deee5839ce36f70fa7bcd66440c5fcd0511', 15852761184, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '3', 'w2', 'weight'): (1152, '23196875abad40fd37308c3b29d59805bacc0d4573c630e381a607983d119a1d', 5371127904, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '3', 'w2', 'scale'): (36, '486e308d22776553b4045ee9189d9d81eeef0c8d83963ec88d524bcdad2ad898', 15852844128, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '4', 'w2', 'weight'): (1152, '69063899a08ee901099e65198c05f4c3480adb7f6a05a71ad50f7b34dce99ff6', 5373782112, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '4', 'w2', 'scale'): (36, '1ceda5ea7f5b3c296ff2f4694fad7a574a59079705de72993bda67438571866e', 15852927072, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '5', 'w2', 'weight'): (1152, '274b33f14ea47cf2eea146a4b06861bc8d8fbbbd5fc92a5936561185902f5716', 5376436320, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '5', 'w2', 'scale'): (36, '2a2f7da11915b1c5fb3483ac0aa883b900a70c1160283b8dd0eca5f30c68f698', 15853010016, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '6', 'w2', 'weight'): (1152, 'b9906a650bb3a7f09a20b217fd3168ba0ba02f2872378ac609bd7ffab63482de', 5379090528, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '6', 'w2', 'scale'): (36, 'afb36efec210590cd4ea7a89b039306b10fd2b1570a5b59aee4e3087c2e1e083', 15853092960, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '7', 'w2', 'weight'): (1152, '32bd02c005f058d9a073e8db1b6796c19f80a01f067eae80985417f4b4c442a5', 5381744736, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '7', 'w2', 'scale'): (36, 'db6e819792c2af02b21534368a61e75c15f31e38ca1b9298a6abdf6dc1262e56', 15853175904, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '8', 'w2', 'weight'): (1152, '55aa67bb8142df968193bff5e14f2660770e02491577b40cb1a6f90f8ea0232b', 5384398944, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '8', 'w2', 'scale'): (36, '3db37ce6c5cc042b043efe955090037d8eb5dbdaf9b80fe4486ec215ae3e5bb4', 15853258848, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '9', 'w2', 'weight'): (1152, 'b84c5a7fc211e222b6d058f1813983c18643626fa7d69aff438414d0e22f6e88', 5387053152, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '9', 'w2', 'scale'): (36, 'f65eed449f6b78b3d30a14aa2ec4f3826183fa0a2e82c4cd9ac1f5993e7e0f45', 15853341792, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '10', 'w2', 'weight'): (1152, 'e1627488e2241e308a4d582cd696812137e02456adca011e1dc3514d281da99d', 5389707360, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '10', 'w2', 'scale'): (36, '80d16f59fa0dbb75b64dca6499533d6114e9fd6a0d6d8d27ce08ab14feade56c', 15853424736, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '11', 'w2', 'weight'): (1152, '7076e65b69ebaf0c835c68ae561d32b9ddf8b51fc1ea253e5ffbd38c153f772f', 5392361568, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '11', 'w2', 'scale'): (36, '3e0e7e88c31ece26596b60a3f35fd9a81a74be4ccb39707509251e6c70ef998a', 15853507680, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '12', 'w2', 'weight'): (1152, '9168fbc689a32bc5fbcee84aacf9d58999556bd13844e2c410571a5b931de949', 5395015776, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '12', 'w2', 'scale'): (36, '136e8f999b2f4aea9365e62ade91a2e6486fa11d05b86ff961008615cea3b95c', 15853590624, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '13', 'w2', 'weight'): (1152, '0edf2687ffbd89a1c1d060549c9fe26394b93cdafda92265dab37a549b3d20d7', 5397669984, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '13', 'w2', 'scale'): (36, '966ecc19e5814ad8f2348210cd28e9df87760035979e896fdc47c495a8acbb72', 15853673568, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '14', 'w2', 'weight'): (1152, '602446b2069896493534e0046c5551b25c0dacb6d8b8e1248450d1edecc371aa', 5400324192, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '14', 'w2', 'scale'): (36, '42d707cc46a2626a667cd184e740623c935316976935179c63656eb09a6861a9', 15853756512, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '15', 'w2', 'weight'): (1152, '45bbfaf7ac6d5eb2328465752ec548f582c90f44f006553aa6a10861296b9a3f', 5402978400, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '15', 'w2', 'scale'): (36, '59f89c97b581afd723b094253a9e304c3e5e54ccc904b2cbbd640227878780cb', 15853839456, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '16', 'w2', 'weight'): (1152, '6e8d1ddef2cd1da0050a77c816f1b7ec02c7b8f93af5bcf13ba424ae0fb3d882', 5405632608, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '16', 'w2', 'scale'): (36, '09627667a402aa5dba275b0d5bfe391a506c90caaf625feb9c7b4ffdfc907ac2', 15853922400, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '17', 'w2', 'weight'): (1152, '5435d35c84a09693066aa9e7948ed58c524fc57c421fc435b730da9df7635132', 5408286816, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '17', 'w2', 'scale'): (36, '11f755557e729361ae7b3ee874b5f09708956a94fbef384affb896c4cb71b42f', 15854005344, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '18', 'w2', 'weight'): (1152, 'd9f0b7ba5a4696a67a8d499454bc59179b6f7b89b58c0163f4b4c9038e9e2309', 5410941024, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '18', 'w2', 'scale'): (36, '3bcf32f12ae13d523a381484d3dd3bb5a1fcdf1a2a1d70ed7969e23d35188ca3', 15854088288, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '19', 'w2', 'weight'): (1152, 'd53cab53f09d1faae1232c102a7e98f8b1c0e454eef61fb2ee46573c3b1ebad7', 5413595232, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '19', 'w2', 'scale'): (36, 'e0908eebe75185632b244d18704b7817032beff87ecdfbc51526e26a08b614dd', 15854171232, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '20', 'w2', 'weight'): (1152, '9c6b314a6b7d2cbe04a51c5889f1527ae6fb1385fdc1d0b24d7eabd5a8bd6bda', 5416249440, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '20', 'w2', 'scale'): (36, '971dda633e3d6305f2925aeff54ceeae149eb49d5383eda437360414fa4f7424', 15854254176, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '21', 'w2', 'weight'): (1152, '2de0f9f4ecd3d4183459949682451677c64d8004aa11030efd6e7f09b01139d8', 5418903648, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '21', 'w2', 'scale'): (36, '058793567732f461adc58f2b58e3f8529fa62ec8a1f0405c2c7556d5f4533353', 15854337120, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '22', 'w2', 'weight'): (1152, 'dc95cfb3f6d33b709cad3fcaa5f902591d959a12bf7b373fe7abf6aaf1bd15ac', 5421557856, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '22', 'w2', 'scale'): (36, '538f5b0ecf3549abcd18cfd94fc8aa2d5fd00a4631ccdb96f562a3f7080e2039', 15854420064, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '23', 'w2', 'weight'): (1152, 'f50c52843ac6747a066f8a682437736baf9d6d85488fd95366d62bda8904d004', 5424212064, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '23', 'w2', 'scale'): (36, '29f4af00d3faf0edebd3691e2c0a7014a8f11dc3e90e18a6655c58dfa27d563b', 15854503008, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '24', 'w2', 'weight'): (1152, '2822f43d02468d6dc4c47232e11c9977a12d85b2347b507e9b054b28bbcfa7a3', 5426866272, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '24', 'w2', 'scale'): (36, '71c7f74eadda7f6b134f38fb77a367d804658cdfe47185354631955e5c601355', 15854585952, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '25', 'w2', 'weight'): (1152, '767233366cdfec6073d50ac362b718fd5eee9f995dd442e94162f4461c07b2a8', 5429520480, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '25', 'w2', 'scale'): (36, '6980097e4df86172fc2680ef64593840d8c013a77524512c3db6b03506b95ee7', 15854668896, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '26', 'w2', 'weight'): (1152, '6129b769d86ebe02d60d82ce7f827978f2d4a13c78d777ed1637bd10c8db8677', 5432174688, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '26', 'w2', 'scale'): (36, '1d8c1d04ce888552fdb77e651a691cd378bf24bd5efb829b8c84c9d6141338a5', 15854751840, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '27', 'w2', 'weight'): (1152, '01ee86fdcda90feede9c6141add4e0558852cac4c393f68b27e8403c66b8b6f7', 5434828896, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '27', 'w2', 'scale'): (36, 'e888da15926cbd67f058d5089f8b1430677afc97f7dbd61e5bf1a644a1137f7b', 15854834784, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '28', 'w2', 'weight'): (1152, '8ab40de91b95e830621554b46d4d245cec74cd548cf8d110842bf6fb42d0af7b', 5437483104, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '28', 'w2', 'scale'): (36, '65f95d165d40156fffaf782428a7c2025073cda26ff5da8a5f8d232f20423f77', 15854917728, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '29', 'w2', 'weight'): (1152, '31c1357748cf15fea844c3f272567bf5af64293c6c7c1fca7d66e20d82120b5c', 5440137312, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '29', 'w2', 'scale'): (36, '4b397fbcba4f2c280821b3c300b398883c15c6962e60d0d6313253dd8516559b', 15855000672, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '30', 'w2', 'weight'): (1152, '6fe726885cd8ba20d15f72456da6dad355f3e797f4c6e1826870942cca1188b7', 5442791520, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '30', 'w2', 'scale'): (36, '731a0ca0cf9b54879d8a6acd8f95aa5c3b49ca7c3ab06a198c1ca25294514c44', 15855083616, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '31', 'w2', 'weight'): (1152, 'e56ed2ddf9626af362bf35d2c83665acfb510335616298c216fdf91421d3aeb0', 5445445728, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '31', 'w2', 'scale'): (36, '0141898c623179e0148aa1b7c8203b6f01c7214149b15f1aadbf803149803c5d', 15855166560, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '32', 'w2', 'weight'): (1152, '898bb36bf866c8c05a3c3686cb05a0e592f4a430d130ae7b2fee5159b6fc5b1f', 5448099936, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '32', 'w2', 'scale'): (36, '9122f225ee15e0a2f976971ae6e3cedb5aa788e80c44d2ff29490286d5e0d361', 15855249504, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '33', 'w2', 'weight'): (1152, 'de03e6cc73e3ea5ad59ab306c280b8039b8428376cd6820479cfe4e3089831f2', 5450754144, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '33', 'w2', 'scale'): (36, 'ff7be10fc73032ea3d6584930df09cf7751d31e5fdc41643f43749954074112e', 15855332448, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '34', 'w2', 'weight'): (1152, 'bb11f58c5b6caebf40175d620904a2a84f155ec878e16d7be0d766932121e4e6', 5453408352, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '34', 'w2', 'scale'): (36, '8eb624f9511b5553fb837307b8bd2c5249b9ebbce52838eb616f2c5099ceca8b', 15855415392, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '35', 'w2', 'weight'): (1152, '6e7ea047fc93ad36bb42708c0bee56017fbd5440481a7c2f3fea467937cbbde3', 5456062560, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '35', 'w2', 'scale'): (36, '7b92a0a9951a54ecdd9370e0f562bef2d6d8ffed56528fc0106cd80be782bcfd', 15855498336, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '36', 'w2', 'weight'): (1152, '799ab4e4dc0fbabd071a4edf7188ba59f6710cca06846fb35125d8be587f07f5', 5458716768, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '36', 'w2', 'scale'): (36, '831711db291e2ffd7416a7b7cafd1d086a698ae540cdab4879854d8246e20a7a', 15855581280, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '37', 'w2', 'weight'): (1152, '2417917ac8ff33e09ff2f6a0a2e3a7bdeea034d90b00cafd70df1ba0c8552c0a', 5461370976, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '37', 'w2', 'scale'): (36, 'e8ba44ad4138532c8e3feae9b805a417485c090f7e7c5cd8966df7f4f9a0b111', 15855664224, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '38', 'w2', 'weight'): (1152, 'cfc5bc2c7135d4d3cfbb934041c214e773a3d28ffefa8878badc852fa3e65dd4', 5464025184, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '38', 'w2', 'scale'): (36, '5efec0ee8833e6bec7e5b31b06d2c34ec9b00f47e2fab1e54d8b0a9a22abe03f', 15855747168, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '39', 'w2', 'weight'): (1152, '7fe0b026890ce21a17f21ebd477822754138fb7487ebb51d50ad020b0d1922ca', 5466679392, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '39', 'w2', 'scale'): (36, '90160c0dfc86e2df7f747c1715875ee28e186508de9d01a0cea658a371732aef', 15855830112, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '40', 'w2', 'weight'): (1152, '45b6adcbdabe2cb767d1a6357dc2c2529475b29e259297a005847958f50fdf5b', 5469333600, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '40', 'w2', 'scale'): (36, 'fef1193748425873de7d938548e82c2ba86bf466f5732116cc6aafc5c65c504e', 15855913056, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '41', 'w2', 'weight'): (1152, '8748c84510a75f936a0f7f00dcdee037c546a461e14b9a3303e8a379605c1090', 5471987808, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '41', 'w2', 'scale'): (36, '6e703927b5bb339d37672b20bf6d6cf111ae641982686b2234d1a994cebe8306', 15855996000, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '42', 'w2', 'weight'): (1152, '0287a19ac54a6a69dbc8c5f6fb0b4e328619353ba21324358ca858ce56267f02', 5474642016, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '42', 'w2', 'scale'): (36, '9e2577f14bb72397e7e9870cc1e6cc01dd05378a2edb7468427c96686d6899e7', 15856078944, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '43', 'w2', 'weight'): (1152, 'c4ac96707b1ca7bf1d89e70e507b6fc9fc0c02cd662f588e51de1b903ed33a9a', 5477296224, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '43', 'w2', 'scale'): (36, '23c5669fbd1bb82d0465566e0e0ca4abcaeec7194ec3bd1530ba3ad072d8dfe4', 15856161888, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '44', 'w2', 'weight'): (1152, '07b04e1fe3709a8c6fc81f991fb4f902996677852a57adb03446e7a0f13a09de', 5479950432, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '44', 'w2', 'scale'): (36, '29358362cd33d7c6fad9ce5faad529fa2db904bb8b6b908c4a13d79dc6bf009c', 15856244832, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '45', 'w2', 'weight'): (1152, 'd275d624fe74bb64fd9409ab109914a5850e0cca55b59b74af6bf9c9e83a7a4e', 5482604640, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '45', 'w2', 'scale'): (36, 'd95ba282d2ff766a0352a141e42ab78c4fe9e1e7020722decfea27587542aa24', 15856327776, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '46', 'w2', 'weight'): (1152, 'f87c6210e22cf9a51d5f185ebfcc31019bbae10c0bb8679f00b6f8967d85f343', 5485258848, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '46', 'w2', 'scale'): (36, 'eb0e628a8de6d37f01b4762e584c4ccd82e104f8e216d4fc4076ccf9bdbc5082', 15856410720, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '47', 'w2', 'weight'): (1152, '20da1562ebfce3bbb2dee2dd593d09fa1a4db1718a67928265786789e1bad049', 5487913056, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '47', 'w2', 'scale'): (36, '1716beb37b722395cf0b8fa50e61c8db975ca3a472669d912fd025f7e3aff212', 15856493664, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '48', 'w2', 'weight'): (1152, 'f600120c95cfd91ff11779971936df05f2cba54bcd925194db3ebb2673e3e3ab', 5490567264, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '48', 'w2', 'scale'): (36, '7b1a33e1f6ee69bbca6028543e9c5be55534365fce57fcbcce3bb9178e94dc29', 15856576608, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '49', 'w2', 'weight'): (1152, '3ec4080c92b3d5316d97c4812ef2c38f913853f8fe9063bbcd0ad0d5eaecb922', 5493221472, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '49', 'w2', 'scale'): (36, '5510c66beeca1b4bddb999f5c498a41b157e1353dd8ee511f4fd4274955f3177', 15856659552, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '50', 'w2', 'weight'): (1152, 'c06fd9a3110ffd3f6713120a79f85d7f888e00d86f1e0a307e7aa5b3392a6f34', 5495875680, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '50', 'w2', 'scale'): (36, 'bebcb92177f9360f331812e28d5eccdc2f870f12bfe46ee43d1e210e85126ba2', 15856742496, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '51', 'w2', 'weight'): (1152, '74d369f48b5cfa0ebb62d986635f607dba7a7ed2aa14ae272ece7494bf5c5ce7', 5498529888, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '51', 'w2', 'scale'): (36, 'e5ab8e7ea65818672f69dfa71f766a0854cc78711221a98bea9e12a69cf00347', 15856825440, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '52', 'w2', 'weight'): (1152, 'f80a0f7b9894d3e9540da60df6d6516de49f08154f51ddd9328cd1e26a420a78', 5501184096, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '52', 'w2', 'scale'): (36, 'ec72dbf56336e6d2d787cb07882bd9194a323253d73fedfc0e5b223f556c73d9', 15856908384, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '53', 'w2', 'weight'): (1152, '6dd2806cd3a4cca1abca531109b2f9e247b8404ea4d956ad388e734095be5742', 5503838304, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '53', 'w2', 'scale'): (36, 'bd49a3076571eddb45b9057b570c53a88594999e2bfba96eb0a7c19a28051a3b', 15856991328, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '54', 'w2', 'weight'): (1152, 'e9fccdcef589723797d8a634c1fb3bcbfd0d5112217156150630daa9df9737ec', 5506492512, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '54', 'w2', 'scale'): (36, 'a2370d060af4cfbae6c678bae4abedeb61de97252b7e656ea9860a7f9686705a', 15857074272, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '55', 'w2', 'weight'): (1152, 'e8424c16136a3e204d9e132f327b71cf99dd57f09150fe547359c4502cd0e813', 5509146720, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '55', 'w2', 'scale'): (36, 'ff0b330ae8d6e5fec239e4ae09cbd7fa5c99146b54c72454d3a43b7a3ad07902', 15857157216, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '56', 'w2', 'weight'): (1152, '5cfd0574cf5d416dd04c5fe323b04cfb1c64dbd9e9056449cb45a2f13aa09e92', 5511800928, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '56', 'w2', 'scale'): (36, '1617041ae18d919ddb4fc085c1c9dbeae9ba3a3c07c6a6d761c4faf55baa72a1', 15857240160, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '57', 'w2', 'weight'): (1152, '7d48cd97835b4ef5d6fbaf76c099c948efa3a25696509e88c3a99c24c40c9099', 5514455136, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '57', 'w2', 'scale'): (36, '593463b9b323eeaba9611768bbe6523443340a5c94d688b58726f24f12960991', 15857323104, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '58', 'w2', 'weight'): (1152, 'b790abd60f6c377bb8d6d4901c98169cc661499d82f4c6603c7abc4d40235b09', 5517109344, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '58', 'w2', 'scale'): (36, '85986ca15c8d41e350ba3a2828b08970bb9df02704760fdd7fbe2a4d5c480736', 15857406048, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '59', 'w2', 'weight'): (1152, '59201ff1dc5b65a9d3717d53754f063c2ddcb401e76367d1a888b43dbd6597ae', 5519763552, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '59', 'w2', 'scale'): (36, 'aa7affd0031063f89e2ddc4022dc5ee6d9660f2c5560df570031920ab279e6c8', 15857488992, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '60', 'w2', 'weight'): (1152, '0cbce99c71df7f446b3a2b521114c27eba4ad773d5d81a9754a36c994ae01aab', 5522417760, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '60', 'w2', 'scale'): (36, 'e338aac3fab60e46023b98535f8b2d7ad9a05cf3221f021606508d27986f4e37', 15857571936, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '61', 'w2', 'weight'): (1152, '1f45028618e08d48aa612a214edcf68287bdb75064a168e65cce6441a6ec1ec8', 5525071968, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '61', 'w2', 'scale'): (36, '8af71a7c285a1e2ae2ddc6faa0bfad17d3ee94b74b633836686865d019d8979b', 15857654880, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '62', 'w2', 'weight'): (1152, '5999175a0705cd749384a16350b3143341ab4ad782822a8d4652a114152e25af', 5527726176, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '62', 'w2', 'scale'): (36, '2b5c0c18cf9b4bbddc26277411f984dce8cced1425f732747d87e08fa5b9fb56', 15857737824, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '63', 'w2', 'weight'): (1152, '7344b701396f006fe91f26ebcbdcad3b2e14a2b943f92341c00d02d84732bf6b', 5530380384, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '63', 'w2', 'scale'): (36, 'f0349d1c77f56a7f4d79bbef14f1a9c2b844a61851ca3417849937f77e0076fa', 15857820768, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '64', 'w2', 'weight'): (1152, '4e2c37810e35ad2e6bc7cb8b8904ef8adb1a33cdbb245570fdf4b3239e74eeaf', 5533034592, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '64', 'w2', 'scale'): (36, 'ae623811b00f69a8035ff088c79e3938f61a0c4b3668e8fafd1e7e79781b0941', 15857903712, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '65', 'w2', 'weight'): (1152, '0ac0637916c5b197af7596fecffe238dbefc3d9778eeba1fabd8e7cf85a83a54', 5535688800, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '65', 'w2', 'scale'): (36, '36a255000e79aa5e188c7adc34197c9ec330b48fb0c7c7ec18b729edf50b2ec2', 15857986656, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '66', 'w2', 'weight'): (1152, '391baf74b3997a4a6a393e62678101d8669983daed0fc546e7bb13f9df892100', 5538343008, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '66', 'w2', 'scale'): (36, 'c3981748ab30b8d1d754484a9bbb75473dad9e97da9fd770459dd91f36269aff', 15858069600, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '67', 'w2', 'weight'): (1152, '68a44beaf8d529c8151d2820873d519c9188f56c11300166ad2d48d36f83fc78', 5540997216, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '67', 'w2', 'scale'): (36, '478c8a70364f604e30a6110130b53599ddde382ed25a7347061c90c6b1266c7e', 15858152544, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '68', 'w2', 'weight'): (1152, '60bf357cc6d10f2204ff85185e70c1a8faf49cd2ce0bb1f043d2b440b01b6814', 5543651424, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '68', 'w2', 'scale'): (36, '0d1d393ed4a01e4cc2f57fa2535419df911410532fe88a4e4ce2036d686968ca', 15858235488, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '69', 'w2', 'weight'): (1152, 'a15e0504d17236c90399179bc822ffd15962ae0d7da4ff77bb6ebcafbb7fb4a4', 5546305632, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '69', 'w2', 'scale'): (36, '34d708d05f4c536432b6a8772bbc7a5d893cc580b821a75d279e25f3b3103830', 15858318432, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '70', 'w2', 'weight'): (1152, '6f3cf422aaf15aaed9737ab15edffd21a5e62ccc53a9e6e48a05fd01a3b32bf6', 5548959840, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '70', 'w2', 'scale'): (36, 'a6ea110d982ca7a2c05553ca610a7d6ca93fc77b29fd3311e7affe5c795319bd', 15858401376, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '71', 'w2', 'weight'): (1152, 'baadcd71e27a31f4a2238aff7cc2da01cfcb631c5f5d385dd8e569bdeaf8d082', 5551614048, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '71', 'w2', 'scale'): (36, '28351c8a0bf51fc3e0a6e60964c9049ca25ca221abd3b45fda964e1cea0bedc8', 15858484320, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '72', 'w2', 'weight'): (1152, '4582660480c8ace48496a2f17212e35c7ad8e138d234b893163b7eb510daab5c', 5554268256, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '72', 'w2', 'scale'): (36, 'f45e97879654ddf450cdda429fe0a9e0336523a72da93c6c90259008ccc285f2', 15858567264, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '73', 'w2', 'weight'): (1152, 'f3496e95357544e906e1729862d3353c096ba5f68abd9493eb55bf33f3636ee6', 5556922464, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '73', 'w2', 'scale'): (36, 'd9c66da6fb16468348cf2743a3281315c914bfea8480d167b4a6536c9384c66c', 15858650208, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '74', 'w2', 'weight'): (1152, '2991ba4d99955520f16a084ccee2f8b4b0b9a498faac3253cb37b99eaf702f4d', 5559576672, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '74', 'w2', 'scale'): (36, 'ebecf27bf4942fc7f2f3ba790045221ae07b39c344be9ae7d85a60af69e74897', 15858733152, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '75', 'w2', 'weight'): (1152, '5c5102fe81c362e917145f1c998bcb56427cfb0d374dd84f1c65dab31baf70be', 5562230880, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '75', 'w2', 'scale'): (36, '9d95916edf95ea613253516fc444a57410bb4e8b7a212c637b7526cf062b834c', 15858816096, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '76', 'w2', 'weight'): (1152, '54b5a9411a63c4483ca37d345eeedb28b29091d8bdb25fe32eb55e65593d68f3', 5564885088, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '76', 'w2', 'scale'): (36, 'c2d13835cc69708d7a6935dfe6bcee455c6d8318e9c79b7f7daf807331534dc6', 15858899040, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '77', 'w2', 'weight'): (1152, '94d8b76d78961cbbe59261948c6eda20574963b034206b20c757c77ea6bd270a', 5567539296, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '77', 'w2', 'scale'): (36, '8de17f98bc688b55926ef00760c8edffffe90ad0d47e8111ba41667a9b05ccef', 15858981984, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '78', 'w2', 'weight'): (1152, 'c8fa30987cb05228644cfe255f6a7b69dd87ae299f940ce4beab19afc527fef9', 5570193504, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '78', 'w2', 'scale'): (36, '79101d1fa8781142af629cd61441674ccb517a33f6bed297400994f3c0c42590', 15859064928, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '79', 'w2', 'weight'): (1152, 'bce6af7bf52c583616649ace0eec21aa55dc1241fc254e1b3e33085fec4bd04c', 5572847712, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '79', 'w2', 'scale'): (36, '1928ec9e80ea31a02665572ae2ed417c62d2b0d4366b472a49883658402674b9', 15859147872, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '80', 'w2', 'weight'): (1152, '26771e019f12d7f8c9c0b47b5b3446db7fec96de315e62805a23e7d2f8d3682a', 5575501920, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '80', 'w2', 'scale'): (36, '1cee7610fb4785cb065403b6a13d22ba46fe84697e6551d5099153a4eecfec8c', 15859230816, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '81', 'w2', 'weight'): (1152, '9c6363cfec86481c9fc36830d66c157a3e79150230b735cfa53405fd07e2c29e', 5578156128, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '81', 'w2', 'scale'): (36, '7d3224aced8a5344d5d48a4bf1f805e559f581b530dadd3a76502b587d4e406e', 15859313760, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '82', 'w2', 'weight'): (1152, 'f9dee6137b00fdd079d0415681dd38b71517f691f4a287394cc982b51863e0e1', 5580810336, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '82', 'w2', 'scale'): (36, 'fca4f45fd27e117a2e298fee31898bf53e99d70919b256d1c243d64cff324b1e', 15859396704, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '83', 'w2', 'weight'): (1152, 'c907a77322fd8043902721e8aab78e01b40a3e0b1f9ca5b21248cb17e33ad03d', 5583464544, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '83', 'w2', 'scale'): (36, '40f69d00adb64c20212b390ea8a859ff43951bfe45c84d3f34ae5eb71239e76b', 15859479648, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '84', 'w2', 'weight'): (1152, '249ef309d1ccfe8d05f4d12ab43a84f021ddc871988a6d6dfd6c2468c4c58f82', 5586118752, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '84', 'w2', 'scale'): (36, '4cf766acfab8c837c047dd9269fad078f9d4e11bbfe78d5354a7ad254d40361d', 15859562592, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '85', 'w2', 'weight'): (1152, '10a7dd20fbeba65efe56adccfc74f9481668c802f4a48779bf406f38fc596d84', 5588772960, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '85', 'w2', 'scale'): (36, '83d1ba8f0eee0b08cf88cad8c1bc065102f5c1c6668dd836f480fa9397845f60', 15859645536, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '86', 'w2', 'weight'): (1152, 'ca7dd21cd2082fa7b3caa35c72d518861e00c1cfbbe94081243ff2750ca483fc', 5591427168, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '86', 'w2', 'scale'): (36, '389a06b5e214dd8ed8b07ec2f68f9445dcd2c251bf1c9ff7e966f2574c423d85', 15859728480, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '87', 'w2', 'weight'): (1152, 'fca8379e9edb027e3762093ffaded4d45827348c7e73b66988b13bfa39369795', 5594081376, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '87', 'w2', 'scale'): (36, 'a486abcb749c3368cc7b3511261992379d9a85472fe1fd11ad89a5fe26c4ed63', 15859811424, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '88', 'w2', 'weight'): (1152, 'c67c7f2d6644a9c033f0e102476513d7e44fa84d8be2f5a07757165f1b39f7e4', 5596735584, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '88', 'w2', 'scale'): (36, '8b84539e6dcd8e15e788db8323f5da38770bf7db9e8ca8ee4d0ab510a97565a6', 15859894368, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '89', 'w2', 'weight'): (1152, 'afa338beebfcce678a90de6bf159e8da42f427db0e0b185343cf47e9b1910f00', 5599389792, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '89', 'w2', 'scale'): (36, 'e58bb91154471201af3d13e137a724e2cfca4cb6b474dee3fa79ef16c7100384', 15859977312, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '90', 'w2', 'weight'): (1152, '247fdc36a660669d8c180c0b5d50e0523c24084259293c6210808641527b89e3', 5602044000, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '90', 'w2', 'scale'): (36, 'dcc943a88d9198c866fdd452e2bba3b6d7b1a04b5de69f3c584382fceefc6d67', 15860060256, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '91', 'w2', 'weight'): (1152, 'e4ab47487748fa63a314e6b07a97739d042a40b9d2f1fd3e86f51b9d6dcd102e', 5604698208, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '91', 'w2', 'scale'): (36, '590837e937b606f5aa8a3e829c0e2fc73f6c4fa896f9eb2ca2a1bdf5ce457528', 15860143200, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '92', 'w2', 'weight'): (1152, 'dde10dc279013a7d7a81715e35e605f68fe46cf12d2874f1341d0e002f7b696c', 5607352416, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '92', 'w2', 'scale'): (36, '1cd1870f17028e6138d56efe28dfd85cbf33f964f908ea2472ed227aa46e98f0', 15860226144, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '93', 'w2', 'weight'): (1152, 'd79fd398cd8d05fbc1d0fbd30afea91b49e712e01d07782a9b69275331a801d6', 5610006624, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '93', 'w2', 'scale'): (36, 'b0d43136e200a9fa331d211a9dbd2b7d6186ec086f36754b04518fcd17c220b8', 15860309088, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '94', 'w2', 'weight'): (1152, '405b3f97cc20b095be77b56692e007f21a260b6cab6f17019a900f326624c597', 5612660832, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '94', 'w2', 'scale'): (36, '7df0f16942cf807153c42e72eae940f483ec6ccc78787fb11c4f316e44c0f7c8', 15860392032, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '95', 'w2', 'weight'): (1152, '4141dde25aefee9442ef1159dced35302ebf739e2be9b1e9b28b9d7352400d11', 5615315040, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '95', 'w2', 'scale'): (36, '71b36540366398e2baba54cfca48f224075930d3cd8a6eac9e2f39c88ab8613b', 15860474976, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '96', 'w2', 'weight'): (1152, '4daec528a8faa7bb546d928cfa0c1e85c103dae96c3a6b5e6aba07d38645ac14', 5617969248, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '96', 'w2', 'scale'): (36, '6932405760813c9e3d005236d7565e2d1a126c190159ba86a12ffd4e49fd81af', 15860557920, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '97', 'w2', 'weight'): (1152, '0c72e141dd41e62d7cebb37a951ffc23bcf5f7243b10badcf8a1cda8c9dd07cd', 5620623456, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '97', 'w2', 'scale'): (36, 'c517973bf8189e27df447ca2c9001590c48e48d008c9e6b7ded46c75dc67d0ae', 15860640864, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '98', 'w2', 'weight'): (1152, '46e96c521d8f787dc1b7ccae62308cd3bac1189a3c729cb9c16860b84cd7916d', 5623277664, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '98', 'w2', 'scale'): (36, '4fd49395daa8d0bdaf2972facbb6e4f50bdda946ba3d4698a7f331e8132aca1e', 15860723808, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '99', 'w2', 'weight'): (1152, '701f9886889ae212a2f83172e0684f0c0e823076306c7bf568f543c8001ae2af', 5625931872, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '99', 'w2', 'scale'): (36, '82f8228abf82a9eb2f092734532c03ef4878e9efcf4754929e98b5f7ba58c7c2', 15860806752, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '100', 'w2', 'weight'): (1152, 'ac6f64193afbb7a5a0217ce1f5210266f8924733922c4396be66bb8abe747e5a', 5628586080, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '100', 'w2', 'scale'): (36, '2906298571bddcf045925526d3d2f9217468e4d215f8299d3d4be1b6b796d323', 15860889696, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '101', 'w2', 'weight'): (1152, 'cf0ad18633f379be217b1f432b86ad09ab948e156981bb3d5f69dd5e2ed981da', 5631240288, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '101', 'w2', 'scale'): (36, '3683c849f53847127977a0447c4d2227aaf1bd5781e64220903c896d832bbd65', 15860972640, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '102', 'w2', 'weight'): (1152, '7cfdf3261040eb5d3c5950f0b1e07dedfc5c8c269e9d79bbaf21a80df34c43b6', 5633894496, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '102', 'w2', 'scale'): (36, '4922da0e4b4780480edf3008b4ebf0365825dd80d889733d84bdf38d5807e60d', 15861055584, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '103', 'w2', 'weight'): (1152, 'ad99c9ef4e21d42f757017af680598966e7810403c9ee7ce5a2ff85ad51a0e64', 5636548704, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '103', 'w2', 'scale'): (36, '81619fc97221fc0a92334200e54eb1af64b0b228099f37cd046be28020afc67f', 15861138528, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '104', 'w2', 'weight'): (1152, '31c1de90841e9f2ed061a6160055058452a5ed4037a8160cacf09278dfbc1d60', 5639202912, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '104', 'w2', 'scale'): (36, '55b183da0f2a0746849f10d7bf9ac35986e89877ad978657cc17abd96c643e1d', 15861221472, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '105', 'w2', 'weight'): (1152, 'ea84f94beca06c1aef14de725721cc9cb6ba6ab5387d492dd0008694d7036592', 5641857120, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '105', 'w2', 'scale'): (36, '8366a72957777f63806970ab221849ae97ee67a97af368579bfa40e22a3ed83d', 15861304416, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '106', 'w2', 'weight'): (1152, '99a57d0ebae9ed8a801b57b3871992a614cfe7337806758e809cce18d94c9c94', 5644511328, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '106', 'w2', 'scale'): (36, 'e1b4815240680910ed0e5b8ebb5640def046120419c92050e657cd9664e25721', 15861387360, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '107', 'w2', 'weight'): (1152, 'cfe2fcec683535cb039cedc03e7117b74cc4c34e5a9e81f57c62e5e79712f06a', 5647165536, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '107', 'w2', 'scale'): (36, 'ed93a6cc6b3f803533330873727d34ae6660f5d53f6c42c4c0e2ebdbfe0a1919', 15861470304, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '108', 'w2', 'weight'): (1152, '6be0be86f3fc4fa1c5d45f39d2e8749ffbc41f8930a23cb2a26e2658f0cf2385', 5649819744, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '108', 'w2', 'scale'): (36, '1617603a6b04873acbaf4d20061afc6c98452732eab5752ec9ab02c10d8a8e45', 15861553248, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '109', 'w2', 'weight'): (1152, '6d3be0ecf233dae6c0ff6473cc2abadc3d219b644dd3dba9b776c674234d6e7f', 5652473952, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '109', 'w2', 'scale'): (36, '9ecfc2787365465de6d320c6b2599b74a8bb058b0cb98485d04bb4569cb9b4e7', 15861636192, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '110', 'w2', 'weight'): (1152, '5cc1893b48262f78bdba48b88f67d79cb7758d262160864065f14053ada4ba44', 5655128160, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '110', 'w2', 'scale'): (36, 'bb0bc25dce405f5b13fbdfcc7cca23e68fa8db1d422eb00d9cd295aa2fe9da5c', 15861719136, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '111', 'w2', 'weight'): (1152, '54c58c57214fcf4ac9a133e8e405afa077a43ca33883ee7bd60152260d8ea5b6', 5657782368, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '111', 'w2', 'scale'): (36, 'b600e78cea5afa1c5ed7a25d684e613daf0e42fc93fc69228bef575e79f0b546', 15861802080, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '112', 'w2', 'weight'): (1152, '0aa3e026264467e92c7704f261526c52c11efb1899b97b0120119a985e5ad627', 5660436576, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '112', 'w2', 'scale'): (36, 'cdd8c735adea1be07d0e41335d7b2ae5a11c3c04d12c5677d75bba319e524f53', 15861885024, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '113', 'w2', 'weight'): (1152, '1cfb46a0011834845000435d7857a0430f3de03aee46c7dbb766a228a8cbfb62', 5663090784, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '113', 'w2', 'scale'): (36, '2549f252e77d2cbf700b9349bcbc170709fd53aeeba6dabe579b2bac7448aa62', 15861967968, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '114', 'w2', 'weight'): (1152, '31f1413c221e4570509c36eb2dc81096e1b9e92dd1db93eec4b0cc6e5fdf8810', 5665744992, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '114', 'w2', 'scale'): (36, '869b27e15501e5c0947bfd465e42604076ee446881d9a0afd52727f136f9622c', 15862050912, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '115', 'w2', 'weight'): (1152, 'cc708990a83c577d1b939058d4a36ba1341b779352ba7eba97f9bf8a68bcdb19', 5668399200, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '115', 'w2', 'scale'): (36, '8f48d746532ded70e74f3083c32d9150f450e6f66f2b128b361ccfe59204287a', 15862133856, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '116', 'w2', 'weight'): (1152, '9fce6882a35fca5d164506009a0a25b9f7375dbe4a9ead5a5d16e46d99a47ae1', 5671053408, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '116', 'w2', 'scale'): (36, '17bdf69b8646607115db06cd4ca004b0b5e94bd97400248587dbab925c946669', 15862216800, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '117', 'w2', 'weight'): (1152, '82b82c45bb1bd8275783d70cea8c022339cfd46fbf6d736d31499e97bf674108', 5673707616, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '117', 'w2', 'scale'): (36, 'b9b96c3267c704efac26e45261af0b85a1a8ec2e4dd5cc3cfcf853b764cca5a4', 15862299744, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '118', 'w2', 'weight'): (1152, 'dee93fe57941c526db375afd95646c1a20105e05886fa2c0d2517619492516e6', 5676361824, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '118', 'w2', 'scale'): (36, 'e33e0b7de2317230f2e527e19c4462ed0d6bf50e2269187fe7f217188ae9537f', 15862382688, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '119', 'w2', 'weight'): (1152, 'd5120aa467513570dfc5b4171a7e147d5d7c5634c336f086aebc15e23a30c6db', 5679016032, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '119', 'w2', 'scale'): (36, '1254bb1a402018ee245d48686f473500d225583e66ac54bb43405ba0ebe5beb3', 15862465632, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '120', 'w2', 'weight'): (1152, '2a4c0184b2f3513de0f6ea724d5f9a370d2061bd1722aa5b20bef9431a8e00ef', 5681670240, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '120', 'w2', 'scale'): (36, 'cd653fbf439813a450066ed2befb58c592650831bf8e0d2683ec75977eaf9022', 15862548576, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '121', 'w2', 'weight'): (1152, '7e6da530a26361cce959247920658b09773254f02bbdefdbab19bdcdc6341d7e', 5684324448, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '121', 'w2', 'scale'): (36, '4005bd6fec246bfe452406b285483536a2e22c87a5cb4a726134280373062a3e', 15862631520, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '122', 'w2', 'weight'): (1152, '0d299538bf5cfcfe8a5bc2dfea000f672bcac701afcd4beece3de8cd9b4e21d7', 5686978656, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '122', 'w2', 'scale'): (36, '4adee655b55bfafb5dd4c12901032270ed8b372ed0cbcc923083838e1bc517f0', 15862714464, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '123', 'w2', 'weight'): (1152, 'aac585e51b977197d8f0f9ae9f619a5baf5ef9c773e7dfbce8d23902a79fb4d1', 5689632864, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '123', 'w2', 'scale'): (36, '46cc9cde14f4497dcfbf44dc6f417598a7b3849b4b1c4001db0b492e825a5b4e', 15862797408, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '124', 'w2', 'weight'): (1152, 'b828281c19e30ae52d62cbf5c97d55be21a9d8f1a73b897af97be98e707360cc', 5692287072, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '124', 'w2', 'scale'): (36, 'aff94af2d3b7f7ef3d0bf519db8f31f223e990e71b7df50c5bd874af2806d082', 15862880352, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '125', 'w2', 'weight'): (1152, 'b8aa1ffab9f6060f2fdf9cc70ef4a8b3bf74a62db12f5217313197d73a711e22', 5694941280, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '125', 'w2', 'scale'): (36, 'e7aac51f87d92d3ecfe3a7a2aae9f5ccb22d1a4b2affade9bd29600157a59f04', 15862963296, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '126', 'w2', 'weight'): (1152, 'fad3b82857fef409c59876c13f1f0ca2ca95496391853a2fab37d521bb924376', 5697595488, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '126', 'w2', 'scale'): (36, 'f02b3f0e3aed64551755540471b8cae92572b22cdd91363a48bbe0df12f9efb9', 15863046240, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('20', '127', 'w2', 'weight'): (1152, 'e68cc1feb50bdd3ba44198ff7aa39ae22c057f911086ca043a879b03d0fa6b3d', 5700249696, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('20', '127', 'w2', 'scale'): (36, 'e437b2c28e1e3fc8c08ccbc8ab4c1768b70a87bd4874c703241e72f2fd9be6d8', 15863129184, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '0', 'w13', 'weight'): (2304, '21029e7e1b1c0797fac167dcb2c3606e0336ba15e1133f5ced522e7131a7fc51', 5702903904, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '0', 'w13', 'scale'): (72, '9aa6c7f48aeba8426ca20231a0e381ef5a10c6a923634477c64679f393a2e1df', 15863212128, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '1', 'w13', 'weight'): (2304, 'd04bc8aa843bf664c5d78405bf9454be047507e2261b4ef514025c705e3b2123', 5708212320, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '1', 'w13', 'scale'): (72, 'aa035e3f0ea5d3e54031c25962d630a6018f46d5bae204c8e8cd5831e3ada461', 15863378016, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '2', 'w13', 'weight'): (2304, '8c47856aef90611907b232fb3f810c641570101dc6195f447a2841f3c6a2ac22', 5713520736, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '2', 'w13', 'scale'): (72, '003874e7e74f4f9d408f04c70254d2dd40b0ac265c3bd92d41d954b463998813', 15863543904, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '3', 'w13', 'weight'): (2304, 'e567b52da8534b18e17e3d7b3a7aab19645a0e5c42f180dce38a907399fda7b3', 5718829152, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '3', 'w13', 'scale'): (72, '57fc64e216617818e460a266edbd3635ecea94a8435fe9b1506b30289a1f9445', 15863709792, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '4', 'w13', 'weight'): (2304, 'e7085123e480d1daaea431068f18ad355d6e359cd1d96104db70bd57660f1887', 5724137568, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '4', 'w13', 'scale'): (72, '2a4c2ea44c56274f4ebaaf077736be0caf1eff89e654740b6a31276807b3eb96', 15863875680, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '5', 'w13', 'weight'): (2304, 'f6abaf8c4406ae69b0f3461398d5874ff8309d8b5f418b2793b5a74254cf8d97', 5729445984, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '5', 'w13', 'scale'): (72, '2775f5a97ea2b07bbc4e069469ad1159dbe5e6cd6b00327e5bfc0e5f241055e4', 15864041568, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '6', 'w13', 'weight'): (2304, '6a0b5a192537a1e24eeb62487081da19365ca22b503d87cbbad130a8c708fe19', 5734754400, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '6', 'w13', 'scale'): (72, '334877dffa1e56c5cdc1c2fc92d91c00868176aac219974f93c37a4c2196e0fa', 15864207456, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '7', 'w13', 'weight'): (2304, 'bf33d2628b9fca54048db537cbbfd8abdca0baf9b49e4f467c426d79210f11da', 5740062816, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '7', 'w13', 'scale'): (72, 'b3bc5f3e7201a01069eb2e1ba6a2a4120ab34f88a22f3e924a49b4769f3dcac4', 15864373344, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '8', 'w13', 'weight'): (2304, 'c01587c8dfcba99ff51b7252f98089d21f5bba97697b768a0e750e8702f85daa', 5745371232, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '8', 'w13', 'scale'): (72, 'fc01d9d49b7a884f2133737c14afe8814e9d664c9e2d408c3981ab2e0fe6a543', 15864539232, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '9', 'w13', 'weight'): (2304, '7f37a0c6027d9048d7d3e34a8898fbfaa426d1458438d2287c29769f5e1d1a2f', 5750679648, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '9', 'w13', 'scale'): (72, '5fb805e2cd4324995ae309ef485f6fd835ab77daa82c990d2994b9070a8484ec', 15864705120, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '10', 'w13', 'weight'): (2304, 'daeabe0090f0babe97061ebc32ca52aca48ae44e8b0376b2d3f8300b2efd673c', 5755988064, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '10', 'w13', 'scale'): (72, 'eb056dc3d32a4d612f5ec839f227ba529f10991551bfdfc559c03318a8a2e3a2', 15864871008, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '11', 'w13', 'weight'): (2304, 'c7a6066178cecc7f0570ab6370cdce87cc30642b3af4f9648aa283bb9c846a7c', 5761296480, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '11', 'w13', 'scale'): (72, '08d36b3fa74014b11164ec705c73a9cf07516bdf202ab74b924c6495b00a74f5', 15865036896, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '12', 'w13', 'weight'): (2304, 'c358ebb54f9e87ca8c007b353d01b064bb3d180ceb471fbf35d5f2e9f1de7092', 5766604896, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '12', 'w13', 'scale'): (72, '053020bda0716d0f0044170f9589ade8d653e77dea0cb1caf719b87e1a7e5f97', 15865202784, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '13', 'w13', 'weight'): (2304, 'e7606a41fc8c07a3ddcd6b6b27c6f3a361afb378d54944c1e2efcd0690117cca', 5771913312, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '13', 'w13', 'scale'): (72, '5c4b5535faad02beb83aef5e21691ea74b3cc8553939d50b19e0a4298effa728', 15865368672, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '14', 'w13', 'weight'): (2304, '28ed393ae9f8f47fd448eb65071c454def742f0d8de62e4cf67a703c0a1ef668', 5777221728, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '14', 'w13', 'scale'): (72, 'd7146679b9f8a83e2e9270ffbf990c27732c8490275948972c2d42c0feea36ad', 15865534560, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '15', 'w13', 'weight'): (2304, '9c95ad28ce3c06d1065d49516e869a13f0f9527fa8687bc8a5598b9617d5d88c', 5782530144, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '15', 'w13', 'scale'): (72, 'edbc360ff34e3f4cab603cde4b7177c3c0ee73f1fbf9a2e5c4d13bbaf35d3c03', 15865700448, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '16', 'w13', 'weight'): (2304, 'd0628c5fe2600e50aa4ebb3d940142d8413fe695fb163978ace142437d6bbae8', 5787838560, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '16', 'w13', 'scale'): (72, 'f67fde28ebfaf034055af9db2c56d24dfab9991e8cc41da41fd0cac00e25bc12', 15865866336, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '17', 'w13', 'weight'): (2304, 'c6f6c57a636052c3ca03834049102326fd43cb8dfb1e5d38ad69169317d82cd8', 5793146976, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '17', 'w13', 'scale'): (72, '9240906d6d4455c56c8c3a978d1c24c098b5215dee22ec85c09f181da42f64f4', 15866032224, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '18', 'w13', 'weight'): (2304, '100bc6b6362e298ac1d9e00a4f7cd6b76370486a21ef96cfce350f296ecbb1de', 5798455392, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '18', 'w13', 'scale'): (72, '4f065346b05e0d518ed7ac36ce1197a0910a94dc1668c47c3252f2eebbc9a9e8', 15866198112, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '19', 'w13', 'weight'): (2304, 'edc9bcf954b0e76ead8b90f089ac10c0dfcf38dfd13440c8e58e7898c53e238e', 5803763808, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '19', 'w13', 'scale'): (72, '487dbc9668c1d74323e52cf26930e43062678f33d273164c0cf037df560ce7f4', 15866364000, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '20', 'w13', 'weight'): (2304, '029590a05dba90de90f0420669c431f3a4d1de51b84c16e3fd2a2102464de73c', 5809072224, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '20', 'w13', 'scale'): (72, 'ff554961b917af9362bed06758e9fabe3da6affda8d0ab22007aeecc6c4f55c6', 15866529888, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '21', 'w13', 'weight'): (2304, '254bdf806229e19a3953ade4c353921f69a65cd61c6d103e2aa57c788cd2ce96', 5814380640, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '21', 'w13', 'scale'): (72, 'f42ac2854dc99b465929cddf24b77bcbb77d01b916e6b5f3c8bf3d174d267cd6', 15866695776, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '22', 'w13', 'weight'): (2304, 'd397b4ed3143cd8ce611bdecfe3a142c09afacc217ec500fed5e198a1a134937', 5819689056, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '22', 'w13', 'scale'): (72, '6d6cef13963ba25a64b971deb8a18bb72a8b10f9b30d2aa1cc917966b7f7aff2', 15866861664, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '23', 'w13', 'weight'): (2304, 'e97e5e9e07f39d7ede8fee57210b5927b4e79791a7abec61f4913f4520f7f684', 5824997472, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '23', 'w13', 'scale'): (72, '7fca9e0e675add1373bcc5ee6e50cf7cfaa098bc9f04521c0a61903efe92559a', 15867027552, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '24', 'w13', 'weight'): (2304, 'a5928bd99c30f45ee3ec8c76547c464f67d5174eadc40cbdef36c7ccd6e97e2f', 5830305888, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '24', 'w13', 'scale'): (72, 'afabb3b416877a67773c5614cc6a41faba5a44da9bd473781fdab2e37ad584f7', 15867193440, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '25', 'w13', 'weight'): (2304, '6ed387753efc9dccbd6ece19f187c43e5d2037dd0bf6ed86c67e264cab9dbd90', 5835614304, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '25', 'w13', 'scale'): (72, '28849aa696f08c2b05c97ebeef5ea694f364e3827c68c277e65b3947e798a985', 15867359328, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '26', 'w13', 'weight'): (2304, 'd1ae59c57c1ae0cd5a77127907b1acfe1f88101e6cf17cf78ddab5c5de108bd5', 5840922720, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '26', 'w13', 'scale'): (72, '97824578c68b83e067533b5bebb9f101fa3fe64e5144a817a14b3c7ba8c31f1e', 15867525216, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '27', 'w13', 'weight'): (2304, '0f66e73819234588a8d9fe54d6df010ba16b581d8bbf1e77f88284efb062ebc5', 5846231136, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '27', 'w13', 'scale'): (72, 'b03f63144489c7389a4d37ae8b9f94a60227c20687c461e3d84ef4784d8757ae', 15867691104, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '28', 'w13', 'weight'): (2304, '7d607a0b5bcbc70ff859ecf8ef6cdf1453d341cce4e88c0ce730ccaf48442293', 5851539552, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '28', 'w13', 'scale'): (72, '7e796fca3f704846409a72211c1da07f6a0622ed4b5c4b96ea781c1970292189', 15867856992, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '29', 'w13', 'weight'): (2304, '344f4c9604975c55c137f613f0fa192d62181c0cb7e0125c671debbc807ec269', 5856847968, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '29', 'w13', 'scale'): (72, '9ed478b2c116905e84e50dd4ca14f12f4e52578b19a14b2eef9e3738d3bcbb29', 15868022880, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '30', 'w13', 'weight'): (2304, '0576b4e0945ecf793e7391480874dd457a054ca36ce7fd86ce11256c11bde3f1', 5862156384, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '30', 'w13', 'scale'): (72, '0bf3654a88d1e3b59f0357f509b88d0c6ffe8a2a3767382f6af474bd3efca7d3', 15868188768, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '31', 'w13', 'weight'): (2304, '2ee1aa0ef5a2c43d9547436b80529b8f3c37d1350931d53b53c2ebd502caad3c', 5867464800, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '31', 'w13', 'scale'): (72, 'cee7399dec6af590a29e66bd1cb477218c2e542e1df2e889a01a91734dfd543c', 15868354656, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '32', 'w13', 'weight'): (2304, '641fde7e3576edc66a6bbfed431576d6f2ef327aaeb568f7185d044697d5199b', 5872773216, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '32', 'w13', 'scale'): (72, '7812205f8767662102458008de58e3233f2f41ef7993a030c2f0d5472eb5ab79', 15868520544, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '33', 'w13', 'weight'): (2304, '53f09e772de7b8b156ef4f2ce78691ee432a2e52a373635df90c6181495169dc', 5878081632, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '33', 'w13', 'scale'): (72, '4f2f90d1a99503cc2efeb02e025bb499e2372649b630d3c53d2646e829551e2c', 15868686432, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '34', 'w13', 'weight'): (2304, 'fa65302dca53ba6c97211bf387d344d30dd19c4b685a1f7c5bbac80cb107078c', 5883390048, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '34', 'w13', 'scale'): (72, 'e1c69f7b328c2148ca6d81195513c4c152679a0fd1c91c1665bf24aacdb1d2f6', 15868852320, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '35', 'w13', 'weight'): (2304, '22c81a728d7187d621c88e19cd670b5899644c260496ccc308e9b2d5e9942dbf', 5888698464, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '35', 'w13', 'scale'): (72, '42d3a2c31b8c11a6cb6d74f846a231f0a2ae1b0cddacd8d82bf8149c419b2160', 15869018208, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '36', 'w13', 'weight'): (2304, '3c2dfb6029f8ae92d32cb2a881ab918e9498ea4d396ecd365bf7928ff6e61939', 5894006880, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '36', 'w13', 'scale'): (72, '1c3466419504c3d8674231f867c79f3b36f5a6b4eb0520b5f0cabab92d49d100', 15869184096, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '37', 'w13', 'weight'): (2304, '680c470463a02df0233f63a0d7d0085deb4705ad4599a2adb807478c5e33081a', 5899315296, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '37', 'w13', 'scale'): (72, '1f7b7258e47d14574d258220ab8cb5fab8988e713338909fd4124ed9f09c2b4c', 15869349984, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '38', 'w13', 'weight'): (2304, '1aa3ae3d630c0bc61be9165d86237a488167d9a5871479a032041c0083646075', 5904623712, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '38', 'w13', 'scale'): (72, 'd635de297f2b910e57efbb948a5adff94ccbd201f428e2cad871c5efa2f231ac', 15869515872, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '39', 'w13', 'weight'): (2304, '6baa0386474f494438287f23d0d87c58fa47b55428a1cf2f04feec87f2711d10', 5909932128, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '39', 'w13', 'scale'): (72, '4b2491d41fa24ffec2c6ee6bd161dddf855da518c6a7fc311317f64db623e23b', 15869681760, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '40', 'w13', 'weight'): (2304, '3de886a6bfa25837dfc54acb9a25c1736179aacdfcc9499f5b958de008628a2e', 5915240544, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '40', 'w13', 'scale'): (72, '2211458cfa069734bbbed397c9b1076aa1f9424da6c6abe286ad065557a301d6', 15869847648, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '41', 'w13', 'weight'): (2304, '01936f955702336cab289381bcb9eaedb3ab5f71d726b23425c894c96881a1d6', 5920548960, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '41', 'w13', 'scale'): (72, '177565ca20b87c0c4c8f0157a2cef6d80fe8e5c72595d01a7fb5fd3f4e63501b', 15870013536, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '42', 'w13', 'weight'): (2304, '52298aa0cb2c6d73a3e24df67fbf705a19e80f5a02eed712495f85661a03cf26', 5925857376, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '42', 'w13', 'scale'): (72, '9222886a9b3e7fb6ec1fe7e20c0882d13d58ba8de92ce72d49a8afc3be8974ea', 15870179424, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '43', 'w13', 'weight'): (2304, 'e2e62b6dd380a817d8b16d63b38fa49ff4b2036d874df253f7443aafd60b63f6', 5931165792, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '43', 'w13', 'scale'): (72, '85e9d35f66a9b01ff3ffcef02f61721a72ecd7ec0a74f38a7214fe7935bd6418', 15870345312, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '44', 'w13', 'weight'): (2304, 'b21eda8f0f534cd4b7db697d792aa65872f286bdf417fdfd04ea31316d6fdcdb', 5936474208, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '44', 'w13', 'scale'): (72, '2d10fd9eb63e1eff293e892520890888c50557271257a95aeee81d03a4c99d0c', 15870511200, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '45', 'w13', 'weight'): (2304, '19a1f9fcc690122acf1f7f6a85694cb7a244ddb54dfd58f61cdf5614869c98b1', 5941782624, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '45', 'w13', 'scale'): (72, '4adb1728d9c084dae88cd947c443a15d9d4c1cf28eaaab41bb3a04c35cfc766f', 15870677088, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '46', 'w13', 'weight'): (2304, '7035f53e4f30747631a050bfc212929af76db65f05c0114abc234599cd6579da', 5947091040, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '46', 'w13', 'scale'): (72, 'c740211ca8e42b3ff43652834383039f17bd97c5d5c12d6c341b24f006040865', 15870842976, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '47', 'w13', 'weight'): (2304, '582be6b1d30ae485eab6288c1c039bec6d5544c90bc472ceb9eadc795bf99bff', 5952399456, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '47', 'w13', 'scale'): (72, 'a4bdd3bdadba6ac026a523288a4c9161e5bb88da46b7f807a4b0cac87f70f94a', 15871008864, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '48', 'w13', 'weight'): (2304, '0981eaf0776500b6921ef01126766745f1c760655473f22f5f19d41960949d85', 5957707872, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '48', 'w13', 'scale'): (72, 'b8b48dc061e81c877cc799d72fd17bb706f5bf30d7c2fcef262eea8cd5c2d542', 15871174752, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '49', 'w13', 'weight'): (2304, '379b3d1c409a79deeb4659c26d6ba80a89afca5a2c71b041b73f0f07e27d5b8e', 5963016288, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '49', 'w13', 'scale'): (72, 'b6960446b8c4883fc1f86d9cbf33b476a853f79b7ffdcd5562d84a0027ab0756', 15871340640, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '50', 'w13', 'weight'): (2304, 'eb0d131d6e485d9f8bc87760da588adb152896c7ce8307ec868db294cda713ee', 5968324704, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '50', 'w13', 'scale'): (72, '2c701785675f5b3b91ad3525e227969986c325da0cb550b95bf9894456d70b2d', 15871506528, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '51', 'w13', 'weight'): (2304, '79687b30e5f1af3bbb31b9184142555113fc8b65fbb0e437452632265693fce1', 5973633120, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '51', 'w13', 'scale'): (72, 'e75ac4d1f26e9832d1d8952bfccebdda12ddac38927e6a71faded2d0faf8bc55', 15871672416, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '52', 'w13', 'weight'): (2304, 'd22aaa5e1ab660a61c7fe81f57a2d92bfaabeadcd031000bf854c60807d87e21', 5978941536, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '52', 'w13', 'scale'): (72, 'f8c0eb06cde4e274fcdec158a08651b3384f2e7d48f90d58aaa7f43d205f8613', 15871838304, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '53', 'w13', 'weight'): (2304, '407de313209948194e727977921e7eef2560a64bc1a37ead0409224e367c6582', 5984249952, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '53', 'w13', 'scale'): (72, 'daa628c80f10adc54a1bc21fdbaa12b01dc2a896e1180b74df79e7124e74933a', 15872004192, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '54', 'w13', 'weight'): (2304, 'c540c4da1aa56cd04934dfff6042bf802cb3bbf50cc40d1a9ff491adec81f480', 5989558368, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '54', 'w13', 'scale'): (72, 'eb88385064e841b09f439abce3832109c5eaaa9d57dce2967e2db6c3f1574a6c', 15872170080, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '55', 'w13', 'weight'): (2304, '3e0396607807b12a3e2ecc2421a76f6d5a8a7f847ee5ee8c72ae997a881b11f3', 5994866784, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '55', 'w13', 'scale'): (72, 'f8a83afb7638ef9d7484a4aec98b218d3ec2b25464a7801aa526a9a277998221', 15872335968, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '56', 'w13', 'weight'): (2304, '25205949ac0bc8905d969424f24e0abe6bb432e3f38dbd012d6bcc4cf2275c3e', 6000175200, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '56', 'w13', 'scale'): (72, '8808bfb2dd342f18807ddaf1e8ef1b9e65a2ff9d84b1a44c5aa113534cd572bb', 15872501856, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '57', 'w13', 'weight'): (2304, '3dab70e42fdb3858079e914884bd4344900705413bfccc73fb498c144cc9fcc7', 6005483616, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '57', 'w13', 'scale'): (72, '73c9d6b845c4251f9057f2ac16c94be475ed5fa4f6d4be2885e203de2707fd37', 15872667744, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '58', 'w13', 'weight'): (2304, '2d2959b24e264fa62061536010fd801269138d48a6c5abeabd3ea3cd7244a68b', 6010792032, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '58', 'w13', 'scale'): (72, 'e9231b30685b4675c8428603ba96ed5cd35661519504de7a2c1211864f215617', 15872833632, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '59', 'w13', 'weight'): (2304, '63702cdc50652d6ff30132ae332e1066413cba0b92f0864f76e280d22bd865f8', 6016100448, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '59', 'w13', 'scale'): (72, 'c54d7f3dc9ae513e7923f7063437fb72f285c64e56873d2572df6cbbb2161b8a', 15872999520, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '60', 'w13', 'weight'): (2304, 'dc407957725624576bba3df68c30b78d80a9eeecde88387658c11adfec376b61', 6021408864, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '60', 'w13', 'scale'): (72, '5ed587d82e9eb9bc0222cdd0f21b2469f41cf62fb6aef254386ef671087f6760', 15873165408, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '61', 'w13', 'weight'): (2304, 'f3232eb0115f59e54086777971d93ca05a14897528e776f7e9e5f3edca3024f9', 6026717280, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '61', 'w13', 'scale'): (72, '08d681edceaa776ee01ac1f23308aa58495406a1f64b7edc6e92fe015b547f6f', 15873331296, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '62', 'w13', 'weight'): (2304, 'd4b3338688ed04b0d4cb759bf9f2877b907e17e87693e4f9b653f4791fd08700', 6032025696, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '62', 'w13', 'scale'): (72, 'a300584bef85be23337f23e97268e7de43f3135a3d96498b42191298a70bbf1f', 15873497184, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '63', 'w13', 'weight'): (2304, '0119c6b1c44ad7c8637185cf11ebc0833717bab9182fc3d0b26fb517f85821c7', 6037334112, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '63', 'w13', 'scale'): (72, '6d3b01b41681f743255e3a45f2b2c020d970a5a53f44f8714f0e40eac6aa8de8', 15873663072, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '64', 'w13', 'weight'): (2304, 'ed31a231a11320a4ab134a3368831605675fcb1212f20ee99d37c971a78fcbf4', 6042642528, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '64', 'w13', 'scale'): (72, '8cfbaa9b162e8f644fa8f5a78500a759a086146d5cc3fcf6a6b76b8d49ac4b96', 15873828960, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '65', 'w13', 'weight'): (2304, 'ce38103d4c28b0778b8b693d786a178809ef010fa6ca2ede420b019e8958bb83', 6047950944, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '65', 'w13', 'scale'): (72, '2505056744d608047b90d3be04c56cb4911f46017639a8d28ecbadb583d6f491', 15873994848, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '66', 'w13', 'weight'): (2304, 'd04ded14ccbd4bda2147b5c2c557b5e4cc34ca914e8cf71747c7da81156468b3', 6053259360, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '66', 'w13', 'scale'): (72, '89c7ddfac1a670ae6ce4d4b8624bb1bad9acb8448657e6251169b592d30fe54b', 15874160736, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '67', 'w13', 'weight'): (2304, 'd672f1a91d1a5351f3b1f840f8fb9cb48bac60fb990c0b4d9f9f473d6e824c46', 6058567776, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '67', 'w13', 'scale'): (72, '01062964a2dfabc5fb00308f6351b5bf2edd8cb8ae70c36c6d1287a7d247ba3a', 15874326624, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '68', 'w13', 'weight'): (2304, 'ce6c6b1382234ecbe9a599a8f2f0119c5526ba272bfddb8d828a1fa3cf578a06', 6063876192, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '68', 'w13', 'scale'): (72, 'b2947899a7331f8d6c234ba6b4134670f221076bbf3e36a3b82bd781e8247838', 15874492512, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '69', 'w13', 'weight'): (2304, '6c1824fdf3dfbd98a4060143ffa6416a27fbee87ddd0c52b3b31c81b4d7bfc79', 6069184608, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '69', 'w13', 'scale'): (72, '544822733b01ba354f5811810ce6ecfa90a2e4d6e923a70146be196cf05c9df0', 15874658400, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '70', 'w13', 'weight'): (2304, '7db502ba781f855d28369b3af59aa0b5661b50ee34ef02f30e3ed3af4f8a8054', 6074493024, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '70', 'w13', 'scale'): (72, 'e4648d052aef3a4799ae2b0e4ea00b09ca461248afac3ded0c3ccd4e2ded6894', 15874824288, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '71', 'w13', 'weight'): (2304, 'd79b3fbc943cff53302a76b249a2d0beebdae7c9fac378376b3538db7e836e7d', 6079801440, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '71', 'w13', 'scale'): (72, '0100632ca9ed0388e93e8ade585d7f03e15d616d45476fa75ac94549e0a977ff', 15874990176, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '72', 'w13', 'weight'): (2304, 'a8afb23d60fcab97c22619361967e8eb3337dd23319870d4e0f86cc30a7961ca', 6085109856, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '72', 'w13', 'scale'): (72, 'e49db54f318ac72bcc81ad3d033c6cfeb389c1facbb806ae86286af5b2a9b346', 15875156064, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '73', 'w13', 'weight'): (2304, '0c6085ab978f35b5838dadbc270ddb2d01dd7b2f6d5edfe7e13f9e79be1737a7', 6090418272, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '73', 'w13', 'scale'): (72, '280f0c1e61e7bfe96f440e9cfaab8a1e9a5645e155d63d2feea00493c389c8d8', 15875321952, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '74', 'w13', 'weight'): (2304, '64aca268b8ce8ab92163988fd5f234a63195a59258e49e215fa793e95a851eef', 6095726688, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '74', 'w13', 'scale'): (72, 'ae08abd8620dba01d18c9dba096ab440883cfb1b41c546622f652e194fd369bf', 15875487840, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '75', 'w13', 'weight'): (2304, '34f0bb350df341dc4bb7a48087ee7bc1d7863ec58cc8c4b7a285e4faa528b36f', 6101035104, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '75', 'w13', 'scale'): (72, 'c60ffae80dd6a3a4f2d2687698b9e74006cf04cfbeaeeb21f151ebe4e925dc5c', 15875653728, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '76', 'w13', 'weight'): (2304, '3951b08d1dba2ce6b9115a8e560d2a1e6add42a7497c2bd2a3c8145b8f03c6bb', 6106343520, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '76', 'w13', 'scale'): (72, 'da7998dd0b603b0820223e422df6869ca89003339d756afe9b39afb7afb2a61f', 15875819616, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '77', 'w13', 'weight'): (2304, 'da90263a9445a6b7c89ec02a5c472cb6a8a28aee51ab40550c1ea2fc269e4cab', 6111651936, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '77', 'w13', 'scale'): (72, '08cdf9beef69a051a19fd92abcdafb9d1bcb633563709543f44655294a8117ce', 15875985504, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '78', 'w13', 'weight'): (2304, '38112092f32234cd59aeae7e915355974bbf620239c6bb80dada93f8a3fff7b5', 6116960352, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '78', 'w13', 'scale'): (72, 'a093be0f8886f8ab69a298603e7725d5e59d7349c16ad6e957f167188081028a', 15876151392, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '79', 'w13', 'weight'): (2304, '0a642ea992da1720e38b9b604095a96fc7e1df885684365699745ddb14702af5', 6122268768, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '79', 'w13', 'scale'): (72, '9eb34ee7aaf1eeacda8846666fa84fdc61e240ce77a0c2913aaacf7e485319bc', 15876317280, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '80', 'w13', 'weight'): (2304, 'a07e5742d36e7ac17b2aaa94409a60a710ca3013a7320a1c8e500d3724f65d58', 6127577184, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '80', 'w13', 'scale'): (72, '81a07adeade7eff36b451c37750bf7fe18f3ecfef5a8bec3494058dd78be42fc', 15876483168, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '81', 'w13', 'weight'): (2304, '68cde2cbec83926c535e6161270d954d0f3cdbb686f77b063725e99d488fdfd7', 6132885600, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '81', 'w13', 'scale'): (72, 'bc0d8f3cbe4763233ec1281783973f8d9841f904cacfa9904a5bc06cf52bc4fa', 15876649056, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '82', 'w13', 'weight'): (2304, '0e46e18b556f2f6c3e4f5648f991b27774777e9af9462f70804d9c492448e4e4', 6138194016, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '82', 'w13', 'scale'): (72, '88ecd66732315e45f17d7516759a8a589820a9f15176b8441979c7f67c650628', 15876814944, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '83', 'w13', 'weight'): (2304, 'f08c13a0c4fe34ad3ddfb5e758e1035d001cdaa7fc6edf5229d99d8e600e650c', 6143502432, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '83', 'w13', 'scale'): (72, '3d6cc166cb70416cb1a4ae8fa02279f873f5ac041b584b74743ef97eb44a044b', 15876980832, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '84', 'w13', 'weight'): (2304, '64890d9f33e1745c392289ffb27357b7c4e2d81cf88bf1eace1a55ab5198aac3', 6148810848, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '84', 'w13', 'scale'): (72, '48fa480a34200767dd939e59b7b2489badacd73ecbff794ddadd6ba7855040ce', 15877146720, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '85', 'w13', 'weight'): (2304, 'e3214b062b78655d5198cfc3e95cabec1103a55d008048f96269e5d72e86fedb', 6154119264, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '85', 'w13', 'scale'): (72, 'f63d4f2cf2fad1e38ca9f8ff74603b0484d5bcc844e3f6fe2d9f310076a294fb', 15877312608, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '86', 'w13', 'weight'): (2304, 'ef59f9bfb510641a2a9e0868231cbb9c6b90d357397813a0bcb2a01f0eb2da55', 6159427680, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '86', 'w13', 'scale'): (72, '0b278266101da35da08ea21a08c8c1b1aad304744a89f6267096c1a6d0570432', 15877478496, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '87', 'w13', 'weight'): (2304, '39b0567718a5b9cb82e234d77fbc925995cdbd8588628a66f2b47133e540540d', 6164736096, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '87', 'w13', 'scale'): (72, '0c36613e1400349eb6780661cc142ff1a5a9351792f5f1f7639e54b1379310ae', 15877644384, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '88', 'w13', 'weight'): (2304, '041843b7deb92db45fbe8e6d43062947417b82c9c76eb1d13c7456fc0f76ed66', 6170044512, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '88', 'w13', 'scale'): (72, 'dbe1b7cfa61eabf91871243f25f6e180b9c5a635546e125c5bc8761382a1f7d6', 15877810272, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '89', 'w13', 'weight'): (2304, '2046f1270b388d157bcf0b755eee27c4d58e1489538e1b777e4b8395a520986c', 6175352928, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '89', 'w13', 'scale'): (72, 'cee8011a3b3beab8a0b8824354e979d2c57e525d881efc02137226fd04071310', 15877976160, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '90', 'w13', 'weight'): (2304, '99c2ac4965c552643d242437caa437ea0d0f80f5c654928036670aa89cfea98f', 6180661344, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '90', 'w13', 'scale'): (72, 'd901bdedbba764ae59580914ed9f63922815151029e491b62ee2f156157e3e1e', 15878142048, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '91', 'w13', 'weight'): (2304, 'e95d8f1f10112d19f6ec7198c5d6b6334f4622618808809ecf1b3ed4a39a64fd', 6185969760, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '91', 'w13', 'scale'): (72, '5e666222bef726be9ac9d75c21e88e2202ed752810eeba2568328930ad3ab798', 15878307936, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '92', 'w13', 'weight'): (2304, '1692cf8c22564d6bd2760cc347b0ed16a7c2f0b789a9015bd2e6910866e3cf88', 6191278176, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '92', 'w13', 'scale'): (72, 'f12c0ff24032ae64abd0e7d126c95e24c38202d4d0bef87c7830e8e7f123e0d8', 15878473824, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '93', 'w13', 'weight'): (2304, '9f4ee8d2c419bdd55e35b844a06df461a77881fe68ae27820809635af4ad66b1', 6196586592, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '93', 'w13', 'scale'): (72, 'e7c054629cd1f329ccdfafdbf7594bcfd12bef435f7f4c160ea98a6660e7209f', 15878639712, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '94', 'w13', 'weight'): (2304, 'b7ecabeb08105c7ae8903d3c7955bb25e466e57a61733e6e55dd6b7e754a95ee', 6201895008, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '94', 'w13', 'scale'): (72, '6ba4699c331239a58e85a8483889e23506ae1db7be7abc287ee6616ea2138970', 15878805600, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '95', 'w13', 'weight'): (2304, 'cba34d2432cf6817b60c98259c55cb47d4f931783b3bab0e28f7a45c8075b45b', 6207203424, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '95', 'w13', 'scale'): (72, '98f7e5021377bc1b3b700c3864364c27c247b60188a1bd5a0382da5287cd329e', 15878971488, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '96', 'w13', 'weight'): (2304, '8a01e91cf040f14ac138a75f498e495864eb26d487628b24ebece0663f32a992', 6212511840, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '96', 'w13', 'scale'): (72, '8d36c270c9c366b73795ead6a458289e6d3addedbed1c5b5ef021dfc5fa1c1a5', 15879137376, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '97', 'w13', 'weight'): (2304, '4fa2846078a0e19b12eabdb0d4c001248fddf55da7083aee73d858001e05c490', 6217820256, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '97', 'w13', 'scale'): (72, '3bbe310a1daaebe0c17a224cebadaec0fd6affe4cbf7219df83afd4080d3a029', 15879303264, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '98', 'w13', 'weight'): (2304, 'ab4ac7cb1246e9a4ffe763d195947a9468b1d097afa4360989c77adc81f81899', 6223128672, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '98', 'w13', 'scale'): (72, 'fc900a0bac3b82042d8e9a06ff2d7adb2ff7bb2496d393620e413dda9bec9fdc', 15879469152, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '99', 'w13', 'weight'): (2304, '56c4f1f9e285241f067467be9aea566f32fad7675b55f4d353ce8d2b2b774425', 6228437088, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '99', 'w13', 'scale'): (72, '28297fc0a8e1e2ba628135073f4a0d9cfb8ef0f82aebd35fdc6b348aec02cbe1', 15879635040, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '100', 'w13', 'weight'): (2304, '2429ac97e00791c21e2bbc1b28c4f48407a82cdf2ae03fc7062f32bcec736a9e', 6233745504, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '100', 'w13', 'scale'): (72, '16c45a4cf10ac7669864cf64a39694c3dcaf92d5cb570832dc482feaa90ab4b3', 15879800928, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '101', 'w13', 'weight'): (2304, 'b40dcd51f1a9d52f62bc203fa85428170a0198dfb1963b2c6383e0e2447856f2', 6239053920, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '101', 'w13', 'scale'): (72, 'c813dc8c1f8d65ea78b9015d5a7f508a5afadc09b5355022d3df52861e8da9ca', 15879966816, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '102', 'w13', 'weight'): (2304, '7548e00f27c32c74f23d83cc837ce9e6a598e99400f117277d60ce325edde6b4', 6244362336, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '102', 'w13', 'scale'): (72, 'f96b1a0d29583b79a7a0ec175bf8933f28cb5c05989a705f68bd22762b139064', 15880132704, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '103', 'w13', 'weight'): (2304, '4e67406b5e9c05eaca970491bee1b6afa8b09713fe0becf90ff9d28e4dae4aec', 6249670752, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '103', 'w13', 'scale'): (72, '16d765016b94d7fe18bad69bb342d4a989a08b752bafc6bd8df3a24f994fb04a', 15880298592, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '104', 'w13', 'weight'): (2304, '586d51aff8de7c7a37fdd51e78d968f26e2951d24624a55211740fcd930ddce4', 6254979168, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '104', 'w13', 'scale'): (72, '6c98ebc0b7d776b1893e72d9e9b1b5bf7b9355a0f91c89629df23a815abdd1c2', 15880464480, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '105', 'w13', 'weight'): (2304, 'a4c90618fb29321487228b0a46f09f0b5f57e0465f2820de0dfcc7c6bf524e12', 6260287584, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '105', 'w13', 'scale'): (72, 'fbb1d3183ef448d2068d68396c06daa9a7c7385a5669018a7ba34781704d0e5f', 15880630368, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '106', 'w13', 'weight'): (2304, 'd48fc5154bba4b349e0701ef893dc514e6b5dfe56fcddf34c0220759f0e47e3b', 6265596000, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '106', 'w13', 'scale'): (72, '36dbeb088749d7e8cec508222de40c4ee3b1cce22037b833f712733fbfee94b9', 15880796256, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '107', 'w13', 'weight'): (2304, '31d2b4f752ab1fcff347899cf913eb9904860c8fe0deb19b86b9b4a84c40ffea', 6270904416, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '107', 'w13', 'scale'): (72, '6f10c7d01607b563f207da5e2a83cae5e2d68b26e46d1c8da5a83e97ec32ea36', 15880962144, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '108', 'w13', 'weight'): (2304, '60d615e52115c7aec17427722dd02c3601a81a92943042c78f5d145ad11989f9', 6276212832, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '108', 'w13', 'scale'): (72, 'fff918c028c536d04f8e695cd2ae39432748311aa3ad39f7fbb260060011fb1a', 15881128032, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '109', 'w13', 'weight'): (2304, '034b80fac6927a9b5b0cde20a4a68aedd43a99c67e68c6e94e6db613f8aaaf1d', 6281521248, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '109', 'w13', 'scale'): (72, 'd3c669c9a4b57c97b1f610e37ca2e1d9bb4636cbb5df28460eb0468633149c53', 15881293920, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '110', 'w13', 'weight'): (2304, '7884906df5eba6280f7975fda02b62da2cf06aa8fd3ed478199f112af3d5fdac', 6286829664, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '110', 'w13', 'scale'): (72, 'c5bc9039227f0fa32b4b50090bef02f391e6cd121161aa1a6fdbbfbd52397eb8', 15881459808, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '111', 'w13', 'weight'): (2304, '635116099f8ee1f05242ca0b218a69c6e0bbebb168e2afeb453c6eb1be949593', 6292138080, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '111', 'w13', 'scale'): (72, '330961b6f8fcb914992f8148187fe075d337c8181ead9dc2d418856d89d000f4', 15881625696, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '112', 'w13', 'weight'): (2304, 'c2d7c92da03960411cb051966946afa39179953cc330f9889fd641db81c1b6ec', 6297446496, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '112', 'w13', 'scale'): (72, 'ffacff13649810a3b57f3b3000ce8cbc648c71260eee71d311166841d8ee40d2', 15881791584, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '113', 'w13', 'weight'): (2304, 'b4f79fed96071649374f1e2a19eb0124b4be8ec4bca7f6715624dc0ddd9138db', 6302754912, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '113', 'w13', 'scale'): (72, '4d34af8eee195e13c1b6bb1307225fd54f460b8a85d09af71f5a61edcdd8cfc8', 15881957472, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '114', 'w13', 'weight'): (2304, '73980d85ac3b026bfab4610e3e77d4b69682d5eeeee4ba327fa8ab8f0789bc6d', 6308063328, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '114', 'w13', 'scale'): (72, '8f1849a330356ffabbd56d437d849c3c5122f546413dd87750785108daa56134', 15882123360, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '115', 'w13', 'weight'): (2304, '6586e2cda4bb86ddfc0573a5a9458ed008b5af000ef88fc37ec1c3bdb100a8fd', 6313371744, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '115', 'w13', 'scale'): (72, 'ccdbe115406278722bb6d1ffa97c6fa200767726bc26a1f38dd37c0294be3f99', 15882289248, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '116', 'w13', 'weight'): (2304, '7b343a871f07d6fed1055147b714542a5918d797168f5dd954b2a1d5e7d010c7', 6318680160, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '116', 'w13', 'scale'): (72, '726ecdcd0ba1ce8ae086c31e80ddb800968cd66a360f3e5cb0bb950664be053e', 15882455136, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '117', 'w13', 'weight'): (2304, '42115885ae46a23916a911b4e69fd171592496a2a72223409d056db64631843d', 6323988576, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '117', 'w13', 'scale'): (72, 'fc7e8e9ec79651a656197df1b1212788227be5913d1f1361b8e8ab20e3944689', 15882621024, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '118', 'w13', 'weight'): (2304, 'c8d66c7cc60cb71f7a0af858b9e2db44598aaa323821ef67a6348ca61ed418b5', 6329296992, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '118', 'w13', 'scale'): (72, '031f8bbbf1eabd89e51ab6c6c72b517137ca23f61350c9f8af94360afeb19bd2', 15882786912, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '119', 'w13', 'weight'): (2304, '33470911c476edc8801bea4747f2d28485039805529a16b707dc813b577979b0', 6334605408, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '119', 'w13', 'scale'): (72, '5e8ed9329661c8a75b4c3a16297d2e61c6a023242012297c7ad1009a5fe11d47', 15882952800, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '120', 'w13', 'weight'): (2304, '87e81d1929720dc841f25fdd5a8a34e6b196bc3f9f6287e37dc0b03b4b4d560e', 6339913824, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '120', 'w13', 'scale'): (72, 'e82ae38c3631ffd17cfd0a7eed53691c1d94fbeff1e213358fc34391226b8bde', 15883118688, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '121', 'w13', 'weight'): (2304, 'bed180a4a2887f02c0e326c22c34ed4f84321d9343988cd90ebff45a3b888351', 6345222240, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '121', 'w13', 'scale'): (72, '597e35d21faf7d3532877e7aa2f6f4b1c3404095e5fdae00f73465811675fef4', 15883284576, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '122', 'w13', 'weight'): (2304, '237a9aca13ee65c1b22077ee5c7d34da8a3026861037a13f5b38ac06a8ba2871', 6350530656, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '122', 'w13', 'scale'): (72, '69045bef09a9498e1bcd199ddb68776c53889c79dd44ee77a325ff8ba5a9d177', 15883450464, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '123', 'w13', 'weight'): (2304, '6952bf6577db5aecede3d7d641b8e7d189d0a601e11cdeee8095926e9101b5a4', 6355839072, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '123', 'w13', 'scale'): (72, 'b6e340539929487da25d56f814fc7d261586413d178897751ff28f7c0ff321ee', 15883616352, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '124', 'w13', 'weight'): (2304, '5b1750ac72d8fc0d691a4f998b5451fbf95a3e917e1cda1182a4aca280ee979c', 6361147488, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '124', 'w13', 'scale'): (72, '68cc4d7b77760c267ef34194d97afc226ee0482e6a93d86016ba8271d055c35d', 15883782240, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '125', 'w13', 'weight'): (2304, 'ce2c066047c6ebf83ab8c337895e6f1515a81fcecf3a5c55c2b5e471e811a1e7', 6366455904, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '125', 'w13', 'scale'): (72, 'd5bfbed5caf03f8d0c08284afc9be84f82ba65caf0506f6b5cd65bc8a0079097', 15883948128, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '126', 'w13', 'weight'): (2304, '53cb5110c644e8430f2f5edcee7a93bef1f087c00d1a035df59473659da72fe5', 6371764320, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '126', 'w13', 'scale'): (72, '87d8e967d078f3382d97557bbe64690c48d5d17de9bc3ead2a7937188a4fa438', 15884114016, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '127', 'w13', 'weight'): (2304, '1afd575264d51a94413b6af145893571b6303f042ff5ec6f33cb819670c06f43', 6377072736, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('21', '127', 'w13', 'scale'): (72, '2f7542a4a44f4ba941430a2b1ef28c95556870b5902397f9a4e44b0471be4d5d', 15884279904, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('21', '0', 'w2', 'weight'): (1152, '6861d316988cec0585b9e7bfa7edb87e0773ddaf880bdf0f5a951dd59bec5397', 6382381152, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '0', 'w2', 'scale'): (36, '2ecdcc77f6445b192c452bd66438569d72a535a7165f4b5c33f8f12c4af610c4', 15884445792, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '1', 'w2', 'weight'): (1152, '54f18f4cd3b07e726c9338a20a774b2278c7ff17cb77ffdfa38c9d0f46edece3', 6385035360, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '1', 'w2', 'scale'): (36, '7e80fe5f15c273902684e2292f47e63e91d7561ae4d8bf726abe54a8754b7369', 15884528736, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '2', 'w2', 'weight'): (1152, '367e22d599f19c62a9f27a8fdc6a8da45839e32b4d9009a781271d17ab03cc0a', 6387689568, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '2', 'w2', 'scale'): (36, '99e2f02cbec9ab753c576c13e94937c895fea46882aa845c3dfaf2a8afa137ab', 15884611680, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '3', 'w2', 'weight'): (1152, '6a124446fb42760787bbd2179558e14550fb1e0b9ad6c8c0c99b3a71b41614d0', 6390343776, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '3', 'w2', 'scale'): (36, 'a2a279d23f41bb1a921c9152c228f7a551280787c9c470a6fdf45f73e0b415ad', 15884694624, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '4', 'w2', 'weight'): (1152, '8da9be3d1ce29345488b029eb279bb0b9452d55aebb315345341df15d6132f2b', 6392997984, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '4', 'w2', 'scale'): (36, '572b7289d207b4f6bc87d8277b20ecdcebb96eb279d31b68bfc49fd832027e7d', 15884777568, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '5', 'w2', 'weight'): (1152, 'dfa2c298a7666e8769e46cbc70aa7802e0cb578aa28dec295cd9fe7c7498f435', 6395652192, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '5', 'w2', 'scale'): (36, '3f916da0d48363fa49efb889a43bbcec27e093b884df0f17e6b5f6c588c49cdd', 15884860512, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '6', 'w2', 'weight'): (1152, '229cbfc3b44881873cf9546c9b61917ebfe88a38b4dc895a1fa824766cbad023', 6398306400, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '6', 'w2', 'scale'): (36, 'ba8340244ae1f6cd9ce8b5d1c4aa020bb05fba8c9b140d17413b3a6ad1bdf715', 15884943456, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '7', 'w2', 'weight'): (1152, 'b90a7f7ddab196820934bd487e37dd7855643038efb99c4507cb5edb7a489b6a', 6400960608, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '7', 'w2', 'scale'): (36, 'dc75f70dac973067a0a663c28a232475909c4c87d3d85f1785bc08ff8cb95b57', 15885026400, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '8', 'w2', 'weight'): (1152, '9adaa36eb019ff15144dc8dc2b17980b184d4ffe0a6087d91c3ab818648350aa', 6403614816, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '8', 'w2', 'scale'): (36, '3ba3ce7ebfa8bbb8dfabfdd21683101bf6c0de3dfeb9fc363b7d989bdc52c95d', 15885109344, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '9', 'w2', 'weight'): (1152, 'b8ad223d798b53f9750f5f4ebdba20215bfca925381e1bb466bb41d7fd4f6ce3', 6406269024, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '9', 'w2', 'scale'): (36, '143b04f3b16832569f5d3d2cf5a98758fc734770f0b5e1aee8fe0759916695c9', 15885192288, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '10', 'w2', 'weight'): (1152, '417cece43f5831e5817c84f6e2435f279896fda16dd9ffa7fee017dd8d5aaae0', 6408923232, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '10', 'w2', 'scale'): (36, '1ba8fe199a66af09100a57e429cc0b2f5e874354bc55e43562a18bb1e5687d49', 15885275232, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '11', 'w2', 'weight'): (1152, 'af6d978d814203d0f9da74ac9c0b7942a6234c0dee4d230addb5319618e25de8', 6411577440, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '11', 'w2', 'scale'): (36, '3ff26a02b0dbdadab14317166aadd0222480bee55a582671d0cc17aa5793461a', 15885358176, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '12', 'w2', 'weight'): (1152, 'f9859b16534dfef2ac3516cc98cd845095f698ce36648694e48cc99fa1e37051', 6414231648, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '12', 'w2', 'scale'): (36, '6643729799dfbdee4684ab7d6bfd77f15f8d9ebd5c091ec38e0361e35c067b17', 15885441120, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '13', 'w2', 'weight'): (1152, '2d0a562361ebb7cfed1b079ee013f22bfba6756e4d93155bc83eb3debbee064a', 6416885856, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '13', 'w2', 'scale'): (36, '7d6907f62ea76c2cc7133b60352af648d2377394bce31ea18b66b158cb9c3fe1', 15885524064, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '14', 'w2', 'weight'): (1152, '2550083b71d942102dc603189df51ae0da9d28ce5b7b89841e317badb08e43df', 6419540064, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '14', 'w2', 'scale'): (36, 'c8172c86ba811388080bfff0fad7cd1346b4a87841c3e3b8058385b8c3b0ea7f', 15885607008, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '15', 'w2', 'weight'): (1152, '7a3d5a6761bdf9138a934cf1971f8bab51913c87457da4ee055c98ce44226b25', 6422194272, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '15', 'w2', 'scale'): (36, '28293c1d7de45161553d88aaafc43136ebc6dcf4200073a3256f5ed329f86529', 15885689952, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '16', 'w2', 'weight'): (1152, 'b88f47f4dddfe78b16249947da57e6c3022247b4dd73061b221d12758d1a09c7', 6424848480, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '16', 'w2', 'scale'): (36, 'b8bb3b560c2910418b40aa05ddbf2fe22e5292edc56b0dc91a7ce6836a63993c', 15885772896, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '17', 'w2', 'weight'): (1152, '9344026192eb7bedcb5a1bb3d0186d4ea2ca99bccd043562835e8f93405a88c2', 6427502688, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '17', 'w2', 'scale'): (36, '4566a171296e2cc0d3c465faf9c0f7d1c262585a07003c22bb11d0aef3ec041c', 15885855840, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '18', 'w2', 'weight'): (1152, 'e7105f6f1bbc37926be44dba3054e7952085241dde6d95bd261f03aa70a04849', 6430156896, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '18', 'w2', 'scale'): (36, '62ea75c71c134251aee4e239149b364c525ddfabfca1535b16691c1a547a5c88', 15885938784, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '19', 'w2', 'weight'): (1152, '60f9e469aef0cc219af631098cc2e36e6590bdeb85bbce5d52cab74915880ff6', 6432811104, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '19', 'w2', 'scale'): (36, 'dfb81495bbeb85d60e3891d95ce352b043401966694a433f2b044cf0633b8775', 15886021728, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '20', 'w2', 'weight'): (1152, 'f056bc191b9609b7f37665138b75648502a231614ce98073e4ad6008216999fd', 6435465312, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '20', 'w2', 'scale'): (36, 'fbbd6e81f8540534283de76e60bbc82e9b8eb8ebea3eb27521c97ce19ae90552', 15886104672, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '21', 'w2', 'weight'): (1152, 'ad0caab62f0cd0fb675d05502d8b4c75f22badc1a114a5b7ceeba11fc0f709cb', 6438119520, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '21', 'w2', 'scale'): (36, 'ff5dbee191bc2e60749e48448c54db8a3898e3e0b4efc81e91a8353014b1a09e', 15886187616, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '22', 'w2', 'weight'): (1152, '957ed31195d3ddb979b9c98b7c53da6d2717f77b3ffc8bfe64b3fa529849e6b2', 6440773728, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '22', 'w2', 'scale'): (36, '47f4283c8003ace7e336f8c0c0fd48192a71c7594b35dc74bcd968c60cc34014', 15886270560, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '23', 'w2', 'weight'): (1152, '6cb98bd0a1d69f885551bb08de9ae8fe9b015b7f781713c678798fc7d0063e70', 6443427936, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '23', 'w2', 'scale'): (36, 'c7a5ad0c8087d7bf5a730e86c0a597f9e71beb21f6050e3048712046f3389d10', 15886353504, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '24', 'w2', 'weight'): (1152, 'ac254117eac1f9212b8537a9899967032526b91e22136971015528d085e5b1c6', 6446082144, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '24', 'w2', 'scale'): (36, '9effc58a3a1cd1ed5f646b943ed64fd11b9a85d0311a54635fac500eed527d8a', 15886436448, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '25', 'w2', 'weight'): (1152, '6de680c1c02e3e8e2528f49d943e122abae2ee851601c716312f50119e17e30d', 6448736352, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '25', 'w2', 'scale'): (36, '518c3573cf0460dff10743b8fad4c09b5200c5262964851e05d12b155fa6f9d9', 15886519392, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '26', 'w2', 'weight'): (1152, '95140f29ec3e43465a0404d6ab104e20ad5e475ade2dfff839aec36f6eff1c4a', 6451390560, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '26', 'w2', 'scale'): (36, '9a491f503dee640d6bce1bca89453e376b931cef940c38ef4ee4d631420cb627', 15886602336, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '27', 'w2', 'weight'): (1152, 'e559b86979acf3462c9233077a55e64ba728d5daaceb221b580585bd0d85791a', 6454044768, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '27', 'w2', 'scale'): (36, '2aed94ee78c0da9d9c97e052899353b00315176beeb70864cc084b5df35e60fe', 15886685280, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '28', 'w2', 'weight'): (1152, 'cbb172ee78e6c86ee2d9868e5920aee0eb0aed5c493aa9a4607ceade4dbac7be', 6456698976, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '28', 'w2', 'scale'): (36, '7ac5aa2b5d37fd50b65fb14a01013e6e3bd812362134a204daf03ba7d95e9a67', 15886768224, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '29', 'w2', 'weight'): (1152, 'a8d844922d59352cf203542c5b03e25110079885144ad15786c11144126cb24a', 6459353184, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '29', 'w2', 'scale'): (36, 'e78a2643023efbd79c20610390262cd80d452db88b522b2b36a9950a5ce12606', 15886851168, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '30', 'w2', 'weight'): (1152, '6305ef108273996a036efaa46067e7f797d46a220a293f8ab8d4528828cbce0c', 6462007392, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '30', 'w2', 'scale'): (36, '74c4932ef16b10509c23a64fd27247a6e37afa8f25273aa0eb10d093c59303b3', 15886934112, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '31', 'w2', 'weight'): (1152, '8e3cfa480776740aea98b4faab4247eb34e1ce866350f010cdc254cf6907fd84', 6464661600, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '31', 'w2', 'scale'): (36, '3fee8bc946dd19d12091708c1cf16920ea3378a06e5c1b3d44778fbacca846aa', 15887017056, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '32', 'w2', 'weight'): (1152, 'e89c66d16c67a87b9b5fe8a1215f0ec2455635c3ff708b1786548dfb344cfe4a', 6467315808, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '32', 'w2', 'scale'): (36, '82bcdbb97bf96f52186f6c89ebbe13fbb99cf3b540bb77894ce8bc26093302cd', 15887100000, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '33', 'w2', 'weight'): (1152, 'ac024faca2cf11c2d652dbd84723b5aec1cb2ccb48e6b97abb2fac6efb018dac', 6469970016, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '33', 'w2', 'scale'): (36, 'a62e197cef81ad7b2fc222f8d45e26c4f50878bd14cbbf9b7070074394d909f6', 15887182944, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '34', 'w2', 'weight'): (1152, '44265141b21c53fa7bf604031495c8f03cd3f4122aa0082bccb2de4330da64be', 6472624224, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '34', 'w2', 'scale'): (36, 'cb094caa2e2abd9ecae176102768c8efe4097ba2cf20256415e54bc1054bdf32', 15887265888, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '35', 'w2', 'weight'): (1152, '9a6226016d11558bdc017db5dc75bd06821034639e97eb12f9093517e2a33ad8', 6475278432, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '35', 'w2', 'scale'): (36, 'ede5d7fd8e1f18f79f1360ed67a93478e9b0fb4d428c2ccfb24f780f8e39c367', 15887348832, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '36', 'w2', 'weight'): (1152, 'cbbcc3798b4cf4cb070b27328612560a487937670ef01b9d6d64642b51009c09', 6477932640, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '36', 'w2', 'scale'): (36, '04e6c443f25d707a4c27ccc68232979746a2e1f6064a081e0038114a4a062d12', 15887431776, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '37', 'w2', 'weight'): (1152, '439fb7459ce84188f5c94da5b3a142d3aa05046712660a8953a10ec205ab9a5a', 6480586848, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '37', 'w2', 'scale'): (36, 'd2874605e06c53e392f4e7648094d74d95cc5d355790b5b8cefdc6c56b9bd98a', 15887514720, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '38', 'w2', 'weight'): (1152, 'a5ece281c7b41873a9ee73f62e4a32d1713c015e134f0043aff8d6c1a705dc4b', 6483241056, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '38', 'w2', 'scale'): (36, '9ac1350cac0bed7fde3c30a1f227c17fdeb3e0519e12efdfa0d6fb7b1ade124e', 15887597664, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '39', 'w2', 'weight'): (1152, '7d24d0ab835a4ee53e6d3eaac461eb3cd20325bbd53757d1733bb5e36aa4ee3c', 6485895264, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '39', 'w2', 'scale'): (36, '6085d4466999110f1c6ccceb0573e3f159cef7836e096832df2255ae6bef1bd6', 15887680608, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '40', 'w2', 'weight'): (1152, '3f42fdef2ffc64e79aefd2b051408bdf2348554a2c7d1c9bd77fc41f95fd8c1c', 6488549472, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '40', 'w2', 'scale'): (36, '71f5a958b861e183406c958bc27535d9ca6c1deed7c9c73c17dd63e99a010ebb', 15887763552, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '41', 'w2', 'weight'): (1152, 'a08d8f8b0a19e0cf736ce1d0ac9f4367fdd88176c51301becb86853f86e22ce7', 6491203680, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '41', 'w2', 'scale'): (36, '2aec4c5aec519eeaeb331ac61bb2ef2716f07b689f816a2cd5343f3c10cb1450', 15887846496, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '42', 'w2', 'weight'): (1152, '5bfdc302ed2e0dc2ac59d8fae98c28465eabe4460d62e9184cd81e24127598d9', 6493857888, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '42', 'w2', 'scale'): (36, '0f25a0123c1a5997444d68567e7e32371390bbc91739c2def1520750d28933be', 15887929440, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '43', 'w2', 'weight'): (1152, '4f6110a888bc93af06b1a5272884750a8f06c5b1effb6f99826b14b2f11f7c56', 6496512096, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '43', 'w2', 'scale'): (36, '5755c42d4551d0d1d09e7137fe82493da19edd7f837981feab6e0946457ef7d9', 15888012384, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '44', 'w2', 'weight'): (1152, '744c1ea2e9fbe377636c42bc9b7dfdf7762fbac2acfe48f5ca0851e81ff69d27', 6499166304, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '44', 'w2', 'scale'): (36, '95488af17cfd3a32846627f5b014bf5a217ee1c6109730343aea01da059a26aa', 15888095328, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '45', 'w2', 'weight'): (1152, 'f44c5c8c5b9411945d7ad8cfd7b6e0ee105feffe0f91d6305cbb5a0376c852aa', 6501820512, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '45', 'w2', 'scale'): (36, '0e37efd061841e7e89c551a26ec42fa46b1caf0068a771d1bc9dbf17a0bc054e', 15888178272, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '46', 'w2', 'weight'): (1152, '318465447b542b08b5dfb192d84c7f93e35d90c114a28c26f494aad0b5348a29', 6504474720, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '46', 'w2', 'scale'): (36, '8ecb4b93027d99b40514cc579416687efa4808944ba0665ca78a522650b16a24', 15888261216, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '47', 'w2', 'weight'): (1152, '8653b9582912d13293b7673b87249bd0136a667d893b2f9761a1b1ed6c18029c', 6507128928, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '47', 'w2', 'scale'): (36, 'cf76aa395f4ec5e636a70b2534806bf75acdcf24cc7548d88205a8e2184b92f7', 15888344160, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '48', 'w2', 'weight'): (1152, 'fec58a533c100f93922c4e8501d61c45652adbff852d11bc3b9420043b325a07', 6509783136, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '48', 'w2', 'scale'): (36, 'd0f32a47eab123f6f13628d7ca6d5ce0383b50eb5727a6ff9b55202b19c6f0f7', 15888427104, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '49', 'w2', 'weight'): (1152, '69e40fb7f6e313531f42d65b23ffb5cb98e3a9b94570b0fbd6cbc300b5d9f813', 6512437344, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '49', 'w2', 'scale'): (36, '05b773fc5ea352183a945f7601a7115f80bbd474fb2e8df268daceb4735f34ac', 15888510048, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '50', 'w2', 'weight'): (1152, '04e90598e032d7e239a61c4bdf90a6b01338e81db3f5dd91a140c04ea185d2f2', 6515091552, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '50', 'w2', 'scale'): (36, '417e1ba9802d5b9404c6924aa32de20b500d6c971f3592322beeb546f5948ceb', 15888592992, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '51', 'w2', 'weight'): (1152, '8457836907cc83da4c7bb772485dd84bfb75038e6f1f4f71bb5b908eafc97887', 6517745760, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '51', 'w2', 'scale'): (36, '5e1ab3b380b60d1032ceacb3aedba66a86d712a7eb27e428f405381077dfedf9', 15888675936, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '52', 'w2', 'weight'): (1152, '81d57923a5dd62fe2f38041701ccd7e373235d299977afd0ffea120b3f6d625f', 6520399968, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '52', 'w2', 'scale'): (36, 'd1d2e7ce076fa545f56286e954f26e1037bfa9613ff40d6f8276623a5489b47d', 15888758880, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '53', 'w2', 'weight'): (1152, 'eb61be4256f055c03ddecc80b76264f79b2b0ed4df07dcb3bb9e342bc68f5adf', 6523054176, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '53', 'w2', 'scale'): (36, '8eb5f51dc1f35347efb0b555fe956f4d1d1a585d0ce63c1737af83c5839725f3', 15888841824, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '54', 'w2', 'weight'): (1152, '8beb0474e88248fc403196f55729ba8e7174c90875121454ca6888632b57db5a', 6525708384, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '54', 'w2', 'scale'): (36, 'a62b2382eedfdbb411ce7f219be39d69a8415f761a6b35ddc95c7af4ada714c7', 15888924768, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '55', 'w2', 'weight'): (1152, 'fc31b8c35729d8ba21b72bbb1799a1da581fbbdc7227bfdd8618f24028c78115', 6528362592, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '55', 'w2', 'scale'): (36, '3b8c527825c182850e07717a3d03c451d2c62b92db020530f564c3b8de55013b', 15889007712, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '56', 'w2', 'weight'): (1152, '6a34eedd34b24c8af7d9456dd90c4f9422d60c382596be158e90c2e840713bb2', 6531016800, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '56', 'w2', 'scale'): (36, 'a427ca62681ad7112a8162f79cfc7f72b03f162cbf297deae7adc932353811ef', 15889090656, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '57', 'w2', 'weight'): (1152, 'e967dace9b8c481f309284db06d8408e18050fd3b4a87abd7b849ce3b7d57af2', 6533671008, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '57', 'w2', 'scale'): (36, '6b3b6472103fb7387408c72bb8c274de6d8688786410774a4c62d28c5b919168', 15889173600, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '58', 'w2', 'weight'): (1152, '3aefadfe151fc7c704937d4649d0b5bd744842fc3dd39ee8f6b33cf033a8d3bf', 6536325216, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '58', 'w2', 'scale'): (36, '794cc440f161850d3be0c9dd832f937abd8f791ad2fc7a761d84ce5d9ed39794', 15889256544, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '59', 'w2', 'weight'): (1152, 'a4936a9f2bc506971703398fa1803bf57da169ebe6aa05ee2e1b98e2ac402da3', 6538979424, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '59', 'w2', 'scale'): (36, '658d1e327932bd05241f2e0a73192658f9eb108b1ac5acf9672bf68d3d3d97d6', 15889339488, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '60', 'w2', 'weight'): (1152, 'e6e45fb1dd0ee9e064b96904acadb6baf0653a39154d58e50d3449a94a21f69e', 6541633632, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '60', 'w2', 'scale'): (36, '171db57bc5b0646f705ef63c2deb854d1a98fc1e5c864dbbcea95ab8038d1274', 15889422432, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '61', 'w2', 'weight'): (1152, '97fd45d11f16fd861aa86c01cef654f9d7eb019dceebf4711cd4d7e4d2c93c3b', 6544287840, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '61', 'w2', 'scale'): (36, '4a824566dde4654a642ed99b284d8e2a48963a15ff244af4ec507eee3b57eb2d', 15889505376, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '62', 'w2', 'weight'): (1152, 'b99d911bfc2b5b8405cb949a723c0663a168d1faf2374f28b98970726144b42e', 6546942048, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '62', 'w2', 'scale'): (36, '1331afa8590e20485119e0e6dfe9a55dc12b479c5b9c0168b06313b567db9351', 15889588320, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '63', 'w2', 'weight'): (1152, '074b165541effb61dcaaa50f8485be5eedf228dfacfaac7ff778d89020bc8aa4', 6549596256, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '63', 'w2', 'scale'): (36, '8d0c91fa189e37c24b27d3782dc10f30b8f4a203358718b4b447f3ce2597fbb5', 15889671264, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '64', 'w2', 'weight'): (1152, '6c1a53e39ae1dd69e30bf60c8804d1d30f422509d0f0ce8229dce389702e595e', 6552250464, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '64', 'w2', 'scale'): (36, '7c3c64f81998b898a5a4cff154e07eb33108cbd26056a35ab10a12e83765c452', 15889754208, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '65', 'w2', 'weight'): (1152, '6fb90824cbfea5a440d6c3e981e4ee10ba76222f5b207a30c0589651dcc56452', 6554904672, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '65', 'w2', 'scale'): (36, 'ceb49ec558b449d999c799064705f4784391f97f4721b8d5310ae71e73c6c3a4', 15889837152, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '66', 'w2', 'weight'): (1152, '26bf6d2adc6000f318098792803233dd45359abe36d14fef849c8cbc6ec54a1c', 6557558880, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '66', 'w2', 'scale'): (36, 'c4b631e37d5ffc7443aa67347927d232ee2263a09ce2c3dc5fd663e3e8a0052d', 15889920096, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '67', 'w2', 'weight'): (1152, '10ab03e6604de409f62193b21ea7859c6d57f280ff60bb2f87cc7893c9c9a98b', 6560213088, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '67', 'w2', 'scale'): (36, '85f2a4c7f8f22d2cb93f1932bd5f46337dcdfc0b6998b2ce4f1ef82363151f79', 15890003040, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '68', 'w2', 'weight'): (1152, 'fbd73da33eacf8b340fe3db9df8f4b43b6127b2905e1118df4ead91fce1490d1', 6562867296, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '68', 'w2', 'scale'): (36, '6817656045144c3bd15462d8b4b3959261c7686b9131659c1c89b5935bcfecca', 15890085984, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '69', 'w2', 'weight'): (1152, '72ccac0d9be1f1a4a1bcc5e100d26e7b35594b98ab37fca9414dfd2d0c28f9b5', 6565521504, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '69', 'w2', 'scale'): (36, '3136c5fe8ed31751b39729d6edba804f663c2e6cd78df52abdd76647be279a3d', 15890168928, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '70', 'w2', 'weight'): (1152, '84274454634273e820616b48e4f7d1a85c70c1fc1721dd6aabd2b60dbe78f811', 6568175712, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '70', 'w2', 'scale'): (36, '99e2f02cbec9ab753c576c13e94937c895fea46882aa845c3dfaf2a8afa137ab', 15890251872, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '71', 'w2', 'weight'): (1152, '7c9f19cfb9d8fcbf0f2a5a255a0071ec985040603a3df98841013b41da2235af', 6570829920, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '71', 'w2', 'scale'): (36, '348eb6cb8b629379b3a14059f2bb5c68e9ad1187c4526c0f650a2bc9bb2d2c29', 15890334816, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '72', 'w2', 'weight'): (1152, '0464604a538341a04e8c88b40b4a062f427ff685970e4c6dc0e9162ec196972e', 6573484128, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '72', 'w2', 'scale'): (36, 'bc1d42ee0fd906305718fe6be8b42692a0c0cc58819e1c391b075830510a8ab0', 15890417760, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '73', 'w2', 'weight'): (1152, '310eddf2667bf9be0386fbb69ced88dec58ad87b8f85ca2449c362fbf306ea6e', 6576138336, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '73', 'w2', 'scale'): (36, '4bd9d251b3541f4dd6ab8c94fd5a7d4726ee7abd957a467ff15003e052b7ff24', 15890500704, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '74', 'w2', 'weight'): (1152, '6ff431086348da87a57aab712fdd157a4e4fb48ad8d60d5952687013d92f29bd', 6578792544, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '74', 'w2', 'scale'): (36, 'fde70b0938a29ae697b2240c4efbca727f8c2e103a5eede008e9f1b15e18979c', 15890583648, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '75', 'w2', 'weight'): (1152, '63cfdf2242b84dcbcb9dc195508162d8f0bfa7a32e1a9a9f1c8c38a6eb6e345b', 6581446752, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '75', 'w2', 'scale'): (36, 'e74d22cf00f19cefd80d4b7261a6b27207a59474acafb5dedbe5116ea6144e32', 15890666592, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '76', 'w2', 'weight'): (1152, '31ae96820e3d0e79dba0cab14fb2abda48425d5e4316a9a0b8d034e86ef87ad3', 6584100960, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '76', 'w2', 'scale'): (36, '53ba36a4f8f8d6dc778a0bf6a1510d86376c5f0def1404c678147baadc032ba9', 15890749536, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '77', 'w2', 'weight'): (1152, 'aea2f32e716219fc6f1817f01514c7bcc1f30991f60eb1f0ff3f6da729f3d694', 6586755168, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '77', 'w2', 'scale'): (36, '1d3990a2f59e67b5d61f61bcd9acf6dbca090db6f14ca0ac5cfa2f29c277324c', 15890832480, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '78', 'w2', 'weight'): (1152, '2f37869135edfd8dac8d1b435ef349adc2ae96707b5cc403d99dfc63614c9d1c', 6589409376, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '78', 'w2', 'scale'): (36, 'e900496c24ef3a88d54ea770b11f49c24aa49053844a831af2652afbf7aa312c', 15890915424, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '79', 'w2', 'weight'): (1152, '50c22b9e68a73bab34045d07238c73b606b0362f0cfe4f4d3f619c7cfd3826cd', 6592063584, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '79', 'w2', 'scale'): (36, 'e0014e9476e26aacbf382fc9d0b025712ec56ab11f631a0e0e0e27794de4fb4b', 15890998368, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '80', 'w2', 'weight'): (1152, '8be8ffcce5be461ec3f981a46b870b37764294e72158b2af41608ad5cb15f2c3', 6594717792, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '80', 'w2', 'scale'): (36, '1909927bc0e9e0e5b70d85076536d179b99c532965ec64a99ef994644e4aba7c', 15891081312, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '81', 'w2', 'weight'): (1152, 'fb922053a8d4f4b7e4d04085ddcf50c65d8b47dcb14cf34470f84850e3355f6a', 6597372000, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '81', 'w2', 'scale'): (36, '23d12ed7e8df319e3ca79acfbc7fce026554d60eee9b064999a1f2ccdadc9281', 15891164256, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '82', 'w2', 'weight'): (1152, '75bc630bcddf3daa2a85f4c0b685f1ae529fad711f870641b3f8b867f6be653e', 6600026208, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '82', 'w2', 'scale'): (36, '052d43a6fecc56bc6291d416cb4124c15697e133eef4557e9bcda67a426cf4c0', 15891247200, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '83', 'w2', 'weight'): (1152, 'b80d8d95d4907e4363b74282b39d6c17b8221a67eeaf949819e290099d2fa82d', 6602680416, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '83', 'w2', 'scale'): (36, '2867584adadf7a9c20ab66f88a44fb3f2c111079d3b147e8339bb776e1639752', 15891330144, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '84', 'w2', 'weight'): (1152, '0f53fd01800b3c869c1ffeccd70fdf63d6364cc0ad27b823d7ea9c32bf1c3984', 6605334624, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '84', 'w2', 'scale'): (36, '69aadd59be6fd045083daf46d59d2fa3d839b261d6add84c2114113dafcbcdd4', 15891413088, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '85', 'w2', 'weight'): (1152, '9afe0988a5bf687073b59d74326728c0604e15fd16af2c3a072542068757e5f4', 6607988832, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '85', 'w2', 'scale'): (36, '00a3c8e2f419ffbc9e31ea801fb052720d1d732a28d187bd0f40a95b07716eaa', 15891496032, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '86', 'w2', 'weight'): (1152, '1cc46b75b53ddb19a7c1543d003b56fed224109e560791db5a523dbd0d7cd323', 6610643040, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '86', 'w2', 'scale'): (36, 'ed69b3f48c391d5544332463db0ccd6ac836396182cefea1c392c9b3f208aba2', 15891578976, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '87', 'w2', 'weight'): (1152, 'ff930d04620ebd8a48b7b2fd09b5efdfa9e2bdbc0e2e749044d302856c8abd7c', 6613297248, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '87', 'w2', 'scale'): (36, '187ce696d066a08c062bcc504076188941d5e356190cc3804dc06e002f40b298', 15891661920, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '88', 'w2', 'weight'): (1152, 'f445b49589e68997014768a7bfe386a94e88ec6c35fda3a09c074576d6a0a2f6', 6615951456, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '88', 'w2', 'scale'): (36, '22bac80d4bb4a418aba447da42761a083303ff1f9994e6e06ae9a40ddb5f9b61', 15891744864, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '89', 'w2', 'weight'): (1152, 'cf9e96173ae130c5dcdae10319f4db1f289ef6f3818891f0dd613ed043ab628f', 6618605664, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '89', 'w2', 'scale'): (36, '63da26625f7c086a5dd8274767c25ca8d028e61ed356faa86487e4e2fd107168', 15891827808, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '90', 'w2', 'weight'): (1152, 'c559d528384ce96dc53acd91de86a746e615f4ddec3439f7fa200fe1698cea02', 6621259872, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '90', 'w2', 'scale'): (36, 'd264ce6202f67f851c3e73f77032d9aed804afb130105d9bdb53af234c5179f7', 15891910752, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '91', 'w2', 'weight'): (1152, '261395021f0314c9d4efa7cdcda8c2900bead330ec10e0c09e895e0df446d637', 6623914080, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '91', 'w2', 'scale'): (36, 'ced49b39df55176ec08dea42652a9ab2064fe1ede6a6b027e1e3e370d2186643', 15891993696, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '92', 'w2', 'weight'): (1152, 'eabbe5d1a46fda606289474ba007cee16751703778a890a94241e43dd6ed90da', 6626568288, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '92', 'w2', 'scale'): (36, '11c73c9e4699dda44c490573d939f5313339a5aaee1fa25f4d46249b447cc673', 15892076640, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '93', 'w2', 'weight'): (1152, '255b17c57b49345f7564c9d155c99c7d32fe94f957718516da8ff7ac929e1c1a', 6629222496, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '93', 'w2', 'scale'): (36, '09b3ad426182e238993e42333a012902159eb7dae3055d717efdb3121e151fd3', 15892159584, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '94', 'w2', 'weight'): (1152, 'b7a8aaf5a28c53afedcb1bd510cfc5dcf94990f14baf7f4dcd91e3aa245d5e15', 6631876704, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '94', 'w2', 'scale'): (36, '1e80e674fcc8d8b06c92bff62585ed85707fbf742a1e296bc8b002a4e8fb5293', 15892242528, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '95', 'w2', 'weight'): (1152, '4a678ace99ec300364f43f1f05f0d03f0df8fa1ba549a9a96b2ba6276a8aec02', 6634530912, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '95', 'w2', 'scale'): (36, 'd962ea6cb883d8c034a71f88620e250851c505b9dae72adb89fb4f1dce5ad39a', 15892325472, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '96', 'w2', 'weight'): (1152, '8179663547f2606cd75ddac5754acda244b2a2e1057bcefe9e5c5d1d1e62bc7d', 6637185120, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '96', 'w2', 'scale'): (36, '567520eedd28409dda65fa1dcbbd9c7df102571590c2848965a85edf33d9a946', 15892408416, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '97', 'w2', 'weight'): (1152, 'c7ea28e9916d082251036cf0e01539510a16ba19af2454d01331ef9fd30b51ae', 6639839328, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '97', 'w2', 'scale'): (36, '1a8de78bb271a3ff0968cf21f92d945635753ac393c9c9b25bc67218b19e6a76', 15892491360, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '98', 'w2', 'weight'): (1152, '30a79b5f08024d859a760ee7e4b8c38a759749ae3248fcb7819ce44403f0d692', 6642493536, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '98', 'w2', 'scale'): (36, '0dc12bddb4ef1a7887b95cad5883696ca6dada55a6cc0d40efefb7491ea1e892', 15892574304, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '99', 'w2', 'weight'): (1152, '07a7d38d8ba0edfc09fb466daaea0564ef40991174f1db892d0e90054250c851', 6645147744, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '99', 'w2', 'scale'): (36, 'b5d1e9c78e0c04bf42548cc1400fa037d40c9059504b2f92e4fabeb6b52bc47c', 15892657248, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '100', 'w2', 'weight'): (1152, '3979481c8f24c782867f0f478448e8a421d2e3b2441130e807b77dbb721cd0ac', 6647801952, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '100', 'w2', 'scale'): (36, 'bd65544528f67b8118ec4be7fb7f6542bb57712dc79b40235222a62caaa36193', 15892740192, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '101', 'w2', 'weight'): (1152, '8488f89d6e0a983ecfe865725481467309ff83ad74fea0bd674ad4ae8baa195e', 6650456160, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '101', 'w2', 'scale'): (36, 'bacc52ceb7f1a424bf6678ebc23b41b96123e5a963c7f672f3588759ccd64e4a', 15892823136, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '102', 'w2', 'weight'): (1152, '52b33ebe62c5e2fd7cf6c607ac6e028cd1f86cefffb33dd41a2a4a2dc8082e91', 6653110368, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '102', 'w2', 'scale'): (36, 'a97274726222f25a9ef386d54e832f4037778b1316175cb20d35a940e26f9130', 15892906080, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '103', 'w2', 'weight'): (1152, '94a644088b73d88fbbde461f90943d60163434303add12bab17290554710559c', 6655764576, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '103', 'w2', 'scale'): (36, '7f370ed435079467cd7ad2dba1d6d21ab18864274f59bbc014d7e2f2300d6203', 15892989024, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '104', 'w2', 'weight'): (1152, '366d9b932bb6148bd7d8db494d8220f6b29bae3df1ae43991be6dbaff998b749', 6658418784, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '104', 'w2', 'scale'): (36, '0c4e9744ccdb2a3124e99eefdecb918ed68d29f7ec727099daad5685f1eda9a3', 15893071968, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '105', 'w2', 'weight'): (1152, '7e6eb001316a9cfb0f01875a7aeaa022495d971db9688ca7fe7bfdb927d837ab', 6661072992, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '105', 'w2', 'scale'): (36, 'a494ba84b4f48696a78d8130df647b0fc7d5b8f91a57d7123f4bd73548a6b4c0', 15893154912, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '106', 'w2', 'weight'): (1152, '39d0cf5c4886646c7ffb691d5fa5d00798b66178f053aad7f412b35f3659c6c2', 6663727200, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '106', 'w2', 'scale'): (36, '74165c27702ed7904bffc6e400275f3c435b70090c4f0ac5966b76112ed6403a', 15893237856, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '107', 'w2', 'weight'): (1152, '8e685707c364f712cef5cb9a58fb83e0ac88ec6feb38b1d3f405a7fd65fdee4f', 6666381408, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '107', 'w2', 'scale'): (36, '502cffa1a136c71051d834520a7b4df40889b72b7d1059e625e648e096b0a261', 15893320800, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '108', 'w2', 'weight'): (1152, '529cded098b13120aac29dc8be9cfb046cc5d0b962f9874df43cec4aa3ac40ce', 6669035616, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '108', 'w2', 'scale'): (36, '749c8fe69c31b0854577681c3cf12c7b3437ad4d8e6ffed0986b0eacd5879bd2', 15893403744, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '109', 'w2', 'weight'): (1152, '33150ccc05f07e8f7e8131438d4c44fbb4e8e7a39e7f9c9dd18aa73a8cdb77b5', 6671689824, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '109', 'w2', 'scale'): (36, '17a7bffe294b5e8ba3b82fa1e7d9cc3d6a7e229ada2cf647c56a74a18fa09703', 15893486688, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '110', 'w2', 'weight'): (1152, '0e6d747e23a6f11472a0e4eaac86d90d18a77b90b6879bcea5054ed4a9e08c94', 6674344032, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '110', 'w2', 'scale'): (36, 'f8019db56e8a9613f37173d56b35541b3c97651b280d5a557bb02587653ebd20', 15893569632, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '111', 'w2', 'weight'): (1152, '01f186dc0e534f22d450579c823ed9836ead653e329c6c593719784331b425ee', 6676998240, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '111', 'w2', 'scale'): (36, '3052a7dc1116bc8cc2ec38580d06749d1f4dc42250d8630d096721c4e8c56094', 15893652576, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '112', 'w2', 'weight'): (1152, 'cd3894d44463ed49767fe8d80888a20a41b5f2d14c2d610f3c81250ead493113', 6679652448, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '112', 'w2', 'scale'): (36, '5e2e640f2ae32471b70e27e103aa44b76e60f8235196dff2f02c11210890dc54', 15893735520, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '113', 'w2', 'weight'): (1152, 'cb3b2664a88d46dd9f4e956155f164edee30042b9c9d3ae2cfd48cec9c10269a', 6682306656, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '113', 'w2', 'scale'): (36, 'e66c66497cf9e0b5ecae09dd1a5f3673da288ea755c57e21d5ce769a12bc05f9', 15893818464, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '114', 'w2', 'weight'): (1152, '4d5a858d22727f0328ffc04b93c2d357682002a0e47fda6e778e7e2602bc9e60', 6684960864, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '114', 'w2', 'scale'): (36, '63d35f28e9e8052a14f677c0ee33b43d96de8056dec66393ff29cdf4e7e5fe91', 15893901408, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '115', 'w2', 'weight'): (1152, '574b3cd0a943b905bf52636aa5039231762d6a89e37d6e9d3a8b201e5efb6755', 6687615072, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '115', 'w2', 'scale'): (36, 'ce013e39679f434dd7ddc367096bfac6be0edd48ac99f37696d5637539ccf084', 15893984352, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '116', 'w2', 'weight'): (1152, '1a2ba341d322b8e865f3079ce883bf0073743a353ed5d42c689b511b0e90521d', 6690269280, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '116', 'w2', 'scale'): (36, '8aa7701694e20ca3dd7e3a6093058e3abd84720ee9ae41393a9ae3020d93c4bb', 15894067296, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '117', 'w2', 'weight'): (1152, '71198a53cf48931812d13b5cf4b6a9160afa7eaf195a7ad5cc3d02a5993cabdf', 6692923488, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '117', 'w2', 'scale'): (36, 'e9c34648bbb20d89ded6d92d36194fe95feb38fea6747fd2e811bdb1627de81c', 15894150240, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '118', 'w2', 'weight'): (1152, 'd0a457d9afddc93c673885fb6deef49fefc14161d2d0c1060eb4eaf920749010', 6695577696, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '118', 'w2', 'scale'): (36, 'cb3823a87e62487a88f167f055c35aae958b6567a2943dde08448bf508900b83', 15894233184, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '119', 'w2', 'weight'): (1152, '5ac075566708dd6deb0105c3cd1dd5f23583bc0bf86ee5e786972cb58dfe8ddc', 6698231904, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '119', 'w2', 'scale'): (36, '894964a1bdeb5bb0d20c7841c4eeab52babc77d57d0be0c93cee30e6ebdde08b', 15894316128, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '120', 'w2', 'weight'): (1152, '5becff997706445ef204b61c9025ab37f1fcfd4fd7cf938ee205b7c6c1844a16', 6700886112, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '120', 'w2', 'scale'): (36, '4ce90c21188f77239314fd6cb7f7bc69a4b614353bdc84840317025ca6351e4e', 15894399072, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '121', 'w2', 'weight'): (1152, '3034d65f2dd341972ebc763ab5594574d16a3e0c176c3e618d3b7fc027f01c70', 6703540320, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '121', 'w2', 'scale'): (36, '6862232b2cf22c469e3927c809f4472c1ed0800de82126e041bf93af8f3222b6', 15894482016, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '122', 'w2', 'weight'): (1152, 'b2c8f168e8018d5746d1cb806edd0ca6b155211ef78ce5cfd742e9046a48ca85', 6706194528, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '122', 'w2', 'scale'): (36, '0e25af98603999f8bf5c3ba5b1bb32a3cc5d5a1674ec3fccf748269ea7e64728', 15894564960, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '123', 'w2', 'weight'): (1152, '3827ebb666cb72240f89f6cba41bedd215c456fffa6d1d9cfb79646fc2c0523f', 6708848736, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '123', 'w2', 'scale'): (36, 'c20420e614f4f21c1e84254bc4ad2b058a44c49000446ff79e40a7efaf684cb4', 15894647904, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '124', 'w2', 'weight'): (1152, '022ee872a04fb738c5e15a6277bc21440159b56cce74556bfe54c5510314bc2c', 6711502944, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '124', 'w2', 'scale'): (36, '1edbded71ecc528ab48eb8ed6b7fee198f8e0b54650e1405f90056362fec0d8b', 15894730848, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '125', 'w2', 'weight'): (1152, '99536ade22db190795367d6e147e750e11605c1d826f090af63f6a021dda893c', 6714157152, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '125', 'w2', 'scale'): (36, '21e7cd5fbe2f555bdd422a9c2591b18ebcb4ee6d05c4f86e2997e16419ac4a6e', 15894813792, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '126', 'w2', 'weight'): (1152, '4e5d37c603cbc8bebafebd58aeed7b4fb43bc850bbecb3a4f2d3f6fa9d63e835', 6716811360, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '126', 'w2', 'scale'): (36, '810c2b192d08d0cebfcc420ba7b92644d567adbe76ce45dd0a80272b4d12ccfe', 15894896736, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('21', '127', 'w2', 'weight'): (1152, 'fa66d69a7890a6c33928d3a423fb7661c4dc57890354269b66f0725af0f79d14', 6719465568, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('21', '127', 'w2', 'scale'): (36, '98674ef0a9b148df894100d2b0cee0801bead0efb21e2860f576d6c5226aac2c', 15894979680, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '0', 'w13', 'weight'): (2304, '87f4889b9d77a673b35b823f15f0e6964c69543b3275974ec5613a4f1bf947d8', 6722119776, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '0', 'w13', 'scale'): (72, '4c49df5c27f738b55ccd2317a2f2da4427ea0110e3121ba130eddba18dcf0715', 15895062624, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '1', 'w13', 'weight'): (2304, '049e0660918c1b00e16966d88fe302536f2c68028da92125a694a80835ef0d4d', 6727428192, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '1', 'w13', 'scale'): (72, 'a12d80771cfc0365dd8079f0b54c2996df764a041cf86eaa9aedc9152e6a752e', 15895228512, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '2', 'w13', 'weight'): (2304, '09daea01c2de391a088d8eac08013748b454a60dd331c9027c5351add59cb363', 6732736608, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '2', 'w13', 'scale'): (72, 'dd7f909e43c5bdf73c426ed34094998d6f56535f2fb41ad48faafd2ebb01b7ac', 15895394400, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '3', 'w13', 'weight'): (2304, 'e940d372c6de2e9a499c164421fea2d4190726645067bd3d7dc2c39ec5e2bfe6', 6738045024, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '3', 'w13', 'scale'): (72, 'b3ff845fec2f94845e238442835921f0f96f838416946fc24ec2912ce77a47e2', 15895560288, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '4', 'w13', 'weight'): (2304, 'a62794d431035070d90ebbf88de97842d2e18cc245ef91f2e2a7d7da9e1b6279', 6743353440, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '4', 'w13', 'scale'): (72, '5fd40936712af64c98e639dd5744b8f24cc793cdb8f909edcfd047eedfdfbca1', 15895726176, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '5', 'w13', 'weight'): (2304, '8490f62d07d9113febef7fe79895a2103c42663a2f421369c82d3edbd6ba7be6', 6748661856, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '5', 'w13', 'scale'): (72, 'dcfa2bcb2039c8eedaa349a1e0c1e8e308e5d4f4d8148d6194afb9dc2241ac84', 15895892064, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '6', 'w13', 'weight'): (2304, '1e07a1b173c0341fd75fb49ddc2a7d828c20782181ed205fb7d026737af09c8b', 6753970272, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '6', 'w13', 'scale'): (72, '9bad023809513585918abe8531c10baef158787d690155955e632ad42bd8ca83', 15896057952, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '7', 'w13', 'weight'): (2304, 'f53b59e48b8b930dea18227b3fd145509e78fc6b50c10493f291eb80aad2b186', 6759278688, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '7', 'w13', 'scale'): (72, '1a9ccbc9a18481beedf06b639f3b0807031f562b8b2af770e3305914dfa6c5d6', 15896223840, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '8', 'w13', 'weight'): (2304, '60a0bf5e5e654d27b1d0ef1b9796d077fd495e49a8f4dc2e0e6865de0707c5bd', 6764587104, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '8', 'w13', 'scale'): (72, '34c228589439c8533c6037657eed0dd5d4ffd6813c8fb781db733a0151adf3a5', 15896389728, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '9', 'w13', 'weight'): (2304, 'f9123f4273c6ee46e7921f44c055da46f82a9713bc83f0417a8bf12ba6e8fa57', 6769895520, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '9', 'w13', 'scale'): (72, '720fe01d8b2ceeff9e87e58de84601e92fa31924c99e0c0ccb35c998a1ae6f44', 15896555616, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '10', 'w13', 'weight'): (2304, '582e74c20a6044ceb8616a16e29953e65d43278b7db2707e5519613470918ce4', 6775203936, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '10', 'w13', 'scale'): (72, '567d518d0e36187a75ddd63d83598a65eafef0f30cdab115039c6378083d258e', 15896721504, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '11', 'w13', 'weight'): (2304, '23c7f97b82bd4f1e49b6b1971de2d51147fea6b5c72be523436fdc8fbf8704b5', 6780512352, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '11', 'w13', 'scale'): (72, '631f75b91538c49ec3e0fb5bedba19736c129b25f71f57ec5c1831c1ec6ad73d', 15896887392, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '12', 'w13', 'weight'): (2304, '4945b64009a85b2cf09bb5352493bd717dec894cbad780f1d1996a6ed6374b45', 6785820768, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '12', 'w13', 'scale'): (72, '48cf3a57e6d0f1ec1226b5452d1d9c924a0e0582cbc1a2c81af9804a14849b04', 15897053280, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '13', 'w13', 'weight'): (2304, '8d1f0f25c4cff67a376524c0c6c45e59bacfcf79a19470c81e554ce54bf1eec7', 6791129184, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '13', 'w13', 'scale'): (72, '8ee47c8a2b92d19c466b6a895f8eed1f117471b5f8e564cbc1881384d3924eec', 15897219168, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '14', 'w13', 'weight'): (2304, '9dd401bbc868f8bc80520eaf2ed76668d1ca5161203473ec5a9a8ada13edd815', 6796437600, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '14', 'w13', 'scale'): (72, '8ab87618be538c22bddb43b4097b167ee25a6a5f627bad7334a7776eed2db768', 15897385056, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '15', 'w13', 'weight'): (2304, '0c147a56eeac8a414122b0d399c3aa2a77a802fdd72d2fdcd6a7a03edab4b4f7', 6801746016, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '15', 'w13', 'scale'): (72, 'abffd05befec929baaaa8ad078910238b2f5608b4f27eef8a7246f54bfa8816a', 15897550944, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '16', 'w13', 'weight'): (2304, 'e0b1d2aefe02023cce1d2ead016fea334819fc9eeb71ecbecd47385570c6f6c3', 6807054432, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '16', 'w13', 'scale'): (72, 'b6f4a3bbb808e40830afd95a7e8c0d4c5861954ec3436a81d5cf641344816eee', 15897716832, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '17', 'w13', 'weight'): (2304, 'ab543ff6a8c74dcdf08c3129991f26b5f28edda12eae047dd62acf701145599c', 6812362848, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '17', 'w13', 'scale'): (72, '955f22c69e137a0cad1f8b651682b3fe16d92d24a93daa7f683c1e2dbca0b713', 15897882720, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '18', 'w13', 'weight'): (2304, 'ce62045981aa1acb90c61861d802b1a4df0b60114f8f047c35dd71ee0d4e9f7f', 6817671264, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '18', 'w13', 'scale'): (72, 'b1bd896561e6419c394c11a617c84df6691fdbbc351deb30bedeb5ef1495bbd3', 15898048608, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '19', 'w13', 'weight'): (2304, '8385b6cc77b03170cbe71f770625525cdcedd23f7d6f7beb977a07f696e00e42', 6822979680, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '19', 'w13', 'scale'): (72, 'e2005c49e6bf522123aa355c5e3b4efff2f2e98a4cba4ac51d724b5e5bbdf7b5', 15898214496, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '20', 'w13', 'weight'): (2304, '7ad0185f19aad11059577c907ede05278fa584314abb2b613083c28a4aca20c7', 6828288096, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '20', 'w13', 'scale'): (72, '15dcec0436123e904a6545332c62fb0247393e3360f6e44b23e2e7568eae4845', 15898380384, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '21', 'w13', 'weight'): (2304, '0ea4fb95266d0245d17a62f53b001986e104d605ee4d0aba5f0799aa572e492f', 6833596512, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '21', 'w13', 'scale'): (72, 'b15069595b9815a347179a16d0ca9d7312135fbf34fd21146f33f2be5afac793', 15898546272, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '22', 'w13', 'weight'): (2304, '3faf1dcacc9f21b05c79559cb1b16c59f1a5c8016c4f60ea0d01dc6a1f3b9ce0', 6838904928, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '22', 'w13', 'scale'): (72, '2c3ac547c158fedf4fd062e021088c4ee7a62b7efdf6314705f7a4dfa20acb6d', 15898712160, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '23', 'w13', 'weight'): (2304, '01bca31b8a07aeefbc5060d7c81b09dae41b0569a5b0d6338948c915aa1b2847', 6844213344, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '23', 'w13', 'scale'): (72, '8739c4205767c26db04a4b561196a5ababfec7601f9b1cf525d2131c18f09d6a', 15898878048, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '24', 'w13', 'weight'): (2304, '367aa5ce4e794aed0b0f81b910d1fc557963036b443a847a1fed8a6eab4fa6aa', 6849521760, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '24', 'w13', 'scale'): (72, '1ac60cb8431d124f070474b90bb8424c85e9cbb9351e3981c053d9478ab27b29', 15899043936, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '25', 'w13', 'weight'): (2304, '128f57a9f2f4c0ed9010c7232f6e677b3c7650b6aeac47575880aad776db3351', 6854830176, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '25', 'w13', 'scale'): (72, '393f68a293569ece3563288cf3fef09b3a4c711732abc06d1d8e356a96ee5999', 15899209824, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '26', 'w13', 'weight'): (2304, '51e432bbfefd4f6fe4bfc5744e56a9d0ca312f32fdc32839890bfff5dfda72b0', 6860138592, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '26', 'w13', 'scale'): (72, 'd6e339c16309f2a814e008b16b6daf3a03caf3b614f8867b8148618e3f13e83d', 15899375712, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '27', 'w13', 'weight'): (2304, '6b83c6872da67e15bd9ae4630910cbee047be6f9937fd472ddfbad74611c925c', 6865447008, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '27', 'w13', 'scale'): (72, 'dd8d6a999183457fafb587aae47ef5374a614f73bb536877c3c2850efd3677ff', 15899541600, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '28', 'w13', 'weight'): (2304, '60bc0316767d4e90f39b2d7297738b2cf87a383d4bf6c07cbb42f0d31a23d770', 6870755424, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '28', 'w13', 'scale'): (72, 'd43239d4ca57ba2ec219e1079c0b4ca24cee59aaddabbb86fdcef681ec4f7654', 15899707488, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '29', 'w13', 'weight'): (2304, '6a614eb64f6da273a54626c6b0c701ca14bc78454dd1d1122f61c962f2caa0e3', 6876063840, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '29', 'w13', 'scale'): (72, 'd4163e5246a66cf0d5df4e1fdd55ec6a683e856c18423f1374c7f1d194ee30ae', 15899873376, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '30', 'w13', 'weight'): (2304, 'dcef656d7b6ba4dcb88d70340a836f346dc2df510b2dd399afd3f2e466080a57', 6881372256, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '30', 'w13', 'scale'): (72, '5a3733a2958c5b97395bbcc7ac1ebe1d729718f278c31b5448a577667076267f', 15900039264, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '31', 'w13', 'weight'): (2304, '4f7fdb99b4965cc1da4f143554f2be480553d40bc9d3c831d361293a230b2396', 6886680672, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '31', 'w13', 'scale'): (72, '4d6abf2176ee624a2507961b21add11c2465e212987b5e46c3632e7f043a4a6e', 15900205152, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '32', 'w13', 'weight'): (2304, '6679515f836972b5bd4ce6796b63d244e3eadcee06dda2519d3a62dcd6756b37', 6891989088, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '32', 'w13', 'scale'): (72, '0d8573433dec135256cd9a231b817a6aa2318607715771ed2f9c19e5ea09bcaf', 15900371040, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '33', 'w13', 'weight'): (2304, '6823e4747aed290c45b8bbfb0ff3ba968480a04eebb203768ec23595d9fa9541', 6897297504, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '33', 'w13', 'scale'): (72, 'e1d85db2ad66f2d6235008693dabd256416b10adc048465505df1dc10f736a15', 15900536928, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '34', 'w13', 'weight'): (2304, '755af853edd4d6383e0ef03bc17cec39f61c21b3dfafabbee7645b631e26e70b', 6902605920, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '34', 'w13', 'scale'): (72, '82a9c98660c9dc17c97cb83d33b5d8c6be0629355aa8bb81eef0d0fa04dc3458', 15900702816, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '35', 'w13', 'weight'): (2304, '972c2868d44a1d6fe6c713147f91aaef4ab7c2bba3dc1af9148b29f4f48aa0cd', 6907914336, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '35', 'w13', 'scale'): (72, '3188bbf58322f6d777d9341c0cace11077c0b4e88b5f8b540c4baa8b907eca59', 15900868704, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '36', 'w13', 'weight'): (2304, 'a4dda28837dda3ff06dda80b6fd5678b1af2afab419e18a323c14e91d5535871', 6913222752, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '36', 'w13', 'scale'): (72, '7300632a02e0a98464ed6a84be5292b330babb0d56bfc07132e4796e62e78c78', 15901034592, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '37', 'w13', 'weight'): (2304, '60434a9ec702c937003798bc3d00381907e8ac99317b5fd73e1b9ab969b05d84', 6918531168, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '37', 'w13', 'scale'): (72, '8e86c11cc7d81f6ccda6bb6a4bc4030af9a62abf3b62803044bcf0f9ab394226', 15901200480, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '38', 'w13', 'weight'): (2304, '09b7a5fd4a81e5101283beffeb34b7cf0f1ba04137defa9439c89061aa3a0fd5', 6923839584, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '38', 'w13', 'scale'): (72, 'd58516aa9d668f3e41570a8b3431bae0359f33f60e63400e43b8f9d4520843c7', 15901366368, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '39', 'w13', 'weight'): (2304, 'c0be193f3d60e6959e58e7a521d8d299aa74662f0ef790cdbfb8a347d473d005', 6929148000, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '39', 'w13', 'scale'): (72, 'a0076232e351f93bb053de0fcfaddeec8c0c4cae5f3288e2fccf22bd8d1b7f34', 15901532256, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '40', 'w13', 'weight'): (2304, '44cf4c90eb218edcd2a37ba2a823aff61d189968ad02393e4837c84982741565', 6934456416, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '40', 'w13', 'scale'): (72, 'c00ec84a8726dbe4f327c56a917a75e741db445f5632ef090dfc529dddf7657c', 15901698144, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '41', 'w13', 'weight'): (2304, '0120004874f0a790b9694671589d39f25fabf97ea43224cc4170ef774143bc3b', 6939764832, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '41', 'w13', 'scale'): (72, '74e4349a54acb8223f5e41dde1ee7c1742b9a68b2b9c89cfcef422f92ea1206f', 15901864032, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '42', 'w13', 'weight'): (2304, 'a4bc1aebf7fad9c396496fc3e8f2a89224fba4701936b98be93fa25c6598af40', 6945073248, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '42', 'w13', 'scale'): (72, '030f76789a12dba53a6f34320f25a782c4d8609ad1dcaa5db598ef1340fb65fd', 15902029920, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '43', 'w13', 'weight'): (2304, '40cfb329a99b4cd97d979552ad5d5400cacc50f7d574fb79548fd815e472dd46', 6950381664, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '43', 'w13', 'scale'): (72, 'a66ca7d4a9757ee523008134db2ae391e46923faa7d958efecc33656912c8cfd', 15902195808, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '44', 'w13', 'weight'): (2304, 'd076c18c70c96cbbd89e7469e030455415cfbdd9fd923b792037804bd13a3296', 6955690080, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '44', 'w13', 'scale'): (72, '2a38eaa45152a54cfec8b229ea89af9d4dc41808196c44d318b0331d61c7acb0', 15902361696, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '45', 'w13', 'weight'): (2304, 'c9ac86ab92e9b47d1f40e0afae13a6240ea04cf918f9daa7a3894343e0edb61b', 6960998496, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '45', 'w13', 'scale'): (72, 'b6ca0954b196f4ab5f3597c943c950730c5a68c2a33dbf2b5a9aa09c4db302ef', 15902527584, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '46', 'w13', 'weight'): (2304, '0647733a12f0087eb70e67bf9974d78b6958451888f1e42e22e475d51e892503', 6966306912, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '46', 'w13', 'scale'): (72, '4f27ae5ba88dac8ef733ac35b5e48fccaa3acbbcf10b289ed2c8d9a7be470e61', 15902693472, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '47', 'w13', 'weight'): (2304, '37f7cbf98dde7c03c43629819c7132a22346415659ae5b7a0f47c4d0ddbe9ed6', 6971615328, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '47', 'w13', 'scale'): (72, '4a09c1ecdde9b2e6da39c69f60b455ea63f3fe8e72c39f7529431ff824a2aca4', 15902859360, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '48', 'w13', 'weight'): (2304, 'f0cc60b398aea9cbb4e885ac0b59510f12af776e4a6ecfa62b53d6a800ed55d1', 6976923744, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '48', 'w13', 'scale'): (72, '558ab9a577e78c69ef6e46c0834dc09a7330f37c565ca586a2c728eed8897d2f', 15903025248, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '49', 'w13', 'weight'): (2304, 'e345b478c5de1ca469bf9958201adb3eb0ad09d19e2f2284afaf8211bbb65de1', 6982232160, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '49', 'w13', 'scale'): (72, '8db55613826976f90d16e0121159edc9e0eba712ae20e42e348f3a22f7986a81', 15903191136, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '50', 'w13', 'weight'): (2304, 'a1708d827f85ee50bf83e7ac3d4662160186bf307f144b5c98fa8ab48162e31b', 6987540576, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '50', 'w13', 'scale'): (72, '9d23261018b165d5e5b6e9fce1cef824e70a2765c8d70c6727e8e59105232e8e', 15903357024, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '51', 'w13', 'weight'): (2304, '4a3988b93888399919126675dfa6db3f5a8343bc26148eeb0e00d133df18d89d', 6992848992, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '51', 'w13', 'scale'): (72, 'dbc230da3fc4b036d59a52e250883f52358b980d93739285612715b8c52930d7', 15903522912, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '52', 'w13', 'weight'): (2304, '60d570f06b5b9c5ff5c0d3f0e58ba2a16344409d9bb81688c57d2ce32a46482b', 6998157408, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '52', 'w13', 'scale'): (72, 'a1c11f695657129e94417cc138b9abcd48ba04d02ad724e06a15526005585780', 15903688800, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '53', 'w13', 'weight'): (2304, 'a8299a4f989f8b807204acacf38af1f9c2c8b13d66af121ec24ac361c790168f', 7003465824, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '53', 'w13', 'scale'): (72, '5232f9cbfb00fb928c249cd6d520adab4de9086ee3dc77f2c3a9eccec8a1c8b4', 15903854688, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '54', 'w13', 'weight'): (2304, 'ae8026535f2ff05720efc60d0204de33f10735de29c4bd4eff6b49e1e66ce76f', 7008774240, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '54', 'w13', 'scale'): (72, '4bbd9c246bcdd0861d768ad13c05c504429b0358870562c6ed3fa33bdefe31e8', 15904020576, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '55', 'w13', 'weight'): (2304, 'd41e301ae992a7d6a64acdf0490109cab49122b1e33d3635866ec0caead5b751', 7014082656, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '55', 'w13', 'scale'): (72, 'bd6b640247dc9ecbcc3eaf3211fbfce52ee3fef15a9a2ca823195106e87113d1', 15904186464, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '56', 'w13', 'weight'): (2304, '94ed4205238a11ac1cf319bcdb3663efd6147fd8b1c8aa98fbe9ae484133cbbd', 7019391072, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '56', 'w13', 'scale'): (72, '121a7a15843f43c7e0ccac626be8998518099182d42f0da64244ed5977d7029d', 15904352352, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '57', 'w13', 'weight'): (2304, 'dbf103a5fe7afb019f6ef4dcb391b3011f2a702b2d9863e48e2f7a8e8f97b61d', 7024699488, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '57', 'w13', 'scale'): (72, 'c92685b5d406d2e765538354d5c6cfd640e267776e3762207f6c23d478bf25c4', 15904518240, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '58', 'w13', 'weight'): (2304, '37d09bb2c74e7a35d1d3498bca9f8cfaee89f775be2b8d9f3a1b83712b0867fd', 7030007904, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '58', 'w13', 'scale'): (72, '33e1eee7f5cdea4ae52e689deb60d3025a4a110ab76a3981fa655937572b9ea0', 15904684128, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '59', 'w13', 'weight'): (2304, '105dad24fda618d0deddf19731b8915a032f387f2bf38de2f450abe6d1cda73d', 7035316320, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '59', 'w13', 'scale'): (72, '2f0e7c17528b0d894fc769ad3cad5fbfe7c90d2cf9bc63b632216bff59b6a1e3', 15904850016, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '60', 'w13', 'weight'): (2304, 'cce9a8dd6c7e6f41eafd6c97a990213e1f2f7f444e369c886efdf3988ef88be4', 7040624736, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '60', 'w13', 'scale'): (72, 'b0a7d37c059e14e74dc1a7b53fc55922fcebb59236aa54a582f1ee2c81f2bd13', 15905015904, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '61', 'w13', 'weight'): (2304, '16115bac96f5c1e9380a3d5e2e9a19fa05bed3f9b16d510d58da81e566a21617', 7045933152, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '61', 'w13', 'scale'): (72, '0cff2f3d1924e8e49454b73d65d76aaf0405f68a2666f11c7722a097c86039ed', 15905181792, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '62', 'w13', 'weight'): (2304, '0aade6b91f1eed5e732dff604e1b2dcb2642cef03b0118ac05456efd4a6be5da', 7051241568, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '62', 'w13', 'scale'): (72, '68367868d145ca73c1911458d140d4109f521e826a8e60e7cab0f127f535bed9', 15905347680, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '63', 'w13', 'weight'): (2304, '1801b53ba99e92f48ae1407a7ce10fb5f78a12b4f4a3852e7657d3b90c4e002c', 7056549984, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '63', 'w13', 'scale'): (72, 'e6f2f882163afffdf9a19808099f4dee642663702b49b038571847890a1d73af', 15905513568, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '64', 'w13', 'weight'): (2304, '5801d1f7f323257f2377209b89ab4f7562c377b1ae6b30b0da0c50e2ee0b542b', 7061858400, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '64', 'w13', 'scale'): (72, 'f199c313bf9f694f7c41d6f82640c4ac2a248e0e573e71cfd15fdbaa105c57c0', 15905679456, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '65', 'w13', 'weight'): (2304, '75db373a19c397d121c5622b2d2fbe9c9ac745f9bd3c1a92d6d9f1755605e2b8', 7067166816, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '65', 'w13', 'scale'): (72, 'a8bb0f8804375562583a5041ff4e0e9d022aebb92b6abbd731c4fd1b2b8bcd1f', 15905845344, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '66', 'w13', 'weight'): (2304, 'cc61a49522be8c40dbac59b8b3843005ee8f3e4eb62c108146286b696d619565', 7072475232, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '66', 'w13', 'scale'): (72, '6763ccf722855651e75d280a0ee12383b1ad18f24c587bc982903d491c6ae37e', 15906011232, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '67', 'w13', 'weight'): (2304, '253157d3c9134ec1ecf51fd99c7b02959bb5f01f15412a4868511858ce4fa552', 7077783648, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '67', 'w13', 'scale'): (72, 'cfa71d6d0809755c94192d213249a9c9d38c310d20b1bf7258035764f3682cc8', 15906177120, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '68', 'w13', 'weight'): (2304, '1d9c298b762452ed1e575f7a20387388f0290bd2a375acfc65a7b9a640d7a14b', 7083092064, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '68', 'w13', 'scale'): (72, '23f1c8987d8cef5cd873854585213de42951cdc9da5aebc7d4774456a398d654', 15906343008, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '69', 'w13', 'weight'): (2304, '25b07ed407a48e65af8974b7e8fbff30c96331669f0a7d6a222035f8ff1b8186', 7088400480, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '69', 'w13', 'scale'): (72, 'ab5f34eb343e23d9dd69566c21a6295c134dd347116ccc9218c7ad89cbbf2f60', 15906508896, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '70', 'w13', 'weight'): (2304, '7e61dab04eeabd36a29ffe6c9960d17858546f52a1a252444505234f63d20206', 7093708896, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '70', 'w13', 'scale'): (72, 'ebac11fcab806cc4f1843e0c09d5969b088f549bbcc6f075ddd94ca1c8623f25', 15906674784, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '71', 'w13', 'weight'): (2304, '90f5ff4071cf4a085126e10e0a8830b5a935ab548d4e7457ecb2cb974cdea7b4', 7099017312, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '71', 'w13', 'scale'): (72, 'bc2f305c7ac8487eb3d614c11de1ecefea19bd22e126af8b1e6f3f25426be117', 15906840672, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '72', 'w13', 'weight'): (2304, 'b373403ef0d9aacc4ed5fb12d0069902e7e4294c4eb85ad1d590ba523f42698a', 7104325728, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '72', 'w13', 'scale'): (72, 'd188927512c93ca777f46baf0dabcfe3c34c819436f022da0fd04cdddd7ecd07', 15907006560, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '73', 'w13', 'weight'): (2304, '4909f16abb6dcb71b1bd768aabe3b20a4019bed00135bf7a2299cfe9b90f0f12', 7109634144, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '73', 'w13', 'scale'): (72, 'cdce3d8fb4b7e075bb67dc5b696aedc88d6cb18c4d3219ec2bb6cafcc8363793', 15907172448, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '74', 'w13', 'weight'): (2304, 'fa908a3f8e3c379d3342995d673e4b62f71ae21672f32ae204235a06e94f9536', 7114942560, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '74', 'w13', 'scale'): (72, 'dc23799949b69166e879caf485b4b551216264e02096e982ec87343ce3b952d6', 15907338336, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '75', 'w13', 'weight'): (2304, '40d4efd9837b690ad25b5fea078c98994f63ebba8929bf4aa7f8fd852d0708a7', 7120250976, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '75', 'w13', 'scale'): (72, '98423f3eb1015fc90b37e9c514a87ccbe98412d2fc8663c262c36d96b62395ad', 15907504224, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '76', 'w13', 'weight'): (2304, '870c9e42a9b868b9fd2ee5e66fe432718e4371e2523ccb62f9bd3395bcda949c', 7125559392, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '76', 'w13', 'scale'): (72, '08d4447d0b6e14a8b4e35516061336294918d0d2dac97872abeb269feecc0782', 15907670112, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '77', 'w13', 'weight'): (2304, 'e7a1b184682b4e5ec243d88549ccde01f2ac6b2b5f95d92100fe6f1f8d96a4af', 7130867808, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '77', 'w13', 'scale'): (72, 'a2b1c74322be0719e96947dd17e930d28573d0afeae46f685624cb5c523700e9', 15907836000, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '78', 'w13', 'weight'): (2304, '35382a320b2f60cad34316bfd70d94435ccffb5eebcf7dd10c5e10a8125f9b05', 7136176224, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '78', 'w13', 'scale'): (72, '6ae987f51be798ffc18fc90d560f51b33409c9afec140e3993d34351ba59be15', 15908001888, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '79', 'w13', 'weight'): (2304, 'd1dea4b3d0910c9b1430a7398fc50b362e792f6454ea231d3bc3cc69b5c70c96', 7141484640, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '79', 'w13', 'scale'): (72, '9aaba89b6ec3be3ce089fb8287488e4eada536740c41d48ec72cd63a5bc3ace6', 15908167776, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '80', 'w13', 'weight'): (2304, 'db3bf6f0f6d05e84ab95fefda9b544e9e74fb7eab36554d061936a79150600c7', 7146793056, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '80', 'w13', 'scale'): (72, '59824403e0309a7a43795705f39e729cb019682a57bc87258e293c1406dfd8f3', 15908333664, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '81', 'w13', 'weight'): (2304, 'cd01f1555c198678c457f9007942391cd28f58946ef4d84c29f1a11d86a11799', 7152101472, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '81', 'w13', 'scale'): (72, '08c60e774f628b7e7f6a0dcd275c91107fd4da3396e84febcd6167b239768769', 15908499552, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '82', 'w13', 'weight'): (2304, 'a696219256430c4cbb72cee677be045579af39cafbec7b8ffc12142859524ca0', 7157409888, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '82', 'w13', 'scale'): (72, 'b2c8efbfc8cad0662d7644d971ba45ab707840ac3d429019d0dce479b7796131', 15908665440, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '83', 'w13', 'weight'): (2304, '558aa0eb53d335f054ab1a93252394ff3c709ff58ee8cf5e5056282d3cd7f172', 7162718304, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '83', 'w13', 'scale'): (72, 'd6df64c280cfcfb947612d3c06bbf3e70d650f91e21fa19c6c82019ca6b95b58', 15908831328, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '84', 'w13', 'weight'): (2304, 'b597e6ef3c9b5814c17b94251a98a3e4085dd8e2edb4df0cde105c554798dcb3', 7168026720, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '84', 'w13', 'scale'): (72, '68c226d8598302eec33f50e81d1ed5a356cdcfbdd60e96f96384dc4a00d900e7', 15908997216, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '85', 'w13', 'weight'): (2304, '4ead821e0c91fa741069d3f8891e32d90617afa160168dbdbf8648c4aae825dd', 7173335136, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '85', 'w13', 'scale'): (72, '98827574971b7f8c67c0b6c62172fea19dd28c706b91a255ba6bad885e9aa7e3', 15909163104, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '86', 'w13', 'weight'): (2304, 'adb08500ce9085c0ddb8eb94c590ff067bf2478ea708d51441dee16dd5dcaf99', 7178643552, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '86', 'w13', 'scale'): (72, 'f082b239b891a9f00214975caf49805eef4d1fc520d44cd2bebe23ec26c861fe', 15909328992, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '87', 'w13', 'weight'): (2304, '5601ddb754e00ba7142e27de931b538e1a191e01a8e228b71f8770572c18d432', 7183951968, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '87', 'w13', 'scale'): (72, 'a02d8a8de755283b650e7006e7f0fa3f6cdb050eaebf9558e29e1041eaa2c27e', 15909494880, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '88', 'w13', 'weight'): (2304, '89cc8556d469c268938e58c1c65e1d666b868ebaa3783f6ae5135621db2860cb', 7189260384, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '88', 'w13', 'scale'): (72, '032598ca4e833b47518b3a232a823b8c170d8b8ac361ae9937d86eca5248a71c', 15909660768, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '89', 'w13', 'weight'): (2304, '39d24a2b80ee5fe557033d7e592ace805241929f77d0368d43ef8f7d8f27f1a4', 7194568800, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '89', 'w13', 'scale'): (72, '38d90ac21387fa8e01b872c2ce67479085b5273e55a8b53ac375ff393d0f8d4c', 15909826656, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '90', 'w13', 'weight'): (2304, 'a5fb8eb4938fc16fa2842373017f83bb9a1b4f060629f89ec622b5585a7cc823', 7199877216, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '90', 'w13', 'scale'): (72, '8d0113615542995c2d6ddc079ba7492f84451ffd111ad55ff29c58e911876d47', 15909992544, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '91', 'w13', 'weight'): (2304, '834fa4bc69382bcc801b1b6a679e9454bbddf5fb04247545bce120b7800db455', 7205185632, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '91', 'w13', 'scale'): (72, '5c6eeee754b8db0271315d49193db232e54ad5a47d9473686c83e53ff6147308', 15910158432, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '92', 'w13', 'weight'): (2304, 'b1a004226f7e47531f237ef4ce3a3ab92a41d95fd4688f88aedea51d1bb386fc', 7210494048, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '92', 'w13', 'scale'): (72, '4d949a571443be5423e73447f095cc18c3bde5a7a7e18d413b795e2b98069b23', 15910324320, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '93', 'w13', 'weight'): (2304, '6a737dae5474ae536187991c3cc79dc659c6b6ac6146755e7b11da96b3ca770e', 7215802464, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '93', 'w13', 'scale'): (72, 'd6a1efefc13cadb2665c78fc050d85fef341a1c4c5830b88a013bd7255929e53', 15910490208, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '94', 'w13', 'weight'): (2304, 'a08036880932ba58df15f212b71166ce473801c360098bcff6794e9bc6d4960a', 7221110880, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '94', 'w13', 'scale'): (72, '607c0a41a0f48b2642a466efabb02ba67d66f056560bd1270a2cb07fc499fdea', 15910656096, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '95', 'w13', 'weight'): (2304, '75db10e60d0ff7c1b9a7cebf39cab9195c61268f1f86f2e52c159e8a45b59b16', 7226419296, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '95', 'w13', 'scale'): (72, '7ca98bd0a97cf3220eda9e135548cd258f3596057b276582af4b56a4d033a90a', 15910821984, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '96', 'w13', 'weight'): (2304, '13055462f491231d0e24cc0a96932b16c05b5f711e8c9c07bfde86c4e7d58387', 7231727712, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '96', 'w13', 'scale'): (72, '84b553920e78762205d9d80530698f7566ef0043857f1253fef54844e92ce21a', 15910987872, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '97', 'w13', 'weight'): (2304, '410afb7f55c0f9c4c625477125e3278507cd274eedf64330bbecd11ba711d3eb', 7237036128, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '97', 'w13', 'scale'): (72, 'c35026bc8eb521c5705b5db19f4896abfcd8af6eee3d24d83da7fba82d4de108', 15911153760, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '98', 'w13', 'weight'): (2304, '68661143aa77daea44296339e076aa3a995f9905c8849377b5f498b7269ab86f', 7242344544, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '98', 'w13', 'scale'): (72, 'c9528f0f0e152006e18c0e65901abed159489d79d22fc2b1da0f7b5d0375f8f4', 15911319648, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '99', 'w13', 'weight'): (2304, '5dd59996b5362c1187331b81ca16d4e8f0081c4d77840a97bfa61e0bcfc9e521', 7247652960, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '99', 'w13', 'scale'): (72, '6fbf32e70442d5275ec1ff4feaf3576a51aef70f072a9fdcddc2d41e16e85451', 15911485536, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '100', 'w13', 'weight'): (2304, 'af2030dd1017ff63271b45827ed765e70238f07851cceaefd4748a0024a434d7', 7252961376, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '100', 'w13', 'scale'): (72, '2b889c3bc1187d87a0fb0a10e4aca966aed8bbff272dd2616e6c3bad6cb208e2', 15911651424, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '101', 'w13', 'weight'): (2304, 'ca30d7fd87aa953c83bb7272fc2874fdeb4db67efe3367f1b0033cf948ebf49c', 7258269792, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '101', 'w13', 'scale'): (72, '2c95bf1a131241c76ad237e1e47762fef82435865bf248718f0c750ae7cad236', 15911817312, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '102', 'w13', 'weight'): (2304, '1128a196aea635352826e340c0f92fba08a4d313554e1e448085823a8c0dff2e', 7263578208, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '102', 'w13', 'scale'): (72, 'ab73107a87769cc21c0edf5ae11daf52d734df92cbd3f99a9c2931e82032f77d', 15911983200, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '103', 'w13', 'weight'): (2304, '1258175767db929530a2d2f7bfbf3422a268fa94aa8d68fec182d59898706e39', 7268886624, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '103', 'w13', 'scale'): (72, '51d7e7cc32002d88b954bc7df1684f4df12c00b8067e49c433219f0a5e933fb1', 15912149088, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '104', 'w13', 'weight'): (2304, '7ad510ca336376c6a74e9488d3f9efa4fd38b7b504a099cded4f13375a7361bd', 7274195040, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '104', 'w13', 'scale'): (72, '9a47530039984c7b2c458bf741c5696927fec047a869e200f6e82fa9a718dee2', 15912314976, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '105', 'w13', 'weight'): (2304, '823945345459f24131339ee88f206368fbcb68d867067cc25924e6191e8e825c', 7279503456, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '105', 'w13', 'scale'): (72, '32403fd842cddda95127e6fcbc84730dca4bacf30e14ea76e2145bc82b569cae', 15912480864, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '106', 'w13', 'weight'): (2304, '97b4b0bd9d4fb19980b42aef4673ae4379374ad63fee0ae20b9cbd439cb9e166', 7284811872, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '106', 'w13', 'scale'): (72, '163c03c93fe6448274f940fe5a82f3199ac812448b026bc512940a760ca32b9b', 15912646752, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '107', 'w13', 'weight'): (2304, 'd05ae36ad4958ad6b8f5d46a3bff9a6cf2d08fc993d25bb5ff501f8339fdf8dd', 7290120288, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '107', 'w13', 'scale'): (72, '15436df28540a0582590e8ae8ffda9b360b8defd450f81a7747744fe418978b0', 15912812640, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '108', 'w13', 'weight'): (2304, '2206a3260012a0a4329062c464d6d509dc3be5823c08a302a8aa97bdb21e5212', 7295428704, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '108', 'w13', 'scale'): (72, 'f0ddcfafb7d301dee6b9eb0bd3a748329f4423c44879db084ad6c57d738c4beb', 15912978528, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '109', 'w13', 'weight'): (2304, 'cc92fbb27d2f63f6b45583263db467bb101efc6df084fc85a594bba5a1d44712', 7300737120, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '109', 'w13', 'scale'): (72, '8e65cb96fa731fed7fad28bfb608d72a706f3ef72437171125c7a12ff3fb6dd7', 15913144416, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '110', 'w13', 'weight'): (2304, 'd6519e16c71350f305373b7e88ac03f0be2a1ae6a2f61f7cdf1f70cd3c85c8b1', 7306045536, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '110', 'w13', 'scale'): (72, '08d4c33d2dba4f589b46da57c1b1069de657b7d1f8002577f682c4c7b2ddfd9c', 15913310304, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '111', 'w13', 'weight'): (2304, 'facb5d9b72f63c9de413bec96e90d316cb4d5d436dd7223dfd3a67f3c3d5387f', 7311353952, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '111', 'w13', 'scale'): (72, '74e8192d1763423235de887f13acfad467aec6907493d598094d3251adeb51d3', 15913476192, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '112', 'w13', 'weight'): (2304, '69f2b0c0f218e24ac1d59f6fdabacada6b36c9df3d3cb264e6ae4da7022a8077', 7316662368, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '112', 'w13', 'scale'): (72, 'c6b20b5163cf2610a5e8cb1eae57c169f5a2364193104e6c6df5984091805617', 15913642080, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '113', 'w13', 'weight'): (2304, 'af834843774675525d9bc8e5494a92589f6981c362e1fabddb63fc0b5360133c', 7321970784, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '113', 'w13', 'scale'): (72, '2639e49c041c042cf9395a8b340d1c148764c8d2edd5a9021dfee3a4920afb4f', 15913807968, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '114', 'w13', 'weight'): (2304, 'd7b25d689a2b153c48b5281a5f17a4a953dd44c2c60333b60443eb7fdfc3d2ef', 7327279200, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '114', 'w13', 'scale'): (72, '70a1685f212bd5ffa5073f372375f72389fb9b453636de643c04e79595296565', 15913973856, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '115', 'w13', 'weight'): (2304, 'eb7e91233bae829f8f3a366ab479e364336f6f70a9c103549382ac57e163a718', 7332587616, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '115', 'w13', 'scale'): (72, '2b2a6094b971fe04c241f3b58555684bdc8c071eb7e50e83726a2778aa34d6bd', 15914139744, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '116', 'w13', 'weight'): (2304, 'a23908eac172a564d6b79da8141b02d4d803052d27cff70d6d780edb5dc2684b', 7337896032, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '116', 'w13', 'scale'): (72, 'e490cf4afe12503ccdae176d308fe5bc395da5d07e0e37c83b57720c6990b3e7', 15914305632, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '117', 'w13', 'weight'): (2304, 'b6551bec2f2c7e9037ed79e218190bafdfb00575ff25a175b2ef0dca81f9f016', 7343204448, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '117', 'w13', 'scale'): (72, '6048529ab87129d92c9763c6ed9ec9a84e800f1a5b22e8e7e4092c266703a61f', 15914471520, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '118', 'w13', 'weight'): (2304, '1ff2913be4054c90cd9d28c42677726a1b9e63d33153e7b6b4cc90a9d0f49dd4', 7348512864, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '118', 'w13', 'scale'): (72, '990140d2120549f8df124375e6dea0ef5a3460e40bb261962d2b41a3ea39b65c', 15914637408, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '119', 'w13', 'weight'): (2304, '7e8206c43efe982ba320edbfcb6673f82e3fe09b578ff290143022e222b3c71e', 7353821280, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '119', 'w13', 'scale'): (72, 'f7d2f3d0e6f843760facac39b55ccd22f0ecbbdb9016a42e7f6c88c617b147b4', 15914803296, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '120', 'w13', 'weight'): (2304, 'ee13e98ac94264b75f2de1226ca2beb2fca54dcb57d1e7285923b027c4d3826f', 7359129696, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '120', 'w13', 'scale'): (72, 'e7d3bfc6f6eaaf87c6f7b919abc045b850209fb36526d22f592457d03e4c67de', 15914969184, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '121', 'w13', 'weight'): (2304, 'bca83b4ae22838d1598ffd7ad3fc8a77b223988a6cd08dc3bf45eda416fd07a9', 7364438112, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '121', 'w13', 'scale'): (72, '59eae509fda106ad178568eab5781ab1e1677a67b0d97a860a0767b4d5cef397', 15915135072, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '122', 'w13', 'weight'): (2304, '2c6ae9102a249b57096e4ae13f03cc64e7184d272109020b817692cc1203644a', 7369746528, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '122', 'w13', 'scale'): (72, 'ee2b550f45efcd5e412a63943bd72e3a46885a93bddc7e3d6e0089e91136b69d', 15915300960, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '123', 'w13', 'weight'): (2304, 'e81b36913916f2017459041d74c937131a1c515ec8342bc8ab5fa5b63af7355d', 7375054944, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '123', 'w13', 'scale'): (72, '620364cf333754e474739225544dd687be6f2a5f44167a605228635ee1b6d586', 15915466848, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '124', 'w13', 'weight'): (2304, '9db06de1454b9cebc5e475901b3ac3015b2f2b09a689d07869f152f3ee6ed0f9', 7380363360, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '124', 'w13', 'scale'): (72, 'a5bdb494c085626b96d8e9e80e16af9b54e9b4f990a8f97d1886299a1c2aea47', 15915632736, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '125', 'w13', 'weight'): (2304, '7e49caa4e76eda7baf4e5775567ba9b9b4cb180219e5981122d2c48b5964baef', 7385671776, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '125', 'w13', 'scale'): (72, 'd3d4fb513f301fdc0fcaf4113aadd4bcdb3b1493a9c9e2b848279cdd86079cb4', 15915798624, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '126', 'w13', 'weight'): (2304, '636682bf532b3664bad0f83f8c8de5a6aa24e3ecf5a85860b89f8c17c4313c9c', 7390980192, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '126', 'w13', 'scale'): (72, '7d645817a7d677ab3643ce11e5cfead9c8e7db51ec280eb0d9ff5d8101fa49c3', 15915964512, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '127', 'w13', 'weight'): (2304, '7ea2f69721412bb9d57438fbe5b2f81fa338728ed0f78515338ef659052ec2d5', 7396288608, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('22', '127', 'w13', 'scale'): (72, 'b7fc12790ea92ac598b99a2e77d8b6511869a0f996bfd2c1603fbf6207a64abe', 15916130400, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('22', '0', 'w2', 'weight'): (1152, '1c7599c5755599eae994a5057fc901952ded3226853aeaee06c10588e0229bb7', 7401597024, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '0', 'w2', 'scale'): (36, '1b3b1bb8da1879001b78a3fa20414b9dd2f7ec8502fae29d0273959d5ab3b8a8', 15916296288, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '1', 'w2', 'weight'): (1152, '1ab911f353e16587e3706a4f6a3ae1677ca51b74a23766a2a623e0314bffb092', 7404251232, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '1', 'w2', 'scale'): (36, '014d0fd8dcdbe93badb01063015e39d48b55ef8a21fd56e261356619b888fb1f', 15916379232, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '2', 'w2', 'weight'): (1152, '5e4cf08a8cfc8b4586ca69fc8f1d19a798dbe15fa73d08858602c241d81319d4', 7406905440, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '2', 'w2', 'scale'): (36, 'aa8732b42e342c520722a4c12ba3cc51d28d8b01b689b55d360cb62adbd6ef1e', 15916462176, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '3', 'w2', 'weight'): (1152, 'b83164fd54a65f51de84f5fe643b5f00fd1c27fd9debc58f7bceebd76c5f3148', 7409559648, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '3', 'w2', 'scale'): (36, '9f0a7be90769ddabf025f61cccead7d830cb020821f395823ad2e30a10ba7810', 15916545120, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '4', 'w2', 'weight'): (1152, '5981319857f1958a29b23c119859a417d9b20117384f9b4b9e83d4f242f80dcf', 7412213856, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '4', 'w2', 'scale'): (36, '90df899618dc869c3f6e002ae9b1818a6ffde3a4360b6445f88c88be16ca2e7d', 15916628064, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '5', 'w2', 'weight'): (1152, '1de235ce7fe42e37482b2690d51e7bc22fa26dc057c2707e2cac796952b76a27', 7414868064, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '5', 'w2', 'scale'): (36, '153d76ddfed44ec29e9905729c08c91ce7184a9c3bb23c144d3bfb1b0bacf62c', 15916711008, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '6', 'w2', 'weight'): (1152, '5971eed37689dd9be9a3e4c458c06f629cbcbe3568d703ebf909641bf4825fe9', 7417522272, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '6', 'w2', 'scale'): (36, '2998677cc0ba2d6f1d1b37388726e088f41a6a442156c503ac4cdf9be2d894b8', 15916793952, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '7', 'w2', 'weight'): (1152, '97f74c243cc66b338317e99ba3679205efa5df10e05511befc0b58af88ce2f33', 7420176480, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '7', 'w2', 'scale'): (36, 'b31bd2b960b9e4c64ba6c6a751311172731fe2017544a80cefd0f53f48b58853', 15916876896, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '8', 'w2', 'weight'): (1152, 'be67b5245aa278a1df26ffc4b70add938c5a744cbfd6410b974c849e71e1f700', 7422830688, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '8', 'w2', 'scale'): (36, '938cbbfb8be6e3118992412820008966a502047126b4b204f5cc900f95868100', 15916959840, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '9', 'w2', 'weight'): (1152, '58a5c9699ed403086249d6c4b9b30a81f0fb094db075a8123b43099c973a03f0', 7425484896, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '9', 'w2', 'scale'): (36, '8d098519348d38aa419c4cad43a41196e5f3d38a741e61529671c61bd39853fb', 15917042784, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '10', 'w2', 'weight'): (1152, '5da7efe85fc6110e52ef560da2420eb966e84379fe916dc6d7c03f9aaeb2a926', 7428139104, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '10', 'w2', 'scale'): (36, '0e68cc6b4aac26490082935dcee53e6d3bc830af2cb8fe812e2f52af642e51a1', 15917125728, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '11', 'w2', 'weight'): (1152, 'b35f3089f494e142e0c6a99ee3553d17d4894bab3be4b4886a9642a93e5108c3', 7430793312, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '11', 'w2', 'scale'): (36, '0369d35fdc2f19c89d776566abcd908034320033b278d2a37c23c2c137495d11', 15917208672, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '12', 'w2', 'weight'): (1152, '69f629334c99b50ac0096b3ddb960fb2638f238d5ef93f1a2e69feb8edab5a36', 7433447520, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '12', 'w2', 'scale'): (36, '26f615662cf3c51e76dd931aae411cf203dfde54659f64804915a50b85d26653', 15917291616, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '13', 'w2', 'weight'): (1152, 'b3dbd8980e7d1316b6948a846027e0924cedc10578acfc6a2026651d23448094', 7436101728, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '13', 'w2', 'scale'): (36, 'cbfa4ab18cb0968b8b6a33335811d7a2e34e55b9030d4591e97a7949bfcfb22b', 15917374560, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '14', 'w2', 'weight'): (1152, 'b7aeb2b38d3c006972a8b44f573761d36b305e207fa23030006e04485b3c9a89', 7438755936, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '14', 'w2', 'scale'): (36, '26040dc9386c2670ad5348d34030743257e65339eb442dfc3a18cd97e7098994', 15917457504, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '15', 'w2', 'weight'): (1152, '2ce7e38165b969868cfe6987ac64e41e2a8e334c325dd9f041cdcd24f9f6d67a', 7441410144, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '15', 'w2', 'scale'): (36, '88c22a52720a3bb4dd0a3fcf67f97efec779116eb4887e21b729929d27f23ee5', 15917540448, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '16', 'w2', 'weight'): (1152, '2c14f0beff4020427143aa99ec83dc07ffd93805a3c9d3b592072392b88395ee', 7444064352, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '16', 'w2', 'scale'): (36, '96586e28c6ccc9d6a619a5696a0500465abf8c1d1265c60757780a8ea6ce4359', 15917623392, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '17', 'w2', 'weight'): (1152, 'bd11107631eb75c7ea8a3117f28b9d82e1682085ad9ad666343b45f1b2fdfff4', 7446718560, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '17', 'w2', 'scale'): (36, 'fed5b8fcd2246b9143a7a0f4cea04a95d7526f85a08dde547944914ba2c6594f', 15917706336, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '18', 'w2', 'weight'): (1152, '8b1b416a0bdcc65c2f609020816906cc90025e2ee54c49449aeb4110b32c3145', 7449372768, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '18', 'w2', 'scale'): (36, '84adcdfe115ff893c57d9d43a58e3e244680a200304ddd0f770f8cf05ac4ba2c', 15917789280, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '19', 'w2', 'weight'): (1152, '61e0fbf6a348cbc3676a237add13a85ecf89408fcec5fdee769387f33b1c6a89', 7452026976, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '19', 'w2', 'scale'): (36, 'b5ec9cba0a095587e69755c51eaec7566f4282698dfbb35ea1443ee1d95b1f1e', 15917872224, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '20', 'w2', 'weight'): (1152, 'e8fb0cb0b1e51d748d41f8d9110af901c40fac767d5e7ac0f5d0ec9e1107c9c1', 7454681184, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '20', 'w2', 'scale'): (36, 'd5079844a66cf9b25254274a432bef0dd2f52325271462f66c71870355ddde4a', 15917955168, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '21', 'w2', 'weight'): (1152, '574e254ed48fdf8c15bcbe5c878db62988a287c2ec044f71ea1252e81274aa44', 7457335392, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '21', 'w2', 'scale'): (36, '0288ef27c1caa1331a2c39af028fee321329e68e9c3f196c1877616a0cb0bbe8', 15918038112, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '22', 'w2', 'weight'): (1152, 'b6e9fdc701f3a0b7417016069955436d438202a6d7659d7b277970a762ee0149', 7459989600, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '22', 'w2', 'scale'): (36, '8c6b9ff0796ec98613b1df5a17e33937692bb7d89316a33448c18c85e51c6998', 15918121056, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '23', 'w2', 'weight'): (1152, '05c000b4a605fd66d19c1f87ae40c78da8d94e5754a2eebcbd3f877b00e46820', 7462643808, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '23', 'w2', 'scale'): (36, 'd8631782cc93ba4306d3ddc9531a6265913523ddefea7ec81fb96e7d19787a9e', 15918204000, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '24', 'w2', 'weight'): (1152, '7e43905527d003da730cb7b9308b99e32dd946334e01f307c8adad79611ff647', 7465298016, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '24', 'w2', 'scale'): (36, '991193cf9ba636f77f8aa8f1a414575826e7910cae48fd9e475964de272b3db3', 15918286944, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '25', 'w2', 'weight'): (1152, 'ccff25a52e7b3bc298446b83a662bf74e105213b3e1d56803d9c43a9bbd4939f', 7467952224, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '25', 'w2', 'scale'): (36, '79fbdc7ada6fb756071e192a3da200397528cda3fa1c21d9f0dd71d3f99f14c9', 15918369888, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '26', 'w2', 'weight'): (1152, '0aae3f7bac6156f9cfdcc79813c066b981656bea42f15e982ab50a088bed3a78', 7470606432, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '26', 'w2', 'scale'): (36, 'e4c156d7b5041cfadc53879440e63965c5c3669ef4e2173cf626c63b16c2ad22', 15918452832, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '27', 'w2', 'weight'): (1152, 'a322a3229db9504222229c52c9fe3d83e3d7b88147600b279019ec3014948a37', 7473260640, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '27', 'w2', 'scale'): (36, 'f4c7b66f15ef0ff0fbfde221a81ccbf015a500eec9cbe3df7634a8f82b4a9357', 15918535776, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '28', 'w2', 'weight'): (1152, '271c40dcbc89b40ad01811e13f50329d37e157017dcfd237161931b49e5a253a', 7475914848, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '28', 'w2', 'scale'): (36, 'f42e226a3bb3917974063453f5b804bde1aef50264e519b00028dfccfcc137de', 15918618720, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '29', 'w2', 'weight'): (1152, 'c16f1e35944edc38e58102f3f502eda9f4d1e937497b8b642489e2743951b715', 7478569056, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '29', 'w2', 'scale'): (36, '39b9110714c583ffb0eeee2668dc6638c56ca905583f19d24f2b3a59bc255188', 15918701664, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '30', 'w2', 'weight'): (1152, '947b676d48f29a4a0e54588e31fc57811f363de3c92481e8faf2f411b7c7fc1d', 7481223264, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '30', 'w2', 'scale'): (36, 'f416fc05d15a0010f625ca271ddd6c1e54d0b54dd7416bba71c86441f2737766', 15918784608, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '31', 'w2', 'weight'): (1152, '27d4017b143dba433ae5b50f5f146696ff637b7dbdfc874c4e4db98691a344c4', 7483877472, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '31', 'w2', 'scale'): (36, 'ca3105418dc8ded8bddb4b3ce6f3fe046f795cbf887da4f3978003f2a94e05dd', 15918867552, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '32', 'w2', 'weight'): (1152, '3ed7063ff21b46fac5a3e7eb45a7e244bda872eac51bed1309267f4ac7ef2478', 7486531680, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '32', 'w2', 'scale'): (36, '09476cf8bee8b58f9b23e3561c63b94938092623899911ae84439f66a93ad913', 15918950496, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '33', 'w2', 'weight'): (1152, '8aa4ff1aca9355b69273cd269233886898c10b9dbd8932a14c91d8efdcd4688e', 7489185888, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '33', 'w2', 'scale'): (36, '77950d07ead3dae3c16f9b13446697c0f74e46be8b24f3fff75fc35b8f21923a', 15919033440, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '34', 'w2', 'weight'): (1152, '3da46e6263d22a8dd38db3d778b56b84f70a3f15903cbd7aa0722236d1a2b282', 7491840096, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '34', 'w2', 'scale'): (36, '5914fda522d834b5f11ad49edd793b66ff5010a553ce60778a83367421e8ffef', 15919116384, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '35', 'w2', 'weight'): (1152, '484e47c2beae0a4fb9a2d94a76e467d634669869524cd5f00495cfcb066c2708', 7494494304, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '35', 'w2', 'scale'): (36, 'dfb2c11f4a83e0231a6ac5e6c077a32bd426db908b7b3d1f69367b74ac1c0c66', 15919199328, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '36', 'w2', 'weight'): (1152, '4e7e6877eab9e7a9e0fb4e9ab87bafe5d66a0457a4892940cac6b1b37ad9c71c', 7497148512, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '36', 'w2', 'scale'): (36, '8078fe830247ef4c54c4414613ccc0c346defe229bfb036109df924b638c97d0', 15919282272, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '37', 'w2', 'weight'): (1152, 'c2803409209d852cafdcf5d313b5e47dc377e14ffa5b940c1827cf00e2dd522f', 7499802720, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '37', 'w2', 'scale'): (36, '07ab5fd7abe3da75224c8f3e9d44e48a46fc08cd93d1efc974e2f982b2da1bef', 15919365216, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '38', 'w2', 'weight'): (1152, 'd98cc21d9d504a463dfb068747f0ba18e568e872d768d4bfdb1fab685557f00c', 7502456928, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '38', 'w2', 'scale'): (36, '8d69ed50a4361d9d936437f6f2ca9f0e173e5ba931d9703b363aec1438342f3d', 15919448160, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '39', 'w2', 'weight'): (1152, 'd9d76190db6eb143c52b25aba52d479092029df13b60a761533103a3c3084e9b', 7505111136, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '39', 'w2', 'scale'): (36, '1b3b1bb8da1879001b78a3fa20414b9dd2f7ec8502fae29d0273959d5ab3b8a8', 15919531104, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '40', 'w2', 'weight'): (1152, '0f6cfc3039895822ebc738b7ae47b71af99d7a3a4ccccb25a1c8330e6b02b10b', 7507765344, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '40', 'w2', 'scale'): (36, '9accf1e92d923b122cecf6a7a968895fe557854feb66ddbf7f7ccbbd9b9adbba', 15919614048, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '41', 'w2', 'weight'): (1152, '4f9863fb3b465c79e633030fa98925a017a0bad5347bfd28941445482ba3ca9f', 7510419552, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '41', 'w2', 'scale'): (36, '867562ae72f18f00a629acb13c3e4b83d7f140622a460ee084ac7b563be05190', 15919696992, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '42', 'w2', 'weight'): (1152, '437f82b2f7a2cc9eeaff7f383788ebeb0cf6a32bf05692c5304d9aaa5209de8b', 7513073760, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '42', 'w2', 'scale'): (36, 'c2aec00dd3fc99e69fec1ff5f23d199662dae6b51884ec93fb379c478bfaaa61', 15919779936, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '43', 'w2', 'weight'): (1152, 'c23fb85191daee6797504c631aaea12867944d404b355461ead877f276fd7aef', 7515727968, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '43', 'w2', 'scale'): (36, 'f8786c660184b42a7e8e2b00a6fbfcf0af844ad4efe55925f73916af0e66fbc6', 15919862880, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '44', 'w2', 'weight'): (1152, 'b6b09972613c39244bee692e95073b1f7c6c4270679e19735ae08acfec7a19a9', 7518382176, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '44', 'w2', 'scale'): (36, '505aa5c2131df56c80cbec1bd0297ed609ec703b1b78ead949c15ff49a2eaa8a', 15919945824, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '45', 'w2', 'weight'): (1152, 'f9c9434e6711864837dd70a693de01874532a5c3c3b58be68697feaaa355c634', 7521036384, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '45', 'w2', 'scale'): (36, 'c294f7fc0350026a6d6a9a6a3596e746a22f50f494d9eb069f0509d460896ce9', 15920028768, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '46', 'w2', 'weight'): (1152, '96130d3a2677e20addbcb53feaa966d6f00a4da0fc44e7735d456789a37fe5f6', 7523690592, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '46', 'w2', 'scale'): (36, '875eee225f659049e59955cbf3dbab578a972a05c7c80cfca54b4b0de5934e9c', 15920111712, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '47', 'w2', 'weight'): (1152, '7d517785e065e76551d3effa8ef6b54b3fc33978c69f3730f724257e2aaa7f17', 7526344800, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '47', 'w2', 'scale'): (36, 'c42d4cd82305badeaaeb617e821bf5afc0291b6d1616d90e7e3479147ff67a9a', 15920194656, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '48', 'w2', 'weight'): (1152, '11b3cf17aedcf7762a520b55bb5fb856231c888380c9fdb09c8c228acdad4209', 7528999008, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '48', 'w2', 'scale'): (36, 'c77c3ae1df2f1064c6cb095bb08a66ea28e38457d249e33cc744ba814b29503c', 15920277600, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '49', 'w2', 'weight'): (1152, '2dc3f9cf6858cfe94ac4465d975371a86d5cfacb16135cb9b382e1ecb4b1eed2', 7531653216, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '49', 'w2', 'scale'): (36, 'e2e7fac624269f486a288179857f8f32583695f2d2154f7fc8e7a5bfaab0726c', 15920360544, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '50', 'w2', 'weight'): (1152, 'eb72d7d985ad7ffa2c407b863cddc2e67ac18be697609bf4802004551ce14b37', 7534307424, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '50', 'w2', 'scale'): (36, '57ee96d906feaf2e2dc19376d31e12bc0aa02ebc5a0bbcbe91a9471130f812d1', 15920443488, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '51', 'w2', 'weight'): (1152, 'ee45a171289df392902e1acbb3e818461d6aaba808a90c1c169e89fe7e79a66e', 7536961632, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '51', 'w2', 'scale'): (36, 'd3d1455208bd8274235df2d339b89ec6a6addcde3747c4c52e836646e6680283', 15920526432, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '52', 'w2', 'weight'): (1152, 'b751136fae0b7ffc71acc8b4c2dc88685631c78b280c6eb95602712e03eaf935', 7539615840, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '52', 'w2', 'scale'): (36, '35bc5d6d5d321e974a88bda1b4c0fb6c8abf9d476bbbdffffef713c3dc24ea9f', 15920609376, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '53', 'w2', 'weight'): (1152, 'a86c6593dd98ab11084adb4077735ccdd9533c971a159f3ba0ffd2ebcdc9aa09', 7542270048, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '53', 'w2', 'scale'): (36, '1167ece78c0d507827c1b4b53eca36bc478b3605b59c679475fffe740b1d0d10', 15920692320, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '54', 'w2', 'weight'): (1152, '78354bca223148a0aab76ffdb10679c9d2f9c8271a9253da12f41b352500b6c8', 7544924256, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '54', 'w2', 'scale'): (36, '9ea82a140dc53d47400e70976896e39e55163025e5c36b33f5e24980d942ae28', 15920775264, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '55', 'w2', 'weight'): (1152, '03d1ed91e12cfe6e87405015640d8756a41edc022f54a4191a35be7cc2508281', 7547578464, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '55', 'w2', 'scale'): (36, '7fe1deb8d22d78dfa7560ffd335bbea60cd604690755fd27f96985728048f14d', 15920858208, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '56', 'w2', 'weight'): (1152, '1d3c57d3c1762d25b2e01f9677f89e3aef469779b6e6e5e4e71425dc1c12fb68', 7550232672, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '56', 'w2', 'scale'): (36, 'f6aa3589a90e59405453fee3faccf0023e446b83ad34f6e9d6f7e86736a438f2', 15920941152, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '57', 'w2', 'weight'): (1152, '897813ff8ea77815f2c72d2b206c26ae50e779f1487deab1c8f31908a9b7a4c7', 7552886880, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '57', 'w2', 'scale'): (36, 'abd53e6c0e89474e9e7e6c51f777b9ffcb3261a66074f507c0a0571ea5af8409', 15921024096, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '58', 'w2', 'weight'): (1152, '609fa8f50b6887e5ce0aebf93a077460a0a0ba4b74a5dfbd107bca8c321a5f56', 7555541088, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '58', 'w2', 'scale'): (36, '6595a2c9b812dfb39c8c0854816ad411d2a051bfb8f4908b927e229cb6889f10', 15921107040, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '59', 'w2', 'weight'): (1152, 'a5a040dbded78bd75375d52f8bede05d2d6b3f350dad6c18cc61e377a06a37c2', 7558195296, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '59', 'w2', 'scale'): (36, '66bed64b7b40cb9a1aec71d44c2fc17732012503bc45f6457aa90f3249533da8', 15921189984, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '60', 'w2', 'weight'): (1152, '4111f26b7c92df8f9e1199f6ecbe923a69315c564774cb481daa59e2655edb98', 7560849504, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '60', 'w2', 'scale'): (36, '3e119a3869b3a29edaeb5e439a7e6e058ad773d07a2d9474071d79115c1cf848', 15921272928, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '61', 'w2', 'weight'): (1152, '325115828626eec94c63a931b4155073740c1a8d3a71a4b04606e8b2269164d8', 7563503712, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '61', 'w2', 'scale'): (36, '07b33b3333f10d3ec5ade466b7a9971ece7bb1dedebc67d7c0f667aad6fbbfb4', 15921355872, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '62', 'w2', 'weight'): (1152, 'b45be71d31e7860dd65bf9cd786746ae3348337ea64cf217b22f15faf9443b5d', 7566157920, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '62', 'w2', 'scale'): (36, 'e383676f118b5576792fe73e477fc64db63b94f7a6d1117fadca5b24289d7062', 15921438816, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '63', 'w2', 'weight'): (1152, 'ee326030c3cdb1c30bcfa45eae1c6dfa095c1c5e3b806dbe7e98351d44635df7', 7568812128, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '63', 'w2', 'scale'): (36, '9bc61156ddd6437b764ff27f28835d86afebb3c3a1a6ec575b39a61db6921ed5', 15921521760, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '64', 'w2', 'weight'): (1152, 'd651829416f70b97d23cdc32a61b9e32517160e922ed4a8295f517735761095d', 7571466336, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '64', 'w2', 'scale'): (36, '4009cf338e9e55f24ebe4b2a4f25c12759976212f80f955c7ed9050c3d0c4523', 15921604704, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '65', 'w2', 'weight'): (1152, '37a557f694a7b663a88724635a84803a7d44afb8d40961b1c831561ce137a1c1', 7574120544, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '65', 'w2', 'scale'): (36, '48ada160b040af47d7a7dc464f5ec57ae0bbe85c9369fff327ea542b34bcc7b8', 15921687648, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '66', 'w2', 'weight'): (1152, '6f6d0b0e206b4b4c23a44bfe3ca5ab590fe36c6886e8c3871bc92c66ffac8f2f', 7576774752, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '66', 'w2', 'scale'): (36, '7726eb11be54dfb3070b8674de4f5460b244ef2a226060dcce486f08e72e4d7f', 15921770592, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '67', 'w2', 'weight'): (1152, '113111923b45e6f146c3fcd0e60c537df2be4e6dbfa756bed06c45a2402e10e5', 7579428960, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '67', 'w2', 'scale'): (36, '1cade6a0934493c827ca4fa0f6dc00b41bb068549fab63c007ba461595103ff6', 15921853536, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '68', 'w2', 'weight'): (1152, 'c323aee6cf391f7a71bfe3cb1a1024438a8ca7d8d5f7f55e7fdfaec46f9b9351', 7582083168, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '68', 'w2', 'scale'): (36, 'd629776ff393e8eff12cbd56bc972595ac7ac269c4f429274a5b4b5bad90db86', 15921936480, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '69', 'w2', 'weight'): (1152, '520f16aa4d9da70bfc486f94f45fc802b1d4354b61a47ae6ae47c4f7eac67547', 7584737376, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '69', 'w2', 'scale'): (36, '10e418e20011e7cb85253ed1798262febb5ed1d773f68edae2f6a0c674b4ec5b', 15922019424, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '70', 'w2', 'weight'): (1152, '30cb436e1e749dcedc6d34d497de9b4bae88a61dd186f200009978a6e7bcbcb0', 7587391584, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '70', 'w2', 'scale'): (36, 'd1ac37bf17cdfcb392775b7f051619e05cad3e44dd453315d0fcf64117a2aca5', 15922102368, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '71', 'w2', 'weight'): (1152, '10f9e879aab098f9696d25885eeb191607e105280d3f9fa628b0b0dbb6a36841', 7590045792, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '71', 'w2', 'scale'): (36, 'b978596ff458091108fd2e5ab0a3ea017225cf9a1f3adc1dcfbe84a4a52cf321', 15922185312, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '72', 'w2', 'weight'): (1152, '6b21cb4ce9f0c3b051184a97a729a8d4d119ee11eb6b05b0fcd54714610a3d52', 7592700000, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '72', 'w2', 'scale'): (36, '8262064f3e5b8aae85d2859148001bd70b628de0b1471455ced147ba9cb67b0f', 15922268256, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '73', 'w2', 'weight'): (1152, 'd867bda4a2c5262f672eb4e04bf3a365b103afda619ec0c59c2e43bed0b84e44', 7595354208, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '73', 'w2', 'scale'): (36, '27d6281fab582fab9d9cd8044004775c5fae58ab414a5739cc1fa03bb9d07941', 15922351200, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '74', 'w2', 'weight'): (1152, '8508ac56e462683beb0fd4c93c30cb2d53aedf15a5c7e40f310a059133a121dc', 7598008416, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '74', 'w2', 'scale'): (36, '718476e22a4af0ec478ce018aaa7be0b098520bdd9f862beadc35a75344f71a6', 15922434144, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '75', 'w2', 'weight'): (1152, '06c3966cc4b666acb888a72d0ec11c9635d7d88abe79baea28c6feff2323e735', 7600662624, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '75', 'w2', 'scale'): (36, '6cb0b1e0b800d3c48a513703999a18650cb8c499ad32cc78e066342ce77d1ac2', 15922517088, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '76', 'w2', 'weight'): (1152, '8b1310100eeb0d018cbfa9cc37556da15870f5693c7d346a3d5ff63bdbea0262', 7603316832, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '76', 'w2', 'scale'): (36, '5b04f77bf7567dec834f3e987e5a03ca71fecc7679efa9b3e4b3060de1f3d069', 15922600032, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '77', 'w2', 'weight'): (1152, '7cff6dceebf85f758298c318f9339f8d7abd1f674fb84def63a14a3a1c27448e', 7605971040, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '77', 'w2', 'scale'): (36, 'fd4a1abe762c797f5a564b86b01fcb6cbcf61c448dd0ac3c7f80a990d871b9d3', 15922682976, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '78', 'w2', 'weight'): (1152, '27641a47ccdb174f1c1fdc561ae73fa9cd9f81ae5e1974d9aa46341af6f961fd', 7608625248, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '78', 'w2', 'scale'): (36, 'b46082595da28aceaffe23449c5969140c8a9c76adcdeeed59959d88e6e42f9b', 15922765920, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '79', 'w2', 'weight'): (1152, '86f87b89d62a1b5ffa64983a2db55ce245b29707db0c74430c492d4078739af1', 7611279456, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '79', 'w2', 'scale'): (36, '502a889550d55ab21f33303b8c7db7193c7608b71093e5bf0a1b23091655f008', 15922848864, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '80', 'w2', 'weight'): (1152, '1c1dbd7ca6d0527181085e4cbdd2f7471884e0e1c8577360f659388e0b969603', 7613933664, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '80', 'w2', 'scale'): (36, '6a5a42b4c9470a859d78a83180288254dc342d8888e20310cc8192d6bbd82ec6', 15922931808, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '81', 'w2', 'weight'): (1152, 'da7941009ced5aef742dd2203f445064b71fc20ea197e758fddfb38f850b505e', 7616587872, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '81', 'w2', 'scale'): (36, 'e8c86bd72cf870ba9491af31573fa3b88de3180869d54e4f8e76db4c7e35c52e', 15923014752, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '82', 'w2', 'weight'): (1152, '15e97399f0b4319f521f8920bb1c2405e82d199c40db6631277167dc6f8e61de', 7619242080, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '82', 'w2', 'scale'): (36, 'dc0ac666b7435defaeba1dbe966ebec983429fa6ae87e03a830300102f8a63df', 15923097696, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '83', 'w2', 'weight'): (1152, '75fbe68d9a9d4c7225380c956a77b907c00984afee421c20293b323aaac4917f', 7621896288, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '83', 'w2', 'scale'): (36, 'c9f5b42446baec3ffe3a001aefe66ebcc4503df99e497a501559ef093301846b', 15923180640, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '84', 'w2', 'weight'): (1152, '3d29bb72468c5545971c4c86c11da69e8d6e844777b07f4baea23b10ba8c41ec', 7624550496, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '84', 'w2', 'scale'): (36, '5d7900d8aeb5c2d2874e4a0c48b1b11e82a3dad751641518a83f0487d2f63651', 15923263584, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '85', 'w2', 'weight'): (1152, 'db321a8f1f1074b488bf61fdf2b37b54f727cf7501a300c9d8b5e3985bc7c7f1', 7627204704, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '85', 'w2', 'scale'): (36, '77f5e8c3aa036fdbbd666c780b7443cbc56e9c33ec5563752dbf9adea084a87a', 15923346528, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '86', 'w2', 'weight'): (1152, 'e53cedb53eeca651992fa3da490b4de9adb95c280360f81e329f04a36b89236e', 7629858912, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '86', 'w2', 'scale'): (36, '99626aa3cb17011cad165ecec6e412849dae4401909ca61f6199473a9cfebc6b', 15923429472, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '87', 'w2', 'weight'): (1152, '9789cbc314208f8ed1c81fd7cd30989307165cb6f3291e7f4e66cc167c8fefb5', 7632513120, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '87', 'w2', 'scale'): (36, '846c11488a8a8e1ca4dd72911fe6567c1640477d0d73d4d154a945c109ca3e70', 15923512416, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '88', 'w2', 'weight'): (1152, '889443f8e237fd18267cd1cd820aab41d15507c1383b1e76d825fbae1f792357', 7635167328, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '88', 'w2', 'scale'): (36, 'c2bb6d91a6f23687fd90e10917c0dfcd0626ff3c31acfceedb00b5f4aaa4164e', 15923595360, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '89', 'w2', 'weight'): (1152, '0582104fd7c312361acd2dac5ce893631fc68d989f5e32c5097abf3c14b53344', 7637821536, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '89', 'w2', 'scale'): (36, '3c4450878d99986d07077628c793e51a7b8b45c100b8b3aa0857eaa76a663032', 15923678304, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '90', 'w2', 'weight'): (1152, '76245a5ab9b042c44e92134b7c530b1604bf06db00e9ef7ed239996a0afd409d', 7640475744, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '90', 'w2', 'scale'): (36, '1811eb85cc6e21dc95c9df1f9d9f177ecbf2dc24a15d54472a44ae222602cb95', 15923761248, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '91', 'w2', 'weight'): (1152, 'c90bfdaa2fa7c3b47ccf0f15e4a85db01dae299667b042e939321e75151a6d87', 7643129952, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '91', 'w2', 'scale'): (36, '9bf1212908417422e9032c68b4c5b02c5c5c7cfe8fbb153307cf7d444ef143ba', 15923844192, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '92', 'w2', 'weight'): (1152, 'f1dab9bb0dbee39d96e42080c80e9a07a5fd68b0bf4f35551f656b50c5136c7b', 7645784160, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '92', 'w2', 'scale'): (36, '77b88b8cc18047683abd24c3f370f28eb3a2fcd2e6ee79d54a7d4bb3145d38c6', 15923927136, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '93', 'w2', 'weight'): (1152, '695dbbe7b6861feb71a6732429792861845a8f1ef8f11528d9f864ed9758a46b', 7648438368, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '93', 'w2', 'scale'): (36, '029926d6aeda31d76d2ffbab6d851a836e3f3839940860ef22015b370ca71725', 15924010080, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '94', 'w2', 'weight'): (1152, 'e0e339ee245890d24deeb0d806b36035a225fc1043eebf41fc1e9b7e11f7e9aa', 7651092576, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '94', 'w2', 'scale'): (36, '773b34f6a0e664a548b509f17ec97843c3f05ef3f40a8e098efee4fd32f58d4a', 15924093024, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '95', 'w2', 'weight'): (1152, '99f78d1e828560c9cd99bdadef1d709c0e107d82151097a1c346b48aab7a9353', 7653746784, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '95', 'w2', 'scale'): (36, 'ff4af1c13f953c28801abe410eaf485d1c3ab5c9439d32a7536074ce3befb1ae', 15924175968, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '96', 'w2', 'weight'): (1152, '71fa0d20318add38f4dd3a87be4bed7d7c0a8158405747f203188bdb3880196d', 7656400992, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '96', 'w2', 'scale'): (36, 'f36ffe1d80c4b8fe1f85aae1667d44193fc8fb3a3718953b62d182f8846414cd', 15924258912, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '97', 'w2', 'weight'): (1152, 'b6c22a1f2b15f593ba1747a2b809dc3f8143a312480b04fcd1cdcd58c2d579f7', 7659055200, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '97', 'w2', 'scale'): (36, 'e11976db5dc7f95de36f37a23d0593bd9073e7c1ea5d86122b61541e25fd10ed', 15924341856, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '98', 'w2', 'weight'): (1152, '61562732b37e399efaec55f099fcbfa3bf701bd77ffe5f0a9b1f91af08bbd7bb', 7661709408, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '98', 'w2', 'scale'): (36, 'e19936b46e0e1cc02e640674aaeeb4fd0f5d0ce9741dd45af7fc81dcc902d225', 15924424800, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '99', 'w2', 'weight'): (1152, 'af3be68ef95a82d7485b2be665fc680edfabeefceaa7289792100c86d911ecdd', 7664363616, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '99', 'w2', 'scale'): (36, 'a49255a6919ab7118ef5fba79c1d559d8b7f90dae80dd236016a77d264bd4fa0', 15924507744, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '100', 'w2', 'weight'): (1152, 'b9e574c7b8c124582b3628a561c242badb81f6a24fcca38f417da3225676217e', 7667017824, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '100', 'w2', 'scale'): (36, '74fbf44268296c8822415a4ef7bc397bebe2fadb294f7f2d1ee293997274e923', 15924590688, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '101', 'w2', 'weight'): (1152, '7df30c89d740a00a741884a099b1426bbea724a3a7978618b15356f5d7289528', 7669672032, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '101', 'w2', 'scale'): (36, '4345b3d5b2f3db6f0e8a2c10ddf526abf1d57769db2d03bcb73b3ff4001c7169', 15924673632, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '102', 'w2', 'weight'): (1152, '8928eee719216540dd0249d769a341034dbe823cf66d65c0d50f5149fb46784a', 7672326240, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '102', 'w2', 'scale'): (36, 'f11f941c21b3332367376dd25be46203c1795d749904ab4f3dbe34cc6b061a35', 15924756576, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '103', 'w2', 'weight'): (1152, '532e287dda220f4cbb01dd4e68e4efa8d6bc9d25bc6af92f412a135120c24499', 7674980448, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '103', 'w2', 'scale'): (36, '9eb096eb491efd41524b519e97562551a96a1a28cd7dfbf0fc3a2ed920324310', 15924839520, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '104', 'w2', 'weight'): (1152, '59548bc6f9d763ac58cd94d84a12b483cf6f18c2bd7944ae84ecee102c51b689', 7677634656, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '104', 'w2', 'scale'): (36, '15987435453f497263391371867da97665736b15f017b9151083b98418d0fb53', 15924922464, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '105', 'w2', 'weight'): (1152, '753c94126c7c603da7df06e99b6ed7b4bba4f16470085a08bdf7368096e9b2a6', 7680288864, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '105', 'w2', 'scale'): (36, '223877d72c38c4748772f45e27390df4f0effd648a02f352618fd96ab76d2862', 15925005408, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '106', 'w2', 'weight'): (1152, 'a8ee502251dfde99974f408455738a5d23635afe3ef2ee63f00071c3306340aa', 7682943072, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '106', 'w2', 'scale'): (36, '78ea381d59a34e35c78550492ebbf892d3f427f2e83cabb4b5c3b2b0d0ce5090', 15925088352, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '107', 'w2', 'weight'): (1152, '88e2a96c8e38d138f8b10074973100879585cc5e87b9210fef1903e65afa1cb3', 7685597280, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '107', 'w2', 'scale'): (36, '2200bcea12bb22d30318a03e2c1e159bf8b377cbd0adc1fefb24f8f99f375451', 15925171296, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '108', 'w2', 'weight'): (1152, 'c949b82a5ab83de4f38a440a5b269c93179e876ca86dcb2d63d48c0f55ffc08f', 7688251488, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '108', 'w2', 'scale'): (36, 'ae1b37ba7a8fcf72bc01f056892cc1a731162ebaee81929211df7cb210bbe29a', 15925254240, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '109', 'w2', 'weight'): (1152, '4ae1fb4f936bc3cc94459161aea7fa1892b3dd9f39bdfb3929f378325359eaba', 7690905696, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '109', 'w2', 'scale'): (36, '2b1949211ff7aa2a48aef30edf40530c1c43f2804b939395d087c7014fa021f5', 15925337184, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '110', 'w2', 'weight'): (1152, 'dc464ce51748c21528163620d983312125dec9fff5d69ad1f124d104935eeaa9', 7693559904, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '110', 'w2', 'scale'): (36, 'c0d8e9d2c95ca7c52611dcbdf759d2a8e35bf5704e50a50c51cffc0eba1f7f1c', 15925420128, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '111', 'w2', 'weight'): (1152, '115bf4517e80e9aa01f0ea4a30f02ba6eee4ac7b0ffd48e4254d4c603690d7cb', 7696214112, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '111', 'w2', 'scale'): (36, 'b2e3928e06abf4ed32c71e37b63aaea257d894533d42f75a9b9abede4187c2b4', 15925503072, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '112', 'w2', 'weight'): (1152, '1ea0cd45b2dfda7768a801283ba4271666621ef0f3dd504921d80f4dadf542af', 7698868320, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '112', 'w2', 'scale'): (36, '48f5051ebb82d42a1e93187cf5aefcc5582edc0911fcf5803668a9f39a723a70', 15925586016, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '113', 'w2', 'weight'): (1152, 'c611ba0b2ef2857cf19b20dba98fc02f880484f0e1b5038c370667066bbacf5a', 7701522528, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '113', 'w2', 'scale'): (36, 'aa603dc478ce0e39c9494ca6a07a71e334fd230050a8d9294056a08ab6b0702c', 15925668960, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '114', 'w2', 'weight'): (1152, '70ed1cc1653137faafee1059c8552c33515201c799f58cfac8106c0e4b2cbe65', 7704176736, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '114', 'w2', 'scale'): (36, 'a75994df351eee48be0c35e44ea0df1f2ba9e01e92470d3a151a6dc26a36b2ec', 15925751904, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '115', 'w2', 'weight'): (1152, 'e8f2ecb481c959a9fab5bd151e522f1ee398c551dc47b37def44885e5b66e27f', 7706830944, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '115', 'w2', 'scale'): (36, '59cb81c442742b0e0899befd239ba2fcdf3b736ca67436f6b363ca7dbaeee5a2', 15925834848, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '116', 'w2', 'weight'): (1152, '9e1ea12f25b44de02d40a5e24c4be33d9e48789fa54968bbbf0800bddf56bbda', 7709485152, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '116', 'w2', 'scale'): (36, 'ee4e9b33dc00895996851cab3ae5c70e5b410a6d74b2d29579120c1b572f5b5d', 15925917792, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '117', 'w2', 'weight'): (1152, '7a92aefb365a06b7390c89f7eba38f889168c224ca72e735db7b7431850aa01d', 7712139360, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '117', 'w2', 'scale'): (36, '07fbce7a8713e73e5fa9e6c041842863d3bd777a27b97db033fe1f1bb9e40730', 15926000736, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '118', 'w2', 'weight'): (1152, 'f7afeb036fa1a5db665058054ce3ca72e494c2ae17048ff1982942804d65df66', 7714793568, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '118', 'w2', 'scale'): (36, '18d2059f013cf039efffe2b965dfcc4c30e6519c76188e63b9c35c5eae80a65c', 15926083680, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '119', 'w2', 'weight'): (1152, '0e88701bccf2bc5a80afe3cb9c30c069b58ca2cd05bf03629c02567cb7771bc3', 7717447776, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '119', 'w2', 'scale'): (36, '94ea92499dd7ff009deba4ca2bd5bf96b19e552cbea4093fdc81befebc9571da', 15926166624, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '120', 'w2', 'weight'): (1152, '5e83a6a6bb085edc634ef84c537595c77578284fb494d676a173e278b538b492', 7720101984, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '120', 'w2', 'scale'): (36, 'bef8cfe4c5bb8bb2bad20083eb5129a6f92cc39cf4f27383cdb8251c7ad878c8', 15926249568, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '121', 'w2', 'weight'): (1152, 'a6e9b8b90273c33f24387076b5a8397d5eaccb8cd70cb2777dc8c665b19ed2fd', 7722756192, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '121', 'w2', 'scale'): (36, 'a695d06bf07acafe226954c9004084ee273a39d3a4d09d5fc17b91f5e66753a1', 15926332512, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '122', 'w2', 'weight'): (1152, '733a691fd30593ed7f61e332d059d01951f8262df1d75dd5d8b002dda0171502', 7725410400, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '122', 'w2', 'scale'): (36, '2400029d6491b2cb694fb7844c97fb58f89c975f413c6a6cab96617baca7093f', 15926415456, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '123', 'w2', 'weight'): (1152, '104c25f07c87bbc43b2aa6b4318b528bab52ea8f15b39e5ec5136f5adfa94e55', 7728064608, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '123', 'w2', 'scale'): (36, '874adcc183ee9b2da83b410fecabdd81f60ab95d86362cbb4f1973ece3ef6ca1', 15926498400, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '124', 'w2', 'weight'): (1152, '3544d408dcd465912a9021e008c1ab447dae37dcf3ec9fdd074efef147cb58d1', 7730718816, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '124', 'w2', 'scale'): (36, 'd19ef49a8478dcd94f0b14bf8ad86e58bab0819624eb6c891f554dee9aba8f79', 15926581344, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '125', 'w2', 'weight'): (1152, 'd68037e460c56a636470b1d667cf75ec1cd898a4fead1f36df8ee4f85d855d2e', 7733373024, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '125', 'w2', 'scale'): (36, '17504aa77ef20eb24d7d17dcb97c7b8a50aa7f03eb1495b3dba7b782a96b7ea8', 15926664288, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '126', 'w2', 'weight'): (1152, 'bfc75ba7ce29c8232469484c3799c3fe015fe96bbe17613f13a468af29c62eeb', 7736027232, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '126', 'w2', 'scale'): (36, 'b408eca67884ff454f7e038fbdd4e53c3db156a790fd8234b9b019d7f85175a0', 15926747232, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('22', '127', 'w2', 'weight'): (1152, '8aa2e4d948b9d6ade118fc2603be3a2cbbc75ee5d89f5f768773af82cbec97f9', 7738681440, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('22', '127', 'w2', 'scale'): (36, '6fb48455918f2e226a0f68f0b81563b76cb9e5154ad62e17fa788fa2edb0694a', 15926830176, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '0', 'w13', 'weight'): (2304, '1f8fa6086ea92324454decf4d7986f83cb8f86e6a2b4b8962a2cd8098b22393f', 7741335648, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '0', 'w13', 'scale'): (72, 'fa4bedf0b7835be83510c32bf6e093ec404e2f73b161c66d6c1bd52ff87fc51e', 15926913120, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '1', 'w13', 'weight'): (2304, '15559848e41990e777568a3305204feffd980e1ceb882fc586c0bce34dcdcc67', 7746644064, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '1', 'w13', 'scale'): (72, '5d63cba45d1d679e055fa8d7d4bbfe4fc53fdbc0ac6bf5c30e4266b295ebe7ac', 15927079008, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '2', 'w13', 'weight'): (2304, 'bcbebe6af6f60f046057e4333e486181a749abae0ae32c882795420314c120c6', 7751952480, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '2', 'w13', 'scale'): (72, '2d72f7b85ff9635e73ccfcff31c92d9eaca39241c190fa0030ca9dad1ef4637c', 15927244896, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '3', 'w13', 'weight'): (2304, 'deca46951ae5f88e6572a0e3b7d7e9ed480026303516afd561f5fdeb9dade586', 7757260896, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '3', 'w13', 'scale'): (72, '5720683a21c536926029a89ea99a7d862b7815de23f65b28e7c3e5aa73667c82', 15927410784, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '4', 'w13', 'weight'): (2304, 'ba0714b942e353596417b7274a8e892524568c86b24e91eb6297ca4b45f525d1', 7762569312, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '4', 'w13', 'scale'): (72, '70d7c81727210e0bc85d389febe86810d58c528e5ad38ab1c342c581730a6979', 15927576672, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '5', 'w13', 'weight'): (2304, '0b8d414a4a2ed5e48488c006de5b2877dea313ef347b020a255bf6a3e2f5f6ae', 7767877728, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '5', 'w13', 'scale'): (72, '11f70c68f82c136b40ddfee519d4bc153d5f2290a7089b19b5976208f6df27e6', 15927742560, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '6', 'w13', 'weight'): (2304, 'ac6a3ea23209486d9b7654e5adee69073c4224ce96aa8089e480894a8e5c3473', 7773186144, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '6', 'w13', 'scale'): (72, '938931ffabef5226d3b6084bf5ae22d222ffee0380a3f80a8b391cefcfc0758b', 15927908448, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '7', 'w13', 'weight'): (2304, 'e808cbb19407a9572c73da8f283b5ca7b30b4a669d676deb3e12e39045fe21ee', 7778494560, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '7', 'w13', 'scale'): (72, '2343d4eb507dd1d6f07a69d390180dc01b152d1ae26b59e29e9f3daa64faf612', 15928074336, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '8', 'w13', 'weight'): (2304, '0067c422a2296cc2b6321cdbc21e9d972d6c90a9cb526e7dbceaca267e9b8ae7', 7783802976, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '8', 'w13', 'scale'): (72, 'd05fd935e5b58a4ed62dad5dca039f2e19487503e775fbac4dabaf822e8ce6d9', 15928240224, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '9', 'w13', 'weight'): (2304, '5d149f7647db6cfad07c86f809ad990302f641a4001501d5525f9a36411c62f5', 7789111392, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '9', 'w13', 'scale'): (72, 'bc100db7fdfbbd234edf82f4a41717230fee238428be3f70ad417b8c2b0121d5', 15928406112, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '10', 'w13', 'weight'): (2304, '46df7d6a50ecabf5ec89e0d69948dcb5f5ba9d570d7799c737a3fc6f6bc38a15', 7794419808, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '10', 'w13', 'scale'): (72, '4bd07f72753731550af3754a01d8f6e96e54ad7af645628cbf08dbbe48e99155', 15928572000, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '11', 'w13', 'weight'): (2304, 'c0d84464185d7c833ba49213f32624888d1a5aa6a1c9f14fb49cbb6ab9ec4ff6', 7799728224, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '11', 'w13', 'scale'): (72, '63a442af3966e614e70a3430a227fa08ba669379092db303f43934cf3893cbf6', 15928737888, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '12', 'w13', 'weight'): (2304, '02b0f498d6a460e0e4f4ed3b35fa4d4ebf8269741bb377af197cc731e0c58219', 7805036640, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '12', 'w13', 'scale'): (72, '6afa88c43e04099ff7f8ce83bf1ce454f0bae71e00062ca13e989c25e706c1c3', 15928903776, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '13', 'w13', 'weight'): (2304, 'a683758348452d253d30488356036c367273b32b4635d1f7c769c5bafdc06f8c', 7810345056, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '13', 'w13', 'scale'): (72, 'f6c96f4ea43b5fcd6c300fa2ddc9478d8581699f1bb7aca5a1e17a0dc604d58a', 15929069664, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '14', 'w13', 'weight'): (2304, '85693f212cdb29f978ed0114778bbeec609f3798cbed3d2646cee54542f4a668', 7815653472, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '14', 'w13', 'scale'): (72, 'b2727688f67e081567b1717f3c32b192299af274130478e7543aeebfafadaeda', 15929235552, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '15', 'w13', 'weight'): (2304, '0ec9f6c3775002ee36d6c0dfa6173f92f60a6c8e5d5c26f6ebfd39b706a6bedf', 7820961888, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '15', 'w13', 'scale'): (72, 'bb18abab3fdbfe045dc03aeb68983be6df31dd9d9cd26822a2b4098478c5d76e', 15929401440, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '16', 'w13', 'weight'): (2304, 'f9527d2ba296dcb6156ffd3ef1cf9019b3d87796929ce73ae36ee0052056b036', 7826270304, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '16', 'w13', 'scale'): (72, '0688e53f40dc7c3a2a122a0e385e0269cb0c9484742d5775179dcd1daaf511a6', 15929567328, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '17', 'w13', 'weight'): (2304, '018572e5f12063abb0ff32bde6939ab33ad9469fd71ad4cd672872d4a2710c57', 7831578720, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '17', 'w13', 'scale'): (72, '60684ecf51b72b93dc27afa1b17a9e2910b81f6b35c0c4bb29d1cb68b049df0a', 15929733216, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '18', 'w13', 'weight'): (2304, '1886e08597b166b83d8c113c3bbb9ea682289bfed98f12ec898f082a3b94ee98', 7836887136, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '18', 'w13', 'scale'): (72, 'f7bef7ed96a7cc598d08191152b2d3c3dc82764554a521d9874c3fc1daf3a056', 15929899104, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '19', 'w13', 'weight'): (2304, 'cb193192ea60a8a3b4a27489f2e2f834e2538d63f398964104844441fb5b090b', 7842195552, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '19', 'w13', 'scale'): (72, '36089db3a0f48101068f8996c35306dbdacb9d36f083093e72282367c974c800', 15930064992, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '20', 'w13', 'weight'): (2304, '15a22a55e4d282ddd822a62492e8525cc0ccd24fbac1d93e938d03a4cbf3ce70', 7847503968, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '20', 'w13', 'scale'): (72, '2ec27a2e0efd9994e567005b53cd45475fb7c25badba21056d24f98b283b00c9', 15930230880, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '21', 'w13', 'weight'): (2304, '707bb4251dd4d0b90dbd6c57646fb0a9de11f818eb13b0b406d5a3b25545d7e7', 7852812384, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '21', 'w13', 'scale'): (72, 'abc028d1eb887428530bd1d660adb4c3d444c8e9e587dae8a2cac89da5ff64f7', 15930396768, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '22', 'w13', 'weight'): (2304, 'cb02aa7d3ba3dcba7f6db8552ad3b6731a07629db9a0ca5b28a66627afb87729', 7858120800, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '22', 'w13', 'scale'): (72, 'b03a77c8c9de8a5eb57d67b4cb8814c9eb9e1a766fc40e7f159d95a4eacdc167', 15930562656, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '23', 'w13', 'weight'): (2304, '641687b69edf892e34d06e39d2781fcf61ee6e68794bbb1772cdc825c9750210', 7863429216, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '23', 'w13', 'scale'): (72, '6f76256d4138b49002ada3ebc1d2c75815e6eb115d35d5a9dacf9277da0d00eb', 15930728544, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '24', 'w13', 'weight'): (2304, '18ff2495939dd59dadcf757e0dc572b90b3c96d886133d456563b01300751ee1', 7868737632, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '24', 'w13', 'scale'): (72, 'e7d20d9c67c78965e3358816783ec870d75025ab39c52ee8de3715fd5a1e358f', 15930894432, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '25', 'w13', 'weight'): (2304, 'e3e98f4e320a05bdc766b5e7f5ef9a9ad5e2af7ebcf9fcad99dfd452033a0208', 7874046048, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '25', 'w13', 'scale'): (72, '34dcfdd9fbefd465823428416d10db461a214c6bc78ca597a35defceb9b70101', 15931060320, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '26', 'w13', 'weight'): (2304, '95b6f0edb6c6e167552bee43819a0fbbb8cafc8605d7100283af231669e662dc', 7879354464, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '26', 'w13', 'scale'): (72, '41e71d90faee0ff40f9e68fe754d525a94e71ea942b88d76875bafae4cf3130d', 15931226208, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '27', 'w13', 'weight'): (2304, 'b5c8c03940372104d0dd207ebe73d2a94f22a24cdace24d234d46f45311f89ed', 7884662880, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '27', 'w13', 'scale'): (72, 'b079516e405154774bb2c1e8f7dbc0947de4a2e132dc36f5d3ceeaa1ee7cc2e1', 15931392096, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '28', 'w13', 'weight'): (2304, '0f2503bf722ad361a4e12fe1c45c48b8558f53c9b02e172c6c8bfca9d8acb457', 7889971296, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '28', 'w13', 'scale'): (72, '9578f947cd72ee5a63cec2fde2009ca97d5e84aa04871fabae2f1e23f11fb5e2', 15931557984, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '29', 'w13', 'weight'): (2304, '9ffdf7c215de4d8becb64b523275e172ebf7e09834f7ffdb2ce021547533fb4e', 7895279712, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '29', 'w13', 'scale'): (72, '970d8aa430545bef4faa4122ddb8cc66aa6368c2415f35047730e806cb67e084', 15931723872, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '30', 'w13', 'weight'): (2304, '93ef2a11b6d26c337e3cd10c293668b399e40bf79c734c04fa5f55547da4b5df', 7900588128, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '30', 'w13', 'scale'): (72, '8bc247f745e02957a97b12443d560ad7591982779eae48cae382c1fd181197ef', 15931889760, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '31', 'w13', 'weight'): (2304, 'e31e6e4a5366e26b538bae27e5b33b257aaabdfb63d04967821341172a961e5c', 7905896544, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '31', 'w13', 'scale'): (72, '426acdfe0b86c685886b291259857ef4876c47fc08037baa7dbb204ba0c9bd8c', 15932055648, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '32', 'w13', 'weight'): (2304, '9e813c54876bc477ad41f7600c13194866909ae8e0aeb7e5b8525c479f0810e8', 7911204960, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '32', 'w13', 'scale'): (72, '5f9d4f661f4fe9649fc5337a7b40743a41e8bbecda69bb0c110570557fcd2009', 15932221536, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '33', 'w13', 'weight'): (2304, '77b5c624cc2c50f0fece88ba77cc65ce9920010eb7c6167afd477633260f570d', 7916513376, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '33', 'w13', 'scale'): (72, '33282915b0a5d036ef47c28e076f64198d2d2a947a955b08d253b2b8ca5dfb91', 15932387424, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '34', 'w13', 'weight'): (2304, '6373ab82caf63defa82608b4738562e481ed626004675e49cfb36c8f9a94cbd2', 7921821792, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '34', 'w13', 'scale'): (72, '39282cf06e33fa18b5bb108cc5aa703405ba2fd9edced0ed34a050f72caa9da9', 15932553312, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '35', 'w13', 'weight'): (2304, '62a54081bd229305c351412cef1da97c7dca2779498bb79905d4d07f99e8fa63', 7927130208, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '35', 'w13', 'scale'): (72, 'f5b25283caed55bed97d091df4ca4399a3a3d7b52712618621ac261024baf9ed', 15932719200, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '36', 'w13', 'weight'): (2304, '4ec636a0a551bdf7925b83c88b140438a6292879039273a7925a5bf46089db4d', 7932438624, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '36', 'w13', 'scale'): (72, 'b3f4439b5f79d36291d78c37403adf2f1d9e67f14a7647409c8bcf4fc4b7e8c6', 15932885088, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '37', 'w13', 'weight'): (2304, '7f42b6a1a4223b0e0d0c298395b153bcc5f006c0b3e199878a2659b02d9cc667', 7937747040, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '37', 'w13', 'scale'): (72, '6b17c06c5d45abdf6ca05628288ace7d15a6dd6df9f9c15f494c29a0a2a88b23', 15933050976, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '38', 'w13', 'weight'): (2304, '7a5994c5c0ba3d61c4ee8763de62d124154dfb7d016d042d564af301461eedda', 7943055456, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '38', 'w13', 'scale'): (72, '019505d73458c52f06f72080bc4c8bfea1256700e99b5f3df02ff68530f8c153', 15933216864, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '39', 'w13', 'weight'): (2304, '568ea363a2da4b7ef1379aac408804113df95de8fdf2c4e02163e512df876d26', 7948363872, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '39', 'w13', 'scale'): (72, 'ca62682802a6fe7df66fd90ba29baf4e0065537c631b99df99a3dbeccb91e61c', 15933382752, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '40', 'w13', 'weight'): (2304, 'd740fcc52dbe3ddc5bd365afa8207eb3ca5f231fa718175e0e2b6e00b69f9d54', 7953672288, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '40', 'w13', 'scale'): (72, 'd909b2177d85380b2d20a68b0f887ebb89b48afb96d7cc98ece57e7082016887', 15933548640, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '41', 'w13', 'weight'): (2304, 'b21bc49425181a23b320516cb7e22530b66f1d5d204cf38e5e10ec365638c589', 7958980704, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '41', 'w13', 'scale'): (72, 'c8e0db7958460c07d09004056f75494b91009454c34ed0de6b93437086dd9436', 15933714528, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '42', 'w13', 'weight'): (2304, '7c33751178d122c6db2fe848e5baa4ed12e1c123542892ebd28f455bee9c8cc6', 7964289120, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '42', 'w13', 'scale'): (72, '41bbf48fc88b5586ebaeb74bff7023c3b638028a7de8558ce2f9de83b1092ecf', 15933880416, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '43', 'w13', 'weight'): (2304, '38cae67158bca7988737f396ad4adc0b69599c013b9390c693e64565fb00faa1', 7969597536, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '43', 'w13', 'scale'): (72, '4fb80397d4c9741d19cc856edc0273b0da6f528ce09d4d56b279cc8ff7a583f2', 15934046304, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '44', 'w13', 'weight'): (2304, '2617abd7b65da2989053e142fa25296bb824df5411d07e1e15738f527c1591a5', 7974905952, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '44', 'w13', 'scale'): (72, 'a1b630ce48c1f501d744a13cdcdff8d27e90f362c09397f683cbe080756bd0c9', 15934212192, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '45', 'w13', 'weight'): (2304, '43b33f58e86b73d534767c2c67d20bf667f1ca66610bbbb2ea4f572aa15384ec', 7980214368, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '45', 'w13', 'scale'): (72, '4d261201c28c259078d65d41f0aa10e4e716be9154530ac607f0c1816d462347', 15934378080, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '46', 'w13', 'weight'): (2304, 'a71ec9f18f33602c3a8535c1b3e640f9ed5744d6b97f4ae63f1c208064ed319a', 7985522784, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '46', 'w13', 'scale'): (72, '98aa6c5fec59075299454e054e7c92b9f309887d5ac65e1afe31a166c78e958b', 15934543968, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '47', 'w13', 'weight'): (2304, 'c1f3eb10cbe80573c928c7d2b63380e41b32620b603096305bb8cd048b7e02f5', 7990831200, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '47', 'w13', 'scale'): (72, '7f0b2f6c418d2e774012871e12d91dd9f3d66d93df567f9a5becf9d1d3a0eb0b', 15934709856, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '48', 'w13', 'weight'): (2304, 'fab7f0335cfea1fdcedaaf6542dd6a8c35c19ca0e420b2eb42b437db4fb12ef0', 7996139616, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '48', 'w13', 'scale'): (72, '84564e2b932fc52bc46fea82f2d71532614ff14dc593747f102807dbf16e4306', 15934875744, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '49', 'w13', 'weight'): (2304, '26d6204ab1b63db92e6a27252dde6fe3fc447f3c21737f7007ffb0c42ca1fef8', 8001448032, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '49', 'w13', 'scale'): (72, '3566d84121b8b4ec07a40a5fe7c48f9198a18a079af575defa543e0cf9127a42', 15935041632, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '50', 'w13', 'weight'): (2304, '7efdadd977a866e75505ef2a16e7caafe868f77401b9600914a132d61286a8a0', 8006756448, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '50', 'w13', 'scale'): (72, '82999191101d76e75a913530529cd79e05d64673c2263e2afa129fa90831163f', 15935207520, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '51', 'w13', 'weight'): (2304, '91236caaff4e03a75290f6ad8f3ad12961bab0d3425c699c870b8df6e1ff59a2', 8012064864, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '51', 'w13', 'scale'): (72, 'c864bfe030aa5325facc2584d3ee874b28ec27fceeb1800b0f515f7f8844c858', 15935373408, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '52', 'w13', 'weight'): (2304, '07e6b00474311999747d774c99586d940aeb2e0161717cc0bb7d4cbdb9a02724', 8017373280, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '52', 'w13', 'scale'): (72, '26d921365ec52ba4c55d97064279c02442e8a40e6f7d75b21497d1ac64084a3b', 15935539296, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '53', 'w13', 'weight'): (2304, 'abbe53fd1e8e1484b7e0bff1a4f04eb2d389df8edafca92c64e76f30753f4d48', 8022681696, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '53', 'w13', 'scale'): (72, '74f11c0c039eb613b0dd41106cf1bee3deddfab9d54666d5d2bcb2d98305de25', 15935705184, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '54', 'w13', 'weight'): (2304, 'cbd51622482ee5a255e513bd853ebfe9f974ffe59fe837b9e725e43788f40404', 8027990112, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '54', 'w13', 'scale'): (72, 'd42e9bc46e7e8412f27a45d75cbf0f8aba95b60d5070dc7bc3bdce004d0f7b16', 15935871072, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '55', 'w13', 'weight'): (2304, 'a4fd37aafd582ce33a4ebbb8bc5de368dbc8051ed4571fb515fa680526de733c', 8033298528, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '55', 'w13', 'scale'): (72, '9cf234e8b73f3eaa29cb2839fd97a9586fec7f7a702b74610c65eca6335426f1', 15936036960, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '56', 'w13', 'weight'): (2304, 'd1d0eaffd4c815ca9bc202b82a6dff674989ce40f96ac950d5195ef66a345d87', 8038606944, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '56', 'w13', 'scale'): (72, 'ef4176bb0f2935d9698406f615eea8c416a68bd8e89a97dc5d34475fd2c1b621', 15936202848, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '57', 'w13', 'weight'): (2304, 'ecb9c3653ef8eb0e535494314caa7622137c2a75348d8490043eb0cd75dcd70b', 8043915360, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '57', 'w13', 'scale'): (72, '98ede1c1a322e476f28e8a846e0a963d08ab9f0bf178c08f0c1bb9e0e640ec11', 15936368736, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '58', 'w13', 'weight'): (2304, '0f45e68a2cfef1096b46c9e10f6119d1f6ff3083cb742c9433373017105b1679', 8049223776, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '58', 'w13', 'scale'): (72, 'ee34a97aad31481169d474ef022ce5a8e48ba19c2d63b66fb9a6721bdca688ca', 15936534624, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '59', 'w13', 'weight'): (2304, '1290dfa6da14d901fb5931e8572cc68d20557f41b8c34b9b8ef362edc9757d48', 8054532192, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '59', 'w13', 'scale'): (72, '0aba0c6bebc818308ba85866b18c498f79177aa765139cfdea5cf2aeba84a77f', 15936700512, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '60', 'w13', 'weight'): (2304, '43375d0ed9dea0a3d0013c0e56e59bcf429966e09d88965f87764541cc33c71c', 8059840608, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '60', 'w13', 'scale'): (72, '2e87d44891c4885fa79fc3c5e29ded0c8092c682487e684df2fcc809ff2f3a98', 15936866400, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '61', 'w13', 'weight'): (2304, 'ec48188baaaf7568cabc61a70b246e7e63f6c4f549d76669356446ae1cce547a', 8065149024, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '61', 'w13', 'scale'): (72, '30ad9c6c08b514055b30745f8bb14d5ad0a424c9bae3d0c7501d192e2fe89bd9', 15937032288, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '62', 'w13', 'weight'): (2304, '85f4b5d999b65a38b55d3f85aa69655a3afea3958043c5ed5425ff1b620b2700', 8070457440, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '62', 'w13', 'scale'): (72, 'f858ee4f10ad3947fe70b73f0dd1eb21d085aac7b20416a5ad895914479a603f', 15937198176, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '63', 'w13', 'weight'): (2304, 'f47b2c7549601a3211340903fe1dcfe050fbd0a2c33c575ab98802ba8b27f4f6', 8075765856, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '63', 'w13', 'scale'): (72, 'bef75cd1328d71da3230e60f9a2f49de13ed0bf2a48d42cb80be72939acb454e', 15937364064, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '64', 'w13', 'weight'): (2304, '253ade9f9166eb8396d37584b6499eeaf4f0bff4bf0076ee306f1986725e899a', 8081074272, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '64', 'w13', 'scale'): (72, '7381f2ca1546af1aa6a7bd2de73d3fc07182df94afb65e182a8a74b3b5441c79', 15937529952, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '65', 'w13', 'weight'): (2304, '7238abcdfc2cb2253bdd7c9cacf29a829347731ad624981acb522c2563da55cf', 8086382688, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '65', 'w13', 'scale'): (72, '0368f4da4d3df06847b116e3230a7ae219255268bc6e59d7a6f483afb8917f79', 15937695840, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '66', 'w13', 'weight'): (2304, '2022becf96597aeffafa6a025451f61c5ca6b0407520ff4e3273755f767f03d5', 8091691104, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '66', 'w13', 'scale'): (72, '0795c82638ed0ce77ab039a483cb46cb68708576ce027de3d78467cd0603bd86', 15937861728, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '67', 'w13', 'weight'): (2304, '1fedda2ba34b1d33d6f87d3a82500fa1e3a21da2116bbeefeaba5be8d839050b', 8096999520, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '67', 'w13', 'scale'): (72, '14db6cb3a1e4936976356308781033f0c6ba9046332c873dad338770a1df3e93', 15938027616, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '68', 'w13', 'weight'): (2304, 'e24a2db88cec8936a2a78369c04cb01874ef792500ffea18cd9d90fccedd7a1f', 8102307936, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '68', 'w13', 'scale'): (72, '8b6cf0ead540b1901362e7e2675b5e96a9b13d18f9d5252e3d6919b2877958f7', 15938193504, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '69', 'w13', 'weight'): (2304, 'fb0f1a392626f420ff54a3511b0426ee7e21530445241a9d40c88d639b450048', 8107616352, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '69', 'w13', 'scale'): (72, 'f50869f575bcbf70a85a9d75c83db4856eae249b8cb2323cab5186d1287eb46f', 15938359392, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '70', 'w13', 'weight'): (2304, '86bf9df63993770477079055b61bd8a2c4da0eaf0abbb6200903346f666e4298', 8112924768, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '70', 'w13', 'scale'): (72, '5249b96194b5dd9765375becba65005e786578018a01deed70e374e0ba88cfa8', 15938525280, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '71', 'w13', 'weight'): (2304, '3b9e13f54d6e0d230b71039c22579f7948474302dd172786dded5dcd68d30d25', 8118233184, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '71', 'w13', 'scale'): (72, 'b39f698830f393b78b24819f790782c98e462548b132fbf4866a9008dd197478', 15938691168, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '72', 'w13', 'weight'): (2304, '63b9637aea21b65a28db3cc22ca7a0ece7f2d22f932cef2579d58673c98b1a8e', 8123541600, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '72', 'w13', 'scale'): (72, '2b30b24bfe1b66c0e6bf340ea5dfa95eb263cdfe305740cbe4715be188624b8c', 15938857056, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '73', 'w13', 'weight'): (2304, 'cac91b0e3cbf2eab40b25c48102385bd1be3edc5e2a1308c964fdbb274d965e4', 8128850016, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '73', 'w13', 'scale'): (72, '1730730f50b819db0658a388e7393afe08fe9063de3c6e797034f42d4874f21c', 15939022944, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '74', 'w13', 'weight'): (2304, 'dd0d0341d55b1e8e5f942e79aa983197af03b59856fd4594d0dfed9b5de14c5f', 8134158432, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '74', 'w13', 'scale'): (72, '09307f4c39f304224f0c45c78cca0c9346029e50096baaaefa1bcb62183e5765', 15939188832, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '75', 'w13', 'weight'): (2304, '513229dcd054af2e117d2f7a3605ae14bb71678f1610640c28f2916f0d1d71be', 8139466848, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '75', 'w13', 'scale'): (72, '361207d78e5eefe487b82e894b3059625a1f2161342bf932604bf2ea854f9833', 15939354720, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '76', 'w13', 'weight'): (2304, '2557464a63acf2d3fa9d613291312175f1b5f7ec82e545ee9eeaa14ec537db7a', 8144775264, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '76', 'w13', 'scale'): (72, '13dca3b18edf775e57f66b572ea6baf9b6b4d43901af611e3229147eeed680f8', 15939520608, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '77', 'w13', 'weight'): (2304, '9721dd05495ed5e1c96be27253b59d175414b0ce365264516a8f94a9d6428ec5', 8150083680, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '77', 'w13', 'scale'): (72, '3a3b43d4a0cf349d3a45c17ccab635b523b7a7edd6be997135d7c5cd1578ce32', 15939686496, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '78', 'w13', 'weight'): (2304, 'd8bca362e42b6c8dc1c60b1c2c6731caf8306415517b751dda260e541c8a48a2', 8155392096, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '78', 'w13', 'scale'): (72, 'f5dcb9bccb4e1c5642fa396bcb1bf458ea0da4bb501b47382dcfa5d6fecd1768', 15939852384, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '79', 'w13', 'weight'): (2304, '5136075420238733d772adfb82591f3561163bafcf130eac97ce98d0ce1f5aac', 8160700512, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '79', 'w13', 'scale'): (72, 'a1b6ef6a8c979b4dd61230b222fd5a2e280738a20fc0a434cf6b08cc55de8538', 15940018272, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '80', 'w13', 'weight'): (2304, '0ed7a9df4082a19fcfd2f2e7bc7453c971ed363920d9afdd63098f8ecc7795f3', 8166008928, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '80', 'w13', 'scale'): (72, 'fffee671a98abde8b974a66278d3e0cbd254c40310463cad522bc55e220b7cb7', 15940184160, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '81', 'w13', 'weight'): (2304, '9278441d6c94dc957f0d5cd8676c3e681a524acb2932e9a252636e1da0610728', 8171317344, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '81', 'w13', 'scale'): (72, '6e33783868689b08dd48e38eb5d86d429705fcc81d55f071feee8c1e420f2332', 15940350048, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '82', 'w13', 'weight'): (2304, 'd96e68c55b9ae243831eb0e1d8c9bdee2c35cbca161be458e9ea3451665a0ae9', 8176625760, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '82', 'w13', 'scale'): (72, 'eced16c5cc1c9d0af3d889e81db7d235759927debb74facbf4c90b380cba281b', 15940515936, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '83', 'w13', 'weight'): (2304, '7031a2aa31ab19c1090d9a6548d9acf8d9eb9da45a2b057dd7aa44fbb8c83a7e', 8181934176, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '83', 'w13', 'scale'): (72, '39938261d8cc1826b3ec2498379547ccd8c9486eb1970d46a690deddb4334972', 15940681824, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '84', 'w13', 'weight'): (2304, '8b8978c888822efc1ec6aabc41bf6b03b016dc065c3d59aad9e5031e510f9a8d', 8187242592, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '84', 'w13', 'scale'): (72, 'b1aab1cfd334005204a7001a97a74be56ab35c5296b689cb72bbdad80e2e8e21', 15940847712, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '85', 'w13', 'weight'): (2304, 'ed07b02c3382a539e8a28f1f8261f143d7221ef3179cd0b02a3492058834b881', 8192551008, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '85', 'w13', 'scale'): (72, '240708c56e0dad02165d9630017f9466763a9deab0c5d15bf63374c8cd961dbe', 15941013600, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '86', 'w13', 'weight'): (2304, '6d8d704ba7ad52a4bfc3c926dd9a15bec7da1f8f5d4a27352bc9b2322dac39fd', 8197859424, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '86', 'w13', 'scale'): (72, '3d91e931e2df01bbd7e9dd0fa51186a54a73de486257d7b34352cf6e0dbea2c7', 15941179488, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '87', 'w13', 'weight'): (2304, 'af8645dc92e66934100297177d8622025dd7b50f6be47eeec3afcba023fce3da', 8203167840, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '87', 'w13', 'scale'): (72, 'e652f1d78436dd39888873fcff4f27456d8dffdfec426e9640dd3ecdc54207ed', 15941345376, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '88', 'w13', 'weight'): (2304, '9ad5e973956f0acb461def978cce85baeb6fc9f3a44fe9545fb58af50b73dc3d', 8208476256, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '88', 'w13', 'scale'): (72, 'd3f0fbf7f74a0c746e6a92acd206277718a0b88c84a1316cd1ecc94c9fc097f4', 15941511264, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '89', 'w13', 'weight'): (2304, '3a2b72bf7d3f84fccf9d9ab93a067d22944efcc7ec7f754a4522ab8f5e06866c', 8213784672, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '89', 'w13', 'scale'): (72, '35c4373c3c8f30bbd8fae291a7807eae1a9befeefb80dea762c9ab86c90e5c66', 15941677152, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '90', 'w13', 'weight'): (2304, '84c2e8cfcf1008dd62482b935348f09497d452f0e673e428589bd0facf2451bf', 8219093088, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '90', 'w13', 'scale'): (72, 'cfd3cf98a10f0daa6e9ac5ba5ba210acf48596ea8b301dd98cba7288e938f69e', 15941843040, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '91', 'w13', 'weight'): (2304, 'ebc40e6b638ef8ca070358263a0f8a66772b466d3eba2bdc9371921cdd80c187', 8224401504, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '91', 'w13', 'scale'): (72, '4ce7ad11b5f80e1c09ff32b7e82dbb9f6f30d0564271c1c4284f6e8805e09087', 15942008928, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '92', 'w13', 'weight'): (2304, 'f927ebc4f978077191bbd6af8458b91c63d3f274f8d8bbf7445da0494559069e', 8229709920, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '92', 'w13', 'scale'): (72, 'a0a9170f045d93754df19cf35186c96c9c3f99c99127cc0244ee07ba5b466a28', 15942174816, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '93', 'w13', 'weight'): (2304, '8776502e89b943121ab3478d76c0a681be7f6ad28ec742862978882ad9051e9a', 8235018336, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '93', 'w13', 'scale'): (72, '3ad3c20d18b17304655395e7b3abbfae43de1d2576262f33c6c89ec0b9aff601', 15942340704, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '94', 'w13', 'weight'): (2304, '9c4664da15a79ab8d7a17a052826c79e859e07f22732d4cdd398030f8f626df6', 8240326752, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '94', 'w13', 'scale'): (72, '9e34e8234bd7969307f4c446bfdbed7ef7a22fa17d3e5b7569d5bc1a403e823a', 15942506592, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '95', 'w13', 'weight'): (2304, '9d7bbff56b237df5894e073eb023ab8f4b45adb5a02fe95f62b133104c3db4a7', 8245635168, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '95', 'w13', 'scale'): (72, '4d16090d88fc0a3588b8958becd7ceae55c0386056a56b9d1148bf23587784f0', 15942672480, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '96', 'w13', 'weight'): (2304, '6698ceccd6a4ac2f32bc7756fdf2690d06c64f8df7e96a928d9e8fe0f9ceeae2', 8250943584, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '96', 'w13', 'scale'): (72, '23996e4ac044f0b60ad06ab233eaf59ababeae3cd4d949c12f503f9464e44bcf', 15942838368, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '97', 'w13', 'weight'): (2304, '327c26c3ffaf1180ecdd6f7b57c0afb458e1c60593e9ab96324748f08c235b9a', 8256252000, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '97', 'w13', 'scale'): (72, '7c773d110ad6354f22a92be99a01e5988e80761bc850755925cd6b9c5c7bc3dc', 15943004256, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '98', 'w13', 'weight'): (2304, '70c79b86132d1690706ad98c50c9eef6634692e0f5de85deb257d41e1873fea8', 8261560416, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '98', 'w13', 'scale'): (72, 'e7d9d81c5e48c0dab1e6e9e97f321b77ffbca69151b1d6917785046e351f428c', 15943170144, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '99', 'w13', 'weight'): (2304, 'ac4132a5efed7df7f373ae340e4acf259751cac4be83a1e6262665ed3a15f52e', 8266868832, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '99', 'w13', 'scale'): (72, '5c6fe16e57f3597cc33d4490135f646a928bb62bb401370a2eff24f81cd81ab8', 15943336032, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '100', 'w13', 'weight'): (2304, '68067e72730164b38eb180141144b2903dcd8b22653cc208623c3a73a6840489', 8272177248, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '100', 'w13', 'scale'): (72, '6126cab51f3290f20b88b0ec6cba086a6c7510e253e3e5aa39b9adf2640270d2', 15943501920, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '101', 'w13', 'weight'): (2304, 'c9d7a14bb60cd18b570188d9bf959d4659eea9942723b7522d3cc7b2f927ab32', 8277485664, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '101', 'w13', 'scale'): (72, '2b757d5832e0316c72a141b8ee91797e6017b63355a275db7e9766682cf07e25', 15943667808, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '102', 'w13', 'weight'): (2304, '04905952adf108d9983ccb98864cbcf25298fc83060003c0c705e802e79adac4', 8282794080, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '102', 'w13', 'scale'): (72, 'f2dd9a494fcfdfe530d52c5d434cd00f2da0e6a17f3f762d698576ae91ad701a', 15943833696, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '103', 'w13', 'weight'): (2304, 'e39043e61834a68e02062d485590d5eff24b95d50aa10ab6cd8c2624b2276809', 8288102496, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '103', 'w13', 'scale'): (72, '7cbd8688025a16ba6f1b5775796535af034ce3c83f057a4ff66ee638f70df870', 15943999584, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '104', 'w13', 'weight'): (2304, '150662cc1709574a5611c2afbb3888179863bbad72ea1570d38aef3c578992cf', 8293410912, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '104', 'w13', 'scale'): (72, '196ecae4175cac6ae1f51b66368eae193f1733be8a4879448e33b1644e7de509', 15944165472, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '105', 'w13', 'weight'): (2304, '5d8ba7be0dd4b249c5873b8c8e520b201d6c5020c3c4da0477033409751a98e3', 8298719328, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '105', 'w13', 'scale'): (72, '267315c6fe75c878df91b14535e82608477415747b8871f2c0facd4f6b20a238', 15944331360, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '106', 'w13', 'weight'): (2304, '19b97e1fc67f971736c907a995003c1da698cb9aa9d014285d4acdda51a4c5b7', 8304027744, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '106', 'w13', 'scale'): (72, 'e1882af60c4810be62657226e7d547755dc43c6fe64c5983d2249facc256f7ec', 15944497248, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '107', 'w13', 'weight'): (2304, 'cef46010c40c74e86b938c7f50c78d11f3391267e2739883f0595957621653db', 8309336160, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '107', 'w13', 'scale'): (72, '981a1c40754062762e9fc5e294b60d1479dcf4b70aaee50e36c4923e1cd2a337', 15944663136, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '108', 'w13', 'weight'): (2304, '10b0a944ce1d6614a8a6ecdd30a921f22c0863b95d7a7d37cae64b545ab39d77', 8314644576, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '108', 'w13', 'scale'): (72, '514eabfe9e4806e89ea3003b5477e6c49ee24d984bdbdf8f41180deb06d73bb3', 15944829024, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '109', 'w13', 'weight'): (2304, '0206883b8b9fe5f96650c44b539153f30500c0d72b951d478cd318c8eee7994e', 8319952992, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '109', 'w13', 'scale'): (72, '6e00e5b5de21555ca4b58c1e11e7b85dc66aca95d1340835c60bd60ad381cb3a', 15944994912, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '110', 'w13', 'weight'): (2304, '92e2d90f73b0c4ec387a947436bbeccb19c2cd48ec35edb70e5762683203db26', 8325261408, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '110', 'w13', 'scale'): (72, 'e2ffd94978649183f02d501d5a117eca513106934568899bf7f96c5ba802d4ea', 15945160800, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '111', 'w13', 'weight'): (2304, '720806f9047ddc959e94a672fd7dc1463273fcbace3db8482d8fb2a7e459a9f9', 8330569824, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '111', 'w13', 'scale'): (72, '8e9d205da7d034bbe5174497f11934b7444351c21672525694564d8a5d13a1d7', 15945326688, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '112', 'w13', 'weight'): (2304, 'c6ee45b12afc54fb1822770893a762584c5e0e9e9eb1cd5b850420e419230583', 8335878240, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '112', 'w13', 'scale'): (72, 'f2ea5d11cc135e0eb8623e995ae11204b5a0ad5e7985a9a9269234fe38ee4dfc', 15945492576, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '113', 'w13', 'weight'): (2304, '0aaed168f997e4fd8f72bd276fa462fc5260a65ab51694ea0f083bb39c7d20b3', 8341186656, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '113', 'w13', 'scale'): (72, '1224c83ef6a1546cdb2f1ffa382acc453f1d5924bf9f7653fcffa4680d0fc63b', 15945658464, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '114', 'w13', 'weight'): (2304, '31e5f592bce5f53a91919de9765f282b4361072f0c9b9531be73d47a40820637', 8346495072, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '114', 'w13', 'scale'): (72, '01762d34dae0408410a93d72788a474dbcc0143f76a761a608de3646ea126c45', 15945824352, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '115', 'w13', 'weight'): (2304, 'b8a0c6b5f00a7cc7e62791c1872741ebe40e3a18e7d0457b4657db1073e018ec', 8351803488, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '115', 'w13', 'scale'): (72, '22e3f918c82f48094fea34933c38d5177a33efa9fe5f8990d69cf8864e56e121', 15945990240, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '116', 'w13', 'weight'): (2304, '2ebdc1c1de4bb1073fbd1ffdce42a0885f7d962f5b4125491998900df3be49f9', 8357111904, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '116', 'w13', 'scale'): (72, 'ef2f39bb140e4d941aca2479726316aa577206b9965d79fd2171cc353470f577', 15946156128, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '117', 'w13', 'weight'): (2304, 'd6585d4db0536c42eb40563a1a2ca3ff097958b1bd55a534855ea5edaab3a34b', 8362420320, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '117', 'w13', 'scale'): (72, '128ad3d910e03d766817eb77ae6f213d4392048396c9699c89590bc5f799eb62', 15946322016, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '118', 'w13', 'weight'): (2304, '10e3cb9860a2dd31e95705788faee72f5b782bbe880829cd00c6e2a439224f9f', 8367728736, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '118', 'w13', 'scale'): (72, '322b5a3cfeb31a9f257db858be8476bf001bb5a71cb58b0df6f80a996bc4a749', 15946487904, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '119', 'w13', 'weight'): (2304, 'ba865c1384e778d2f2b9b26abd75e08f06580e6a732514da5c79594e6b49efa3', 8373037152, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '119', 'w13', 'scale'): (72, '7f12181ca99eabc0847d4212d2b3d9d8826ac9e9119d3c579e3d0074b36eac79', 15946653792, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '120', 'w13', 'weight'): (2304, 'a0bb0c5a8fe77f5febf33a58c8ebc4ef237826427aa511c129b51ba7315b43ce', 8378345568, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '120', 'w13', 'scale'): (72, '1e5a8e897bd5eacf4894e98a40742d58d7c3487c855fe7f9f88ff72a20735ba2', 15946819680, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '121', 'w13', 'weight'): (2304, 'e48c8ce676e18592486b7dd09be09740dd7cbdafed20eacd08e186fe62b56959', 8383653984, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '121', 'w13', 'scale'): (72, '096e79ff514aed47760c544fdaab5ede8649e96682367858fb514d4e25bb139f', 15946985568, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '122', 'w13', 'weight'): (2304, '27ec6a16990758f14c05d59d779c753fdb6ef37e849159ab0adb07644d5bc5ca', 8388962400, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '122', 'w13', 'scale'): (72, '46f2c2c2b3c6a99e0c5a01f0b9e68d182c8fc975566c289f9ed67af5760425d3', 15947151456, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '123', 'w13', 'weight'): (2304, 'a8387d4591c0e16ed99ab1f219b2b217b78893ee3b75b77d0ea153a4c29cd2c7', 8394270816, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '123', 'w13', 'scale'): (72, '808d93c7eca3c189be0eb17f6c178e6cf3416681f67abe42e31ef92a918fb19a', 15947317344, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '124', 'w13', 'weight'): (2304, 'f8fbca0f0f4d364f479b84644608c2d619e16ff7070a988b23161921dbf3266a', 8399579232, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '124', 'w13', 'scale'): (72, 'b5b0991e21e42c5daebaf62933f36541347ffdb50be98c52e56300b3bb48155f', 15947483232, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '125', 'w13', 'weight'): (2304, 'd283718451ce5c4066df2d9d334b9d4a9bf219da0424f0c663f1491a9cc012dd', 8404887648, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '125', 'w13', 'scale'): (72, 'c4ef1d3b951846a107cc6079176f7834d0e34a7d683f14082d0e0b8a3cf93ba0', 15947649120, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '126', 'w13', 'weight'): (2304, '16e7c6d7b2b3371544677ba78a2951c21db322845f42ad259cfc27b897693810', 8410196064, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '126', 'w13', 'scale'): (72, '7a26b69487be9aaa60bf374b4c8109af9eedf1c80a996853d71440997dba4e41', 15947815008, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '127', 'w13', 'weight'): (2304, '691cc9a4738a4d247ccdf40a642278708708bbb35b46df35051bc4c0640ce90e', 8415504480, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('23', '127', 'w13', 'scale'): (72, 'b0f97d7f685dd9681781dfc1f4f1f129674f60bd737b037d359a50b21a8cce51', 15947980896, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('23', '0', 'w2', 'weight'): (1152, '50623604e7a04eae0cc6e2f786d52762200541b54db46c110acaf622b1258d0e', 8420812896, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '0', 'w2', 'scale'): (36, '1d6df811ee510bfd48373bbd4287235f11b98413c6e0f659e4da0aff558eb91b', 15948146784, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '1', 'w2', 'weight'): (1152, 'a88fecde0add2497c91e0c7460c2a3f5f8e5ecfcc7129abef3fc262dd56c4dc7', 8423467104, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '1', 'w2', 'scale'): (36, '8987314925f5cf20b39233ead3d37b96fcd2d2f393e46e9bbb08928fa9f66d10', 15948229728, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '2', 'w2', 'weight'): (1152, '79bea8f4cbd60b74bea8e3ddeda73e3ced93e9967868ea88e52afc05427d18ee', 8426121312, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '2', 'w2', 'scale'): (36, '86153f3d1c43e572accbe24f2ddd6d6d2148a2747143a8b483465b0c8110ab20', 15948312672, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '3', 'w2', 'weight'): (1152, '9031a27854bdb5e68d0275a84cc240749504451d1e10f98440bc97e13b18a2e3', 8428775520, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '3', 'w2', 'scale'): (36, 'cc3f8ab13736e1d3756d72bcde8e88654fa6a30f5616d722f75249389007c212', 15948395616, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '4', 'w2', 'weight'): (1152, 'a43611f7fa626f7a158eb4a753a41a8693b5206288dbfb014905ab0f469aa5c7', 8431429728, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '4', 'w2', 'scale'): (36, '0247cf9174e07c8ae4b27d43abb9dd2da87163e7a069761a1b9d0df21c000a7b', 15948478560, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '5', 'w2', 'weight'): (1152, 'accfc80f0dd7e5c432fc663021c035865d566656b159ff45a16129aef8399eb1', 8434083936, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '5', 'w2', 'scale'): (36, '945c06d066e6bbadc29b43d540ba273c94434069dca92e7a34612702a645cc2c', 15948561504, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '6', 'w2', 'weight'): (1152, '0763597909bceb318c99e63bf4f9cac99f9eaca1cef331961ec7b8bffa5d2e8b', 8436738144, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '6', 'w2', 'scale'): (36, 'e9cd1a8818bd5e583add42794779066d4e85a08909aaeb32d345b2401530be68', 15948644448, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '7', 'w2', 'weight'): (1152, '2f06b4c888c44868bee49dd3e4bcf41d062540ab0a5ab6f4fca53df2e26c683d', 8439392352, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '7', 'w2', 'scale'): (36, 'b7bfd2124281aa9be7d33dbed5815bbd237df42b4c12c5b2cb1e250a503ca801', 15948727392, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '8', 'w2', 'weight'): (1152, 'f35b87247e9daa5d52cee4b02f1ee75a2037d2eeac5a79df126f44696ad081e1', 8442046560, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '8', 'w2', 'scale'): (36, 'd27fc40a2535a951d5dbbe336d7ebb58d3f987aa783deccdd873a6949ca05a86', 15948810336, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '9', 'w2', 'weight'): (1152, 'f8be4d1fdb3f30e9c99eeb0c7f0a1bcbf86391621ce4950946ea15a9ba102bba', 8444700768, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '9', 'w2', 'scale'): (36, 'fa5880bf22eba30cc4411b884f40a12a60b6bd9d918721488b210d9630c90ab9', 15948893280, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '10', 'w2', 'weight'): (1152, 'c8f839973b36044cbe797a56418bd7a9ca89e221e15cb60f64b5aef7731948f0', 8447354976, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '10', 'w2', 'scale'): (36, 'e0bafbe708957a87ef3236a2c9aded8afb79924bd9638277d3cb3362b5a190d2', 15948976224, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '11', 'w2', 'weight'): (1152, '440f7602c515ee618d168882ebec48baef73b1995148f211f89ea0f72777fc80', 8450009184, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '11', 'w2', 'scale'): (36, 'ee272b1483db01917462c44bbcea2d95ef8e4f19e2d5c0615713e356c72d2a50', 15949059168, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '12', 'w2', 'weight'): (1152, 'd440b082790b8945355c2500e44249c45b524d133ef9b9cef3343e2f2caed6da', 8452663392, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '12', 'w2', 'scale'): (36, '68428baf8b5c743deddd950a3f63eb7a16bcaa5083d17a9b3460f1b2e057a5a2', 15949142112, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '13', 'w2', 'weight'): (1152, '88c9eb0990e3c10b97bff6fc5faf35972c972dfbab6546ae954d3755a8227336', 8455317600, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '13', 'w2', 'scale'): (36, '042582f8bb31d21ddd014c4d39146da19eb32a38249adde6bc7c49e979703b2c', 15949225056, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '14', 'w2', 'weight'): (1152, 'cbc72e35320b63e2866d475afa00d99f31bee6e36231bfcbecc2f80e4c286b5a', 8457971808, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '14', 'w2', 'scale'): (36, '821e0af42e82f87cd96365f1cdb55d6707c40dd1ec39349b96875cb9a00ec2a9', 15949308000, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '15', 'w2', 'weight'): (1152, 'b5666fae555970aac4df650cca3f28ef223b5aa513808c049574ab5004ee6a88', 8460626016, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '15', 'w2', 'scale'): (36, 'ccff53b4d947454265f0abaedc3e638a9bdeccf205c2ad8c7b18632f9315fbe2', 15949390944, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '16', 'w2', 'weight'): (1152, 'f3b29d6fc45c001dd86797526236b951636b7c5142c43ef410b81b7b7d69c9a2', 8463280224, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '16', 'w2', 'scale'): (36, 'f3e2fcc4e2666d96c9d4352a2fb747667c2de35370d3ac96af1c9c9af5366959', 15949473888, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '17', 'w2', 'weight'): (1152, '36ee9f088a8ae24e4e648ecd5c29c6df6e64c6f7e94c50c32f774abae5e0e219', 8465934432, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '17', 'w2', 'scale'): (36, 'e1b7f015451d9c05c7ade43c7c10be4ea8b53fbcfd480c28653702415ca547b3', 15949556832, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '18', 'w2', 'weight'): (1152, '31c579d4a03df3cdc2fa177f6d787d897b625f4ea193d5248de23e95d1f894f1', 8468588640, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '18', 'w2', 'scale'): (36, '5703ddda975b4283beeb8f442980119ed3645188c58c8c8a9f7b296eddd77619', 15949639776, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '19', 'w2', 'weight'): (1152, '1bbf50f65c66ccbc16e22f0300e51560727e25c8a50720fbdf6a3ea2571d701c', 8471242848, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '19', 'w2', 'scale'): (36, 'f4caf2c02913407dc202f1e57b0219f4f37e19f5d6bcfe9fa5c098ba1e7a9736', 15949722720, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '20', 'w2', 'weight'): (1152, '5cbf1200138abe94e68c23946601da8b6a12487ef1d2f2f875965dea2cdf3e86', 8473897056, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '20', 'w2', 'scale'): (36, 'f9c630b1ca12428d97bef1d371928e1734ae9edf31a018b9178239b079effada', 15949805664, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '21', 'w2', 'weight'): (1152, '3f11bf4aedd1c91c7d9a9ce084af9c420680a263cb8da58b3ee2a12ae9dd2adf', 8476551264, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '21', 'w2', 'scale'): (36, '8fbb8dfb17e6f5b9900ce0ff999af8e9243d7de6aae85aa07741fc6ba9b4e3b2', 15949888608, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '22', 'w2', 'weight'): (1152, '172c89dcc811a3a7e0f5dd5749a25fd79692bf3655fc2475c5eb842a93cbfa8d', 8479205472, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '22', 'w2', 'scale'): (36, '358e7a427d7e0460d641706da8fc8c15baf8d1b78196fcd157ac6e26bbdd6534', 15949971552, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '23', 'w2', 'weight'): (1152, '5d379cbdffccbda69c94adbae4b41a2180f307607a1743adecd03597e8eba0f7', 8481859680, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '23', 'w2', 'scale'): (36, '3aeedb2f71a1cbbd96e35e89e9f2671e835c3cc5e2a21588163010a7f736c0d4', 15950054496, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '24', 'w2', 'weight'): (1152, '2aa948a72b1a9bfdb5c32c26ec285a8dd5b209dc1df59937bdb8deb2568d7227', 8484513888, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '24', 'w2', 'scale'): (36, '164350391c3e74833172a8f4880f068310668a187892bac48cbc25f1473567db', 15950137440, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '25', 'w2', 'weight'): (1152, '69fb194938f5e28e913a985669f411a377660db5a6e36f458c7a04656bc40d7a', 8487168096, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '25', 'w2', 'scale'): (36, 'a723afaad44bb96d32d8faca98f748e8118a602b3f50ac77e397eaa0e22754e6', 15950220384, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '26', 'w2', 'weight'): (1152, '6f58ee9ee91e263ae404532f5b3097b89c37a50257b376405d645a8117cef534', 8489822304, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '26', 'w2', 'scale'): (36, 'b29524a314b9f1403b5c73f03956b6bd7d4126c29d7e90d553dcaf82f625dd81', 15950303328, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '27', 'w2', 'weight'): (1152, '7326b4123025ada6bbc353c6d411bf12bc7fdff6621163af1cbe44dc8e89b5ac', 8492476512, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '27', 'w2', 'scale'): (36, '1f606acef4bd4f38850014be4c030d3d14ca5d9b794f153ecbf02cdd1f62b1f2', 15950386272, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '28', 'w2', 'weight'): (1152, '6be29c3280faa90a7bdd50e611e2ebc97e52f451e638f25d65c0957a23cfbfce', 8495130720, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '28', 'w2', 'scale'): (36, '403acd329f925dcfb2fc3fec3448817081b67e39e66db1236e6629b35027922e', 15950469216, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '29', 'w2', 'weight'): (1152, '2cc4489bf78814aec9e81cf9eb4b3c3860a15e51987f993b4bbb2c9a26d1cb0c', 8497784928, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '29', 'w2', 'scale'): (36, '919acf71d74a1b9137a339a0c329700860c3e62958f8fc0752853a08f52abf71', 15950552160, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '30', 'w2', 'weight'): (1152, 'f80346cfc6a1b73a60f294c88c88648505316776f463275b6168229228507c2c', 8500439136, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '30', 'w2', 'scale'): (36, '452578202f23f0592df8815e13f0fc8a3ab947b20f52ec68be943e5fab39f598', 15950635104, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '31', 'w2', 'weight'): (1152, '2a40d231f12b247f3054daa06029071006aca01274d2f55572a8c1b9c06e2185', 8503093344, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '31', 'w2', 'scale'): (36, '9b58cf9467ff3aa0948fc44fa7589d7c514cc674b00afcc6ce9f50ee6ce0d097', 15950718048, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '32', 'w2', 'weight'): (1152, '6ba1769efdd6d9eeb94cbd2b3165659a2b34ad77038bdc20f7b09617c91336b8', 8505747552, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '32', 'w2', 'scale'): (36, '32638629589cc217c4637038edf28aef118d16e29a102c98fedb9b71364bdbcb', 15950800992, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '33', 'w2', 'weight'): (1152, 'a78afd1022ebb14f56e2768a459870794eb412110627a8af9f1a4752d0552b06', 8508401760, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '33', 'w2', 'scale'): (36, '95e621c7d0d586f736f92b35bbb5b3e7f5c80f1428039546551af6d110e27da6', 15950883936, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '34', 'w2', 'weight'): (1152, 'e954614638936a040de2b0274c372611f8d0b681c24806d1b92e630ccf01c034', 8511055968, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '34', 'w2', 'scale'): (36, '7a2cd8359bdd51e22a721194a18e68366b898e17b66c7a4b301049989a3ec5cc', 15950966880, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '35', 'w2', 'weight'): (1152, '1aff341ce5d59d828b1e7ddca9de7f1c0ee03f07ef7085eddc3ae8f74006301a', 8513710176, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '35', 'w2', 'scale'): (36, '0ad820e0b58bc48a367c42fc4153a7d57410ae3e5e2958a631687871b3672992', 15951049824, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '36', 'w2', 'weight'): (1152, 'f01ee6d5ae2f742303a24eaf3f22efa22cd6569e0447123b673ee9ebdc7cbc61', 8516364384, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '36', 'w2', 'scale'): (36, 'f2bd8ddf9e435062d3323c322366a130bdec4b282bdf286d49bae79dfc578576', 15951132768, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '37', 'w2', 'weight'): (1152, '46303b05f6df7ee847973d1c006ed02622589b70c3dfe17cc0adfe643f854312', 8519018592, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '37', 'w2', 'scale'): (36, '7c56e51b437943c0a917d38d358ba93ffe7450ab6f0cd324cbb5d0cb8c32f933', 15951215712, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '38', 'w2', 'weight'): (1152, '9ebf8a6bfa8a00d642045092ae693b44326a69a18a810d008442536df26e0232', 8521672800, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '38', 'w2', 'scale'): (36, 'feac6dc4aeea188a2d62db6af6a40018c649a3d2525f28142f1f9fe53ee773cb', 15951298656, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '39', 'w2', 'weight'): (1152, '7bb24f1a5d2eae4dcd03f37309a4aeec2e6348b9a4ab6537c25e958eddd28feb', 8524327008, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '39', 'w2', 'scale'): (36, '9685083c721395e009274963bd61ef37b28d25fdec9a79fd32f5a596d90cc768', 15951381600, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '40', 'w2', 'weight'): (1152, '0ae2c134dda228237f7166a0511a7478af44727322c8c8334f96ba70620b4e89', 8526981216, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '40', 'w2', 'scale'): (36, 'c2d50236429cd0ae544008c1f51c28ce217dc7b161dd239b077a806af1ed9cb0', 15951464544, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '41', 'w2', 'weight'): (1152, '7ec2df2ebd98c890de4d14998f5457d5fc4fb20437b4682c16822b945e2aa4a1', 8529635424, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '41', 'w2', 'scale'): (36, '84a31b43b095ec7a611a8f8d6c97a146f59730106a2be4dc749a6b1e365dcb80', 15951547488, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '42', 'w2', 'weight'): (1152, '8737709d79af0162c2ab2e0200217e7ed050a973e1f3e58263bb401b4b0d76fd', 8532289632, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '42', 'w2', 'scale'): (36, '7d66950a97d0701a09c3fac03ffe999a7acd8ee3a3daec011dfff593849e8d87', 15951630432, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '43', 'w2', 'weight'): (1152, 'bd1c0094f5bbcaad1de9d0e0e3fa164199030b1ddb8a9c24af8738781545ed21', 8534943840, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '43', 'w2', 'scale'): (36, '54a855ecce34678b95374cfd45583e49c769e66646cde6113e413a457447e1e1', 15951713376, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '44', 'w2', 'weight'): (1152, '7586bd37c2a17bb8428313349913607ea278e2dbdd7f2f104e3bb3f0db565a1b', 8537598048, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '44', 'w2', 'scale'): (36, '47f0651f6b99d47258d52045659a3e85e426dba3ffdb164854615a0cfc71c7d5', 15951796320, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '45', 'w2', 'weight'): (1152, '35ab26bbe207dfe3a79985d62ccee0e0e4ea5f2bc33814ca71c801f3b5223ced', 8540252256, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '45', 'w2', 'scale'): (36, '60027c8150aba376f67892fc387a5c41e9057b00cdef00fd36d037c75fd2992f', 15951879264, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '46', 'w2', 'weight'): (1152, '1c6970964b02361a6e255819dc10cf7d9c462bd135d543ff7d6df1967eb30088', 8542906464, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '46', 'w2', 'scale'): (36, '476e9b981aae95c18528176c8b3655a2c2c57c4c0590a1be8cf1b5dbc8accc1e', 15951962208, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '47', 'w2', 'weight'): (1152, 'beb2995b61ce65b255174ba3bb67522d4c607f7efbb709559bfa2135421aa9eb', 8545560672, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '47', 'w2', 'scale'): (36, 'ec2ecdda26c663857710790d1e5bd9fc3c039f1e4e98180db5b623044aca9dbb', 15952045152, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '48', 'w2', 'weight'): (1152, '0f320a09a083ba7819be2dc4636fd2357529caf7f53337834e4e09dd3e483cb5', 8548214880, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '48', 'w2', 'scale'): (36, '13f6c2d2475f8e438ae6e7d8d6fd80922b139358fbce77416a51477ef6fde458', 15952128096, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '49', 'w2', 'weight'): (1152, 'ddfba54e8b1e6a1d66cba7071404299bfc4e354b7503afcd2e1385b33bfc8511', 8550869088, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '49', 'w2', 'scale'): (36, '228d13f345662255c584a7c157f92e6c3978415d953d3646f054cd23916fe27a', 15952211040, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '50', 'w2', 'weight'): (1152, '8f38e69931e72af156c66dd936562d0eb09b91930668ce37762ffd3406db3f75', 8553523296, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '50', 'w2', 'scale'): (36, 'f7ec41720b550dcb5790bbcee4103edbe93c58caacc4fe587054fca484224bd2', 15952293984, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '51', 'w2', 'weight'): (1152, '862881a9b86c12dbff4b47c3f3a292d9cbd7293d7da4a5a439ddaf999131d3a7', 8556177504, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '51', 'w2', 'scale'): (36, '911c075dcacf542b368b850632f0dff258250e8c4e1a4eb955d7c90b1f1ec583', 15952376928, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '52', 'w2', 'weight'): (1152, 'e47bbc87743c907be92e2ac036ef3bfa47921ea36e7e1ed0fa3f5a92759462c3', 8558831712, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '52', 'w2', 'scale'): (36, 'a591c9a1f92188e3a7c3c3eab0c4505cf11ef1775f7038f03452b89cd90cefaa', 15952459872, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '53', 'w2', 'weight'): (1152, '8a86c35203c31e053ac4013b228aca666e7cbdbfb90043cbff3237da53af5df3', 8561485920, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '53', 'w2', 'scale'): (36, 'ced5f64e1e44073288422800668e52a630cd0e621c40fa7867d281d1ad9ace8f', 15952542816, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '54', 'w2', 'weight'): (1152, '2617eddfef1c08c15a067d787205ac854942e85fb3acf0ee6d506095a760b6d0', 8564140128, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '54', 'w2', 'scale'): (36, '27b43cf2baabc33ccd699e72a654cb7b0fb9ce96c2b15af693076d80ceb9404c', 15952625760, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '55', 'w2', 'weight'): (1152, '6f0613d0cbbe95709aca40b58df86471c7d9b191a987a591c05f95d23661b915', 8566794336, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '55', 'w2', 'scale'): (36, '4ba66ff67bda95f04f9b493a69127ad4709b440caddc0555d12c2def66adf422', 15952708704, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '56', 'w2', 'weight'): (1152, '5c4a59b54bd34def3aedd215a8f20d49845f7c8e48afc81caa1d8375efd44a56', 8569448544, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '56', 'w2', 'scale'): (36, 'c7a671583ec38ae61e98b254fde3df6212381f090267038af02d8413cd32444d', 15952791648, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '57', 'w2', 'weight'): (1152, 'e5413804742e63ece6f1b9f124867c692fd1c025ac3a49fd3e8b9b978f521381', 8572102752, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '57', 'w2', 'scale'): (36, '019faee1702de826e6db0bf05abf2f0527895f410e94ce066158233de9ad9c93', 15952874592, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '58', 'w2', 'weight'): (1152, '051a490848b6e1cc63e6144afd4ebd08c16d3da6984f692df788c9cb515a2427', 8574756960, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '58', 'w2', 'scale'): (36, '77c8ffbf9e34fc064eb446b7d9afda869bf6f20dc135b8412e95cccc3fb0f360', 15952957536, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '59', 'w2', 'weight'): (1152, 'a01abd6334e72b6c2b5776357329e132e6675c30b9ac85c9c8a0b1fcfa1a48f1', 8577411168, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '59', 'w2', 'scale'): (36, '6c1a97f91c9e8fa6de771e9825a42236511dcf20e4fe469e7a0a6c07b6b08426', 15953040480, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '60', 'w2', 'weight'): (1152, 'e3547096b11be5d9152875659bc5b513fa340ab9b837b9b8d9fbb78e207a5ff5', 8580065376, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '60', 'w2', 'scale'): (36, '4bb6714304651e34ee385263d71595d826b195afd952b9a7e490118c13c90e81', 15953123424, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '61', 'w2', 'weight'): (1152, '133461b5532530024f065c425646b89682097114567804375240b982e5fbeea3', 8582719584, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '61', 'w2', 'scale'): (36, 'c90fc79f69a93380749973cb9b6af40834ce033678b910471d0f17413363fc34', 15953206368, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '62', 'w2', 'weight'): (1152, '544dbc2e9952df1bfdc4f760c0f85f8d2e867ede5a52584074e77d42e2b483d0', 8585373792, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '62', 'w2', 'scale'): (36, '6de935e347b32348894eb5e1245925a1f969ca2de5092a478b03241c1a4e16c1', 15953289312, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '63', 'w2', 'weight'): (1152, '01927c274dfe40891b6a45e3606c66fb2b867bdca3bfa1e1aef101016327a1c2', 8588028000, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '63', 'w2', 'scale'): (36, 'fd0389f5d809a44d8434868ae376b8ae6903312773a2db574085decbbf4aa67c', 15953372256, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '64', 'w2', 'weight'): (1152, '907405a1eae1dab7e838c84059d71783fc1a02163ff96991801018a590a53a9a', 8590682208, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '64', 'w2', 'scale'): (36, '20d8e1dfa59837b121524d7b92f376ee252229b9c64b96aaacd5e053cf7296a8', 15953455200, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '65', 'w2', 'weight'): (1152, '5764236d9201f07915ed94bbf42bac316370d09431250c73339a5be970d69a26', 8593336416, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '65', 'w2', 'scale'): (36, '5fdc30efaa7c53e06fa209cafb6a85ff19bb9ca9aafe4b68d028556132a6711e', 15953538144, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '66', 'w2', 'weight'): (1152, '8535d202bead02241ed9cb04b853d57fa78df7d0531d15bfe6e9243dcf39be66', 8595990624, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '66', 'w2', 'scale'): (36, '208b2bf1ea5501b5d85c32f10fe542bd36f31f4ecc3998aff713c3cdb8f07e97', 15953621088, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '67', 'w2', 'weight'): (1152, 'eaefbe0444120f40cd0af876d7ea732996d13fd8f9570ccd103c00089b62e31d', 8598644832, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '67', 'w2', 'scale'): (36, 'effc420b08c1208ab50fe32373e56b7ce9f5c16c91d7a5a4131aedb985ea93ca', 15953704032, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '68', 'w2', 'weight'): (1152, 'c6b5facbd75841f9a02305d916ddc08c83a073f8abee1e1c6966a13c54307d72', 8601299040, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '68', 'w2', 'scale'): (36, '27208f891c582a686155cc2607f44070ae0d469670fec5df032382583353653d', 15953786976, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '69', 'w2', 'weight'): (1152, '34231ef0cbe963ab85191d39c6ace42db273abeb4b12e8034d6e628074e06b88', 8603953248, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '69', 'w2', 'scale'): (36, '8174528445fb5b96efa25a5f68a3ea57703792e01b5df4aa54d3ac0ddb211f66', 15953869920, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '70', 'w2', 'weight'): (1152, '2a385aec60b13ac24377c375b394d4ad896c4879910cb2d1ebec9593e401fbe8', 8606607456, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '70', 'w2', 'scale'): (36, '7f248d6605945a67c631b3da8423798ce417a163ffc7ebd2c1065f6007d052f8', 15953952864, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '71', 'w2', 'weight'): (1152, 'ec170b26b767e716665841ca997bb52256b4060a0f7c0311f69c403fdd2c94c2', 8609261664, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '71', 'w2', 'scale'): (36, '1f0c76a72fb184e6b4b1d650c655e59b1aedfbd853b100c2613f5c1278696004', 15954035808, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '72', 'w2', 'weight'): (1152, '5d98b711fbbe012377a4ad8fab7d3da133c40bd7b88b25d87c40b0b8fb7390d4', 8611915872, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '72', 'w2', 'scale'): (36, '68b2acd51dbfbd526118e2ee08433a9c7c032689f75d976e6a012627ac0043f8', 15954118752, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '73', 'w2', 'weight'): (1152, '4c543794cc67468f07a9926682338e91593c9b2617097391bd649f2b44d8760f', 8614570080, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '73', 'w2', 'scale'): (36, '59ef86d304fbb87d099c1ab77c64957723e50c0bdd8e1d4710675475c6548682', 15954201696, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '74', 'w2', 'weight'): (1152, '664052e77085187df95be69c5434837ea8184e61a01ad314203e66fd243d7db2', 8617224288, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '74', 'w2', 'scale'): (36, 'd94e850c27f01a72e8c48acebe8e05cfe2b42492d292ddeedd91eb3c30f59e78', 15954284640, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '75', 'w2', 'weight'): (1152, '8abd1e7328933fbb2cc718026e7839bea6c09e02779e2868361b0e61e63e0659', 8619878496, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '75', 'w2', 'scale'): (36, '4615db700a9c93e948f378953ad1d5aa1d0121babd303c5ad2ba5e9728823465', 15954367584, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '76', 'w2', 'weight'): (1152, '9bf6be1d0ddcd3e09d0cd1273d372772071da60e26cefb6635410fc268ea2c82', 8622532704, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '76', 'w2', 'scale'): (36, '365aae69bd7e0f63b1931350cd7add21f336cb40d090ba479836fc774ae83afc', 15954450528, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '77', 'w2', 'weight'): (1152, 'acfcc83eb05d3873b8a735b785bfd2e51427f2668a1bbe54b1f48956740c657a', 8625186912, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '77', 'w2', 'scale'): (36, 'b45c912ba39c8a190dd0ffe1cee083707e93c20c4ce2cdd5d88415ba9166c72b', 15954533472, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '78', 'w2', 'weight'): (1152, '3b5c6f7f72ef96db77c7671bdbb2b4164c0937f14db2215e5a8b2fce0798f10c', 8627841120, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '78', 'w2', 'scale'): (36, 'ce9eaa900fca89f58af5aa14e29b4ba4e47c64e56e5fd3763efd42d653c94a4a', 15954616416, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '79', 'w2', 'weight'): (1152, '7aae801a4aa65ada7e779691ad6d9c4dbbadd030f4fed75f895ce7dc5b154199', 8630495328, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '79', 'w2', 'scale'): (36, '4825dbb8485a10c856b8ca2b5c30600c60955d9ec2f45628136d04ea55e14f96', 15954699360, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '80', 'w2', 'weight'): (1152, 'bd331c10e1f7e5ab1bd4eb4f1678720bb07cde02280abfadb9f3866269f2cf6b', 8633149536, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '80', 'w2', 'scale'): (36, 'fd2bcf9cce5e9df4fc2f5a634471fc32731360987b8802dcfcc65e83fe25dfaf', 15954782304, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '81', 'w2', 'weight'): (1152, '70c5c102bf3582f428490f3bffe484ca949525547c46af9dc06880cc2750a1f0', 8635803744, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '81', 'w2', 'scale'): (36, '450be62cf1cb90ece35142172907ab066f285d1948a8ccdf6fb6a92bfb7b8785', 15954865248, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '82', 'w2', 'weight'): (1152, 'd9d4f3b86de3e6c66995acb37a3cdeeb8270e8f4532f7a8d4be81abcea3729ce', 8638457952, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '82', 'w2', 'scale'): (36, 'ec04793d8ff908172423ff72bae234edcf3acb2329f93af5141a43cc70e84da3', 15954948192, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '83', 'w2', 'weight'): (1152, '5e2c0bcd1e177ad267f4c75f8584a86286e438616bdfb1ab45c111dcc268edf7', 8641112160, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '83', 'w2', 'scale'): (36, '79b69073eb459fc4466faadaaf8a4ce7a7213b5af90ca4db158db54350f73dc8', 15955031136, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '84', 'w2', 'weight'): (1152, '67ac31e1b98832d57877395b789204fc6c1b38f325b766f257dc6902c5da5416', 8643766368, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '84', 'w2', 'scale'): (36, '9358a2b1cc6beb8db8510c51ce35b2528dc32e2ebee49b09fcae2880f2338f0a', 15955114080, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '85', 'w2', 'weight'): (1152, 'c279afc8537e6a3c3287c7a27df7591d1c7237f7584db92d281040c323c966eb', 8646420576, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '85', 'w2', 'scale'): (36, '152d98f90a0deb334e1701a38bbb5b9e5b909a7c6e30a819f9ce98a6818ce2f5', 15955197024, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '86', 'w2', 'weight'): (1152, '797a99aa51504cc28fc8a4ffe97ca311eab2d2375c4aa083f99061ad6e516ee5', 8649074784, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '86', 'w2', 'scale'): (36, 'd1e9271fefd6d8243d2a880243f4b1eb80afb0563099aea05292f8f625c911c7', 15955279968, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '87', 'w2', 'weight'): (1152, 'b4b09e829d0091269a5891506dd094ef93a82048fe6070d0ed661442bdb1547f', 8651728992, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '87', 'w2', 'scale'): (36, '9557d4ba48a8d1bdd6cb544e16da032b102650dbd9aef8f9767d08dbe3e101d6', 15955362912, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '88', 'w2', 'weight'): (1152, 'b1cbd6ed550f3d87281c57626f6264b1f9dc04fa1dc7667eadeb38406fb392a6', 8654383200, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '88', 'w2', 'scale'): (36, '88fca87399fde5d02e7b2051d74a4f1f7c172c2ac8c57e9417dc608b65ae5b27', 15955445856, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '89', 'w2', 'weight'): (1152, '988443934d33f90839792076c2e031347350cab55b1a71b15f446743fb64b654', 8657037408, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '89', 'w2', 'scale'): (36, 'de3b4576d43025c5512c898523f1d704f53947debc2d04beba9164eef45275df', 15955528800, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '90', 'w2', 'weight'): (1152, '8f2cc530b3de71d3842a46a17587b90e001e21879e47e7ea0948a2c4fd2a2ab1', 8659691616, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '90', 'w2', 'scale'): (36, '1e746b55394df84df1c515e5e2d479e9d04179ead9803aed3ce1f8ca15eff3a9', 15955611744, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '91', 'w2', 'weight'): (1152, '80491526f5c34b57db56e84c9a3691fa8aee959de44fcdc9d23004f7d28cc56f', 8662345824, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '91', 'w2', 'scale'): (36, 'e9fbe7275045d0fe152be1ad40ce1360ce6f244e7df214c67de170acf70aba6a', 15955694688, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '92', 'w2', 'weight'): (1152, '8d91c08a297fce6bb57e5da3af7ae4b8e1e92b9a1acf322227c9ad4e50087d84', 8665000032, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '92', 'w2', 'scale'): (36, '60fc0aa2343c20fe234ef9a354e95b4e9e075a90c3e8ebae5c9191e36a6579bb', 15955777632, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '93', 'w2', 'weight'): (1152, 'd3afa07f5fd14aedd332ef86c122c156abf5329c6da5ab2c16333e41a508b9d5', 8667654240, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '93', 'w2', 'scale'): (36, '6ce98fc71507f3f2c87fcfe72c12cbfd0f3ec53e274dae1c36fc9ec06ea00378', 15955860576, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '94', 'w2', 'weight'): (1152, '6dcdeb5fcf4de7b5dcd15f083d43157fce6fd43588b92bd97b271d73ad65a262', 8670308448, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '94', 'w2', 'scale'): (36, '466f248b92e0a9343abf96d268bb6c1ee25f43334dd75da903c32c86008f652f', 15955943520, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '95', 'w2', 'weight'): (1152, '9d156986bedd0296767581e37ad48a2ad3f184ea5963a789616ab5bd2cf9072e', 8672962656, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '95', 'w2', 'scale'): (36, '29ad7e7c1e530aa09bd5a080baf1bd42a27b344ba6b366ef4f40c48079e971d4', 15956026464, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '96', 'w2', 'weight'): (1152, '9b96270c2095e0ecc504fddd0113d6ba6d512376c0ba5d84157104ec51109db3', 8675616864, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '96', 'w2', 'scale'): (36, 'c0641382981a2e0f627880056c4bf1a73fa56133a43bdea970a6e1f7b51f24cb', 15956109408, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '97', 'w2', 'weight'): (1152, 'd0a5966a1ea17b48f05a2caac93e7b3e5877e9020db1993b6876e2e5f8cf38d2', 8678271072, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '97', 'w2', 'scale'): (36, '6337cd723bb86e7271c29d128ef227e4e2a7fc6a8d8caccafe121406f8306d78', 15956192352, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '98', 'w2', 'weight'): (1152, '24d3c4318b8b1ba5026e234fb37c722be957027830b54abec607e1a46165cd38', 8680925280, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '98', 'w2', 'scale'): (36, '8cb41d10ab6ae822149942845c620decfd3ea2b5fa8b16974ca61cc8814d885a', 15956275296, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '99', 'w2', 'weight'): (1152, 'a77ee4387541b6a16ea589a3ce4f621320e67513ecbaecf2061bd42001a5b77a', 8683579488, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '99', 'w2', 'scale'): (36, 'e8032d227728fd24a06549a8f5a031218887d14f0a7bd60ce1f099145256c7f5', 15956358240, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '100', 'w2', 'weight'): (1152, '70619efa1aa721d5d0e597e137326c2c6ad5887a5e156ef031163299fbc7a051', 8686233696, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '100', 'w2', 'scale'): (36, '77746b45cb8b0e29b2f27dd2af44e9ec71d2a68df2ecedf1bba922b7e73ff6b2', 15956441184, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '101', 'w2', 'weight'): (1152, '2fc69cacb0346a9e78888745fb1d978b3c83e3fdea22e33dc29364a74ab80e87', 8688887904, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '101', 'w2', 'scale'): (36, 'f508dc21306d659b3c7f09c3b94a0665173400fcd56ef13f7e3913b3f580e8e8', 15956524128, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '102', 'w2', 'weight'): (1152, '401eb23522e70ef2ce868ddae9fc41dbd54a60da675d868f831e5da9fd90d49d', 8691542112, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '102', 'w2', 'scale'): (36, '40f1db11b0fbd172f4a4cb02853a03c064adcaeff5cca1daedba52193538e99d', 15956607072, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '103', 'w2', 'weight'): (1152, 'e2d89074333b5d179e1faa41521cd6f7fa9123a935a07f9130149678a4ab025e', 8694196320, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '103', 'w2', 'scale'): (36, 'cea959c8d09c714dc184c643677729a7b55ae7bd06f0953d9c9a59c605eea41c', 15956690016, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '104', 'w2', 'weight'): (1152, 'c371be8a8f214a9ded38b3fed62b25421446d8819e1773e4fd3ae2a3e8e84d66', 8696850528, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '104', 'w2', 'scale'): (36, '1d7de24829726537963297a7b4701880decf31f148913b477fea9bcd2c693480', 15956772960, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '105', 'w2', 'weight'): (1152, 'acd7f08092fc9f03521e159ce4375bcdd77bbd25a1f9efcd76bd60764354364b', 8699504736, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '105', 'w2', 'scale'): (36, '90f98f5a7ed24cc55f38d9257b6120966ba5889e198f2b287fb05bd42a20a55b', 15956855904, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '106', 'w2', 'weight'): (1152, '753353280969ec2c0fbb767ff4bbae831d6d86662da81dbe04f2c7a41e140d9b', 8702158944, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '106', 'w2', 'scale'): (36, 'e33746f48bfee834c7f3d6b69267339244144b42e7577277ad155c2e323e16a9', 15956938848, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '107', 'w2', 'weight'): (1152, '7d75c91aad7c16de9db2109b1d66955a205419060d86377e33158b2d15be2962', 8704813152, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '107', 'w2', 'scale'): (36, '956455fca66b2102ddf534870d80b07164045296eda7074ec58429b6facf7645', 15957021792, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '108', 'w2', 'weight'): (1152, 'f0083094a3add9021a16cc67854954d381ba75e4f935659db18c76879dd047d3', 8707467360, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '108', 'w2', 'scale'): (36, '90b455801198fedd92c01f7227a053fbd703fb8c19c23ec6a5f333d8bdfc26d8', 15957104736, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '109', 'w2', 'weight'): (1152, 'd6683d7b8a2ee4a26caee3355c2b9806c47e3911e347e571c826e8b720a79d91', 8710121568, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '109', 'w2', 'scale'): (36, '85b2ac19966c5d34f6f2f5e8e6db1cd3180591cd9c04dbd5e3444bddcae3fc6f', 15957187680, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '110', 'w2', 'weight'): (1152, '1e11ab48b97871761cc8db29274187734b25eb561b11eb9ba3835b80e143dba4', 8712775776, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '110', 'w2', 'scale'): (36, '03ad04115c6e08be0038c21612bc425b6060ddc24e3016ff52651a032c146079', 15957270624, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '111', 'w2', 'weight'): (1152, 'd35cc46b619bf137678529e57df9aa1721769d8fed49196d7587774761acaafe', 8715429984, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '111', 'w2', 'scale'): (36, 'b9ada92753ce728202c68003f1f99690c76213199753f9e23437784f6f5f0597', 15957353568, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '112', 'w2', 'weight'): (1152, '3b81b6e9781e6fd391dece8c34d5cf5ae6795a4af6ed492819df9756b48aa5e8', 8718084192, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '112', 'w2', 'scale'): (36, 'd68c24c10a811fa253c4da3cd8f614458c996f9a2ceab77e09193c5cc20a462c', 15957436512, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '113', 'w2', 'weight'): (1152, 'b0e90a1e0cd10296ec98dd1927ecc018d0d1381c9a86e974a2e93ddd64f1d78b', 8720738400, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '113', 'w2', 'scale'): (36, '97fecc54361c9f08da32bba983713f23af5ef0d2c555272a8ec5325eaba1143d', 15957519456, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '114', 'w2', 'weight'): (1152, '7116fdb3af86529a7ebe23552c7c8c41950856f5353b72e94283a6fabc0aec54', 8723392608, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '114', 'w2', 'scale'): (36, '200468e2269f8f1523328e703736aa61876c7b46673dabf5e92fbc6278c15847', 15957602400, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '115', 'w2', 'weight'): (1152, 'ed4cd65356d02a7403d5f7d69e449995fe543bbecdeb32a4a82e79e7f05a15f3', 8726046816, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '115', 'w2', 'scale'): (36, '43025b409a5482bc1b2ac125954b20ab8e05c9747b803d65a8c821378cc309e3', 15957685344, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '116', 'w2', 'weight'): (1152, 'be2e7a2da9e733fc01ca3cbfd7c492e65aee5238d47cfa5a310bdf9b3f8007e1', 8728701024, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '116', 'w2', 'scale'): (36, '614b87242eeb5781353798402830f3674a7163570bf7da86161395aa0b99a0cf', 15957768288, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '117', 'w2', 'weight'): (1152, '3dd04f070e54f8a15f784dcaedb7848b57c2cbffea5f42e4d9de6f3327219aa2', 8731355232, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '117', 'w2', 'scale'): (36, 'e3bb5c6425735583a7c0d679b03c482451c2a54ee80469d251cd8785b1ecb145', 15957851232, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '118', 'w2', 'weight'): (1152, '68ed18549c2860762b13f3c001d1d647f50e1803fb027587093137b587838a64', 8734009440, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '118', 'w2', 'scale'): (36, '968d42b8b7009da203a184bd56a3c5e9644a8cb29e4ebece0bbbf14a26c79dcf', 15957934176, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '119', 'w2', 'weight'): (1152, '55e9d162fcb00475e4f2cf4f0fa036ae065119b86c72e92b3e4f18f7eb3bb4b2', 8736663648, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '119', 'w2', 'scale'): (36, '42fe99da8b2005c8870cd3674931699fe6b052746a693f60cef75f5f0b414e8c', 15958017120, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '120', 'w2', 'weight'): (1152, 'ac6abd5704b938681833ba3235617121abd93b391e08ffec2de0f4f7a27ccf51', 8739317856, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '120', 'w2', 'scale'): (36, 'c0ecc841bc140ab323562540e494b63b30d407e7cb15a18f62123a773888bd2f', 15958100064, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '121', 'w2', 'weight'): (1152, 'fe241648787bd9e2ff889a4c4fb95ef93c701fa1b355a934045ff8f545dc2eb0', 8741972064, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '121', 'w2', 'scale'): (36, 'e392e7c325b3e95e47816064bffe9cedd2c0a697234ff7234218dc946f542508', 15958183008, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '122', 'w2', 'weight'): (1152, '306a1ac5957bb344b4f96e3b80f9dda0bf2a81a8be5ac0df3a1d65209e069f1f', 8744626272, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '122', 'w2', 'scale'): (36, '1ffb804b8981f95689df20b41ea32e1858b84d8fa2f5c5c92f110b5c6699d2b3', 15958265952, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '123', 'w2', 'weight'): (1152, 'dfe249c3e5e0fa014e241a6f20dc5fdb7eccf2e945e0497f4ea1874aba1be3d9', 8747280480, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '123', 'w2', 'scale'): (36, 'f272a1cf6161bce24bc31777ae5cc9cc5ece9fa8ea899192282524cebf1af6f2', 15958348896, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '124', 'w2', 'weight'): (1152, '1b21b1b4ce03d8ea916fb82ca3f656cabf55ce195463c24e1b66e49e9778c586', 8749934688, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '124', 'w2', 'scale'): (36, 'efaa70c7fd781d095876ed35970d7ddeaf8b5ebd93599c8bdf724e2aea842e94', 15958431840, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '125', 'w2', 'weight'): (1152, '018ee89d280f656b869b113573367125fc0d8fd01bb0b9c1a1e0f95584408d68', 8752588896, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '125', 'w2', 'scale'): (36, 'eaf660368bbecc84700da00ad56f443078ea086958a09857519521d4eb88fd1f', 15958514784, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '126', 'w2', 'weight'): (1152, 'd4b486e09eb82fb8194a86b52b21a78a2aa6c76adcf9fdf85a2bddb768f1a903', 8755243104, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '126', 'w2', 'scale'): (36, '7863371d0502ad734e7656b6c2f75c06b78ed27119c1f227991587f15f1e86d8', 15958597728, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('23', '127', 'w2', 'weight'): (1152, '0f3d5c3710c8e43142bd0188cc14d6eab1474ff3416f479465a5f75f721ed558', 8757897312, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('23', '127', 'w2', 'scale'): (36, '4b0a83e0cc66bc8ea984141a4a4a2d9ad7760f202cd2e9c85105328fc3ea90bf', 15958680672, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
}

FROZEN_OUTPUTS = {
    ('20', '0', 'w13'): ((1, 2304), 'ef79d36d1c35be9365d40b4c06ff31faa0cf212c83532a9ae65e3794401b3485', 2304, True),
    ('20', '1', 'w13'): ((1, 2304), 'c10116bcc445270abe88ab772ad44338102edfc8cc1860ce9c0c1e4de937723f', 2304, True),
    ('20', '2', 'w13'): ((1, 2304), 'f3552ea191b39fad5e8b0a9e5981ebc064d610ef01c77bbc7c9960a7f5296d30', 2304, True),
    ('20', '3', 'w13'): ((1, 2304), '7887ac4a71323fa27f839e5c135509ea0dd58342f08c7df0b9a88fa2426bfbf6', 2304, True),
    ('20', '4', 'w13'): ((1, 2304), '450554119bf6f116dba3152d090a22fbc9a14dde3ee940b36bc720efabc6560f', 2304, True),
    ('20', '5', 'w13'): ((1, 2304), '3475ec6c873e3e3002c517403c3c3196233cc479b0768a17af829afa369f5a70', 2304, True),
    ('20', '6', 'w13'): ((1, 2304), '0a94b192e8f93c24ea884ce1f60314145ebec29394f7de8186c250b36cad91ef', 2304, True),
    ('20', '7', 'w13'): ((1, 2304), '8c92ded6b0820620f54bab65bae535042706aefb6f2aeb9a83ceec5d47547799', 2304, True),
    ('20', '8', 'w13'): ((1, 2304), '14ab2f0a9220ebe01c7e9626383a2c80096861614b0a38bb9ed23b6d750f8735', 2304, True),
    ('20', '9', 'w13'): ((1, 2304), '308a4c9924e70695e5349d59a5fad1142228139297a16f2362150d9c60c81a57', 2304, True),
    ('20', '10', 'w13'): ((1, 2304), 'b9d3faefba7f7d12636758dc731ad9090a49402677601353050e6d8de2789c48', 2304, True),
    ('20', '11', 'w13'): ((1, 2304), '50d4b05074dc2d1d0279219f4be0cc4f9527093a8a9495ca1257373d3feecf55', 2304, True),
    ('20', '12', 'w13'): ((1, 2304), 'ea2495219cffd20872f15feece1fb46374f68a5798a21b17bbf9bbfe0148b44f', 2304, True),
    ('20', '13', 'w13'): ((1, 2304), 'e69d3c7ac6193e6f1018c127e551ea1f33b57b3df6e6656b993618825eff434b', 2304, True),
    ('20', '14', 'w13'): ((1, 2304), '5f242d0ea02fec53cb2e2ed6b2dc7b8554a38ac7f627b77c31a6080bd9a1330e', 2304, True),
    ('20', '15', 'w13'): ((1, 2304), '7095def51f973038367a7a5bedc60fe4a9508542a4a5cbb9f7873d6024954a26', 2304, True),
    ('20', '16', 'w13'): ((1, 2304), '714d964ff12014d23651b554d6f6d2b8210940fae90a68b34bf5066d0c2242a4', 2304, True),
    ('20', '17', 'w13'): ((1, 2304), 'e40af1580f7911b30c3f679a64e793fceacb4ab0fdcc3fda56bfdb2e012a3c48', 2304, True),
    ('20', '18', 'w13'): ((1, 2304), '009c70fb24dafeff85243c65d0c9c5f09384794f673b3ed33dbf428fda1fde77', 2304, True),
    ('20', '19', 'w13'): ((1, 2304), '720cfaa61213f889cc225b6981883d30205cfb730a8f21339eee60530d47e98d', 2304, True),
    ('20', '20', 'w13'): ((1, 2304), '8da790d28db2beea6a49e18b0d35a99cede5919b71955970db7bf1e2ef22a922', 2304, True),
    ('20', '21', 'w13'): ((1, 2304), '51c0f25135ef3f717f4ee1f1b3148be3f5ec129d3728be4438b9918af019052e', 2304, True),
    ('20', '22', 'w13'): ((1, 2304), '26fa3afdf61456a5dfa410a5beed621536558f644c302c55bd75a7ef6d17c676', 2304, True),
    ('20', '23', 'w13'): ((1, 2304), '25638280256a2d065a325e4e53072e9a9dd099fb277375f9aefe6e3383cadef3', 2304, True),
    ('20', '24', 'w13'): ((1, 2304), '3a9de9b35c6d228283277d19f10ae998ff9082b94eb25331e52c4aa4649fe311', 2304, True),
    ('20', '25', 'w13'): ((1, 2304), '3a5332541e6df89cd781a267d4275bc0169582935a103c1aa8a7b7891c22841a', 2304, True),
    ('20', '26', 'w13'): ((1, 2304), 'c86f50db41c39b38dc39fda875db9735526425751455451a65baf2aaf235ad40', 2304, True),
    ('20', '27', 'w13'): ((1, 2304), '4b2d9892b0271f6cc6e25bb291512f5f367e10be7daf00ef2cb794d348e2459c', 2304, True),
    ('20', '28', 'w13'): ((1, 2304), '8cc94d15458774c3d226579d68e18b78e135db49d29b3b366e58c89ada0c0a52', 2304, True),
    ('20', '29', 'w13'): ((1, 2304), '6a970127a2297e58e8c42c2abef68a737e4d5a0847e0a23aadb54ab84d46eca2', 2304, True),
    ('20', '30', 'w13'): ((1, 2304), 'd5dd1ca1b77c368209077ac9dfa099c5f8f7246fca3a9c89adfa3ffc53839ca3', 2304, True),
    ('20', '31', 'w13'): ((1, 2304), '50a8944f9a4e482401acb1a37266ad9e950558e73b7d8c6ea4aacf135e5fc666', 2304, True),
    ('20', '32', 'w13'): ((1, 2304), '28c333c10c6c5a9d7add8314e8a0f4302ce38e533920cdf578c9ca619fa380de', 2304, True),
    ('20', '33', 'w13'): ((1, 2304), '0a76c93675f9d5b551fdc7f1465214eccbd073ebd34078b7d50d9024507a19aa', 2304, True),
    ('20', '34', 'w13'): ((1, 2304), '92de6a216da9d4f5c9a60c3b621c116b1f48a9e2f105bca755165bddbdfcfec1', 2304, True),
    ('20', '35', 'w13'): ((1, 2304), '45c6794c8b97290a9ce3a049799fc60bc781a1ca278dc89fdcafda2b88cb57c7', 2304, True),
    ('20', '36', 'w13'): ((1, 2304), 'cb705b53de8e898798bfd755f0aee03fa3d9be310173e9b30ec976986d73b58e', 2304, True),
    ('20', '37', 'w13'): ((1, 2304), '27555777364675d8bc8e0c02c294a5154fa313e40b9b78d90f74099426659cac', 2304, True),
    ('20', '38', 'w13'): ((1, 2304), '74aa2697fa30de43869af060d0706056c8f6609007b22c86dcb9870d54f5bae7', 2304, True),
    ('20', '39', 'w13'): ((1, 2304), '5f80eeb4e20478df028681476e409819af0ef879399a8c9c36ae9d68d524e5ba', 2304, True),
    ('20', '40', 'w13'): ((1, 2304), 'ae4a93aaa9832c66e6cd8fe8d5ec8317b91157b5608279e75ac2667687882050', 2304, True),
    ('20', '41', 'w13'): ((1, 2304), '9100119eb69da57c4efa78a177527b686f0905a72a2276e747af424530bb856a', 2304, True),
    ('20', '42', 'w13'): ((1, 2304), '3368ca5d8df4e371a8be8c44bef203ef1c3b4f4b9be177da3dda8628f724fcf5', 2304, True),
    ('20', '43', 'w13'): ((1, 2304), 'a1f737940257bfdb7f8b40a22d1b7fe4db609b7af356840efdcaef15dde328f8', 2304, True),
    ('20', '44', 'w13'): ((1, 2304), '6ed26ecd602bb2f8ca8acc4eea29a20b091e8bd017d790ab0d3086e77eaa5324', 2304, True),
    ('20', '45', 'w13'): ((1, 2304), 'a334f33909c6c51cff465ab4fd3045623497dfb1f50618f7e2560b37ff5f9353', 2304, True),
    ('20', '46', 'w13'): ((1, 2304), '0add0a60fdeafe6b9f4759b89fe87fea5543fbc232ce7c032df9b64011d8e41b', 2304, True),
    ('20', '47', 'w13'): ((1, 2304), 'a7d9c4db63c6da0649fb7e8cb94479dd43999a6c7fb9f142ccd79fa61ea6de53', 2304, True),
    ('20', '48', 'w13'): ((1, 2304), '49569bf242ac53d3edc7739259f11ac919e7f5e9906e81b00bf1812ca3c6bc6f', 2304, True),
    ('20', '49', 'w13'): ((1, 2304), 'f83c804a2d8b4a127c490b4c51ff716ef59a01cffea0a78e3bc4f0109d768890', 2304, True),
    ('20', '50', 'w13'): ((1, 2304), '75423797c0ec6b2c2ad51831b882c72822984b5138f40589ff57682e76a74fdd', 2304, True),
    ('20', '51', 'w13'): ((1, 2304), '623c5d0f9ab35f24814a6d52c8f2203e0a3232a238833d3432419c792c020499', 2304, True),
    ('20', '52', 'w13'): ((1, 2304), '427bbcebfb2789ae56bd214a3f0e3e7bde0170c24daa1e0634794f45ba9566ab', 2304, True),
    ('20', '53', 'w13'): ((1, 2304), '347b0ff5c4a08dfa8127c40602bfac45e0b10e620dc135fc85cd5310c05f3ff1', 2304, True),
    ('20', '54', 'w13'): ((1, 2304), 'ff2521b220d7313950d00a3aec81a2379d181762acb40cfc593d4afeccbb0ac2', 2304, True),
    ('20', '55', 'w13'): ((1, 2304), 'b6fee9116ee4e5098b09bb151adcfafbc7fbe349bba9582183545068e4330f40', 2304, True),
    ('20', '56', 'w13'): ((1, 2304), '7d203e66f0b5e862bb82906b3165e8b4e57d45c76cdbc854b43962d79cd3b2fe', 2304, True),
    ('20', '57', 'w13'): ((1, 2304), 'fc8e5f573fbbe09d38a3fdd1be9fd897e4859096eccf95f8060008b5a705c706', 2304, True),
    ('20', '58', 'w13'): ((1, 2304), '09862cbd0042c55dc90f4713116404428000a578bf8049ae1dc8e46029d349e4', 2304, True),
    ('20', '59', 'w13'): ((1, 2304), '927a8a2244b83e64e3d9fbf437de90cf63367bab0cb7a058103ca0549e616f7e', 2304, True),
    ('20', '60', 'w13'): ((1, 2304), 'e4945c3caafa9893254fc456dace648a654aa884cb1c13e65746a83acf48b1f9', 2304, True),
    ('20', '61', 'w13'): ((1, 2304), 'ebfd153357b83283ee116c5bbfaa5901ce8e2f2a2644fe62c9fb5ff03cb46f0e', 2304, True),
    ('20', '62', 'w13'): ((1, 2304), '591a4303b5f4a7c426b33863337e11e5dbf21f7b85560f1acb9b0c9a47ea5d96', 2304, True),
    ('20', '63', 'w13'): ((1, 2304), 'b06ff2653f8bc842c72bc190d8abfecd13d8c82b957b94f17385b311f0dca68a', 2304, True),
    ('20', '64', 'w13'): ((1, 2304), '016073d0382c95bb15cbbca82a2f8dbe0a380e76560af5cb776b15b1b4f0f3be', 2304, True),
    ('20', '65', 'w13'): ((1, 2304), 'd8c9ce3615dfb966d7f44619084fd6b92b8f7fc28049c7e81efaf943e27e482b', 2304, True),
    ('20', '66', 'w13'): ((1, 2304), '0df9b191aa75a9504496f2bdaf8d657666a61ee3a283bfcc6fff5df805188dbf', 2304, True),
    ('20', '67', 'w13'): ((1, 2304), 'ade400d286eb0e7c7916e94708ef9f92e5b3c4e4dff883eb0792ee00926580ba', 2304, True),
    ('20', '68', 'w13'): ((1, 2304), 'e6ab3fa24faa06b239cd37a404977ddec36674fe4945f79488680ac505f96c43', 2304, True),
    ('20', '69', 'w13'): ((1, 2304), '82c2def87ec9fbf6ca5d8ca805f922c8cf996ec21e62a04b04f34971ccdb1c7e', 2304, True),
    ('20', '70', 'w13'): ((1, 2304), '6f9dd61514849bb3f5ce30aa48ffdc767835a99fe0ddd3f8b5ddd52d233162b6', 2304, True),
    ('20', '71', 'w13'): ((1, 2304), 'db73d9915a936a067a41ca6b65b238b0319d2fc94f97345643219384059d3dfa', 2304, True),
    ('20', '72', 'w13'): ((1, 2304), '1c3978f802fc973d5e8e96990e1145322e29102b69bea6f342453acf1d3327f9', 2304, True),
    ('20', '73', 'w13'): ((1, 2304), 'cc00b8de20463de8f466c4402735307944a5fcd5d2136a97b3f7e4c7bdfe8d99', 2304, True),
    ('20', '74', 'w13'): ((1, 2304), 'b76cea6b1a44578ac173adf10a4058d86329b775fd09ab7f17559f214ed4981e', 2304, True),
    ('20', '75', 'w13'): ((1, 2304), '1c71311527e933f57b678761981b1dd3fb7d3595a8eb9a12918f9be7d4fe3d19', 2304, True),
    ('20', '76', 'w13'): ((1, 2304), '70b87e1c75c3cd938e9d74fc226fe7dae1ff2be387e6204e0934e427327f14a5', 2304, True),
    ('20', '77', 'w13'): ((1, 2304), '5f61f17ea67001ca35c4f29749e98218b78ff479c4b9e24471e7aabbd5a76b4e', 2304, True),
    ('20', '78', 'w13'): ((1, 2304), '7e103dd9162959ce352d394f427cd1d63b7a6a8b63ddfd82342cc5a2b91edeed', 2304, True),
    ('20', '79', 'w13'): ((1, 2304), '2a691e56cb4543dfa8db64a03ce41b237d26216be9fdf7e6a3032cc79bafb048', 2304, True),
    ('20', '80', 'w13'): ((1, 2304), '6a53ef732cb1511652f65e5086f171c9f4b89a013260fbe0ab07bf23acea33e6', 2304, True),
    ('20', '81', 'w13'): ((1, 2304), 'c50808c4bf98c723ea423068204e465a897aceedc9abc2bc8af8e3cf49d147d5', 2304, True),
    ('20', '82', 'w13'): ((1, 2304), '97ba78319813ee3c61d5a8016410675585a4843671ba8d89206047cfeac2ff15', 2304, True),
    ('20', '83', 'w13'): ((1, 2304), '246c125b622b6e6568d54b11a199fe9ef07b253d45c04a412059bf27458266d6', 2304, True),
    ('20', '84', 'w13'): ((1, 2304), '9b697b79be38061a62c548ffd42a12ab5ef9f626a9f33a776d5269440fdb8429', 2304, True),
    ('20', '85', 'w13'): ((1, 2304), 'c7ad76c7b4f894aead17d5234111b395fe93a5b0ecc88f3d20469425861924e7', 2304, True),
    ('20', '86', 'w13'): ((1, 2304), '53d8871110fdde033e20d43a0032e737023a94796a6b4ddc9c82b833dc1d5714', 2304, True),
    ('20', '87', 'w13'): ((1, 2304), '609322a2a75b602a28e8e284bfd28ef2dc9287c21bd21777965f7d71bed2e0cf', 2304, True),
    ('20', '88', 'w13'): ((1, 2304), '5fa54e57956a1d456e514d59cb4c753f1242de96791f5d5fe3896d1b6d8411d0', 2304, True),
    ('20', '89', 'w13'): ((1, 2304), '385b342e7b3b4e2e07fcb4dc29249d9d80aa2771f49d14c9805fe07f20466e70', 2304, True),
    ('20', '90', 'w13'): ((1, 2304), 'fe7c58d6722a0f9cfbf76ac28a8bb6fc717a1c76822d2cf7f4a7ec1d306431ad', 2304, True),
    ('20', '91', 'w13'): ((1, 2304), 'c6610263ab0b71f3819a15186b8843ca4efcc55c50a154487cbb78aef46f8263', 2304, True),
    ('20', '92', 'w13'): ((1, 2304), '54e03678e213320a847ceea1bc5d9d2de227f511c8f07c3514a7c005443fca5a', 2304, True),
    ('20', '93', 'w13'): ((1, 2304), '1ff2097fc4911281ae43659a8b1249933a29ec6e6b2f5c2794f883be385c668c', 2304, True),
    ('20', '94', 'w13'): ((1, 2304), 'b46b97b26abc33c2a2211cbea1f2ab1276f038cbdbe59aaef708b4065a346953', 2304, True),
    ('20', '95', 'w13'): ((1, 2304), '25b53ddb698c9295913f53389441c756e6b4195e869725d0da6af6eb44d52469', 2304, True),
    ('20', '96', 'w13'): ((1, 2304), '1d82237d33657cc4134765a3e002f76d7a73cb4df8971f857d9ff03b1eca2156', 2304, True),
    ('20', '97', 'w13'): ((1, 2304), '5724bbf5653e00d43aa61a8623e75c130f06ee4c201f49622714c53fac983293', 2304, True),
    ('20', '98', 'w13'): ((1, 2304), '476a5dfa35a40b74a8451e1666126ce1489e9174ef0ba26a7315f25becdb7feb', 2304, True),
    ('20', '99', 'w13'): ((1, 2304), '3cadb6c1f5c2d1c7764b7aae3b3596e84c40b5cef49c826035bd149e723949e7', 2304, True),
    ('20', '100', 'w13'): ((1, 2304), 'bbf651d4802c3dfbf5b22c59858f2d852e50276e0b469fc77f7a281682bd7480', 2304, True),
    ('20', '101', 'w13'): ((1, 2304), 'a23905c745f02d961d6037be59efd0252f7f938fa2a618651230f615f5d38fbd', 2304, True),
    ('20', '102', 'w13'): ((1, 2304), '54e837d6f908f29b5191ca34588426d02d81d191ef9b4c308302ad06f4ea5367', 2304, True),
    ('20', '103', 'w13'): ((1, 2304), '4adeba6ad80968327ce524312bfc6ec26bcc21d0b93e3a215b07ec55d0f8f480', 2304, True),
    ('20', '104', 'w13'): ((1, 2304), '2ac7a7129918fdc57a20187cde353c9215e73301a3574d7db5b6a5f877cf0965', 2304, True),
    ('20', '105', 'w13'): ((1, 2304), 'ab6fc78287c5bf37938c8b6bd08689a3ffec65ef480b8bf38ba83731ed038ad6', 2304, True),
    ('20', '106', 'w13'): ((1, 2304), 'a5e756ebe9c202500e1ec7c76290e2bf39d6588a4399514dd877861817e54d33', 2304, True),
    ('20', '107', 'w13'): ((1, 2304), '0a8b62890abf945fbc53640d1e290bd508def0c1e88b522d054898289d0c7ffb', 2304, True),
    ('20', '108', 'w13'): ((1, 2304), 'c39c9991d8ba634d52a67bbe700228f2382aea4f7fc989c8b88dfefc88c552e9', 2304, True),
    ('20', '109', 'w13'): ((1, 2304), '7a2681b94f5d377a552068a55bf9e95c94ced439d314a0d0cc5555db9b811468', 2304, True),
    ('20', '110', 'w13'): ((1, 2304), '738b753c9d17027a34e5b825f691a1ce888fd7d029ac977d8dd9764e3f5c4c2a', 2304, True),
    ('20', '111', 'w13'): ((1, 2304), '2123f4fc20d80a0f2e8ff1041876efa4602e05a8ac4feba5b2434c610e67fdea', 2304, True),
    ('20', '112', 'w13'): ((1, 2304), '3c1b615a5ab429ad549f5b31a5abddd52bc379bf2c4c8535434e7b0bc2313db2', 2304, True),
    ('20', '113', 'w13'): ((1, 2304), '04197d2f3be0ed4f63da67dd0d0a6452e3e5dacb2cf80270084282410e8779d6', 2304, True),
    ('20', '114', 'w13'): ((1, 2304), 'bf63aba09ea4cdb19cc945e0f58e54545949b560f4772ccbbc7a278c82e35c58', 2304, True),
    ('20', '115', 'w13'): ((1, 2304), '0b2dc976f65acca016082d907e269f37978b19cf942fd82c33e721c7a2a64f1a', 2304, True),
    ('20', '116', 'w13'): ((1, 2304), '1fc0b1e08b3e20887c0382b200517aece2c6d53479c06c2a56ac21ef8690f81c', 2304, True),
    ('20', '117', 'w13'): ((1, 2304), 'f55b861828926d7e9e41ac8bbcec1948aee3672d047ac283bbbd07df6c4d55fd', 2304, True),
    ('20', '118', 'w13'): ((1, 2304), 'd76ccb3b263208b1a886eeda990ae79a74dfc62d7f14c09b0bafdb0ed8032579', 2304, True),
    ('20', '119', 'w13'): ((1, 2304), '2ba6d1435c362e560cabac6cd8d644218b66c2591cef76f360e49b2c3d6ca030', 2304, True),
    ('20', '120', 'w13'): ((1, 2304), 'b621597569daa62146780cae2df3deb814fb3ff8d91a3775ac808f9cf6d528bd', 2304, True),
    ('20', '121', 'w13'): ((1, 2304), 'ec2fe1f419a29471b11d382ee0bee41a92c98b4287a48afa1fa3763d3796ba04', 2304, True),
    ('20', '122', 'w13'): ((1, 2304), '380ee88373796137fea0ea461561627abe2dc075dfe89c80bf9b3e191954c9cd', 2304, True),
    ('20', '123', 'w13'): ((1, 2304), '1a4ac9057e6eab01fad0f5c8913ea607b92315067c4cae14af82ecfab901d7bc', 2304, True),
    ('20', '124', 'w13'): ((1, 2304), '7d79ad5c2baa0238661d67055eaeb8c48bdc461806fc152dfbb755688f64fc8d', 2304, True),
    ('20', '125', 'w13'): ((1, 2304), 'ad66ef43c515c2acd2b77468ccf59c5163e6c7f766b0fa8fd03adca0f279b86e', 2304, True),
    ('20', '126', 'w13'): ((1, 2304), '8a9391a5bf540fe684a1c9acfcc4a6a3f2de6af8025690d5662efb231f2d0923', 2304, True),
    ('20', '127', 'w13'): ((1, 2304), 'c033e1f5b247c1ee2cb5c77510ef99f47175a9f6532223563f67b000b63d4228', 2304, True),
    ('20', '0', 'w2'): ((1, 1152), 'f2ed989325560d17cea43aad6dec25a9b591b333acc8d1da751ad3ba8590788f', 1152, True),
    ('20', '1', 'w2'): ((1, 1152), '7765041d3a9a8e0d7bac110849834bc993d50139feb5ea118a50b882136cf906', 1152, True),
    ('20', '2', 'w2'): ((1, 1152), 'd1d70fc3a37f941cc0878b96de13f461ad27727bf30d7b9fbc2f992d5cdfc8d2', 1152, True),
    ('20', '3', 'w2'): ((1, 1152), '815c438c44db7b8b2ef27ca7cd06a2aa270ef90a313ed6523b46ba3b5ca4a877', 1152, True),
    ('20', '4', 'w2'): ((1, 1152), 'fd4128b7f2b62dea2636e86e0cb0654c027bfe7ef074245b40f71c341de1e967', 1152, True),
    ('20', '5', 'w2'): ((1, 1152), '94b05f5079596b6c1d74dd8a5bf9991b0f5807db57d07c86716f4c9455011526', 1152, True),
    ('20', '6', 'w2'): ((1, 1152), 'a5d4b08ca40e59c7bd8aac6a4732d902acc35d8429088cc4ea327e42853de9d9', 1152, True),
    ('20', '7', 'w2'): ((1, 1152), 'cbb77ed527d60de179183b728988c54ffc2ef26ca23bb62de296a10f9554c014', 1152, True),
    ('20', '8', 'w2'): ((1, 1152), 'faaba571b9a8149410e1aaf4c02b197c792026c65d559c2e41581753d4156ba1', 1152, True),
    ('20', '9', 'w2'): ((1, 1152), '2df8b5cb3cd170b411dc04341d0dcef0e02a0aa863d06e729de4fb6cf81fa253', 1152, True),
    ('20', '10', 'w2'): ((1, 1152), '7642ca23ea62928f00af4040a26929c76d37e535f8646fd8e52005d2287173ab', 1152, True),
    ('20', '11', 'w2'): ((1, 1152), '9f4ddda31a9fd3b3991d25d5aaa3920422ab95f217d4cf4e0c0eba53c26cb6d9', 1152, True),
    ('20', '12', 'w2'): ((1, 1152), '38ddb696629dae6c19b0e3c0af7b940ad77661555a0f5b8441ad2d6a65d84185', 1152, True),
    ('20', '13', 'w2'): ((1, 1152), '32836229ecdaa824eb46ba714236c71ced942dae3d3fd44dd39c25f0e527be73', 1152, True),
    ('20', '14', 'w2'): ((1, 1152), '622cbe2b3d72a10a554ef6bab794f08c61053893b2774147f089b914fe22085e', 1152, True),
    ('20', '15', 'w2'): ((1, 1152), '4adebef217c6ec4461d2c1a1d8e99dd5e49e236754e8fd279cc31f139291ff0e', 1152, True),
    ('20', '16', 'w2'): ((1, 1152), '8d9a7c82414ce5026bd9decd1a000de9593f29e7558de284906b2190984df3a1', 1152, True),
    ('20', '17', 'w2'): ((1, 1152), '5fa3c8e79067fad0b967b9cfc4690c0247fe7efcdec757aafc1b39f1d16872e8', 1152, True),
    ('20', '18', 'w2'): ((1, 1152), '37319e72ea797d2c5f7dc211bf04508a78e914a21161df4953e98c231d771bb1', 1152, True),
    ('20', '19', 'w2'): ((1, 1152), '788f3d742e3767abc099b9aa584aad1e49c9033e0a8c68deff40b3337737eae3', 1152, True),
    ('20', '20', 'w2'): ((1, 1152), '95c181b8cc1d65e16d8b3dfcd0c668a93d5f490cb80dbb3cc6e4feea08a7d52a', 1152, True),
    ('20', '21', 'w2'): ((1, 1152), '8ea315031441ab1d920aece8a31aac6bc0f40a7881248a42a7747989a28ace1d', 1152, True),
    ('20', '22', 'w2'): ((1, 1152), '95dea6424fbc49bbb6222ba33059d0294fab858c04fac0e0f7ba75c9a060f783', 1152, True),
    ('20', '23', 'w2'): ((1, 1152), '1b3d083a55f95796b5215c741a649bd90f430947b01e083a5d5951c229c0d6af', 1152, True),
    ('20', '24', 'w2'): ((1, 1152), 'e1697f5a6cae15033c5a361ed23f2dbc5e24175f5251c77e76e30c529e428a5c', 1152, True),
    ('20', '25', 'w2'): ((1, 1152), 'c0f1d2da7fd96295a4abde047208ef83e4a3d2d235f45200926666e1271050a5', 1152, True),
    ('20', '26', 'w2'): ((1, 1152), '68ae9f299fbde9552c6fe27c12a205cf11a275470453c55f04804c6a16f8c0b4', 1152, True),
    ('20', '27', 'w2'): ((1, 1152), '0187f47f87b174adcf7fe30d85c5a1c8096122d6361fb22abfc0e6fb33d5b3e0', 1152, True),
    ('20', '28', 'w2'): ((1, 1152), '03fd0bc8993d270427520ff8aa85f8594337685f4550ee65d3564557976459f7', 1152, True),
    ('20', '29', 'w2'): ((1, 1152), 'dbe3e01a904ebdf95ee5d2cf2199400e6743dabad1f451f1ec641b3f611028ae', 1152, True),
    ('20', '30', 'w2'): ((1, 1152), '6dff60461567e504809e73d24f62e6fcc007a2a86c12a71acb98fd49737b0678', 1152, True),
    ('20', '31', 'w2'): ((1, 1152), '3bbccdbaea30cd61212b610f6208c1bf7123cd7d989d2713bdc3d5d71a089f1e', 1152, True),
    ('20', '32', 'w2'): ((1, 1152), '2a1fd02711353958d34976795f329d9b600f6198e565677746bfe7ece47f899e', 1152, True),
    ('20', '33', 'w2'): ((1, 1152), '85738a3256e1bbaeb6a8059ba1840a3ee0d64b456769cec44f06f5ad84dcc78c', 1152, True),
    ('20', '34', 'w2'): ((1, 1152), 'f2254316c713350601c58250e5ec4091526ad2594b0e7d0d451d6728daa4b26a', 1152, True),
    ('20', '35', 'w2'): ((1, 1152), '1d2b9f686be83c31cc7b924a9f78eed19728e7849be21a3b73337e2bbe9102f5', 1152, True),
    ('20', '36', 'w2'): ((1, 1152), 'fb3782b90e6667106b7ad56b628082fb9b67351aca9d53fa34a24b37fb9308fe', 1152, True),
    ('20', '37', 'w2'): ((1, 1152), '2f344d4fee1eb85baac2e005e8d336e41d3226b831b4339d65bbc3220a0a848f', 1152, True),
    ('20', '38', 'w2'): ((1, 1152), 'b4707d67d26625be196336311f24617fee5ffa3a54005d89db6d0210931ce0ed', 1152, True),
    ('20', '39', 'w2'): ((1, 1152), '0ced5d4504f75a054c7739bdbad5d4f5a4e2a4ae91ca287bf0624cbb87e3f5bf', 1152, True),
    ('20', '40', 'w2'): ((1, 1152), 'dff6ffd44f98ed04c4a641bee072016efc334758fa339d7371cf2f3b0d42540b', 1152, True),
    ('20', '41', 'w2'): ((1, 1152), '54c58d9a00cc5d1195d58ad91670916ee3c7dece1788c5adf44782b33c416aa5', 1152, True),
    ('20', '42', 'w2'): ((1, 1152), '0a8fe25b7af1f355bb80685a34b666c768eb54a792be6cecf56287d6a1f027f0', 1152, True),
    ('20', '43', 'w2'): ((1, 1152), 'ba8d90d3f7135df891aff5dee64fbb8fa2627365270085e957f638f6001a9aaf', 1152, True),
    ('20', '44', 'w2'): ((1, 1152), 'eec82651ebdb0fb6718ee88f95c50d94f8ba60617a04391ddee6f7c6aab89a92', 1152, True),
    ('20', '45', 'w2'): ((1, 1152), '016b7c93be4f96e14dc4dd1a8fe2d16a76c4315a6ea972515799ab40e4044f98', 1152, True),
    ('20', '46', 'w2'): ((1, 1152), '1f2fd9507dfa4bcca27b5dbfaac86896298f30c5df3fd185d5dedfd7d679dbd4', 1152, True),
    ('20', '47', 'w2'): ((1, 1152), 'bfffb1f406c9f5fc5a91024e0deb15d3ced89b5d28105aadfba71dad78beb74c', 1152, True),
    ('20', '48', 'w2'): ((1, 1152), 'b0af872e7f22086ca942b485dc2668f203be8c138c9a511d35dc07c1c163b8a8', 1152, True),
    ('20', '49', 'w2'): ((1, 1152), 'f02d4203532f883c94ae2ed648cb5598cd8389b129313573e6290c40ea0f88c8', 1152, True),
    ('20', '50', 'w2'): ((1, 1152), 'eb0de0a5c4cb6158c1cd157b0de589c9007d054b7a44bb60c3b80d3bf7a4e736', 1152, True),
    ('20', '51', 'w2'): ((1, 1152), 'd17a2ae51295ee56550f60e58fc46a2a0ce2bca8c6381be5805c1c57184ba7d0', 1152, True),
    ('20', '52', 'w2'): ((1, 1152), '13208b9deea98acdbc9d6c175b416cebbb30709183a2e4238481d31a59005982', 1152, True),
    ('20', '53', 'w2'): ((1, 1152), '7d401e40575ca06807201dac9ac1a43cb7bc0b040ab01dc543239ab676fa4a04', 1152, True),
    ('20', '54', 'w2'): ((1, 1152), '2eb93924dd802ce854993153c37789ba9658b634b9b6baabf45dc9ebb6fd8f25', 1152, True),
    ('20', '55', 'w2'): ((1, 1152), 'd95c37ff915cff40d34edf67cfbbbad23e97eed232e6347c134c219ac95d3455', 1152, True),
    ('20', '56', 'w2'): ((1, 1152), '87ad511f8451561b4d9ce9ebb7ff3a4d7f5d7fb162daede85d072d84aaeaec03', 1152, True),
    ('20', '57', 'w2'): ((1, 1152), '4b1eabefbdefaba834700b76dff0d1e301d120b137c9cf38b6dc6adf3d68a4d9', 1152, True),
    ('20', '58', 'w2'): ((1, 1152), '2d8feb83aca660ca28eee17fbce6def803e5e1caf1151caddac7b116a4fa68a6', 1152, True),
    ('20', '59', 'w2'): ((1, 1152), '320292a0c3fd7baabd894558f6ac1ff0bcaaf7fe42f65e6654ee0ecbb37f155c', 1152, True),
    ('20', '60', 'w2'): ((1, 1152), '588a7e780cc0d2defee573754b72c7bf2c6d8c683da5e4d1215b2da799731df5', 1152, True),
    ('20', '61', 'w2'): ((1, 1152), 'e8a8b18420b9d924bae75cada9e03976ea6682db85b362528074e0ded49cd36e', 1152, True),
    ('20', '62', 'w2'): ((1, 1152), '02fea09d2fb3f35b2c7be1d4db1fa9d4916f35460b4d9cdcce21d3133a353307', 1152, True),
    ('20', '63', 'w2'): ((1, 1152), '124a4ded507e43f28acca3fff6a501853b3ddb1fd1ba5582fc0f5701e9a059ac', 1152, True),
    ('20', '64', 'w2'): ((1, 1152), '5725928d7633964886a579559030c84f519aefb3429de16beb1c490ee461a367', 1152, True),
    ('20', '65', 'w2'): ((1, 1152), 'c1d20f64be94bf6d3dd34c52345769016a3c29f2c6ddd8a2499d466ab6217e8f', 1152, True),
    ('20', '66', 'w2'): ((1, 1152), 'f987ef28cba9b4cccba0da7e830d8fc20b719ec6ab6b3f1ae25cbffe439bfee9', 1152, True),
    ('20', '67', 'w2'): ((1, 1152), '9eff014d837a273ca8ccf1f9f7a7711d73ecccc4f56fe3835b5c2b6edde343b4', 1152, True),
    ('20', '68', 'w2'): ((1, 1152), '87a3d08420bc1eac1a6c7be8f131564d133b6349f13819c84286e28a751782f5', 1152, True),
    ('20', '69', 'w2'): ((1, 1152), 'e8ba40878c160e4ddd8eb8fb05ceadb9c85821d9c2038698cf500e811244e528', 1152, True),
    ('20', '70', 'w2'): ((1, 1152), 'd3b3a5397a75479e8d5165d67b1c23de5dd6049e0007fa7f17abea4fe984a1be', 1152, True),
    ('20', '71', 'w2'): ((1, 1152), '406992dfabae1755eee1eac88312fd9f20e1e27ce2e8b3cd68a7417fd8a1dd70', 1152, True),
    ('20', '72', 'w2'): ((1, 1152), '2cf2d416a6cad010549b1ae499bc9dc8f6e177f90fe8d6261a7fde0f9211944f', 1152, True),
    ('20', '73', 'w2'): ((1, 1152), 'fd6b26a2e884faf45b5587a987d6dd475c168a96f995cc1767a48e7c465b8036', 1152, True),
    ('20', '74', 'w2'): ((1, 1152), 'f4357b1c9665674da5502af2d05a25ba7e459f01761bfcb3c1425947ca2520fe', 1152, True),
    ('20', '75', 'w2'): ((1, 1152), 'e804918dd6971a8b05bd47c27e1c4475301dd07bec2af6b831289c5473cf55b7', 1152, True),
    ('20', '76', 'w2'): ((1, 1152), '0a14d32f2950110ea7b3b1a6c52d52dfb45f172e9f040e7169f44f6581155f85', 1152, True),
    ('20', '77', 'w2'): ((1, 1152), '3a563488cead99e79e78752926429978992884e9306aaef18e61647fbfa029e1', 1152, True),
    ('20', '78', 'w2'): ((1, 1152), '91ff9f05f705c93ce4ab3c13378b6040f6b7997333efebd6a035670398f43b92', 1152, True),
    ('20', '79', 'w2'): ((1, 1152), 'e30e96024f33161cf3b0038b922896792e3bab0ce46b3d85fc133cc6481f6544', 1152, True),
    ('20', '80', 'w2'): ((1, 1152), '212e32936d8ccb7c4301966911e05545cfa2011919b6101cafb62da32516dc73', 1152, True),
    ('20', '81', 'w2'): ((1, 1152), '93525a7310d3d962e87d33b60224338df10e6e26792f0bc3350efa5e8783230a', 1152, True),
    ('20', '82', 'w2'): ((1, 1152), 'ade2ab869ee29ad593919f2ee449021f94bc7b50c17a31f066c9002a66ce6031', 1152, True),
    ('20', '83', 'w2'): ((1, 1152), '40e324854552a2661124726d7f8ba446e0d2594b6af60272e7b5e308289e8835', 1152, True),
    ('20', '84', 'w2'): ((1, 1152), '221a8bdc308685a0f0eb2788597dda2d17b5b5575bce8f1bc4fd92762fa519f9', 1152, True),
    ('20', '85', 'w2'): ((1, 1152), '36e0dd50613f7f2616e5147b8ed8162bdccb744f34907a61581aed3c376a9738', 1152, True),
    ('20', '86', 'w2'): ((1, 1152), '636fd2e9b4783a7298cd66f5c38a708c506c125e962fe8707c9bb42637bb57e3', 1152, True),
    ('20', '87', 'w2'): ((1, 1152), '276080de709c825cdba9c2aad6b1a316be3f2ca4ccf5ae0dde571b4f7428248e', 1152, True),
    ('20', '88', 'w2'): ((1, 1152), '80143e0e491270dc480f88f81a8f791990db2115ca773ee210f4f8c691611ad8', 1152, True),
    ('20', '89', 'w2'): ((1, 1152), '9b180a9524ef4d43ad7b5685d085f56490730f9df8e48cf2a8474703b154263b', 1152, True),
    ('20', '90', 'w2'): ((1, 1152), '755c6555a31441bbfc04a44103228e7485ddfce4180b03e4effb3669684213dd', 1152, True),
    ('20', '91', 'w2'): ((1, 1152), '184ee9279ecc166c4ddd3562e50e9ac6b8488fd71857e52917102568c07cb14a', 1152, True),
    ('20', '92', 'w2'): ((1, 1152), 'f15497581881343bf3f5495d98330337d7d3f24bf07578e64828e497d16f8327', 1152, True),
    ('20', '93', 'w2'): ((1, 1152), 'b4e6997c69be687731fb42527b815530a182e6a50588787cebf6fdecc8d5cde7', 1152, True),
    ('20', '94', 'w2'): ((1, 1152), '50b0317640af8dead94fa4d7d480dd70b808180fc90ddda7cdaec997ef9cb0cd', 1152, True),
    ('20', '95', 'w2'): ((1, 1152), '4c12dd211ed981091abb6c677d268576389aa897377be4d98488e90393a31677', 1152, True),
    ('20', '96', 'w2'): ((1, 1152), 'b64ea4e31cb0b75ee72cc96343d34d397bbfacebda91d977ed0a744f3415c663', 1152, True),
    ('20', '97', 'w2'): ((1, 1152), 'eecad15d2f89761c16986a2f2f5d6ec29e07417b64d5cf66ab8a9fd833b37330', 1152, True),
    ('20', '98', 'w2'): ((1, 1152), '8aadffb8e27498bc193bc5e24f579b7bfbd74d5e04497f1360e0879a9e4c23f0', 1152, True),
    ('20', '99', 'w2'): ((1, 1152), '7288a0f64938f094c06d0c31c355cad91f949d43e1f8d2287e1d2772f589afe7', 1152, True),
    ('20', '100', 'w2'): ((1, 1152), 'ad809722375c6440cf65cecc0546b8433cc88fd68fcc657f875679198ee86b06', 1152, True),
    ('20', '101', 'w2'): ((1, 1152), 'd7b17b91e362597831d4737f35c9b260ea43baae5b870e6dd55444187292dfce', 1152, True),
    ('20', '102', 'w2'): ((1, 1152), '28ea9271a958eaa08efc4a0fdb6baf1c7b214367bb03b11afd3e486518adfd37', 1152, True),
    ('20', '103', 'w2'): ((1, 1152), '499293b1818ce331801459681564b4e986c5319ce18cce76e44d57b5d74c93d5', 1152, True),
    ('20', '104', 'w2'): ((1, 1152), 'b34202be31e23f9669d9ae9d2d51ac1e11ccb0ca12a4dc798b6d0678a7f766ad', 1152, True),
    ('20', '105', 'w2'): ((1, 1152), 'd40a0af88f3d4c107e97b9e8d5643d0ea0bfc7efd8b47418ed6e3454aa8b0801', 1152, True),
    ('20', '106', 'w2'): ((1, 1152), '8dbbd2a94408753a2cc0d42e6d397515d2a2214b678175dada705f0cc04e46e2', 1152, True),
    ('20', '107', 'w2'): ((1, 1152), '5e2a0069e03efc6bcb1b5afd8d51c210dcbe94a6dba3734abe9e2f687b782dfe', 1152, True),
    ('20', '108', 'w2'): ((1, 1152), '764ddee745c469464bf813ffe23637f06d074fb78a99a9ca4ab8dd5048a877d1', 1152, True),
    ('20', '109', 'w2'): ((1, 1152), 'df31779d762972325b18e64fc1bd329b951fb532e9b22da9cb73b9983f9ef8e7', 1152, True),
    ('20', '110', 'w2'): ((1, 1152), '141dc21c18910b45dc1a0ba35c4e18f5c7fdcfaaa6add10d7de4bc042a880cab', 1152, True),
    ('20', '111', 'w2'): ((1, 1152), '66b1058c4e275f1b7bf8e7c1b19882b67dd394bec337b4f91171c1291adaa508', 1152, True),
    ('20', '112', 'w2'): ((1, 1152), 'aaa1680d0d0d359172ec63ff20e035f631b10e5045b33af8b3040fd557295d1d', 1152, True),
    ('20', '113', 'w2'): ((1, 1152), 'a2abc7535751cff3c5d76e5eadaa96ce84536a0d844c0f27f784d2c734bdf2fc', 1152, True),
    ('20', '114', 'w2'): ((1, 1152), '8ec85530788ac5672a7a33bf1fb675eb264d05561948b3905ce43a3226cca406', 1152, True),
    ('20', '115', 'w2'): ((1, 1152), '172628d9125857718427ac2536a1d5ec81f4fa7c979dda5093d369f00e477824', 1152, True),
    ('20', '116', 'w2'): ((1, 1152), '0f34ed909e92dd4b7d0ea25e1d8de4e86470ae5549ed6ed64999b9eed109c674', 1152, True),
    ('20', '117', 'w2'): ((1, 1152), 'a82920e5b4450b5420ac417210369fc44566b7c345525463b4ab68785f4e10ac', 1152, True),
    ('20', '118', 'w2'): ((1, 1152), 'b960e3e39bdd71178d6166762c2e1f7a23fe20ef8c58a961e5c0e90e99dad5c4', 1152, True),
    ('20', '119', 'w2'): ((1, 1152), 'c1fc8266a40696a7c7623d39e260a26580e2bbd845dfbca7efc93c91a2d36602', 1152, True),
    ('20', '120', 'w2'): ((1, 1152), '22f5e4fa49288ffb4c2c6c6441e5ebf1a132cf9e424b894f648bce31ab692849', 1152, True),
    ('20', '121', 'w2'): ((1, 1152), 'e7da00a6f37f98d153b78478a53cd9b86acbab193d375461d0222f5d6c74a9f4', 1152, True),
    ('20', '122', 'w2'): ((1, 1152), '75ba43f6ef83920dfabdf692b6a9dd90d003de5855d03927c070a0eb75b9bae6', 1152, True),
    ('20', '123', 'w2'): ((1, 1152), '5c3608238bf6a5b4272fa960d13c6d1e664619167cd1497ae2526d338e80705f', 1152, True),
    ('20', '124', 'w2'): ((1, 1152), 'f11af461ff45979f08dd6a5548b1b1f59d76d6cbd2dcf8b382c4466ec2e03fa7', 1152, True),
    ('20', '125', 'w2'): ((1, 1152), '8ccfb9fde9aeb4d89e9fe0139012ea389208e69b569df2f0de24fb19e6209399', 1152, True),
    ('20', '126', 'w2'): ((1, 1152), '9a52be1493d0bcc1f9ed6b98b1669dfd3550598975bae9631786cac804e5e473', 1152, True),
    ('20', '127', 'w2'): ((1, 1152), '5eb164a58a248b75fe49edb1993d41dff25a31270735b3050ca9c9bd4a2ffee5', 1152, True),
    ('21', '0', 'w13'): ((1, 2304), '5c95dc43074416849b3fc97b73e5ac3ea086c8614d4a5802c029523c324610b0', 2304, True),
    ('21', '1', 'w13'): ((1, 2304), 'f3fa3c5aeb1028b22b8138b901579e297ef2d545d14c195402e224864d1ba68c', 2304, True),
    ('21', '2', 'w13'): ((1, 2304), 'd53ed3470c57bbaf9126bb431257a7482b7244a0ec5e28e865f84e1b739c8ae5', 2304, True),
    ('21', '3', 'w13'): ((1, 2304), 'a32144b149ccc3bcf93bd5943b24680bd3e1881b9e69339a1b0f941e58561bb6', 2304, True),
    ('21', '4', 'w13'): ((1, 2304), 'b88d582b6f95f874b0cf9d1d6f718e1a2d8110ec5372d679fd007e506eada52f', 2304, True),
    ('21', '5', 'w13'): ((1, 2304), 'c2a6ca51ad0b902178401a121e767b3a92f907f322725cfebdf76d73e5dd5efb', 2304, True),
    ('21', '6', 'w13'): ((1, 2304), '70b05971466d6109a106a9f48d7bf92fbed2829bc221dbc3eb9248b54c3072f3', 2304, True),
    ('21', '7', 'w13'): ((1, 2304), 'fe4953a75e1322fbee1aafc8ea5b4ec5ea192e78e465a67759bbd171e94ed2fd', 2304, True),
    ('21', '8', 'w13'): ((1, 2304), 'b76fa92ed09e016b599f4ffd1d0011b344478cec2a76ac12f118ed3691962f5a', 2304, True),
    ('21', '9', 'w13'): ((1, 2304), '920c193b4aa7932195b479ffdc51f2e5fe793702722f03be673a7d1bf6bdf88a', 2304, True),
    ('21', '10', 'w13'): ((1, 2304), 'ca506b4af2c0a25faea5ef4824938a0d3226fdff9c8c6018336141aed0898fc5', 2304, True),
    ('21', '11', 'w13'): ((1, 2304), '4bd6bc872d627f935e115a32c9223e5eb5f53843d1561b49eb383ed2aa453386', 2304, True),
    ('21', '12', 'w13'): ((1, 2304), '34a21213e81562f0ae71c624415f8eeba067e8d9f102d2252effd49e70f64432', 2304, True),
    ('21', '13', 'w13'): ((1, 2304), 'b106662d8694de6fad99a24894fdf96c49ba8e03b35cdd49cce6c96163c0ab4f', 2304, True),
    ('21', '14', 'w13'): ((1, 2304), '47f925589413e8e7f8b821a993005a551ed5d38a81de4f6a1ec947ff7c2daaca', 2304, True),
    ('21', '15', 'w13'): ((1, 2304), '0703c7397eb52014a6899afa113e9b1628b3d8bbdf51ef8903a3683017cd0ec7', 2304, True),
    ('21', '16', 'w13'): ((1, 2304), '710b486650af73b7d8ba73636c4236d2a5387a2f9ec476bfd3ab44a7847112c4', 2304, True),
    ('21', '17', 'w13'): ((1, 2304), '8168af86b6a9815bbb6da3146355786e76fbf24d8e0eb653dfbdad731bdacffe', 2304, True),
    ('21', '18', 'w13'): ((1, 2304), '0310e904bc242126f676b5be3b24fa1e1fe52a571233d1d9b375e2f54da064ce', 2304, True),
    ('21', '19', 'w13'): ((1, 2304), 'c740c7a2937db3d7f2ddc95a7de3fc990b41fbbd55f69ba228d9945ba7b1d7cd', 2304, True),
    ('21', '20', 'w13'): ((1, 2304), 'dd5c174d0992ed7475e18ddfe90247777c9a17011897666b412455268d1451ab', 2304, True),
    ('21', '21', 'w13'): ((1, 2304), '28efa068b4cdce18fa47bb1470e5cdf85db135be385f25e3d8647130b568c80f', 2304, True),
    ('21', '22', 'w13'): ((1, 2304), '0e302a1a1995ee3e80048bde0438208fb827d423ecb554aa24c75926cf73330f', 2304, True),
    ('21', '23', 'w13'): ((1, 2304), '899c728ddc18e5cbccce418380cf89f45703eb53aff027eb6c6e8a5c7bdc9f80', 2304, True),
    ('21', '24', 'w13'): ((1, 2304), '10a795ed9a9a6e24d0c68e1d2c9313e93f51d2fe41150b47f83a123baf49f95b', 2304, True),
    ('21', '25', 'w13'): ((1, 2304), '279e6f6adf8429772621746b5d6f4c871fe7212eb59b70c3e3bbd77703cb7dd1', 2304, True),
    ('21', '26', 'w13'): ((1, 2304), '193e0da592cc1e67be69a699cdd8e40c33e1c2215949d2c7ba31e6fb3dde360c', 2304, True),
    ('21', '27', 'w13'): ((1, 2304), '1f69fa63d8710e31bc94bcd7d4129f832cc4ff53854f52354a16672299543d19', 2304, True),
    ('21', '28', 'w13'): ((1, 2304), '03861cf87f6fcee1f00ce84a420fdc8907aa5413a0b404a10191208947b61f2b', 2304, True),
    ('21', '29', 'w13'): ((1, 2304), 'dc3d09296aaa250b55f00a845899f91ce92a2646f8d0a3874c29b135bd0c2963', 2304, True),
    ('21', '30', 'w13'): ((1, 2304), '821c1c1a2bc5d44f2508501f7a1992d00157e899b42aa5d020921c0059b65080', 2304, True),
    ('21', '31', 'w13'): ((1, 2304), '030bae74d9cdb97de94aee323dc43b19e1c17674ce1eb468c211fb60f5165779', 2304, True),
    ('21', '32', 'w13'): ((1, 2304), 'e6a25f885449c68f4cd9fbe7144bad5eb318d91ed9efe939c22ce2515fbcf8da', 2304, True),
    ('21', '33', 'w13'): ((1, 2304), 'a782d3811df3cb69988f448864fb23c6266e7a09b2fb3109e7464589e0fb3618', 2304, True),
    ('21', '34', 'w13'): ((1, 2304), '5ab729a5fc0cf255d4868e0b2363022f3c16c999827d34d8a0e3308a7b69bbae', 2304, True),
    ('21', '35', 'w13'): ((1, 2304), '31460db0ebf07b33cea56c0a18fbd0f09720ce0065220126f4775f6ba521e5d6', 2304, True),
    ('21', '36', 'w13'): ((1, 2304), '060aace0bd5a991b68cdac5cda03e5454568894e42e15029919ee7d6e10e5000', 2304, True),
    ('21', '37', 'w13'): ((1, 2304), '8dc0199683ec3602293eebced963ef79948a7145aabae09b6bb9a324daf861c2', 2304, True),
    ('21', '38', 'w13'): ((1, 2304), '589f8ca8a2e1b99776285fe25e251930da0dc8b75486016b7c828bb5677d2e9b', 2304, True),
    ('21', '39', 'w13'): ((1, 2304), '997c25d2ec3b3dee4cb5ec1ae7f6d522c599bbac84285f0ab6323085202e3098', 2304, True),
    ('21', '40', 'w13'): ((1, 2304), 'c89a3a4629bcccd868f8d63ea40bbdf483aed522a342750234703872604d2e5a', 2304, True),
    ('21', '41', 'w13'): ((1, 2304), 'cf8435dbdb21eebfa7d5b2de134cafb4b436e355bf8ea654bc2d11f254f14200', 2304, True),
    ('21', '42', 'w13'): ((1, 2304), '3adcebc8f0f9fb78a16d7050b047adcad7c1f70c10279b6ead4f00f89544d575', 2304, True),
    ('21', '43', 'w13'): ((1, 2304), '86b9d92e79d02f29b320ffbc5b87fc0afa338f4bf1cedd06f0372abb7738e2a0', 2304, True),
    ('21', '44', 'w13'): ((1, 2304), '2fa8bb9e080c37ba1bac9a866f5f4b2bb96505aaf9733b4214b92b0ece9706aa', 2304, True),
    ('21', '45', 'w13'): ((1, 2304), '7cf3dd75e04b77dc854265073ede06b83ef5fffb512a05b6efa0ff1c76ebbd02', 2304, True),
    ('21', '46', 'w13'): ((1, 2304), '8695ead37f46f1f7bcfd6bc016023bdc3cce49b68fa92b162f84d5c94856fc69', 2304, True),
    ('21', '47', 'w13'): ((1, 2304), '302480c1fb3ffd3c5b4c443dbe73ae9e9ccedfad647967363589e1fb8c442ff1', 2304, True),
    ('21', '48', 'w13'): ((1, 2304), '44d71ad1e86497db1e7ade97fe4aca2ca845492cc101d81f1c90d3c630b10423', 2304, True),
    ('21', '49', 'w13'): ((1, 2304), '70308fb9a28a71e5166de1b9813fa1038eb93e70821e0679cb921290d63ae13d', 2304, True),
    ('21', '50', 'w13'): ((1, 2304), 'faac5e80d8545b6eb0487611d93c0ca01aaa7f3465a2c7b21a4c52b3e361471b', 2304, True),
    ('21', '51', 'w13'): ((1, 2304), '02a87029c498f9a4cbcc2479bc806606c88a684d82127de1ff922e504690a7d1', 2304, True),
    ('21', '52', 'w13'): ((1, 2304), 'cd4ce426c6bbc36657d50084867c0b9d404b4344d1096d673ef8f97d73f521c5', 2304, True),
    ('21', '53', 'w13'): ((1, 2304), '20cc87d8644737e868bd493b44a379a22ebf9f57fe850bbcdafcbc21cb0dc214', 2304, True),
    ('21', '54', 'w13'): ((1, 2304), '26d5f2c4ccacc94a5b984f5b95fdae57e9232b9cde730711ecc7d30ad9e514a9', 2304, True),
    ('21', '55', 'w13'): ((1, 2304), '3f495bfe88453cda392b4c2915b1ea302c9e4a853352107b3cfb219d8d66bc94', 2304, True),
    ('21', '56', 'w13'): ((1, 2304), '0bd988725744efb8ce5af62c5f3619ce8e3a12b1b5735d238186381e85ba8a8b', 2304, True),
    ('21', '57', 'w13'): ((1, 2304), '768d54f5eb5a887bc12c5d7bb319ce6da44f5083606efe8b5bee7667596ea6a5', 2304, True),
    ('21', '58', 'w13'): ((1, 2304), '19c1c577c92fe92088cf7ce0d93934212372c63f55494e41e3b79cb4495f72eb', 2304, True),
    ('21', '59', 'w13'): ((1, 2304), 'e652e45ac04988860936a83db1670e8d79cd48bda4c497c011349ef8cef07175', 2304, True),
    ('21', '60', 'w13'): ((1, 2304), '59cf2b6c69843908c24f98691d8ea6fff3daaecb3de8242e1561cbef17bdd3de', 2304, True),
    ('21', '61', 'w13'): ((1, 2304), 'b6ec8ff00f81686636f358022a761c6f7a17eb6eb3ccfcfb007ff84d327cdd18', 2304, True),
    ('21', '62', 'w13'): ((1, 2304), '58f04ec8273115b0b8857ac245ce95bad1b915592cc50d021ab7f9e736fdd799', 2304, True),
    ('21', '63', 'w13'): ((1, 2304), '6e30bce7c51b23f14b6e4a92fdf253190896f8e05e5a7d7c9fbafdb7dc9ebb87', 2304, True),
    ('21', '64', 'w13'): ((1, 2304), '94d0af1de7f5348405c88862a2dcacf5aaac3ed5819e3abae80c99c76fd342c1', 2304, True),
    ('21', '65', 'w13'): ((1, 2304), 'fce5fba3b6bbd7592c862dfff05581f7916d7a28173a982a0f73bab94a02c2a1', 2304, True),
    ('21', '66', 'w13'): ((1, 2304), '96690629c976f0a7eca8be9b9e4c5ee037d8d4f3cefe1c923d3ec9fc1a0e0dad', 2304, True),
    ('21', '67', 'w13'): ((1, 2304), '49c60594d886315222e2c74977d0a74afb91a4d1afc598c925b5fb124d3ea170', 2304, True),
    ('21', '68', 'w13'): ((1, 2304), 'f906d2217b04b7c112de2ec3057f2dcba22077ff94599b2420882f3332474cc2', 2304, True),
    ('21', '69', 'w13'): ((1, 2304), '77245d372aac9858acd684465f13e118ce1596735ae3d97df2fa1ac0bdd172ee', 2304, True),
    ('21', '70', 'w13'): ((1, 2304), 'd7e312e467fd318f4c8a3516cfb97628dcd04c520a86484d6f83ac692df74cee', 2304, True),
    ('21', '71', 'w13'): ((1, 2304), 'e3cb87d278be330e1dc22fa71d26bc2381d7ca127027dddc2a2b127960e2889e', 2304, True),
    ('21', '72', 'w13'): ((1, 2304), '7046368f7cf7f3185bb5c13657eb11eae78dc5438cc972ca6f52c8d0f02c5a4e', 2304, True),
    ('21', '73', 'w13'): ((1, 2304), '5606bd9f3bd8b2e62a55144026524bf680d528759a60f060a807f39d59fa0ebe', 2304, True),
    ('21', '74', 'w13'): ((1, 2304), 'acad75ed0057712a180ad5b280b0b8db399218fab157e531e9f4717df7b24bfc', 2304, True),
    ('21', '75', 'w13'): ((1, 2304), '617b1fd23eb6198ea24db0b375b94ed5a31211761613144071c6b062baba91d1', 2304, True),
    ('21', '76', 'w13'): ((1, 2304), 'a1f083b9e5f7ebacbfb998a8203d070bf9ea9f3be6fc6de2f1e5484507c95e8b', 2304, True),
    ('21', '77', 'w13'): ((1, 2304), '6f02b75a095aa92b75b1472e47ee578ab765d4a7c3a10e2025ea1888db9c2163', 2304, True),
    ('21', '78', 'w13'): ((1, 2304), '5d5985d1e6bc4481ebaf3ecfceda3025f9cfaac6628f82400caf01cdb4765d72', 2304, True),
    ('21', '79', 'w13'): ((1, 2304), '342e2340129c58e5f450b8dee984c8bbf1c967a2ee63bb9eb7ecf93a02b12d73', 2304, True),
    ('21', '80', 'w13'): ((1, 2304), 'c3fe939e4a11603f026bcbf9252c35707a9ee7ef1f7a9b085306c5678923c43d', 2304, True),
    ('21', '81', 'w13'): ((1, 2304), '207913ae333c3e18f25de3773a0d408d08e2c33e6d66687f8218c9ce43c9aca3', 2304, True),
    ('21', '82', 'w13'): ((1, 2304), '965e67b70f0fa29e08c904bc67c042bac9671d150324144ab5dc15c5ebd5eb52', 2304, True),
    ('21', '83', 'w13'): ((1, 2304), 'f28c804ddb2407b7d944174a7720964cb404514a2933ebd773a63b72ff6c5518', 2304, True),
    ('21', '84', 'w13'): ((1, 2304), 'a1e10d3a1155892232689727f856ac246f6b12780d15163a1ab18a88d7e5bdb9', 2304, True),
    ('21', '85', 'w13'): ((1, 2304), '2c4f7728bc9c96ddb6185e89c139ef2f93dbc390670b6fee67aea374cc94eb6b', 2304, True),
    ('21', '86', 'w13'): ((1, 2304), '0ec142f86686e89fbfa6c98e0a767e2262ae650cba7dfdc64153a4c631a36bcb', 2304, True),
    ('21', '87', 'w13'): ((1, 2304), 'b6a1a53c46852d143afb740b4c695dd90b9f6f299555393a1f17c2fb2692f298', 2304, True),
    ('21', '88', 'w13'): ((1, 2304), 'e94decd9d1c2e4c3554f2fde2b3ddefb53dd770ab78cab99e96ecf1646712040', 2304, True),
    ('21', '89', 'w13'): ((1, 2304), 'd3226cf1dd483b8184127191a675d162742f8f21098709369854f50280e58ca9', 2304, True),
    ('21', '90', 'w13'): ((1, 2304), '767dfe7cfde29884b5638e26dad05114efc56e45003e4b5f54d6b32c1e896609', 2304, True),
    ('21', '91', 'w13'): ((1, 2304), '7d89ab94e4cac03c8c59423be86d69b803691d9c7b3148427fe3c10f4da620b7', 2304, True),
    ('21', '92', 'w13'): ((1, 2304), '09b50cad34020dcc63d42ee7e906147a39c402bec2fe276c40b44a4e40ffd345', 2304, True),
    ('21', '93', 'w13'): ((1, 2304), '7d40d713fbe4869ce69f4ea2d7896f0b74c8368f2d3a1a5d2dd26225729fc51c', 2304, True),
    ('21', '94', 'w13'): ((1, 2304), '028bb756fc3d40f58595cc23500a442c43eaee39cfd5ac086e1201000d4b9f2f', 2304, True),
    ('21', '95', 'w13'): ((1, 2304), '9f1a44619afc981261af1c31db7a1f63ac509177d63326838688c5559882507c', 2304, True),
    ('21', '96', 'w13'): ((1, 2304), '6938c26f36d936e16efc3782bea9c7dbcda475236008431585ec61c041b4e704', 2304, True),
    ('21', '97', 'w13'): ((1, 2304), '37667db97a3b8e7bfc695450e3c19191dfa3f5137fd2ff022b3b49e20088a223', 2304, True),
    ('21', '98', 'w13'): ((1, 2304), '5f335a12b995b547769435a31efb6419c37a19a50da2aa0c52d4e44844efcc64', 2304, True),
    ('21', '99', 'w13'): ((1, 2304), 'b8034b9b5ad294f2ec8cf38879e3856e0990c05a82fe8cb40041bb596f5e16a5', 2304, True),
    ('21', '100', 'w13'): ((1, 2304), '49471dc1ec40521569b86f0462873afecd417bf843ca5f52befe16dd1b1c2136', 2304, True),
    ('21', '101', 'w13'): ((1, 2304), 'd6c056cd615b9da8e0b977ca3cb766108c6d9154809f584961e575c6c7207e08', 2304, True),
    ('21', '102', 'w13'): ((1, 2304), 'f973c987de6508872eb02430b1c1db8bb35f3fff713d799b8ac69cc7a427b33b', 2304, True),
    ('21', '103', 'w13'): ((1, 2304), 'c19b2f2aa2f98b841c7fcc76196e9dd269e967dc973a25f5c6a01158968b22d0', 2304, True),
    ('21', '104', 'w13'): ((1, 2304), '91d0157ae6cfa0d615a90f7a241820af247530b1536efae81d8df4e64dd1451a', 2304, True),
    ('21', '105', 'w13'): ((1, 2304), '8e5328d02d7c0a7c3493c062aaac47e91088d0d226cdbc1fac225157d04e7db6', 2304, True),
    ('21', '106', 'w13'): ((1, 2304), '07f240494fe3fa7b7ba89591112477d1c2540720621f34632a0a026ba0e1d698', 2304, True),
    ('21', '107', 'w13'): ((1, 2304), '096c0c961d96f2856f7d926c9d1c1a896a5b971e5679ce6f304f3d6abdb368c7', 2304, True),
    ('21', '108', 'w13'): ((1, 2304), 'b984a33f4c85225bd81c2ae0e39263dce915fb77a60791dccc86fae95ac04461', 2304, True),
    ('21', '109', 'w13'): ((1, 2304), '28bfc7d32954334dd61c7941d179516ee8862487336ead829694fa15284c2751', 2304, True),
    ('21', '110', 'w13'): ((1, 2304), 'ab0286d653690a73cb481f3b6c37086c25eb3fc6a687653059c3aeb59a4109e8', 2304, True),
    ('21', '111', 'w13'): ((1, 2304), '58b0cf6b1e08ab1a8fbb4d43e878e0a63c286e6cd279cafb9fb4ec150f89c6ed', 2304, True),
    ('21', '112', 'w13'): ((1, 2304), '882fbfd97dcb72534e6b99860a9b2c5269ca2b391433878f86d56dfc3a5d2bb6', 2304, True),
    ('21', '113', 'w13'): ((1, 2304), 'c382bb1914424cf858b5b0b082b6fb8b1140f6a11a397ff42be3333aca2137ab', 2304, True),
    ('21', '114', 'w13'): ((1, 2304), 'bc0068db6e27a39cb7ad8888cf655385fce3b45a8d8150d15496ec5214339ae8', 2304, True),
    ('21', '115', 'w13'): ((1, 2304), '3c4ed2635954abe8736dc3c702f731d9322e9aec9799500f8461b6597b00b9c7', 2304, True),
    ('21', '116', 'w13'): ((1, 2304), '5fc0cfbda149df9736e9b9c980543017b29722cb58c21de0aa8cb1e91f232148', 2304, True),
    ('21', '117', 'w13'): ((1, 2304), '3bab042e1825744ce22f19636e6c6612599cad7cfa872c9b86339d1d12d45efd', 2304, True),
    ('21', '118', 'w13'): ((1, 2304), '9dd0b7d9670013d46e8bb6019318c8776d16609652a7a9393403dfac3423ec50', 2304, True),
    ('21', '119', 'w13'): ((1, 2304), 'e245fd9a02bbae7daf8e1a57c795965fdb0eb38ce1d37c64074d5e18203392fd', 2304, True),
    ('21', '120', 'w13'): ((1, 2304), '91ffa9cdde4da47952d3f8b7fc9be4f4296f49eb9b21bf56f7128a801260a490', 2304, True),
    ('21', '121', 'w13'): ((1, 2304), 'f1508f1858aab5ae1b238266b9876251ae7855f9681481c04ae19931306c5fcc', 2304, True),
    ('21', '122', 'w13'): ((1, 2304), '1f2fef72ecaccac9f22134cd572ed53d4aa85ef1cc5d72b4c1f5a5a7a61fe80d', 2304, True),
    ('21', '123', 'w13'): ((1, 2304), 'a12657be2ed106c3b103ee8eba781be1fdb75fbd5a3e4ff2fb9ba386cac28de2', 2304, True),
    ('21', '124', 'w13'): ((1, 2304), '1b57a110f44c43084aba1108d08659c53e3bb6093ffbe5cb619bb65dcee58e5d', 2304, True),
    ('21', '125', 'w13'): ((1, 2304), 'cdaec021fda0d37a92333df4d2484054d0e986aef5ae58df7980365fe303029c', 2304, True),
    ('21', '126', 'w13'): ((1, 2304), 'd2ad5999241757033dc2978adb764667026c370a07f49b57331d16b466def29d', 2304, True),
    ('21', '127', 'w13'): ((1, 2304), '5bd2c87853eb9d098ac64973eabc913cabd2346d6620b1d1f4ed557f5aa4bc24', 2304, True),
    ('21', '0', 'w2'): ((1, 1152), 'e34e2793783aba96467e086430ccfa9701d40da21868e040516168948420161a', 1152, True),
    ('21', '1', 'w2'): ((1, 1152), '0620679ad608ddd41652215dbb32bbad24b135c2d629067ec1dc3d7d700dee3b', 1152, True),
    ('21', '2', 'w2'): ((1, 1152), 'fb90ac5f18024fdc49bb6c2d10feb4b7a2c130e37cd938804d1a3e2b17b85089', 1152, True),
    ('21', '3', 'w2'): ((1, 1152), '8199cf52d31aa3bdc98cf452a207e22b525f8fb16e9cacfad7b578a908396f97', 1152, True),
    ('21', '4', 'w2'): ((1, 1152), '3a20a0e1d89d08856ef5004244ad29005bf62d7427cb440598f14d45eb959c8b', 1152, True),
    ('21', '5', 'w2'): ((1, 1152), '3b74e92a6061788bd2ed39d186e137a881c015a7e9f0df94b3b4b8c445f05ea6', 1152, True),
    ('21', '6', 'w2'): ((1, 1152), '8f7dc333fefac363f36ce61ce1d9d2f7f237beed607cf59f1e553c196159615c', 1152, True),
    ('21', '7', 'w2'): ((1, 1152), '146b30b959ec5b48b35d035d88ecf8195b40147f1d29f83cf883355c95b2c440', 1152, True),
    ('21', '8', 'w2'): ((1, 1152), '2797bb7c81b08a6ae73b877aef3f41a6db6d9ecfc2dcac6f5723dc290b482707', 1152, True),
    ('21', '9', 'w2'): ((1, 1152), 'bac08797f92a16c1b7467781fd637946c39c4d96337015ee20694cdd4649c49c', 1152, True),
    ('21', '10', 'w2'): ((1, 1152), '5fc547f4618d65dc0f19be9972d952c9d388bf433dc158b1308fc603d6fbdb67', 1152, True),
    ('21', '11', 'w2'): ((1, 1152), 'ee33652cbf44932ee08c36dd2a5d5e3a3e84ca2d99314d0a3d90314218ae4f72', 1152, True),
    ('21', '12', 'w2'): ((1, 1152), '011cdf5d2919690e319a7c72d7e061bd106603a3ec0eef0e810d3a3237c036a5', 1152, True),
    ('21', '13', 'w2'): ((1, 1152), '2e66c75a1077e514267abdbad0404dffe17d68bb3baffcee4f6affdeb8e804d2', 1152, True),
    ('21', '14', 'w2'): ((1, 1152), '789b331633be15c767b74f4c3e3eed44dfa5152358e420483b0aabb038156c6c', 1152, True),
    ('21', '15', 'w2'): ((1, 1152), '422a2d81987fd0e77d9310ce11e490deab17dbe94c1553f47dbac8e51e34682b', 1152, True),
    ('21', '16', 'w2'): ((1, 1152), '66b6b6f2263be90d89c2bee85cd87149aeeda85cadd4008b3abb2170845683bd', 1152, True),
    ('21', '17', 'w2'): ((1, 1152), 'cd9a2c8993751777ad8a12dad94c51e7cfe0aa2fce45d198aa8ad6e16fd65716', 1152, True),
    ('21', '18', 'w2'): ((1, 1152), '9f00ae97a9ab959ef5044b7faabc514760738af5a6092001b396318b1619e1f5', 1152, True),
    ('21', '19', 'w2'): ((1, 1152), '840524cb13da247ea504b02a02a15d77d6e754b8ad60a733e28bf15673f53a2c', 1152, True),
    ('21', '20', 'w2'): ((1, 1152), '2e6fa7ae4aef057ed59a32b01b8f66772bf2f66851f0caf1acd227bff3c99db1', 1152, True),
    ('21', '21', 'w2'): ((1, 1152), '9dec6a75fb5c1028f08b472f7ba3ddc973b3285f65a5f5e7391f1f40fe3d4ef4', 1152, True),
    ('21', '22', 'w2'): ((1, 1152), '57b2d376b832323087dac4e3a22251f084a410cfa02f54c7dad95815b635303d', 1152, True),
    ('21', '23', 'w2'): ((1, 1152), 'e165d86277fa2934c9215c408fbee46421fdd0a9b78e2c33041ad989bfe77395', 1152, True),
    ('21', '24', 'w2'): ((1, 1152), '465e64c3d2f19bc80274d273fd1d047aa6e0a9f3260160fd2cd3c6a35653621f', 1152, True),
    ('21', '25', 'w2'): ((1, 1152), '1508a1aa0dbe084b4cafaa282dd9ea5c3be1d44bfdaf829086ba4f4a37db36a1', 1152, True),
    ('21', '26', 'w2'): ((1, 1152), '497304916f9bfaf9dbe6273ed0a158c95ac6a31572376a051ba04f6ba22a0342', 1152, True),
    ('21', '27', 'w2'): ((1, 1152), 'edad1cf9c0b5fd8030925cbc378585eafa4186a77358c5b75b57ca1a59cc57ad', 1152, True),
    ('21', '28', 'w2'): ((1, 1152), '21de7b86b032a8734a6e789baceff15fa18dd5ceb34630e519d3e91656e712d3', 1152, True),
    ('21', '29', 'w2'): ((1, 1152), '30a65a61b298066e29f0776e8d93c997d2690a3f5b9ce2cc1a99a8967cad3b29', 1152, True),
    ('21', '30', 'w2'): ((1, 1152), 'd81397ff20205581f024a0037049402f51b05be7df3367c619f17e8d5c5d4abb', 1152, True),
    ('21', '31', 'w2'): ((1, 1152), '3907c92f3384bb09f3ff050db4f4527ad766b9d4048cb3d2d277be9605f26712', 1152, True),
    ('21', '32', 'w2'): ((1, 1152), '00dde95c1ac945ac7556aebd39c5009248246a3ad6b12ebb46d5348e81792e55', 1152, True),
    ('21', '33', 'w2'): ((1, 1152), '989738c7580b7d7bbc22c50cdbfceabdabfd806fb93cf001589d0c70e2ed732d', 1152, True),
    ('21', '34', 'w2'): ((1, 1152), 'd59897ff0b40da0f3d8f8682acd15442e8dcf3be1a8d7017778cdad0efff3b0a', 1152, True),
    ('21', '35', 'w2'): ((1, 1152), '636e13489c9db47445dbb38b7d15c34bc839844424f899bdaab82d4056c9aa6a', 1152, True),
    ('21', '36', 'w2'): ((1, 1152), '5d7199ca08138aabaf3ea5c499019336e221c87317ca7f1871db4ffd8f55c9ba', 1152, True),
    ('21', '37', 'w2'): ((1, 1152), 'c6bb78126498dd72d0b3ea534dec72e7a52a0fd341f290a91dd111a248e77aa8', 1152, True),
    ('21', '38', 'w2'): ((1, 1152), 'cd8ddb67f85ffbc101c45b26691ea25191587990dd2d83515b4a01539144e98f', 1152, True),
    ('21', '39', 'w2'): ((1, 1152), '42df7d46c2135685c7fe5f7d337034e1eaeb2aeb6125d3d2523ee6ed37abf688', 1152, True),
    ('21', '40', 'w2'): ((1, 1152), '1a2fc9a2c0bc0bbd99fb75bfcdee18d35614ebc2c18e27e096d4f8c7e41d05ab', 1152, True),
    ('21', '41', 'w2'): ((1, 1152), '54bfd0bc44dc53b6439c24f140707b6fd5059329c21f69a9992bb94a4697ba0a', 1152, True),
    ('21', '42', 'w2'): ((1, 1152), 'e843673cec1c72cd73d836be8efd4c1e7908d0e5236f76ac8ce6984360c056af', 1152, True),
    ('21', '43', 'w2'): ((1, 1152), '6773ce4fa3181f2eefccb7b8a45255d0f25dd2e5cf05fe72b0c3ab8d69278287', 1152, True),
    ('21', '44', 'w2'): ((1, 1152), '214b44c2e79e05ffa90d0ff642f298316ddbe63567a9c4623d2c3dd402be1185', 1152, True),
    ('21', '45', 'w2'): ((1, 1152), 'b790b94447d42be3595109157d01fa3d1d0fc49451668dc18006d8ddd485fdcd', 1152, True),
    ('21', '46', 'w2'): ((1, 1152), '93338cb6dd10ad31e90663d53c08fd6064247d25d6c5d28f6c070e64e5dcae95', 1152, True),
    ('21', '47', 'w2'): ((1, 1152), 'b2feb257db9fd1f92f4cda016c64e59c2c70021579a5fe4c883f48729dec405a', 1152, True),
    ('21', '48', 'w2'): ((1, 1152), 'ed793595bb9af89b4bfede988dce446ae4ecc17155840fa4e0c3a1a9e18c8131', 1152, True),
    ('21', '49', 'w2'): ((1, 1152), 'b3b25e062d958a56cf746e38518a4694c5c7af7eab7dda01b4cac31f9e2c0bf9', 1152, True),
    ('21', '50', 'w2'): ((1, 1152), '131005f2b6a449ca3d737279f4e2ff367752d25099449570b277cc6d24dca740', 1152, True),
    ('21', '51', 'w2'): ((1, 1152), '54ad9e93ab022cac48a50714267acdf6a2822f75584b5f3438fa32f8cb2a54a1', 1152, True),
    ('21', '52', 'w2'): ((1, 1152), 'a4e5f24262898aea08daff1732b7030056bd4aaac8061b24f498cbcd996e609e', 1152, True),
    ('21', '53', 'w2'): ((1, 1152), 'b694c55fd50ee0969124649b34125110b2ea0f8bfbb59c4b15c11ce2b64fe41c', 1152, True),
    ('21', '54', 'w2'): ((1, 1152), 'afd4acf8e3896ea6519723048e7364db69dc31d5ad2a849ae6e4e3685738a859', 1152, True),
    ('21', '55', 'w2'): ((1, 1152), '91c128cb13916a3cf5a79f6466bb1e6b713d2ec96f2e79bebf3d6cf5d00714f9', 1152, True),
    ('21', '56', 'w2'): ((1, 1152), 'fba50d23b81a6c90ead78c46847c65361d5c7ff90986d4afe4afd29e5e6f5fc5', 1152, True),
    ('21', '57', 'w2'): ((1, 1152), '6a19c9efb72daec66d95195751cf92c464914058f5b779a294fd36c55e2afab6', 1152, True),
    ('21', '58', 'w2'): ((1, 1152), 'e2be328c4a13c1776d1e0477eb2a670440b5b6d66fee7a17ffea7f052a7eb519', 1152, True),
    ('21', '59', 'w2'): ((1, 1152), '8d556e03a5c80de15511b94346861a126213e341a3710040410eb9240e2df5c6', 1152, True),
    ('21', '60', 'w2'): ((1, 1152), '6b4e40ff8e2bc0941d60c8d53842f3daa1d59e3f35fe2f6306c5cdf744121125', 1152, True),
    ('21', '61', 'w2'): ((1, 1152), 'de587e4663329562d06103f8fd78f14b114b960d3b7514bd86127908a41cf9fe', 1152, True),
    ('21', '62', 'w2'): ((1, 1152), '0515830e68f5fec7b0aad6b37a9d7c3c70482619b9ce551883ca7b698eb0b5c1', 1152, True),
    ('21', '63', 'w2'): ((1, 1152), '7bdbb4bad3ea3a9043a81c8dcf57a8518008ebced4626cd7330758830ef5a11e', 1152, True),
    ('21', '64', 'w2'): ((1, 1152), '7bfa2345afd9d1004f5b62e2ab78f4451238afa91b027bae163493777e29486c', 1152, True),
    ('21', '65', 'w2'): ((1, 1152), '3cee4a76c7169c7a68e6a63aebb56f247d1dec939aab546486f99a3961e1a6b7', 1152, True),
    ('21', '66', 'w2'): ((1, 1152), 'ac2eaffefd470e5133aa04e35677de503bda87a8325b81e4a5a6ccafd07745a7', 1152, True),
    ('21', '67', 'w2'): ((1, 1152), '2be4fe9fff80aeddb45432f0e833ac0c5c49ea021d2acc2c384baafceb8f30d9', 1152, True),
    ('21', '68', 'w2'): ((1, 1152), '2e40875886e48f7ca268ec6f8388259920520308e055630e7d276143281bca1d', 1152, True),
    ('21', '69', 'w2'): ((1, 1152), '4c2bf43e7f2e2ad631db3f62e11616d9cc806f44c4f45c9100f1e7a3d61d037c', 1152, True),
    ('21', '70', 'w2'): ((1, 1152), '4c6c06eb968b371d00a1fb6af71dc493bf1ecee4995450afb3f4f3fc834285e8', 1152, True),
    ('21', '71', 'w2'): ((1, 1152), '14fe3a80ecb7a69210a36218b45ea8412ee6d4d8fe20ebe3b25a14c3703a08f2', 1152, True),
    ('21', '72', 'w2'): ((1, 1152), 'dce3314c81fcfb41d9d8997722218efb430fad77b71f19ff4d082e41ae3a7c00', 1152, True),
    ('21', '73', 'w2'): ((1, 1152), '6c1ec3e3b74d37671153a4020173bd8cfd3d4876543c3da94f406eb45256d87d', 1152, True),
    ('21', '74', 'w2'): ((1, 1152), '00893f84290526a3bc35874a3303d489198f201e28b245326d852ec6f989d839', 1152, True),
    ('21', '75', 'w2'): ((1, 1152), '472f92fdb71bdb1c23942e2e75b175f26b96298f23271b6fcc74e755fc60be0e', 1152, True),
    ('21', '76', 'w2'): ((1, 1152), '039835895df7f36729958ee58c2d2e93ed1e591c04cda629a9847d9264183fbf', 1152, True),
    ('21', '77', 'w2'): ((1, 1152), 'a78ba94cfffb52527704eba5c632ccefb8374777419c7b1f0bd4f1c1abeef1b7', 1152, True),
    ('21', '78', 'w2'): ((1, 1152), 'f6362442346d49e25592ffdd6ac1e762bb86429bc5626822f90e585869bf325f', 1152, True),
    ('21', '79', 'w2'): ((1, 1152), '501c5b80ef7a85a39a60b5d03e6e3dceb20420c622794cd4469edc6935afc402', 1152, True),
    ('21', '80', 'w2'): ((1, 1152), '61c49060a2f88685a2ab8ae3faccdbf96d48ca8e14b90285317b9e84b092d2fd', 1152, True),
    ('21', '81', 'w2'): ((1, 1152), '6ae6fd78dbbd7222c82c57a1a7a3deb3909ddb89084d979f9eb3b8f1d54cac35', 1152, True),
    ('21', '82', 'w2'): ((1, 1152), '06a147e1fac15a40ef922c9623c45c9ce17f577a2049d213419b968a6d987994', 1152, True),
    ('21', '83', 'w2'): ((1, 1152), '35d20ac5a07d7e0434242deaeb2b5c2331265823cf9db300e47247047906439f', 1152, True),
    ('21', '84', 'w2'): ((1, 1152), '5ff85bdcfb82576ad64efcd673d4b288ca6945c8376f827949b903223bd75c13', 1152, True),
    ('21', '85', 'w2'): ((1, 1152), '6e7a64b64d1ac3d87e4e4b506d4b04dcc5ea668989102fa5d00ae3e2a7628e0b', 1152, True),
    ('21', '86', 'w2'): ((1, 1152), '4aceffb9cf6b66932893e134bee41892509c98efd29193d0252c1a3d3f3eb2f9', 1152, True),
    ('21', '87', 'w2'): ((1, 1152), '70e02189219bb3da2bf1a3724a9867a0fddf46ed6e0bc73f3d5571400af5ecf0', 1152, True),
    ('21', '88', 'w2'): ((1, 1152), 'b9bf07753fb9dbd6249629a0688302c410c0e971b45ea1445ff85c7ce04da1ff', 1152, True),
    ('21', '89', 'w2'): ((1, 1152), '53a7a4a52cb81418dca749910d80399dcfe49e0545b02d10a423d8fced4e330b', 1152, True),
    ('21', '90', 'w2'): ((1, 1152), '505c52caa3c59b05b1fd10d4036b6de9adcb2699c33c3ae082a29067e4a3b7eb', 1152, True),
    ('21', '91', 'w2'): ((1, 1152), 'de5a9ee36a177e0bbe83e639153530ad26e7bf754382c14ff7b6569653f4ffac', 1152, True),
    ('21', '92', 'w2'): ((1, 1152), '9a49372689ed66bf5abd434e4f0ce34cdf2ee1f673fcb65ee37adffbbb33ea00', 1152, True),
    ('21', '93', 'w2'): ((1, 1152), 'bc86dcf6e15d76edfae0c91272a7abb3732f2cec2e6cb00a6c456be3ed0d034f', 1152, True),
    ('21', '94', 'w2'): ((1, 1152), '54260aab04b15319e42fcebdb0d1a49deeca95fb1402490eb7bc28a33fb22757', 1152, True),
    ('21', '95', 'w2'): ((1, 1152), '25e5b42f641c9259db59229b122de5893317de312f7dd66f1bfa6cfa2aafc990', 1152, True),
    ('21', '96', 'w2'): ((1, 1152), '19fd3fe6f02a23b22745c1a3d54f8f0770efabf7b2eb32a6c1996a3d857a4444', 1152, True),
    ('21', '97', 'w2'): ((1, 1152), '23ad173d5081a488bfaad057b257e2214892bd167b894f4ae4529c1ec38f4b75', 1152, True),
    ('21', '98', 'w2'): ((1, 1152), '1dbe65b729610aced68c68f83b0a4aafb59a62dd4dd9d6f0f172fd756736f9db', 1152, True),
    ('21', '99', 'w2'): ((1, 1152), '84d54bb5a9fb64787ecf435f2977456381eef36de769ea0b5507d292e27d41b6', 1152, True),
    ('21', '100', 'w2'): ((1, 1152), 'b651e0b6f55448161aaa301bc23badc7d174c88b72ac1d026603851ad0f2765b', 1152, True),
    ('21', '101', 'w2'): ((1, 1152), '324c74762292d77a2ac626accfa9fb26782ec61822095a0aa629cc8f458c93fc', 1152, True),
    ('21', '102', 'w2'): ((1, 1152), '3fa18bb70bcf8f18a0fadc4616811e77e9bed0a5d9fc030ce581efde6d1eae18', 1152, True),
    ('21', '103', 'w2'): ((1, 1152), '302697249f1ce05f0a6453bd48a3ccb13efb87d7d11e7a52a7f857c2398ab2ab', 1152, True),
    ('21', '104', 'w2'): ((1, 1152), '2d7e73b36597fc13d1b6fedb6595c91a02ab8574d8437972d6ac05831c172dae', 1152, True),
    ('21', '105', 'w2'): ((1, 1152), '0ddda9ab10af15c67f0fdcff961182fbb4b522e70b9a9712f268418dfc8fe38d', 1152, True),
    ('21', '106', 'w2'): ((1, 1152), 'e950d2aa227354b01679a3611ee19371594fddbaaab4ef9506adb2dda2ee385f', 1152, True),
    ('21', '107', 'w2'): ((1, 1152), '7f474e70c29b494e759ca082b4e9b7ee1645fca264727323fb20eb09526b9d38', 1152, True),
    ('21', '108', 'w2'): ((1, 1152), 'd2c04889acf2827f6ad59a2c44172f626f1725aeec8f082c29bec427388dbaf9', 1152, True),
    ('21', '109', 'w2'): ((1, 1152), '2f2fd6e3bd07d1add8b4887146e5f71b71e0b089356317002ee01c090570a591', 1152, True),
    ('21', '110', 'w2'): ((1, 1152), '91f62d76354bfa29ae54d80ab0db752190e568e44604e4d93e6d86820d2d226f', 1152, True),
    ('21', '111', 'w2'): ((1, 1152), '2112c042a4ee04485c8699d98ad8749c6f5ffe25f971c3a1a9a720a3d6e9643d', 1152, True),
    ('21', '112', 'w2'): ((1, 1152), 'e78d1f962c0ad2a705174b7ea50fb5a1f14eb15a03c6e570bff15b37ba662f9f', 1152, True),
    ('21', '113', 'w2'): ((1, 1152), '7a2857f1faadc9378cf8a4e20368b507b418d6a3b653b273accecf8d96b749af', 1152, True),
    ('21', '114', 'w2'): ((1, 1152), 'ea28b05e5fdbbe60ff16e71982e0dfb4d5ac07d49a3381c6b9224b4fbcad7632', 1152, True),
    ('21', '115', 'w2'): ((1, 1152), '6a98a6220e42c49ba2fca83070d735c202536a1f42ce0c6a752538c8d1a150e0', 1152, True),
    ('21', '116', 'w2'): ((1, 1152), 'c8910581c842cb511172a99f38fb990d35de48443934a9c3700bfce6c793d417', 1152, True),
    ('21', '117', 'w2'): ((1, 1152), '8d76746ea7e34b670da6f593e68b9e41a4966584186fc3adce6695a9b538bcb2', 1152, True),
    ('21', '118', 'w2'): ((1, 1152), '78392683c789f57c75394815254d26924250307880564c72df99b7ec172a49d0', 1152, True),
    ('21', '119', 'w2'): ((1, 1152), '51736a552725a0f6c7af3335529e67e5f1d77165109895ff36345a143ed4291f', 1152, True),
    ('21', '120', 'w2'): ((1, 1152), 'eabb85173bb01cb38d7b87b9956736f4af7be822a9c16a26ccc52be589e79043', 1152, True),
    ('21', '121', 'w2'): ((1, 1152), 'a1df1fa9e8433def0cad62f3c55a31aad696703db3ecaab31a33671f959e4030', 1152, True),
    ('21', '122', 'w2'): ((1, 1152), '022b5228ae9e7f86d2e165fad8d6cca750fcef80a62c378be5c30db5a11348f2', 1152, True),
    ('21', '123', 'w2'): ((1, 1152), '8a8f81ddfbe01e4ce578e1029433707c8819544af6531dc8240c509a2c0feef0', 1152, True),
    ('21', '124', 'w2'): ((1, 1152), 'b0c729fbbf2b0dadd9ecef066079069819611ac32c4b7e96bf2b0837b13f932f', 1152, True),
    ('21', '125', 'w2'): ((1, 1152), 'd5bc7c0c99ee01b80cf65532f7a79980b53e0c7a1e981b5c77c13b812d7d971d', 1152, True),
    ('21', '126', 'w2'): ((1, 1152), 'c178a6597ab1a6048a646c1d126663aaef7294a889b2372ee0f3a16785f0e7d9', 1152, True),
    ('21', '127', 'w2'): ((1, 1152), 'e830e637f0fd85bfd7d3e11b9bae9e91d303d21da2d520d619707bfdc9997957', 1152, True),
    ('22', '0', 'w13'): ((1, 2304), '3574102ab7f712a63cd0209531ea5e065b577c8484c1051b14bcf785958a4685', 2304, True),
    ('22', '1', 'w13'): ((1, 2304), 'c4d4ea1a56df79323bd3d14e17c1c30b4918409149b988c5766268e72f88f252', 2304, True),
    ('22', '2', 'w13'): ((1, 2304), '3fe3b0509be3e27b69aaf41a8e0bc1dfec9f5127461538d786ec8e68a89e263d', 2304, True),
    ('22', '3', 'w13'): ((1, 2304), '592e8b95b25c19b217841bd3c4031cf9f1cebf2265e5b8287159d50289cd5c86', 2304, True),
    ('22', '4', 'w13'): ((1, 2304), '35877f8e34b9f476e69b13ee85eb28acdc94edf7f7ab469b2c4217c8b8e8127d', 2304, True),
    ('22', '5', 'w13'): ((1, 2304), 'c05fa287b39254c012a8b3c1598840b79093e119bec6cf7e40802a569aecdaa1', 2304, True),
    ('22', '6', 'w13'): ((1, 2304), '76dea193569f164398b06da24d5fc984f6adf53a3a9bf555dfd2cf3f133a5858', 2304, True),
    ('22', '7', 'w13'): ((1, 2304), 'fb8f8fd1949caf01c27566ac78f44736c9ecf2d62d4ded87a0b731fcc4933ab9', 2304, True),
    ('22', '8', 'w13'): ((1, 2304), '1f751213e04d5ff323168a0826bacc0183d632ddc9a63bf7c3fd8ab687641595', 2304, True),
    ('22', '9', 'w13'): ((1, 2304), '9c5362331f963101c7ee87d8efd7300070ea3c227a28250704451b859fc4d344', 2304, True),
    ('22', '10', 'w13'): ((1, 2304), 'fdba48f877c3d2b81505acc6b42ce4375beb8b15b40ca18d3214852993edd574', 2304, True),
    ('22', '11', 'w13'): ((1, 2304), 'fadebeefbeb08097a9747ae8d8cd7e1986324a7a57bd12f3c4a93be17a6f66c0', 2304, True),
    ('22', '12', 'w13'): ((1, 2304), '8a51cd70350c37c4f2876af6298e7e63062b06c6b7873acc892dfc000cece187', 2304, True),
    ('22', '13', 'w13'): ((1, 2304), 'a23a43bfda2b94ea855a75d7cd41c6560514ddc367ab32c83a56c7b1a2c5d833', 2304, True),
    ('22', '14', 'w13'): ((1, 2304), '8a7f3fce7b17bbc1645a88067a481ff15bdb6d73b566f7426025f7fb48495d9d', 2304, True),
    ('22', '15', 'w13'): ((1, 2304), '50dacb621ec4e181e051727ccca9015954bf54e386a76a9eb85fba715454dca3', 2304, True),
    ('22', '16', 'w13'): ((1, 2304), 'd4d91ff3a77af2584ec19013def1b629832a30d139197c41f574b1c91e70e228', 2304, True),
    ('22', '17', 'w13'): ((1, 2304), '42dc4d4bf46a3bcfd78feff798d78b66ba489f0281862cc169c6d5aa56e1dc15', 2304, True),
    ('22', '18', 'w13'): ((1, 2304), '4ed660feb7daaa59e847a288d43d8eb637a4a6a9028d804e335b32a4a809f9e6', 2304, True),
    ('22', '19', 'w13'): ((1, 2304), 'fd450293a6157994a623f08ca665b0aaed172e120f29bb1a4c2da797666ec5bd', 2304, True),
    ('22', '20', 'w13'): ((1, 2304), 'a99990d60a68b5a288995d163e80b6f78b28c8bdf85c597787a64a657b2dbab5', 2304, True),
    ('22', '21', 'w13'): ((1, 2304), '644b698dda20b140730e625512b9526375b29a2fc0b78bb09d0aea2f51469d11', 2304, True),
    ('22', '22', 'w13'): ((1, 2304), '106d45cf627aafe3d61bd62279b0288608ffdbdc6386f0d4c67cd6f68ad1e51c', 2304, True),
    ('22', '23', 'w13'): ((1, 2304), '450cdba6ac14a06fadfa04ccdef2971ca0b0e758e0af1f1f79beaad76649beff', 2304, True),
    ('22', '24', 'w13'): ((1, 2304), '2aa04ae88c206c29892850f1fc44008f8c334c95459678fa3953597e9bad3752', 2304, True),
    ('22', '25', 'w13'): ((1, 2304), 'ee170f44c8e1f320b1ee5af1d0c74876e9b6a670ae548f146e29ea1de1fd11bd', 2304, True),
    ('22', '26', 'w13'): ((1, 2304), 'f04bc9ec60484d734dafed90d7ecd89cbbc758cc5068729efd21e17e6be5b145', 2304, True),
    ('22', '27', 'w13'): ((1, 2304), '39c93557c672f5be110059c2b9da5f29e907bb541f88708580fab2ef60e785fd', 2304, True),
    ('22', '28', 'w13'): ((1, 2304), '053ad77e78a9edd16fcfce7cbc6e8003095726cc85e3e10dfde0736ada23a45f', 2304, True),
    ('22', '29', 'w13'): ((1, 2304), '7f05761749ab25d1f2229345f21544058d4ef91b3c9fcefa4a2663fd9bbae451', 2304, True),
    ('22', '30', 'w13'): ((1, 2304), 'f1b83be5dc9b9fc0170f6df8437bc21d7f97fc115a97d1ab549dec326efd5fc9', 2304, True),
    ('22', '31', 'w13'): ((1, 2304), 'a262d4a7788f15c503087e3e215ed2328bd15c889c03ab99d6b8b3419db483c9', 2304, True),
    ('22', '32', 'w13'): ((1, 2304), '1f494630b23810f7932d45eca2ada187af791109cc79fbfaa8929b1e36d34c27', 2304, True),
    ('22', '33', 'w13'): ((1, 2304), 'd6caac5475c8ba923157c79326bbaf05b159280be2ebc6a8c2916fe199f5a328', 2304, True),
    ('22', '34', 'w13'): ((1, 2304), '18f3a20bcb6b8c83429ee79588e3dc0fd61806f0c99875e1e565ed9ae984fedb', 2304, True),
    ('22', '35', 'w13'): ((1, 2304), '3ba724d110d8929549805c8548d64c0ce0ebc1219d5a17f51c30987af47e9f47', 2304, True),
    ('22', '36', 'w13'): ((1, 2304), '9d3887f097f43d82d416f58ed35d0405ad85898ed0f23a606abd0c4033b7bf93', 2304, True),
    ('22', '37', 'w13'): ((1, 2304), 'c76d647caa3281b7b9c199b29d25295e04e5069108f9804db67ce69b60f4f90c', 2304, True),
    ('22', '38', 'w13'): ((1, 2304), '863ad6dfc43b0ff9779b2a0830b9cf22d959a59e7c6ffe4b6698e10bf6da1b54', 2304, True),
    ('22', '39', 'w13'): ((1, 2304), '326cefbbfb7f41b07cc19be08efa305bfcdf9bebd2d589060f0bfac1f1727693', 2304, True),
    ('22', '40', 'w13'): ((1, 2304), '7398a8a0af95a3f0861c37bcf1ff7cd1ce8a26c14200d6dd11bed6ebaad72fd3', 2304, True),
    ('22', '41', 'w13'): ((1, 2304), '464fb70cf4c33690171a6c4e47e8f0563294b892b88822bf030e35fe6213bd04', 2304, True),
    ('22', '42', 'w13'): ((1, 2304), '3f134a54dd12e21f7930b65b47cc6020a61115d74b4ac1695ad98ed679cdde0d', 2304, True),
    ('22', '43', 'w13'): ((1, 2304), '93ecd4059985aa260863a06fc27dd48f7a249660930d8589454832c23e192e97', 2304, True),
    ('22', '44', 'w13'): ((1, 2304), 'dfa2821d478696a6e3e1a39d6185f8a0999c34e3da8af78ffeffc3a8adcc6a01', 2304, True),
    ('22', '45', 'w13'): ((1, 2304), 'c7d8a14121f2cecdfea87e8b31c5cc77b2efb7954d20092898eb1d4956f2d5f0', 2304, True),
    ('22', '46', 'w13'): ((1, 2304), '029768ea648cb6ebcbe0a64b372b10a0d04e92284874d77a082ef070954bbac6', 2304, True),
    ('22', '47', 'w13'): ((1, 2304), 'eca5f6b91353a82056062a5dd924c0f332219342d4a889535d2e88d72e287b5e', 2304, True),
    ('22', '48', 'w13'): ((1, 2304), '13abef6b36365ffb56104e996f42c21f20db9c68bf5683a1e64fde88bb8529dc', 2304, True),
    ('22', '49', 'w13'): ((1, 2304), 'f8c6864145c8767d07a82c518d070eb5ab8e50e0b5a76cb6aa20c18d990d6076', 2304, True),
    ('22', '50', 'w13'): ((1, 2304), '3cdd0486e6186475158b8923e89bfdd34e6e7ed62bcf39af71a11d1caf08cc40', 2304, True),
    ('22', '51', 'w13'): ((1, 2304), '29b7520f8d63dd9ab16f65397a8e338f94b99fb593fdad294f9fa953a65e9fd1', 2304, True),
    ('22', '52', 'w13'): ((1, 2304), 'f8e128cd80cf33de60382fbc801b3056ba99be96d72e5a54dab9733fa8753389', 2304, True),
    ('22', '53', 'w13'): ((1, 2304), 'fa2e1012e23a9194f843eaf6b09066d3e5725ad0e808a4ecd65112e213dff9bd', 2304, True),
    ('22', '54', 'w13'): ((1, 2304), 'ba5741713dcad37801acc02bba2719c01e7cab5310eb88a665d9d73acc1a9f08', 2304, True),
    ('22', '55', 'w13'): ((1, 2304), '6df977f4a81b8a72cdc7904c887a8ea44de5f7fde3f99c84343a971fb1fd3ad7', 2304, True),
    ('22', '56', 'w13'): ((1, 2304), 'c246d2efdd3f96841c0f8466698a9a6ae0d9ef6445b0b146038c045287be15f3', 2304, True),
    ('22', '57', 'w13'): ((1, 2304), '9db5852331686bf45a2d843ebbe9e9b25117e2444c2c49b63bd9760cfecf931b', 2304, True),
    ('22', '58', 'w13'): ((1, 2304), '6f66c79856ac0d0c5b8a3cc777cd14f28675583df65d83f89f17a6ae49d9e298', 2304, True),
    ('22', '59', 'w13'): ((1, 2304), '5c6cbb15486654398622e542db090ab26f00c8f6c8be36ae9bac21642bde7364', 2304, True),
    ('22', '60', 'w13'): ((1, 2304), '88c495f0b0974a932e618e3aa55dc46b9c9777d057d4bea630acad5e13b6b1b2', 2304, True),
    ('22', '61', 'w13'): ((1, 2304), '524f8b86cc29be9943e807aedbcdf3a678f595348b178b304cc98de7e5079783', 2304, True),
    ('22', '62', 'w13'): ((1, 2304), '17031728f7f407c8ff220acc2aafa7ad7160bd398dae791ea074d2475d9e3b33', 2304, True),
    ('22', '63', 'w13'): ((1, 2304), '31d5ee54c7cf9357aa1ec549286706092166c3e022d38b4393f0a7211d93835c', 2304, True),
    ('22', '64', 'w13'): ((1, 2304), '79080044863f6aefc39cb8b4cb3c10bba73ed3e800b8cdc57dd6337729101776', 2304, True),
    ('22', '65', 'w13'): ((1, 2304), '12a01ad99d5a62e25d338ac2818a45a1a094fdc34c773ceebd1ed440eb8af4f9', 2304, True),
    ('22', '66', 'w13'): ((1, 2304), '1e214a23a1c4a93823f376026639c65ebc6b506c8a1317fb820e12487c603aa6', 2304, True),
    ('22', '67', 'w13'): ((1, 2304), '0431d66dae2700cd3f3fa20910ef783888cac7b04176b8aa79a79dfd6c73a2bf', 2304, True),
    ('22', '68', 'w13'): ((1, 2304), '91e31bb643f2cbf4619aa897b168d845bddb4dd729ee5f15caf6c9a151389844', 2304, True),
    ('22', '69', 'w13'): ((1, 2304), 'c0370b4e9283ce41ec9c1e9824a61101f17430cacc06710dbe8d2ba194678b02', 2304, True),
    ('22', '70', 'w13'): ((1, 2304), 'a149fe5526a0f2f4b18dd14d7d13a53b3a4052a80c60efd70be6691725edc685', 2304, True),
    ('22', '71', 'w13'): ((1, 2304), 'b19d6fd6ec5808881afecfe6a84350e5c30d02bf65cd3d724324f7c812494b04', 2304, True),
    ('22', '72', 'w13'): ((1, 2304), '0c3a197df48f58b36babcd5ce4e305607556a54d240ade3664337401308d0d0b', 2304, True),
    ('22', '73', 'w13'): ((1, 2304), 'cb6052817a8f48eaf7dfaeaf8b213771687a830a9d084979c3f8f34c08de137d', 2304, True),
    ('22', '74', 'w13'): ((1, 2304), '4741128b5be265fb3a9e3674e8f452b8066f994b08d84b9c25d64b8d3ff41ebb', 2304, True),
    ('22', '75', 'w13'): ((1, 2304), '537455ef4121703cfa7a63b1405fa556b0bd2ed4b500027fa12c54cb866e034d', 2304, True),
    ('22', '76', 'w13'): ((1, 2304), '8c9c15ae53039b8cfbde7c15da2667a3cad9a027c6aa711b2bb4a81e315f1000', 2304, True),
    ('22', '77', 'w13'): ((1, 2304), '6a5c17aefaa183736df00d5dee9ffa4fae90c46de0be0ca8f2fbc29192d101fa', 2304, True),
    ('22', '78', 'w13'): ((1, 2304), '8090db5b0e26115225e4cbb789dd09a213a06233e5035bb793d0d4e368f00177', 2304, True),
    ('22', '79', 'w13'): ((1, 2304), '449eb637e4dcd1a07aab784b3bf60c2fd23b2a8143e7e727c5f36cfc16ce9386', 2304, True),
    ('22', '80', 'w13'): ((1, 2304), 'ba47828031aa9233bd8d944897baa54aa4257091b26566f9be8fc32517cc8234', 2304, True),
    ('22', '81', 'w13'): ((1, 2304), 'b933db6ff94e812e7c21321458c18dd0fd9e2625f73ff7d65fd166a37addc83e', 2304, True),
    ('22', '82', 'w13'): ((1, 2304), '7353b7089347e660cd0a12427454218d6f2def65a78929aff46f4bbb0a6997b1', 2304, True),
    ('22', '83', 'w13'): ((1, 2304), '695b02eca978ad5df2ffeef809b9f965a4cc0c6c48990860ab60d07dd77340c9', 2304, True),
    ('22', '84', 'w13'): ((1, 2304), 'dcf6f93a60290cc0ee04d04370ac8dd4097f91899975d9c95dc2b47d1f5b44ba', 2304, True),
    ('22', '85', 'w13'): ((1, 2304), 'b2414a9fd1bdcc4e25bdf96044504e3bc4b5fb2414cb9bace13aaaded1dd91f9', 2304, True),
    ('22', '86', 'w13'): ((1, 2304), '50e3ec097282d7054463c8efea005c600a1f389d492ba1f91b346603f7a2eef4', 2304, True),
    ('22', '87', 'w13'): ((1, 2304), 'a4a925f4ac5e065818d92ef3ff948d6628d1ad3230e49259f96d40a2cc004d8f', 2304, True),
    ('22', '88', 'w13'): ((1, 2304), '556ced46c90a7b98f1ca3f8b48025175bb8c2b4ce08e3fc3daf01131454e6aae', 2304, True),
    ('22', '89', 'w13'): ((1, 2304), '9fdb1e416407925e69c58100e58f95aa63de31d80827074169e5f6973992d1a7', 2304, True),
    ('22', '90', 'w13'): ((1, 2304), '27182730a7ce087944bb809137e1e49f280d15072b5a3b56c2c16bd60fa106f7', 2304, True),
    ('22', '91', 'w13'): ((1, 2304), 'f476a1720d63933e3676dc2d054de66fd3856f09949f2d3650ea4174469acf8b', 2304, True),
    ('22', '92', 'w13'): ((1, 2304), 'e9104148fa43bac46a51b2be0bcf77cf9ad0b81c9c3c54b443edeb80fda1c90d', 2304, True),
    ('22', '93', 'w13'): ((1, 2304), 'eb58f86e791e7aa049f9541613bc20b8b5bf2f6603f2600cb3d4b2db7afaf251', 2304, True),
    ('22', '94', 'w13'): ((1, 2304), '74792c37e10f0b590a5390e561406282ebddf1049344a4762da2ba14266d7d45', 2304, True),
    ('22', '95', 'w13'): ((1, 2304), '0119f78bd87dfb68490021454e7eecab8eba7f69d8b961377f6065858ca30e4f', 2304, True),
    ('22', '96', 'w13'): ((1, 2304), '1eeefda1105b3a838a2b69ed2f8fdfdc0bb688a04df6f3f1e77a74f5d7f777db', 2304, True),
    ('22', '97', 'w13'): ((1, 2304), 'b4f02626f130b49c5b057b7c012ee27113f24f429bd4533821e03d99eb944d41', 2304, True),
    ('22', '98', 'w13'): ((1, 2304), '5aa5a80490b5e87be57d566e4fc5e4954f7ec2903dd9af3321af3234c3543453', 2304, True),
    ('22', '99', 'w13'): ((1, 2304), 'e90476bb3f95d46a28b647c036419f617fa5d2e064951370765c91e54862e0fa', 2304, True),
    ('22', '100', 'w13'): ((1, 2304), 'c50abb8768fabb4e883e5283b82b2acb40bbd4d48e518b3309a1f274692b209f', 2304, True),
    ('22', '101', 'w13'): ((1, 2304), '7f06190b77dbf88c43d2cff5a0d7fb99263cb2ec96d1810b935eda5c3de4c290', 2304, True),
    ('22', '102', 'w13'): ((1, 2304), '91b82e1e3f853c436c6ef57982227d5acf8c3b0f0809c8f08c19c44fbcef077a', 2304, True),
    ('22', '103', 'w13'): ((1, 2304), '808176645c1e18c5dccb43482d7516712330ea7fcdaa05311b5cd118389fa066', 2304, True),
    ('22', '104', 'w13'): ((1, 2304), '1eac1dc7b0b04b7694f3b165a0f88d16dabd9b7569d08d710e74c7a1fc6a700d', 2304, True),
    ('22', '105', 'w13'): ((1, 2304), 'a33cfee92d8d7da4c644fb26aaacb19943d0334a1ed09a7b87de4b80aa9dcec2', 2304, True),
    ('22', '106', 'w13'): ((1, 2304), '5e5205badbe758d46d9d9ddbc79827713846a3b81c4fae7c1fbeec90964268d6', 2304, True),
    ('22', '107', 'w13'): ((1, 2304), 'f0941b1558a1ef9dc9f2662a183219e87e9e4a276b2b7f7254060895bb4ffef4', 2304, True),
    ('22', '108', 'w13'): ((1, 2304), 'd073f33c916373a884e440267c2183a634a48f0743a232f2c128be2bdc0c3c40', 2304, True),
    ('22', '109', 'w13'): ((1, 2304), '55bd7484ddd4cb467b925aa3ddb178e7da5f558c6cf5404f9c9e5aa6016f63e4', 2304, True),
    ('22', '110', 'w13'): ((1, 2304), '3dd5b6b7cf179b74ab489cdb1b829d2bdae1745bb5a4e7bafe0a6d000e10b17e', 2304, True),
    ('22', '111', 'w13'): ((1, 2304), 'e68fad19c1eeeb199e4908371a9a382ac84b701ba012ff9632b689dd8a53f9b0', 2304, True),
    ('22', '112', 'w13'): ((1, 2304), '838659a2929dcb0881ffdaef916a28f7aad2bb49daa9f35e81a23722a5badc5e', 2304, True),
    ('22', '113', 'w13'): ((1, 2304), '519d3897bf2b8393f9b530f65d4c915e4791ac7702561201300e0697eefa7de6', 2304, True),
    ('22', '114', 'w13'): ((1, 2304), 'f4153736ced6e612bf21d2cc2c3d7fbe2e166e533363228ada12ca0a0d5e1030', 2304, True),
    ('22', '115', 'w13'): ((1, 2304), '15cfa403853f5dbc00c632ea68edef0f9d7413eba5b67a7e462c687f579ea13f', 2304, True),
    ('22', '116', 'w13'): ((1, 2304), '5170007268625d8037367e766a84633cbd275450cda7cfd86e1703c26f00857f', 2304, True),
    ('22', '117', 'w13'): ((1, 2304), '2f1d7ef79a4c1df5402f4e27fe3b95e74b5b172fd55942dc14102dca51a026f8', 2304, True),
    ('22', '118', 'w13'): ((1, 2304), '3358b7faf494dc628e91df5bbb92d2ebb95e7f46d743670fbf582f8264912419', 2304, True),
    ('22', '119', 'w13'): ((1, 2304), '3638eb3b7588fe8b40c31ff7efddf170bb79c491f8896401d56b1bc27e3346fb', 2304, True),
    ('22', '120', 'w13'): ((1, 2304), '1674afe507fe7feac90f3944061da1a1d035a9735a135b023dbe4340533701d8', 2304, True),
    ('22', '121', 'w13'): ((1, 2304), '41784dc4567721833bc4367b8791b48cb5ff239bea32d87c27bdc40899c33000', 2304, True),
    ('22', '122', 'w13'): ((1, 2304), '23988e20ef902cbd4adeb62ba8e9de4cedf34a6cf00dbe07afadbf19b63e4a11', 2304, True),
    ('22', '123', 'w13'): ((1, 2304), '0ae4b9ba17031b16789d226ef9b03b0567ab4d4bd86b4cc21b8e963cd429be88', 2304, True),
    ('22', '124', 'w13'): ((1, 2304), '0d16ea0d81df4b35044e036169ca7b94494a5feb962adfa8d185ceca78688988', 2304, True),
    ('22', '125', 'w13'): ((1, 2304), '9a627e92d7eb1c809b57eff23ee8075a6d70ae9c43a5f11e98e28edb2276e246', 2304, True),
    ('22', '126', 'w13'): ((1, 2304), 'ae87a4405e754b151eb7de4316f049bd1f203df9fd26622d0c6678508358fb0d', 2304, True),
    ('22', '127', 'w13'): ((1, 2304), '91d47911fb4c510998c26752fa733793f9ae0ebca1693eecdab7cd740c4fad3b', 2304, True),
    ('22', '0', 'w2'): ((1, 1152), '1c0b2830a23095a139c69944af6b2f18eff4fdeffc1d7fd774cef9ce3a4fdc51', 1152, True),
    ('22', '1', 'w2'): ((1, 1152), '59151a7865d689967ddd8cbf24e33af086ce196048881b508b0bbca137e5f0a5', 1152, True),
    ('22', '2', 'w2'): ((1, 1152), '61ec106dc8e44f7985415abd48b09684387bbf7fef699a075de5cf7a0e5f4d6d', 1152, True),
    ('22', '3', 'w2'): ((1, 1152), '2b9b5b13b56f30b529236eeef0313d5f9f0e7a2562987dfe28b4539e3f7d8699', 1152, True),
    ('22', '4', 'w2'): ((1, 1152), 'e497fef9fcfa0c2d27541106a59c11697ae21dbf70c875db54309ccb7a5fbda8', 1152, True),
    ('22', '5', 'w2'): ((1, 1152), 'a1ea8770c5641163c851bc0a30ed40855b2ae6129b5ab4134c85fec0a5836afe', 1152, True),
    ('22', '6', 'w2'): ((1, 1152), '45210124b93ba0719768eae45a78880c9783e90e51e1e752abd38c972b007c58', 1152, True),
    ('22', '7', 'w2'): ((1, 1152), '5b2a051716fa09251934cca9cb76607832f1dc7d5b4942cc00f9bafa259ed1c6', 1152, True),
    ('22', '8', 'w2'): ((1, 1152), '1c471ffc918f328254da186bbf33a00d1c1ef03ab03c40d4ed5887438b4f4147', 1152, True),
    ('22', '9', 'w2'): ((1, 1152), 'dcb10affe941f1562548d97ac181d0d883b8b42881e057b8dae3615c3cf143df', 1152, True),
    ('22', '10', 'w2'): ((1, 1152), '5094cb2838b95cdd4339122ad90f102bdd5066ed91dfdba3eb8486f24e925bd8', 1152, True),
    ('22', '11', 'w2'): ((1, 1152), '9e8550dc7cf4891b3af3b5a2d8c6eaea652af4ae10eb0db59809fdc0acc410a3', 1152, True),
    ('22', '12', 'w2'): ((1, 1152), '9f579a112caf3be8aae5241d592722d0c0134b4d99cf05435e82b7192b993259', 1152, True),
    ('22', '13', 'w2'): ((1, 1152), '6dc9a8ec591581c9dedbed0596744b13e6c2e48b48524123f95aa1e26392c157', 1152, True),
    ('22', '14', 'w2'): ((1, 1152), 'c2ccc1242f048b4e4549a522bfc77ac4b8b60087f6ac9ecf329e959c10671405', 1152, True),
    ('22', '15', 'w2'): ((1, 1152), 'be0d88c0f443b4edec3c7c989ac660f7e3bece843dd800f954ee5573c75b6eb6', 1152, True),
    ('22', '16', 'w2'): ((1, 1152), '7b625e086b77901fe3efaa6655f8a9fb6582ad3bf5971a6b127c88d1cfeae382', 1152, True),
    ('22', '17', 'w2'): ((1, 1152), '8ce286bf918ce718dccf6b5c966aa9144884d6bef54d58c7631362ca5ad2cd76', 1152, True),
    ('22', '18', 'w2'): ((1, 1152), 'fccb0df705cb958ae8123ea2077aa19288093300b9fe68fc20d76b5c7808b640', 1152, True),
    ('22', '19', 'w2'): ((1, 1152), '9ecc676a48dd8bfc46f28aea3a27c6bc5123129cea5dd6d5cdc1a7270a8a7529', 1152, True),
    ('22', '20', 'w2'): ((1, 1152), '9d89275b95c133ef35530b46cdfb6a71aa83f03623b2d72efdafab839ba689c1', 1152, True),
    ('22', '21', 'w2'): ((1, 1152), '91cfc787ea58c7086aa294baf0a9880e92750377d43f407c81cea46107cf328e', 1152, True),
    ('22', '22', 'w2'): ((1, 1152), '969a36c6f09e23eb04f3289c1c8e58cf8e9e4a6eabf6c1212904b419ad6cc3ab', 1152, True),
    ('22', '23', 'w2'): ((1, 1152), '9ead04aae6be5a6dd46a6154110be56cc8637139225c232bb5ee9587f198bb64', 1152, True),
    ('22', '24', 'w2'): ((1, 1152), 'f0a0b31909f3c48a2d00649b3c9f0372c2809ae4ba2be292e1d8ad41ada5ec4b', 1152, True),
    ('22', '25', 'w2'): ((1, 1152), '4702473259249657a395faaed3c387ea5e29283746104ddf1ab3db48bda22b0a', 1152, True),
    ('22', '26', 'w2'): ((1, 1152), '8a28805e8cafe049f8fce4823c25ec5710c43adfe45c69355a7bb19974193ac7', 1152, True),
    ('22', '27', 'w2'): ((1, 1152), 'd60ea2057539377c3ba58e20d8cbc3587269a01558c645eaae621c2255483f38', 1152, True),
    ('22', '28', 'w2'): ((1, 1152), '7a1e5a59ea14b388d0159daca29b79c055a06ff0005a0184b86edadad4539a9e', 1152, True),
    ('22', '29', 'w2'): ((1, 1152), '0d83ce969a2a34acd79e182775f190ead5ab1651b9dd9ec9e41f07db31db5a3e', 1152, True),
    ('22', '30', 'w2'): ((1, 1152), '317c91a1126dccc4359cff0a5cbd8b44fe9a3e7437312fcd7df11c455e54e3f0', 1152, True),
    ('22', '31', 'w2'): ((1, 1152), 'da5a875650749985a2237410ab8a48e248bd098c6c832368059a35600a4896fb', 1152, True),
    ('22', '32', 'w2'): ((1, 1152), '8450492f9bd660fb55d2de2f5b087340fd3a748d0dc60677cf672bcfe43594f0', 1152, True),
    ('22', '33', 'w2'): ((1, 1152), 'fc03f3d933ddcdfddb6b8f26d7b618afaa8f490fb4867ba5e90f123afdfff5d3', 1152, True),
    ('22', '34', 'w2'): ((1, 1152), '051010d7d6f8efd8e352a2775bdc9973d075c654dda04abbeed4123712f8b37d', 1152, True),
    ('22', '35', 'w2'): ((1, 1152), '729661e9cecb9d603e752043ec7f4bc1606cf875bde9e7119d67956bcd5a4363', 1152, True),
    ('22', '36', 'w2'): ((1, 1152), '1e3c01cdd0d483c89f9039ea1808cfcc74d7f75d41f2a412978cb785f47fb47d', 1152, True),
    ('22', '37', 'w2'): ((1, 1152), 'e8d7afeb943eef4054424e237c30cc4917774c68f8e08eb7d82258fbc7475df4', 1152, True),
    ('22', '38', 'w2'): ((1, 1152), 'efc9b772f8ce7ff6af4763027305c05b1effbe46da73f3a001cb73abd7c77389', 1152, True),
    ('22', '39', 'w2'): ((1, 1152), '334e08b917cc78834ea5ae73076f9dbb2119a27042bdb1827e1fdf09f1a078b7', 1152, True),
    ('22', '40', 'w2'): ((1, 1152), '8b6c0566dbd9f840b7d1fe47064dba3a38c6b4e574ba87fc9221bffeecd32c72', 1152, True),
    ('22', '41', 'w2'): ((1, 1152), '7295ceb727a46c61c88e6aecf01d3c77e3eed208ea96e0bb55ad7f85ee4b47fc', 1152, True),
    ('22', '42', 'w2'): ((1, 1152), 'b06ef8ac67678e272ddbf10b5d3bbc8e9ae39a3068fda8518ade264599a685e5', 1152, True),
    ('22', '43', 'w2'): ((1, 1152), '18a040725a4fcedf2a09e2e6b4ecfa435ea372321c8732ca875999fa9da6317e', 1152, True),
    ('22', '44', 'w2'): ((1, 1152), '91c51f25eda9c12555f24fcceffa31c1ce77f511cf49bfa92b324c03ca8f9f37', 1152, True),
    ('22', '45', 'w2'): ((1, 1152), '07809ec7fee7ecbd0254931804c35d24401bde900ebf77c10656dfe5c5ea5f64', 1152, True),
    ('22', '46', 'w2'): ((1, 1152), '4d4691d4e3928f18b230e8fd97aa3f97780e57efe8bbbe687c7f50009ad45a5c', 1152, True),
    ('22', '47', 'w2'): ((1, 1152), 'b72c9ee688a4ba35235b64b82c13601ac97039b0dd574afeef99147418d520e5', 1152, True),
    ('22', '48', 'w2'): ((1, 1152), 'd5059d9bba5148b21912b90f86d6bf297fc96ab75ede0e0111de4ddb024bd6f8', 1152, True),
    ('22', '49', 'w2'): ((1, 1152), 'd95b4d57cd890076af8868b5af8cf519c2e32edf2c67e8864602f84177762bb0', 1152, True),
    ('22', '50', 'w2'): ((1, 1152), 'af5321a7b156393f99227cac60ee46e3c925e5ec04420fdacd68310fbe9bf88d', 1152, True),
    ('22', '51', 'w2'): ((1, 1152), '0809f1d7afbd88523f9db13bbbb451f79478bc9da301417dae22bacc78650200', 1152, True),
    ('22', '52', 'w2'): ((1, 1152), '055ce2ca20d0c61368ffc9611426294f565bef2c167bd2efdde3dbb55eeb8fac', 1152, True),
    ('22', '53', 'w2'): ((1, 1152), 'ffe08fc078271903c57c75c217843e340c8d4969d2788d70dee24a6356554962', 1152, True),
    ('22', '54', 'w2'): ((1, 1152), 'c2ffc0f87f56471bd62acdd539571c7dcec28f48c6f5e5798255e2deb6232f89', 1152, True),
    ('22', '55', 'w2'): ((1, 1152), '19293439a1fbadf30325906b280e54acbf30cc902d749b39a8277aeb73a67377', 1152, True),
    ('22', '56', 'w2'): ((1, 1152), '5da310150912067c6d4c4839d44a1097c4bddc2d530a956546bd3792f8a21df3', 1152, True),
    ('22', '57', 'w2'): ((1, 1152), 'e4ff2116db7ca9c7689923eb44644ef15644c6c15be8025ab0ce627185e96710', 1152, True),
    ('22', '58', 'w2'): ((1, 1152), '0c9a97214fc7dfeb72dd473a2560747700d1857cfa483ffa3bfcdc8256e2eba5', 1152, True),
    ('22', '59', 'w2'): ((1, 1152), '1ea6b3cd8f0818a510b32ec737eb618a9697d457c36e113d81599d1ec406421d', 1152, True),
    ('22', '60', 'w2'): ((1, 1152), '131099f93e0b6ac6c786d1f1b563bc80d0074561c67b20384cf7db6004d6533d', 1152, True),
    ('22', '61', 'w2'): ((1, 1152), 'f1589da060b1240662cea8f9e382275e256a1fec45ca3936dde99268ef8e0c30', 1152, True),
    ('22', '62', 'w2'): ((1, 1152), '9d46d383f4433690d94acf8d1e90396cc5c256e8dd54c23e5ce6f961e271028a', 1152, True),
    ('22', '63', 'w2'): ((1, 1152), '25c8b398c7b5b707a7cb529046c71c26ae0e13f172ca0a35aeda00fe7b1410b9', 1152, True),
    ('22', '64', 'w2'): ((1, 1152), 'beb0901c11d9264d90a48f090cb949f62fee909c2f31c202db341a0be4cbd795', 1152, True),
    ('22', '65', 'w2'): ((1, 1152), '9a7c53322c1dbaa0630cf037d0091e25f1a616fb3423997ceae1cf7f6dd4cf03', 1152, True),
    ('22', '66', 'w2'): ((1, 1152), '953018163d06c7d1bc9c24a0c4fa057306e2b014f9ec40289f5fb75a9ac4cc3b', 1152, True),
    ('22', '67', 'w2'): ((1, 1152), '38dca6ac614f4c447b8d22c46ebb23b6b2188f04604eac905f946179d101c41a', 1152, True),
    ('22', '68', 'w2'): ((1, 1152), 'a4478c322416a574b64c578d69ec2287e7ece698955963434b0cadbfb9a59685', 1152, True),
    ('22', '69', 'w2'): ((1, 1152), '0edc3c4d4a9f5aa31f512a83bec320785359596facfd4700f183d3801b3d6f1d', 1152, True),
    ('22', '70', 'w2'): ((1, 1152), '134cdc6f5ca287eaaef597c36a9dcc97a12063359edeae0e7967c4955fafed0f', 1152, True),
    ('22', '71', 'w2'): ((1, 1152), 'c93e256f9c08c45609c63f0b5b627523910789a5e064e70e04007266199389e5', 1152, True),
    ('22', '72', 'w2'): ((1, 1152), '9b3a0b13f3aac9806a1fdef1217a47615b77e684022710e262c3fc2038bbf11d', 1152, True),
    ('22', '73', 'w2'): ((1, 1152), '56095e32f57c8dbc5f3d743d0245f11774bd621d25a69d7516464bcc4f9283a5', 1152, True),
    ('22', '74', 'w2'): ((1, 1152), 'f70ef4a7d93a59e7baf4fc7270de862e9e80d17765cc0711c89b44fa531a095b', 1152, True),
    ('22', '75', 'w2'): ((1, 1152), 'a989233cbe0e77ae8727802bcc39ca4da5e880e96199139e441849cd59e63160', 1152, True),
    ('22', '76', 'w2'): ((1, 1152), '629b74d5e11e065a7936ab0a8cd1f3b06b4a0a507b90c8cf806a3bdb4e897c85', 1152, True),
    ('22', '77', 'w2'): ((1, 1152), '8a5f459d73da81efc7ce6882940bfb919b60e1a8a158c5c885c50c9f60b17849', 1152, True),
    ('22', '78', 'w2'): ((1, 1152), '1d93de9d5d0ae6901db9f50df1a1376fd99fc07048f37e80fe323ee4d73c1e6d', 1152, True),
    ('22', '79', 'w2'): ((1, 1152), '629e5f9c6036d6dd07e5b782e8a42a41fffe080096b4bd0677479b58b840fc78', 1152, True),
    ('22', '80', 'w2'): ((1, 1152), 'cc1bc63460ac7edc66a49acd292c72a0d859beb7fc26b2d33e38338483a2294a', 1152, True),
    ('22', '81', 'w2'): ((1, 1152), '9b06c41944fd6d27a6e7671e14945805054c464e6a7b78a3cbe36ee424ce906a', 1152, True),
    ('22', '82', 'w2'): ((1, 1152), 'd84ca8af42196d6ef8fccd3e03a5b58d729780740bbf6260ef1080083c1a10fb', 1152, True),
    ('22', '83', 'w2'): ((1, 1152), '160e0bc72517f04daf84153e9b99f73c1f7b6c54ef2fbbca57b4256367ed547f', 1152, True),
    ('22', '84', 'w2'): ((1, 1152), 'c03f9f049d45b0bdacd57596df2308bcd0091fe907858861db8653ad3e00c9f5', 1152, True),
    ('22', '85', 'w2'): ((1, 1152), '23bcb819645004ac5ba65b1d1d19fb0838d9467ed176f094b0f00334862bfdd3', 1152, True),
    ('22', '86', 'w2'): ((1, 1152), '9c248134c185bec13bca4116fae4e48777d74bcb80794a557457117e538a38c2', 1152, True),
    ('22', '87', 'w2'): ((1, 1152), '3296f1f43e74f8f2ee9dd1dd6c9b031d371985e7d19ea23f614deb8a09744ff7', 1152, True),
    ('22', '88', 'w2'): ((1, 1152), 'e1aa4ae8e3da0390895d64d6b99606bc3d4e706c70fd61c7b9b03248ebefee4f', 1152, True),
    ('22', '89', 'w2'): ((1, 1152), '9db5c19e171c1ba69b6bebdb482a06ee9960f0642d7a5a789a84ec186b57326e', 1152, True),
    ('22', '90', 'w2'): ((1, 1152), '0cf0a48441d75ddfa07bf3a147be3969cf9d2245f0f56be1b08d1dcdc5b2ec42', 1152, True),
    ('22', '91', 'w2'): ((1, 1152), '773e592c5787301748ec5d222e9249d481842939827a72ce235c77cd9e6fe83e', 1152, True),
    ('22', '92', 'w2'): ((1, 1152), 'a2534fa5c8c81a34517d0d38ce0423f0e269a4d50975ec43e8b9938a9bf2486d', 1152, True),
    ('22', '93', 'w2'): ((1, 1152), 'c947b70cd2114ace2b1c0da1a9c451ae467d92b87fb897faaf2f5468a55ff000', 1152, True),
    ('22', '94', 'w2'): ((1, 1152), '725d83e032db8115f447aa24a676443f039f5ff5dd7dd5b6071a8da5f5679227', 1152, True),
    ('22', '95', 'w2'): ((1, 1152), 'a929fdce41129392e10de4fc8a889f06ce9752f82eac8478bf007a06557503ab', 1152, True),
    ('22', '96', 'w2'): ((1, 1152), 'a5eaeda42c72bfabbb58bb586af7f76ea73e17679dbec9cf6205597fe6a772b1', 1152, True),
    ('22', '97', 'w2'): ((1, 1152), 'c91ce72f6d072482d6fe4647b447d114a21f49263efce35a057c8b99728a9fa7', 1152, True),
    ('22', '98', 'w2'): ((1, 1152), '1de00c1c57c82bf2afe00466dd3399b0cb67120af8f272c297a946db148eee33', 1152, True),
    ('22', '99', 'w2'): ((1, 1152), 'eed166ded85a01c88c6213f697198683484e96de47d9b3ff5ab28d8e5b2a2430', 1152, True),
    ('22', '100', 'w2'): ((1, 1152), '46e889ea81326192c71abb8f379ca5f012bae628d464cc4224eff847f525198b', 1152, True),
    ('22', '101', 'w2'): ((1, 1152), 'a4529f186b13779011fe9450a58267908cc2cd4ab3a87200ed6283b8a3faddc4', 1152, True),
    ('22', '102', 'w2'): ((1, 1152), 'b9cae8d6b9269d577a54afb68e959ba790f506f5fe605b20fde2b6381ec2324a', 1152, True),
    ('22', '103', 'w2'): ((1, 1152), '0eeedd5465c49042837e3abcbd7727e73eafa7e9aeb254c6f07064515a31b508', 1152, True),
    ('22', '104', 'w2'): ((1, 1152), '1f344e52235560a7b4fe48aa185a4b73ce0f64d060a2454cb9dc1c93da9403be', 1152, True),
    ('22', '105', 'w2'): ((1, 1152), 'c10d71e5fc278530ad7088d720906e9e1110cc4cd92b8e18849b72809ba90978', 1152, True),
    ('22', '106', 'w2'): ((1, 1152), '8c07a77e5b0ffce72eaba3a4706e87cc1b73092678bfa1a4949d1bc12d005ea1', 1152, True),
    ('22', '107', 'w2'): ((1, 1152), '6f2c5b12fa22f058b1277f2b81e972a6b6b96f6b619e657835c52d5aaa75b82a', 1152, True),
    ('22', '108', 'w2'): ((1, 1152), 'd1b060cbe89525becb4950f6388573b51637bd789a30223f8062ea11f16df033', 1152, True),
    ('22', '109', 'w2'): ((1, 1152), 'cbd6a5f663e9ae54b6a6ccc11106a034e08ba55ff5610724672efa1628eedf9c', 1152, True),
    ('22', '110', 'w2'): ((1, 1152), '1767ea6ec5ce8a0278f89a6842166e63a7415b8f1954544946fa44e548259c3d', 1152, True),
    ('22', '111', 'w2'): ((1, 1152), '18298321f587b510691998a184b367b80ef099426fe338bc5f2046ce76aa68c1', 1152, True),
    ('22', '112', 'w2'): ((1, 1152), 'fa72e4eba0e89f7eb62e8865a18147df8d06a419cd4f74ec1c60d3eabde74ff2', 1152, True),
    ('22', '113', 'w2'): ((1, 1152), 'cc3ac4a4775153d92d45798d2f4a09fb1e73b9a518284e8b9e698427463761f2', 1152, True),
    ('22', '114', 'w2'): ((1, 1152), '547583ba1d98cb56ae012b898f140d9c27327158f5dee0ab1ef5646daeefa810', 1152, True),
    ('22', '115', 'w2'): ((1, 1152), 'a11093e4c7251d5762ac24dd389e78c41f94ea1c184555b6bbda6d9c386f7f40', 1152, True),
    ('22', '116', 'w2'): ((1, 1152), '8d992ca66a3800887829800ce0a83299d3720528f1a7919381a0ed3430feb3e5', 1152, True),
    ('22', '117', 'w2'): ((1, 1152), '34465577d78c366f701e740f6c99091a224b04029b7c57a137da642ad0c94535', 1152, True),
    ('22', '118', 'w2'): ((1, 1152), '31355c19a9dc6ca5ff5648fcc8e3b3ecb445be1053e4148cefaac5a3079f7f27', 1152, True),
    ('22', '119', 'w2'): ((1, 1152), '64e27c64ec73964dd454d8c373b475dc8828b321753cd2938ca75175199c3266', 1152, True),
    ('22', '120', 'w2'): ((1, 1152), '52e62291189e8d8787b1c9fe84b86e400958325fceecb2cadb6365f1be7dd0ca', 1152, True),
    ('22', '121', 'w2'): ((1, 1152), 'c4ccd84d97f37effdb08a547f72c4f128e49194b51141f2c607bbeeb83bb5403', 1152, True),
    ('22', '122', 'w2'): ((1, 1152), '123ff2491124e4ea82191da6d0b7ab6f6655b5424b11b864844c9b21718f4f4d', 1152, True),
    ('22', '123', 'w2'): ((1, 1152), '2a3b40f944b55b67c7ec571c6c47be2f3e5853261f87f53a66cb52a34b2c7d46', 1152, True),
    ('22', '124', 'w2'): ((1, 1152), '41a34965eb5f53d9ad05b125ae41da99a9c5ee84be53bc76ba84862076ce1d26', 1152, True),
    ('22', '125', 'w2'): ((1, 1152), '3ad5bf27fb0e0899edc599511157190f74e964248001b2e6a67978dcb5a5ea76', 1152, True),
    ('22', '126', 'w2'): ((1, 1152), '2dcf606180455ee5d677aa43fa32b0dae68b654ffe12c2bf0478fc954639cd21', 1152, True),
    ('22', '127', 'w2'): ((1, 1152), '941f70e599b145d799591e414ea011770a09077402ddb2d49147a8f7d0e76c03', 1152, True),
    ('23', '0', 'w13'): ((1, 2304), '927defa9686cdb0763041b537e007499a07116548fa1ad5675a34fe0d01a8ce9', 2304, True),
    ('23', '1', 'w13'): ((1, 2304), 'c42dc58acdc07e9255e3d5f0cfe2eeeb5dd5747225a71194fda52e51358ef72f', 2304, True),
    ('23', '2', 'w13'): ((1, 2304), 'ed5451da9ebbd86a34c19ab243a5dcbaabf08df4d1bcfefe57048f826bbbce15', 2304, True),
    ('23', '3', 'w13'): ((1, 2304), '821e5e536557684ac4bafc66c71edf6f5208a57c7f29cf08613e0720a065a496', 2304, True),
    ('23', '4', 'w13'): ((1, 2304), '2c5a5392c2d45c5956407f1e2230f8ea128238c4576733eac59382bfa3428d1e', 2304, True),
    ('23', '5', 'w13'): ((1, 2304), '4630b10104b9d074ffaa3420239d4f6b8925915e1c4ae7db8f1effc69a2a2ffb', 2304, True),
    ('23', '6', 'w13'): ((1, 2304), '0d1e8b4e792b4572c2ae4cdd93950e32a0211808f14e46b7445ba7d58988749b', 2304, True),
    ('23', '7', 'w13'): ((1, 2304), '87910a4d9f0b012a6af9c7570bb575007e20b549b325f99b2dab074078458db8', 2304, True),
    ('23', '8', 'w13'): ((1, 2304), '6de437af90f633f35db8867ddb76b1f23b1b543571e9ad9a56c8c641e1f4c7b7', 2304, True),
    ('23', '9', 'w13'): ((1, 2304), '6e8b3d08d09fd2bdb03852ed24e059602548c8927d9fa167828c3ce9d8d0c4e5', 2304, True),
    ('23', '10', 'w13'): ((1, 2304), 'd666630b51e7a1157ff55b21da2d7c6bafbf854a9a1eb7e145e0cc9ea2f628eb', 2304, True),
    ('23', '11', 'w13'): ((1, 2304), 'ac44a1cbaa9b10cfb6ad203171fca9c22184ec85f6e5d70f46b7a8a79f813cf5', 2304, True),
    ('23', '12', 'w13'): ((1, 2304), 'ab57840befb6f03ead36a99d0c076e6520bee7ee5121e1c61d2b77eac4ae61aa', 2304, True),
    ('23', '13', 'w13'): ((1, 2304), '7cf3c8ea5cd4df2f26f1657ad55ff7124c9c8ca0ee54a69ec5af49501af2dc4f', 2304, True),
    ('23', '14', 'w13'): ((1, 2304), 'c230d29cb759214d39b267c3c8c5d3cf3cc8d9fd43403de05333a7bce5468015', 2304, True),
    ('23', '15', 'w13'): ((1, 2304), '0cd64d3e3ef4294c83767b0aadb03fde45624d87c668e265ff34f800f677d3b9', 2304, True),
    ('23', '16', 'w13'): ((1, 2304), '855f37c672c0e1e473404d748b518704e70976a24ec0163fffb1c1e7c40aa27a', 2304, True),
    ('23', '17', 'w13'): ((1, 2304), '5b4a613494705350e00b0a737c0eeb82fca89412cbc3ee9b91bd238d5fa20913', 2304, True),
    ('23', '18', 'w13'): ((1, 2304), '27a6563e223de492758c095121a79acbf6bfe2e0121e2a424e141e4defd342bb', 2304, True),
    ('23', '19', 'w13'): ((1, 2304), '7cb137ec8fce61985ad11e4868d64ed299c09917ad78f04d74891ff65b686538', 2304, True),
    ('23', '20', 'w13'): ((1, 2304), 'a3911aac674bcc47815f12265d0ca2d320b01e3347438c7c2b173fad36830652', 2304, True),
    ('23', '21', 'w13'): ((1, 2304), '8b9df71c9e5477618a831f9d543718d6b6a0fc5d612e9d7c86f0a1ad9aa1f6eb', 2304, True),
    ('23', '22', 'w13'): ((1, 2304), 'e50d00fde62858c7abf22a978292e01af733a36f981c56906a576ace388bcd67', 2304, True),
    ('23', '23', 'w13'): ((1, 2304), '8bab19fc12971eb81e48bd9fb9944d139a7deae3d67cdfc3cc2d192c568a7ede', 2304, True),
    ('23', '24', 'w13'): ((1, 2304), 'f310bbe4229a8e06ad2c56f3307ba62b1976fad9cbf81d1ecb97dea753c76538', 2304, True),
    ('23', '25', 'w13'): ((1, 2304), '52c9d47728164978ac1bd4e0b76302cb866b77030a61168b2ecf23b743006c40', 2304, True),
    ('23', '26', 'w13'): ((1, 2304), '9e948142f178f178f010b40ddd670a037253667147a8c8a82ab9b1d19bc937f6', 2304, True),
    ('23', '27', 'w13'): ((1, 2304), '11f2d9777647d57fab193818b294e553b37be8a236c27d332c16c2857501ce32', 2304, True),
    ('23', '28', 'w13'): ((1, 2304), 'dc904da9db9339149ec0c2a171f8c185be923fd638b5aa14312d8ffe2871e2e9', 2304, True),
    ('23', '29', 'w13'): ((1, 2304), '76fe3cc8563c892963c5e6b3d8fda23ae06ada2d28b1eb822e06579426b3ac10', 2304, True),
    ('23', '30', 'w13'): ((1, 2304), '624a99ceef86cd849b7c5c19728e295726f356a97f373d2a63f13f0f201cb2b4', 2304, True),
    ('23', '31', 'w13'): ((1, 2304), '80081b79e10756c593c424a9644481b3cbf78ade4daf9c600ccc62edb01e39fd', 2304, True),
    ('23', '32', 'w13'): ((1, 2304), '29599eabf51100dff504b48509251153a15ec0c9b69b4019fbc18ef096e9fe1f', 2304, True),
    ('23', '33', 'w13'): ((1, 2304), '9e044231704ba5c6bff56da3113e1d9ecf5ce6155d73929cad2d2f6feb712cdb', 2304, True),
    ('23', '34', 'w13'): ((1, 2304), 'f079c4511e61203fd50a9717483b39860dea2f41633df36a97bdbb2452a59188', 2304, True),
    ('23', '35', 'w13'): ((1, 2304), '1c4f04b29ddd4c33df210446fdbe461d5353d88fe551bb761225e164d4bf83c4', 2304, True),
    ('23', '36', 'w13'): ((1, 2304), 'c3a7d7d6efbad04ef12177df3cff78e86c99ca004bc38a81140c3c96e432ad05', 2304, True),
    ('23', '37', 'w13'): ((1, 2304), 'f41b3615c83ebb87901768a45315059353d4801444aaaffea48e18a60ad79be3', 2304, True),
    ('23', '38', 'w13'): ((1, 2304), 'df94ee2de33e84691cb28f72a2043c26bc9a197c782a764ae969952da5728bb8', 2304, True),
    ('23', '39', 'w13'): ((1, 2304), '6089cf5eb842a7da20675fcea211b519a87aa4539b628b4bfaf02d86ba189945', 2304, True),
    ('23', '40', 'w13'): ((1, 2304), '184a94532da61dc205754de09acce3dfab1176ced4781339977c4de555782451', 2304, True),
    ('23', '41', 'w13'): ((1, 2304), 'f6d9dbf0bb9f2774d9144a986ba38d8097d2b0ceb7e3249d967d817d019346ec', 2304, True),
    ('23', '42', 'w13'): ((1, 2304), 'b76de63876cdd659a4d73f884e81548febdb2744745d276e79a2dcf4ba47cd3d', 2304, True),
    ('23', '43', 'w13'): ((1, 2304), '82ced308b3a8ced6d3f026d3cb56113348ba5acad75b7e235de929549ed5da2c', 2304, True),
    ('23', '44', 'w13'): ((1, 2304), 'b91cb38abc8f54c2f1b0c087964a7b33bb05d2574c970ea778d36f2316ae51f8', 2304, True),
    ('23', '45', 'w13'): ((1, 2304), '2414042d9f29e450736f29641850f8f24eb21d37bce60f96f8da01edb6520b00', 2304, True),
    ('23', '46', 'w13'): ((1, 2304), '2902ecd9bc467ef6be2d9072ceaed911d7af6c91dfd623f85b11f5bd4250bdf0', 2304, True),
    ('23', '47', 'w13'): ((1, 2304), '42bf206e6f54a46ea7f96697c1921b7279435256e30ba4b58d1ad400b472ace0', 2304, True),
    ('23', '48', 'w13'): ((1, 2304), 'ce8909f04a651322ddc3adc82c97394e700c0f0d7a8bdd782c1a6d590b5fbd61', 2304, True),
    ('23', '49', 'w13'): ((1, 2304), 'b54c078e6c42bcb6e158e4bb781a2ffd94594e979eb69b6f948c75c0d8adec10', 2304, True),
    ('23', '50', 'w13'): ((1, 2304), 'c37f8e92151ba137fe83c89dc2dd0019bb3de43b7f118a065689e742e54e8dc7', 2304, True),
    ('23', '51', 'w13'): ((1, 2304), 'bcd015406e98f21f5818870dfd56fb8ff2e63377af74dbdf26062c6d933d2827', 2304, True),
    ('23', '52', 'w13'): ((1, 2304), '58ef9decb6e660dabd15b4ff8af5c55fa17cf696551e36f7349228240d6c34a4', 2304, True),
    ('23', '53', 'w13'): ((1, 2304), '1b8aa0d4c024501f8b6336312a4aed738bee3b12ae3a0f1935673736a25dea03', 2304, True),
    ('23', '54', 'w13'): ((1, 2304), '2bf97f35e2821e711f6cdf5206549dfa50abf547ebcf31b6cb0794111236bed0', 2304, True),
    ('23', '55', 'w13'): ((1, 2304), '568981d0ac61c9dc91213c2b33f94d0768fdfa43332433ae050f1c62f42c5aac', 2304, True),
    ('23', '56', 'w13'): ((1, 2304), 'fc7f3da7ed2151b179b7ddaa1cb7bac67bb517ad3c4bc270cbd2a4f5646c6cc0', 2304, True),
    ('23', '57', 'w13'): ((1, 2304), '0b7990f1ebbcbdc00bedb4f1781ec5302741fa3b60602bcb68880f64d61f95da', 2304, True),
    ('23', '58', 'w13'): ((1, 2304), '6e5c00592624a4be5164e205670c83e45f96a8f50f6a09f37e02c64d0777b6f9', 2304, True),
    ('23', '59', 'w13'): ((1, 2304), 'af2e5d1283bc278ed9157153ca4b07a0a7a3b7ce361d6d7b1d1d5afba6c682ae', 2304, True),
    ('23', '60', 'w13'): ((1, 2304), 'e40b6d7bee4c77fbb261b287216e7f1772ee51ae18de3b6049001cf8945f86e3', 2304, True),
    ('23', '61', 'w13'): ((1, 2304), 'e668d57c872f3f20f7350ecf3e24b904a33a00fddcb297db052a54657cde56a4', 2304, True),
    ('23', '62', 'w13'): ((1, 2304), '1a9848fba22ada7d0521c9a0d3c96ef67628f4a5f18c173dc0825b7755b1811d', 2304, True),
    ('23', '63', 'w13'): ((1, 2304), '9b69202ade9d8a9553564c109609f37800b6410285d4879aa5a7682faf3357c4', 2304, True),
    ('23', '64', 'w13'): ((1, 2304), 'fdb67e1ae8f9821edd73694b0e4790f5dc7566169834258530862106f5c226c7', 2304, True),
    ('23', '65', 'w13'): ((1, 2304), 'ab4580f5c5512a281e7e4440440cc557de585f0c69b54aaf042bea7281dc0426', 2304, True),
    ('23', '66', 'w13'): ((1, 2304), 'a29e31105fcff0acbca17c2afa1031389aca0400572c10983eb8c07d9ab945b0', 2304, True),
    ('23', '67', 'w13'): ((1, 2304), 'db7430f09b6d9a93c9168319b217a13a255a5c8dbf7fd207bdf45b90ae695965', 2304, True),
    ('23', '68', 'w13'): ((1, 2304), '2dc21d8d90536eac92efc6193310f4ad892bcd77295dd5721da1a11b616aa486', 2304, True),
    ('23', '69', 'w13'): ((1, 2304), 'ffc32a7f30444b0d0cc03972e7e556e2b2c03a551d37cf49fa918f0666fa0ce9', 2304, True),
    ('23', '70', 'w13'): ((1, 2304), '6f83d445f86a3622bae2c887c8a964c18f02595f319004ad7738b0481042c022', 2304, True),
    ('23', '71', 'w13'): ((1, 2304), 'c2f1e5c784912d5dfe1eb0d915f9de0726e6cb9ac278abd9d5036c452ceac561', 2304, True),
    ('23', '72', 'w13'): ((1, 2304), '2c5a4621301e6e2e5c7c6be3f9c314472706e88af3c820a852bfe746aed2d1d3', 2304, True),
    ('23', '73', 'w13'): ((1, 2304), '8829ce37b3abe9912c079eb302f548c35ac74e5909034b68c81546d0e38c76ee', 2304, True),
    ('23', '74', 'w13'): ((1, 2304), '1d96f2f6c1d140c60d6e6df06ee7cbe83d10743063b91614a3ad8649d33c4b89', 2304, True),
    ('23', '75', 'w13'): ((1, 2304), '16bc7fa5b4d8e41a546627076d7b89997e45bc589f90e453ca3e18ce47df8559', 2304, True),
    ('23', '76', 'w13'): ((1, 2304), '87ef7d87da910b272b2be4b4206556ae383dbdd88f5ae81363896ff64ffa3d4e', 2304, True),
    ('23', '77', 'w13'): ((1, 2304), '6e0ebcdaa4a309e6126057a3f51503e653725354958efde973b7fc5871753abe', 2304, True),
    ('23', '78', 'w13'): ((1, 2304), 'b5bb88500d3668a993d93f98c98160ee5913194ba1cd2f6685853bfac97fac50', 2304, True),
    ('23', '79', 'w13'): ((1, 2304), '153e8669ff8de825276d7b78cb942793ad25b91a2dd01d9339249d8a49f30c43', 2304, True),
    ('23', '80', 'w13'): ((1, 2304), '6b5df2e2f64e67ff0e5c1b49d1fe656a15d28e527c988f171d60b058984d23a6', 2304, True),
    ('23', '81', 'w13'): ((1, 2304), '71fbe63f1497916099aa027d0fc638bb4775e717b4e72ce80039c4a540eb1fcc', 2304, True),
    ('23', '82', 'w13'): ((1, 2304), '62ffddf61a348089f7b6ef03b20c0f11374790006c5ecfcc16ac5636a75a8cf7', 2304, True),
    ('23', '83', 'w13'): ((1, 2304), 'e2393458ce818bdb14d371d4ada0bb8e1b0868b0c9eb3174ee198b94f801d422', 2304, True),
    ('23', '84', 'w13'): ((1, 2304), '89f9afe22cf13190422981759fecbf6bea9acaf91d13b032328e785b1be3ff25', 2304, True),
    ('23', '85', 'w13'): ((1, 2304), '19ce1e289a754086ce310d1e3bf0e786e3d46fa9a5fbae3fb0a68e79ae5ae14b', 2304, True),
    ('23', '86', 'w13'): ((1, 2304), 'a77e6384ba6335f963edaecac02c78e9f95c1b4fcf775fd909f94bb682950c01', 2304, True),
    ('23', '87', 'w13'): ((1, 2304), 'c3415eace8456e6c83af12f956a9f06c8ed2e96ca47fd1f055fe194a9a3e2290', 2304, True),
    ('23', '88', 'w13'): ((1, 2304), 'a2e9817cb3d6ce3750f0f5321d7b96414415162d72900552f334a510559635ef', 2304, True),
    ('23', '89', 'w13'): ((1, 2304), '8816e0cf7ac4b64e5bc253f2b02a921a352211abead27d7ba38e3e8c6fab8284', 2304, True),
    ('23', '90', 'w13'): ((1, 2304), 'c4d774edc92dc8656a33b950925724ecebd955427018b38756d8f35a3a361897', 2304, True),
    ('23', '91', 'w13'): ((1, 2304), '1a2d3e79979cf2656f536b0fdbe5bc4c8274463f4942ac3089a35bb986864baa', 2304, True),
    ('23', '92', 'w13'): ((1, 2304), 'cf74b22f5880a541ebf971b1ed6c9ad4ba7ff5dcc3b49b571c35e75c52d16954', 2304, True),
    ('23', '93', 'w13'): ((1, 2304), '346c1dcf8ca3423731cf82aaec1679e79bed153b29305d7757c776fd1823698e', 2304, True),
    ('23', '94', 'w13'): ((1, 2304), '0faadbbb053de6134bbb21fece688fcbfc98e9fda7cb2680c5fc11decaf623e7', 2304, True),
    ('23', '95', 'w13'): ((1, 2304), 'a36214e19a667fe32548c4fb0676fe35a6f1e1e8730e4eb2a764cc1fc19a169d', 2304, True),
    ('23', '96', 'w13'): ((1, 2304), '68f76266098a6085dfabb5f7f4a814a5a7a462b7d8da7b4ccba8c90ec4288b32', 2304, True),
    ('23', '97', 'w13'): ((1, 2304), 'b1695dcddd6362214c1372856afacf79ed9193f9a9e848a65c8e4c3fc5dd4cf4', 2304, True),
    ('23', '98', 'w13'): ((1, 2304), '34d639c9826d3f417649ee57f3530322cc2787c47b333ccdd4858af5904dc86a', 2304, True),
    ('23', '99', 'w13'): ((1, 2304), 'e8235586ef2b394acc4ba2886cc1effa344cdd03a0a9eb9cccc4fd4c33033954', 2304, True),
    ('23', '100', 'w13'): ((1, 2304), '52694883647efbbe94312b4299c54b5c161bc28b5ca265fd6f37924e58cbf1d2', 2304, True),
    ('23', '101', 'w13'): ((1, 2304), 'cf211fac1f19c92d75f2755840d6c9c87e639476cf7131ac9c93b1e1b0976f59', 2304, True),
    ('23', '102', 'w13'): ((1, 2304), '38241f13370a136ea4caaaf92232c5ef1db5fe7c6bc45f9d7ff733b4203882f9', 2304, True),
    ('23', '103', 'w13'): ((1, 2304), '7fba50e167990b945e81709c30807b339dbdada684ef63e7c97431097fc5e628', 2304, True),
    ('23', '104', 'w13'): ((1, 2304), '08fa8676b1f476e1a67e9db15485a420f6ada0b4b6129e456e534f0277b2707e', 2304, True),
    ('23', '105', 'w13'): ((1, 2304), '7a6b03ad95cdc87960369226a2c6d8a8127068aa4a8d43bfc18caf15ad31768a', 2304, True),
    ('23', '106', 'w13'): ((1, 2304), 'b62bf58691f7930043a66d7535d99b7ab067080d35855f98df9209fb84deb9bd', 2304, True),
    ('23', '107', 'w13'): ((1, 2304), '2a0c04834b670a920fbb7af97e5feee1e1dc41fbe3462af5b23a1bfbab800c6e', 2304, True),
    ('23', '108', 'w13'): ((1, 2304), '04df40c8d2757126fcf3be7ecf56f8fd4259574de886be94551719d58730aa2d', 2304, True),
    ('23', '109', 'w13'): ((1, 2304), 'afbbf7fb2d8681b581cd3f501432e02fc01c5ba9740f25e945485b3866e70c97', 2304, True),
    ('23', '110', 'w13'): ((1, 2304), 'e88f9d469c14a4cf4ee3df8132e9f41bc5884322b6c0b7631d21e155606a7be1', 2304, True),
    ('23', '111', 'w13'): ((1, 2304), 'b8d8df2deb0aaa487502a9de1c1d7a99a2d1bb13e8467a104cf91fb91dcac9c6', 2304, True),
    ('23', '112', 'w13'): ((1, 2304), '7479e4670764c417b06789e88d576d846150df3a3eab54ed42a38fc525e0e9d3', 2304, True),
    ('23', '113', 'w13'): ((1, 2304), '4c1a79ea341dd7065fa3539a99174014e158be486c8673e58bc24b8ab69f166e', 2304, True),
    ('23', '114', 'w13'): ((1, 2304), '718301802f29044401fbe99254d6807504d5d86e6f7a9e428b8a8894dbde904c', 2304, True),
    ('23', '115', 'w13'): ((1, 2304), '0e20dec9c98d91e24105c0e6fa597959f9a5489e2614e4da879fde5c31d52660', 2304, True),
    ('23', '116', 'w13'): ((1, 2304), '1f4488e1d8d748b6218395ebfe22d61c82072d3741cb2ca26f99fea9e92e2013', 2304, True),
    ('23', '117', 'w13'): ((1, 2304), '931bda862ea358cf1364213f7d850a24e6e8a38621fd91d0392a419b5286d6fc', 2304, True),
    ('23', '118', 'w13'): ((1, 2304), 'be52a92889ea2f57ea28dc637e2187954dc84bf03541c15736e3b8591ed78a1a', 2304, True),
    ('23', '119', 'w13'): ((1, 2304), '261f85e9760feb37b737a18132f705f6a717ccaf00ffc452d11b389d6d0a12a4', 2304, True),
    ('23', '120', 'w13'): ((1, 2304), 'f240f000288b8f74a2735b41e4a8f0b604ec4e4a6d8555688b6feddd970e6c70', 2304, True),
    ('23', '121', 'w13'): ((1, 2304), '55b9377b5f9f4fac630c14b727522736b4b831abcd8ac63cc6b633f368c7b7e7', 2304, True),
    ('23', '122', 'w13'): ((1, 2304), 'fab577456e7b01128ff6a5a8a150491cfc2f712cf6367190d850836f56b93307', 2304, True),
    ('23', '123', 'w13'): ((1, 2304), '12ad1d4ecff19cbf53380d499a427257e66fadfe2242da3e3fe94d5fd62ccb81', 2304, True),
    ('23', '124', 'w13'): ((1, 2304), '5c4c63bdaee7812d86b02cdac5df59345cea064acca61a4ccaf70fcf7c5acc11', 2304, True),
    ('23', '125', 'w13'): ((1, 2304), '7143a8303f2f38ac2a77dd846f76a647e17e3bbc764cd56d0fabdc76aca6a9cb', 2304, True),
    ('23', '126', 'w13'): ((1, 2304), '97b9d83ecb5ff2a8cf06a8030dcaba30ec0a2ed88514552a669964715d9837ce', 2304, True),
    ('23', '127', 'w13'): ((1, 2304), '84633e95962237c666c5556f5864ba4aad1aa73a5351f2ab56936af8bbbfcc22', 2304, True),
    ('23', '0', 'w2'): ((1, 1152), '8556a9dc0f3d70e39b9c95238aef4e21bae6693412e68a522ba8b0282eb05a0f', 1152, True),
    ('23', '1', 'w2'): ((1, 1152), 'ed8965f342fb71c137594bea9f0bf28e66ddf8bfb978b16f1dbfc00e4c916f31', 1152, True),
    ('23', '2', 'w2'): ((1, 1152), '1d402c0bdceb81ba8b3b51ab2f25e0ac624737e52480761f2d0b4e7103a9e06e', 1152, True),
    ('23', '3', 'w2'): ((1, 1152), 'b1dab9477db987595d1e43c95fbdae2aad5f6d2ae13b899ab40d905a03cd95cf', 1152, True),
    ('23', '4', 'w2'): ((1, 1152), 'c23ece5538f4e138e81a8a91fae0f39eff37c3b98e7c04d28a307a7a4817fbb3', 1152, True),
    ('23', '5', 'w2'): ((1, 1152), '94ddd3702b3fb234fab933272dc302f358050254e40c05fa86cdbc33a782aaa5', 1152, True),
    ('23', '6', 'w2'): ((1, 1152), 'b2b25bcd4f4a1211ad1f1fd44c7cf4a01be082d5a58fc4654fe9eb796ec9f7e2', 1152, True),
    ('23', '7', 'w2'): ((1, 1152), 'd285c201f7def8abd092c40fca6687bf59e1c56798f96d52c7e89db33c1c74d5', 1152, True),
    ('23', '8', 'w2'): ((1, 1152), '6d39548c54e539c0594d7b6026c20faba50c879af3a068eb61c9d7820045e69b', 1152, True),
    ('23', '9', 'w2'): ((1, 1152), '7ef1c1491c21492ecf96b7d716cd231b3f3503560a83fb7e1436f8eea45696d8', 1152, True),
    ('23', '10', 'w2'): ((1, 1152), 'cbba8d007488ce7eca51fb5743b1d4db1cdb0aead7583bdde2f505901f7b47c2', 1152, True),
    ('23', '11', 'w2'): ((1, 1152), '777b6d337d8993634016bc7eafee3df1e5f8eaf60e084b70aa49f759919aca75', 1152, True),
    ('23', '12', 'w2'): ((1, 1152), '8931135d413aacb770a274a34e413c948f497f998f71aefecc5d3fd453224383', 1152, True),
    ('23', '13', 'w2'): ((1, 1152), '65262877e578eb56aeaad2c015e53cdd9dc1fe8899d91c6a8c5517de4f0ab6e2', 1152, True),
    ('23', '14', 'w2'): ((1, 1152), 'b55b3b17965ce7d83ded4f157c37d66370c7e0e18e39e51b940e3d3cd05bf887', 1152, True),
    ('23', '15', 'w2'): ((1, 1152), '08f5004b8a2650c01acfe63c24b3a856fb31d856c96e45b7131a2e2ec090c0ae', 1152, True),
    ('23', '16', 'w2'): ((1, 1152), '771fa5f08cfe978eaf1e20fe02cb8401010ef9720d02173b69c1fef794a58f0e', 1152, True),
    ('23', '17', 'w2'): ((1, 1152), '691531097e0376211fb65dda7fba19e2edc0d5dfa7f26e66ea6f13b7a601d253', 1152, True),
    ('23', '18', 'w2'): ((1, 1152), '327284352c54aec345588ca89e49eec4df7f3fe62e44dceb737d6dcbecd14b7a', 1152, True),
    ('23', '19', 'w2'): ((1, 1152), '232cc195afc11012778668ff14654feb30b958daa86331caaa24b546c79556c3', 1152, True),
    ('23', '20', 'w2'): ((1, 1152), '1bd725bc9653a068ca53c260e5b5a09c8111c44b9bdaa3292a4a2cdffc0f4bed', 1152, True),
    ('23', '21', 'w2'): ((1, 1152), '577f86e37ca8a739c94f4f4dd2d9bca516be3854855b0cd794dd97ab542ff075', 1152, True),
    ('23', '22', 'w2'): ((1, 1152), '216006126c834d64f2917a25da9ba1fc05686e85d68af7371781bf281b06fb2d', 1152, True),
    ('23', '23', 'w2'): ((1, 1152), 'b32501a71ddd5789373434c475f747c72a2d12d489e5aac84395d5dfaad57444', 1152, True),
    ('23', '24', 'w2'): ((1, 1152), '457ef054ea0f57b5e5478f397d110710762c7a0a8fbb6b8d0297c75a65f8255e', 1152, True),
    ('23', '25', 'w2'): ((1, 1152), 'bb370840ccfd8be356f2ccbdac68de8c49a65456a231c6f602a41221356deeb7', 1152, True),
    ('23', '26', 'w2'): ((1, 1152), '2a4284a43fe6a5221fcc4a33eab69a2ec4386e80f5a48b8374c84a3102a51737', 1152, True),
    ('23', '27', 'w2'): ((1, 1152), '5f278045fe9a67728bccb8c2ae817564026f9ae521b5af59b550b26aaa7e4013', 1152, True),
    ('23', '28', 'w2'): ((1, 1152), '54bede938ba5a8d6b298462f7e30a09743dd22a3a5aaf89f371c5ddc2a0a1c28', 1152, True),
    ('23', '29', 'w2'): ((1, 1152), '3df22e92cb6c5fb4bc74e2254d20b1dae20ab4fb4df1c76430f46dcb5f4316df', 1152, True),
    ('23', '30', 'w2'): ((1, 1152), '577740a2ca721ee0af32cbbc4a1b6e4cec24fbc918cadb38c8fc6edf7cf7f38a', 1152, True),
    ('23', '31', 'w2'): ((1, 1152), '5e70946ff462eb8ad038257b455560f0a040a2890d790ab8f2821829e26f2039', 1152, True),
    ('23', '32', 'w2'): ((1, 1152), '34ba0c75378d9500416d010dd3d7481c0a6801f7cd0500549b912889b561fe11', 1152, True),
    ('23', '33', 'w2'): ((1, 1152), '6dc60d0ac52bc17c35e84c29bea0343c2aae36ace100f29c481b47de6b667a0b', 1152, True),
    ('23', '34', 'w2'): ((1, 1152), '207a1cba87d2ff205c550721f217f2f216776408554a34be8df18a794b4b39cb', 1152, True),
    ('23', '35', 'w2'): ((1, 1152), '2e054e600beb4cd5e93c60e4f1864243689bdf9e003d22f6307d1b2a9ac39751', 1152, True),
    ('23', '36', 'w2'): ((1, 1152), '629b2687ff1115ad17c26fcbc5358e0d217879e51521f28aa8460d4b4961564b', 1152, True),
    ('23', '37', 'w2'): ((1, 1152), '938dcdf7dfc5c97f56ceb29c63d3b91f884233628adace845d66e5045d30c6e2', 1152, True),
    ('23', '38', 'w2'): ((1, 1152), 'cb416c171d997e98d29524f23fe73a6b5707b4a9e239fe858a5c67a84a6a7834', 1152, True),
    ('23', '39', 'w2'): ((1, 1152), '8bf900cb076564e0ad7fee1250ced4abea3a0fecce710606173a109e63a8983f', 1152, True),
    ('23', '40', 'w2'): ((1, 1152), 'c2523b9d5663002fb1a713851c519047634702c9ed7c96e8276231948e98c0aa', 1152, True),
    ('23', '41', 'w2'): ((1, 1152), 'a80e045f7a9ab24a2f8ebb07f63c17473ddec042be72c5c5d4d233c18b8e1e61', 1152, True),
    ('23', '42', 'w2'): ((1, 1152), 'd83a7b8d98953f0d4aab802f913fb9bd5dfb3fb4da4b14e637f8a25140353971', 1152, True),
    ('23', '43', 'w2'): ((1, 1152), 'c13ad4d65cdf92d1572de95a5eebfbce1b9dc9292bc8a53f7673bb0952540276', 1152, True),
    ('23', '44', 'w2'): ((1, 1152), '054f20efe5edafa7d8d26d7e697c11341fbc639850dc9379615b415b6dc0a90d', 1152, True),
    ('23', '45', 'w2'): ((1, 1152), '5994dd2e0039b5f029667389108c9cbcbb723710f6b7dc368c320327e32ec797', 1152, True),
    ('23', '46', 'w2'): ((1, 1152), 'e8e58b085b791b540a065bb0d88991f1472f488040675fb5265cc99dd885231c', 1152, True),
    ('23', '47', 'w2'): ((1, 1152), '4657e1d672909bcc9290b3a0593cf73f4e80a30ee637b51527dc0f5ff5295c86', 1152, True),
    ('23', '48', 'w2'): ((1, 1152), 'a47fe686b962c62f6a069193b0c86be60ac0b096a694e3aff1dcab184bbb68a7', 1152, True),
    ('23', '49', 'w2'): ((1, 1152), '06919c4e15def914370cad1310f719cf7c6ef7d725c25831f0803ef7af733b5c', 1152, True),
    ('23', '50', 'w2'): ((1, 1152), '8a5bdce0818c5b94b95bb0c11d2be9d43e555e7cd91d9cab9a8401c7634835b5', 1152, True),
    ('23', '51', 'w2'): ((1, 1152), 'ddc4cc5a5c7117461cce02d186d88c28787076f373b0cbc2b7d092c67e30abdc', 1152, True),
    ('23', '52', 'w2'): ((1, 1152), '64edb997b18f8aaacec145928fc86423b884e4ea8dbe07d935bce1730bbee198', 1152, True),
    ('23', '53', 'w2'): ((1, 1152), '632110242f30f8d8799c704b8a778ae7bddee002522f018a4139795d0dc1561e', 1152, True),
    ('23', '54', 'w2'): ((1, 1152), 'a2fb567a7e51fbc85ac7ad8b91994905d7ff7c5925151ed95b08286c771ceb7d', 1152, True),
    ('23', '55', 'w2'): ((1, 1152), 'ef36b22bd91b869c53605cd08061fe34a353c520925f24771c28e981498195b5', 1152, True),
    ('23', '56', 'w2'): ((1, 1152), 'ff8533b8cfb1adea295cb02ff901eac561dee03f618a1e7ac630dba4ccb3724d', 1152, True),
    ('23', '57', 'w2'): ((1, 1152), '34adb9c36e2324bde24ccf5f82418f18226f7e5c8742d397ab26faf2e1dff0eb', 1152, True),
    ('23', '58', 'w2'): ((1, 1152), 'e12b9d91204f49297e143e659bb0e7551eef86964b2b88fc8129f5e093a9b7b4', 1152, True),
    ('23', '59', 'w2'): ((1, 1152), 'e9c7019207bad2d9ac54a33b2f5619360e5943d9aba41b19c1274cdc2e717395', 1152, True),
    ('23', '60', 'w2'): ((1, 1152), 'c6bf6979838ae1583119b2f491b6b13c0f39d61cd6c9fd68e4b98e057f970eec', 1152, True),
    ('23', '61', 'w2'): ((1, 1152), 'e13618fc035679a78330a1618b80c43e70968bf899ead6b69e4c104b62242b2d', 1152, True),
    ('23', '62', 'w2'): ((1, 1152), '53a6205e70cc14fcd1cf67ebe3dd8200321e54c9e2eca59b3696d2dbcac76b15', 1152, True),
    ('23', '63', 'w2'): ((1, 1152), '34bcdbbc02ecf2523a03c75d829350d5630b6a64246294d431a81712107723fd', 1152, True),
    ('23', '64', 'w2'): ((1, 1152), 'b0f97c1e9783f32e33f923852097e5d6557c3736b0d87be9a1432fef58221620', 1152, True),
    ('23', '65', 'w2'): ((1, 1152), 'a53dba23730333429339608f4be76717598ac733c5b32851867ed81afd027536', 1152, True),
    ('23', '66', 'w2'): ((1, 1152), '57979f7f544b4befd66bbb22d5540d6d636ee84dd63fed82d53da84ff9410d0d', 1152, True),
    ('23', '67', 'w2'): ((1, 1152), '62343e89a9a09b6369ee200d92dfc280aa9d541aba290f46289c6f60f94278d6', 1152, True),
    ('23', '68', 'w2'): ((1, 1152), 'e4a46c4b819bdd4a23f1e6a28fe020808cbe898af2aabc0d61036a6d33c9ab93', 1152, True),
    ('23', '69', 'w2'): ((1, 1152), '61bd82506d3fdb5fa063a50c519f3952a65f13458d7fdc13f95c76aadf27c029', 1152, True),
    ('23', '70', 'w2'): ((1, 1152), '266487bb29064d46098af77755cb82dd075f66565bc098e22945eea30a510f6e', 1152, True),
    ('23', '71', 'w2'): ((1, 1152), '86fae9ab6de7ab66db8dd31688f096d985d6646ab3435bd9d19df9225bb71662', 1152, True),
    ('23', '72', 'w2'): ((1, 1152), 'cd8c4abbb0e6363686719f749fb277b08e4aec9fb00cd5b16b764e3ea6943f4a', 1152, True),
    ('23', '73', 'w2'): ((1, 1152), '1a3e3282a4cdb17baded4af039ea499c9fd104a82ff7eac359e80b5a3861961e', 1152, True),
    ('23', '74', 'w2'): ((1, 1152), '3a10ae71676d833bf972a9b905c3c8bda45770429567163ef04d5ea6b96c2bcd', 1152, True),
    ('23', '75', 'w2'): ((1, 1152), 'bece6179a910a52fbedac1bc93223a61802cc9630e9e06e59cc8b667c11839ce', 1152, True),
    ('23', '76', 'w2'): ((1, 1152), 'a057c55546bab7a4889f4750ac46af99a2f3808a25f58d82f607d241c76fc8e1', 1152, True),
    ('23', '77', 'w2'): ((1, 1152), '54dc65756e6b0f8443e01626519991062d3415533632f3423c10621094f4a871', 1152, True),
    ('23', '78', 'w2'): ((1, 1152), '739599d3cea40e7cd1c24e0c30fe92b9352a2bbacb57468a1baeaa867c4cdd9f', 1152, True),
    ('23', '79', 'w2'): ((1, 1152), '0bde66b3827f2c774e9fa27de42f49be13e7b285f6726e129f2c6acafe0ae0b3', 1152, True),
    ('23', '80', 'w2'): ((1, 1152), 'ecd1ee6a4111774a1013e2b2928a053a85777a94da1ed86a978d59374ac30280', 1152, True),
    ('23', '81', 'w2'): ((1, 1152), '0b2afa68edd17341dc0a2d3aee1b08b5b680a0f0998860cb04b404f85a542363', 1152, True),
    ('23', '82', 'w2'): ((1, 1152), '69e9ad02e133931bff38ef70d06bd9e2690d51aac416d522e2cf5f68f4b65329', 1152, True),
    ('23', '83', 'w2'): ((1, 1152), 'f17e78f6d75372664936601edcd0afea90550284db485c40bd82f6b43f1e03ad', 1152, True),
    ('23', '84', 'w2'): ((1, 1152), '054b05a8051dec2bcc641c877bd0e4bc4a16be457ce7d19b219533011b779fca', 1152, True),
    ('23', '85', 'w2'): ((1, 1152), 'ec283bc96ec2e50ce3f19db3dec0a9e81abad8906c56ea989f116ca6076a1979', 1152, True),
    ('23', '86', 'w2'): ((1, 1152), 'd80b6c703e1847915231934fabf87cf1d41510939450163ad09dff132b378c31', 1152, True),
    ('23', '87', 'w2'): ((1, 1152), '396e164911f3e9eac84baaa4116cc314caa62551a5222168ffc5744970f74afa', 1152, True),
    ('23', '88', 'w2'): ((1, 1152), '9d0e200422a6cc54945c66372dad1d1b1aac4192832a408db92accde7537f320', 1152, True),
    ('23', '89', 'w2'): ((1, 1152), '036f7629c1ac0c78183aa0710933f7f3ca3f73273db95f504a29e6cf091049bf', 1152, True),
    ('23', '90', 'w2'): ((1, 1152), '9c773eacc7307fdb47b99a53d239a0a3d65ad8c26d1f8c600584b88afc4e6061', 1152, True),
    ('23', '91', 'w2'): ((1, 1152), '8710d40433cff2cd0827e91aa434e673accf802eacc9ecba70b949cc2919d2fd', 1152, True),
    ('23', '92', 'w2'): ((1, 1152), 'a50be564287e4b9beb900aca9a94d2e2003c8550cb8507e4de29e7278081c8db', 1152, True),
    ('23', '93', 'w2'): ((1, 1152), 'c11848503e6e14529a9076302cbe3e4db7d169cea03c95ba2e82433b1ede2c45', 1152, True),
    ('23', '94', 'w2'): ((1, 1152), 'b867869fbf426476e2a72b4a2bf8f8a1cd858f5ae14c4b76e595c53678cf6d3b', 1152, True),
    ('23', '95', 'w2'): ((1, 1152), 'dbcb8303d24811ebd85661ff379eebec9bf966811da056f65b895d21c9459fd6', 1152, True),
    ('23', '96', 'w2'): ((1, 1152), '6636e7b56e04b0ce19aa09be0196b2f9056a972d29d4d60fc278cda516a481fe', 1152, True),
    ('23', '97', 'w2'): ((1, 1152), 'f03d28524a7405c637891835676335dece6e55498676a0981512252e45107f5a', 1152, True),
    ('23', '98', 'w2'): ((1, 1152), '7e0d78723d23b55ac1b22e0b82ff34341a93b5391db72790c572dbc5170bec3b', 1152, True),
    ('23', '99', 'w2'): ((1, 1152), '3792794e60b736b206f60152f983996852d439b5c19f756ebecbce09328d8398', 1152, True),
    ('23', '100', 'w2'): ((1, 1152), '62177132b638414ff4b35410c1ede8184309b1c7ff799aa49494d5aa6b956b0b', 1152, True),
    ('23', '101', 'w2'): ((1, 1152), '5328b062f528eaa3305e91774f1aeb6b410e5e56bc6635f92e62cdfe7c9f053d', 1152, True),
    ('23', '102', 'w2'): ((1, 1152), '773585269c2edce2542a261f39822a4ad51c53a030dcd762817333a5bb43c32c', 1152, True),
    ('23', '103', 'w2'): ((1, 1152), '09357210254828bb94b198ba0d781eabd19a087bf533de93dc1a5e3493eb7ba3', 1152, True),
    ('23', '104', 'w2'): ((1, 1152), 'cbc3c23250ef6e636ab1027256c7818d6a4cb1bfa0bc776f5a2ebcc1af7fd957', 1152, True),
    ('23', '105', 'w2'): ((1, 1152), 'd161fc7a5b416e0b586b5019f3de755d14131e1fc06b9d5209c1e2e869285665', 1152, True),
    ('23', '106', 'w2'): ((1, 1152), '0b347401880488895d311398357b4ad7b1eb1b7ab883ebdfc15ec2c9768bd92c', 1152, True),
    ('23', '107', 'w2'): ((1, 1152), 'c9a8374048c78133c2f718be98de6c78bdb13028b1963058ae05217c9a074132', 1152, True),
    ('23', '108', 'w2'): ((1, 1152), '8adc2a5dc15afac708a846bbb464873f1c0f0a59021bd9e9884ff8c0e8e49fe9', 1152, True),
    ('23', '109', 'w2'): ((1, 1152), '68840e87387e931bb5dff811388ee4fadb2f583e782a67c13b59556ea79a64b9', 1152, True),
    ('23', '110', 'w2'): ((1, 1152), 'e0b880d0a3bab5f94fe14fe2b8e1059fef6b9ea6eda5c628243374ce15087418', 1152, True),
    ('23', '111', 'w2'): ((1, 1152), 'dbc94f1f9793ff3ab4681e5302799e96539f0bb33503c063bb882c94c361f5ef', 1152, True),
    ('23', '112', 'w2'): ((1, 1152), '52fd88dfd39cff8a458c498a0ab7906876a3ed1c96d31b3ccd0dbc0bdb7f4162', 1152, True),
    ('23', '113', 'w2'): ((1, 1152), '9710eee4a3c8345e2b16a24748ced11cb60ced112445b8cfd28848ae83a89292', 1152, True),
    ('23', '114', 'w2'): ((1, 1152), '973f0bec13b94e048f8dc197662cc6bec859e6763c228950158e7fe647082515', 1152, True),
    ('23', '115', 'w2'): ((1, 1152), '6d8c44015ce195a4cf2ba5ac4c2899cca7a4ed12b3c07eb227d15ab2178932ea', 1152, True),
    ('23', '116', 'w2'): ((1, 1152), '2945c0a445943fa51a77185a1dbe116971b73c6c9618877bcbb3994e44f7530a', 1152, True),
    ('23', '117', 'w2'): ((1, 1152), 'dc013c0835ef2700a5af14059f2f6e8218826c8a7fff2d90555350a8242be912', 1152, True),
    ('23', '118', 'w2'): ((1, 1152), 'cf72e3191698b3e3a13cfcadc223e7c116c0f1a3ed8ccca3f29eba6e77d0b46b', 1152, True),
    ('23', '119', 'w2'): ((1, 1152), 'ce32b72edd5c455d5864f8959037c84a114a763d77c745799f7958c7e1e68589', 1152, True),
    ('23', '120', 'w2'): ((1, 1152), 'e4011fffeb5803803c160f2dba3bf1b9e444f64cd8e683b47dbe77ccad0c272c', 1152, True),
    ('23', '121', 'w2'): ((1, 1152), '23b3595b100783ca85ea91546c6c31f69c8dc01ed7b704d1ae32451f93919c17', 1152, True),
    ('23', '122', 'w2'): ((1, 1152), '19668675a2458336102bb5560011700329c07f6f64b09c1033fafd8d68df0dc3', 1152, True),
    ('23', '123', 'w2'): ((1, 1152), 'afc00cbf4c4d999e92f7be9d0594a642a2c94a6ad6ad3171d809c3ae30798bbd', 1152, True),
    ('23', '124', 'w2'): ((1, 1152), 'c07daeb5d56bdcb12fbcb43025efe5ff693f02d5dd42e806ddcc7e2ae768e8d7', 1152, True),
    ('23', '125', 'w2'): ((1, 1152), '03ca830a4d98e6491da65f128e424f165c8846959ddacb7e0d0a55fbb0a81c7d', 1152, True),
    ('23', '126', 'w2'): ((1, 1152), '2ca569adf706231d9c5c4a10a82471afc43a3dff4c37c265e9c3f5d6e0a9072a', 1152, True),
    ('23', '127', 'w2'): ((1, 1152), '2086d4c77eacf1d6beed8347a97f1a2d96822c492b51a82fd1bdf9523262bc73', 1152, True),
}

FROZEN_CROSS_BLOBS = {
    ('m64', '20', 'w13', 'weight'): (18432, '65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf', 4683688032, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('m64', '20', 'w13', 'scale'): (576, '337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba', 15831361632, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('m64', '20', 'w2', 'weight'): (9216, '561ceb522547fce4f353fe37c37090138398db9c4ebbb8ee2fe54b19efc6c5d3', 5363165280, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('m64', '20', 'w2', 'scale'): (288, 'a13a526447a37504effc53ee15f397354607663bec2bb9f6cf0d0655f21dcf38', 15852595296, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('m64', '21', 'w13', 'weight'): (18432, '3a58c39cfad1ce292e43e316bddbb50da34d48f30fe341112ae6575225cb74f5', 5702903904, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('m64', '21', 'w13', 'scale'): (576, '74de1872d318abd644513334ec48948606e62332ccd7e4dfa434b57ea43cba45', 15863212128, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('m64', '21', 'w2', 'weight'): (9216, '0988f97c94179a92f48724e50d91f2a74cb57856d742f426e48c7df14c74d9b3', 6382381152, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('m64', '21', 'w2', 'scale'): (288, '6b9769f6d07afec74b27a8a5c06537f3269df744537d4946e393fd9778896eb0', 15884445792, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('m64', '22', 'w13', 'weight'): (18432, '006d850a527ffcac909fa6d6e32daa50e4751e2a9566eca53121659342024f56', 6722119776, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('m64', '22', 'w13', 'scale'): (576, '76e6c1db570239f7d75a2e118a392bb51a47f13bd97b9414cde43349e171514f', 15895062624, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('m64', '22', 'w2', 'weight'): (9216, 'bd61036a42a193d345718e8ba69243b766208bbf588c638261ab42a261b95793', 7401597024, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('m64', '22', 'w2', 'scale'): (288, 'df7982db7e1fc3ed481ed906b74f1d27f7a4d2cba5008ee1af1ba4f0d95c6a9f', 15916296288, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
    ('m64', '23', 'w13', 'weight'): (18432, 'cb82065a85c45a98209ddf6bea304143c7bf0b7a1c3b6dc40ce22a36f0d27ac9', 7741335648, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', [128, 2304, 2304]),
    ('m64', '23', 'w13', 'scale'): (576, '47283e586ed867ecd57d5954b6251eefddfbb0156b5dfe804293fcb7fd6ded90', 15926913120, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', [128, 2304, 72]),
    ('m64', '23', 'w2', 'weight'): (9216, '2025b2d3ea170e69ba3bbdb544dcb52284e4e88aa0aa7c13fbc053d660433f80', 8420812896, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', [128, 2304, 1152]),
    ('m64', '23', 'w2', 'scale'): (288, 'af202555e118eda9134e8e510c5a1a45c905c001f7957bcd88fe2f9ac06d917d', 15948146784, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', [128, 2304, 36]),
}

FROZEN_TRANSITIVE_FILES = {
    'conversion/__init__.py': '01674d45212a46afe040497f35c38d877cd6929dcf1106c39bf4580e7f13f699',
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
    'gguf-py/gguf/vocab.py': 'fce519b621f873213973c8186b010d7c41d6bb22134e411c8d47bf3a3e63f807',
}


def m69_blob_facts(tuple_value):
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
        "The 1024 bounded MXFP8 expert row slices were fetched once out of "
        "band from the real HF checkpoint. The checker decodes only the "
        "embedded bytes; it makes no network calls and opens no cached "
        "checkpoint file. Slice byte ranges use absolute file offsets, which "
        "are data_base_offset plus the header data_offsets."
    ),
    "tensor_count": TENSOR_COUNT,
    "url": HF_URL,
}

EXPECTED_CONVERTER = {
    "amax": None,
    "denominator": None,
    "expert": None,
    "function": CONVERTER_FUNCTION,
    "kinds": {
        "w13": {
            "amax": None,
            "denominator": None,
            "expert": None,
            "expert_count": EXPERT_COUNT,
            "fake_scale_shape": [EXPERT_COUNT, 1, 72],
            "fake_weight_shape": [EXPERT_COUNT, 1, 2304],
            "logical_rows": 1,
            "name": "w13_weight",
            "output_cols": 2304,
            "output_dtype": "float32",
            "output_shape": [1, 2304],
            "precision": "MXFP8",
            "rows": {"start": 0, "step": 1, "stop": 1},
            "scale_group": 32,
        },
        "w2": {
            "amax": None,
            "denominator": None,
            "expert": None,
            "expert_count": EXPERT_COUNT,
            "fake_scale_shape": [EXPERT_COUNT, 1, 36],
            "fake_weight_shape": [EXPERT_COUNT, 1, 1152],
            "logical_rows": 1,
            "name": "w2_weight",
            "output_cols": 1152,
            "output_dtype": "float32",
            "output_shape": [1, 1152],
            "precision": "MXFP8",
            "rows": {"start": 0, "step": 1, "stop": 1},
            "scale_group": 32,
        },
    },
    "needles": DEQUANT_NEEDLES,
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
}

EXPECTED_SLICE_SPEC = {
    "w13": {
        "expert": None,
        "expert_count": EXPERT_COUNT,
        "output_cols": 2304,
        "precision": "MXFP8",
        "rows": {"start": 0, "step": 1, "stop": 1},
        "scale_bytes": 72,
        "scale_group": 32,
        "weight_bytes": 2304,
    },
    "w2": {
        "expert": None,
        "expert_count": EXPERT_COUNT,
        "output_cols": 1152,
        "precision": "MXFP8",
        "rows": {"start": 0, "step": 1, "stop": 1},
        "scale_bytes": 36,
        "scale_group": 32,
        "weight_bytes": 1152,
    },
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
    "gguf_tensor_mapping": {"path": TENSOR_MAPPING_REL, "sha256": TENSOR_MAPPING_SHA256},
    "gguf_writer": {"path": GGUF_WRITER_REL, "sha256": GGUF_WRITER_SHA256},
}

EXPECTED_REFERENCE = {
    "aggregate_order": "layers 20..23, kinds w13,w2, then experts 0..127; L:E:K:sha lines",
    "aggregate_output_sha256": REFERENCE_OUTPUT_SHA256,
    "block": 32,
    "e4m3_rule": E4M3_RULE,
    "finite_required": True,
    "kind": "independent numpy E4M3 decode, no converter table import",
    "scale_byte_255_rejected": True,
    "slice_count": 1024,
    "ue8m0_rule": UE8M0_RULE,
}

EXPECTED_BLOB_KEYS = {
    "absolute_start", "base64", "data_offsets", "dtype", "sha256",
    "shape", "slice_bytes", "source",
}
EXPECTED_OUTPUT_KEYS = {"finite", "sha256", "shape", "values"}


def m69_cross_blob_facts(layer, kind, blob):
    """Facts for the frozen M64 expert-0 8-row cross blob."""
    return m69_blob_facts(FROZEN_CROSS_BLOBS[("m64", layer, kind, blob)])


EXPECTED_SLICES = {
    "%s:%s:%s" % (layer, expert, kind): dict(
        {blob: m69_blob_facts(FROZEN_BLOBS[(layer, expert, kind, blob)]) for blob in BLOBS},
        expert=int(expert),
        layer=int(layer),
        kind=kind,
        output={
            "finite": FROZEN_OUTPUTS[(layer, expert, kind)][3],
            "sha256": FROZEN_OUTPUTS[(layer, expert, kind)][1],
            "shape": list(FROZEN_OUTPUTS[(layer, expert, kind)][0]),
            "values": FROZEN_OUTPUTS[(layer, expert, kind)][2],
        },
    )
    for layer, expert, kind in SLICE_KEYS
}

EXPECTED_CROSS = {
    "layer": LAYER_START,
    "m51_w13": {
        "scale": FROZEN_CROSS_BLOBS[("m64", "20", "w13", "scale")][1],
        "weight": FROZEN_CROSS_BLOBS[("m64", "20", "w13", "weight")][1],
    },
    "m51_w13_output_sha256": M51_OUTPUT_SHA256,
    "m52_w2": {
        "scale": FROZEN_CROSS_BLOBS[("m64", "20", "w2", "scale")][1],
        "weight": FROZEN_CROSS_BLOBS[("m64", "20", "w2", "weight")][1],
    },
    "m52_w2_output_sha256": M52_OUTPUT_SHA256,
    "m64_expert0": {
        "blob_digests": {
            layer: {
                kind: {blob: FROZEN_CROSS_BLOBS[("m64", layer, kind, blob)][1] for blob in BLOBS}
                for kind in KINDS
            }
            for layer in LAYER_KEYS
        },
        "output_digests": {
            layer: {kind: M64_OUTPUT_SHA256[(layer, kind)] for kind in KINDS}
            for layer in LAYER_KEYS
        },
        "prefix_lengths": {
            "w13": {"weight": 2304, "scale": 72},
            "w2": {"weight": 1152, "scale": 36},
        },
        "slices": {
            layer: {
                kind: {blob: m69_cross_blob_facts(layer, kind, blob) for blob in BLOBS}
                for kind in KINDS
            }
            for layer in LAYER_KEYS
        },
        "status": "PREFIX_REPRODUCED",
    },
    "status": "REPRODUCED",
}

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": len(FROZEN_TRANSITIVE_FILES),
    "files": FROZEN_TRANSITIVE_FILES,
    "roots": list(TRANSITIVE_SOURCE_ROOTS),
}

EXPECTED_SCOPE_FLAGS = {
    "all_128_routed_experts": True,
    "full_checkpoint": False,
    "full_checkpoint_parity_claimed": False,
    "item_b": "NO_GO_BLOCKED",
    "mxfp8_layers_20_through_23": True,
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
    "expert_count": EXPERT_COUNT,
    "experts_checked": "0..%d" % (EXPERT_COUNT - 1),
    "fetched_utc": FETCHED_UTC,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "layer_end": LAYER_END,
    "layer_start": LAYER_START,
    "m64_relationship": M64_RELATIONSHIP,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "row": ROW,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slice_count": len(SLICE_KEYS),
    "slice_spec": EXPECTED_SLICE_SPEC,
    "slices": EXPECTED_SLICES,
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
    "transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks",
    "constants_sha256", "converter_sha256", "cross_check_output_sha256",
    "cycle_audit_required", "description", "differing_bytes", "finite_values",
    "frozen_on", "full_checkpoint", "generation_only", "gguf_writer_sha256",
    "info", "item_b", "lazy_sha256", "layer_count", "layers_checked",
    "no_engine_run", "no_graph_execution", "no_timing", "note",
    "real_weight_slice", "reference_output_sha256", "scope", "slice_check_counts",
    "slice_count", "speed_claim", "summary_path", "tensor_mapping_sha256", "verdict",
}

STATIC_CHECK_NAMES = [
    "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
    "expert_coverage", "slice_coverage", "frozen_header_provenance",
    "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
    "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
    "gguf_writer_live_sha256", "dependency_pins", "converter_needles",
    "reference_spec", "slice_spec", "embedded_slice_blobs", "slice_identity",
    "output_digest_pins", "cross_check_identity", "scope_flags",
    "summary_expectations", "no_network", "no_probe_read",
    "file_read_allowlist", "startup_import_paths",
]
SLICE_CHECK_NAMES = [
    "slice_%s_%s_%s" % (layer, expert, kind) for layer, expert, kind in SLICE_KEYS
]
AGGREGATE_CHECK_NAMES = ["aggregate_output_digest", "aggregate_bit_exact", "finite_values"]
TAIL_CHECK_NAMES = [
    "cross_check_reproduction", "sentinel_write", "run_completed",
    "summary_shape", "committed_summary_authentic", "committed_summary_digest",
    "verdict_integrity",
]
CHECK_NAMES = STATIC_CHECK_NAMES + SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES + TAIL_CHECK_NAMES

NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
FILE_READ_ATTRS = {"read", "readline", "readlines", "read_bytes", "read_text", "open", "mmap"}
FILE_READ_ALLOWLIST = frozenset()
HEX_DIGITS = frozenset("0123456789abcdef")
IMPORT_GATE_CHECKS = tuple(STATIC_CHECK_NAMES) + ("committed_summary_authentic",)
_CONVERTER_CACHE = {}

def m69_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def m69_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def m69_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = m69_json_bytes(payload)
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


def m69_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(
            path, m69_json_bytes(m69_fail_closed_summary(m69_display_summary_path(REPO_ROOT, path)))
        )
        return True
    except OSError:
        return False


def m69_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def m69_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def m69_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def m69_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def m69_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def m69_strip_embedded_content(facts):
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
    section = dict(cross.get("m64_expert0") or {})
    if isinstance(section.get("slices"), dict):
        section["slices"] = {
            layer: {
                kind: {
                    blob: {k: v for k, v in item.items() if k != "base64"}
                    for blob, item in detail.items()
                }
                for kind, detail in group.items()
            }
            for layer, group in section["slices"].items()
        }
        cross["m64_expert0"] = section
    out["cross_check"] = cross
    return out

def m69_build_summary(verdict, blocker, checks, counts, info, differing, finite,
                      summary_path=SUMMARY_REL):
    m64_digests = ":".join(
        "%s:%s:%s" % (layer, kind, M64_OUTPUT_SHA256[(layer, kind)])
        for layer in LAYER_KEYS for kind in KINDS
    )
    cross_digests = "target:" + m64_digests + ":" + M51_OUTPUT_SHA256 + ":" + M52_OUTPUT_SHA256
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
        "reference_output_sha256": REFERENCE_TARGET,
        "base_sha256": None,
        "lazy_sha256": None,
        "constants_sha256": None,
        "tensor_mapping_sha256": None,
        "gguf_writer_sha256": None,
        "cross_check_output_sha256": cross_digests,
        "layer_count": len(LAYERS),
        "layers_checked": "%d..%d" % (LAYER_START, LAYER_END - 1),
        "slice_count": len(SLICE_KEYS),
        "slice_check_counts": {
            "total": len(SLICE_CHECK_NAMES), "passed": 0, "failed": len(SLICE_CHECK_NAMES),
        },
        "differing_bytes": differing,
        "finite_values": finite,
    }

def m69_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = m69_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup; parity NOT MEASURED / NOT VERIFIED"],
        0, 0, summary_path,
    )
    summary["sentinel"] = True
    return summary

def m69_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def m69_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = m69_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def m69_check_expert_coverage(facts):
    if not isinstance(facts, dict):
        return False
    for key, want in (
        ("layer_start", LAYER_START), ("layer_end", LAYER_END),
        ("expert_count", EXPERT_COUNT), ("row", ROW),
    ):
        if not m69_is_int(facts.get(key)) or facts[key] != want:
            return False
    section = facts.get("slices")
    if not isinstance(section, dict) or set(section) != set(
        "%s:%s:%s" % (l, e, k) for l, e, k in SLICE_KEYS
    ):
        return False
    return all(
        m69_is_int(section[key].get("layer")) and section[key]["layer"] in LAYERS
        and m69_is_int(section[key].get("expert"))
        and section[key]["expert"] in range(EXPERT_COUNT)
        and section[key].get("kind") in KINDS
        for key in section
    )

def m69_check_slice_coverage(checks, facts):
    """Bind coverage to the contract slice keys, not just to the local checks dict."""
    try:
        section = facts["slices"]
    except (KeyError, TypeError):
        return False
    expected = set("%s:%s:%s" % (l, e, k) for l, e, k in SLICE_KEYS)
    return (
        isinstance(section, dict)
        and set(section) == expected
        and all(name in checks and isinstance(checks[name], bool) for name in SLICE_CHECK_NAMES)
    )

def m69_check_embedded_slice_blobs(facts):
    try:
        section = facts["slices"]
        expected = set("%s:%s:%s" % (l, e, k) for l, e, k in SLICE_KEYS)
        if not isinstance(section, dict) or set(section) != expected:
            return False
        for layer, expert, kind in SLICE_KEYS:
            entry = section["%s:%s:%s" % (layer, expert, kind)]
            if set(entry) != (set(BLOBS) | {"layer", "expert", "kind", "output"}):
                return False
            for blob in BLOBS:
                detail = entry[blob]
                if set(detail) != EXPECTED_BLOB_KEYS:
                    return False
                encoded = detail["base64"]
                if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                    return False
                raw = base64.b64decode(encoded.encode("ascii"), validate=True)
                if len(raw) != detail["slice_bytes"] or m69_sha256_bytes(raw) != detail["sha256"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False

def m69_check_slice_identity(facts):
    try:
        section = facts["slices"]
        expected = set("%s:%s:%s" % (l, e, k) for l, e, k in SLICE_KEYS)
        if not isinstance(section, dict) or set(section) != expected:
            return False
        for layer, expert, kind in SLICE_KEYS:
            entry = section["%s:%s:%s" % (layer, expert, kind)]
            if (not m69_is_int(entry["layer"]) or entry["layer"] != int(layer)
                    or not m69_is_int(entry["expert"]) or entry["expert"] != int(expert)
                    or entry["kind"] != kind):
                return False
            for blob in BLOBS:
                detail = entry[blob]
                want = m69_blob_facts(FROZEN_BLOBS[(layer, expert, kind, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                start, stop = detail["data_offsets"]
                if not m69_is_int(start) or not m69_is_int(stop) or not 0 <= start < stop:
                    return False
                shape = detail["shape"]
                row_bytes = detail["slice_bytes"]
                if (not isinstance(shape, list) or len(shape) != 3
                        or shape[0] != EXPERT_COUNT or shape[2] != row_bytes):
                    return False
                row_offset = int(expert) * shape[1] * row_bytes
                if detail["absolute_start"] != EXPECTED_HEADER["data_base"] + start + row_offset:
                    return False
                if detail["slice_bytes"] > stop - start:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False

def m69_check_output_pins(facts):
    try:
        section = facts["slices"]
        for layer, expert, kind in SLICE_KEYS:
            output = section["%s:%s:%s" % (layer, expert, kind)]["output"]
            if set(output) != EXPECTED_OUTPUT_KEYS:
                return False
            want = FROZEN_OUTPUTS[(layer, expert, kind)]
            if output != {
                "finite": want[3], "sha256": want[1],
                "shape": list(want[0]), "values": want[2],
            }:
                return False
            if not output["finite"] or not m69_is_sha256(output["sha256"]):
                return False
            if not m69_is_int(output["values"]) or output["values"] <= 0:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False

def m69_check_cross_identity(facts):
    try:
        cross = facts["cross_check"]
        if not isinstance(cross, dict) or set(cross) != set(EXPECTED_CROSS):
            return False
        for key in ("layer", "status", "m51_w13_output_sha256", "m52_w2_output_sha256"):
            if cross[key] != EXPECTED_CROSS[key]:
                return False
        for key in ("m51_w13", "m52_w2"):
            if set(cross[key]) != set(BLOBS):
                return False
            for blob in BLOBS:
                if cross[key][blob] != EXPECTED_CROSS[key][blob]:
                    return False
        section = cross["m64_expert0"]
        want_section = EXPECTED_CROSS["m64_expert0"]
        if not isinstance(section, dict) or set(section) != set(want_section):
            return False
        for key in ("blob_digests", "output_digests", "prefix_lengths", "status"):
            if section[key] != want_section[key]:
                return False
        slices = section["slices"]
        if set(slices) != set(LAYER_KEYS):
            return False
        for layer in LAYER_KEYS:
            if set(slices[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                if set(slices[layer][kind]) != set(BLOBS):
                    return False
                for blob in BLOBS:
                    detail = slices[layer][kind][blob]
                    want = m69_cross_blob_facts(layer, kind, blob)
                    if detail != dict(want, base64=detail["base64"]):
                        return False
                    raw = base64.b64decode(detail["base64"].encode("ascii"), validate=True)
                    if len(raw) != detail["slice_bytes"] or m69_sha256_bytes(raw) != detail["sha256"]:
                        return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False

def m69_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and m69_parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def m69_parse_byte_range(value):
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


def m69_check_live_hash(path, expected):
    return path.is_file() and m69_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def m69_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def m69_check_needles(root, facts, needles, path):
    text = m69_read_text(root / path)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == DEQUANT_NEEDLES and all(needle in text for needle in needles)


def m69_check_converter_needles(root, facts):
    return m69_check_needles(root, facts, DEQUANT_NEEDLES, CONVERTER_REL)


def m69_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def m69_check_reference_spec(facts):
    return isinstance(facts, dict) and facts.get("reference") == EXPECTED_REFERENCE


def m69_check_slice_spec(facts):
    return isinstance(facts, dict) and facts.get("slice_spec") == EXPECTED_SLICE_SPEC


def m69_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def m69_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def m69_check_no_network():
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


def m69_check_no_probe_read():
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


def m69_check_file_read_allowlist():
    """Static self-check: every file-read call is on an explicitly allowed object."""
    tree = ast.parse(_TRUSTED_PATH_READ_TEXT(Path(__file__), encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in FILE_READ_ATTRS:
            continue
        receiver = node.func.value
        if not isinstance(receiver, ast.Name) or (receiver.id, node.func.attr) not in FILE_READ_ALLOWLIST:
            return False
    return True


def m69_check_summary_shape(summary):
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
        or not all(m69_is_int(value) for value in counts.values())
    ):
        return False
    slice_counts = summary["slice_check_counts"]
    if (
        not isinstance(slice_counts, dict)
        or set(slice_counts) != {"total", "passed", "failed"}
        or not all(m69_is_int(value) for value in slice_counts.values())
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
    if not isinstance(summary["generation_only"], bool):
        return False
    for key in ("base_sha256", "lazy_sha256", "constants_sha256", "tensor_mapping_sha256",
                "gguf_writer_sha256", "converter_sha256"):
        if not m69_is_sha256(summary[key]):
            return False
    if summary["reference_output_sha256"] != REFERENCE_TARGET:
        return False
    if summary["cross_check_output_sha256"] != CROSS_CHECK_TARGET:
        return False
    for key in ("differing_bytes", "finite_values", "layer_count", "slice_count"):
        if not m69_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["layer_count"] != len(LAYERS) or summary["slice_count"] != len(SLICE_KEYS):
        return False
    if summary["layers_checked"] != "%d..%d" % (LAYER_START, LAYER_END - 1):
        return False
    return "sentinel" not in summary

def m69_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = m69_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != FROZEN_TRANSITIVE_FILES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def m69_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = m69_collect_source_snapshot(root, facts)
    return ok


def m69_decode_slices(facts):
    section = facts["slices"]
    expected = set("%s:%s:%s" % (l, e, k) for l, e, k in SLICE_KEYS)
    if not isinstance(section, dict) or set(section) != expected:
        raise ValueError("M69: slice key set mismatch")
    blobs = {}
    for layer, expert, kind in SLICE_KEYS:
        entry = section["%s:%s:%s" % (layer, expert, kind)]
        if set(entry) != (set(BLOBS) | {"layer", "expert", "kind", "output"}):
            raise ValueError("M69: slice field set mismatch")
        blobs[(layer, expert, kind)] = {
            name: base64.b64decode(entry[name]["base64"].encode("ascii"), validate=True)
            for name in BLOBS
        }
    cross = facts["cross_check"]["m64_expert0"]["slices"]
    if not isinstance(cross, dict) or set(cross) != set(LAYER_KEYS):
        raise ValueError("M69: cross layer set mismatch")
    for layer in LAYER_KEYS:
        if set(cross[layer]) != set(KINDS):
            raise ValueError("M69: cross kind set mismatch")
        for kind in KINDS:
            entry = cross[layer][kind]
            if set(entry) != set(BLOBS):
                raise ValueError("M69: cross blob set mismatch")
            blobs[("m64", layer, kind)] = {
                name: base64.b64decode(entry[name]["base64"].encode("ascii"), validate=True)
                for name in BLOBS
            }
    return blobs

class _M69SnapshotLoader:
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


class _M69SnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M69: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _M69SnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _m69_preload_external_modules(root=None):
    """Preload trusted dependencies without ever importing from the checked tree."""
    blocked = {str(Path.cwd().resolve()), str(REPO_ROOT.resolve()), str(AUDIT_DIR.resolve())}
    if root is not None:
        blocked.add(str(Path(root).resolve()))
    saved_path = list(sys.path)
    try:
        trusted_path = []
        for entry in saved_path:
            if not entry or not Path(entry).is_absolute():
                continue
            if str(Path(entry).resolve()) in blocked:
                continue
            if (Path(entry) / "transformers.py").is_file() or (Path(entry) / "yaml.py").is_file():
                continue
            trusted_path.append(entry)
        sys.path[:] = trusted_path
        for name in EXTERNAL_PRELOAD_MODULES:
            try:
                __import__(name)
            except ImportError:
                pass
        try:
            import transformers as _m69_tf
            getattr(_m69_tf, "AutoConfig", None)
        except Exception:
            pass
    finally:
        sys.path[:] = saved_path


def m69_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m69_conv_" + m69_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def m69_install_snapshot_loader(root, snapshot, converter_path):
    _m69_preload_external_modules(root)
    module_map, prefix = m69_build_module_map(root, snapshot, converter_path)
    finder = _M69SnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def m69_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def m69_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = m69_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M69: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M69: converter source is not in the pinned snapshot")
    key = (str(path), m69_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = m69_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _M69SnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        m69_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def m69_make_inputs(blobs, facts, key):
    """Build eager (128,1,cols) fake tensors with the real row at the slice expert."""
    layer, expert_key, kind = key
    if layer not in LAYER_KEYS or expert_key not in EXPERT_KEYS or kind not in KINDS:
        raise ValueError("M69: invalid slice key")
    expert = int(expert_key)
    spec = facts["converter"]["kinds"][kind]
    weight_cols = spec["output_cols"]
    scale_cols = weight_cols // spec["scale_group"]
    if len(blobs["weight"]) != weight_cols or len(blobs["scale"]) != scale_cols:
        raise ValueError("M69: row blob length mismatch")
    weight = torch.zeros((EXPERT_COUNT, 1, weight_cols), dtype=torch.uint8)
    scales = torch.zeros((EXPERT_COUNT, 1, scale_cols), dtype=torch.uint8)
    weight[expert, 0, :] = torch.frombuffer(
        bytearray(blobs["weight"]), dtype=torch.uint8
    ).clone().reshape(1, weight_cols)
    scales[expert, 0, :] = torch.frombuffer(
        bytearray(blobs["scale"]), dtype=torch.uint8
    ).clone().reshape(1, scale_cols)
    weight = weight.view(torch.float8_e4m3fn)
    rows = slice(spec["rows"]["start"], spec["rows"]["stop"], spec["rows"]["step"])
    if tuple(weight.shape) != tuple(spec["fake_weight_shape"]):
        raise ValueError("M69: fake weight shape mismatch")
    if tuple(scales.shape) != tuple(spec["fake_scale_shape"]):
        raise ValueError("M69: fake scale shape mismatch")
    return weight, scales, spec["name"], expert, rows

def m69_independent_e4m3_table():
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


def m69_independent_reference_rows(blobs, kind, logical_rows):
    """Independent E4M3/UE8M0 decode of a bounded MXFP8 expert slice."""
    out_cols = {"w13": 2304, "w2": 1152}[kind]
    scale_cols = out_cols // 32
    packed = np.frombuffer(blobs["weight"], dtype=np.uint8).reshape(logical_rows, out_cols)
    stored = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(logical_rows, scale_cols)
    if np.any(stored == 255):
        raise ValueError("independent reference: UE8M0 byte 255 is NaN")
    table = m69_independent_e4m3_table()
    values = table[packed]
    if np.isnan(values).any():
        raise ValueError("independent reference: NaN E4M3 weight")
    block_scale = np.ldexp(
        np.ones(stored.shape, dtype=np.float32), stored.astype(np.int32) - 127
    )
    with np.errstate(over="ignore", invalid="ignore"):
        values.reshape(logical_rows, -1, 32)[:] *= block_scale[:, :, None]
    return values


def m69_independent_reference(blobs, facts, kind):
    """Independent decode of the one-row slice using the frozen converter spec."""
    spec = facts["converter"]["kinds"][kind]
    return m69_independent_reference_rows(blobs, kind, spec["logical_rows"])

def m69_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


def m69_check_startup_import_paths():
    """Fail closed if a security-relevant module was loaded from a shadowable path."""
    untrusted = {AUDIT_DIR.resolve(), Path.cwd().resolve()}
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            untrusted.add(Path(entry).resolve())
    for module in (hashlib, json, os, base64, tempfile, importlib.util, np, torch):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path in untrusted or any(parent in untrusted for parent in path.parents):
            return False
        if not any(
            "python" in part.lower() or "site-packages" in part.lower()
            or "dist-packages" in part.lower()
            for part in path.parts[:-1]
        ):
            return False
    return True


def m69_make_m64_inputs(blobs, kind):
    """Fake tensors for one frozen M64 expert-0 8-row cross slice."""
    if kind not in KINDS:
        raise ValueError("M69: invalid M64 cross key")
    logical_rows, weight_cols = {"w13": (8, 2304), "w2": (8, 1152)}[kind]
    scale_cols = weight_cols // 32
    if len(blobs["weight"]) != logical_rows * weight_cols:
        raise ValueError("M69: M64 weight blob length mismatch")
    if len(blobs["scale"]) != logical_rows * scale_cols:
        raise ValueError("M69: M64 scale blob length mismatch")
    weight = torch.frombuffer(bytearray(blobs["weight"]), dtype=torch.uint8).clone().reshape(
        1, logical_rows, weight_cols
    ).view(torch.float8_e4m3fn)
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(
        1, logical_rows, scale_cols
    )
    return weight, scale, kind + "_weight", 0, slice(0, logical_rows, 1)


def m69_reference_aggregate_digest(facts):
    """Digest of the ordered per-slice output digests, pinned for the whole gate."""
    blob = "".join(
        "%s:%s:%s:%s\n" % (
            layer, expert, kind,
            facts["slices"]["%s:%s:%s" % (layer, expert, kind)]["output"]["sha256"],
        )
        for layer, kind, expert in EXPECTED_AGGREGATE_ORDER
    )
    return m69_sha256_bytes(blob.encode("ascii"))


def m69_run_slice_checks(facts, module, blobs, info):
    """Call the live converter and independent reference on all 1024 slices."""
    result = {name: False for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES}
    differing = 0
    finite = 0
    exact_ok = True
    finite_ok = True
    digest_ok = True
    try:
        live_digests = {}
        for layer, expert, kind in SLICE_KEYS:
            raw = blobs[(layer, expert, kind)]
            key = "%s:%s:%s" % (layer, expert, kind)
            output = facts["slices"][key]["output"]
            args = m69_make_inputs(raw, facts, (layer, expert, kind))
            converted = module._dequant_expert_chunk(
                lambda: args[0], lambda: args[1], None, None,
                args[2], args[3], args[4],
            )
            reference = m69_independent_reference(raw, facts, kind)
            converted_bytes = converted.tobytes()
            reference_bytes = reference.tobytes()
            diff = m69_count_differing_bytes(converted_bytes, reference_bytes)
            differing += diff if m69_is_int(diff) and diff >= 0 else 10 ** 9
            n_finite = int(np.count_nonzero(np.isfinite(converted)))
            finite += n_finite
            slice_ok = bool(
                converted.dtype == np.float32
                and list(converted.shape) == output["shape"]
                and converted.size == output["values"]
                and m69_sha256_bytes(converted_bytes) == output["sha256"]
                and m69_sha256_bytes(reference_bytes) == output["sha256"]
                and converted_bytes == reference_bytes
                and diff == 0
                and n_finite == output["values"]
                and bool(np.isfinite(reference).all())
                and not np.any(raw["scale"] == 255)
                and args[3] == int(expert)
            )
            result["slice_%s_%s_%s" % (layer, expert, kind)] = slice_ok
            digest_ok = (digest_ok and m69_sha256_bytes(converted_bytes) == output["sha256"]
                         and m69_sha256_bytes(reference_bytes) == output["sha256"])
            exact_ok = exact_ok and converted_bytes == reference_bytes and diff == 0
            finite_ok = finite_ok and n_finite == output["values"] and bool(np.isfinite(reference).all())
            live_digests[(layer, expert, kind)] = m69_sha256_bytes(converted_bytes)
        ordered = "".join(
            "%s:%s:%s:%s\n" % (layer, expert, kind, live_digests[(layer, expert, kind)])
            for layer, kind, expert in EXPECTED_AGGREGATE_ORDER
        )
        live_digest = m69_sha256_bytes(ordered.encode("ascii"))
        pinned_digest = m69_reference_aggregate_digest(facts)
        result["aggregate_output_digest"] = bool(
            digest_ok and live_digest == REFERENCE_OUTPUT_SHA256
            and pinned_digest == REFERENCE_OUTPUT_SHA256
        )
        result["aggregate_bit_exact"] = bool(exact_ok and differing == 0)
        result["finite_values"] = bool(finite_ok and finite == TOTAL_OUTPUT_VALUES)
        matched = sum(1 for name in SLICE_CHECK_NAMES if result[name] is True)
        if matched == len(SLICE_KEYS) and result["aggregate_bit_exact"]:
            info.append(
                "live dequant: 4 layers x 128 experts x 2 kinds = 1024 MXFP8 row-0 slices; "
                "converter and independent E4M3/UE8M0 reference agree byte-for-byte on every slice"
            )
        else:
            info.append(
                "live dequant: NOT VERIFIED; only %d/%d row-0 expert slices passed; "
                "no byte-exact parity is asserted by this summary (NO_GO)"
                % (matched, len(SLICE_KEYS))
            )
        if matched == len(SLICE_KEYS) and result["aggregate_output_digest"]:
            info.append(
                "digests: 1024/1024 per-slice converter and reference F32 outputs match the "
                "frozen digests; ordered aggregate output digest %s" % live_digest
            )
        else:
            info.append(
                "digests: NOT VERIFIED; only %d/%d per-slice outputs matched the frozen "
                "digests; aggregate %s does not establish a match (NO_GO; target %s)"
                % (matched, len(SLICE_KEYS), live_digest, REFERENCE_OUTPUT_SHA256)
            )
        info.append(
            "finite: %d/%d F32 values finite; differing converter/reference bytes %d/%d"
            % (finite, TOTAL_OUTPUT_VALUES, differing, TOTAL_OUTPUT_VALUES * 4)
        )
        info.append(
            "decode rules: %s; %s; the checker never imports the converter E4M3 table"
            % (E4M3_RULE, UE8M0_RULE)
        )
    except Exception as exc:
        info.append("slice_checks_exception: %s: %s" % (type(exc).__name__, exc))
        info.append("live dequant: NOT MEASURED; no parity is asserted by this summary")
    return result, differing, finite

def m69_run_cross_check(facts, module, info):
    """Require both frozen M64 all-layer prefixes and layer-20 M51/M52 digests."""
    try:
        new_blobs = m69_decode_slices(facts)
        cross_blobs = m69_decode_slices(facts)
        for layer in LAYER_KEYS:
            for kind in KINDS:
                for blob in BLOBS:
                    short = new_blobs[(layer, "0", kind)][blob]
                    long = cross_blobs[("m64", layer, kind)][blob]
                    want_len = EXPECTED_CROSS["m64_expert0"]["prefix_lengths"][kind][blob]
                    if len(short) != want_len or not long.startswith(short):
                        info.append("cross_check: NOT VERIFIED; M64 %s %s %s prefix mismatch"
                                    % (layer, kind, blob))
                        return False
                    if m69_sha256_bytes(short) != FROZEN_BLOBS[(layer, "0", kind, blob)][1]:
                        return False
                    if m69_sha256_bytes(long) != FROZEN_CROSS_BLOBS[("m64", layer, kind, blob)][1]:
                        return False
        for layer in LAYER_KEYS:
            for kind in KINDS:
                expected = EXPECTED_CROSS["m64_expert0"]["output_digests"][layer][kind]
                args = m69_make_m64_inputs(cross_blobs[("m64", layer, kind)], kind)
                converted = module._dequant_expert_chunk(
                    lambda: args[0], lambda: args[1], None, None,
                    args[2], args[3], args[4],
                )
                if m69_sha256_bytes(converted.tobytes()) != expected:
                    info.append("cross_check: NOT VERIFIED; M64 layer %s %s output digest mismatch"
                                % (layer, kind))
                    return False
                if not bool(np.isfinite(converted).all()):
                    return False
                if (m69_sha256_bytes(converted[0:1].tobytes())
                        != FROZEN_OUTPUTS[(layer, "0", kind)][1]):
                    info.append("cross_check: NOT VERIFIED; layer %s row-0 %s digest mismatch"
                                % (layer, kind))
                    return False
        for kind, expected in (("w13", M51_OUTPUT_SHA256), ("w2", M52_OUTPUT_SHA256)):
            pin = "m51_w13" if kind == "w13" else "m52_w2"
            for blob in BLOBS:
                if EXPECTED_CROSS[pin][blob] != FROZEN_CROSS_BLOBS[("m64", "20", kind, blob)][1]:
                    return False
            args = m69_make_m64_inputs(cross_blobs[("m64", "20", kind)], kind)
            converted = module._dequant_expert_chunk(
                lambda: args[0], lambda: args[1], None, None,
                args[2], args[3], args[4],
            )
            reference = m69_independent_reference_rows(
                cross_blobs[("m64", "20", kind)], kind, 8
            )
            if (m69_sha256_bytes(converted.tobytes()) != expected
                    or m69_sha256_bytes(reference.tobytes()) != expected
                    or converted.tobytes() != reference.tobytes()):
                info.append("cross_check: NOT VERIFIED; layer-20 %s M51/M52 digest mismatch" % kind)
                return False
        info.append(
            "cross_check: M64 expert-0 8-row blobs on all 4 layers contain the M69 row-0 "
            "blobs as exact byte prefixes and reproduce all 8 frozen M64 output digests "
            "byte-for-byte; layer-20 converter and reference reproduce the frozen M51 w13 "
            "digest %s and M52 w2 digest %s; no parity beyond dequant is claimed"
            % (M51_OUTPUT_SHA256, M52_OUTPUT_SHA256)
        )
        return True
    except Exception as exc:
        info.append("cross_check_exception: %s: %s" % (type(exc).__name__, exc))
        info.append("cross_check: NOT MEASURED; no parity is asserted by this summary")
        return False

def m69_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = m69_verdict_counts
    trusted_build_summary = m69_build_summary
    trusted_json_bytes = m69_json_bytes
    trusted_write_json = m69_write_json
    trusted_sha256_bytes = m69_sha256_bytes
    trusted_check_summary_shape = m69_check_summary_shape
    trusted_fail_closed_summary = m69_fail_closed_summary
    trusted_neutralize_summary = m69_neutralize_summary
    trusted_display_path = m69_display_summary_path
    trusted_load_module = m69_load_converter_module
    trusted_run_slices = m69_run_slice_checks
    trusted_run_cross = m69_run_cross_check
    trusted_restore = _m69_restore_trusted_state
    trusted_check_transitive = m69_check_transitive_source_pins
    trusted_collect_snapshot = m69_collect_source_snapshot
    trusted_slice_coverage = m69_check_slice_coverage
    trusted_startup_import_paths = m69_check_startup_import_paths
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
    uncommitted_bootstrap = bool(bootstrap and not m69_is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure(canonical_path)
    converter_sha = measure(root / CONVERTER_REL)
    base_sha = measure(root / BASE_REL)
    mapping_sha = measure(root / TENSOR_MAPPING_REL)
    constants_sha = measure(root / CONSTANTS_REL)
    lazy_sha = measure(root / LAZY_REL)
    writer_sha = measure(root / GGUF_WRITER_REL)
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
        checks["frozen_contract"] = m69_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            m69_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["expert_coverage"] = m69_check_expert_coverage(facts)
        checks["slice_coverage"] = trusted_slice_coverage(checks, facts)
        checks["startup_import_paths"] = trusted_startup_import_paths()
        checks["frozen_header_provenance"] = m69_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = m69_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = m69_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = m69_check_live_hash(
            root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256
        )
        checks["constants_live_sha256"] = m69_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = m69_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["gguf_writer_live_sha256"] = m69_check_live_hash(root / GGUF_WRITER_REL, GGUF_WRITER_SHA256)
        checks["dependency_pins"] = m69_check_dependency_pins(facts)
        checks["converter_needles"] = m69_check_converter_needles(root, facts)
        checks["reference_spec"] = m69_check_reference_spec(facts)
        checks["slice_spec"] = m69_check_slice_spec(facts)
        checks["embedded_slice_blobs"] = m69_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = m69_check_slice_identity(facts)
        checks["output_digest_pins"] = m69_check_output_pins(facts)
        checks["cross_check_identity"] = m69_check_cross_identity(facts)
        checks["scope_flags"] = m69_check_scope_flags(facts)
        checks["summary_expectations"] = m69_check_summary_expectations(facts)
        checks["no_network"] = m69_check_no_network()
        checks["no_probe_read"] = m69_check_no_probe_read()
        checks["file_read_allowlist"] = m69_check_file_read_allowlist()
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
                blobs = m69_decode_slices(facts)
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
        measurement_ok = all(checks[name] for name in (
            "frozen_contract", "frozen_checker_sha256", "expert_coverage", "slice_coverage",
            "startup_import_paths", "frozen_header_provenance", "embedded_slice_blobs",
            "slice_identity", "output_digest_pins", "cross_check_identity",
            "cross_check_reproduction", "committed_summary_authentic",
        ) + tuple(SLICE_CHECK_NAMES) + tuple(AGGREGATE_CHECK_NAMES))
        evidence_ok = measurement_ok and all(checks[name] for name in (
            "frozen_header_provenance", "frozen_contract", "embedded_slice_blobs", "no_network",
        ))
        if evidence_ok:
            info.append(
                "evidence: real HF MXFP8 expert slices from %s, header len %d, data base %d, "
                "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
                % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
            )
        else:
            info.append("provenance: NOT VERIFIED on NO_GO; no header or slice claim is asserted")
        if measurement_ok and checks["embedded_slice_blobs"]:
            info.append(
                "slices: %d layers x %d experts x %d kinds (w13 row 0 -> 1x2304, "
                "w2 row 0 -> 1x1152), %d bounded MXFP8 slices embedded as base64"
                % (len(LAYERS), EXPERT_COUNT, len(KINDS), len(SLICE_KEYS))
            )
        else:
            info.append("slices: NOT VERIFIED on NO_GO; no embedded-slice claim is asserted")
        pins_ok = measurement_ok and all(checks[name] for name in (
            "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
            "constants_live_sha256", "lazy_live_sha256", "gguf_writer_live_sha256",
            "dependency_pins", "converter_needles",
        ))
        if pins_ok:
            info.append(
                "pin closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s; "
                "%s sha256 %s; %s sha256 %s"
                % (
                    CONVERTER_REL, CONVERTER_SHA256, BASE_REL, BASE_SHA256,
                    TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256, CONSTANTS_REL, CONSTANTS_SHA256,
                    LAZY_REL, LAZY_SHA256, GGUF_WRITER_REL, GGUF_WRITER_SHA256,
                )
            )
        else:
            info.append("pins: NOT VERIFIED on NO_GO; no dependency or converter claim is asserted")
        if measurement_ok and checks["transitive_source_pins"]:
            info.append(
                "transitive source pins: %d Python files under conversion/ and gguf-py/gguf/ "
                "are frozen and verified before any import; no bytecode cache is read or "
                "written for pinned modules" % len(FROZEN_TRANSITIVE_FILES)
            )
        else:
            info.append(
                "transitive source pins: NOT VERIFIED on NO_GO; no source-snapshot claim is asserted"
            )
        cross_ok = measurement_ok and bool(checks["cross_check_identity"] and checks["cross_check_reproduction"])
        if cross_ok:
            info.append(M64_RELATIONSHIP)
            info.append(DOC_NOTE)
        else:
            info.append("M64/M51/M52: NOT VERIFIED on NO_GO; no cross-check claim is asserted")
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
        summary["gguf_writer_sha256"] = writer_sha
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
    # Measure the canonical-form summary digest on every authoritative run,
    # including --out. Bootstrap keeps it informational until a pin exists.
    digest_ok = (
        trusted_sha256_bytes(
            trusted_json_bytes(assemble(SUMMARY_REL, generation_only_value=False))
        ) == EXPECTED_SUMMARY_SHA256
    )
    checks["committed_summary_digest"] = True if bootstrap else digest_ok
    if not bootstrap and not digest_ok:
        info.append(
            "committed summary digest: NOT VERIFIED; the canonical-form summary "
            "does not match the committed pin (NO_GO)"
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

def m69_print_summary(summary):
    counts = summary["check_counts"]
    slices = summary["slice_check_counts"]
    print("%s %d/%d" % (summary["verdict"], counts["passed"], counts["total"]))
    print("verdict: " + summary["verdict"])
    print("blocker: " + summary["blocker"])
    print("generation_only: %s" % ("true" if summary["generation_only"] else "false"))
    print("slice checks: %d/%d" % (slices["passed"], slices["total"]))
    for name in sorted(summary["checks"]):
        print("  %-32s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %d" % summary["differing_bytes"])
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)

def m69_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def m69_main(argv=None):
    trusted_run = m69_run_check
    trusted_print = m69_print_summary
    args = m69_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
        print("BOOTSTRAP WARNING: uncommitted / generation-only; no committed digest was verified")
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
    "m69_verdict_counts", "m69_build_summary", "m69_json_bytes", "m69_sha256_bytes",
    "m69_check_summary_shape", "m69_write_json", "m69_fail_closed_summary",
    "m69_neutralize_summary", "m69_display_summary_path", "m69_load_json",
    "m69_is_sha256", "m69_is_int", "m69_check_frozen_contract",
    "m69_check_expert_coverage", "m69_check_slice_coverage",
    "m69_check_embedded_slice_blobs", "m69_check_slice_identity",
    "m69_check_output_pins", "m69_check_cross_identity",
    "m69_check_header_provenance", "m69_parse_byte_range", "m69_check_live_hash",
    "m69_check_needles", "m69_check_converter_needles",
    "m69_check_dependency_pins", "m69_check_reference_spec", "m69_check_slice_spec",
    "m69_check_scope_flags", "m69_check_summary_expectations",
    "m69_check_no_network", "m69_check_no_probe_read", "m69_check_file_read_allowlist",
    "m69_check_startup_import_paths", "m69_check_transitive_source_pins",
    "m69_collect_source_snapshot",
    "m69_decode_slices", "m69_make_inputs", "m69_make_m64_inputs",
    "m69_independent_e4m3_table", "m69_independent_reference",
    "m69_independent_reference_rows", "m69_reference_aggregate_digest",
    "m69_count_differing_bytes",
    "m69_load_converter_module", "m69_build_module_map",
    "m69_install_snapshot_loader", "m69_remove_snapshot_loader",
    "_m69_preload_external_modules", "m69_run_slice_checks", "m69_run_cross_check",
    "m69_blob_facts", "m69_cross_blob_facts", "m69_read_text",
    "m69_strip_embedded_content",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)

_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _m69_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(m69_main())
