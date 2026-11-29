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
CONTRACT_REL = "tools/audit/MXFP8_DEQUANT_ALL.json"
SUMMARY_REL = "tools/audit/M64_MXFP8_DEQUANT_ALL_SUMMARY.json"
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
KINDS = ("w13", "w2")
BLOBS = ("weight", "scale")
SLICE_KEYS = tuple((layer, kind) for layer in LAYER_KEYS for kind in KINDS)

NOTE = (
    "fail-closed bit-exact MXFP8 expert w13/w2 dequant gate for 8 slices on "
    "all 4 MXFP8 layers 20..23; no full checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M64 embeds 8 bounded real HF MXFP8 expert weight slices fetched out of "
    "band: w13 rows 0:8:1 (8 rows x 2304 columns) and w2 rows 0:8:1 (8 rows "
    "x 1152 columns) for each MXFP8 layer 20..23. The offline checker calls "
    "the real converter _dequant_expert_chunk on each slice with amax=None "
    "and denominator=None and compares float32 bytes with an independent "
    "E4M3/UE8M0 reference, the frozen output digest and a pinned aggregate "
    "digest. M51 verified w13 dequant on layer 20 only and M52 verified w2 "
    "dequant on layer 20 only; M64 generalizes both to all 4 MXFP8 layers "
    "20..23 exactly as M63 generalized NVFP4 dequant to all core layers. "
    "Scope is dequant math only: no full checkpoint conversion, no tensor or "
    "logits parity, no engine run, no graph execution, no timing and no "
    "speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint "
    "and an independent ModelOpt reference; M51 verified w13 and M52 verified "
    "w2 on layer 20 only, M64 generalizes both to all 4 MXFP8 layers 20..23"
)
M51_M52_RELATIONSHIP = (
    "M51 verified w13 dequant and M52 verified w2 dequant on layer 20 only; "
    "M64 generalizes both to all 4 MXFP8 layers 20..23"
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
    "m64_real_slices.json", "m64_digests.json",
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
AGGREGATE_OUTPUT_SHA256 = "23bb28e0edd325b852131c0c9592ae3b5f40ddf28fd2c60f3ed1a844cb36baf9"
REFERENCE_TARGET = "target:" + AGGREGATE_OUTPUT_SHA256
CROSS_CHECK_TARGET = "target:" + M51_OUTPUT_SHA256 + ":" + M52_OUTPUT_SHA256
EXPECTED_SUMMARY_SHA256 = "009dbb642d1e664cfa0c3aa2544f097282794f3a6a9bcabc1961e7cf4756d0c7"

TOTAL_OUTPUT_VALUES = 110592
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
    ('20', 'w13', 'weight'): (18432, '65413940346f32905ea877020d4c76ee3c02665fd69a5aa4cca67676f3602cbf', 4683688032, 4683539616, 5363016864, 'model.llm.layers.20.mlp.experts.w13_weight', 'F8_E4M3', (128, 2304, 2304)),
    ('20', 'w13', 'scale'): (576, '337a846a2ad22f30dd03de75b491b2e99caeed3d8819d6af797fcd7dbc3b1dba', 15831361632, 15831213216, 15852446880, 'model.llm.layers.20.mlp.experts.w13_weight_scale', 'U8', (128, 2304, 72)),
    ('20', 'w2', 'weight'): (9216, '561ceb522547fce4f353fe37c37090138398db9c4ebbb8ee2fe54b19efc6c5d3', 5363165280, 5363016864, 5702755488, 'model.llm.layers.20.mlp.experts.w2_weight', 'F8_E4M3', (128, 2304, 1152)),
    ('20', 'w2', 'scale'): (288, 'a13a526447a37504effc53ee15f397354607663bec2bb9f6cf0d0655f21dcf38', 15852595296, 15852446880, 15863063712, 'model.llm.layers.20.mlp.experts.w2_weight_scale', 'U8', (128, 2304, 36)),
    ('21', 'w13', 'weight'): (18432, '3a58c39cfad1ce292e43e316bddbb50da34d48f30fe341112ae6575225cb74f5', 5702903904, 5702755488, 6382232736, 'model.llm.layers.21.mlp.experts.w13_weight', 'F8_E4M3', (128, 2304, 2304)),
    ('21', 'w13', 'scale'): (576, '74de1872d318abd644513334ec48948606e62332ccd7e4dfa434b57ea43cba45', 15863212128, 15863063712, 15884297376, 'model.llm.layers.21.mlp.experts.w13_weight_scale', 'U8', (128, 2304, 72)),
    ('21', 'w2', 'weight'): (9216, '0988f97c94179a92f48724e50d91f2a74cb57856d742f426e48c7df14c74d9b3', 6382381152, 6382232736, 6721971360, 'model.llm.layers.21.mlp.experts.w2_weight', 'F8_E4M3', (128, 2304, 1152)),
    ('21', 'w2', 'scale'): (288, '6b9769f6d07afec74b27a8a5c06537f3269df744537d4946e393fd9778896eb0', 15884445792, 15884297376, 15894914208, 'model.llm.layers.21.mlp.experts.w2_weight_scale', 'U8', (128, 2304, 36)),
    ('22', 'w13', 'weight'): (18432, '006d850a527ffcac909fa6d6e32daa50e4751e2a9566eca53121659342024f56', 6722119776, 6721971360, 7401448608, 'model.llm.layers.22.mlp.experts.w13_weight', 'F8_E4M3', (128, 2304, 2304)),
    ('22', 'w13', 'scale'): (576, '76e6c1db570239f7d75a2e118a392bb51a47f13bd97b9414cde43349e171514f', 15895062624, 15894914208, 15916147872, 'model.llm.layers.22.mlp.experts.w13_weight_scale', 'U8', (128, 2304, 72)),
    ('22', 'w2', 'weight'): (9216, 'bd61036a42a193d345718e8ba69243b766208bbf588c638261ab42a261b95793', 7401597024, 7401448608, 7741187232, 'model.llm.layers.22.mlp.experts.w2_weight', 'F8_E4M3', (128, 2304, 1152)),
    ('22', 'w2', 'scale'): (288, 'df7982db7e1fc3ed481ed906b74f1d27f7a4d2cba5008ee1af1ba4f0d95c6a9f', 15916296288, 15916147872, 15926764704, 'model.llm.layers.22.mlp.experts.w2_weight_scale', 'U8', (128, 2304, 36)),
    ('23', 'w13', 'weight'): (18432, 'cb82065a85c45a98209ddf6bea304143c7bf0b7a1c3b6dc40ce22a36f0d27ac9', 7741335648, 7741187232, 8420664480, 'model.llm.layers.23.mlp.experts.w13_weight', 'F8_E4M3', (128, 2304, 2304)),
    ('23', 'w13', 'scale'): (576, '47283e586ed867ecd57d5954b6251eefddfbb0156b5dfe804293fcb7fd6ded90', 15926913120, 15926764704, 15947998368, 'model.llm.layers.23.mlp.experts.w13_weight_scale', 'U8', (128, 2304, 72)),
    ('23', 'w2', 'weight'): (9216, '2025b2d3ea170e69ba3bbdb544dcb52284e4e88aa0aa7c13fbc053d660433f80', 8420812896, 8420664480, 8760403104, 'model.llm.layers.23.mlp.experts.w2_weight', 'F8_E4M3', (128, 2304, 1152)),
    ('23', 'w2', 'scale'): (288, 'af202555e118eda9134e8e510c5a1a45c905c001f7957bcd88fe2f9ac06d917d', 15948146784, 15947998368, 15958615200, 'model.llm.layers.23.mlp.experts.w2_weight_scale', 'U8', (128, 2304, 36)),
}

FROZEN_OUTPUTS = {
    ('20', 'w13'): ((8, 2304), '5196b3fdfc4852d6e218a8ab6f3fdb1809a001bf8533a6db1ec4091d1dbddcd4', 18432, True),
    ('20', 'w2'): ((8, 1152), 'a12c71758672be3d01834e8993fed715aa10887d979630d5d4f06ab65c18da32', 9216, True),
    ('21', 'w13'): ((8, 2304), '97078edd339094567b089cfc96ee1c29ce0371af477b1fea2d4cd00a53c7fc9b', 18432, True),
    ('21', 'w2'): ((8, 1152), '5c5c17ccf3b24459294eab104f461f6d92d156984429b6511fec622c5fb74571', 9216, True),
    ('22', 'w13'): ((8, 2304), '4a5dc36d6d6f333c87973312fd97b450ed74de4f8c69fd7a07758ae07d192f14', 18432, True),
    ('22', 'w2'): ((8, 1152), '0bad2f027740df3c282ed00da899cea365aa00f93d885d2fe4f77e10e7de2655', 9216, True),
    ('23', 'w13'): ((8, 2304), '97032675f90063c51bb6a23ca95efec6baab72e4d1e8b884f112ef0804847010', 18432, True),
    ('23', 'w2'): ((8, 1152), 'a307e6a8e4270cf58cdbf815f5461789ef076a6fcc145af9f0a109272757ba87', 9216, True),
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


def m64_blob_facts(tuple_value):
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
    "header_len": HEADER_LEN,
    "header_sha256": HEADER_SHA256,
    "json_key_count": JSON_KEY_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The 8 bounded MXFP8 expert slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded bytes; "
        "it makes no network calls and opens no cached checkpoint file. Slice "
        "byte ranges use absolute file offsets, which are data_base_offset "
        "plus the header data_offsets."
    ),
    "tensor_count": TENSOR_COUNT,
    "url": HF_URL,
}

EXPECTED_CONVERTER = {
    "amax": None,
    "denominator": None,
    "expert": 0,
    "function": CONVERTER_FUNCTION,
    "kinds": {
        "w13": {
            "amax": None,
            "denominator": None,
            "expert": 0,
            "fake_scale_shape": [1, 8, 72],
            "fake_weight_shape": [1, 8, 2304],
            "logical_rows": 8,
            "name": "w13_weight",
            "output_cols": 2304,
            "output_dtype": "float32",
            "output_shape": [8, 2304],
            "precision": "MXFP8",
            "rows": {"start": 0, "step": 1, "stop": 8},
            "scale_group": 32,
        },
        "w2": {
            "amax": None,
            "denominator": None,
            "expert": 0,
            "fake_scale_shape": [1, 8, 36],
            "fake_weight_shape": [1, 8, 1152],
            "logical_rows": 8,
            "name": "w2_weight",
            "output_cols": 1152,
            "output_dtype": "float32",
            "output_shape": [8, 1152],
            "precision": "MXFP8",
            "rows": {"start": 0, "step": 1, "stop": 8},
            "scale_group": 32,
        },
    },
    "needles": DEQUANT_NEEDLES,
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
}

EXPECTED_SLICE_SPEC = {
    "w13": {
        "expert": 0,
        "output_cols": 2304,
        "precision": "MXFP8",
        "rows": {"start": 0, "step": 1, "stop": 8},
        "scale_bytes": 576,
        "scale_group": 32,
        "weight_bytes": 18432,
    },
    "w2": {
        "expert": 0,
        "output_cols": 1152,
        "precision": "MXFP8",
        "rows": {"start": 0, "step": 1, "stop": 8},
        "scale_bytes": 288,
        "scale_group": 32,
        "weight_bytes": 9216,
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
    "aggregate_output_sha256": AGGREGATE_OUTPUT_SHA256,
    "aggregate_order": "layers 20,21,22,23 then kinds w13,w2",
    "block": 32,
    "e4m3_rule": E4M3_RULE,
    "finite_required": True,
    "kind": "independent numpy E4M3 decode, no converter table import",
    "scale_byte_255_rejected": True,
    "slice_count": 8,
    "ue8m0_rule": UE8M0_RULE,
}

EXPECTED_BLOB_KEYS = {
    "absolute_start", "base64", "data_offsets", "dtype", "sha256",
    "shape", "slice_bytes", "source",
}
EXPECTED_OUTPUT_KEYS = {"finite", "sha256", "shape", "values"}


def m64_cross_blob_facts(kind, blob):
    return m64_blob_facts(FROZEN_BLOBS[("20", kind, blob)])


EXPECTED_LAYERS = {
    layer: {
        kind: dict(
            {blob: m64_blob_facts(FROZEN_BLOBS[(layer, kind, blob)]) for blob in BLOBS},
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
    "layer": 20,
    "m51_w13": {
        "scale": FROZEN_BLOBS[("20", "w13", "scale")][1],
        "weight": FROZEN_BLOBS[("20", "w13", "weight")][1],
    },
    "m51_w13_output_sha256": M51_OUTPUT_SHA256,
    "m52_w2": {
        "scale": FROZEN_BLOBS[("20", "w2", "scale")][1],
        "weight": FROZEN_BLOBS[("20", "w2", "weight")][1],
    },
    "m52_w2_output_sha256": M52_OUTPUT_SHA256,
    "slices": {
        kind: {blob: m64_cross_blob_facts(kind, blob) for blob in BLOBS}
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
    "full_checkpoint": False,
    "full_checkpoint_parity_claimed": False,
    "item_b": "NO_GO_BLOCKED",
    "mxfp8_layers_20_through_23": True,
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
    "m51_m52_relationship": M51_M52_RELATIONSHIP,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slice_spec": EXPECTED_SLICE_SPEC,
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
    "frozen_on", "full_checkpoint", "gguf_writer_sha256", "info", "item_b",
    "lazy_sha256", "layer_count", "layers_checked", "no_engine_run",
    "no_graph_execution", "no_timing", "note", "real_weight_slice",
    "reference_output_sha256", "scope", "slice_check_counts", "slice_count",
    "speed_claim", "summary_path", "tensor_mapping_sha256", "verdict",
}

STATIC_CHECK_NAMES = [
    "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
    "layer_coverage", "slice_coverage", "frozen_header_provenance",
    "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
    "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
    "gguf_writer_live_sha256", "dependency_pins", "converter_needles",
    "reference_spec", "slice_spec", "embedded_slice_blobs", "slice_identity",
    "output_digest_pins", "cross_check_identity", "scope_flags",
    "summary_expectations", "no_network", "no_probe_read",
    "file_read_allowlist",
]
SLICE_CHECK_NAMES = ["slice_%s_%s" % (layer, kind) for layer, kind in SLICE_KEYS]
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


def m64_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def m64_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def m64_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = m64_json_bytes(payload)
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


def m64_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(
            path, m64_json_bytes(m64_fail_closed_summary(m64_display_summary_path(REPO_ROOT, path)))
        )
        return True
    except OSError:
        return False


def m64_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def m64_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def m64_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def m64_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def m64_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def m64_strip_embedded_content(facts):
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
                    key: ({k: v for k, v in value.items() if k != "base64"}
                          if key in BLOBS and isinstance(value, dict) else value)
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


def m64_build_summary(verdict, blocker, checks, counts, info, differing, finite,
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
        "reference_output_sha256": REFERENCE_TARGET,
        "base_sha256": None,
        "lazy_sha256": None,
        "constants_sha256": None,
        "tensor_mapping_sha256": None,
        "gguf_writer_sha256": None,
        "cross_check_output_sha256": CROSS_CHECK_TARGET,
        "layers_checked": "%d..%d" % (LAYER_START, LAYER_END - 1),
        "layer_count": len(LAYERS),
        "slice_count": len(SLICE_KEYS),
        "slice_check_counts": {
            "total": len(SLICE_CHECK_NAMES), "passed": 0, "failed": len(SLICE_CHECK_NAMES),
        },
        "differing_bytes": differing,
        "finite_values": finite,
    }


def m64_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = m64_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], 0, 0, summary_path,
    )
    summary["sentinel"] = True
    return summary


def m64_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def m64_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = m64_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def m64_check_layer_coverage(facts):
    if not isinstance(facts, dict):
        return False
    for key, want in (("layer_start", LAYER_START), ("layer_end", LAYER_END)):
        if not m64_is_int(facts.get(key)) or facts[key] != want:
            return False
    section = facts.get("layers")
    if not isinstance(section, dict) or set(section) != set(LAYER_KEYS):
        return False
    return all(set(section[layer] or {}) == set(KINDS) for layer in LAYER_KEYS)


def m64_check_slice_coverage(checks):
    return all(name in checks and isinstance(checks[name], bool) for name in SLICE_CHECK_NAMES)


def m64_check_embedded_slice_blobs(facts):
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
                    if len(raw) != detail["slice_bytes"] or m64_sha256_bytes(raw) != detail["sha256"]:
                        return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def m64_check_slice_identity(facts):
    try:
        section = facts["layers"]
        if set(section) != set(LAYER_KEYS):
            return False
        for layer, kind in SLICE_KEYS:
            entry = section[layer][kind]
            for blob in BLOBS:
                detail = entry[blob]
                want = m64_blob_facts(FROZEN_BLOBS[(layer, kind, blob)])
                if detail != dict(want, base64=detail["base64"]):
                    return False
                start, stop = detail["data_offsets"]
                if not m64_is_int(start) or not m64_is_int(stop) or not 0 <= start < stop:
                    return False
                if detail["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                    return False
                if detail["slice_bytes"] > stop - start:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def m64_check_output_pins(facts):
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
            if not output["finite"] or not m64_is_sha256(output["sha256"]):
                return False
            if output["values"] != want[2] or output["values"] <= 0:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def m64_check_cross_identity(facts):
    try:
        cross = facts["cross_check"]
        if set(cross) != set(EXPECTED_CROSS):
            return False
        for key in ("layer", "m51_w13_output_sha256", "m52_w2_output_sha256", "status"):
            if cross[key] != EXPECTED_CROSS[key]:
                return False
        for key, expected in (("m51_w13", "w13"), ("m52_w2", "w2")):
            if set(cross[key]) != set(BLOBS):
                return False
            for blob in BLOBS:
                if cross[key][blob] != FROZEN_BLOBS[("20", expected, blob)][1]:
                    return False
        slices = cross["slices"]
        if set(slices) != set(KINDS):
            return False
        for kind in KINDS:
            if set(slices[kind]) != set(BLOBS):
                return False
            for blob in BLOBS:
                detail = slices[kind][blob]
                want = m64_cross_blob_facts(kind, blob)
                if detail != dict(want, base64=detail["base64"]):
                    return False
                raw = base64.b64decode(detail["base64"].encode("ascii"), validate=True)
                if len(raw) != detail["slice_bytes"] or m64_sha256_bytes(raw) != detail["sha256"]:
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def m64_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and m64_parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def m64_parse_byte_range(value):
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


def m64_check_live_hash(path, expected):
    return path.is_file() and m64_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def m64_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def m64_check_needles(root, facts, needles, path):
    text = m64_read_text(root / path)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == DEQUANT_NEEDLES and all(needle in text for needle in needles)


def m64_check_converter_needles(root, facts):
    return m64_check_needles(root, facts, DEQUANT_NEEDLES, CONVERTER_REL)


def m64_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def m64_check_reference_spec(facts):
    return isinstance(facts, dict) and facts.get("reference") == EXPECTED_REFERENCE


def m64_check_slice_spec(facts):
    return isinstance(facts, dict) and facts.get("slice_spec") == EXPECTED_SLICE_SPEC


def m64_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def m64_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def m64_check_no_network():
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


def m64_check_no_probe_read():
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


def m64_check_file_read_allowlist():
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


def m64_check_summary_shape(summary):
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
        or not all(m64_is_int(value) for value in counts.values())
    ):
        return False
    slice_counts = summary["slice_check_counts"]
    if (
        not isinstance(slice_counts, dict)
        or set(slice_counts) != {"total", "passed", "failed"}
        or not all(m64_is_int(value) for value in slice_counts.values())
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
    for key in ("base_sha256", "lazy_sha256", "constants_sha256", "tensor_mapping_sha256",
                "gguf_writer_sha256", "converter_sha256"):
        if not m64_is_sha256(summary[key]):
            return False
    if summary["reference_output_sha256"] != REFERENCE_TARGET:
        return False
    if summary["cross_check_output_sha256"] != CROSS_CHECK_TARGET:
        return False
    for key in ("differing_bytes", "finite_values", "layer_count", "slice_count"):
        if not m64_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["layer_count"] != len(LAYERS) or summary["slice_count"] != len(SLICE_KEYS):
        return False
    if summary["layers_checked"] != "%d..%d" % (LAYER_START, LAYER_END - 1):
        return False
    return "sentinel" not in summary


def m64_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = m64_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != FROZEN_TRANSITIVE_FILES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def m64_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = m64_collect_source_snapshot(root, facts)
    return ok


def m64_decode_slices(facts):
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


class _M64SnapshotLoader:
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


class _M64SnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M64: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _M64SnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _m64_preload_external_modules(root=None):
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
            import transformers as _m64_tf
            getattr(_m64_tf, "AutoConfig", None)
        except Exception:
            pass
    finally:
        sys.path[:] = saved_path


def m64_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m64_conv_" + m64_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def m64_install_snapshot_loader(root, snapshot, converter_path):
    _m64_preload_external_modules(root)
    module_map, prefix = m64_build_module_map(root, snapshot, converter_path)
    finder = _M64SnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def m64_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def m64_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = m64_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M64: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M64: converter source is not in the pinned snapshot")
    key = (str(path), m64_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = m64_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _M64SnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        m64_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def m64_make_inputs(blobs, facts, kind):
    """Build eager fake tensors from the validated slice spec (MXFP8: no amax or denominator)."""
    spec = facts["converter"]["kinds"][kind]
    rows = spec["rows"]
    start, stop, step = rows["start"], rows["stop"], rows["step"]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    scale_cols = out_cols // spec["scale_group"]
    weight = torch.frombuffer(bytearray(blobs["weight"]), dtype=torch.uint8).clone().reshape(
        tuple(spec["fake_weight_shape"])
    ).view(torch.float8_e4m3fn)
    scale = torch.frombuffer(bytearray(blobs["scale"]), dtype=torch.uint8).clone().reshape(
        tuple(spec["fake_scale_shape"])
    )
    call_rows = slice(start, stop, step)
    return weight, scale, spec["name"], spec["expert"], call_rows


def m64_independent_e4m3_table():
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


def m64_independent_reference(blobs, facts, kind):
    """Independent E4M3/UE8M0 decode of one bounded MXFP8 expert slice."""
    spec = facts["converter"]["kinds"][kind]
    logical_rows, out_cols = spec["logical_rows"], spec["output_cols"]
    scale_cols = out_cols // spec["scale_group"]
    packed = np.frombuffer(blobs["weight"], dtype=np.uint8).reshape(logical_rows, out_cols)
    stored = np.frombuffer(blobs["scale"], dtype=np.uint8).reshape(logical_rows, scale_cols)
    if np.any(stored == 255):
        raise ValueError("independent reference: UE8M0 byte 255 is NaN")
    table = m64_independent_e4m3_table()
    values = table[packed]
    if np.isnan(values).any():
        raise ValueError("independent reference: NaN E4M3 weight")
    block_scale = np.ldexp(
        np.ones(stored.shape, dtype=np.float32), stored.astype(np.int32) - 127
    )
    with np.errstate(over="ignore", invalid="ignore"):
        values.reshape(logical_rows, -1, spec["scale_group"])[:] *= block_scale[:, :, None]
    return values


def m64_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


def m64_run_slice_checks(facts, module, blobs, info):
    """Call the live converter and independent reference on all 8 MXFP8 slices."""
    result = {name: False for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES}
    differing = 0
    finite = 0
    exact_ok = True
    finite_ok = True
    aggregate_conv = _TRUSTED_SHA256()
    aggregate_ref = _TRUSTED_SHA256()
    try:
        for layer, kind in SLICE_KEYS:
            raw = blobs[(layer, kind)]
            output = facts["layers"][layer][kind]["output"]
            weight, scale, name, expert, rows = m64_make_inputs(raw, facts, kind)
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, None, None, name, expert, rows,
            )
            reference = m64_independent_reference(raw, facts, kind)
            converted_bytes = converted.tobytes()
            reference_bytes = reference.tobytes()
            diff = m64_count_differing_bytes(converted_bytes, reference_bytes)
            differing += diff if m64_is_int(diff) and diff >= 0 else 10 ** 9
            n_finite = int(np.count_nonzero(np.isfinite(converted)))
            finite += n_finite
            slice_ok = bool(
                converted.dtype == np.float32
                and list(converted.shape) == output["shape"]
                and converted.size == output["values"]
                and m64_sha256_bytes(converted_bytes) == output["sha256"]
                and m64_sha256_bytes(reference_bytes) == output["sha256"]
                and converted_bytes == reference_bytes
                and diff == 0
                and n_finite == output["values"]
                and bool(np.isfinite(reference).all())
                and not np.any(raw["scale"] == 255)
            )
            result["slice_%s_%s" % (layer, kind)] = slice_ok
            exact_ok = exact_ok and converted_bytes == reference_bytes and diff == 0
            finite_ok = finite_ok and n_finite == output["values"] and bool(np.isfinite(reference).all())
            aggregate_conv.update(converted_bytes)
            aggregate_ref.update(reference_bytes)
        conv_digest = aggregate_conv.hexdigest()
        ref_digest = aggregate_ref.hexdigest()
        result["aggregate_output_digest"] = bool(
            conv_digest == AGGREGATE_OUTPUT_SHA256 and ref_digest == AGGREGATE_OUTPUT_SHA256
        )
        result["aggregate_bit_exact"] = bool(exact_ok and differing == 0)
        result["finite_values"] = bool(finite_ok and finite == TOTAL_OUTPUT_VALUES)
        matched = sum(1 for name in SLICE_CHECK_NAMES if result[name] is True)
        if matched == len(SLICE_KEYS) and result["aggregate_bit_exact"]:
            info.append(
                "live dequant: %d layers x %d kinds = %d MXFP8 slices; converter and independent "
                "E4M3/UE8M0 reference agree byte-for-byte on every slice"
                % (len(LAYERS), len(KINDS), len(SLICE_KEYS))
            )
        else:
            info.append(
                "live dequant FAILED: only %d/%d MXFP8 slices passed; no claim that converter "
                "and reference agree byte-for-byte on every slice (NO_GO)"
                % (matched, len(SLICE_KEYS))
            )
        if matched == len(SLICE_KEYS) and result["aggregate_output_digest"]:
            info.append(
                "digests: %d/%d per-slice converter and reference F32 outputs match the frozen "
                "digests; ordered aggregate output digest %s"
                % (len(SLICE_KEYS), len(SLICE_KEYS), conv_digest)
            )
        else:
            info.append(
                "digests FAILED: only %d/%d per-slice outputs matched the frozen digests; "
                "ordered aggregate output digest %s does not establish a match (NO_GO; target %s)"
                % (matched, len(SLICE_KEYS), conv_digest, AGGREGATE_OUTPUT_SHA256)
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
    return result, differing, finite


def m64_run_cross_check(facts, module, info):
    """Reproduce the frozen M51 w13 and M52 w2 layer-20 output digests."""
    try:
        raw_blobs = m64_decode_slices(facts)
        for kind, expected in (("w13", M51_OUTPUT_SHA256), ("w2", M52_OUTPUT_SHA256)):
            raw = raw_blobs[("cross", kind)]
            weight, scale, name, expert, rows = m64_make_inputs(raw, facts, kind)
            converted = module._dequant_expert_chunk(
                lambda: weight, lambda: scale, None, None, name, expert, rows,
            )
            reference = m64_independent_reference(raw, facts, kind)
            output = facts["layers"]["20"][kind]["output"]
            if m64_sha256_bytes(converted.tobytes()) != expected:
                return False
            if m64_sha256_bytes(reference.tobytes()) != expected:
                return False
            if converted.tobytes() != reference.tobytes():
                return False
            if output["sha256"] != expected or not bool(np.isfinite(converted).all()):
                return False
        info.append(
            "cross_check: layer-20 converter outputs reproduce the frozen M51 w13 digest %s "
            "and M52 w2 digest %s byte-for-byte"
            % (M51_OUTPUT_SHA256, M52_OUTPUT_SHA256)
        )
        return True
    except Exception as exc:
        info.append("cross_check_exception: %s: %s" % (type(exc).__name__, exc))
        return False


def m64_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = m64_verdict_counts
    trusted_build_summary = m64_build_summary
    trusted_json_bytes = m64_json_bytes
    trusted_write_json = m64_write_json
    trusted_sha256_bytes = m64_sha256_bytes
    trusted_check_summary_shape = m64_check_summary_shape
    trusted_fail_closed_summary = m64_fail_closed_summary
    trusted_neutralize_summary = m64_neutralize_summary
    trusted_display_path = m64_display_summary_path
    trusted_load_module = m64_load_converter_module
    trusted_run_slices = m64_run_slice_checks
    trusted_run_cross = m64_run_cross_check
    trusted_restore = _m64_restore_trusted_state
    trusted_check_transitive = m64_check_transitive_source_pins
    trusted_collect_snapshot = m64_collect_source_snapshot
    trusted_slice_coverage = m64_check_slice_coverage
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
    uncommitted_bootstrap = bool(bootstrap and not m64_is_canonical(summary_path, root))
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
        info.append(BOOTSTRAP_INFO)
        if uncommitted_bootstrap:
            info.append(
                "BOOTSTRAP PASS (uncommitted): the summary at %s is a first-time "
                "generation result, not the committed canonical gate result; "
                "exit 0 is generation-only and no committed digest was verified"
                % shown_path
            )
        checker_sha = trusted_sha256(trusted_read_bytes(Path(__file__))).hexdigest()
        checks["frozen_contract"] = m64_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            m64_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["layer_coverage"] = m64_check_layer_coverage(facts)
        checks["slice_coverage"] = trusted_slice_coverage(checks)
        checks["frozen_header_provenance"] = m64_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = m64_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = m64_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = m64_check_live_hash(
            root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256
        )
        checks["constants_live_sha256"] = m64_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = m64_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["gguf_writer_live_sha256"] = m64_check_live_hash(root / GGUF_WRITER_REL, GGUF_WRITER_SHA256)
        checks["dependency_pins"] = m64_check_dependency_pins(facts)
        checks["converter_needles"] = m64_check_converter_needles(root, facts)
        checks["reference_spec"] = m64_check_reference_spec(facts)
        checks["slice_spec"] = m64_check_slice_spec(facts)
        checks["embedded_slice_blobs"] = m64_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = m64_check_slice_identity(facts)
        checks["output_digest_pins"] = m64_check_output_pins(facts)
        checks["cross_check_identity"] = m64_check_cross_identity(facts)
        checks["scope_flags"] = m64_check_scope_flags(facts)
        checks["summary_expectations"] = m64_check_summary_expectations(facts)
        checks["no_network"] = m64_check_no_network()
        checks["no_probe_read"] = m64_check_no_probe_read()
        checks["file_read_allowlist"] = m64_check_file_read_allowlist()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        if integrity_ok:
            ok, source_snapshot = trusted_collect_snapshot(root, facts)
            checks["transitive_source_pins"] = ok
            if ok:
                module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
                blobs = m64_decode_slices(facts)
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
            "evidence: real HF MXFP8 expert slices from %s, header len %d, data base %d, "
            "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: %d layers x %d kinds (w13 rows 0:8:1 -> 8x2304, w2 rows "
            "0:8:1 -> 8x1152), %d bounded MXFP8 slices embedded as base64"
            % (len(LAYERS), len(KINDS), len(SLICE_KEYS))
        )
        pin_names = (
            "converter_live_sha256", "base_live_sha256", "tensor_mapping_live_sha256",
            "constants_live_sha256", "lazy_live_sha256", "gguf_writer_live_sha256",
        )
        if all(checks[name] for name in pin_names) and checks["dependency_pins"]:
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
            info.append(
                "pin closure FAILED: one or more live source pins or pinned dependencies "
                "do not match; NO_GO, no pin verification claimed"
            )
        if checks["transitive_source_pins"]:
            info.append(
                "transitive source pins: %d Python files under conversion/ and gguf-py/gguf/ "
                "are frozen and verified before any import; no bytecode cache is read or written"
                % len(FROZEN_TRANSITIVE_FILES)
            )
        else:
            info.append(
                "transitive source pins FAILED: the pinned Python source set was not verified; "
                "NO_GO, no frozen-and-verified claim is made"
            )
        info.append(M51_M52_RELATIONSHIP)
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
    checks["summary_shape"] = trusted_check_summary_shape(summary)
    if m64_is_canonical(summary_path, root) and not bootstrap:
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


def m64_print_summary(summary):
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


def m64_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def m64_main(argv=None):
    trusted_run = m64_run_check
    trusted_print = m64_print_summary
    args = m64_parse_args(argv)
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
    "m64_verdict_counts", "m64_build_summary", "m64_json_bytes", "m64_sha256_bytes",
    "m64_check_summary_shape", "m64_write_json", "m64_fail_closed_summary",
    "m64_neutralize_summary", "m64_display_summary_path", "m64_load_json",
    "m64_is_sha256", "m64_is_int", "m64_check_frozen_contract",
    "m64_check_layer_coverage", "m64_check_slice_coverage",
    "m64_check_embedded_slice_blobs", "m64_check_slice_identity",
    "m64_check_output_pins", "m64_check_cross_identity",
    "m64_check_header_provenance", "m64_parse_byte_range", "m64_check_live_hash",
    "m64_check_needles", "m64_check_converter_needles",
    "m64_check_dependency_pins", "m64_check_reference_spec", "m64_check_slice_spec",
    "m64_check_scope_flags", "m64_check_summary_expectations",
    "m64_check_no_network", "m64_check_no_probe_read", "m64_check_file_read_allowlist",
    "m64_check_transitive_source_pins", "m64_collect_source_snapshot",
    "m64_decode_slices", "m64_make_inputs", "m64_independent_e4m3_table",
    "m64_independent_reference", "m64_count_differing_bytes",
    "m64_load_converter_module", "m64_build_module_map",
    "m64_install_snapshot_loader", "m64_remove_snapshot_loader",
    "_m64_preload_external_modules", "m64_run_slice_checks", "m64_run_cross_check",
    "m64_blob_facts", "m64_cross_blob_facts", "m64_read_text",
    "m64_strip_embedded_content",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _m64_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(m64_main())
