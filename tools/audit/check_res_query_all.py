#!/usr/bin/env python3
"""Offline, fail-closed, bit-exact export gate for all 48 residual-query banks."""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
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
CONTRACT_REL = "tools/audit/RES_QUERY_ALL.json"
SUMMARY_REL = "tools/audit/M65_RES_QUERY_ALL_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"
GGUF_WRITER_REL = "gguf-py/gguf/gguf_writer.py"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
SLICE_BYTES = 1024
VALUES_PER_SLICE = 256
F32_SIZE = 4
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
ATTN_COUNT = 23
MLP_COUNT = 24
SLICE_KEYS = tuple("attn_%02d" % i for i in range(ATTN_COUNT)) + tuple(
    "mlp_%02d" % i for i in range(MLP_COUNT)
) + ("outq",)
CROSS_CHECK_NAMES = tuple("cross_check_" + name for name in ("attn22", "attn6", "mlp6", "outq"))
TOTAL_FINITE_VALUES = len(SLICE_KEYS) * VALUES_PER_SLICE

NOTE = (
    "fail-closed bit-exact converter export gate for all 48 real F32 residual-query "
    "banks that carry cross-layer pass state into the three-pass looped graph; no "
    "full checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M65 embeds 48 bounded real HF F32 slices fetched out of band: 23 "
    "attn_res.attn_queries banks, 24 attn_res.mlp_queries banks and the single "
    "attn_res.output_query bank. For every slice the offline checker calls the "
    "real Inkling2LoopModel.filter_tensors, TensorNameMap.get_name, "
    "tensor_force_quant and modify_tensors on a full tensor of the declared HF "
    "shape whose leading 1024 bytes are the real slice and whose tail is "
    "deterministic nonzero filler. It verifies the emitted name, shape, dtype, "
    "and byte-for-byte pass-through of the leading slice. Independent torch "
    "frombuffer and pure-python struct round-trips must also reproduce the "
    "1024 real bytes with zero differing bytes and 256 finite values. M57 "
    "checked only 4 leading slices; M65 generalizes this to all 48 banks. "
    "Scope is bounded converter naming, force-quant and leading-slice byte "
    "pass-through only: no full checkpoint conversion, no tensor or logits "
    "parity, no engine run, no graph execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint "
    "and an independent ModelOpt reference; M57 checked only 4 leading slices, "
    "M65 checks all 48 real F32 residual-query banks"
)
M57_RELATIONSHIP = (
    "M57 verified 4 leading slices; M65 verifies all 48 real F32 residual-query "
    "banks and reproduces the four frozen M57 digests"
)
NO_GO_RELATIONSHIP = (
    "M57/M65 relationship NOT verified on this run (NO_GO): no claim that all 48 "
    "banks pass converter export or that the four frozen M57 digests were reproduced"
)
NO_GO_DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED; this run did not verify the "
    "48 real F32 residual-query banks"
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
    "m65_real_slices.json", "m65_digests.json",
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

ATTN22_RAW_SHA256 = "bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff"
ATTN6_RAW_SHA256 = "a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37"
MLP6_RAW_SHA256 = "98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4"
OUTQ_RAW_SHA256 = "9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411"
M57_CROSS = {
    "attn22": ("attn_22", ATTN22_RAW_SHA256),
    "attn6": ("attn_06", ATTN6_RAW_SHA256),
    "mlp6": ("mlp_06", MLP6_RAW_SHA256),
    "outq": ("outq", OUTQ_RAW_SHA256),
}
CROSS_CHECK_TARGET = "target:" + ":".join(
    (ATTN22_RAW_SHA256, ATTN6_RAW_SHA256, MLP6_RAW_SHA256, OUTQ_RAW_SHA256)
)

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
GGUF_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
EXPECTED_SUMMARY_SHA256 = "7d54298170b5e094533faccae920a6a67ea7b397aea6707acd12fdab8912ecdf"

CONVERTER_NEEDLES = [
    '        name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        name = re.sub(r"attn_res\\.attn_queries\\.(\\d+)", lambda m: f"layers.{int(m[1]) + 1}.attention_input.query", name)',
    '        if new_name.endswith(("_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight")):',
    "            return gguf.GGMLQuantizationType.F32",
]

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
        "The 48 bounded residual-query slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded bytes; it "
        "makes no network calls and opens no cached checkpoint file. Slice byte "
        "ranges use absolute file offsets, which are data_base_offset plus the "
        "header data_offsets."
    ),
    "tensor_count": TENSOR_COUNT,
    "url": HF_URL,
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
    "gguf_writer": {"path": GGUF_WRITER_REL, "sha256": GGUF_WRITER_SHA256},
}

F32_RULE = (
    "each embedded slice is little-endian IEEE754 F32; torch interpretation, "
    "struct '<256f' unpack/pack, and the emitted leading bytes must all "
    "reproduce the raw 1024 bytes unchanged"
)

EXPECTED_REFERENCE = {
    "finite_required": True,
    "kind": (
        "independent torch frombuffer F32 interpretation and pure-python struct "
        "'<256f' unpack/pack round-trip, no checkpoint read"
    ),
    "output_bytes": SLICE_BYTES,
    "output_values": VALUES_PER_SLICE,
    "rule": F32_RULE,
    "slice_count": len(SLICE_KEYS),
    "struct_format": "<256f",
    "torch_rule": "torch.frombuffer(bytearray(raw), dtype=torch.float32).numpy().tobytes()",
}

EXPECTED_CROSS = {
    name: {"sha256": digest, "slice": slice_key, "status": "REPRODUCED"}
    for name, (slice_key, digest) in M57_CROSS.items()
}

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": len(FROZEN_TRANSITIVE_FILES),
    "files": FROZEN_TRANSITIVE_FILES,
    "roots": list(TRANSITIVE_SOURCE_ROOTS),
}

EXPECTED_SCOPE_FLAGS = {
    "all_48_res_query_banks": True,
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
    "m57_relationship": M57_RELATIONSHIP,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slices": {'attn_00': {'absolute_start': 148416, 'data_offsets': [0, 9216], 'dtype': 'F32', 'filtered_tensor': 'model.layers.1.attention_input.query', 'mapped_name': 'blk.1.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '76047f6b67fea9a5e654f84bf2a1301f60702666d2a4c04f9f20b6acce96000a', 'source_tensor': 'model.llm.attn_res.attn_queries.0'}, 'attn_01': {'absolute_start': 157632, 'data_offsets': [9216, 18432], 'dtype': 'F32', 'filtered_tensor': 'model.layers.2.attention_input.query', 'mapped_name': 'blk.2.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'c54a9e8f97447fce7192c892dea3d1bd8aaeb581dbdbc2eeaa417dfc3cd9e1c7', 'source_tensor': 'model.llm.attn_res.attn_queries.1'}, 'attn_02': {'absolute_start': 295872, 'data_offsets': [147456, 156672], 'dtype': 'F32', 'filtered_tensor': 'model.layers.3.attention_input.query', 'mapped_name': 'blk.3.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'de8afbd8fb56f5fa938a247553a82f832a9075bdba2573dfcda0c8dff0a6036a', 'source_tensor': 'model.llm.attn_res.attn_queries.2'}, 'attn_03': {'absolute_start': 351168, 'data_offsets': [202752, 211968], 'dtype': 'F32', 'filtered_tensor': 'model.layers.4.attention_input.query', 'mapped_name': 'blk.4.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5670d44c8a875891b06c0720ce6490735375d1850b0ff29a33a2ba8eb2c54335', 'source_tensor': 'model.llm.attn_res.attn_queries.3'}, 'attn_04': {'absolute_start': 360384, 'data_offsets': [211968, 239616], 'dtype': 'F32', 'filtered_tensor': 'model.layers.5.attention_input.query', 'mapped_name': 'blk.5.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '57fc629aa06bfa0bac16bf534260fb29e82b79a1b81b3fceecbc27a6544ab6f1', 'source_tensor': 'model.llm.attn_res.attn_queries.4'}, 'attn_05': {'absolute_start': 388032, 'data_offsets': [239616, 248832], 'dtype': 'F32', 'filtered_tensor': 'model.layers.6.attention_input.query', 'mapped_name': 'blk.6.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'f18f90e8a921c479ba6d27643a7567861fb8681ab5da5ca67e86199cc8093432', 'source_tensor': 'model.llm.attn_res.attn_queries.5'}, 'attn_06': {'absolute_start': 397248, 'data_offsets': [248832, 258048], 'dtype': 'F32', 'filtered_tensor': 'model.layers.7.attention_input.query', 'mapped_name': 'blk.7.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37', 'source_tensor': 'model.llm.attn_res.attn_queries.6'}, 'attn_07': {'absolute_start': 406464, 'data_offsets': [258048, 267264], 'dtype': 'F32', 'filtered_tensor': 'model.layers.8.attention_input.query', 'mapped_name': 'blk.8.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a7f20397329e64ed45297eed20a7fb71a9676de158f6a9897bcadfd16c35963d', 'source_tensor': 'model.llm.attn_res.attn_queries.7'}, 'attn_08': {'absolute_start': 415680, 'data_offsets': [267264, 276480], 'dtype': 'F32', 'filtered_tensor': 'model.layers.9.attention_input.query', 'mapped_name': 'blk.9.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7b61b11513fb1970ec09815afed7cd303c5defeef293a60a99c980b94bb5a163', 'source_tensor': 'model.llm.attn_res.attn_queries.8'}, 'attn_09': {'absolute_start': 424896, 'data_offsets': [276480, 285696], 'dtype': 'F32', 'filtered_tensor': 'model.layers.10.attention_input.query', 'mapped_name': 'blk.10.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '2f60f55f6fada6e945cc088c6795e48baea9628998a4e47fa31424e2ddec441f', 'source_tensor': 'model.llm.attn_res.attn_queries.9'}, 'attn_10': {'absolute_start': 166848, 'data_offsets': [18432, 46080], 'dtype': 'F32', 'filtered_tensor': 'model.layers.11.attention_input.query', 'mapped_name': 'blk.11.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '6471fcbd4cc8a4400446259a2471c633df8644147d93b1323e708c01a2b3bd70', 'source_tensor': 'model.llm.attn_res.attn_queries.10'}, 'attn_11': {'absolute_start': 194496, 'data_offsets': [46080, 55296], 'dtype': 'F32', 'filtered_tensor': 'model.layers.12.attention_input.query', 'mapped_name': 'blk.12.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a399b66607a1a62fd5113be85c782bfbbfa27e2a586b495af2f5e3b9c9341953', 'source_tensor': 'model.llm.attn_res.attn_queries.11'}, 'attn_12': {'absolute_start': 203712, 'data_offsets': [55296, 64512], 'dtype': 'F32', 'filtered_tensor': 'model.layers.13.attention_input.query', 'mapped_name': 'blk.13.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'cc8d2e4cd1b03ce8760c5de7ee095f18e1343f1eca8022e2e37aa3f5ad5bfe74', 'source_tensor': 'model.llm.attn_res.attn_queries.12'}, 'attn_13': {'absolute_start': 212928, 'data_offsets': [64512, 73728], 'dtype': 'F32', 'filtered_tensor': 'model.layers.14.attention_input.query', 'mapped_name': 'blk.14.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7548c4cfae89e2524cf9ed535976b91aefd7409f9d283c094c67fd19942feecd', 'source_tensor': 'model.llm.attn_res.attn_queries.13'}, 'attn_14': {'absolute_start': 222144, 'data_offsets': [73728, 82944], 'dtype': 'F32', 'filtered_tensor': 'model.layers.15.attention_input.query', 'mapped_name': 'blk.15.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5eb9bf90dab2ce6760bfd133d387eb4e22bf91be06347e2b944e89e51503ed55', 'source_tensor': 'model.llm.attn_res.attn_queries.14'}, 'attn_15': {'absolute_start': 231360, 'data_offsets': [82944, 92160], 'dtype': 'F32', 'filtered_tensor': 'model.layers.16.attention_input.query', 'mapped_name': 'blk.16.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7eae3148f99efaf202db64fb5a7294fa0dbb284ddb345279def4abaee653a823', 'source_tensor': 'model.llm.attn_res.attn_queries.15'}, 'attn_16': {'absolute_start': 240576, 'data_offsets': [92160, 119808], 'dtype': 'F32', 'filtered_tensor': 'model.layers.17.attention_input.query', 'mapped_name': 'blk.17.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '74af53f72ebf03f6bb8820cf605141c8413c5853553d8f083b7e6caa3eaffb94', 'source_tensor': 'model.llm.attn_res.attn_queries.16'}, 'attn_17': {'absolute_start': 268224, 'data_offsets': [119808, 129024], 'dtype': 'F32', 'filtered_tensor': 'model.layers.18.attention_input.query', 'mapped_name': 'blk.18.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '06aba318a207f685b273a01df8c945d7d202a9cc6ad9686250916a5a6344bba6', 'source_tensor': 'model.llm.attn_res.attn_queries.17'}, 'attn_18': {'absolute_start': 277440, 'data_offsets': [129024, 138240], 'dtype': 'F32', 'filtered_tensor': 'model.layers.19.attention_input.query', 'mapped_name': 'blk.19.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '61f7024df3e42de9a72017de1925121849bbdf8b1d3f9d0bac58996948cb0db8', 'source_tensor': 'model.llm.attn_res.attn_queries.18'}, 'attn_19': {'absolute_start': 286656, 'data_offsets': [138240, 147456], 'dtype': 'F32', 'filtered_tensor': 'model.layers.20.attention_input.query', 'mapped_name': 'blk.20.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7622c3312e59c4b39c1d48b7f38bfb730df46b384aac7a6b8ed869bf305365be', 'source_tensor': 'model.llm.attn_res.attn_queries.19'}, 'attn_20': {'absolute_start': 305088, 'data_offsets': [156672, 165888], 'dtype': 'F32', 'filtered_tensor': 'model.layers.21.attention_input.query', 'mapped_name': 'blk.21.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '115341db372050eb398875096f398c6f08cc5b83a92138c8e9cee1cd1503ea61', 'source_tensor': 'model.llm.attn_res.attn_queries.20'}, 'attn_21': {'absolute_start': 314304, 'data_offsets': [165888, 175104], 'dtype': 'F32', 'filtered_tensor': 'model.layers.22.attention_input.query', 'mapped_name': 'blk.22.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '71677b80ed67457c2de33c65d86596f40b6c2cf540a7a768b515163c5d5f93aa', 'source_tensor': 'model.llm.attn_res.attn_queries.21'}, 'attn_22': {'absolute_start': 323520, 'data_offsets': [175104, 202752], 'dtype': 'F32', 'filtered_tensor': 'model.layers.23.attention_input.query', 'mapped_name': 'blk.23.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': 'bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff', 'source_tensor': 'model.llm.attn_res.attn_queries.22'}, 'mlp_00': {'absolute_start': 434112, 'data_offsets': [285696, 294912], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.0', 'mapped_name': 'blk.0.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a13b0b9fad505fb9fe55d4ee72b2bdb0220f37c083ade5da9093241560fbeacd', 'source_tensor': 'model.llm.attn_res.mlp_queries.0'}, 'mlp_01': {'absolute_start': 443328, 'data_offsets': [294912, 304128], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.1', 'mapped_name': 'blk.1.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '9c1354319646ae526d76fb4e42b0a76c56eeff01e89bb71f297929e827899e64', 'source_tensor': 'model.llm.attn_res.mlp_queries.1'}, 'mlp_02': {'absolute_start': 544704, 'data_offsets': [396288, 405504], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.2', 'mapped_name': 'blk.2.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '6ee9163b2d6fa6d869364dbe0fae25c0caa4d5c8f18f459cb251d97fd9f9a99b', 'source_tensor': 'model.llm.attn_res.mlp_queries.2'}, 'mlp_03': {'absolute_start': 590784, 'data_offsets': [442368, 451584], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.3', 'mapped_name': 'blk.3.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fe541965995b594e61bd32542c5b5b2dbc0d04d27d6484438ec79c6cc733c506', 'source_tensor': 'model.llm.attn_res.mlp_queries.3'}, 'mlp_04': {'absolute_start': 600000, 'data_offsets': [451584, 460800], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.4', 'mapped_name': 'blk.4.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5e49a4ef0beb827c56c220bb981358011704b4d11839bc7625c263a11eb4ae97', 'source_tensor': 'model.llm.attn_res.mlp_queries.4'}, 'mlp_05': {'absolute_start': 609216, 'data_offsets': [460800, 470016], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.5', 'mapped_name': 'blk.5.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5033322d76d8c8115cd323f20d9321db15ee79dec6bc5d21c1dedb19d3e9f4b9', 'source_tensor': 'model.llm.attn_res.mlp_queries.5'}, 'mlp_06': {'absolute_start': 618432, 'data_offsets': [470016, 479232], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.6', 'mapped_name': 'blk.6.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4', 'source_tensor': 'model.llm.attn_res.mlp_queries.6'}, 'mlp_07': {'absolute_start': 627648, 'data_offsets': [479232, 488448], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.7', 'mapped_name': 'blk.7.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fd5d0ffaf1bf7d142c6973333d96af076b05db36528e2619648c8b30edcd60b7', 'source_tensor': 'model.llm.attn_res.mlp_queries.7'}, 'mlp_08': {'absolute_start': 636864, 'data_offsets': [488448, 497664], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.8', 'mapped_name': 'blk.8.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '6a0ca83b24033d3d40abb728aaabaab53ee54dd3240f58b45520b3250edeb529', 'source_tensor': 'model.llm.attn_res.mlp_queries.8'}, 'mlp_09': {'absolute_start': 646080, 'data_offsets': [497664, 506880], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.9', 'mapped_name': 'blk.9.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '03f66e17750944bcb9d34a2579d12ccf93c1d15b9afc057221d814496716baf4', 'source_tensor': 'model.llm.attn_res.mlp_queries.9'}, 'mlp_10': {'absolute_start': 452544, 'data_offsets': [304128, 313344], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.10', 'mapped_name': 'blk.10.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '11e7710ecc94932f0e69b80fd023abd9a6bbd4219084b0519bd1cdcb65367b84', 'source_tensor': 'model.llm.attn_res.mlp_queries.10'}, 'mlp_11': {'absolute_start': 461760, 'data_offsets': [313344, 322560], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.11', 'mapped_name': 'blk.11.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '74bf25bc0622e0df9d2cf1402e1a8ef73afeb9b5c03d462f021736674ff4582a', 'source_tensor': 'model.llm.attn_res.mlp_queries.11'}, 'mlp_12': {'absolute_start': 470976, 'data_offsets': [322560, 331776], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.12', 'mapped_name': 'blk.12.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '48d6cdb7f0b75817711c7b6740747a3b0b39d4ad2ec10ec3c793436d93c31cf9', 'source_tensor': 'model.llm.attn_res.mlp_queries.12'}, 'mlp_13': {'absolute_start': 480192, 'data_offsets': [331776, 340992], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.13', 'mapped_name': 'blk.13.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '4f129c323f5dd6003cd200c3632a4cc8c48e069a228e0e222e3c704396431663', 'source_tensor': 'model.llm.attn_res.mlp_queries.13'}, 'mlp_14': {'absolute_start': 489408, 'data_offsets': [340992, 350208], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.14', 'mapped_name': 'blk.14.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'bc5e7abe974529af018b9df3591d38c35cfc0e122176f7a38d0c38b0f067b384', 'source_tensor': 'model.llm.attn_res.mlp_queries.14'}, 'mlp_15': {'absolute_start': 498624, 'data_offsets': [350208, 359424], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.15', 'mapped_name': 'blk.15.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fee8a662b42287c8fca6600c2817e6dd42b25a28a09a7ebe00e8a283c930c7b8', 'source_tensor': 'model.llm.attn_res.mlp_queries.15'}, 'mlp_16': {'absolute_start': 507840, 'data_offsets': [359424, 368640], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.16', 'mapped_name': 'blk.16.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '918429d43506d024272bbf08fd5c6583095fd9d8ed05ac95654ea86a1afc60bf', 'source_tensor': 'model.llm.attn_res.mlp_queries.16'}, 'mlp_17': {'absolute_start': 517056, 'data_offsets': [368640, 377856], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.17', 'mapped_name': 'blk.17.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '8d88111e19e1561134d322de7211929615dec3533777c4b5a93838c761e634a6', 'source_tensor': 'model.llm.attn_res.mlp_queries.17'}, 'mlp_18': {'absolute_start': 526272, 'data_offsets': [377856, 387072], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.18', 'mapped_name': 'blk.18.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7356f6bbaab3d94fb06fb9eec8d258e5b1777d75290d73cebc975105c53398f9', 'source_tensor': 'model.llm.attn_res.mlp_queries.18'}, 'mlp_19': {'absolute_start': 535488, 'data_offsets': [387072, 396288], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.19', 'mapped_name': 'blk.19.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a67e38d63759d7e4168ad52fdb083a9559c5f37cbca8838c71971ad2b41ff272', 'source_tensor': 'model.llm.attn_res.mlp_queries.19'}, 'mlp_20': {'absolute_start': 553920, 'data_offsets': [405504, 414720], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.20', 'mapped_name': 'blk.20.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '332d6afb7de86c540fec9a882d8dd4924d3650f6004a8b013d011d6af7523867', 'source_tensor': 'model.llm.attn_res.mlp_queries.20'}, 'mlp_21': {'absolute_start': 563136, 'data_offsets': [414720, 423936], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.21', 'mapped_name': 'blk.21.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '31f6dd722249e493f7fffc9fd72edffd6b91ec4501e277bf1a8a222f4ec6c40b', 'source_tensor': 'model.llm.attn_res.mlp_queries.21'}, 'mlp_22': {'absolute_start': 572352, 'data_offsets': [423936, 433152], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.22', 'mapped_name': 'blk.22.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'cece8da83cfee1d4a871b7a074cdd190989c76d49ce9eee7d5ccdc8f5de1f4ca', 'source_tensor': 'model.llm.attn_res.mlp_queries.22'}, 'mlp_23': {'absolute_start': 581568, 'data_offsets': [433152, 442368], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.23', 'mapped_name': 'blk.23.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'ad80fecba5fdfb9a0f3bbbedb1013cd29b1c6d4159cd15a88d32bf60f73a31fb', 'source_tensor': 'model.llm.attn_res.mlp_queries.23'}, 'outq': {'absolute_start': 655296, 'data_offsets': [506880, 516096], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.output_query', 'mapped_name': 'output_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411', 'source_tensor': 'model.llm.attn_res.output_query'}},
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
    "transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}
EXPECTED_SLICE_META_KEYS = frozenset(next(iter(EXPECTED_CONTRACT_BODY["slices"].values()))) | {"base64"}
EXPECTED_SLICE_FACTS = {'attn_00': {'absolute_start': 148416, 'base64': 'cK6oPRPSND1NXwm/kREDvQcL3r2jiEi+MQz1PFnbQD4eE/i9ghRWvIgTgT3pMri8uwuDvkElDL6rTkQ+70X6vdw8ILwFqU69T5JhvdIAYj3uX0Q98L22vdP9vL3vzQc8GAs6Pboq972upFQ+D+uvPPz/5b1dGCE8Ev0Wvjo9ZDyrY9K95Lq/PTdi9TwNneG+k3YPParSlz3G7069hUHZviU0S7rxZV6+RBCbvW5bGj4Dyxa+LlHfvX1Vmr1VYRo9CQR0PaiANjsGr1O8ysFCPR3FqjvMLMg9Qqn6PZB4Uj7fg5w9TpX1Po2QUD3zffA8G/RpPbSPoT2JYIY5LLkMv0PvtrwlNES+xUmCvZ1jST2qMzC98ilJvuXWTD3XGrO9nJebvSPWEL19VwS+w7ORvc/WZrz74US+JXuIvUItcL6xEBe9fqzyu/iYTr0cVP69cw8Hvee82b3MMRA+c1/+PU70LzlIKL69QZC9O4NgxL73kro8QJT2PDMsx70cUlM+OmeIPTYODL1cpSk8HvBXPVB1xT21xGa97TBRv5SKBz7wOQ+8WfuaPjr+aD82SeE9kP+0vC3TIr7yiUk+eOPYvElnxz2hGYo+fpYHvk6+HT73nzk9Uf7TvPaxND6XFQw9II+lvql3sb1MryG+AbojPoe3B76SyQq+jXzEPhiBuru8e8a+DB01vvLYHz4y3a+9sRmFPcFVIL7a/tY8L7QnPqF96jzmd0i88mHhPMUPETxBxTc8OC+qvimbgb2qXYA9El4WPBnXNL3mpjq8jwfYvMburDxVkao9lhlRPdxxPr4LNEc+74tZviwLkL1f42m8kYucvqcc+Tz+VNQ8Q5IwPnT9Ub7X7s65DJ0RPl0JuT1jh2s92X4SPtTs4T4M4Qi9VkFTPbxVFDxanOc9aX5tPincYLx3zVu+oOsguoP2g75W9Ke9E5CDPX1N3Lyu9Zm8/Kq6PKCl7L2nZtC6IbUkvwQ27z5Zerw9XR/GPJQJ8r7ySVE95I3FvKbiQT14+ki9i8+QPS6cMr2paZM9mCdvvg0BT77QTrw9Anmpvbl3u72QKo293bP7vhz9J70NGLE9YMG3PYbXgT+5vgs+/T5jPTDOb787I1W8zIkDPg8mBj1oopY9nO2Mu2/QoTzucPO896kfPsJETL1yiSU+09V/vQiJQbtKcba9/odVPToSgL53mUc+SKsZvoVWoTz5xxa9MOI8PdxFrLy7Td49Kl6IPdmWMr0VGiU+gUqZvoyW1b3Qjg49Z6tWvlVBuLwbTI6+0g9YPeYiBz42Bk0+NeSAvqdwtD3xLKQ9nOADPc/xgr6ZUii9jWmpPV7Cqr1CiOS9frwOvXFkPbyWo4S7Kld2PQ==', 'data_offsets': [0, 9216], 'dtype': 'F32', 'filtered_tensor': 'model.layers.1.attention_input.query', 'mapped_name': 'blk.1.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '76047f6b67fea9a5e654f84bf2a1301f60702666d2a4c04f9f20b6acce96000a', 'source_tensor': 'model.llm.attn_res.attn_queries.0'}, 'attn_01': {'absolute_start': 157632, 'base64': '9CFova75oD5EUxK/iXObPfX5hr5F2yW+FeWYPVhvGz3TcyW92t0qPEUJJrtgX0I9+E+svc3ATD0Zdcc+gGLvPU1SG77cw7m9v4ckvUXLLj6zsJc9EEJHvkjWJ77LQJG5sMFavmFR7D1nTPU+VodFPi2CLL1YStA9OWvCvcU6ST6/7Ry+LXpSPkIiHr3eCfG+wliiPbHI9j2ezBk+llmovW8yWT0+VGy+6d4FvsrFALxsEgu+wVnnvVZGvL25K589a2jZPf94Wz1UdhO+PVs+vb0B6r3edhQ+2iAmPhPThr5npia+HBkdPwOMMj5ZCk08eoQRP+4pBD6orPU9/ioGv6EGqry7+D++NGVJvpHpdj1pjG88OcoFvt5NnD6Eciu+EDReOC8Kbz19r6W9LxT+PPHwyb1JS4m+aaQfvgDAML6MmuC8cL9zvqyNHr0zPvO8C9U9PupQ0LyWcJo9gzYAPpQJH754DPY91XueveWPoL6Dcd87Wq9WvuuwKb0rNVc+aru0PnJwIb6uyE8+pecHPYxfNr2IPPe9SGX+vv7Ugzz8/y8+MXIrPvZyez9J75w8lQpCPYjv/L72YMG92X7rPTVJmj3SE9I+oOEFvjKJQj5tjH09mt2gvB0Q9T1LPwI+no06v1WEvL1MaQk+MfS6uBsykL1ellK+ncQePOnlJj2NCiW/elh3vg77gD6Q0Fg+NvI3PuiI9r1uyuy9O63GvutrFT1DoPW82mBpPWW5N76L8RI+re3/PkVFlTzMJ5G9yQ1xPLTCgr3PMZE9/2I3PHkEzT2SKN095x4fPprHir3upl69LGvvvTO0Yb5Vzrk843ZmPji0XL59vU89SWMGvbZwsj1dwNK8f85GvdXQ7L2vrR++AjXCPmDklD7FPhC+uG+VPNKX87yrRTo+XpmePq+osr22zY+9UHwevbv3Jb4U4c691HrvvTmdC7yN7QY9QxsDvUjdh72IMX49fHk0viBXmD7xbxo9r/EePn82Br6+3Cm+bPpsPWWNor2rISa++F72Pc7Viz2yUnE8+tG8vk16H718Li8+sFcZvWQrib3zGta9NBCtvtBmu7zPzwe98btqPXVAYUCCkT6+K6yEPcFSI8DDOj26nCWgPQs8kT5jUI29nc4Fvtu1Ab0CAh0+FuMXPgNqPD11iE4+1hMfveJPqz3Vo4I9ZuGlPWhHb74e+Ro/m0DYvgxfIj5F6eG9/klUPlXdOL5N9Ec8wk7tvaOn470GfqE+smecvaFmB7+fCt49CFt+vhJ8QT2e3eO+CSlBvz4Olj17Zuc+uGWuvXc0M76wjQM8sTbOvUTBgb74fnk8MUm+PFUwvr0p/22+SnvqvH8RqL32k9k83nP6Pg==', 'data_offsets': [9216, 18432], 'dtype': 'F32', 'filtered_tensor': 'model.layers.2.attention_input.query', 'mapped_name': 'blk.2.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'c54a9e8f97447fce7192c892dea3d1bd8aaeb581dbdbc2eeaa417dfc3cd9e1c7', 'source_tensor': 'model.llm.attn_res.attn_queries.1'}, 'attn_02': {'absolute_start': 295872, 'base64': 'Szy5PThnMT6tYWu+B1Q5PIODfL57CIC+wYy3PbGaPT5zkeA954FavVVeQb0I7s49/pyhPZw3fLxFX8Q+QOMWvTYNxb39MUI9zcQgvvTCG76wjGU+WcJiPvyTGb4z9YI+q17vvjtA+r3/7pQ+nXlCPhr9Pb2wdcQ+LtGNvvc7uj30hAK+kMMnP4XkCb6kssq+YfTePqOr9T19X6o+zA7gPWp+Mb1ZmoC+LyNgvlT5TD5nLyy9JZs+PrxKgL1zf9+9gjaCPidiwr30FH2+LBRUvrwhTD5IPRG+7miqPuzY2r4b+fE921cUPygTOz5XKDW+qcfrPiTZHj6KjWE98iDDvnQrV76Z2x++xZvEvs7LAD78tMq9N/tePXRdUz0XMDa8Gjx5vlrV0j0Xwwu+ynuhPWNaWr1iHZq9H1jEvnzPBb9anLW+fAQEvrkVzL6Hda49ohpPvRPVhr2S/+g9rZtQPiigQr614xy+9povvt1uHb+LE9A+oCWkvgru8T2eUrg+ySApvlVZ9r3FPe8763K3uiPivLsN3pc6bUvDvQ5lHbzjkTY+OCrfveVUEz9K5B4+Qq2IvY6RLb8SeuM8l1DbPTogjT6XuL4+R9TuviJhBT+o2TM+eC8SvtDQrT1ZeP09+yIyvziaeL0pkTs+k3zKvt9KfTuS/Fy+bc+9PZ9EbT6jygy/jsZQvo8Jtj7fuXY8hlkjvkTctb7En7+9VxWxvnThFL2GavE8t1vZPubDc778Z8y95l0OPyxm9j18vNq9IQqYvZ97HT1eq7U+If7Jva8cBb7XLI2+0wZMvRL/zzzcGIY+dEBBPiqsYj0QlKq9nIcVPy+Agr3gL1i8FSzCPYcB+zwsguk8IMW3vSpzzT0Z1kK9bZyNPvqcoT69gCW+f4ZTvQXHIz7/zHw+N2iyPoB3t727j70+iXe6vF9odz7OTji9XrLVvXhdmT7vdz8+TfzrvaDtbL208vm9r8Msv7R7fT522Zs+z8XCu/pZyr04AXy9uByDvfI2y75bZG2+r3FNPVAOiT4GuVK9rIGTvrr9b73bJxo/O2UCvRW0Sbweh5o+X03dv39JCT6cef29WAlFO5h0J0B1JEK9yJiUPqTsS8BL5qI9dAi0PmSLwj0QgpG9Ax1yvpUtsrpwCRE+T3XAPiIl5T0rPMw+126OPS4hBT5k/YU9qGA9PleA0b42zQs9lVrnvtS3xT5mTsw7BERXPSWfVr7x3gW+l9MuPpJ0vb3ODhc+CAWJPsrBRb+4qmY+zUSqvsNQzjxPnyW/JAaRv5GHH73uGr69Os1LPh+r8L4FLzw9ITAGvjCsHb6CHg2++i4NvsKrab7gcDi8K5efPfVOr7sTg009gEIIPw==', 'data_offsets': [147456, 156672], 'dtype': 'F32', 'filtered_tensor': 'model.layers.3.attention_input.query', 'mapped_name': 'blk.3.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'de8afbd8fb56f5fa938a247553a82f832a9075bdba2573dfcda0c8dff0a6036a', 'source_tensor': 'model.llm.attn_res.attn_queries.2'}, 'attn_03': {'absolute_start': 351168, 'base64': 'rBM+vROFkT6yat88W+eTPEQG2b3cL6S+u6GVPchnmD2eMIs9LepzPsHnFz0ofDC+FxVqPqBYrb2v8TQ+QgGaPVreqr3kwgy8wBmqvbTc9jxv+r095DDrvNFMGb2U6wU+EDyYPseUHjzAc3A+F5EgPkRMwj0e/kY+KkMovVuCOr4+QzG+BZShPZHPhT3TrWW/KLk6PmuQqT21cOo+6sQfPjUQlrj754O+Rt3dvTmVVT60QPK9iwoEvFI/kb2cv+o88dM4vYxZuTzUhgS+w6tkPmsRkj353WE+Ih8YPiSxH75pbD6+ezF0P+QMur09MU290kuyvY2Etz3pTVQ+64nlPhNDWb72/Im+fH9BvqgjEj5mHB87qxEqvjFKWr5i9lK+z69jvXCN1L2B4j8+hatTPtBRIb51WIu9FWQIvHqba72R02C94Gr+vtB0/r1YVja8ZgZevRU8kT13IBQ+cd8qvLmTdr16hQE+W/TavJ2Bl79sf+w9vm68PefYjr6GEH4+yFfAvklrHT753k+9X2SGOhWnBT6j1TQ8YrIVvwnm2z1wyM0+zCkzvcbeFT+bmhE7Pyv8vUtqUL7mpqS+ApLhPSq8db2R3qM+ZqyrvTfsMr0MBNS96rmLvSfrM71mgNU9o7vtvpN0/73iQQW9QZkivyMZ8D3J7IS+8t54viNY7z3Jg0i+0SIdvtYhlT7pqSc+3xIxvusGK71Yk5C81uTVvcvAiTu+eBG9MPVdPnFrlb4ijos9Vi8vQM57tL1iely9ua2tO2cyH75ObOq81G87PtLsDj6PhxS9yxsxvUOYI70BYF8+hBwGPneJ4r5vTS0843+/vkNh7zyA5o4+s0WRvEKSib3bFKK9fOBzPPJkYr50A6w9OE8pPL1NIz5s/389eowcvs9hrDzHSUQ98biSPgTtJ757GNQ9cQCAPfgSvb6gety924skPn3Ob74BuN29/N+Fu3Cfpb0R5S6+9vSDv68+nz+vb8c9q54jvtFCkr1/IcC+Wx34PUElFj3JEyW+O80WPc21gz2O6D6+wk4Bvycb0b3nL1o+MXvJvQX+Wb7sTma+NhGXvlhT6bzIb6S87SzjPSCx7T8KfAS+R4CKPeljHMDWVdg8Q7zmvcmV9D1m1Cg9nkGhvEjsFb6aofw8MWaCPuPk3D3yrnM9MRSoPgtu8bw5kL49W0cLvcYiOL9RT2w/vMfsvupv2z1y1Ru9GOxoPmMJi772d4C+ayrPPiUgTDyCAlA+iTqlvLmkxL6N33g+8Ngkvg1aGb4Hkfy+9Hgrv4E+ej0NCcS9SeWQPUd2Tr4MNBm+bjtMPgiajDyOipU9pirLvD0SAL37i7i+NxjePIuNVb5KjKw9UdbPPg==', 'data_offsets': [202752, 211968], 'dtype': 'F32', 'filtered_tensor': 'model.layers.4.attention_input.query', 'mapped_name': 'blk.4.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5670d44c8a875891b06c0720ce6490735375d1850b0ff29a33a2ba8eb2c54335', 'source_tensor': 'model.llm.attn_res.attn_queries.3'}, 'attn_04': {'absolute_start': 360384, 'base64': 'MyGZPdetoDsIape+qTOJPCyF1L23hFi9GtynPSCF1Dx4u6487OkavrimBz6knXw9yKnBPS2OajlS/WG+HfKePdJxvD2dMIK85rwVPShZer3IlhO9VRwRPsCIkr40DDe9g4ZgPUS1HD6AKBs++4D5vFkxajx02fU9MdcCPYUVEL4isaM9bothPsm/2L4qXCe+DzXCPTh/Jz0i/4o+Q83jPXlN3j1CjUO+f6CsPejFgb3Ut4C9dFo8PlnHCb66VGA8CoIGPoZEyz2YkZ29LYxIPTcNXj3/6q48MOF7PimuFb54Q2U90iM/P0EgA71hnaQ9O7WzPtHZcL6vdCQ9q2xKP6vbgrza6YS+0XxFvj6pmr0AngS+2OVqvglACL0AeXa+h6H3u887D74WG8A+8bYuPhaCy72AkdK+LuU2vumgXb2rvwC+auwQvVK0B73RjuI9rXchPgdzZD3CH3G8R/MpPdfaOT1D3yA+iOYFvlHcir/BxWw8C86DO4k+eD3jpJY+b6O9voZ2R72peLM9fXvpvK5ThbyjyS893mc1Ps4c3T3mUag+QIo7PlDXBT9r41898AVdvbovbb4ErZu+hn/XPT2ABD6ahYY+904tviRDiT4A4oY9DmV3PHiLLD0oaLo9/+vQvh4P8r3bdEc9pJUJPsn5QL1vgB6+/2yBvoaqDD4W0bu+9KP1vdQeQLv0/VY+zC6uvnr4vL1Eq8E75vutPVG4Hr49T6C9ht1vPbZkvr6IThc+BkPKP36WwDxX+L28IZpLPfFgqDzPlAe+2ZUiPukko7uBuaK9PaEjvUgUFT0FCx+9GdhpPS1PR77Z6y6+sd6bPtFo7L2MmJm8B2j6vC2WBD4ztmC9B6ShPQpwgDwHFN29JVxoPoGQYD7SHDK9LknBvVBYFL4zAC09SH2CPvDkKL11c6g9iDWPvfnhEb4vU048CsZGPd3zD77MeAK+ytfFvYqqKL6+o8W8iUhcvwvqSL7YWKY9TAa/vlIQzr3vq/k90YTBvASB6z2yf+s9+Qs7vZI6xT09lbK6160sv3HWyj0hbfU8ighAvqumML2fbAI99Y4NQCr/wzyi0TU9IqiuvUfgS0CnGUG+UjsIvYP1gb9WMIA9u54uP7UigL6F4uw9Py/EvV6oFLuvFgY+ED8ZPhsd6TzvjTo9lhoVv1UdUL5uGGU9M4IQvR+N5L6qtKs+uvuvvvOkAry56T88NRUCPukuJb77BQ69cD8KuxDzuL0hbWI+HIkEvp88dr8Hxhc+0Adyvgc/VL5ucS6/GEJNv2ha3b0jmug++U2uPT3IEL7vERy+eL7Cvv/hqT5ERBs9h1e1PYdQlD3kY9Y85YgivQcLWLw21aC+Nb3YPg==', 'data_offsets': [211968, 239616], 'dtype': 'F32', 'filtered_tensor': 'model.layers.5.attention_input.query', 'mapped_name': 'blk.5.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '57fc629aa06bfa0bac16bf534260fb29e82b79a1b81b3fceecbc27a6544ab6f1', 'source_tensor': 'model.llm.attn_res.attn_queries.4'}, 'attn_05': {'absolute_start': 388032, 'base64': '9ngDPzAyCj9Zz4G+pRMKPxQQhL+jSTO+33h8vjrmHr8Fr6K+Cg+nPtAWArtIJiS/dew9PSjQXr6Kzhc+xpa4PeeeAr6A97C+55DtvUB45z0h36O+AycpvkFJ0j6t8LE+EaiYPz68cb5Y/jk+IBqmvifCC79aRgu9s7MBPc07vb47ZKA+pgOwvs1S7L6DcNG9Ki0pP5AAfL3RLJA/vbXYuqvwL76JXM++uioFvu3dYz5z3Xi/EmL8vCkR5D5mypQ+onmMvZbe9T0nydE+5EYBv6WGJz94LT482JDNPjth1L0yqP0+LD8GQBYDMD2Vp7s+0L7ZPVggDL+CpbO9yvMdvkyma74B2pC+BwU/v+U9Jb/OTx2/xbCDvlONlD5CMU6+p6LOvWCzbL0BI5U/z20yP2mFqb4vdYm/w4wMvgWG4747tp+/3PwyvxSfXz78YFg+wSzoPbFJWb5MQOo99qWxPtfLYj0KC6E+IoimviX8w79y6Hg+keCEPpMnhL7hweE+dCiRvoLaFj84Pmg++Z8DPtjazL7tIhc+ZuiJPkfdrj5wZXs/2Ltqvv2CMb3gPwc+xnpsPg7+Iz+PZos+IyTLPkJlzr13tx0+N552vGZ5KD826g+/O+qIvqJy572ayI6+SMIsv3RQur5k9PU+ctOSvlPkpj2GFMe+vYEsvoNd9D6EYpa+8oX/vMTieD37nhg/lOw1vxcnwb6Kjpo+0ZsKv6gcuT4ZAoI+jr8LP8mm6L5j6N+9vScNQCuJEj0pOaQ+a0ugvXxg6z5z2Js86coIPgW3TL1HrRq/dwmAPhbBdb+OkpU+jW8vv03Lgr0KNg2+gj64P1Uzdj4BAFW9c3r/PoX/Jr8Gtbu+4cEYP0hLYL5DNCO/IuetvikEgb7Tlyq/ygpoPgcpZ71oIqe+bop8PmbYMr+3QIQ+kuORPZkCmz5AN7O9fRKGvktzhr+ej2o+gELRvrtvtb5UeSA/c1LhvBnCSD9+nMe+yCS2PeRgJ7+zxNy+qnE2Pp2qKb8A7Tw+wGzGvUJh3L0gMRC/4hzSvpKI9L1s6/6+PKYpPmHVmr0mxeC+RlMQPjKv1j4/0Zy+zXRpPqVZD0BwcNu90pKAvgycz79+sD0+kj/0vqlKoD6FgVW+IHmoPTHIlT58nds+TVzEPppFhz7k5Cq+WOMDPLC9fT5KVSK+rm4Jv4d0W7+Z1Gk/ac/pPbA4uLtR9Lk+Rjq7Prmigr6BNY2+0DGcvmDur77YUos+Y9AhPGDhbL8nZrs+N6evviq7YL+ssEe/S55Mv6u90L4LMyC+IucIP+nGIr/8HEq/jtMaP2/CAD/wfyU8VucDPcCOH76Upyg+suGTvsYtVb4XoV09dszdOw==', 'data_offsets': [239616, 248832], 'dtype': 'F32', 'filtered_tensor': 'model.layers.6.attention_input.query', 'mapped_name': 'blk.6.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'f18f90e8a921c479ba6d27643a7567861fb8681ab5da5ca67e86199cc8093432', 'source_tensor': 'model.llm.attn_res.attn_queries.5'}, 'attn_06': {'absolute_start': 397248, 'base64': '1Z48vnh2UD592Ka93H8oPXFKjr5xXqm+Id6PvcgNtj0mG1A9CKT9PVsIfL4VCHA+oatmvYqc57z4lhG8AEypPrgGWD6RG+u+S4A8vi9MLj7ksiC+y4W6vnXMDD9bwoc+QW/mPj8ePb53hlw+E66svnZKgD1fbRQ+vqSSvoq6G77tIPU6aZ/0vRLciz2oU6c+A6qMPv6uTD3NYjA/SS8PvhdkfD60zd090e2Vu0PwGD8Fbx88ceqjPadhmr28fMe9LqM0vj6mrb1hzZy8i6iEPlc8Zj4YEta9nQVtvgT87z0DoeK+o5ejP9Q4jr48Sby+ulA8PeLvpzw6LY++Kt2Kv5WnXL4us8s9/BwXPg04vr1yP3M+jMjwPuLuGb18/2a9tBSxveKHG7/JXa4+dGV3PqKPhrvIWSi/g1qkPFIdhT786UU+e2nIvkoinj4AmEQ+YJ+FPRGEeT4HTFM9GdQjvnygcr6GXGs+YMijPh7ZV7+jLH2+acU7PsyAJr61Jl2+QjkKvoYwdz3OIV49RvYOvljtVzzO1Ta+5DCjvlkLaz7W0ZM//uExP0CG9j5JB8w9lJQBPv3MsbzWkc4+vl/WPcQmrzzj3fY+elt7vvMTnr0YQ5e+qKO0vQyipz73fje8kUlfvhaHbT43TdK+5687PjSaXD4sDlS+rBtSPl9FIj4xT1O+j3xsPqYEFz/36Kg9EnisvudOC77r7zI+VDjJPV1fBz5U86q+9sTnPMuIDD4bg48+RqadPzAEuDuClLc+bqKavcVCgT1yKtq8JZDQvprNBzw1ZBe+YImJPt0bsD0IM3G+0PoNv7xkLD8T9U09oxFMPwDrFLyirgU+DvKXPJpyo76Pr4y+9DBVPmXLXD7ueAA+TagIP2OHAb7UNuu+fh0QPkwIJL+a4dO+A4lBPgWaB7/nrxk9eWqovZTY+D2y2ys+0DAAvK7R7r6TWby9+IhIPjpSSr6/CjS+F+5ovf1b3j60k5E+WbCvvik5cr2oX5a9iyLSPsvZ7b6jF4g+1BElvI0V8D00bgi/qsx2vyqOmL6stlS+fuVsvdZ4pTz4MSm+FHNxPqN3jDz1R4I+XvcIPva0HD+pyic9Q/uAvgNNj783QqM9b4MtvXsEhD7sQx6++CWFvsFoQz61nGI++s60PkxajD4c8AC/0UhUvQPSuL6TTy8+IFb7vq7yP7/LPl29md7yvmviVL4bqpk8DpUDPjMTZr6ZT1K+gqNUPmxHeD7+12E+HxypPXLEAL8ysgS+5c8xvTlYHr/XNZq/52hKv76hCb611JG+EZ7IPRxlzL6J9Fe9pxIsPh+OdD5uaYI+WjDNPQPU3T0GZA4+6s9oPIYpRb4k0AA/m9EovQ==', 'data_offsets': [248832, 258048], 'dtype': 'F32', 'filtered_tensor': 'model.layers.7.attention_input.query', 'mapped_name': 'blk.7.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a83d53eecbb761d527bf4877fb88acdbde591196d4ce2cc7e74a944c30839a37', 'source_tensor': 'model.llm.attn_res.attn_queries.6'}, 'attn_07': {'absolute_start': 406464, 'base64': '6blXvun5aT6mcsE9z2KVPpP2Zb702fe+zI3OPbva3T6yqJe+Dj9XPjbRLL50cTk+eHFqvvSGzb40z6+9qZbNPiM+jj7AGui+rHqTPWKcsTtOZQC/LDbEvq/ReD86aLU+wRgMP+CDOT14Rg8/T+Favi5FuD6E/vW9ctOivqZ+qrySGeC+9KOkuwogiT6qCqs9/AcJPw7ylT46M0I/+tyTvcsYpD2n5go8Bmu7PZXEPD9L5bO9tPQYPvRDeT5Er1a+17eOPryD5T38VNK9Nccyvczz1z5LlYg8IZySPUeKdD7ROHG+6UmoPxTM67wXVCs+NgaUvu4WHr5/EMC9+7+RvxXvpL0chpG+/a8IvpSpdTwFdIo+8sYAP2h/kL7kCEq9P+kpvVprFL+ExnK9wNI6Oy8Ngr7BV4K/ocyMvu1dCj+801G9zDtvv2/ShD7WmPo9naQmvnS20T6ufsg+dRNDvnhDcL47s/o9ei7cPuyMn79l4Gy+0zCKPvlWl74hci89Csgiv10v9z33OBG+xWZ+vhajdT3lvQO9KXQTv+W3Xj4ZNJc/yBx3P553oD4Y/i+8tNU3Plyogz62FrW95upkPoedLD5sZ6o+6eUAPN5bAr/YPps91dzOPRjtLD6qIqq62nXXPYABtL2pM8a+T7M7PfyBKD7daNy++sx8PtpH1D7GXFm+UrM2PXeRqz5vH+4+12Atvu04h74IpVc+JVAPPimm2j4jr3S+YunwPYKbhL3iPic+W3LLPzxmR70R5iM/CwZXvXF/g77327i9RRLbvWKRE71CgUg9fZZjPnYoFT60ZJU+T90Yv9cVSD8z/4O9UyMnP3VsGD2+EY89pqRTPFG4hz2xa7O+k+0VPSbZcz7LOK8+HaDWPl0Vur6+7QG/PAgXPT4CUb8VNq2+9soEP+fwSb82RKa9ZXvRvaoMJz4eAYc+7z1CvuUx2L511qu+E0wWPhZtPT4m4rO+3y1VvtvQ1T+V62K90RG4vlZCoL36ewc+SYuLPq7zVL/uyHi9LCbKvvspsL3lprO+7D24vzqpDr9s2ri+XuVYvmq8zL3hp4I81f5ePkXSdz599dm8vqmKPb70ZD+CZOG+D+pfvt/jm7/HDIs+OogAPiHLHT10kHw+G+dlvgYkED7wDb4+SJHTPr0CEz+LCHa+bra5vujra79ed4w+VbwGv9piT7+UzUU+ijhav2LzoLxW850+FOekPljjqr3xH7I9ItdTPaBBGz7M+8I+9xkGP1TR/r5zjHi821O2PsDkl78HgaS/LMxYv7FzIj05Lw6/7zxhvQvybL5FGlw+hpemPvSZoj5mD6w+0xvKPqwbU76p1UM+iSOHvjUbGr6bHRY+LUp/vQ==', 'data_offsets': [258048, 267264], 'dtype': 'F32', 'filtered_tensor': 'model.layers.8.attention_input.query', 'mapped_name': 'blk.8.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a7f20397329e64ed45297eed20a7fb71a9676de158f6a9897bcadfd16c35963d', 'source_tensor': 'model.llm.attn_res.attn_queries.7'}, 'attn_08': {'absolute_start': 415680, 'base64': 'VV2ivVd9ubyp6/49ZMyDPlHhPL7T+RG//qIcPrUjyz5c0H6+7XKOPKkKmr4Fdoc+IO5hvnmVIr519dS+SvSNPoPBxT4EMcO+rImovZzEJb2imh2+Qk4ZvnTxgT80v6Q+y3ndPliBuz67a+w++/dtvrmIiD4W+Vm+/EHFvgLwgD5m6c2+xmY2Pn0/mD755Ma9F8gYP1B46jvt3Fg/U5qpvr1Km75v8Rq+o4OmvfoZHT/HYFy+j4ecvpaZdT7aZ4C+7bWnPcGBlD716uq9odjFPtk/kT7V4T88wwZMPac6pT376aI7OUT9P0JpJL4qMcw6iQ3AvtnfwD0brxG9//+Zv6uWxL4Qar2+fD1FO29pYz7P80E+2qqKPpc9J77vc3w8Lk6jvVVwFr8XNQU+dzX5PY2Xcr50jAy/z1Lsu58ipz7mdgI+Bmqivxt72D4JOK29FBU9PrttrT4keOo+YC9avjuADj7cvW++pvsTP3SIHL+D5GO+OqvXPdh3O79DUpI9XQEdvxqmRD4dMh+80+4avtdg8L1FGV+9lp6DvsEk0D5sY7o/kB9eP1pXXD7rXDs+2ACkvWlsjT7Vmv++uI6dPjd6NrwICFs+mC3QvsoFDr6C8Bo+JOggvcAtHj5Lb8s9nQwkPiRRFz3W+k2+H0MGPnvUWj5Xuo++ffE7PygnyT180eS9JK9+vht2Uj6Ofg+9sC6kveFsr7414Gk+c92YPV3+rj7MfFy+cLT5PV98mr6D4qo9Qg8iQOkGqb4lfV8/bDB6vn8Nn70X7Lm9YmSUvlEp6j0Uo0e9CA+CPVIFmz6+3cq7KtUlv3SudT+WaME+lhUlP6gjfT5b31a9ljWcPS1HLL6YIIe+tV2/PobExj4za6s+5cIgP6cM8b73Z+W+cXqmPVxUbb+BM5W+jzC3Pr38Db+2gx8+TL1gvt/YlbzNSm0+TOWkvbIPAb8s0PG981cLvqCcB74337m+hQuHvtk49z+brYw9rajAvszHLb4aXAU+nvgCPxGL0r4EnSg+kmhzvg5bILxqQ+S+Jy2Qvyvk6L68sOi+XV+SvBHBX76AnB4+ZE12vGtK4TzO+N87+MDpPYB8Hz/d0Qe/YsudPbkBA8CZOVM+dVfvvY+saT7QqGw+mDdivnXnE76EYSE/0BwDP5ZuPT+gnae+4KPHPeBDbb+oJKY+KPcfv/KihL8wiIU9K3tev2qw8j3Qtsk+VYJ2PgNjlb6hRxs+a84mPrbOgD6+ebU9PYDhPnj1Lr/lf2S+SEXRPhb6pr8XyIK/4Cmpv89EPrxDCma/sQOvvR5ryb7Ch44+HBHqPVjgH77pFwI/xTqxPnfRML7YNee9XOOYvlxe3b0VDcs+zw/LPQ==', 'data_offsets': [267264, 276480], 'dtype': 'F32', 'filtered_tensor': 'model.layers.9.attention_input.query', 'mapped_name': 'blk.9.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7b61b11513fb1970ec09815afed7cd303c5defeef293a60a99c980b94bb5a163', 'source_tensor': 'model.llm.attn_res.attn_queries.8'}, 'attn_09': {'absolute_start': 424896, 'base64': 'r5kZvmtwHT7RrV68XDtBPmv2v7w+IyO/NeOoPiwDtz25Yvy9DHZCPpRdHjxrD8M8De8MvID8F76fL7e9u9VwPpuhY75sTjm+sz0HvgFuob37Wqy9XABgvc0N+T3S5iy79g0Uvr6Y7D1xmaQ9Wj1fvsjGkj7/Y5C9VbwIvi/FOD72HMs8Nlz9vO8nzLlw34G9jfuSPol7X77QGAw/ktUbvbnSTr6zrRO/0qiuvZRjzj5JGPC8dXipvutXKD6z4ES+xXNKPHLZSD5/UYe8Z0bzPXG+XD7uOi+9EH9Gu2OMH76CRBE9nRahPxs8UL2+4Qo+cKKKvrKUJT4PBBs+9iEjv+wYqr424Uu+qbYqPqfYszx4Vh0+c6l2PiiKaD2f5Sm+GZPOvef8lL6ycWU9s5ldPn3NDjpiq8C+/SVIvlcnvLkN55q+1DKHvzRvaD5jeO68ETslPl4Ojz05cGc+zFQevhkxTT3Z0xM+cxO0Pl15Bj9w0IS+yLi8vO60C78I16m92SUTPUE5Xj40t5E9eGFqvp9rSb5w6Ro+oP0Av4+2kT0/j90/e0aLPfD5Ez7jyQE+AyAGPmgQcL3u8Ay/yiOiPYKzn70ZLLs9IaqBvmHIrr5/2AO+gkeMPhc1Kj66odQ9mE8NP41b+L2Bjbi+ShewPVr7gT6a1Ke9zNIoPors1D0/lOC+hPJcPjMCFbyEVzA+F89tvsVS1L6zQ+I8VI4aPisFuj6R2hm/TQw+vleJ6z29/A8+YQkoQLSmNL3Xbpk+gW2WPY/SSb3q4ug+/6/4vOgp2j1dMCM9aLktvQULuT1efSy8CSvavlu0DT/SzzA+Z4tiPpVAfj3GRhW+Yly1vDkej77Qd3q96fr5O/mvxj0xDOK69vbFvp+sKD4SNkK+7DQ9PkHpRL+5JLO+eRv0PcxZ4r4M33w+JDNFvtt4Gr7G7Sg9vuMpvXVbSr5P++89GzAsvXvfDr6c+Ku77nMXPp93vj95r9I9TpOUvLbpw73FkiW+PtW/Po+yDr6FKO89FqUovhj0Lj24lU2+l0NYv3oXXL7a1xm+tu0MvpeQ0z28jvY+u2eLPs7c7D32tUC+1nfTvXSKAz8Jpgs8zm8tPpLinL8k7Eo+/C4dvsa3Rb3TMTg+pN2Gvo1jpL5hFT4+VHImPk6RvT5OJoS+RcamPU1R7r5Q16g+1jNMvnVdTb8QnFM9uTnDvgtZFD3/sFg+T5WhPtpdlb51LRa+bfSjPQzzgb6grtc8qFAQPt76A7/WAwa+CzGtPv20nb/hZRK+D7oJv29Hn738dtu+gXw1PlwPXL0IdxY+SY8wPsxkPL1Leug+ynvqPbomDr15p1O9++ewveNMsL4c9ho+qSAuvQ==', 'data_offsets': [276480, 285696], 'dtype': 'F32', 'filtered_tensor': 'model.layers.10.attention_input.query', 'mapped_name': 'blk.10.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '2f60f55f6fada6e945cc088c6795e48baea9628998a4e47fa31424e2ddec441f', 'source_tensor': 'model.llm.attn_res.attn_queries.9'}, 'attn_10': {'absolute_start': 166848, 'base64': 'j5qKu4W8XD6u2+q6OX9bPpAghL3O1D+/pZSrvdyTCD4xUiY97ipcPpQNzL5gzKc+AiHavRyuZb3b4+s9Sn7nPuKkRL5MzYi+z7i3PddTWj1c9G2+EfehPEQj0T2sxyU+LxU/vhgyND/Gh1K+60wUvmBFpz6h1M08XZ3/upt6LT761ae9LAEQPud1tT6Uqua+UMHIPhPFDr72w6c+UanHPgJhYr0LrLG+uRHNPW4gvD74prO9Qogjvi/Rfr1wx9C99FMVvk9WLznxyIE8YT7UvjAFMz0gQnQ+2DVUPk7A5r6oxXM+KqsKPxUZ071s1b898M5tPJmVqj7Kiic+SJyTvmD6S77AGJS+ISxHPbhEPLzuPug+Md9EPQ2MQj76L5u+HFNzvoUre71hC2U9tVDkPlcqbz76Rga/BUFZvnjbgr2DEKk9yNeUv3V4mj7oLuQ9VneuPSv5Cj4DXfs+sjOevsrUVb5J8vc8pUQiPi4aZT+cwdi+vlL0vedjyL5VPJ8+RUspPms9Nr6gYQW+pdQsvv6LFb40GtA+IPhvv2MHXL4u/us/xOIDP5J3Pbtxx6U9K7IHPtF+db6tILS+laZCvkaghr6M+WA+o3IavmxlQj7qgEu+BhyQPgRKYj5i0Bo+Ag0EPhRLqbzvEK2+j9aIPqJyqz6RdzY+I+eFPkSvGL6gcXa+7Gy4PhvXFj5+Xhi+BhzDvvoakr47N5o9EG1Wvuf3cT7Gigy/MDHavmJTJb/r+4E+kyahQOtGi71Wukm+JMNTPfhylz0QCi8/R+yUvlEU2z06/Sy9sCG/vYXrMT3FKLc+JkkHvwBzHD/rY3k+Ni4wvnAOab1arlk+SYcFPr6mub6Z+wy+yet1PcvBh7z7+sg+pO0zv9MCPj7LFcu+78flu1WXtr67uTW/Tzojvubh5b63Liw+CqgcPhAKfL6GkZQ9DxLPPWwb2L4QlrE+3vxVvopHTj4ET6c+6hs5PuLVhT/S8he9X7GUvuGGuL3Ws7c9OZsNPy124T6t4M49ihWovo6wyj5kXAW/kaYFvylZhb4B/Xm+sT+PvtBwMD0IWSA/FUyUPtbEIz4xMCm+LTDhPW0yBz/Dw5G+RszqPeRZGsBmSpw+Z9tgPgZ5172TcwK+3ouPvvlfuL1k2kC9z4NavjKXXT7+4wS/YH7AvmaNsL6YVLE+wVjHvldfw757V6q+9vFbv30lSz28NJ8+woOTPs+4oL6Eyy29Nu3DPcEq2ryHRqW+3KLbPgu2G77pLXg9d4p+vu9Lnb8pvYm+TM85v7g1O76QmYO/l+5/PmBlgr6s88s+fDUuvgfjwL2a4pQ+M4T5PdBCebzW4NA97W8XvsWAYr4u5WM+5spnPQ==', 'data_offsets': [18432, 46080], 'dtype': 'F32', 'filtered_tensor': 'model.layers.11.attention_input.query', 'mapped_name': 'blk.11.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '6471fcbd4cc8a4400446259a2471c633df8644147d93b1323e708c01a2b3bd70', 'source_tensor': 'model.llm.attn_res.attn_queries.10'}, 'attn_11': {'absolute_start': 194496, 'base64': 'wzJHPv1ftz7H7Zg9PgwWvtkxJj0EJAe/6XlcvSh7I72DkGW+Ao1avvoaMT6ROqg+2zXVvRz7nT4iOFU9W3SpPjn8Kr0dLKG+zkFauWQg4r7+dUQ9RYVMvqGthz0GLsG+/jWxPrKvAT5OJZS94WNBPlBMEj/ihZk+05CUvglLKb79tR++/FGQPUx9qr24NcW93Y4uu++r7T3t8D89ROOOPvhIAz2P28S+xb5JPp8x0D5uoSK+cooCPK7oKz1i/ni8/rKYPc23W74wz4G92uEpPixH5T2SLpQ9X4OQPsZkCT7Zwwm9x4TEPn4GET7guow+F5Jivftg/zvlgDG+kBwMPuI2fb5E7sg9kAzqPZHyOr0gZrc+kCh3Pui3rT5DLeE9mpEmvt2FHr4+hSO+LNI1vllfLj7/LL2+mz1wvkv0Cr/7/xg8eCVavoa4BL/mVKw+8Q71PYMBZb1aiAQ/YicJPe9WAz7mORE+z+aXvfA9Wj9JohO+LCDvvSr/qb399zq+uQYAP4TeHT5gexO9o/PZvXmrS74LphU+m+NGvgsNZz0q58o/vV6mPnJrhD7SZhU9uHhfvFS+0b1r0ZA+CaD0PZFGNr0XQje+DRpmvo1MRT6fw729PylYPfG7Iz1itQY+U2K5vu9/Iz0gw+A7/2IqPma6qz54/gu+8avKPbwwDT6uPPe+z/ocPo6D2T1gSZ2+Jpiavc/7BT6FWxo+veNmvZQqCD7Hc5S+iJ8wPknSq74x/Ao+5ltQPyqbgL6fNNe+O+TGPpFCEL6BNQw/JYPMPf40cb63Iee9rxdjO9AL6L7POmk+044wvi7P+z1WnPe9XgzEvoY+Ej4jCuq9ICUPPqSgvL5dZcK+05eJPnhD5bz8LYG91ymnPpjDgj5NTAS+UFqwPbwjWr3fMhG/ouTRvn9JDT5+7uA9Sc7cvS7q3r3lXDW+nZXCPgIrlb6+MQI+AWbsvfU9hT1xwlQ++6qPPi/YmD8gs9m9IcitPbZ2f74a5yq9G/U3vqunBr2aM9A9Vl2lvt44qzwCPLu+bdYwvs7uQ74CKDU+4wjuvXtY7z0ZUpk+YNaAvlLZ2TzGLOM7SyzBvXM5+j5+GVO+W8UivqYTi75f1gG90ycUvhoZiTk+bTw+ApqEPco74r2CYVs93hqnvqwrJ71U5vK9trs6vhrJ3D2RMDE+geEwvkTsWb1CnkK+SBSevs9wgD5PgyA+a92EPiHHq76GgZu+8Z9wPUUxIT6xYmm+8c59POuTFr6zBPY8pXCRvgNZoL9eRT++pk0Fvz2ncD1B/NQ9oFU6vS1hPb4thsg9qRWjvTWHaL6vG6O9OVuxvmaeZL0LZfY9hbo4vhCchr5DU5o+E6pbvg==', 'data_offsets': [46080, 55296], 'dtype': 'F32', 'filtered_tensor': 'model.layers.12.attention_input.query', 'mapped_name': 'blk.12.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a399b66607a1a62fd5113be85c782bfbbfa27e2a586b495af2f5e3b9c9341953', 'source_tensor': 'model.llm.attn_res.attn_queries.11'}, 'attn_12': {'absolute_start': 203712, 'base64': 'ikI8PijkJD0HuF+9Uq/VvYk5oTyW0kC9Iw9LPtvjEb00kQS+w8jtvbqREz3eg4E+J3BPvCi1cT777NC939ohvfWD/z6TZLG9cfvcPZ1rp76LQKM7eOcWvS3uybwTZIS+6S8CPvGjbz6v0ua83p/ePL/Sgz4GTL495bQWvNV+vr1xR4S9SUfbvLCaMj1vvC0+dA6IPJuWkD7+4909k+ydvXtj/Lx8aig/urcCPrNboT4Pl5O+6UsmvGHVKL7OMK68uHWaPqyWI74DqMa8KGLBPTRx5TwPim29M4IhPRte/LtkLMK9TXMvPnP83L2LfOs9ZQTpvZnU4Lw6yvO8kqURv4UrQr49qZs+NppmPRwSIj0OHZY+7ZZfvC4IXz7AU5M9RwalvZ0iyb69riE+IE1xvTK00D31xj++ossEvtiRIr7CKJU9BWUdvjPLMz0us/U+J8c3vs9F7T0cF04+H4YDPnHXhz33ht08NcPVO/dX7b5GgZk9qI+ePT6Trjwc2hC+8e+APvZeUz4JOBw90i4aPhmrHj4510I+8BhrPsE0Abxg0gw/m6VEPqjdvT026/88rjX+PYafN74pbOm9GV4dPotKYj0tN4C8x58dvtdEYj5QJq29PPmgPnPVg70z0MM+D7C+vgZ9iT0hb/K9b8z9PaQxgD1nOna+j++EPe/8BT7pt528WcDgPSuj3jvMh8a90TKJvMBt8T2Ghnm9q6VUvDCZCr3enPs8efv9OvurHr9BDEU+/UOtva43f711Hzy/ExiaPqGHBr7Nyao+lR9ZPVQUlL4RcSS9q6krvksTS71/83i7DfRfvuQocz6uFqC+D4HtvCbGMzxS0yM9CAxROUd+H75UOYC+TNyGPsONRb1ddvI9jmpEPno6FbybuyW8TRJPvYH6ib1PBVy/Obaovn1Olz1usYI+lVViPmfhGj0V8Wq9z7KyPuJaH7xOu0s8OHYFvlDQQD75oWc+Nb6pvMkVhD+PUga+C76aPfKfxr2zxdM9UHbnvH1WKz6ubG09WsH3PO+nib3gWsK+O74TP6LL6r2Ujq47TeuDPVmiRbwrRGw+PdAUv2uhyjxvywO8XP5ivTDzED5mwC69gHMAvmpBRb4yQx695TbSPX3lRL2AjaM9zSULPqEmLj6rLpO+HWwevbPw0zwkZ629ZN/MPdjXlT2x4LK8mACovo7sXb688UK9D+8ZvlWftj04wbU7wx2VvT9vV79sSuO8swS0PXp1dj5O+6O9RpqSPaMeDjzlxh8+JLDavMStqr+hhrK+xBS5vQAtH7yFmeQ7xy7OvPxArLy8Mjq++jNvPtqzDT7A1bE9ynL/vUR5473cHGa9orIPvo60hT0P84g+wpNXvQ==', 'data_offsets': [55296, 64512], 'dtype': 'F32', 'filtered_tensor': 'model.layers.13.attention_input.query', 'mapped_name': 'blk.13.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'cc8d2e4cd1b03ce8760c5de7ee095f18e1343f1eca8022e2e37aa3f5ad5bfe74', 'source_tensor': 'model.llm.attn_res.attn_queries.12'}, 'attn_13': {'absolute_start': 212928, 'base64': 'D1q8u4sQFz0wIqG9ComovcFn27wGeNg92YMJPsm/973NiAq+d90rvfaP6z0PZGQ+EwMOvcoQDj2nDm48polSvZOUBz/ZsVO8yOk6vaQuNb6WCwk+f07+vSLyET4S/zo+CQWFvWdlBj6lruY96ja5vIbMYz7Zh0I+FBdovAGJXrx6ymo9XPhNvMzakj3lSok8D0UwPmVtaT4qAtM9XabavWFCPb2sjWw/5r3AvHZ2pT6pO4+++L/TPe42MjrckPS9yjtuPvA+vTymG4Q9lM8KPI6bQ7ze1OA8tE4lvnpNL7u+LQC+lLsxPvMP0b1uvTc+fCBFvlslbLsXatG9ogFcvx62Rb5Y4KU92RYqvSC3Er4seMs9bwNGPSXcpTt7VMg9D0IEvp6rSL4ELJY8KhnXO8xx+j2hy8i+s9MXvQ2BLb7dk8U9yiGsvkPqwD1sgfM+xzq3u0KfCr0ZQBs+4kkQPpGxHzvEf0e9AGknPNK5kT3ODiw+/eRxPevf37xECwc9ZwAIPGk5XD5/9J29hlqAPZZv0D1Ba0E+z17pPf0vzL2wUig/pKUCPohr2TxHshW8W3kKvD5p373Y4Zi9T0eMPepDdz3CWbU9RtLhPdvtXD4arnS9m6ArPummrjzN/kY+ddaNvuEmEz4AcEu+VLKdPVX7ZD39izu+paQtvU0/Dz0+cBS+0HMKPpelnb2ZOSO+aUS5u+9sjzzQdPu9RnPaPRg0uj22zcm93g/MPaI0sr5sQxY+jkTiPl/dEb4xpIw9OLqYPlrglL022Jw+cHVbvU1YW76P0ss9Y0LUva6dCj1hCIQ9u+WKvgi0sT695CO8dbJDvvLRTL0p+qs8kkUUPfplIb55Z548pHBaPscgAL5XI4g+5GD7Pa081b2ETRe+LMtpvRa0R78ciJO/HyKRvur/gzzdi6k9K+V9PijF5D3KHxI8T0bTPh8N3j5bLg4+28gXvi87Vz6/y389roRNvfG2hT9DvYQ9Me5FvfdLubzm+4s9mngJPvrSLj7EemI94ETfOxeXrbvWNU6+Xyo3P0mtN77q19o8zqB0Pg3zgr7FIk0+YCMPv2MdTTzJ1QY9kgQDvv4+9T0WYYo8vVkaviajY74z07q9EtgVvZR70juQJyc9APvKPGxRLD6tIqC+/w6HPiGU8D4KZZu9KTGBPdg1Mjw6l5w9URbTvpbSib6vMm296YSBOwwlETyOGOk9ANPBPAlbKL9eQkC9YvAtvCXEJj5JSWE9yzCxPbGvjj07wgO/+SdSPnJRUr/+wwW/u7gsvt/wOb0fBxo9PQvIvAUE4D0PS/G9/HhCPtmdOz6fGug9kN4cvmtIJb0O8Pa9ifKYvXEQKL3+h2s+euFXvA==', 'data_offsets': [64512, 73728], 'dtype': 'F32', 'filtered_tensor': 'model.layers.14.attention_input.query', 'mapped_name': 'blk.14.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7548c4cfae89e2524cf9ed535976b91aefd7409f9d283c094c67fd19942feecd', 'source_tensor': 'model.llm.attn_res.attn_queries.13'}, 'attn_14': {'absolute_start': 222144, 'base64': 'rm2XvD1+Zzzyv5M9E6hbvvEUib0mUde+tBA8PXl2Rb4V8+m9ALSJPI9uqj7H3VU+uSIUvQTFyLvgvQ66ec0YvkIiEj5gfwC+e4UdvedWAj3oHxE+BtLAPbVpbr2J2HY+zFghvQhzwz1d5is9Eqfzvd8hyz66IG0+BbYHvD//Lb1+SrE8cuZzvXkvQ71AcjQ+frjgPgv0Qj5Ta44+7Rh4vSqLET73SXW+/7oUPjV3mD6T3IS+GN2uPd7ZNr3FV2M99WTEPmh68b130489DnervWBf47z0+tu96C+gvamZBL4c/LI8EoAvP/ABRr0bHiw9anZ0vUTdFL5ExBi9mCGQviyQjb1s39y8wcydvVkNqr5NAYk9LpVNPRvpmT6/8Tw9JQEvvkv6L7/YGGo98zuyPW+gkTxPqrO+vu5bvmjDKb479Gc92Tkgv4Ze4b1at0w/SSR3PmEXbj202qq9hfuVPFqPQ71RCS++m/ekvctAgb1Zsz89riZMPQsX7j2VP5U7EarAvZ8+oD72V7A+R/OrPckn5j2S5MQ9hTEQPnMWt70J0m0/NmHmPQ8I6T27Cx68HLMFPsdDq70JX2G+k9sevS8ueT5PjRM9sVzwuyopyT1G3Go+OdeMPgkgyD1e8l2+Me/QvszAJT56wRy+PQeYPK8XZLxf62W+WY1ovUS297s7dqe+DxLrPTTzlb0+sxe+5nm2PN+Sp70/zi6+OhTYPv/+Rj1YQR+9TEk2vn7b6L69Iy88diq3Prf5kr3ezc2+sDglPqitNb5ZOec+fQuRO0K9773w2q69PNYhvnx32j3zPG8+2BCwvT41vD6f9v28z6O4vLlfmrzWQDI+TRcCPuAtUb7RwC8+rnVuPfmwAr62QxQ+qf+kPltWOr0axXo7Q3NsvfZ3Mb5JvYu/jibFvvlZEj6bvBc9ej+ZPukY5z2OO8i9CiOFPpvKjr4l/Tc+OK0MvutH4D3Y3qI98hn1vVk7iz/sc1y+SnBnvdqjPLzVrT2+5pqjPX2dPD5OaSY838kgvhayzjx2bKe+HTIIPs2wxb0IVZQ8KOgCPtKduL1ybu0+/UPSvjLPyjydDSy9ZcQpvjc8lj769rg9rB71vM6tAr1Ysve9FLrBPMOYVr1atWY+jaXEPFT4Rj5jpBC+XV8lPhqa7b27Zyu+Gmj2Pf2NyD0ffqc9Ns3Evskso75Eiqs9NpHWvf2X2L3+NXm9IlpQvcOXIr+zmKe96bMIPn9SDT7n0BQ++3xYPkPOq77QSAG9oVa4OWa3sr/bhdG+/gBrvXxaTr4Q/JI9eOvIvR0w6T3mUwY8ofukPgMcVD42tTw+EDg+vsIWxb2lw5o9rjwKPUr/8j09038+0qgbPQ==', 'data_offsets': [73728, 82944], 'dtype': 'F32', 'filtered_tensor': 'model.layers.15.attention_input.query', 'mapped_name': 'blk.15.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5eb9bf90dab2ce6760bfd133d387eb4e22bf91be06347e2b944e89e51503ed55', 'source_tensor': 'model.llm.attn_res.attn_queries.14'}, 'attn_15': {'absolute_start': 231360, 'base64': 'ygGLPXQ5Yj4ICMo944NevXGZn7zP5s69WQkvvgj2jb4Z16c7iyayvTzckD6+fbe8CHfhPN1a1rypqQ4+e1yKPki8kr3PoUq+NDeXvegI0j3DNDw+ChH2vBe0TD2p0Ke+yeG3Pvunkj7x5Ka93lKlvYKs1T6MdXw+npxyPXotTb2AQ6q+UeCdvbPmi72Ea60+YdIPPys/5LuHVIs+xOB+vhTdaT69OCe/yb32vITqB76KlQG++KuxPUqF+LzfCTg9Lfq3Pnz6Ar4e8Yw9f7KovdsW9z0oswG+6RmMvuwMb77pkJq96IO+P3Xl8T3RG529zokaPcumNb3tBo+9BAbSPT5pmr6u7rK9keroOwagr77HNQ+9edy8vXoBwj6xTMa8Ebe/vdjYHTsGw1M+kRWUvSmhozykNYq+UwR+vun3W75DeoO+Yz33vm/LEr6W2V49xVW9PZjtZT7hNbq8GhTMvBNwz7234Z2+dzG+O+q1Rr+vsF69TjiQPOt0ij5hr8m9qJpOvQVun70MUfQ8/0MiPl+pgr25cI0+fuT6vZ+DkL1a8/o+RW1QPotJCj47Aj4+fHqnvIpiST0jQM48DBhGPXuRgD7AeDQ9tm0YvhO1or7k70Q+CnMtPpeaZD2E5aK9DkylvXGvozywGtO9VOXpvSGoOz4IzPq+8ZMQPsaPBT5xtf++mWPGvaklUz1axNO+eTnmvZ7t+b3tuCK+DtN/PlEduLsiYSG9IjyyPSqHHb++7Jc+NFkdP22K071xIAe/GJBKPkkA37x4ab8+xbdRPgbabr4QRZa9EVS5vb5VsT0vex8+4vDDPWNKrz2viRU+g+COPrcUAL3im1+7lb0nPghiWj7BiKy+DtYFve2KwDxveqQ9iGsNP3+Bmz2qNOc9WwFhvrUVxD1QndO+9ue1vhjA2jxLxc68ZVjEPSS4QTwkMFi+yBwEPhaRur7wZPA9ye+ZPtM9LL7Bblw+CoZ+vWoFCT8IXZm+w4WPvh5SEr1MYo6+Z3qDPkaPlT2x6SC9DYANvjYkMz5WvMw9SWrUvkZe/L02I+S9dPGkvbFOkL2HIco+Oqx9vx9qXb6uqp29QeRwvqhwBT+qMpm+YFm8PIxJHT4bGdM8eEkOPtaGm75zEde9yTAWvaUj0D3qCLI+C3S8PVVIrb718569A/4BPqQiND6ebfA8GsVXPZlAir6OT4A9sP5BvlkXCr7yGvW9QJf/OpQS477O6nQ95rzbPpCPuT7j5+Y8Vvp8Pr6TOb5V8jc/xCyXvuUFkr409029MVuvvmLC/DsFy1k8o7i4Pc2TgD7gR3o9GpVyPlPxGj7u4zs+/KxCvslUGb2QlJg+C8BGPhD6iz2dmhK+wEXnPQ==', 'data_offsets': [82944, 92160], 'dtype': 'F32', 'filtered_tensor': 'model.layers.16.attention_input.query', 'mapped_name': 'blk.16.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7eae3148f99efaf202db64fb5a7294fa0dbb284ddb345279def4abaee653a823', 'source_tensor': 'model.llm.attn_res.attn_queries.15'}, 'attn_16': {'absolute_start': 240576, 'base64': 'j0urPMX4MT7SBHa919vfvIwFoL6LMwg/2VVkvau/XLyeFeM9J9aFvKIs2Ty6J1E+tLkNvv+Rnb33ap0+PNbuPhcCV77FFWS+rKcFPiWEiz5wke09xGXOPe/KUL4egoI+3MK1vY+GBD+LhZK+W2/fPlvfDz883Yk+tRAGvlkFwD6xWC8+ZVy9vL9xAz+KK64+dyJWP9RZCb7UDoK+OCkHvXI9hL3Y2Re/9UPAPcbTL7570u+8YVt0vcojM771rIy9990OPr5koz7PBYa+IX64vT/NnD29S4Q+QW5LvlyGfb7KKSm9cYMYPuea7z1XAeu+l8ZFPicLUD+b/lE8OIojv5PLh755mMW9RUuCPvjt671YL9i+S+htPSgyT77VKIm+fL/DvYVagj6nXAY8HJ2tPsGkrz7NvOK+C1sRv6VN0D6kbvy+v2IGv0nYKzyPVWk/5ds7PgiWh76mOwo9ugGQvFKrYb41xea+JtRoPPLC+z0RRxS+RMwlPcegZj2BIyu+2riIvd2CUDtjrBO+O9mCPk6BF75HFWw+YCmBvkm57r44efA+FbGWPRrloT73sni9dUsBvSK3UzwZkee+HxWauj9gAD6Lvwk+g12NPNiY/77FmUi+7a9RPk0YVz4RzFe+f8E9vtmXBr50rIa+86ZePbMchz41m7W9kLuAvZ2oG76hXpG+imR+vh0YQT5D3NG9Q3QLvtY/f74kgsG+sbRgPnLcNj5b5Dq+VPQKvhCnxr4cGtM+hq+ZP38Xtb7ghha/z8VSPIFVST5wIgA/rbifPb/zn74lZyO+iI0lPvaEwb0AChm8ybX3ver/8D57+S09r7bbPScZiz0ZyNU+kyOLPtp6xb1bpA0+aGbXvaqt3T25QYg+mRRIvobCIT2aqlm+3cK4u9IjHL9R7+++3D8qvtPmeb2VPGK+MTqePpoHq74Teh2++cuuvfQsCL8OXyo+JuFVPl+rDD7eLM8+OUH4vMLoCD+pRwK+TKx0vgC7db1BSAi+PkQMPmFumD2lmTW9B0bdu8Lldj0o6wc9z3oBv6Ac1b2HQc6+KXuCvjFwer7QCd4+FJ67vsLMjb4EWHC+BLrVvhvnET91RrU9lAiDPr5NHL8cdvI9WjrwPUr+Nz672bQ95esiPh9A+T3o1mO6uImzvBgzk75/9yu+6o15vinN3Lz1bgw+QThyvdRCnb4ghng9SKZsPX4Icr6TKsw9zdGlPfVqA78Ywm6+fKRRPopSpD5wW8M71ulsPosCGT6BWFK95541vilXir+JRQM+CzkJPxFYur2xvQe/nIt4PhkqED4vlCe+9XWoPXH0/r2SPls+OAz1Pb3vBz28+jY+mYQ0vpig8LvFi+O9ZPCCvg==', 'data_offsets': [92160, 119808], 'dtype': 'F32', 'filtered_tensor': 'model.layers.17.attention_input.query', 'mapped_name': 'blk.17.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': '74af53f72ebf03f6bb8820cf605141c8413c5853553d8f083b7e6caa3eaffb94', 'source_tensor': 'model.llm.attn_res.attn_queries.16'}, 'attn_17': {'absolute_start': 268224, 'base64': '46Mcvh1Ky74t6wY+y/CZPlY7D74o5mK+ZMQ1Pqd0wj2oOZa+Y/UYPWcyg74I4Q+9ZNvOvGnPBL7qyaw9yhOGvqCf9T41wN69rC8UvsEiMr7ls7A9zrBuvrvfuD26MfU+oyCsvtbzRD4qAoS+qJ4qvoA4ST4+ooK86K/GvqoUN77OoBM+tG6UPmaoyD7sOKW+Nt6KPgjHjb5Hhwy+pEOzvsR1B7/7A7Q+z1QUvygtFD6KzIA9EFvdvUnxQL5WWnE8XXiaPsB7tT7RKtm9iL3cPuu8Tr6/Zw4+0H6+PQOnzDs12Si+qV0DPgisLL6plQC9Bh81vgEBPD+Hh8Y9gmiUvy+hFL2WQdq9Y9yWPJX+Rb4qtjK+tv6nvnhISb+n2TM9tNldvPMGM7/k6so93N2YvWiZWb1fzqS98G2nvTIA+D0/JJK+LZFbv+TL0z3g6YG+XFeuPus75jwsKVE+dN4JvmdUSj7xYuW+sd8nvvhIiL6dHQs+LBD1PaQyIr8/Mua+FdipPjP6UD8Mc/++S+DbPp6EAr0ncci5bpxYvDEwkj0yJic8E55pPHkkGj7EN4y+U8QGPorEBr5ryhK/8In7PGrAy730C0i+a0pkvnelBr/6cMc9JAgevDPIQz0FItw+/ac5v78qSz6Xk669Nb8IPnaaoz5/a1O+0XwFPgCQEL8uF2C+htIXvlFzsz0FA/69l5EtPpwJ/rwsS06+njj4PqbWjD71Dwe/Y9GjvarRjD01zns+zrE4P5fRrr2n78o/4MaRPbTgRr7+oWI8tUOIPhkvKT195BU+w2cOPjtBeL7m+pc9raxxv7exIT+t+JQ+cwiWvm8ApT68GYo9tbsCPjcTeL7fL7M9uxdEPjJcwj2uqaq98XsbP/0IuDzH7eS+kFvXPeSW1r9z4C++em0mvqVR3D6vFp6+xnS6Pjl1/LyZbYm98amLPU/VAT09UT8+5V6APbm28Dx4oDw+xxtZPfRbJz9kBny8siAhPYjctT39XeQ+e4+gPa7Vlz6b3DM+0JpDvXE2or4SWe68XM0hP/UABj4XEw6+c4poPiuFiL6MmIa9p0z7vqgA+j2YwLG9E7FvvssQ+T6+zAi/inFsPYt2H79z17U++I2QPufjSr3WO+O7jyA+vlbi0Lz2AuQ+ycsXPs60UD/POS6+KDfxPX+BG7+yQ+e9Jt4Gvx9sXr5/KDA+DrSPPqUqYD6koAG+KdQgPSMRxb7QaUK+ZpYdPqUcDD9png0+cHnwPsMwBDvz6Py+7OThPvmPP7/YpBO+gvonvEUBwLvc1M++XFTXPi1jwjuVchI9oOjIPmMpSD7ovgU/DCEkvsAU6b7L17i93u6Nvsq+Vb56sQI/8w7EvA==', 'data_offsets': [119808, 129024], 'dtype': 'F32', 'filtered_tensor': 'model.layers.18.attention_input.query', 'mapped_name': 'blk.18.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '06aba318a207f685b273a01df8c945d7d202a9cc6ad9686250916a5a6344bba6', 'source_tensor': 'model.llm.attn_res.attn_queries.17'}, 'attn_18': {'absolute_start': 277440, 'base64': 'c/HpPYAsi76xWRo+KCe2PX/ba7+BE5q+oAsJPY6dK72e6Qk9NtnTPkTs7rtkN/m90ZbWvX+uTL3B+JQ9aDEtPoVCNT5shAO+PoDjvppVprxbboA+/j0EvqAHSz4OL7E9AbEPvfnuQL7FzjO+Th+APGiMTD6Fyiw9hcTAvgK0QL4Irte8Ozy4vuf2bT0RY0I+LVBbvsLN173UQDO+oIwiv5E+Tbyv7M88VPcqPnGh0z4IlRO/3Lyive+njr1A7KW+TU7lPqVzsL2P5gS+/D0WPjNByL5q/0+8jpLCvqM0WL50OMM8OUdlP5A6jD7OL4u+1gMNvgHehruwRlq+smSkvoeZVD3sduq9D/O8vm9ysb0SOc++b/whvtHE/b73VYQ+ckI9v/9Z9r4cYfo+XLVAvqs/jD0PUxi9XXPNvh5+hz58XjO+Wc9Xv2JyVT4I3gw/jIe8PXcDwD1TWhI+3Ukqu8Ynq76Lcta9HK6gPlStAr+R07e9XQB7PfGSm73q/v++D7GGPlEctj7cNbg+AZRevimklr3h/aw+cxgzvnRBjz46w7c+UWVRPcbU1j46/5K83Bx3Pq5OJz0AmBK+z6c/vgJV0TxKY0i+HlzovoKz+77P68C8PfegPTf5Fz9zJ0I9szs7vvNXYjzAdMS9kzFqvuzu4T7vVOG+5cDTPm6YEb10yr49jNOCPkWEGT7bV7Q+bSC9PuibuL4E7c697Of0PpAHHT5LAS2+6gvXvtJLST4/6JQ+ee6MP0BJur5iqBA+eyMBv03q9z0rXQe9g930PhKOlz5GZ4O+L/VJPpvyHz581Tu+BFSzPuEw+D7Rvwk98/8WviHjwD6Ckws/3HS4Oy53Kb9Nzt27bDAvvuguwbxEIiO+AoN1P7Y+N7xPeyG+aKQOvkqlqb5YMU699G2tvY8UrD1hZae+8P2tPoyubrw8yky9nwLuPopvJL8I1j6+K0E4vvbpx73O01U+lNErvajvTD8y4j8+okqWvnO5zjw9flU91dNgPtl7kj6pox4+sbpLPhwjs75SDo++LJtLP+Hc5rw1Ur6+0BmkPtTW3L1WRZY+esYvv2NOoD6YToW84oQVu4LJA748dMu+ahw1Pl3Mf727Rps+hQ+mPmpwLrxzJAS9Cr9uPdVhrr4TSUU+nTkxvkV2jz6rfeW9vN2Fvu1S/77Ofmk+pVETv4pFy75D5k890iV6POnbAz49KUk+FobIvXmXJ74uSoW+cbb7Pbo+Ab5RdsA+6JQmvgP/j74EFfm9yQ3RO63T174n1KY9MvU2Pscrpb083aa+0jBdPh07075FyTA+8taJPh+d/D3yuAE/wDCEPr4LUL531tu+egG9vVE8Zr2OHmA+tqBoPg==', 'data_offsets': [129024, 138240], 'dtype': 'F32', 'filtered_tensor': 'model.layers.19.attention_input.query', 'mapped_name': 'blk.19.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '61f7024df3e42de9a72017de1925121849bbdf8b1d3f9d0bac58996948cb0db8', 'source_tensor': 'model.llm.attn_res.attn_queries.18'}, 'attn_19': {'absolute_start': 286656, 'base64': 'nuPxvmGOgDy5cm4+YR6IvG4BjL3Yfx+/Gp6zvR2Aqrwmsv2+8mUSP6bjNj24bIu9X+JXPewTXr4tRdK9TQyEvZxGFT59oQk/sYHsvsOt6b3pM9E+xAbRvlDlizxII1U+f7v9vjLtlT3XX+C+XW0Lvp/qBz94Lgk/WmirvWmD+z6gHR0+B6hSvTu3SD4g6uE+qFqAPo4eA75llM++qRqKPA2ISD5U60K+OpZvvospfL5Cx5S+H5TNvFXg2LwBNCQ+eaQXPwYLgryJQPu+EgOyPfdj6b5RCQC+UAeRPEPvGz6zXxY9qvWDPkUhfb5tTKA9TQm4PUy1gD7WfiQ9lRVPvjTaT76og1G+7XToPt/gMrz/Wru9OU7kviscVb8QyaU+ZecMv3H0Er8iJwS9B2NjvtKRRD4qk66+FhjZvj4UQr7Uc4q+lho5vzwWlb47MzU+YssBP5XPJz1Huz+8m9SSvQxiRr0Wkne+gsuSPTTNDr9CWwQ+rZrIPVQpxz3XnCS++bQrvvaVhL2IvbS+6B0OPhBXdr5OVzM+qyxqvcBRLT0cSJs+iVgcvhpWOT7vdQ++RAxevnv6Fb2LOw2/wNcsPqPtxD3ZxxC/8GsUvl+2nr5sva0+0k+wPSDoh77iLZY+qURkvpAEBz+jbf49lv0NvngRcz1mPDa/FX2VPjCMdb5Rb5c+U4UuvaOAhT7a5Lm+WxSLPahow76EyvC+qnc6P2z3lTy83jS+ilkTvwffJD4BCL8+k5knP41neT4AE8o9eE0AP2dsgj30VMY+rBXLPgrhqj7/4Q0/Np37PbPOZr41m2e+c6HNvm4YwT6g9Sc+RTvkvPmGt7ymlC+9eT/PPlkevz5g0bY8+pVIv3FRJD5Kzkc9lTmsPlykar6h3NK+zOW4vqYZQ76x5DK/utMTvnZYEz4SpA2/osqiPSgKar5h0/u+3c2OPgAoiT7vL2M+QBtJvRERgj4r7hs9Xi0HPHu0Dz+rNpA9fd+PvvEGoD4i+Li+AHGwPr5QHj6huT28RxaVPmtpJL6lzoq92JAsP7lskDy36qe+ErqvPp7RYz1cMPu9T/2iv+0cjz5tXaO9itIDvrueyr5ZKr698/92Pny8c7t+5CM+b5ipPcefN733wXI9fbyVPSVSCz5tngg+Z7bkPam9gj6uquG+EKHzPjR8FL4IBuO88q6KvqqjrbwsTBu+JBwvPi7mUb60zAy+v3nHPqPWHb+5uls+0fONPhILWr51vJG8cIxrPij7Bb+dOci+yhpmPmWBC78fmRw/Nougvu4lTj7lDC6+LvNWPkE+ir7ZUgi+n/TGvRjsD7+Fgvw9hEbzvW/GZLtkIgG+bVLXPmAHrD64Ezu+zVgsvg==', 'data_offsets': [138240, 147456], 'dtype': 'F32', 'filtered_tensor': 'model.layers.20.attention_input.query', 'mapped_name': 'blk.20.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7622c3312e59c4b39c1d48b7f38bfb730df46b384aac7a6b8ed869bf305365be', 'source_tensor': 'model.llm.attn_res.attn_queries.19'}, 'attn_20': {'absolute_start': 305088, 'base64': 'aoYvve13mj23Dtu9RMvDvb2PDr7N24a+MdwTPakl872N3nS+jN26upwe1j63Zz++pnk1PW/t6T2N/MU9ztTnPV6BFb5Qkks+wB0dPVF86b1DhZ0+Ookbvkbm/D77Hiy/xKCdvTP0Xz7nYAm/uGK4vTcbEj8pbkO+kBQcPHVTqD46ah2+GP89Pfssur0+tbo/nn/hPgCsIz4L5BQ+YgOIPbnCXj7w6lO/LvdHPbK+IT3xms6+4AZcvSS0lb6TWbE9SbFmPte3m77hBxG/ea4uvrHnPL1eLh89O2KmPS6x+77sCH+9kz8vP8RiS73OgDq+YsagPGLqfT78L5M+sLDrPglOt74cfMG+zCGrvQ9JwL7F5SE+SoCfvmEXeb7Ur1S8bD0NvzVFSTyPKuo+JrOHvcV01rwOs1y+Ze3nvtE9sr7Rbvy+4aK2virDCj4LzlU+LdHRPsCytj4VZLs9qqcavuwwur4lMSe/1oCRvVT9Eb9nc5E93lpkPnGwWj5l/Ui9adLFPYlnA79yZVo+o60NPpWHPb7FfaQ+ibGRvv02Z75PNp29aZqYPd7fWr7Rcn6+gIYGPnd1PL4T3L89vb+tviRXA7zfaLI8LLfmvRdtmb6sW24+w6/fvQ4wPb1Qsh8+zXp2PUwlVT7Ergc+o9Lauk0JmD4Sl8i+LJ+IPjkSLT4+J6s+tQhEvgvsjz6GNSm/Vi+WPnmUdD6SXuO9Gp61Pusc070yfT08kFwmvh69Qz5rej0/3BePP1rWBz0FaLE+cVYMvfYQibxsptQ+LkXLPuOIxj73geC9YPVFPth0Nz7FDo++Rt62PY2ilD6EJz+++SfxPtPh7z1bwSM9mjblPk2Icz7GZsS9eZ9tvf6MIr5SOFW/Xm4DP+m7ez/+Ogq7gi8+vjXSkL0GJqC+oer4Ow9rIbsvYI8+fk6WvtytCz6vfC++4TscPnt2hr6+dHk+Qzg9PgOGbr7nkxO9aiHfvXas6j74Psm+m0DjvtP6Ar7TvsS+jYqCvXzqOD8aGBu+0a2XvouY+TwQWps9PcAjv2qaeD5eVJu9tsjuvYMQYL4xzt+9lRAawFNbUz62d4M+63o3vnB+LDu8/hC/Z4NSPhUWrD5Jh4U+xWG4PjK98b6DSjs+WiAkvs30Mj7F4bE+69B0PSiQZL5zsTK980+ePvvLeb3cIFC+EqwqPTDb977NYpu+JFamPoBQNr32E7a+sWJ2PtXxrL7cMio8rJcDPsvHPj5MlBW+UhC8Phl3C7+4LsU++F0zvpewar/Hf0c/6vM3vvmFaD3mAH2+X2bbPbGVIT2j4Ke94lxovgZT8D6ZAXC9kHzSvuFXsL5xXDQ+nf4puyVTiD3JlP69xY5mvg==', 'data_offsets': [156672, 165888], 'dtype': 'F32', 'filtered_tensor': 'model.layers.21.attention_input.query', 'mapped_name': 'blk.21.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '115341db372050eb398875096f398c6f08cc5b83a92138c8e9cee1cd1503ea61', 'source_tensor': 'model.llm.attn_res.attn_queries.20'}, 'attn_21': {'absolute_start': 314304, 'base64': 'PvT+vYeIgT5k1Q2/7nRYviWelb6ubJ++Bqhnvj1rFr4P95W8SkdcvmgjnT4e6J49ZIJRvXbLgLwSTg28HLpLvpJieD0AKSG+Fgg9PqvL6700mmk9U/y7vTiP8T7Kpvm+W0oMvIwqOz6Tye++iSamvnWLxD4HOPK98RUMvndh/T7iDgS+SQIOPYuEjr3ngqE/DsQtvt5X5j3u7xQ+jdgavixZRz5IqBE+WaaSPsR35j1jRNq+z08dvUPUszvQjVQ9I1RLPm+cE75okR+/EpKyvvD1FL5Shim9ZR2VvRf0ur7JOqU+kjRsP7Z/xDvZYqg94BCDPFzJlT4Kk629TiPMPimLrr1sFNS+1UVMPXRkir177oQ9fbY7OfTDub0xL/y+rMu1vvrT8T1wntc9jU3ZvnCIYD7JEj2+EXd7vloLu74w5/++wl0Zv4bP8T3V364+QH2DPcuIqD6qiiY+D3eIvjGVz749DQ2/B1RHPuesl76rbJu9r8eDPsPIVD0eFPe+ViVdPeifar75los+L/yVPraJwr4JIwk/GawEv04elT1AD6O9xCqqvRyIuz01zay9QkmYvQEKJL64Hau86HXZPa3+Ir7skR6+qhHYPjOR372I64I+2VaGPvWRID7Xp8y9Ckm4PdxyVzuKS6U9OlpkPc8/NjyRIJI9B79oPgnJpD4mqxg/Ao4pvnvNLz4CefK9AH6Ivo1rPD5uHji+sRgmP/0SdL749Wy9IdEUv1I5hr0ntCo/cCE1P94zmzt0jiQ+5gZovkunJz6ImAy8TAAwPrWhvrx/2rc+crycPsrqML559pe+o1Yxvk6kfr2zKj2+6NAwPyy6Yz4deQe9E1XhPT7OWD5ZyA6+McglvrZzsT5R1T8+/250PvqxHz9Jv2K+qhZCPXzbH75vSPk83hk5vW6GCD7SUAq+/eZLPlJpzT7BB3s8GKO8PgbQiL5JcF0+/kMqvmmZor4rE+A92hyEvqlb1D4ZTyW+b774vnAVy73CmMy+CQqrvOPE9j6Q5fA99fEzvD5Sf70N2X4+gu1UPzavCD/TTBO+AWnlvt9Xgr1D8ic+X/O1v+6OkLxm6Z8+HI9nPfjs/7s6opm+xtXhO9r3Oj014pu8EWjKPmBWAr/HtJu9/146vnUHwT1uHKO9VlsqPkn94D3zNZ6+nCxjPl3sfr0uHtk8nwMgvtftC7/y8SC+HJNVvuYQS71dtJK9PciaPpdkBb6CIqA+a0+cPj8rGj5W55G+C2zUPrYsB78ksck93MyHvgfqvb7bzjc/gDVKvvaac747rsu+1kgyvTAKeb6tNz++OzkDvodmAL7acaw+bHVnPlAnYb3Q0b++rAczPvH+CT0CiwG+Mhsnvg==', 'data_offsets': [165888, 175104], 'dtype': 'F32', 'filtered_tensor': 'model.layers.22.attention_input.query', 'mapped_name': 'blk.22.attn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '71677b80ed67457c2de33c65d86596f40b6c2cf540a7a768b515163c5d5f93aa', 'source_tensor': 'model.llm.attn_res.attn_queries.21'}, 'attn_22': {'absolute_start': 323520, 'base64': 'b8hqvu0alj5jXzk+53VrvuUYrL7AMNU+lcR9PiuuOT64h4e+yzW7PuZkjr6hBLK8NUIcvpeunb6RrU4+EQRou70BDb63hJC+9sYKPvfIlT318tk+SLB5Pejhhr7XJtc+hWP5PR9iwj549ZO+wg1RvcxGAz+cjl2+wSJsvW99sD6S8qk+9A9ROxog4z6MXFo/iGFdPvj3wz7jQMq95yxyPfB/ib4ekgI/yhv6vKdED798wA+95cdvvs0pVz3ZZFK+cHe1PiigAD4mIi69vxRsvhYeHD6Z+5E9c6AVPg/Fj76uKES+HybavoqrUL4JAFa+FkluPt/TbT9ghdU9v17PvuIEKD43eAU+PdsEP7QgzD1PcFm+yNUIPSvm6L4Tt6o9LGRivvNszT4lYam+ctOkPqlZbT4SMHm93z/gvvRo+bk0e/q+oveOvpEOCb5Theg+p6iYPYHrxj05SIe+XqGYPdntVr4bnKm+KXuiPU56375Ay4A8HrlRvTUOtD03zAm+o0wWvhK6bb27q1c+ib47PhVwT74mtCi9mlynvhfsfr4CmBq+llnDvof5Uz44oDa9pOa+vjcKUD7Nw6G+iqDiPS8pGT6QO6W+I6S0PUoceb+3Dz++VgkKvUMEDD2n44C+lwVjvs243b0hhgm/2xblvZaudD1dldY9ISmzvv6a4D1h6yg7e69qvueGPD1kxOE+JTO1vbljCT5ZLlO8tu5EPzJRBT3mvea9P/oFPxWXw70JNSw+T4NRPtBBkz3eBCM+Lr1Fvjdsjz3JBzM/iZSOPknEPL8b+ga+c4Q9PgRlAj6SVxe+Rw0/vy2UzT5ndaW+7pyUPj4nMj5Pxb09A2AVP8IrTL5KY+w+yo79vk31dz52gOA9W8Yvv3/hQDwnS3M9Em6tPsZTiL/3oCy/K0yKvs/IDj41RVK+5rLTPqcZTr9am7M8I1jCvrgfGr+acIw97K9KPll1XD3coaw+wuf+vJENWj/yocM9FVfhPQlYCr5dnTi+21IUPjh28b08/B89oKs8PBVoW76fEoS+J0Jgv8dtO77ZZr++eLv7PaSid76mv6k+9IJNvx49HT4GcTG+yswKv4tror5EPgE+KS86Po5j3jw9y9s96HXpPq4pArw8YS0+vdmdPoRVoz3N6EO9YiM6PubjnD4GR449l5z4PbQ1Jby8zpE9lW36PI8HSL6BWl0+PpPLPuSqsr5Hp4k79iOPPqaeQr7tdzY+51doPtZ2DL9JrRo9RrfwPu6xqD2P2Im+71ETP3o0tr44NJg/gBRfPhWFQb5AuqK+aZC1vYnYDDxf8Ii+kjPuvXpKv74eaZ0+ErMEvq92u71QrhU/txWcPqoijz5iIow+By8Ovw==', 'data_offsets': [175104, 202752], 'dtype': 'F32', 'filtered_tensor': 'model.layers.23.attention_input.query', 'mapped_name': 'blk.23.attn_res_query.weight', 'shape': [3, 2304], 'slice_bytes': 1024, 'sha256': 'bedc59e9b9a641a72a446d7e2127df27bd3eed7ae34cf2cf0a8bee6a1e98cfff', 'source_tensor': 'model.llm.attn_res.attn_queries.22'}, 'mlp_00': {'absolute_start': 434112, 'base64': 'KWCOPUiwcj2hr/u9ni/GPermtb1wZ0A+ZeycPA/KBr3hsJe9CEurvlmAsDzx6SU9MKukPp5OIjzapL69HxpAvbWaOj7qJ5q9dG5HPdSFFz7pjuO9JHD3PQ7PUD4yT4Q76bAPPqhK8rx+t0e+DnRdvodS071/DrW9h3mdvV8rpL3WJ+m8dCULPguYNr5Ddae83rI7vZBrpjxk3jW+eFyKPoRgBz4Lwyi+bX6aPe9n+7wpyiA+ZoErPjXmGD54X5k5ysIqvXL10D1zycM9FNt7vtJAlT2K0Gg8ffL4PZyoKr44mXi9497XvkHFID7iszw9qDWdPZK47rwquye+1c2JPgW4aj6JHLE9NYSPPpzCBT6V/y49FC2Wvbca8zsT8GO+yCq9vdtZ+ry1JA49KSmMPYRSqT3Hlkk9DDVevKG8eL01HJ2+aSjavq8d/Ly0Viw9wpWvvVB1ez3xUBY+2mjIvAX8Eb5Dlqq8gXQVvlLgQr//+828r6KMPuCnAbyrB+M95Izivi3aLr20sdI9x+2XO8rm+j3UnjE9IpTfvpbyAD6pSfM9c0JIPnf/jDy7VyE+MB9wvYipTj6FFzk9akjbvYfdSj4sTgu+oHKYPdSU/jzWVda6Q+kXvshxVT7ULyq9WAfOPsrn2D0QDla+rG9ovgHymL2kfTM+XE41Pnf8Tr2ZIIO+flrcPB9za7zQQv891y4hvXyx9L1cCW+9k+oWvQG9gL2xr1E8rwMMPkmBab2hcgI+PV0GPkRbkrxeE7q9OXuXPWmGtz1dAW69/cXePceCer5ZeFC+6AOnPVFr8b3xKbU9xA+fvozmjD2Uc+I79EqQPb3IIb0Gg0m9ZCexPa4UQT1ibQq9KsN0vmokbz0JvJw9FgLfPCQHej7xzQQ9YcqRPK9+Bj4SD0K9iv0aPHAb4D3XeK096yosPkEkvD4XJem9M144PaM/RD3YYgm+i46VPW0o/b1Kv3I8sf/KPsWoub2RZRU+XgcAP0LhAj6on/S9RqeLPcR8gL7Mx8+9nLrvvXF5gb0iy9U9SghkvuEoqL2oAbq+gZJBPaDHPD46jCW+4UzHPufqqT0lBUG8il1BPsPsxT7Bv6I+XXLZve2qPT9EigC9h58kvvGd9L0OYAy9PdjYPex+B74Zs4u9fje5ve1AdL7qZic9dPnOvevJYz2tLBU+S/s7PrtdnT1aRxI/QrSnPmGuJ77d+XG9nStQPAMIFT1DgYE9clqJvbiZij0B7sG8a9KKPmdydb46ZsS9+gyPvTvEwD3lCVQ9Ew2tPMC3KL71AFC+6cfaPPbJvT0pqYY9u1KwvWH8eD4kbDY9RHyavH0Evz3OyFM+ZP2GvZCDqr0r4ia+qEjCvg==', 'data_offsets': [285696, 294912], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.0', 'mapped_name': 'blk.0.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a13b0b9fad505fb9fe55d4ee72b2bdb0220f37c083ade5da9093241560fbeacd', 'source_tensor': 'model.llm.attn_res.mlp_queries.0'}, 'mlp_01': {'absolute_start': 443328, 'base64': 'zHvGvUU93Ttdh4G/6zAkvSa17r1FQRS5CA3fu1f8Rz56kAO+iyAMvkP56D3T5Z6+GdiSPsoWm70rbe48r05uu78ieD2Zwom8HX4dPakBOTwJ/J49clVnu1xUtz3iM3w9NucGPpLirb0F2g++KnqwvXGxJL55Mxg9Z6CCvWmukb3C5M44/0wVvdQe+ry8qSW+QvEwvFlqcD2Dwd+8qR6uvvGJqDyfEHq+K+Qlu3PCl7wwc3i97+wsvLO5y7xYfbK9oIKZvYfoHD3arAe+OcbSOjFCJ7wlG909BfaEPSV8Kj59ho49BpTPvTDmqryff7E9AFNNveRPoT2Z3M29yLjavqhHgz1M9Gc9yPcqPvl43z3Q2hU+YT7cvVtShjyCxZO+HFMwPGLexD1kZhY8hFv+PNem0rwcFnW+qt++vINJ5j1CqmS9T+stPS2pmb3lTpq9D6wrPLe3Ib0ze+A9iQ0yPmcaG75AKRO+3LQmPZ2dAb+8pdS9HmcjPogMrz6/2kc+F1fMuTfeTr6iTYs9SmQJPRor570vaDi83s4Uvx4Asjzyj689NMGoPrPOHj9xzkg+cFejvTEd+72KngI86jbsvR9Zpj0Tw5E+NtiWPFA5MT7FaWo8lm+OPSGkOz7i3hU9PklUvldDlb1ObES8bYwAvT/bFj0086Q9ge0aP1Sn1z2zsQG+6mQ0vZOSEDyeb+a9ldQfPYbIKL7Hzcw9kFwHPtk8ubyYJV48TL8KvS9Ni76gEsk89o/dvdzQK7szURs9dscBPQNNkLyjhkK9ztpxPSzSOb1QsDY+cWB1PVm0ZL6a4QU+acE0vt5ylr5MuYC9TnP6vT8dsT2s3GA98nWAPSGp/bwpZJS9TlPgPSrPsryRn9A98dilPbNK7D3imcW9eKlTPRWGTj3dJN49xSDSPEgPOz3AMc69buITPdBCxL2zmg69TLSFvLP3WD2JkMC9fnYXPQL81Ly/SAq9DmhRv+R5CT6s3dE9ggB0Pg0Th75qD6q95Q6ZPMBxKb7txIc8VMmVPfJL9z16av295g8Dv0p/ijpsgyg9G+evPcuBN7033Ds8BMXFPUbX8r1NmkQ9A9UOPaa1WUB0ep4+ouAVvf3awbwLt6a9rxahvHvb9LxNBo+83sQ0PHUhVb65smy9ff7nPWocfL5c6Ws9y6mOO2Az6bwk/Ge9vEigPfraKz0MTEE+1YKlPLnHjjxMo5882dyVPR4plLwUX1A95xOyuwhwlb1e/lk9Zd+PvN4WFr7g8B+7MER0vu461j2YVO29vKAlPXQZTj02wLO9YepzvWMgdr3gH0i9OidkvovG4b3ywtU8Yv8APiV8H70zsTg9pO8KPR9iEr7Heca99IpMvg==', 'data_offsets': [294912, 304128], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.1', 'mapped_name': 'blk.1.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '9c1354319646ae526d76fb4e42b0a76c56eeff01e89bb71f297929e827899e64', 'source_tensor': 'model.llm.attn_res.mlp_queries.1'}, 'mlp_02': {'absolute_start': 544704, 'base64': 'jbIEvX4Mgj2UWyO/q5SuPN5EXb48Z0e+JA3VPR3IvrugIV09CdEAvinjQb2/NPA8OegHPhopNb2eY9c+9LDIPIutS727tMy9huc1PfmEJjywCxE+Ohz/u0ryo73arKG9xcL+vEVCTb7bBza9rDDMPTR2qL12TFO9PhfkveuUr7zvrIy94Gj3Paelhb6jgd++N+lQvcp1gzxLaLK9a2RpvaSV/zvbKli+p9iZvQwVrbx+9vm8kdU2vVF6Nj2LwsC7Obx+vejHIT49vD29ObkyPW6LAL7NMVy9W/FOPqlP/LwGm7W8X3oLPoHATD1iFLk9doSCPshL2TwcE2q9mxAjv3684z38IpC72WLYPU1sybvyCyU+NC/ovKCpIr60k32+MIGYvfNmhD293xM+EXqCvegGw70bB4O9SlUzvqjsEL4ubJo+2RoBPumYn73kcU89GqIvPQVTh72k+Re8dJ5NPq4Vp77Md56+vyerPBBPur/XRuQ9VhQmPG1JEj7lkFk+hLwUPRaYLL232/w9YPQHPCQY4Tym1nc8LEdNvIM8sTq5g6k9hknXPhM44T4/g/a9wjmmPDCvjL0X7kU+sh1+vJ8gcj1eI9s+AC9ovck9Pz4QYlS98MznPNP3rT2kTAC9fOPQviHB8rwfQDW9uZy9vZ/8qD2JS4c9PMOoPvzmlLy+V/S+tuiYvcxAPT4iqqG9pboUu05k7LzW0b69hTMRPBAWRz2ovaa9jHM4PqCo3L5RKqw9pY8SP7TQWjvB3bC9mmkPPh+DSL0XW249KA2uPZC88b3KRS89L6+IvXBigbzj8Dk92KEgvWQivb2UXfu9baW3PpZSgb3UBmU9EWkJPc2TIT7vPce9+7PTPdIQV7zt1s8+Le23PizujjykgG69dSYvvGvl47wUl749PlozPo6TlT02EmO8QFLsPZeorD0TYg87aoOuvR8zmT7S4E88GwgUvaGbWz3mPzI98APivmpSEL5UXeM992ZIPjyzI747B6O9nw8WvKADH71LCfm9W0ZiPR8S1z0Yxq69/+BLv60oLL6jIFE+fu0svSwQQr0lMSm9VQ8uPuzT472Zuh8+mZfePUQAkkDc8sA9SwmAvdsKRb/5kpq8bc+BuzM3vD2rHU49Npm0vSqeijyzuke9AvP9u4pgHL4BfnY+Bd19ucDbDb0QZbM95MVGvF809z34/XE+oUVAPjBjjj32SOq9S549PkWMFr04x389pAcavthioDvNYSM+6qKcPMDfLb7rjKe9+EovvuZLEj4doFa+1Vyavj+YBL2ME5E8JKgSvrRoA74hxmw9HKIXPSo2ir0GyWQ84mH5PVk4jbylyCM9Z03FvGakS74N3BM+My47uw==', 'data_offsets': [396288, 405504], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.2', 'mapped_name': 'blk.2.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '6ee9163b2d6fa6d869364dbe0fae25c0caa4d5c8f18f459cb251d97fd9f9a99b', 'source_tensor': 'model.llm.attn_res.mlp_queries.2'}, 'mlp_03': {'absolute_start': 590784, 'base64': '1CZFPEZ6pD7ObnS+Ia02vHs3Nb5ERCq9woooPoPe67y11p29tYkevkWwLT3fXPC8wEy3PqYylz09y5Y9+VUhPvp4PjyZlr07bhJvPd1/hT1m5EW8HhK0vr70I74P4PQ9waBAPTZyBb4enVA8Vm/Cvfuplr5SwpE83rLdvaPFTbzeF5O73ss9vAYMQzxpkee+Zmb9PLmfkz0/lh08zoBwPEEWHrxhPKG9ipIxO/CPTz3ExIs9aUc7vg5qojyIC7+9O/+hvKFHJT0FT/s8M+8/vozoYL1ayGK8pv3FPRhwFT3D3Da+UJRkvv3PCjwOqgs+QRp1PXGTKT7u9xm9XKq6vpEZqT3rCBq+PEniPdXpnz2+ThQ922tYveJguT1nFno9svJhPYI3cbyNgjO9a051PcsQmL0bD8a9jjrmvcxiQ76ebdS9CrSgvQbvBL6tygi9vuv7PaA7rzzgyB+9PrlNPTBCUL4MYce9304GvkPGa7+ItsA9GX2nvZcSkL1Z2Ig+6b0HPaJnLr4YXfQ9Hx+3PamjYr0b9OI9VOGnPlnYY7nyWai8aCxuPbMqPz+0vWW7b/ePPZDMqr3LqCM+v4StvbDyTz6/NwU+4o5ROvlabb1N+w295ROUu8Ahgj6NJwc+lGLpvk4BpL0LuNG9D68QvosSoD3l+6c8dyQxPgErqD02dB2/f6TgvQH9kD3bB6C9ViBNPkUi9jxMSh+9hMewvZwyWT2Hs6o9NHggO2Yurb7vT2c9Ee80P1vTmT1hS3C97OPTPBL7q70mL/u9mcgCPsRiz71jqnY+0q/3PdjLyb0C6+E8vUkCvlz75L1y5Qk9b1kLPQJsVT2ceuk9pVlZPvRQrb3B5RC9UIF2PD99zbw09A89RK8dPsCgFj4vwIc8P4J8vBXi5zxu8NY9av67PpKOhD0l6uo9otRZPSw9rz6FamQ8EdC4vVEsDDwiKCa+RnoiPQJXHL48WZU9u7idPqtfKr5+6NQ9bsuHPutSs70/UuC8cJmeO4rvJb7xjWO96qSVvHYHLD5Qy7g9nl+Ev22fE74p6F0+EB5ePvpUBb3fyTS+T1SVPlXhpL13hJc9CTylPT0SMED/ska+QvcgO1u6GMBMYXW9u5w+uv0G3bzgZlU94SLYvQMrDb4o13a9Vf4DPsPlCb7Nz5w+i12OPoqYbL3Io2o+9jYnvIWGWz6br3Q+6GaGvZb+oD371sm9/EkIPRBr5L0nYic+2YhCPAfciL3ZpAQ+zOQTPsKExr6YDGS8o2YEvtFIhD6Mrh++A5GUvtFRlj0xEFO9VhLsvKEA170lYJc9J+AnPdHO9r7tDZ09NmKrPXLIczzEcgM8RycSvvztZ73YuBe+duShPg==', 'data_offsets': [442368, 451584], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.3', 'mapped_name': 'blk.3.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fe541965995b594e61bd32542c5b5b2dbc0d04d27d6484438ec79c6cc733c506', 'source_tensor': 'model.llm.attn_res.mlp_queries.3'}, 'mlp_04': {'absolute_start': 600000, 'base64': 'v6RIvotf/z2Cnfq+Skmavec9Ur61GOq9fv/gPezanz2gDQS94iuivpuw0D39y2M8U7ECPy00Tj0x69Y9VGMKPlwMar27uY865JN9vsTO+bv9e8g9yNH3PCN0gr3RZHo+RHs8PiMA57xf65s+UpBevcnzjb1XNUw9wsSbvIyZvzyU2Vs+FdBWva26pTsx9ia/WS2QPucs9LuQQ6q7DFXvvkNA0L15qt+9Hwa/Pdeqpr5VT+o7xOtaPosS7zpyG6S96zygvYAoND0er9a9Yd0vPHNLlT0wCYE8vBNNPb/Q/ry+E6o9AweFvhqdVj7dX109eevFPl2VTL2IXa29N8KZPWubibyAhKu8WKobvVCMJj7q3Qi+0cSPvhjZn75oWuO9G78DPhyyjj0iuro+d14uPs/hYz6ZIBu+G22XvRLgq74pZUU+HX1hvi2q/716Gdo8d2t8PsGOT72jFUE+7K8LPkQLTD2+24u9Cf8zvmTfJb9VZk29oWF1vDHzEr7u2TQ+WvOCPhaVSL5TJGY+iJ5UvufCkz74u7Q6s5UPPhhILD0/vRg+8frAvLfXnD2/pGC9zKF7vd1JZ76RWCq+AeRXvd5gbD6YrMc+auyHvaJyID13Gxe9L202PuizbT7Pt4m9WroRv9NR2r2+GCg96HK3vnnFIT55OQo+5XRUPjzMO77IRxC+vcuWvo11ED7ksj49828Mvs+Kub3mGy++mDF/vXpe5bzokPg9FC5GPt2J4b2RdKU97v5oP+p0/j04f7K92BatPVQLvrwSbYi9tEFWvKT5h71/LAY+1Tw9ujPQyr31opQ+jQP0vX2jhb4Jgw6+HUkXvn2lxr2QoB0+sWvjPYOnT76Etx6+u16JPvgPZbtxmMG8K8DpvvW2j70XOCg+leutPU90qD31oWo9XpiHPjVOhb05quc9bW5cvfqnUz68hFY8cEiqvZaKyz0b6mG75jQKPfIJw7x5uBQ+9n/6PYa0Kj9j0Ig6Diy4vff9qL3liQy+6EJ/u+CGmL4FI/29TB9+PZc4Ub6WHMc9dhW3v5P0TTz9Z7g9G8nuPcQdYL4NKo++1EMcP2y8cr0KDBo9by/ZPYVUKkCLp08+1WnvvYTKXsBRvFq+ScWEvleoIz4Fnmu8c8hTvqRV172bWBG9AnQzvemhuL1fr9Q+Pde4PvD//z0VDVA+PqyIPe4AED6YzOc++JYIPpFYXz1y5lC+OpUXPhyl573Qnk+9xl5hvdgJFL1nfEs+gv6kvHjLwr/3nRC9++IxvrhMsr3vfoA8qfDzvRa8h7zywAK+7rZJvKScIr4eIJi+zI0FPWI1Cb4i9/a8RAv4veTZyr2jFQW/EtUKPaYBHr6WUCA+3m7ZvQ==', 'data_offsets': [451584, 460800], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.4', 'mapped_name': 'blk.4.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5e49a4ef0beb827c56c220bb981358011704b4d11839bc7625c263a11eb4ae97', 'source_tensor': 'model.llm.attn_res.mlp_queries.4'}, 'mlp_05': {'absolute_start': 609216, 'base64': '5+BQPXn2B70MyAA9ZUCLPSs98L2qKv29d/8ePXojDT56eC0+1ynQvEUoTLzjuII8xhWgPrqv4jwDZOe+HHUqPSQGC74Eexm957EYPi0aUz2flWO9saavu4PYjb5TqpM9ONf2PDoqB74jmMk717kpPVA1CT1omUg9oBoIvS6Z6L3xW8C+vKsTPhbILr19lhK/TkhVvKXi8j3B4GI+0lrnPrDGdzxh2gO9JzWivelXMr1Nqec95vESPd1Hf7yIN6Y9TqkuvcV5Ej6h2mI+5x/DPZaYoDypina9mDNFPn3oaLtcimO94ARPPJNfHD40xYi8WVoSO/KX+Lz6ls+9XVCxPDII7jwbyGM9ZPuBPeJEWT3mGgM+FY9fvjoB3D1hkpa+IBP4PX8HSb29AZ4+TvOnvKyz8bzoRjc9Rb+9vYKzbj4zIgA8Lp4lvca0A75nw809Qe9wPqbKbj0hKA89+9C/PcUjBb4ZI5e8LswuvtdJkb/nLwW+Ko+NPLVvIT4Aw/Q+/hZ+vdLPDb6PFpY8AvjLPbzPIT3Fj5g8Wf0Sv66eoD0p14E9XCD0Pu6qDD9j7Oi9o/QUPH7Sj77N+Lc9RI3aPLZLQT5oVOk+EhLPvZg12T04H529Dsp9vQ1tBL2CjQo8Gp/Ivl2Q+TuTgpC9zmiOvgIyMj375WW9icIFPHfZEj4047K9MBIgvdXo870QSNc9N+s9vlhK2juqgKu9PzK+vUUUeb14mwc+t6x6Pf3azrzjK8+9gU4NvWPr9Lylx868P6qrPUjYMr0/Kni+Izn9PSkHx721qjy9Hr81vbrUY76WwRO8hL/9PRjIv74TP6M89sDRPs27SLxcGvE9eZ+lPX3/Nz6ZoBa+rL+oPUk0Rb4bQQi97/pZPXLjbj5D0Ia93eLvvPrzWT3Z7dk9JQRvPsCigbyEiIY+9dQXPnzq971gPqQ83QJQPAB9E7wzVW48NbPNvKj32b1erfq9PS64v+TrMz5aD3U+Tx0IPv3zqD2Z/Q++p7EKvojPfrw2wb+8363EvDZ9Bj1Clfe9r6qVvwX9A74WezM+E4NfvqmEab30iBA+sU0LQG0Jrz0/9K89A1QvvT+/HEA0dim7ze67ve4CB8BD2QW+zhGpvtNHQj4n44m92SQJvYwEwL3KFT+8cBuQPR44U71XU0I+PzMyv/OaM7xIecM9LmtQPu4UD79oV1M/cjqhvp56JT3iDRQ91d+pPKmhRL0Rz9A8hoYVvqHQ6j12JkY+ETjpPd2fvL7mmLA9yKP3vcpqPT57vcW+0+xRv4R5HD57gr0+9cFcvaol7L1VCqe+QVlzvlwHxr3ur/I9IoIAvpU/TDvkfby9qlaKPFVPqr0MAsu9JR/2Pg==', 'data_offsets': [460800, 470016], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.5', 'mapped_name': 'blk.5.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '5033322d76d8c8115cd323f20d9321db15ee79dec6bc5d21c1dedb19d3e9f4b9', 'source_tensor': 'model.llm.attn_res.mlp_queries.5'}, 'mlp_06': {'absolute_start': 618432, 'base64': '+QMqPtQStz5QEd69uSSyvYqHHr6ezyO8U8SKvkCSgT56u7I97QORPq8Pn75bH3o+9EpmvqwJJT4VACa+ciKGPk2O0z5wnTm+LPj0vGh7rT3CCUa+IY/UPAqlpz78fsU+m5bIPjfnDz7cMei8CvnQvobuiT7mCYg90DvyvnDMSL615Bu+tD0ovrml3z66LBa+dQ/zPkOSBb0oYY0+r4JxPhIsvD4fclU+e0OEPhHeIL6Ntr6++/U2PpKvLj0F5V4+qJO1PYxZg77WcEI9gvRHvqXQiz58qKa+3HEBPxjhJD7AIdW+5/2EPyrCyTwm1Gq+tLAyvjCbjT7Svgi+pjabv5B6GbyW5AQ9UGx2PilhYj1j47e9tdvbPuUoqL6vszS+fFWnPk78Y76SGu69VkmsPjM+AT3FJCe/9xq3vi8Ny70JweO941/rPoILwT4ugJ0+YFWMvabGZz5lBxA+enEwPjZbPD7lTLY+eFdPPJ6LKr//jxS+I5ApPna84D7oL0i8F3Pjvm70qj2JMiY+eEKVPMM7Y70MSDK95tyQvgU26D4K8oE/j+OFPW6rsj6w9n29/eKSPoU1vL2tEyM/Lo1GPtf9kb7uxns+QEC8uyg/Qj5XXyW9wgcFvi+HhD5q4o09I24Fv4EtCD6l1JC+eMJuvW2upz6BlS+99Kw1Pv3+MD6sObI9sA+DPsrhGD4mmXo+7eyevnU4Ar45NiU9ErPCvXFRlj6d/GY+q37OPkSxL78ob4c+2em/P6c6Yr4mo5c+1J1UPmJ5/L3pI48+6t2YvKGOp75+US6+/CaxPXFDlL6F2ak9Kgt7v9z3RT8Kag+7kNfsPiAohbwQr14+XUQTPp01H776soI+2PWuPsE8Fj40XRI9zf8GPvYCh77txAm/nX+2vQX5+b4CoFG/4dOMPf01Nr+UwYI+kpMzPasNDD45R1K+O33LPW3ZaTxFu0m+Ew1BvmT9mL4WHp29MmmnPkCFIj6arCg90YggPlHiG7637be9rKVsPrjrH7+kRg4+wOq5vaRarj6Mufu+BAbivvEe971Mii+/KD4RvukVxjzrbGA9rpUfP7CEkT40awg+IIwYPmRR1D4bfY28IdUfvztWnr+DR/Y+h95wvizIwr4pC9Q9bW5OvZFX7728zIu95IgeP8chAD5iKSW/NuadvEQufr6AOxA/k/j3vkA+Fb/FP3A+Ec+WvgsFL75YtLE9u8WGPNCd7b4NNbQ9cdtxPTsHkz7x7kC8pOr5PcEfK799+9M9KasDvlXCq76ZXZG/Jr+Ovw5mDr7sXTi/mamDPsphGL+hdkq+5iHEvlOOBz/g/vK8sOgvvRsZYj4P6O8+vJN7vmQOjL7pZuI9eTzQPA==', 'data_offsets': [470016, 479232], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.6', 'mapped_name': 'blk.6.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '98f9a6ff5666d0a2014d4618dd34a0a4a8b6ae4c76aa1bd06e10cdb5b5432fa4', 'source_tensor': 'model.llm.attn_res.mlp_queries.6'}, 'mlp_07': {'absolute_start': 627648, 'base64': '1IqCPWlNOj4hXRs+dgd3vuELU7485wg+OsmivqC/6DxRbAw8DInlPvDBNr63/fE926SmvUqqzzykduu8V/M8PKnIpj48C5G+4637PAFcBD4cyxy+ivUGvvJMTD8GBAg+3HmQPletmz2Zfkg+ZXm8vudq2T1R0jI++6VWvtFBPL58qHy+FuWHvkdATzw3Yxm+kaGrPrgw1rtC3TM/iQIFvm6fwj5DaaM+VstOPvKicj7Te8i+5uflPoAKZr5pSRw+JdB9PSJuv7wm7Mg9BCUivjZ7Nj6V35q+KdjFPZprsz3GoLu+cS4BQHbBEjyIlLS+d6EevqVbtj1khLo9EmDbv+1ev7sv3/69wOtyPqViML5SBi0+p1X9PlFLzb425G2+9cBLPP7cVL1UEoo+BLCtPkn+Tr7EPxK/JaqhvDWPZj5epoM+E/zSPMLOqj7FnfE9kXFvPppY4z34wTS+hZLZPaHQeb0u4q8+ar+APm/13L/Llgm+p0ugPnWE9j5uZR499V73vmoQNbt/Lle8XpVZvDexPrzP4GG96MgCv4jJdT6ZxyU/0TsRP7WmDz8fqyE+9QIkPtp4Kr2bAWM+qfHfPTj/DTzKuUc+nYA6PBV0rT1Khmm+mU1mvh0khT5aFos8v9wLvxpjMj7cf6e+fKkMPdwBtz6eici9JT0CPUvG0T7BmzW+3RjyvJ+Iuj5rcZs+5IMOvu6AB76/zu89BO57vbusiz38xIY+h1SDPb+LNr/kg0Q+S1QPQBA3Ab4LE6s7SLN6PR0HUTsYaZ+9T/YxvjXGyL1IszO+IeRAPPu6471fFqw8cZgVv8wEHj8y/12+q2X/PvAIDr64QSE8beZ/vfxDy73o9h6+pceEPuRN+j1N7xw+El3KPiwBdb4FoBi/gv2ovSZZub0TZCS/btGXPYioEL9ucEW+7Yc3PjhxYj57uIS9HbMzPuHVXL71MpG+yM7BPdPZnr5iJTG+djlMvhjCcj8KB128DDuIvnpFIr5ueI6+xLxaPu9mLL9YO1m+ucJDvuv5Fz4bUhy+NUIjv+7Jk71DTkK/cKkVvhtgX73XUCm+SHi8PlOIBD4Yq78+NpyDPqoaGz8MUwi//zXjvQblHL/uS3Q++vpTvUXkxr6REHw9pkpSPRSdWj6/14I8ZVyrPq1wfz5lpuO9/vYvvSlenL4o0Q4+GsTnvkgTTb7ERgI+DQTRvg7wB74R87S8qp5HPtJmcr7EEmG9qO1zPVQ9YD7kL1K896KXPkXDB78WVbs9nUhXvipdN7+4UK+/bzA0vz4bxb4NN2O/I8QfPmQhGr4vBOi9NvX8PeczMD+Jqpc90GgbvpVxST64fU4+9M/BPaxMQL38j3I+8ydePg==', 'data_offsets': [479232, 488448], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.7', 'mapped_name': 'blk.7.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fd5d0ffaf1bf7d142c6973333d96af076b05db36528e2619648c8b30edcd60b7', 'source_tensor': 'model.llm.attn_res.mlp_queries.7'}, 'mlp_08': {'absolute_start': 636864, 'base64': 'QjaEuwriNLh+gU4+o02evXDZ1bwhNFa8jRqivu8ARz7LABc980YGPm0b8r0vQxC8Bv4gvl4Q97342YG9KSXZPa+Tnj6HDL2+LSOTPm3m0DvjuHK+C66cvUxrIj+IeAk+cUK0PjSRzr2U0BM+7ZTwvsL3LD5s4868QIQlvjWOWb5j1gC/8kpEvtr57j05GM09y6eGPmndjLpjo1A/nPXIO869nD6SuoI+GeYBPnloej4dhIS+1iy4PR9h4r0eYia+KPcKPvU1WT0wRBg9tjqaO9BGFT6o5oM9SzZDvYBncr2d9V++xTsZQPVNwD210Y49Hqunvq4lSr7ENV+99cPrvx0rCT7fRiM+RqdYPcIZHTwoy1s+pOLePmoyDr8cC169/iWmPSW+6D2wmoo+5lB0POKbqL2ENRS/tnkbvsTCCz4C+8g+hJxwvonvoT76P/Q97OCTPqzqrD0/0b29IOfFvdK+8T3dlVM+y5MpPuG1GsDS3SS+XReDPuze8z5xzaI9ipFNv45sKTu4gkG9/OG4PVvwkbxYK+O9Ttwfv3H2lT5X3wk/PaT1PjyXDz8Ho5U96TSIPFMjKb6AE7C+4wr2vdwi2z2BvF4+KO9Jvm8bO7yvFv29BGUEvu2Xbj6JtcK95L66vnaKAL0qeeq++zfMPeUSjz7bSwO++cD2PKf8tj55DSy8IOCKvbcBYz7sjVI+1kE5vh34eL5iDxU+yinyvTPkwj1TqbE9gJ8CvW9GNL/pWXU+V7sRQKqax70eSF09fmktvmRbzL3O5UC+bA4Kvkz9ijnE0Vy9yVHcvLH3jD3IEJE9PHasvlVhOj+ikqW9TLkEP55mrLzw4OK8Tc6DvUeNiT52Pq++woaGPpXcnT7Vlxs+KAD3PhslT74MK+a+A6Aavb+8Hj0aONC+E9UjPkjX8L4AIVK+aD4/Ph7fcD6FtYa9+yalPpRijb7M2o++iU6IvTLzNL55dQi+JTMOv5LJhT9LqkK+skWmvpIU+r6ROYi8QqEvPWPWnr5a7c28i0S4vDe+1DwqfCq+U+Lqvuh5H70f1R6/KZbwvG4rLL6ny6e9zWwBPyKfdT69dZs+ZOU7vCcaQD/fiCO/kD2UPf66er8oamY+gi45PnE5oL4oHB89vIS+PO6/wD5oSrk9XDs/PueAwT4ZUyK+coM1vm03gL4G6S0+l8n+vr++v75USuw9Jq0Iv+KL6b3boK49IvVMPs0GgL1bNmI9tL+vPXSVgz7LlhC9ZoHKPjizuL7fvtA9j0UTvq47g79ulrW/b9ktv2iOg75hLmG/AQ9iPtfQj77s9vE9bseEPbUpaD9PNjY+fY1Pvqgk+L2lOHM+oGyWvnfqwz03e7S9/I5TPg==', 'data_offsets': [488448, 497664], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.8', 'mapped_name': 'blk.8.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '6a0ca83b24033d3d40abb728aaabaab53ee54dd3240f58b45520b3250edeb529', 'source_tensor': 'model.llm.attn_res.mlp_queries.8'}, 'mlp_09': {'absolute_start': 646080, 'base64': '7m0hPkBbSL1IH6I+bG8jvScVmjznpog+u7levt/ICj4zqu07/Z81PhNlCr66TDG9SDpEvkj3P70Z3Wi+D6uVPn4okT6+gfC+yykHPq18kL2x7jS+J1svvhM1Sj/lTSs++UQsPtwpiD5+uaY9sM//vodk5j4Ufe294sX7vdyVyDx6Y/S+r4WovCNcHT4H95I+mgY/PmSBdL1Ow5c/oBypvUDwlT4QUI4+84OQvKjTmz3nZ+++IEU7u4KUmb3GVDe9x569PauWWj0hIXK+f7FOPgqtALwN5N49jY31vZ3wP74k0qi9lIUOQAfPRrwrYoM9AxTGvla1mL13CeK98kXiv57TBz0bBQo+LeMCvrWL2j2YE4c+x6blPj90gL59dxu+8iniPC0HvTx3U0I+McN3PQt8GL4XugG/MimUvfOIJr1gtQE9cuqvvjPP6z5O1cc9dchTPgffrj3JJDw9OzsevEa09DzQnoW96MRJPipgGsDUjT6+AS1nPvr9kz638na8LJg/v7+Nnr1J4rS9b1RUPqfzjT3sSNS9fGciv/8QMD6/dTw/xoLaPmHj3z59GIY9TgxPvSxK1j0jq3O+Zc1JO32fpjwjXI0+c52Zvqcx7j07E1q9OkYwvowkTz6Gipy97H2PvrgEYz2NmzC+WLGAPje1nz4LphC+jomxPndkvz4pfke9wc/euoVLlj75xYk9uLwOvmErqb5DEbw9pWrwvTTq9T2JjUc9zlSRPfr3U7/3aIw9ne8nQM6/q724Aps98DhuvpnIzL0hqeO8LAjjvkIrJT09UuU8rRaRvulVoj7MPn48LTk8vk19Yz/xPpk9I9qSPvHawTiOi96962xcvCuRLD7TPZa+st8JP7i90T7rM7g+BE0qP62Vm75hPp2+Li+lPXwi+r0pzLu+J8zCPVD2hL6HRCm+jR9rPecpwT2hgc28xhYNPne47r6bUcG8Bis8vmP/IL6cveW9NmkHv2j7qz83jQe9up20vuh3d76Me4U9rLQ+Pjkc576A1Yu8ge1nu41bJz2p7iC+vk3Rvicdb77tmf6+FBQtvZEiNz0PZMY9EV7CPkJzJz4drDI+bXgVPZJg/z7b8S6/hBQaPrjkuL83tOw95ZxUPm2GYb7K1Zk8b1+JPXSK4D59S2w+04CQPtTf2z7GXy2+rVCQvjTasL64mhI+Bq8Bv5ttDb7jqG0+nHkcv7edwDxLzQ8+cYiGPt34hb3B7+69YvOaPG13az5/jZa9t3ehPsA/wr4VP7M8vdNFveVfnL92ga6/2KN2v6O5h74tW4+/3SUDPmFPmL5EVMi8UMEJuxuzQD/3xiw9kx9mvnAra70cOFI+Qdp/vke5gbuBYLm9vpIsPg==', 'data_offsets': [497664, 506880], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.9', 'mapped_name': 'blk.9.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '03f66e17750944bcb9d34a2579d12ccf93c1d15b9afc057221d814496716baf4', 'source_tensor': 'model.llm.attn_res.mlp_queries.9'}, 'mlp_10': {'absolute_start': 452544, 'base64': 'nSdcPY1Siz5IhOM9pu16vYsRczxvUcc+FNVlvTM5eLoK6/i9lrdoPnNPx71lE4c9XDNiviJC6Dv0WBC+tNkIPlBjwT77z7m+idbIvHpO2DyQLA6+5N9fvW+eAj9GbYo+bF3aPuq7ij1k98Q9DNWDvvmRhT5tDAk+TMAwvt5q1j14DBe+f3KUvX8Wdz29NI2+r5AmPvHIrr0UeLU/FAIPPbiNND52+8Y9WjYNvdHq6D6GdoO+yRwsvYvrcr3zhfq8Hq7MvOStj76WO/m9INMEvm7+8r0k/3S+X/SIPkZYdr2gKUG+bysLQDtDEr6W3aK7PdnHvt+SuD0dbAs+gBJQv6XIdb1FTa6+46vXPe+kdzxRPZc9pYCHPnXOk77KoKa+xSgXPmFMXz1wnOo8+YrFPs5Ctb2H8BW/YBNAvqwid75NKVu+rlJEv5r0lz7H7e88gYYJPtFtNj4nO2a5cI8IvrtRtD4uS9I9LG9QPr9Drb91yuC9tyPBPXa2A74Lp4g9vM7RvRHpvj2AkqI91108vMFH6rxlMf68yClVvgxZzD3jTKg/b9B5PPv2iD2hhXs98a6+PZ+YXL7t/hW/NNoePtKC+L34ayk+F7OKvsX5h7t5z5W95lOFvNoBZ727mlM6Se6Jvnean7wQ956+wQPSPTZtkz7hHMa++ToqvZ9iAj92HXS+RSfZvXoz6rt0mwY9OneOvvhQiL7AMls9ZkM+O0zejTv6tEi+Cwb6PvLPN78+fNS9LnwBQL5uSr5N+mU+6N6NPRq6Yb6M7i8+qdH5vtBS472vd4U+yksxvhhL77sJsUU+/czCvU4ZnT/0AEo+kmUuvfgYFb53a6a+186UvRgwxL5ynFy9FLxXPuhVxr1598U+/ZpCPmlTWb5I9xS/FEwSPl7qu74QJvS+oYhxvmbQl76dgIs+HT6ovU6KojtQbcS7SvcVPn/X7b6qax89TqJDvhPutb52/hS+ngpVPiv7+j82DHo8wgWCveojdL6mwGK+Kn9mPvH0sb4oJBG9w+UVvBJDQT7zgD6+3FAdv0QdcjpHn+S+mK/YPWLMK71wCio9PQ0zvmc0eD791XW9nmOQPRyGVD0v1Ky+KlxDvDvSkb9MZRQ+HZdTvp8Nyr4GnQc+xbsivttciT7ztFk+31o4Pjq3uj62Puu9CEAwP/VGG75KOpw+TQCIvo+wDr9D7Mg+RDHovpSDFz4fVkM9DYyEPvyxLb4WzrG+bus+vUO56j01vfq9S7dgPhtLBb8+i4i9TgR5PU45hb84m2S/oBxnvzBqE74lGnK/WNziPUIFQr7Z/5g7SqWkPhsR3z5V+c69zET1vpMScD3Mjju+H2Edvopnn76aPEC+QM2LPg==', 'data_offsets': [304128, 313344], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.10', 'mapped_name': 'blk.10.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '11e7710ecc94932f0e69b80fd023abd9a6bbd4219084b0519bd1cdcb65367b84', 'source_tensor': 'model.llm.attn_res.mlp_queries.10'}, 'mlp_11': {'absolute_start': 461760, 'base64': 'zGERPva+kTuzn5G8yBPLvR9Nlj5/W3k+rIDQvvusHT4JDQi9o6e3PmI8Yr7W1I898KPrPVGURLsDkc09Ka5APmFJZD5Ak8m+oY6ePo7Mnz4nEDG9eDhGvvIetD63J2M+yxsPP0CW9D4l3II7hCmmvn86sj4CVCe9hERTvg2oJL6FrZK++TL/veMxlz1ndTa+tW+QPixyP754Lc0/SMEoPYNvQD5JSqe8vmeSPdTsjT0ncPu+S45PvvQH8r0Jr0q9DLwNPjYklj7dX7E8oBocv+ndPL4UPeS9jnybO3uEnL4/BnU9Ve2MP+dEOb5YUik75x9KvxDVUr4g2RY9fB14vxepLb5OZuW77TCfPfwXqr5Mc6E9c3J9PgV3Vr65tog6gLwSvUTZN75KjGY+VamcPv/01z1WT7C+TjOwvZJzGL/n/Ha8Hoq/vlrboz2YhHq9lR9ZPgqXhr15QGU8mZZxvijdPj7rpKi8ra8OvA+P1b9R30q+fcO1PNG9Cj9RVlU9lHS8vlOmQr0VbhG+7CbFPvbO+b1BBUk+QhXMvqqjIT4YwZ4/HGdYvXLIIz6K0pC9my20vQWvLb4QzuO+5OVlPlnou7yJO6Q9czqRvscYA726+ES+dZCmPOLeWT2TTJG7fJg/vkV2WL1w93y+BCAtvQhMZT4KkZ88AzAjPl7YTj5n8Ma+BmlRvf8wRT5fjpA6yB4evHA7BL9HMmw9/ZjJvtRSRD6ILPO9Zo2qPnc+oL/L4g2+EI8VQE6ARb1wGYE+JsE+vpZjF717SmI+G9wEv7PKxD2cQVU+DNgrPi8mAD6qxwQ/lwFzverblD9kJJG+vp+BvrSWuj2THOY9i4RBvvn/l757bpC+fiDgPlHjqj7bxpQ+/zCBPXdHlT20S7+948fsvEzwc75ZjuC+77upvgO4kb7UBNq+szeIPgcoJT1qjx+9axZ5PZngIr/MbQ49X8LTvnoy8L1OhSS9rrSePZ+UCECnHAs+AE4HPZ8W+b7mizq+IZ0MPpXzmr6TRy8+Qd/5vWpztT6qiRu+LOltPLbVKL7w4gO/fu3DvTpiSD4f2qY9ErqFvt+zWz5z9o+9wfB0vQKbNT1JZh+/QLqEPvFdBMAYGSw+kSWlvSoaib4WAew+TFqvPSGXqz7AFCY+w3Bau1J0sz4pABK/NKCaPpLOhr4yABk/kSyXvtEH6r2AY4g+aGvAvs0/Cr5kmnW+NSmsPmwKrL5h9hy+0VaDPt3VPD2snny+PR4HP9Vq5L4jXKm9ha3fvcTWcr/KZTa/S7eQvnI98b2r2+C/jmxkveMpi726Ya8+u3okPjztxT5KKbw+Ve7tvul4oL2RIlK8OFp6vlyhyL5GPiy+ieKdPQ==', 'data_offsets': [313344, 322560], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.11', 'mapped_name': 'blk.11.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '74bf25bc0622e0df9d2cf1402e1a8ef73afeb9b5c03d462f021736674ff4582a', 'source_tensor': 'model.llm.attn_res.mlp_queries.11'}, 'mlp_12': {'absolute_start': 470976, 'base64': '+xlFPoQ3Cz4n5Em7mtFevQ/Njz4jKCg+H1kKvlHoij2Hth8+3/GAOrQtnL0NRSM/AejEvTPopz4O7R29LiMgPvfSoj48b/C9S+eKvpuFBr9aTmy+5+I/vqvjVT7vUCm/6PYgPF0wzD4Xyhw9duVrPYoz1z6Jt88+0uqivsAvPr7JxtS9SEicvoLm5j2UWaI9OrN8PsgCyD5eaju/cdidPrwfQL5Kf6Q6WtGXPpdPqT7eZS2+/wJoPj60U73rYLW8N2KLPg9YH7/eXKe9IFCdOm8yCL6ywX09KRrtPslRaT4Qz3C+CFp5veip8b3CjOe9jxnuPWD01z5B7T2+L6VvvsFHjr6vMFY+6f0evtb9uj7gL7M+HoRKO8CaZj4IQ6y8jV4APhiNR77R4B2+iVY0PZ3/mL2kp/K+rp7ovk2s/75rQhM+OdRAvNJcST4+99A+87UIPtSRBj9gkLA++I0qPs2/Xr0sA2I+9g9EvnqEfr6IwDW+Saiivc+9Dz1I/1m+gs2WPqpVEz+vxre9DuulvZJ+Vzt/NFw+6K3FPeKVZz4VAbQ/BU0zPhkKvztvgYW8PLrFPrX2BD4HOx8+g5+lPghBfr1VVky+ppuBvqB0DT5RH6k6Map+vWsVRj6u7oo+ZhK4vqfLmT2Oclm+Z3GBPrkPgL3Pz3y+hGSHPsYlkj5Swnk+8SBsPl3QuD1TUvm9WEUJvd0iCT9Xva6+FYh4voLAFT42eBk8rqkqP01EOr8I8nQ+fCXevfKIN70zZ7S+LKb5PsxmMb6AWXE7TpDAPrB7675VhXC9ft5YPlwp5L5b9xQ+amcPvzGHhj4u6Oa9PITVPt9VYD40ll6+1vpIPfjWor6+3ny+xTzbPr5Hlb7ZySM9idawPagTkT00Oea9W4qdPOMgzL1v5yS/OwZDvjAkpL205xE/ikccPmw34b0IWzu/CanXPiyIjD6EY3W9qv+kvqYc/D1DAi0+L/wmPikfJz+UOKi9/sWnPeDbBj21Dpg+WK6BvluixLuZLwE+uy8tvUH8V70dnAm/RyvUveYVDb7TlZ2+6e8uPSuyi75+Knc+3ZJHv9lRwD5F2v47eX5QPQxOCT+SKke+QA32vWu+t7/g0gg+Fq/KPSTRQ77EPYU+aUsZvg4PmD1jJeK+N6DCvUfJbj6oLs29rj6lPQPk1j4aygY9xxKMvpG2y77lia49SP+OvnySy7yQIHy9RSp+vuRn0775L/m9dMrTvOuk0j4z9F6+pDkPPkfbmb0p3Lo+5pepvv990L+qwoW9OLiTvgYMXDxaJc29yLcQPtjZoTzPZ0i+qI6rPZlrH77wpwW9Iu7KvhRej76G/50+Z9eLvo+lkb6wVMI+EnOrvQ==', 'data_offsets': [322560, 331776], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.12', 'mapped_name': 'blk.12.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '48d6cdb7f0b75817711c7b6740747a3b0b39d4ad2ec10ec3c793436d93c31cf9', 'source_tensor': 'model.llm.attn_res.mlp_queries.12'}, 'mlp_13': {'absolute_start': 480192, 'base64': 'JKGbPXENBD4S+cK95zgHvgFp+j2TWDw+aJmFvY0k6L0/wuM9Qf1pvr7W0jxQzYo+wxubvKJhDz4Jh8C9RGa3vuLyGj6o5kS9/ugFvoPI074wqlK8ClJ3upYd+j3gDJa+7tGUPZclnj4nAZI+SZE8vmu5vz5fEIg+NusWvrExaL4ZDyu+BfMZvqTiez2y2DK9YfRkPgo5GT9Ic/u+N0lKPj8kCT5rcV49VskSPQw6Yj6aa5e+ASe/PZnrRb4Q6Lq9YxQOPs6Jnb53Lc49UG0qPkUM472GVMU9S0qYPiXNrD142UG+TtRPPsSWQb0RQhO+H0uTvuDMKz584L29X/9wv0vdMTwyGxg/rncHvkz2Jj7nD9Y9SvkjPurALz6eFLu9Pg4wPLa/eb7NRho+T9lZvrb/Oj6lfK6+pCibvq3jmr6B17u90OOdvqNZkD1iBKo+tyFrPVKFvz3MAhk9t7NdPQenGr5MGoI+1iJ4PP5DF7/YV449wkOCPdFh9T5qQPC9IX4jvnrWFD9/XnS+wlMXvtecbrybd1Q+tvuavQS9gT6Yqps/oaMiPjQjmT1idAO+h3kiPv/GJj0VEAM+QCRTPoX0oL4oPws9LCvtvaalwT4J8+O9S7OSPXYWCD2dzNc+FXgRv9OtcT0vnNm+R9+RPkXJNb7QqRS+D+d/PfykWz4smJw9TmmcPrWdG7580/29DkLXPRC4oz7nADi+mrScvQ5T2T0KTMA8wKxHuxwGdL/hPB0+TCOJvqZygj57eAw+tkXqPR3Pkb64mro9LfWovT5HK75xGTg+/Bo8voRd177B4QO8Uj7zvilp0T5yW/m7pESLvhCfjr0K8BG9HaILPslGA780DGe+9xjCPmndlT0pi8C8ZMK0Puihn702ycy9wzGLvdzUiT4ykMe+ea2SvrrhHL7IN7I+ZFqqPtoWnTxz/LS+RuLiPvvrYj6oZHw+hdi0vria2j6FHVA+TAmhvfRseT+VvBe9YtFJPnYlsD3NdZU+zdIEPnreHz5/dDW9vrBZPcboDb6y+sO+o+8hPy/Llr1xq/q8+DmEPqNAbD7dNqE+GHqtvhwZ7D1L87s7uI4Qvr8iGD68Pkm9yzNVvs/+a75AGgk+WJqFPhYCrr357Ba+xOVRvhAOtT46Ao6+xZ9RvY266T3Hb46+3UEWPb+dVD7GSbs96qO9vt4UML7wfMA8FspVvqPUgD3JHoI9UvVYvlbuNr/aUcE9A52dO8Qfvz6jsHw9wXxXPtVQnL5KSs68lLFNPqSjur8d3zu/RHmmvka8zL3kK9M9o/dlPk/Qs71ywxS+t3oxPuVEAL5iaUC9Fc8kv4mVMr59IYA8ZP+avp7fSL5CcZA+jgVQvQ==', 'data_offsets': [331776, 340992], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.13', 'mapped_name': 'blk.13.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '4f129c323f5dd6003cd200c3632a4cc8c48e069a228e0e222e3c704396431663', 'source_tensor': 'model.llm.attn_res.mlp_queries.13'}, 'mlp_14': {'absolute_start': 489408, 'base64': 'Hi9duzlpIj3e0z89jLNAvat+4r3qhV8+wyqTvMivF75R7yQ+wX8ivqchqj280Xw+A0oJvP4SBD6th7g96e3AvRUm9D1cvma+7ziYvMNTkL7KAKi8OlfxvYX0oj5OWZe9v/QmPvDVGD5kk1A+Rz78vCvvhb3LHNo+blW2vathrDxEaGi+iaKOPlo7uD0YI9U9ZjXfPu3vLD4dK+C9APW8PCjEHz3fS/c8MK4SPtUIdj4S55q+a8gEP08sTb6orsu7AaqLPmnVR76EK0A9+OdivOFwHb5QqX89eXIKPpx5Ob7UY2a+iGu/PgnPCj7ZlB8+c/HkvEqYRD7d/xa9vk1Fv2lMsb2xH/Y+epFNvjSUIL0tIaE7JqpFPn6dfb3K/GW+UtHevdoZYr4dPdo9nIyWvT4+tz5lBBm/r+iLvgvs875HXRe+2jyXvtEFEb6sJwY+3V39PVAtPT5belo9VkSmvbmF17zpWIk+iEXzO9mpUL/NMIE+ZtByvITIuj7x0D0923IfvU02sT4O2rG8sCSIvXJXcLvAK04+QK0OvnJXCz62E3Y/FckLPodHsDxpykw+5DbkPcLXCr2udYa9eKNrvIg2xTzUHcI9yEmnvvbo7T3ZVrs98TV8Pl84/z0i+5o9ArUJv5H2fb2sfgu/cJVkPgeKjb17rXy9sAPAOzDozT7Noes90INAvBuRuD3uU8C+Z7uEPLMFWD6ruNm9Q2UnPkk68T3SimI+uJ37Poy/Xb/HqSY+pm+Svi16mjzp99e+ubT/PnQk7L3ABFw+234RPmjKIr4VRJC9xx+1vud0RL1f1F4+qpkkvuPcEj8xCgw+3QU8vnyvoLsgS627FboKPnwAp752EH0+JTSGPlh+eL3nfh0+MpIPP2uMBr6a4u69fZzCvfa8Dz0hFp6+rcaAviZ2srzFL7o+5VHHvY11cj1EsrW9hRMcPwnsBz7UyUQ+Q0m2vg1c9T3LQ8U9EUT+vVn6aj/3Fao8W+o1vIzQ4T045Vu+cVGBPlKC8Dw5RYo7h3WHvZ4lm70EF4a+Mtk4vwvuMjx7or68XOgaPjDaVb4Q8uA+UgiGv6fGAD5wVnO+0QtsvqHAgD6UNoM91+slvgnAOT5yd0m7GYIpPrAW271I4y2+iIHxveaEoj06g4a+Z9AePklQLj46QCe+pTflvY8UND7b1Ec+0KZQvuB19r63jQ4+w60Mvlk2sz7YCoY9SI4dvYntyb7J/EW+LJVkvOVi5D45Ink95atgPu02g76jNk683XdAvlSiU7+INFq/Q3nGvja2Wb6X1lq+umk+PpJijL4xJzO+GufBPVtcrT5uxLE92L2Gvs8Ld77qtwm9cfI/vkuZAL6Av6k8NDwBug==', 'data_offsets': [340992, 350208], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.14', 'mapped_name': 'blk.14.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'bc5e7abe974529af018b9df3591d38c35cfc0e122176f7a38d0c38b0f067b384', 'source_tensor': 'model.llm.attn_res.mlp_queries.14'}, 'mlp_15': {'absolute_start': 498624, 'base64': '1NVAPsU9ib1qm02+EyvuvfONIL6146E+oeBWvnIBhr6H2BM+Q7pGPOESPr7R7XU+VLKLOxeZUT6npxg+XkZIPfrPij53Lkq+vRHFvUgeTb6ldow+cr1WvXSBjD4dYvg+JWP0O4/4Lr3f29A+6QdSvkOUrzzs3Ac/GepTvl2joz4cE3g9NG4dPf4IeDziuO09kMKSPi5OrT7H7G+9OCAWvnBctjs6g9O+72xBvgTpej6VUpW998i1Pp2enL3uyAK9WpUBPsYVS758HBm9NPkBPgSYOz7ixLa9i2s3Pc59D77AFUK+3ZeUPl2CRz7IqNO+aO8RPgEg4D4Aum0+0YwWv/MeUD3AadI93BLjvYxGKL4cmGO+bpXVvam2Ub2ufB88UswevRCjmr1RFBS+hnagPhmM6T39BSS/WiJpvpOXTz0nF5O+5QX9vvj88D0/jZE+ik0ZPub9ND4qeOK9XE1FPDvVUr0j8YM93AHAvD7/sL4z5No9uBayPLVV4j3mZOa92GSzvqH+kj4ckq69eJelvR0Pjz7B9jM+ch/DvVBoz722giQ/sCEku+5epTyV/lo+EhE0Pu35xD3BMKy+4/vMvAQmoL69N1Q+xbFJvoJzWr5TUbM95XcpPqAh5j35ske+/m8ev01J8buQoQW/Dp6xPt8Nub2iSsm+WHeivs1uUj4tn9I9jNNhvg7Cyj2TO6e+xQiRPS4Knz61SEu+1M67PsZWkzq7chk+77LpPuKX5747uho+IWglPiUhvr4/UwW/TG11PTu/CL5Lb24+NKrOPu2cKL76Ap69fYR6vgeMXb4fpNI9Z7Kavo31CT+0xkO9WNvavZqtm7rmcgY9PHFRvVwHsr6WXKg+TyHsPMISkL5YI4A+06FdPo6gkjuBKFi+1aAMvc/s4T7ZDIu+xfixvhjrKj58JqA+IznzPX8Boz1ul7W+7dI1P9J9Ur7vyoc+Dv3kvnkTQT5xf2S8L1NvvZ4ssT8gPOc9dH3YPAvzSz4FNJi9h0EZPnQcyD1aOAy81OBbPghDsD0KE2W+cpaPv/1FC77Pwfa91OIHvKHv173dSMI+LZ2Wv2h/6T3afwO/SF2Rvl9ZMz6Ou6Y9CWIPviR8wz5EZJK+jPCfPZaWTD0O2xA+gUOtvUASvDzLuu2+N5MxOY05aj5sYNC9iI7jPX53Mj5dP70+YTvDvoEaE79sc1E9cqAKvubkKD7qoPU9safEPSSwCr9TNaq+HyI1vjBw0b0ugaw+GYMkPgt/h76xgR4+mKuUvj5Zhr8FhVm/wtQUvTSPrr66WEu9oYNbPqkDDL68UcG+AFUxPqcjzz7nk6i+JS+Hvr0Jkr5jorW980txPp37d7370gi+h5ZLvg==', 'data_offsets': [350208, 359424], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.15', 'mapped_name': 'blk.15.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'fee8a662b42287c8fca6600c2817e6dd42b25a28a09a7ebe00e8a283c930c7b8', 'source_tensor': 'model.llm.attn_res.mlp_queries.15'}, 'mlp_16': {'absolute_start': 507840, 'base64': '0hhnPQZjgz5+Xlc+JDW2vp1MhD0k5HI+7WmTPAEjA71RA4Y9SW60Oyk1KD52/lK8QA30PNm6ibyPIaY8eLRJPQctyDud/P+8x/ItPkOOBD7IM0Q+rZMFvtWSKz7dF2W+H0FJPjACjz1LH9G9IKTdusLaXj3qARE+bh3Cu6MnkLsFwEu+MtEMPhIKqz7PTBM/3vMZPzZ/eD4LOP++plq9vi9R2DtztAG/QfsIPQcrar2Kp3K9juc8Pl09cL0TSlo+TOcuPrpG3zveTLq9AHeAu85qjD6olVA9SBsivjgowr53R/05naz8P7CZDz4ve42+vZADPjAQozwHUCe9PpCyPvuvTr4inAa+3NICvpXS9L2Wujm++6ybvoY9MT06cCy9303qvtg8vz0mrqK93kH3PXfBKT7y+US/A+XevhdXvzylgeS+/1QNv8KriT0xgWu955CXvZAJKz4LxKA9otjRu++8O72POd+94s7yvanniL86eRQ+72QnvUZ1fT5ut4c7wThnvhygKL3EWna9eYUAPtyKAb7CGkg+uzjsvsf/6T0qEQI/ops0Pk7w6T1or2A+/BfjvR3aRT0G/j+9bWfEPY5KRz2tCVU+F9iBvjMlHL/YqCo943FTPHiJFz6+Hlw9U22gPebIzTz6o+695/csPtv3Ujx/MwG+OUgVvgPpcD4KOo++yIdOvu161z2rnu++9JcrPqieYr4vE16+tB4TPgYIwL27knu8rFM5PvrT4b5QTqU+T25xPr2fTL1GDyg9wJ24PaTHvT2sfD069YDJPrJHQb2cDhW+2RSRvbPek74mExG+pvFEvtemkT6lzqE8mZLDvmg1vbx6VJk9oRTxPXApaD6i2vO9lflCvjq1frqxUIC+D7ROP9TTpD7QlhI+Zmwqvmv12z4PcN09Dot0vu+LhD1hrFW+dB8KPk9X2z2uYwe+rbasPstePr59Mwk+HjaFvK9M6707iLc9C7cZvgTHFz9bkya+gG8HvtxM47yTddq+nSksPbf54bwVCBu+lzg1vf5RJDzjIas9uWl6vy9yrL7ooky+ADREvvG07T3TAOE9wZ0ZwGNOa71hxvu9QS6RvnsPlD5zb8i+xiFjvO/Soj9jrUK940guPt6wBb1V5Lc9iejavbss1bsLlBo9Dc05PbF++r1NFkG9JFunPRiKPD5KxZ4+UiWiPtRm+r4iEfo9oK1Svu3QX7oGfOi9dB1GveKyxL6q/We+VyU9PjiQdT56JQC+XXaYPmSRkr6wMbk+N4urvpNfmT0ZZTE7Q4HpvmADEj50Lbi+T2znPq49KD53Inm8/+IFvSnK/j6RhgO9sCFvvkMNDL5JzK88U06GPvJfgz1OxxC+fuqdvQ==', 'data_offsets': [359424, 368640], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.16', 'mapped_name': 'blk.16.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '918429d43506d024272bbf08fd5c6583095fd9d8ed05ac95654ea86a1afc60bf', 'source_tensor': 'model.llm.attn_res.mlp_queries.16'}, 'mlp_17': {'absolute_start': 517056, 'base64': '+6aNPiloi7vA6qQ++ZVVvj+Jh71cKkq+/N2tPFp7oj6Ce02+V3qmPWSDzr54va49z/EOPZ93ST4tiKM9tZ1wvSc3Jr6r4Sg/ebpTvXMZ/72D5DE/CU3dvl/RBD6XK9M+Ig0Jvlmj8z2gTs2+fxYqPuSBmD62sGs+PTvrPGStST4ETuU9UpgIPiUrHD/STpI+zYzAP5RCQj7AmBi/JKg/vk4EAr7cXTu/OMUUvq9RhL8iPMm7p7rpPauWR771gcI+jxmePjxywj5BSeu+DgCYPrx1zz7XpgU/IRP7venp6r5IaMq97emLP3wcFT51mOq+1zmPPiQ+bj5Fkwc+xGuTPLywF7622cC+qxfgPi2+qz54o+y9mQlgvxIjBb4hSio+hTFFv1QDwb28qL++Q6wMPUCF+T6hGhm/Y7Mgv2uVwr5nrka//F6vv6NbFLx5aZO+zcuwvJYPiT4MgZk+9gnoPecIkb1pzH28NDk4vgeSqL4z8qu+M1f3ve9PP72WiIY+wYb1vp19Kb5F15a+CK+mPjXuBr6He/I9XH8NvkbkfL0Hhdk+T+IGPtWJoD6ySBU+JqgXvrTL2z0WkQ6/dCkrPRBU3byghwg+O34Xv4Vrkr92zxi+jyu4PkFdMr2qYpo+3xiLvmqXAL22aCq8klpHPN276T5lGgu/xudGP0mCDr4OYxW+M4QXPQwT5j4ekVG/6CeNPcvxm775WB+/YE4CP1QDxrziXlo+77gPv445or5Xp98+VveKP93kuDvXA+e+/ieTPsXO0T5wfj0/ePCGPwEwh77Rmfq9sURjPmm7q77lFve+nCxlPmEGqT7qTAc/kE7fvj3Gxj6wKaU+fKGIvQHoWj2c6e+++LmTO+KKFb615iK9MZUjP2ptnT4BstG9m8ohPt0I9D6f3GK97vQKPlrc4z3ymn0+Vz9/Pukaqb3urn++ytIaPisO47530JQ+QXyevX56Yr6yHUI+KihLviskeD++8Vu+Ka4KvhyJ+D1RuNi+eSq/PUV3ir2RgE0+txMNPJImmb4OnnW9ydUzvxXk5b7Qtkq/fM+JvjzUiT5F0xo+95cQwFfASb1GHj8+xSUFv9aZ2j6+g4C/5iL5vmueFj84P3M+4QYdP2OJOz1KIqQ+EmAKvItEG79OYei94vK/PP32ub5DBok+vss9P9GpwD5g4Jw++I83Pdlpd75QhIe928c1Pj+rVD/lfo+8ZKROvpBIjb9ybJy+rd3nPpaHZT6l4Dm+05YiP/3Myr69BhI+NUMhv+9z7L6DmUg/PobbPc31sD0Xcjy/A5kXPysZzj7oOx894Vd8vdgWFj+f/p292cONvi4DqL4UxCS+xmsTP5jc+DtGJSG/uHYWvw==', 'data_offsets': [368640, 377856], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.17', 'mapped_name': 'blk.17.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '8d88111e19e1561134d322de7211929615dec3533777c4b5a93838c761e634a6', 'source_tensor': 'model.llm.attn_res.mlp_queries.17'}, 'mlp_18': {'absolute_start': 526272, 'base64': '25+YPjCJlr14TZa9Cs+Uvrh7kD71hxO9ar0ZP94IYr45llS/1j/hPS9hm7yH6nu+LEwLP7nA2z1l/S2+BQQyPkUVA750prC+6VaBPhquhD71D4+8d9sFvt/RLz4Kf7I+CzHHvQoIRT61rGU+bbfRPmYYuT4C+ri+nD3kPfC7CL/Ae8s+5BKlPjoxzD7vwRA9Wu6dvslI/T0yW5W+j8UGvt4kQbsEUJY+noscPqFBkj6VuTW92EkSPjNivr6Prxw9+KUaPlQT1z5CBsy9tnuGPtPyY775NTm+JH8LvpwXPr7FAVk+uxukPqOa0j2Y8CI+tCY2PpA0qz6YNH4+tEo6vw1Pmj6EJCE+BrWcvpCAHj5IJlW9TTWgPosN/r/9jTc+uJAvPWlodb5s/3i+mmWMvnFn6D0eT46+zyVdvlfbYz5j3pI+bV0nv4wBQT1stk+9V+0dvUriITyt4x8/phlPvoxOBT936hK/ZJFrvh68Eb+afEY+1ryiPgHsrL0Rl52+VncvvLRRGD6r5XA94atMvVzeFD/aTK0+W3+MvpW4oj1m5im+zym6PsHvAD60Tt4+gIySvdErhD7Cn8++XXaHvjmdND+Ob32+SlIqPmEDuL4ythq/nbL4PYKBs71MCDc9RcocvrL65L2o2Rw+QQ4fPmEZhz7LZWk+anCuPbocSL6haho+y9wQvk18Kb6iLsq+k8wsvUFyJr4M7QO+8v9UP3/II76S36u96qqmvl3kqb2uyJk96t6fP1UlJ7sKHx8+ZluAvvcWJ753/+C+W2fQPuhgEr42OcM+pCGMvmRpoTt9YwC+ZYiNvmxSrz587SW9dXC5PZwe4z7k814+CeinvpAyRz0BO8q9TBJ2vTVC9D23MNU+G/Tvvnjmjz0A71I9f+xnvoMoJ70u7Em+K7ePvDt2kD6NmIA8J/fsPqALeTtT2EK+h3USP3izw75MNIk837tjPgipmr2tpwM+CL5/PhdY9D458IG+gAQpPhRVvL6/Lw69TxeNPP1I7z7Q2gq+eLshPSIC/70KFQe94k3dvk50vT4k4+m9Jd0uPan4D79uht2+6l8Ovzw92T1jaKW9WAgWPREqJj6KKe++5pdhvm3ekb2HmU2+3T8+PyRM1r2P8ha+d/3JvZp7H769joK+nlWIvqPdOz6mF4Q9a3Q9PjaPkT4Wcrs9NlxVvkh4eT6EehM+KijWPgDXFj2c2Ga+hLMePhYAsL1aJ8w9wxgGPpWKBT5v0668ubuuPrfehL7xxZk+AnAEvm20iL54fr69giG+vR6ahb4i7hK/OwaQPnJDuj72KKO9ZXixPrcfBj0JIkY+kXJovnuvDD5rJSy8QMyPvvbbST7Ucc8+RGNAvw==', 'data_offsets': [377856, 387072], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.18', 'mapped_name': 'blk.18.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '7356f6bbaab3d94fb06fb9eec8d258e5b1777d75290d73cebc975105c53398f9', 'source_tensor': 'model.llm.attn_res.mlp_queries.18'}, 'mlp_19': {'absolute_start': 535488, 'base64': 'VcScPsZo4L7854w9X1yRvZa4rT7WCAc+cFzyPgu8Wr7bN9W+03i2PeWOqr5F68q+25hSPz7PBz4PmV2+DgqhvERLyTzYRwq/bWcMPrGHDj7z8is+KvoMvrDdrD5e2Q09sn6JvUluIr65rYi9tD2qPh/GGj1j9rG+Gaqbvm0aQb5a/BY+/Uhau124hj7W//C8tBE7vVauSD4voaK+/YCOvhWiYD6XkeQ+HBujPv69yT68UZS926QIPdM18Lx/boS+tc8ivsjmWz6BlA09PQPRPsvVlr7SrAK+SrasvWTElj22zLA+PmcYvhA0XT4bQ8O93YEHPeg2cz6jr6c+lLv1vldVlz5kdkE+G3lfvq57TD6ZwAm+ibd4Pv1wK79HEWE+VoVGPiKdhL0mVzG+CHZOvqxsfD65qIq9HLuCPoHAvD7vG7K91OYfvyc4t72un4c9TrIYPX0WCb5AF8E9MvcsPQHbRL4R6ZW+snDmveJZDb/TIyI+gb6tPpIi4j3iX9S+pNhMvTChMb3mNq88mHErvrQxgj7Fc1k+LyClvkh10zuMbVK+lVw2Pj2T1j6HbsA+f2s7viwrnzxrBrO+dC2MvkDC5j5jycy9PZxsvk5mCr8dAwy/MA5uPQ+1GL03MzS9PjGMvUboXL78+Yk8LrvMPRHkmT4AvI893sx1vphZub1TfAE+wEJhu1yJ8r1/58K+Xh2rvJS2sbsi4wK/zQGLP39GZz7c3CG+5ANRvmD0WTwRs+29ottLP6k9cr1Fbz++j5lGvvmuij02RMe97r9rPqcAib66xes95JT2vYoTQrsme2G+/b/2PD9ZMj8myyW+hNO9PeFBsz7Q2pg+7jDhvhyCaT1gz1u+6dCavXHSirw4Mig+40Hwvp8ao743LBQ+zSWNvi2VTz4oLYC+ISOKPWBEzz7V5G6+BQoLP7c6LT2sq8++ZyroPoi+xb7GTES8l9MJPt89wLwJrvY9gXQ6Pt8y9T7bwrG9OS+JPhZdDz1Qrhc8xThGPprmMD9djwc+RSUZPk2sKL7TYZi7oNLTvqLSqj7puYy+Ce/vPhjdx72/1Ai+YJ+7vv3KBr35m3M+gTMfPS4Hpr1K816+Er56vT6BD78G3sG97cbRPgiRrL5rsCI+GQ8SPbswnL0l1i++cMQBvnfzozqWQ7Y94cZ5Pb5AwD7blPs93O9GvRRDJj4z2Ek+hDkDPtesYj6RQfQ96JLFOsc3uDsRwDm+mIALPjtrDT58zJo+nuIsvttlk777xUY9nfmjvacPcL5JP7O7w06Pvrrxhj27Lxq/b11nPvoBVz0b0rM+4a3LPsKLbb4H9X4+7entPWNiP767sYU9jmcuvqhNNz721d6+tMcovw==', 'data_offsets': [387072, 396288], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.19', 'mapped_name': 'blk.19.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'a67e38d63759d7e4168ad52fdb083a9559c5f37cbca8838c71971ad2b41ff272', 'source_tensor': 'model.llm.attn_res.mlp_queries.19'}, 'mlp_20': {'absolute_start': 553920, 'base64': 'dPIUP+y8tr6DJqI+y4TXvqE3Tz6KmhO+d793PtwiwT1mmTS+lc5Zvga61b5WXHy+tYRtP8L0bL3w75u+JFNdPix+RD21hgm/exNiPbZO3D5XdgK9DOlMvvWZtD5OfoU+NvANvrTwm70/W7C9ejxQPvDzDz5ipcq+Omr+veaSc748ZNo+1qiDvgX81D6lDMq8HKVTvWAxPLuEQ9++mcqLvryr2Tu/BPE+NeSXPq4D7z5UWOA9evecvjDo772dNJI9CXO0PTl9h732oWc+CwkQPtUkCj1Z9Jy9XddKvkBkZz5dYBE/gkTHvQGNB75QRz++vM91Pkd4qT4psCg/xwK+vg9mtD4CxyE+B42Cvr7QQD4L6pK+1qBZPYeLLr8HGq4+qZ4QvkSCxr023bu+9XtjvmMsbD4MDuk9gD0dPv5Vjj5EKDw9TiwWv0bIjT5yuJw8VspuPoMb273TFBy++H/+PcbBrjv8MhG+pFNqvf2c775NM549QLiwPtTisT4odXi+/Uc7vnypQL78m/O84P/avr6lED5AM5k+0KaxvkYsnT1TfS2+IdnyPU+/wD708A4+nOPQvtq6Br79S8a+IxNEvqiW/T6DXK++1e6Qvsj92L76gEa/n7VVvDAXAD5z7Hy9cFYfPoHmj72kxoC9N+dUPu0wxj4e5Qk+RmRCPQUGsz1izAg+FQsDvhY3qL71l4++/xXCPMD4hL3u+7e9/GSNPwL1+Dwsbho9+yuzvk2fCDwAqE++QwkmP8KTxz3iDDk8yKGLvsPKOb0S/LK+k+AnPo69hb1Dyhk9YsObPSM2cryDUVk9wH2EvbCc+j6EXZu91YJKPgtb6z7boEK+rmMwv4iAyT0NOoC+jlCzvgyjaDyii2I9J6vsvkRZTb590BE+yL6RvuTY4rzscDo8BACDPpBaQj539ga+sVUVPzF3jj5th8W+2AY3Ph5PnL6AZwa9uoSqPSs7Zb2NBCW6iFphPp6jpz7vnTK9YC2XPpMc1z3VkYq+fZcSPfEzLT/Rhao+3qC2PCWetL31DXC+V1dXvlXq/zpnU9u+RDIXPkfuer2rYFW+M6qfvuepgD1pAic94hyuvW/VFr66iw+/C8u3PRWQMr9UzBW9CoTmvUBHs773X+k9Uo2GPaTy7zzSmjG+x4IovnMkgT5KrIU991lYPIEj/z7z84Y+b1L5vJLRTj7b0mg+828JP0xmiD66X8u9uQW3PIDqUD19BiC+uTS8vZJ5JD7a2x0+BMyNvFkH/b7hkF8+krujvcDF/b1+SFe9ITxkvd2LiL1codi+5ZJzPn4kTb1BWqs+jzL/PlT/X76YGmQ+YESSvNnbwb0VGhM/q9KovbzuNT420Oe9Tj+Tvg==', 'data_offsets': [405504, 414720], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.20', 'mapped_name': 'blk.20.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '332d6afb7de86c540fec9a882d8dd4924d3650f6004a8b013d011d6af7523867', 'source_tensor': 'model.llm.attn_res.mlp_queries.20'}, 'mlp_21': {'absolute_start': 563136, 'base64': '06CAPUg/4r37xg8/pY46vh5UST4hWWa+OhXzPoPWHz65tae+884+vrnFm75HO1C9jdpyP2Mxnb2fwIS+DUkBPvdPub00Mze+N3d9POsnpj7GXzA93n7bvsKLhz7fBuE+Q1mMvlQo2z0gDVO+VC0GPmdqMT5bugC/tokLvpJbOryJ9hM/A+a1vElDvD7gCg2+V3HJPU2EBz5x9wW/dQPGvujDyb2+Aig/RF4XPhvq8T5uQ7g+caYpvjX1Sb5EUww+wpiNPZbVWryRALw+d+UTPQgStT63CYg8MEOAusNTFz5ssyg/Pd5Mvu6yGb4CaYG9jXrhPTFPgD53Vyo/5Mu7vsuVjj52JCE++BihvmSkJD5wB+a8AoSzvZ59Pr9g/V8/00mfvmvXGL6qZ/W+Ka/YvVv68jwm+I89EGRzPElvqT05jQY7qeUEv6mkaj5s3OG9J5vOPW1xVL1Lfdi9g4N6Pj9GBj5BdAe8e16XvqSUtb6Mz3q9oCMQPmQLLj0v0Ye9ijygvl6DVr56kf89nJDOvgfOuz6ZXdo+ABiXvu8JRT3eJSS+o/TcPT0g2T5LDVc+DqWRvtfD3r07FLe+akCYvmvl0j6QBpW9cnY6vg/qF7/AYvS+SrkJvgfu7T1/tho9xitpPn8rKTsDJlU9ZLRgPg7tfz4Ovgs9uwCNPowwmj4GmTg8IGdevnnwzr7Jw1K+XaMNvq3r/L3gMsM+QWVUP1eG/rys4VK+QeZ2voqqUL3ZKsG+juD9Pt0rNT2cZxQ+quuDvp2oFT51ckS+ncnjPeztMr2pMLW9BwPIvITyc75WE6M93EYIvhNvcT73cQI+j0/WPR2sEj+IN6G+9lBGvzhgCD2wE3O+OT9AvvQ7mT7ZSPs73AqVvmLQnr45NX4+XzMTvnWpqz2atzQ+uBGUPpR5lT6sYRW+re2OPoOLqT5KKVK+3zsOvnqMkb4W/Y+94lhwPlZCuLz7OBg+7th1Pojndz5DSia9EaikPqm9QD43l2e+kFEIPvwa+T5yQZo+0fj7vIiORL6L2jK+M3ldvbPrJzxrCpG+YWUjPbnAhb6DZ5C+3OazvplOgT1wUHg9P8FQvvuzhb6O1Qi/TAopPGNOBb8EOXq+3DjFPVlt3L4PDaI9NWejPXpdRL6RMcq+1TGAOsCk0L3oQRU+wwU4PkD2AT4THJQ+vzO9POM/iD6uCrg9CIMiPzIIlD5694m+9/MFvdwD4rxr1bG+GgsavHSNLb4c8BW+MTp2Pvfvk76WAeg9CYirvCs19zwyHCO+eWcWvnf9AD7wpgO/ZMHWPg7GgT6ItjE+QYrwPm8Usr5vMxg+7LSivIV8iL4i4P0+K0MJPRABxj64Pka9lNabvg==', 'data_offsets': [414720, 423936], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.21', 'mapped_name': 'blk.21.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '31f6dd722249e493f7fffc9fd72edffd6b91ec4501e277bf1a8a222f4ec6c40b', 'source_tensor': 'model.llm.attn_res.mlp_queries.21'}, 'mlp_22': {'absolute_start': 572352, 'base64': 'ZhkSPuELOz4PNSM/auljvg1GSD3m13y+ZdRXP1T77j49h6a+dE9RPScE2766AP68zBFIP+lY3b2G+0q9jIG3PWq1jL0fDaS8DtFCvmTVhz1R4ti6Qcyhvpc9rz6q3Rg/Rjowvlunpz5g/gK+a7CRPvSqgT726Yq+ADETvj8hrT1kJgU/rcxePp0kZz6zb3i9H4e2PkhC1j7+0v2+cvBGvn+vqb738DQ/sXCsPpaV6T6lMx0/UK1Evvbpib3puHs+OLUDvXtlFD53Cro8sOK3PvlpDj9qH1G8S7jaPL/PNj7L0d4+RGkCv3a2j77nPxI8WRsTPhYHvz4x4cU+BuT1viqayj1svZk+SvZhuzyYxj3zoc68EhvqvkqmG7/ZOIY/jJzPvqiQ+jw+N+q+LhoVvoK8Lz5kCwg+aXwDvusU573Ghfc8cknvvnis4jw8WQ6/FX2zPBgNhrzY+XC9PcuQPjUcij6xwOg7ap8Tvnjdjb6dug2+W+Q8PjlHHr6pXAC+2SSkvsqab77RxNk+JsK9vpcXoj76doA+2FBRvvIHJD3cJ0i+MI2aPQ3xtD6bcjo+Z/bhvm96GL0bqEi+F9MaPYj+pz51rLK8HPdtvhKzeb+9NdS+xrotvtnb3j1nLZG7tZhBPpefub0WG3u90zZ9PUYWRT7QO9C94dvLPaOvlD6yrds62DSZvljbmL5YbQ2+kRCrvhI7Tj5cEvw9odVsP9/jZr7GOtU8fEwrvvCzl727qYG+0vqYPhbQFzs6udA9tiyUuxWEnj1U3iu+zFFbPsruyLzWKcw9XlqKPZ73/77IdMe9a/ifvshx2D3GNvY9WATXveG57z4jLzc9EB18vkYCuD2p+oC+obeKvldPdD1NWFo+iexGvOudxL4j+RW91RbfPCC8Rj7JTHS9PqqBPkNZCr3Sdxm+ey0LPvmvNT4ctGG8BQFhvtI6Eb/j8qS9JfaePivo773QbGQ9DHtTPov6kT5T3/C81DiWPmP69r1S00W9wihZPB91sDwNxDY+yQeJPgiDxb3CKE88SFHxvkHUxb1fmH2+NqyCvJn5lb4V9aS9X3vRvvXQKj5WVbY8FivKvSIx4L4P8g6/rfivvP1Shb6sIN2+BdrrPn+VZr5Qwc67WZe+u/0UmL5CVXS+/4wzvse5U76p1rA+DEooPgjr3z5G/pA9nrYKvcW8ED6Rglq++vz2PnQYgz4pceS+BfNgPEIWn76Y2GC+SD+iPbXTEL5ozaO+dleIPgUAkr4mncM9/d3rPdaRgbzYPIS98B4ovRTpKD5zYiG/jn3xPqDDZT4PD0e+1um3Prq1gL6Ajmu9dJGVvfNEoTwm9gE/SQ5DPp5Q4z5nDZA+JlDUvg==', 'data_offsets': [423936, 433152], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.22', 'mapped_name': 'blk.22.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'cece8da83cfee1d4a871b7a074cdd190989c76d49ce9eee7d5ccdc8f5de1f4ca', 'source_tensor': 'model.llm.attn_res.mlp_queries.22'}, 'mlp_23': {'absolute_start': 581568, 'base64': 'V98rvhXzSz6Fk70+60ixvh2Mfr4lPE++zKMdP3t7BT9KKiS/hjDKPupiGr97Cow9zfJJPnwCBr7w+cK8hAAaPi5Wgb6BzIM9Wfunvp/LDb07SPk+ogHrvSufhz7iaeY+ujHjPGgdHT7pig2+WaLxPJMirj6H/Yu+LD9Evt9/vT7v1OM+4VBfPr2VFTraVs4+yGJVPxp3iT732OW+nlkTvpBGjLy5/4E/LbtDvaBNTr7T4Bc+oP+6vqqVZr7F00M9lli3Pus8ij760Wq+AMnuPfh0rj5WjzI+7U0ZP49JTjuDNIM8hmjOvijwzL2z6p++Os7cPvd08D69cl69WRjuvqSflj6JpHc+9HaEPu0EJ75pa1W+KTEnv125LL9XXWg/bFPuvsOrPz5DZ4W+mkGrvSkNoD4Q6g6+gUGLvgtf5L7pFqy+GHi3vmCnQL52aWy92tR2vBXtH74GhGa9IuQjPorFKr76tY2900b6vck2+b5Cqzy+jEpqPlo2Qr4f7b29qlurvuwvDb6VQhQ+R6aDvn0lKT1Mj88+qu0ovhzNXbwJR4K+k5fYvQTrqT4VM3Q+1GVxvvJI8zy60KS9rUKFPve5jz7Yal++eAmVvs8pab9Onmm+63prvbC3bb4lQHU9z/TSPtOU1Lw5JjC9gQC6vsT4/j0Pwhu+d9sKvrXpZz25LJ0+T7iLvi4wvjzYQMG+I7ZRPS72LT4dZi6+CDVmP4AJm777VSw+X4SMvqDdlb2Kjis9o+C1Pt71Yj5BJhe+OYzNvbl6hTw6nBU82Xc7PjIN/b15aBM9n+vFuxZPj76r/Se+oY0zv6tkzjxIC+060kJNPcB8rz4skvM7XGEsPmp00z0cFwa/PW38vmtxoz7snda+GCIPPgK2yr35Dik+7kybPdKLrL5dLvi9V0X1vJMo7j3aBHW+S4ymPo/i2b7qNHK+IicBvhgsCL9CIBS98B+zPSLBXb6cSO49FgNFPuAOvz40qQg9pOzRPhkcVr7j1Qw96e5iPZ3yCj2ZUzw+41bBPk5olL05gdY9D9c8vv1d572Zmbu+dfdwvU7S+r2hwJS+UztYvwYjBz2Lzae9eqYSv6zYEb//7Z++adgKPgklCr65YXm9FoisPsP9l7w1Q1g+sIVGPbPd775GZpe9ne4hvWhQFb6vUK4+L222PQnj8D1iJXS9gAcRPk9/JD4nQCe+dzGrPqH1mD67KtC+mvT9PRPpYb8530q++tKPPv4uyr4ynoG87JURP7vGJb5j2zO9tV5bPtm/2L3MiLM+7mlBPmswqj0KyS+/W1UWPzaQsT5UE7a+ZZcBvLQLnL4RBbO9g0OqvjkVi75z7iA/FkFpPoCR8j7fJ40+sa/cvg==', 'data_offsets': [433152, 442368], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.mlp_queries.23', 'mapped_name': 'blk.23.ffn_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': 'ad80fecba5fdfb9a0f3bbbedb1013cd29b1c6d4159cd15a88d32bf60f73a31fb', 'source_tensor': 'model.llm.attn_res.mlp_queries.23'}, 'outq': {'absolute_start': 655296, 'base64': 'vf0eu+LDgD1DVyQ+FO+Uvqk/lr0QfGu91ncXPzscLD/bt0W/z5mOPcWdAL8dhos+S1zPPkHDsr1XRbA78aEXu3RUpL31Oq+9ynIOvhBcrb7cb1k/1rphPhpaMz6yutw+sBwtvkMjFj4U/dw9boOnPI41fj5GcYC+B3Gkvhdnoj7YsvI+x/ImPlBXCz70xpQ+n2XBPwIcCT+b7ye+L20cvpviHb7x+p0/3FdpPkpdmD5zZ/s9dtC/vlITGb5mLUY9prJVP2Dmkj6UX5g9wnKFPjbAgL1nkHU+l9Z1PTFBkT3e5v89UDlnvmyDRb7q+0K/qbm2Pt/3tj0Hm9G9SQPVu1zgqz4M6D8+RygQvadITb5vfB++BYkhvwHwuL5++lA/C0HMvpQ7pL0kOI6+6slHvoSEDz4zrwg819qUvmijI76WMpO+pFLzvso5Ij6L8z2+TNBhO8UoWL0AKoY+p06RPdpGub17pvA9X7n+PaFJoL5mrLO9h0oEP2GIhr4EnVI+JwEKv43aIT2+G1q+zJuCvgkE4j5aUwg/VynvvUxY2L1e5mq+yAFkPjNJrj57/LU+ZSRwvpMrZT7dipu7HxUxvi9wlD4n8dE9EYPGvlfxKL9v6RO/iB71vZzP9b4vvP89Q0oSvmIoFz5+w3w+M3C2vSHh3z6du9U9KXCzvBVKEj4GQ44+bx4TvkHhaLyFAe6+RQb7vV8IHT4WQBW/sleqP175ObzfLnW96IEDv/o7FD4LhLW94wPHPZdIDD/jl1a9Gwt1POLGRb5UoRW/m3lMPePXur4KvO89x320vmQwVb6roEY99nQAvzhou75mgmS+L5YxvqfxrT7XBri+PFCSvrrsgT0R/z6/qB2HvmmXED+L5Yo8zCVzPolA3j2pnyY+6NZfvY2ZHb10XGG+krQqPkW6MT30Huy8CARnPuXUHb6sAUW+kVjJPr9yub5HmmI8iMsiPv0BRD0kjHA+QKiTPtstij8bHxY+JnQDP6aQy70M/Ek+NuYTPS0qGj+52JY+3vdoPpiikbwtgFw8ZMiqPqZ0L70DpLA9xHwfPjuOmb3itIW+pNpNvwR25D2a0+Q8GqGVvogVCL+ysye+iCn1vKSUET5WwQu9KOS+Pl3ltL4MWAE+FT3rPQXIJ79qDx++0nP1vMK4Wz3aeZI+ddsXPg4CIj4Lj6A9R4kKPmAjzD7g75C8GAviPt5r9T25QHi+UTSnvcY6e7/WRr6+y1MvPpUF+j7d/2K9lTMAPzyAuL3cjAi9C6NsvgoxK72ACRg+ne8APthEfz0bKSi/bUfHPtd3Jj/uCAG+ZVwCP2aB174SE8g9MEWivuJQn76k6TW+3n2jvfRwIT9uyxs/GQv3vg==', 'data_offsets': [506880, 516096], 'dtype': 'F32', 'filtered_tensor': 'model.attn_res.output_query', 'mapped_name': 'output_res_query.weight', 'shape': [2304], 'slice_bytes': 1024, 'sha256': '9488a8cffe7fa33e0abdecc53ca5b52541f04a88b338cb2b87d9d4b0ec453411', 'source_tensor': 'model.llm.attn_res.output_query'}}

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks", "constants_sha256",
    "converter_sha256", "cross_check_output_sha256", "cycle_audit_required",
    "description", "differing_bytes", "finite_values", "frozen_on",
    "full_checkpoint", "gguf_writer_sha256", "info", "item_b", "lazy_sha256",
    "no_engine_run", "no_graph_execution", "no_timing", "note",
    "real_weight_slice", "scope", "slice_check_counts", "slice_count",
    "speed_claim", "summary_path", "tensor_mapping_sha256", "verdict",
}

STATIC_CHECK_NAMES = [
    "frozen_contract", "frozen_checker_sha256", "contract_summary_path",
    "slice_coverage", "cross_check_identity", "frozen_header_provenance",
    "transitive_source_pins", "converter_live_sha256", "base_live_sha256",
    "tensor_mapping_live_sha256", "constants_live_sha256", "lazy_live_sha256",
    "gguf_writer_live_sha256", "dependency_pins", "converter_needles",
    "embedded_slice_blobs", "slice_identity", "reference_spec", "scope_flags",
    "summary_expectations", "no_network", "no_probe_read",
    "file_read_allowlist", "committed_summary_authentic",
]
SLICE_CHECK_NAMES = ["slice_" + name for name in SLICE_KEYS]
AGGREGATE_CHECK_NAMES = ["all_slices_bit_exact"]
TAIL_CHECK_NAMES = [
    "sentinel_write", "run_completed", "summary_shape",
    "committed_summary_digest", "verdict_integrity",
]
CHECK_NAMES = STATIC_CHECK_NAMES + SLICE_CHECK_NAMES + list(CROSS_CHECK_NAMES) + AGGREGATE_CHECK_NAMES + TAIL_CHECK_NAMES

NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
FILE_READ_ATTRS = {"read", "readline", "readlines", "read_bytes", "read_text", "open", "mmap"}
FILE_READ_ALLOWLIST = frozenset()
HEX_DIGITS = frozenset("0123456789abcdef")
IMPORT_GATE_CHECKS = tuple(STATIC_CHECK_NAMES)
_CONVERTER_CACHE = {}


def rq_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def rq_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def rq_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = rq_json_bytes(payload)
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


def rq_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(
            path, rq_json_bytes(rq_fail_closed_summary(rq_display_summary_path(REPO_ROOT, path)))
        )
        return True
    except OSError:
        return False


def rq_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def rq_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def rq_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def rq_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def rq_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def rq_strip_embedded_content(facts):
    """Project embedded base64 payloads down to their frozen metadata."""
    if not isinstance(facts, dict):
        return facts
    out = dict(facts)
    section = dict(out.get("slices") or {})
    for name, detail in section.items():
        if isinstance(detail, dict):
            section[name] = {key: value for key, value in detail.items() if key != "base64"}
    out["slices"] = section
    return out


def rq_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def rq_build_summary(verdict, blocker, checks, counts, info, differing, finite,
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
        "cross_check_output_sha256": CROSS_CHECK_TARGET,
        "base_sha256": None,
        "lazy_sha256": None,
        "constants_sha256": None,
        "tensor_mapping_sha256": None,
        "gguf_writer_sha256": None,
        "slice_count": len(SLICE_KEYS),
        "slice_check_counts": {
            "total": len(SLICE_CHECK_NAMES),
            "passed": 0,
            "failed": len(SLICE_CHECK_NAMES),
        },
        "differing_bytes": differing,
        "finite_values": finite,
    }


def rq_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = rq_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], 0, 0, summary_path,
    )
    summary["sentinel"] = True
    return summary


def rq_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = rq_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def rq_check_slice_coverage(facts):
    slices = facts.get("slices") if isinstance(facts, dict) else None
    return (
        isinstance(slices, dict)
        and set(slices) == set(SLICE_KEYS)
        and all(isinstance(slices.get(name), dict) for name in SLICE_KEYS)
    )


def rq_check_embedded_slice_blobs(facts):
    try:
        section = facts["slices"]
        if set(section) != set(SLICE_KEYS):
            return False
        for name in SLICE_KEYS:
            entry = section[name]
            if set(entry) != (EXPECTED_SLICE_META_KEYS | {"base64"}):
                return False
            encoded = entry["base64"]
            if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                return False
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
            if len(raw) != SLICE_BYTES or rq_sha256_bytes(raw) != entry["sha256"]:
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def rq_check_slice_identity(facts):
    try:
        section = facts["slices"]
        if set(section) != set(SLICE_KEYS):
            return False
        starts = []
        for name in SLICE_KEYS:
            entry = section[name]
            want = EXPECTED_SLICE_FACTS[name]
            if entry != want:
                return False
            start, stop = entry["data_offsets"]
            if not rq_is_int(start) or not rq_is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            shape = entry["shape"]
            if (
                not isinstance(shape, list)
                or not shape
                or not all(rq_is_int(dim) and dim > 0 for dim in shape)
            ):
                return False
            span = 1
            for dim in shape:
                span *= dim
            if entry["slice_bytes"] != SLICE_BYTES or entry["dtype"] != "F32":
                return False
            if stop - start != span * F32_SIZE:
                return False
            if entry["slice_bytes"] > stop - start:
                return False
            starts.append(start)
        if len(set(starts)) != len(starts):
            return False
        intervals = sorted(tuple(section[name]["data_offsets"]) for name in SLICE_KEYS)
        if any(intervals[i][1] > intervals[i + 1][0] for i in range(len(intervals) - 1)):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def rq_check_cross_identity(facts):
    try:
        cross = facts["cross_check"]
        if set(cross) != set(EXPECTED_CROSS):
            return False
        for name, want in EXPECTED_CROSS.items():
            entry = cross[name]
            if set(entry) != set(want) or entry != want:
                return False
            slice_key, digest = M57_CROSS[name]
            if facts["slices"][slice_key]["sha256"] != digest or entry["sha256"] != digest:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def rq_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
    )


def rq_check_live_hash(path, expected):
    return path.is_file() and rq_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def rq_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def rq_check_converter_needles(root, facts):
    text = rq_read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == CONVERTER_NEEDLES and all(needle in text for needle in pinned)


def rq_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def rq_check_reference_spec(facts):
    return isinstance(facts, dict) and facts.get("reference") == EXPECTED_REFERENCE


def rq_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def rq_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def rq_check_no_network():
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


def rq_check_no_probe_read():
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


def rq_check_file_read_allowlist():
    """Static self-check: every attribute-based file read is on an allowed receiver."""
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


def rq_check_summary_shape(summary):
    """Re-derive structure and counts from the checks dict; values are not trusted."""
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
        or not all(rq_is_int(value) for value in counts.values())
        or counts != rq_verdict_counts(checks)[2]
    ):
        return False
    slice_counts = summary["slice_check_counts"]
    slice_passed = sum(1 for name in SLICE_CHECK_NAMES if checks.get(name) is True)
    if (
        not isinstance(slice_counts, dict)
        or set(slice_counts) != {"total", "passed", "failed"}
        or not all(rq_is_int(value) for value in slice_counts.values())
        or slice_counts != {
            "total": len(SLICE_CHECK_NAMES),
            "passed": slice_passed,
            "failed": len(SLICE_CHECK_NAMES) - slice_passed,
        }
    ):
        return False
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required",
                "frozen_on", "summary_path", "item_b", "cross_check_output_sha256"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    for key in ("base_sha256", "lazy_sha256", "constants_sha256", "tensor_mapping_sha256",
                "gguf_writer_sha256", "converter_sha256"):
        if not rq_is_sha256(summary[key]):
            return False
    if summary["cross_check_output_sha256"] != CROSS_CHECK_TARGET:
        return False
    for key in ("differing_bytes", "finite_values", "slice_count"):
        if not rq_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["slice_count"] != len(SLICE_KEYS):
        return False
    return "sentinel" not in summary


def rq_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = rq_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != FROZEN_TRANSITIVE_FILES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def rq_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = rq_collect_source_snapshot(root, facts)
    return ok


def rq_decode_slices(facts):
    section = facts["slices"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in SLICE_KEYS
    }


class _RQSnapshotLoader:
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


class _RQSnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M65: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _RQSnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _rq_preload_external_modules(root=None):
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
            import transformers as _rq_tf
            getattr(_rq_tf, "AutoConfig", None)
        except Exception:
            pass
    finally:
        sys.path[:] = saved_path


def rq_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m65_conv_" + rq_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def rq_install_snapshot_loader(root, snapshot, converter_path):
    _rq_preload_external_modules(root)
    module_map, prefix = rq_build_module_map(root, snapshot, converter_path)
    finder = _RQSnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def rq_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def rq_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = rq_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M65: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M65: converter source is not in the pinned snapshot")
    key = (str(path), rq_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = rq_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    saved_pycache_prefix = sys.pycache_prefix
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(
        Path(tempfile.gettempdir()) / ("_m65_res_query_pycache_" + rq_sha256_bytes(str(path).encode("utf-8"))[:12])
    )
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _RQSnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        sys.pycache_prefix = saved_pycache_prefix
        rq_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def rq_make_minimal_instance(module):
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
    return dummy, gguf


def rq_f32_enum_ok(value, gguf):
    """Strict F32 enum: reject bool and int lookalikes that compare equal to zero."""
    return (
        type(value) is gguf.GGMLQuantizationType
        and value == gguf.GGMLQuantizationType.F32
        and int(value) == 0
    )


def rq_torch_f32_bytes(raw):
    """Torch interpretation of the embedded F32 bytes."""
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    return tensor.numpy().tobytes()


def rq_python_struct_roundtrip(raw):
    """Independent F32 decode: struct.unpack followed by struct.pack, no torch."""
    values = struct.unpack("<%df" % (len(raw) // F32_SIZE), raw)
    return struct.pack("<%df" % len(values), *values)


def rq_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


def rq_run_slice_checks(facts, module, blobs, info):
    """Call the real converter and independent references on all 48 slices."""
    result = {name: False for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES}
    differing = 0
    finite = 0
    leading = {}
    try:
        dummy, gguf = rq_make_minimal_instance(module)
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
        for name in SLICE_KEYS:
            entry = facts["slices"][name]
            raw = blobs[name]
            filtered, _ = module.Inkling2LoopModel.filter_tensors((entry["source_tensor"], lambda: None))
            mapped = tensor_map.get_name(filtered) + ".weight"
            quant = dummy.tensor_force_quant(entry["source_tensor"], mapped, None, 2)
            shape = tuple(entry["shape"])
            span = 1
            for dim in shape:
                span *= dim
            full = torch.arange(1, span + 1, dtype=torch.float32).reshape(shape)
            values = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
            full.view(-1)[:VALUES_PER_SLICE].copy_(values)
            emitted = list(dummy.modify_tensors(full, filtered, None))
            emitted_ok = len(emitted) == 1 and emitted[0][0] == entry["mapped_name"]
            emitted_bytes = None
            if emitted_ok:
                emitted_tensor = emitted[0][1]
                emitted_ok = (
                    emitted_tensor.dtype == torch.float32
                    and tuple(emitted_tensor.shape) == shape
                    and emitted_tensor.numel() == span
                )
            if emitted_ok:
                emitted_bytes = emitted_tensor.contiguous().view(torch.uint8).numpy().tobytes()
                full_bytes = full.contiguous().view(torch.uint8).numpy().tobytes()
                emitted_ok = (
                    emitted_bytes == full_bytes
                    and emitted_bytes[:SLICE_BYTES] == raw
                )
            torch_bytes = rq_torch_f32_bytes(raw)
            python_bytes = rq_python_struct_roundtrip(raw)
            diff = 0 if emitted_bytes is None else rq_count_differing_bytes(emitted_bytes[:SLICE_BYTES], raw)
            diff = max(
                diff,
                rq_count_differing_bytes(torch_bytes, raw),
                rq_count_differing_bytes(python_bytes, raw),
                rq_count_differing_bytes(torch_bytes, python_bytes),
            )
            differing += diff if rq_is_int(diff) and diff >= 0 else 10 ** 9
            values_torch = struct.unpack("<%df" % VALUES_PER_SLICE, torch_bytes)
            values_python = struct.unpack("<%df" % VALUES_PER_SLICE, python_bytes)
            n_finite = sum(1 for value in values_python if math.isfinite(value))
            finite += n_finite
            leading[name] = emitted_bytes[:SLICE_BYTES] if emitted_bytes is not None else b""
            result["slice_" + name] = bool(
                filtered == entry["filtered_tensor"]
                and mapped == entry["mapped_name"]
                and rq_f32_enum_ok(quant, gguf)
                and emitted_ok
                and torch_bytes == raw
                and python_bytes == raw
                and rq_sha256_bytes(torch_bytes) == entry["sha256"]
                and rq_sha256_bytes(python_bytes) == entry["sha256"]
                and diff == 0
                and n_finite == VALUES_PER_SLICE
                and all(math.isfinite(value) for value in values_torch)
            )
        matched = sum(1 for name in SLICE_CHECK_NAMES if result[name] is True)
        result["all_slices_bit_exact"] = bool(
            matched == len(SLICE_KEYS) and differing == 0 and finite == TOTAL_FINITE_VALUES
        )
        if matched == len(SLICE_KEYS) and result["all_slices_bit_exact"]:
            info.append(
                "live export: %d/%d real F32 banks pass filter_tensors, TensorNameMap, strict "
                "F32 force-quant and modify_tensors leading-slice byte pass-through"
                % (matched, len(SLICE_KEYS))
            )
        else:
            info.append(
                "live export FAILED: only %d/%d real F32 banks passed; no claim that all 48 "
                "banks pass converter export byte pass-through (NO_GO)" % (matched, len(SLICE_KEYS))
            )
        info.append(
            "finite and bytes: %d/%d F32 values finite, %d differing bytes across %d slices"
            % (finite, TOTAL_FINITE_VALUES, differing, len(SLICE_KEYS))
        )
    except Exception as exc:
        info.append("slice_checks_exception: %s: %s" % (type(exc).__name__, exc))
    return result, differing, finite, leading


def rq_run_cross_checks(facts, blobs, leading, info):
    """Reproduce the four frozen M57 digests from the embedded M65 slices."""
    result = {name: False for name in CROSS_CHECK_NAMES}
    try:
        cross = facts["cross_check"]
        for name, (slice_key, digest) in M57_CROSS.items():
            entry = cross[name]
            raw = blobs[slice_key]
            result["cross_check_" + name] = bool(
                entry == EXPECTED_CROSS[name]
                and facts["slices"][slice_key]["sha256"] == digest
                and rq_sha256_bytes(raw) == digest
                and rq_sha256_bytes(rq_torch_f32_bytes(raw)) == digest
                and rq_sha256_bytes(rq_python_struct_roundtrip(raw)) == digest
                and leading.get(slice_key) == raw
            )
        matched = sum(1 for name in CROSS_CHECK_NAMES if result[name] is True)
        if matched == len(CROSS_CHECK_NAMES):
            info.append(
                "M57 cross-check: all four frozen digests reproduced, %s"
                % ", ".join("%s %s" % (name, digest) for name, (_, digest) in M57_CROSS.items())
            )
        else:
            info.append(
                "M57 cross-check FAILED: only %d/%d frozen digests reproduced (NO_GO)"
                % (matched, len(CROSS_CHECK_NAMES))
            )
    except Exception as exc:
        info.append("cross_check_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def rq_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = rq_verdict_counts
    trusted_build_summary = rq_build_summary
    trusted_json_bytes = rq_json_bytes
    trusted_write_json = rq_write_json
    trusted_sha256_bytes = rq_sha256_bytes
    trusted_check_summary_shape = rq_check_summary_shape
    trusted_fail_closed_summary = rq_fail_closed_summary
    trusted_neutralize_summary = rq_neutralize_summary
    trusted_display_path = rq_display_summary_path
    trusted_load_module = rq_load_converter_module
    trusted_run_slices = rq_run_slice_checks
    trusted_run_cross = rq_run_cross_checks
    trusted_restore = _rq_restore_trusted_state
    trusted_check_transitive = rq_check_transitive_source_pins
    trusted_collect_snapshot = rq_collect_source_snapshot
    trusted_slice_coverage = rq_check_slice_coverage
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
    uncommitted_bootstrap = bool(bootstrap and not rq_is_canonical(summary_path, root))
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
        checks["frozen_contract"] = rq_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            rq_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["slice_coverage"] = trusted_slice_coverage(facts)
        checks["cross_check_identity"] = rq_check_cross_identity(facts)
        checks["frozen_header_provenance"] = rq_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = rq_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = rq_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = rq_check_live_hash(
            root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256
        )
        checks["constants_live_sha256"] = rq_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = rq_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["gguf_writer_live_sha256"] = rq_check_live_hash(root / GGUF_WRITER_REL, GGUF_WRITER_SHA256)
        checks["dependency_pins"] = rq_check_dependency_pins(facts)
        checks["converter_needles"] = rq_check_converter_needles(root, facts)
        checks["reference_spec"] = rq_check_reference_spec(facts)
        checks["embedded_slice_blobs"] = rq_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = rq_check_slice_identity(facts)
        checks["scope_flags"] = rq_check_scope_flags(facts)
        checks["summary_expectations"] = rq_check_summary_expectations(facts)
        checks["no_network"] = rq_check_no_network()
        checks["no_probe_read"] = rq_check_no_probe_read()
        checks["file_read_allowlist"] = rq_check_file_read_allowlist()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        if integrity_ok:
            ok, source_snapshot = trusted_collect_snapshot(root, facts)
            checks["transitive_source_pins"] = ok
            if ok:
                module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
                blobs = rq_decode_slices(facts)
                computed, differing, finite, leading = trusted_run_slices(facts, module, blobs, info)
                for name in SLICE_CHECK_NAMES + AGGREGATE_CHECK_NAMES:
                    checks[name] = bool(computed[name])
                cross = trusted_run_cross(facts, blobs, leading, info)
                for name in CROSS_CHECK_NAMES:
                    checks[name] = bool(cross[name])
            else:
                info.append("transitive source pins failed; no external module was imported")
        else:
            info.append(
                "integrity gate closed: external converter and gguf modules were "
                "not imported; all live checks are False"
            )
        trusted_restore()
        if checks.get("all_slices_bit_exact") and integrity_ok:
            info.append(
                "evidence: real HF residual-query slices from %s, header len %d, data base %d, "
                "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
                % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
            )
        else:
            info.append(
                "evidence: embedded residual-query bytes are NOT authenticated as real HF "
                "slices on this NO_GO run; no provenance or parity claim is made"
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
        if checks.get("all_slices_bit_exact") and all(checks[n] for n in CROSS_CHECK_NAMES):
            info.append(M57_RELATIONSHIP)
            info.append(DOC_NOTE)
        else:
            info.append(NO_GO_RELATIONSHIP)
            info.append(NO_GO_DOC_NOTE)
        info.append(CYCLE_AUDIT_REQUIRED)
        checks["run_completed"] = bool(
            checks.get("all_slices_bit_exact") and all(checks[n] for n in CROSS_CHECK_NAMES)
        )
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
    if rq_is_canonical(summary_path, root) and not bootstrap:
        checks["committed_summary_digest"] = (
            trusted_sha256_bytes(trusted_json_bytes(assemble(SUMMARY_REL))) == EXPECTED_SUMMARY_SHA256
        )
    summary = assemble()

    # Fail closed even if external code mutated module globals during import.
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


def rq_print_summary(summary):
    counts = summary["check_counts"]
    slices = summary["slice_check_counts"]
    print("%s %d/%d" % (summary["verdict"], counts["passed"], counts["total"]))
    print("verdict: " + summary["verdict"])
    print("blocker: " + summary["blocker"])
    print("slice checks: %d/%d" % (slices["passed"], slices["total"]))
    for name in sorted(summary["checks"]):
        print("  %-36s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %d" % summary["differing_bytes"])
    print("  finite_values: %d" % summary["finite_values"])
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def rq_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def rq_main(argv=None):
    trusted_run = rq_run_check
    trusted_print = rq_print_summary
    args = rq_parse_args(argv)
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
    "rq_load_json", "rq_json_bytes", "rq_write_json", "rq_neutralize_summary",
    "rq_sha256_bytes", "rq_is_sha256", "rq_is_int", "rq_display_summary_path",
    "rq_is_canonical", "rq_strip_embedded_content", "rq_verdict_counts",
    "rq_build_summary", "rq_fail_closed_summary", "rq_check_frozen_contract",
    "rq_check_slice_coverage", "rq_check_embedded_slice_blobs", "rq_check_slice_identity",
    "rq_check_cross_identity", "rq_check_header_provenance", "rq_check_live_hash",
    "rq_read_text", "rq_check_converter_needles", "rq_check_dependency_pins",
    "rq_check_reference_spec", "rq_check_scope_flags", "rq_check_summary_expectations",
    "rq_check_no_network", "rq_check_no_probe_read", "rq_check_file_read_allowlist",
    "rq_check_summary_shape", "rq_collect_source_snapshot", "rq_check_transitive_source_pins",
    "rq_decode_slices", "rq_torch_f32_bytes", "rq_python_struct_roundtrip",
    "rq_count_differing_bytes", "rq_make_minimal_instance", "rq_f32_enum_ok",
    "rq_run_slice_checks", "rq_run_cross_checks", "rq_load_converter_module",
    "rq_build_module_map", "rq_install_snapshot_loader", "rq_remove_snapshot_loader",
    "_rq_preload_external_modules",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _rq_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(rq_main())
