#!/usr/bin/env python3
"""Offline, fail-closed real-weight F32-forced attention helper export gate."""

from __future__ import annotations

import argparse
import builtins
import ast
import base64
import hashlib
import importlib.machinery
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

# Standard-library and third-party modules the pinned converter and gguf tree
# import. Load them before the snapshot loader is installed so the loader can
# refuse every other unpinned module without breaking the real converter.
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
CONTRACT_REL = "tools/audit/CONV_CLIP_F32.json"
SUMMARY_REL = "tools/audit/M60_CONV_CLIP_F32_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
EXPECTED_TRANSITIVE_SOURCES = {
    "conversion/__init__.py": "01674d45212a46afe040497f35c38d877cd6929dcf1106c39bf4580e7f13f699",
    "conversion/afmoe.py": "d1d91663fd703614b242ddcd6c4f14907068e19539113d5dde7db87258cb46ae",
    "conversion/arctic.py": "0f81fda5dfdcca4859c6955270d2d7c352ffd20c0a64c4fc4f557cb24d40b556",
    "conversion/baichuan.py": "698f48eab3fffb30226ef8ccd69fd4544ca7cac070fb44e50e70e60d235aae1d",
    "conversion/bailingmoe.py": "719ea7b699d1df9351fb67af5041a188705540a94d84aa554322493c33dcc163",
    "conversion/bailingmoe3.py": "6a29102ec553d62596a74516df27b26392626f6a525f821b684cd596d10773d0",
    "conversion/base.py": "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef",
    "conversion/beam.py": "95c98b589ce5894f62f3bf97eb244d7b3e4469243d218956582b211e705c184e",
    "conversion/bert.py": "13d46d473f62f766adc68297516d7a29f3b401f17e0d4b293c561bbba1d33faf",
    "conversion/bitnet.py": "175b64e46105466314e0382ecafb02ebc73db732b8c582604f20ee4f9ab6caa5",
    "conversion/bloom.py": "cf17a9c8717c45121c843112dfce7a2fd2aeab060158fb6349f50397f4963c1d",
    "conversion/chameleon.py": "96db50d7987eaeb7ac720680577aa1fc97616afc5cb1dbcbf24bd29991a18d34",
    "conversion/chatglm.py": "29022b2ce9b177beef8a18e50e56f983b1a5e7b660d3b06cd3bfad10604bdaa1",
    "conversion/chatterbox.py": "a922a6dbb2243c7e1f77d9223f66f064aba711274deb18021551fac8eba3cf2a",
    "conversion/clef.py": "b8d3729aa734c9a91e1fcb31487677dc8a3dfd37e6d109045e548cc067032543",
    "conversion/clover.py": "975125388ad8935686967c6945c7f28cc0da9cac38cdc223c3a2a40d962862c9",
    "conversion/codeshell.py": "d717e5059b63090878ec1db6fb2e50cd9cdc6980111e9b3e89e89b00e8b95a00",
    "conversion/cogvlm.py": "4d0349fd3276f318a11423a2b6349176dbf3a2dd7bfd76dfe69bae6a26ce22dd",
    "conversion/command_r.py": "cb71ea9bf998cf069334ac1c726792cd4bc4e781ae9bcdd197d6b03662829829",
    "conversion/dbrx.py": "7b28f1384af62bde5e009c0f90f5f0bf26409af447ad6ce91c8511f8eb5b42d4",
    "conversion/deci.py": "1feb845f3430f023f4e9d47777dda5a783eff6c325fba6fb3dce1d1effa1672a",
    "conversion/deepseek.py": "329bf3a75e49945965d576b03fc1c310bad3a7c198d74a9f66c16978d0843fa8",
    "conversion/deepseek41.py": "579f2eeaebde7582ea8cc4d48715d47bf230ed597df6d0fcd3f771a1b647bb59",
    "conversion/domynedge.py": "107b033391f61d72f0818f82dc3435fe61a16c0c4119f98ee87aafcfe1bbf76a",
    "conversion/dots1.py": "e730b03e8fdff313907876c8e7a56f405a97009b2bbf0c951e6c0362b9696b54",
    "conversion/dots3.py": "eb2bc5dc58fab2069e17a45343d61fa201b25b86573fc54ffcdd3f890d00a2b4",
    "conversion/dotsocr.py": "cdd09c97f594b8c411e6df727c71df51df28c8d722c35bd78fdcdd8ffb108d83",
    "conversion/drama3.py": "85b2f12b0cc87d4f5a4c094cbe6df6fa64e6c7483ee3c7eb7c16c86a7b7e2d7d",
    "conversion/dream.py": "1554ba66921a90c4a76eec4ff1644e99a3dd982e5db11573c2738f8cf1003a0b",
    "conversion/ernie.py": "828db416eef663c28610bf64e6c0d81529558bee16d8fce97d3e54b6157b2519",
    "conversion/exaone.py": "9f3dd7859cf59bcf6e900560954fb094e931d603cd3d8b1300ec664ad778b356",
    "conversion/falcon.py": "57697368f41af0ddca9278d2fde3c1d200f92efe9296aa61c51bbd7d217b6a42",
    "conversion/falcon_h1.py": "950a28acfdf998c0b3c5dca7fc715f342300fd96040f58aa429d5b9d6bbab4d4",
    "conversion/fish_s2.py": "f9b993d411f5d18be07ba5554e09d6683c1d0e53c9fce494281c4b8696e8b94c",
    "conversion/flint.py": "21b58e5d0d68e23bb02a46957b07e4262d505505a20d6dcfa730a3fbc76b92d1",
    "conversion/gemma.py": "e0704e560cdbedea9a89a7d5b49a570e7482971301dc80389ce39ac9ac3c9aac",
    "conversion/glm.py": "0754351ff3285a04f8d0f2e2c2e73967ad2d3d9b61a3f65f944cc36daa14fa45",
    "conversion/gpt2.py": "b6c57b549c5545fb228b28e863e29a8b449e59d8370f94f0c3c781d40806e03b",
    "conversion/gpt_oss.py": "a8f2be2e48fa2c11a0e4c0c5e060f212f7b29d294b8adf4715b29efa4c4d0083",
    "conversion/gptneox.py": "63e06a691f471828e1cd2671b6dd0749953bb347aab525a260ad4c0b2b81e6c2",
    "conversion/granite.py": "1066782187ed1251b9d61660cd290d623e02b30808ada9b4a389d416f3f6fda1",
    "conversion/grok.py": "7784cb4ad5860e0ddc9667a4379e0dafbf11700553249d87fb5b9819354b1fd1",
    "conversion/grovemoe.py": "1a20e35f996016fcaf8dfdaa18ee1e1167001ae13e067ac5c0dd45b7e8525e69",
    "conversion/h2o_lightning.py": "e5171baf2a0d8469f5c59c3e13fd2b319531c9eac21be0a533353402c46aabc8",
    "conversion/higgs_audio.py": "36fd2c815cc811296f38ce019943d0aa459079fcfc380074514252ac5338ace4",
    "conversion/hrm_text.py": "01f6d22c1a626db41d256cac0e43afbab4c80884bf08e8fe2013ba954091da1a",
    "conversion/hunyuan.py": "b7e22e8227822595c1e43c5dc5c4b7ac9fe4da5ba1c1dec52f0648a18442c59f",
    "conversion/hy_v4.py": "0958cc54309901322dd951809cc57a1f9ed33a1aa12cb86653e45ee8e18ca7d0",
    "conversion/inkling2.py": "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7",
    "conversion/internlm.py": "62eac8f39d3fb9d0d5b9e27f7ddd0a7261fedb1b124047ef3614a32589a1989d",
    "conversion/internvl.py": "275186d2ea58e4504fe643190037bb158ea5390e631de43327bcf00f464d95b0",
    "conversion/jais.py": "752f826b35c2217019c1ce98dfcd42255cac34a0ad8870d31bdc0aa7da588b39",
    "conversion/jamba.py": "1a66ca03190d682a55311c650869299d384227f55cadde7c0d6dc4caa03afbcb",
    "conversion/januspro.py": "0ca502908248bacb54a94df515945d2863a9b3174247bcdf046748b45a203280",
    "conversion/k2_horizon.py": "171243a1a972598eaae619f4a1c81a4df2e9f386aac879ec1ceac64a1823f465",
    "conversion/kimi_k3.py": "8ceedfad232a2b3c7c2ca92d5d93fab8e05ab2306fb03865ff775f3bfeb56853",
    "conversion/kimi_linear.py": "e88472df4e0dbfe46f3ac45b676c659c18c4421e3148c7bdab5dc4fc766a26df",
    "conversion/kimivl.py": "843c9caa5f2bff3e7dc87dba5b8c4cb24e0f2b163bc24b41d5e18908865056f3",
    "conversion/kokoro.py": "7b1657a8491fa872e0378c249e304f43ac6628139cbf5a91b6c92d99ae9d6f63",
    "conversion/kolibri1.py": "bc8a76e24d6cd5c1b1ec762f09da4c832a4836e0863e8e67dbd8af0113d04604",
    "conversion/laguna.py": "b4535ecd0bfb90f70cd4fa9897ba1116e8d7e8c539c42b75bb9f6037eb5bc392",
    "conversion/lev.py": "df51f36c8ffb38ebe1786c482c919ba8b3dddb557ff29417363270b1d6c1ffc7",
    "conversion/lfm2.py": "8dceb8a5e513434ebaabc6ccbb646f0bbe54db016337988cfa62d4f148425be1",
    "conversion/lfm3.py": "f5130c3d484bbcf418c61c823a6299c11ef90a8055b3d1be86fe11d49956753e",
    "conversion/lighton_ocr.py": "df7f8030f4469eaa10aac0b70dda8af2a22b2ddfc6af6f41112e03795ed58c77",
    "conversion/limite.py": "767bba0cb165d93f8217221e7ed601099b4b4817e32e4871658326d6af155e07",
    "conversion/llada.py": "cf15eddeafcdf09583d3bca5892aaeed9a6827d40af3c3351fd8167e07d8fcd6",
    "conversion/llama.py": "33d3068838f923bdb3f3aea8113ad43bdbe932a25e4554f35fb80ee278c1dde2",
    "conversion/llama4.py": "a39647bb645f2a667effa2998d6be8a71bdbf412f71b8e095b45a7594f20fbbc",
    "conversion/llava.py": "1010252e27f817c407b23536e0e9b36f462fe47aab3c822b9a651aaaf925e5e6",
    "conversion/magevl.py": "0c51a72ced5ef89b46ee9a80756324fb4d3a90b7fd211d57f9244a940c34fbc1",
    "conversion/maincoder.py": "7ce3968578f4dfd62e6b1639d1ab4aa012b9a3f33b78063a7692be79a682e715",
    "conversion/mamba.py": "8e11ee0c94754f0471762a6770d953c988bbf3744b6734e669a325460492059d",
    "conversion/maple.py": "f82105b61d8479cfd2af2a45107e9340dc78b1ee459ae2bfb50f3b5bfc0eab02",
    "conversion/mellum.py": "74229c11266afd41e58ae71a2bf1cf1a4166560b3b48fad86abc52f4c8e2ae0b",
    "conversion/metis.py": "25ec765acd99552b5c43c7828ea0150671151ba2a573831f22bf055b6dbef2ca",
    "conversion/mimo.py": "f0ab957609eb1807d1d9a4c75d4fff26e2c3f82c7e34224499d99aa247a51b75",
    "conversion/minicpm.py": "622ea05dc959596a1cb07991323bcc7305309f123f20a71414b13e91e14de374",
    "conversion/minimax.py": "011e2294dacdaa0aae5a6eabf0fdccb3e472d114b37e0cd26b32dcdefd3f15e8",
    "conversion/minimax_music3.py": "ccfe17f8a7aa0f2a96fe8cf684cf3c34b445909c08836603f6a7e0b16863d6de",
    "conversion/mistral.py": "8b34e2663ee4964e29aa3a28d6c1e565e087453767da370172d3afe2c3fc36d8",
    "conversion/mistral3.py": "99460e8f5f9cec21db47b121aaed9af6f8372958f8804ded4d4ef35c85d5dadd",
    "conversion/mistral4.py": "f589d8d86fe9e12e407b450a1c754abacfd925891d2a0e04350eaf56be1f8e34",
    "conversion/moshi.py": "decc6aef1bee78e73ff3800860c8e3a5d1325834f22f3aba23906e3354578700",
    "conversion/mpt.py": "07513d08befc56233d5520714876bfcf43fdece0f8c8f934249db8dcfe2bae99",
    "conversion/muse_glimmer.py": "df2620d93e2fd5a952a71715830e2d4155be817df35a8ec8655cfb87a11260ee",
    "conversion/muse_spark.py": "4da483a876ea0a6840bce18c1addb8a6d16566afc9707a7c6742a5c47f9b21cc",
    "conversion/nanbeige.py": "a3256dfb8253eaff6f5f16f36ec03bb072392599829404d1c97ef1df59b9db58",
    "conversion/nemotron.py": "481c279b8274f465aace7283b143de9c79a502888272e0809278137597c44a29",
    "conversion/olmo.py": "d97ad239165f720f7c393374cd04d4d1bf7bba55d27ef2111bfa632ccc7cf6b9",
    "conversion/openelm.py": "bf93fe8be8611a7d5bdc5ee0a1a724db80f69a2045bbab74debb0e99b02cb73c",
    "conversion/orion.py": "1b072a79944a52290b4299b047c0a7f91f7bcb131d332239caa5be86c032802a",
    "conversion/pangu.py": "3c69073f05db63a812735d5a94c8ca75f3eb74916f61ed1b3c72c9752bae408e",
    "conversion/phi.py": "c8b05d9c91db3a60496b38ffdc2e085e67dec226d15047ab7b1fcf9c0890498c",
    "conversion/pixtral.py": "ad39d0eb893e05aaa025d520d92834c6645c186398553ffb396ea5fec079a0fd",
    "conversion/plamo.py": "d577815a1e69c21b26d010a695b281a6da6fbab686c7bdfa7acb20c6912907a3",
    "conversion/plm.py": "f11eeb8836b675dd26d2f8bb429860821f59fd202a1a36dee1d07179f9b0423e",
    "conversion/pockettts.py": "fd378e293ed000eda7ece2fcc16bd6938c8895c88ed94284e032153786e56517",
    "conversion/pplx_decider.py": "5f70ed71685c2017181da25647ac2438954a7af4def7eb3923bdac8a405b795f",
    "conversion/qwen.py": "2f62b62fb1527c7693a8e178ca39fae6f04578dd089fb609725e1fce99b5c0cf",
    "conversion/qwen3tts.py": "dc49821a971f2bf8a8e0dabbc7a5e8b06045b7a9ebf8ee664ee373c82e705484",
    "conversion/qwen3vl.py": "4edd52812d8fece0d2858d9b9275f5ca4d73b81b6c6936f1a5ca1a3ad650804f",
    "conversion/qwen4exp.py": "82f489c339995fa4a33d244e8b1f0756a9ce92e779ab76a7e555f063ae7c2dd8",
    "conversion/qwenvl.py": "ec8fb850a2ebf19191893a861f18f9db4cfc23ff059543036b7227e5feda73ea",
    "conversion/refact.py": "af232c6d49ab59e507d5bf672fb34780ff1e1b753402eefb68789d986d94822b",
    "conversion/ricursive.py": "4ca74eff2fa13033dae36a8d99317b0894b602e3341826a368c72e8545f042fe",
    "conversion/rwkv.py": "0d9c40c1966c5eff5f90c088c42bd7e36ad0a9d789d558b9069d0209743a057e",
    "conversion/sarashina2.py": "fd2a42fbe127c4e6c20afa1640f8e9736a8d825e301e8bc12a156cb303a0c0a0",
    "conversion/sensenova_u1.py": "cf337638bc93b162b2e1fbf052729214df4f7f5e4cce7e4da2a6f139165791ef",
    "conversion/smallthinker.py": "e976485465e39adcfd794764111d5c51bf051cdc7aca888c4790938c2ddb7636",
    "conversion/smolvlm.py": "4f069f17c96876ca940fa027fe7a79d05bcb3d18b47694d78d497b3aa8516f53",
    "conversion/soprano.py": "42886478daf5a0a8b438dad07fccb7bc5a0732b46b88b003eafbde1c02b5c236",
    "conversion/spark2_5.py": "dfe5873de23884e1686619d6743cfaeca3368ce4687f055f0ad5a23549b89e40",
    "conversion/stablelm.py": "d5d382d98299484f3dc5308419bfd67c49cf44e55431f98ea7e68b8392112685",
    "conversion/starcoder.py": "d6b83fba5ad11f03d2f904f44ac0e0bac122ef5a392be446bc5dd8ca2ebdc14e",
    "conversion/step3.py": "594ae4b97df840ea6790d6cba3710f4454f38675de6c9d064102a23e5e3f62b4",
    "conversion/t5.py": "ff1d091d856fca44f33b5a55a7e0ce1e4fe1e116e8794e7a0ce14c9cd58fe6ce",
    "conversion/talkie.py": "ab06701e8ccba86cae232e8f377d9d877dfe00a84288ec641ae73886241bd48c",
    "conversion/tiny_voca.py": "ea5a0c01afd040e443b78d7cd7d78f175d6ed27fb9bc91c609d72a9b1c694af3",
    "conversion/ultravox.py": "aabb7d8065727248b01d68f7d585f176f1ad03dbaa419465a3d66658067b02d2",
    "conversion/vibevoice_asr.py": "cfa56c88cc0bebeedcdb0594dc0312c29559f10da768a22d9086dcb4c2ae36ab",
    "conversion/vllm_d3.py": "933e1af99f494655433ad5d7ae8df4f77e77e0362ce3759341adb107761fcc94",
    "conversion/vllm_decision2.py": "2a45f421e6810a3efc064d40d0fef9ab69a8a8661eabe94fd652c27bd9581984",
    "conversion/voxcpm.py": "024effa8bf5cc473942eab47c52591531c2fc35a073f6fb9daaadb9fae3ec9ed",
    "conversion/wavtokenizer.py": "cc6c6fd91cb17070593b37175624c769e904bde584b3e7024906809cfb25a1d8",
    "conversion/xing.py": "ac7dc6d64dd8cf7577e429a69f7863182a4540f2a9ca628988fed020cb3aa59a",
    "conversion/xverse.py": "3138dbd23ef5b5295520260ff3ed8ee9b2df03d1a0a03a12e11021cd1b2635aa",
    "conversion/youtuvl.py": "e93fb9ebeff14d11efcfeac22bfd408921a67a8b57f12b499d11cd2c368be60e",
    "conversion/yue2.py": "0e3155eacdadd642e28e1c211da42245af16911bc45033fb6a454fc1e89bdb9d",
    "conversion/zaya1.py": "10494246efe58f2c2b89d0cdc6f264bbb4095146d51ca949616019fceacf2872",
    "conversion/zonos3.py": "569f3e923e8ded4da4cd50cec5656c2452dbe2a8b5df8d3dd05a490444a2337a",
    "gguf-py/gguf/__init__.py": "3ccfc0104cd7ea88c6028743b7bf3f2c89b5f474425de03a217a6072320d7c2f",
    "gguf-py/gguf/constants.py": "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b",
    "gguf-py/gguf/gguf.py": "f0c0eeedad0911784b52ffed8e162a0eb5ae6d535ce35705bc16196e46597a72",
    "gguf-py/gguf/gguf_reader.py": "9501f9df1f81ba5697600e5ee668c82588945d558e0974e506011af64cd76e7c",
    "gguf-py/gguf/gguf_writer.py": "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0",
    "gguf-py/gguf/lazy.py": "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1",
    "gguf-py/gguf/metadata.py": "7cedac3b8457271a3f58e5531a7e6958fdecb9ea072f7895ba5d7f6693c9db29",
    "gguf-py/gguf/quants.py": "f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84",
    "gguf-py/gguf/scripts/gguf_convert_endian.py": "6ecc8d50c30fa0f3056c666795bcb23ed1de82aad45f86433b9855ce9b546c31",
    "gguf-py/gguf/scripts/gguf_dump.py": "d8b8fc28e96d15d8a4d6f05cdff4a747f5a06f31172efee9dfc971998ed0203f",
    "gguf-py/gguf/scripts/gguf_editor_gui.py": "6e9d70e850268fff5d4108d9ecbc2b4d90e70b61f08e71f7d37ac20916d854bb",
    "gguf-py/gguf/scripts/gguf_hash.py": "9f277c9338d12a73857a4e54683d7da4d5de01531751f14401267c9289e4197f",
    "gguf-py/gguf/scripts/gguf_new_metadata.py": "972499d35957b4721b9243828d5547d1c84def8d4e6fc641887c6578bf765255",
    "gguf-py/gguf/scripts/gguf_set_metadata.py": "c8612a7109428a677ea55976dd5eeed6088934ddef7ef01246a5bc7a6e585b3b",
    "gguf-py/gguf/tensor_mapping.py": "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463",
    "gguf-py/gguf/utility.py": "da920e2c62166ec9f30e407e9fb35ec29fda671310ffbf0f8ce856b62f1c70d7",
    "gguf-py/gguf/vocab.py": "fce519b621f873213973c8186b010d7c41d6bb22134e411c8d47bf3a3e63f807",
}

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
NOTE = (
    "F32-forced export of seven bounded real BF16 attention helper slices on core "
    "layer 6: short convs, post convs, q/rel clips and the rel logits bias; full "
    "checkpoints, engine runs and timing excluded"
)
DESCRIPTION = (
    "M60 embeds seven bounded real BF16 HF slices fetched out of band from core "
    "layer 6. The offline checker loads the real converter class, derives filtered "
    "and emitted names with filter_tensors and TensorNameMap, checks "
    "tensor_force_quant returns F32, and checks modify_tensors emits one F32 tensor "
    "per slice with the expected squeeze, transpose or no-op shape and byte-exact "
    "decoded real values. It also compares a torch bfloat16 to float32 interpretation "
    "with an independent pure-python code<<16 decoder. Scope is storage and export "
    "byte pass-through only: no full checkpoint conversion, no tensor or logits "
    "parity, no engine run, no graph execution, no timing and no speed claim."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and "
    "an independent ModelOpt reference"
)
CYCLE_AUDIT_REQUIRED = (
    "NO SPEED CLAIM; CycleAudit claim<=ci_low repeats>=20 loops=3 remains "
    "mandatory for any future number."
)
BF16_RULE = (
    "each embedded slice is little-endian BF16; each 16-bit code maps to F32 bits "
    "code<<16; torch bfloat16 to float32 and the independent pure-python decoder "
    "must agree bit-exactly with the emitted F32 bytes at the declared slice position"
)
BOOTSTRAP_INFO = (
    "bootstrap lineage: the pinned canonical summary is first generated with "
    "--bootstrap into an output path and copied into place; default runs require it"
)
FORBIDDEN_TOKENS = (
    "probe_result.json", "/tmp/opencode", "header_cache_file",
    "real_k_sconv.bin", "real_v_sconv.bin", "real_attn_sconv.bin",
    "real_mlp_sconv.bin", "real_q_clip.bin", "real_rel_clip.bin",
    "real_rel_bias.bin", "real_slices.json", "ink_hf_header.bin",
    "ink_hf_header", ".bin",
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

K_SCONV_RAW_SHA256 = "dc968c796a580ea4ef3220505558b685818968ccebb1e93b42b9a5724dc7067f"
V_SCONV_RAW_SHA256 = "f0c030b5b744cafacc5d8dd83e73f5d735fb868e0b4aae6042721f8c49ed499b"
ATTN_SCONV_RAW_SHA256 = "adfe9a5887b5125f77360863c553a0721d18e6aa46166a3d0d7e62bede34cd14"
MLP_SCONV_RAW_SHA256 = "04a5edd6833f6d63b30fbb5864c183db5ebbcc28b07fa1e1b71158e902e61197"
Q_CLIP_RAW_SHA256 = "89876a5131d2b15674c1413dfdaac7b1a4d78eb9de9b88646812a9a9c74e9f54"
REL_CLIP_RAW_SHA256 = "40eb8018890bf65dd5ee210ae129cda9682e92da6f09c5b8ff1814501fbe28db"
REL_BIAS_RAW_SHA256 = "0f960b12df995f228c927fc97d29c067cfee55035e3d86dd61eb28e47b65d4fc"

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "f386dfcb94254f43af3726769d118d74281b5c0e595934427c5398298eb2bb29"

MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
BID = 6
TRY_SUFFIXES = (".weight", ".bias", ".scale", ".proj")
SLICE_NAMES = [
    "k_sconv", "q_clip", "rel_clip", "rel_bias",
    "v_sconv", "attn_sconv", "mlp_sconv",
]
TRANSFORMS = ("squeeze_dim_1", "transpose", "none")

CONVERTER_NEEDLES = [
    '        name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        if new_name.endswith(("_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight")):',
    "            return gguf.GGMLQuantizationType.F32",
    '        if name.endswith((".conv1d.weight", "sconv.weight")):',
    "            data_torch = data_torch.squeeze(1) if data_torch.ndim == 3 else data_torch",
    '        elif name.endswith(".rel_logits_proj.proj"):',
    "            data_torch = data_torch.T.contiguous()",
]

TENSOR_MAP_NEEDLES = [
    '            "model.layers.{bid}.attn.k_sconv",              # inkling2',
    '            "model.layers.{bid}.attn.v_sconv",              # inkling2',
    '            "model.layers.{bid}.attn_sconv",                         # inkling2',
    '            "model.layers.{bid}.mlp_sconv",                    # inkling2',
    '            "model.layers.{bid}.attn.q_l2_clip.scale",       # inkling2',
    '            "model.layers.{bid}.attn.rel_l2_clip.scale",       # inkling2',
    '            "model.layers.{bid}.attn.rel_logits_proj.proj",       # inkling2',
]

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_PROVENANCE = {
    "checker_reads_cache": False,
    "fetched_out_of_band": True,
    "network_access_in_checker": False,
    "note": (
        "The seven bounded slices were fetched once out of band from the real HF "
        "checkpoint. The checker decodes only the embedded bytes; it makes no "
        "network calls and opens no cached checkpoint file."
    ),
    "source_url": HF_URL,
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

EXPECTED_TENSOR_MAP = {
    "needles": TENSOR_MAP_NEEDLES,
    "path": TENSOR_MAPPING_REL,
    "sha256": TENSOR_MAPPING_SHA256,
    "try_suffixes": list(TRY_SUFFIXES),
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
    "gguf_tensor_mapping": {"path": TENSOR_MAPPING_REL, "sha256": TENSOR_MAPPING_SHA256},
}

EXPECTED_REFERENCE = {
    "differing_bytes_basis": (
        "decoded F32 bytes (slice_values * 4); raw BF16 buffers are never compared "
        "to F32 buffers"
    ),
    "kind": "independent pure-python BF16 code<<16 decoder, no torch and no gguf imports",
    "python_rule": "struct.pack('<%dI', *[code << 16 for code in struct.unpack('<%dH', raw)])",
    "rule": BF16_RULE,
    "torch_rule": "torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().numpy().tobytes()",
}

EXPECTED_SLICES = {
    "k_sconv": {
        "absolute_start": 2070225504,
        "data_offsets": [2070077088, 2070078112],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn.k_sconv.weight",
        "mapped_name": "blk.6.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": K_SCONV_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "v_sconv": {
        "absolute_start": 2070273376,
        "data_offsets": [2070124960, 2070125984],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn.v_sconv.weight",
        "mapped_name": "blk.6.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": V_SCONV_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "attn_sconv": {
        "absolute_start": 2109804384,
        "data_offsets": [2109655968, 2109656992],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn_sconv.weight",
        "mapped_name": "blk.6.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": ATTN_SCONV_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "mlp_sconv": {
        "absolute_start": 2115135840,
        "data_offsets": [2114987424, 2114988448],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.mlp_sconv.weight",
        "mapped_name": "blk.6.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": MLP_SCONV_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "q_clip": {
        "absolute_start": 2070233696,
        "data_offsets": [2070085280, 2070086304],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn.q_l2_clip.scale",
        "mapped_name": "blk.6.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": Q_CLIP_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "rel_clip": {
        "absolute_start": 2070239840,
        "data_offsets": [2070091424, 2070092192],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn.rel_l2_clip.scale",
        "mapped_name": "blk.6.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": REL_CLIP_RAW_SHA256,
        "slice_values": 384,
        "source_tensor": "model.llm.layers.6.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "rel_bias": {
        "absolute_start": 2070240608,
        "data_offsets": [2070092192, 2070093216],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "filtered_tensor": "model.layers.6.attn.rel_logits_proj.proj",
        "mapped_name": "blk.6.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": REL_BIAS_RAW_SHA256,
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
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

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": 148,
    "files": EXPECTED_TRANSITIVE_SOURCES,
    "roots": list(TRANSITIVE_SOURCE_ROOTS),
}

EXPECTED_CONTRACT_BODY = {
    "converter": EXPECTED_CONVERTER,
    "cycle_audit_required": CYCLE_AUDIT_REQUIRED,
    "dependencies": EXPECTED_DEPENDENCIES,
    "description": DESCRIPTION,
    "doc_note": DOC_NOTE,
    "frozen_on": FROZEN_ON,
    "header": EXPECTED_HEADER,
    "note": NOTE,
    "provenance": EXPECTED_PROVENANCE,
    "reference": EXPECTED_REFERENCE,
    "schema_version": SCHEMA_VERSION,
    "scope": NOTE,
    "scope_flags": EXPECTED_SCOPE_FLAGS,
    "slice": EXPECTED_SLICES,
    "speed_claim": None,
    "summary_expectations": EXPECTED_SUMMARY_EXPECTATIONS,
    "summary_path": SUMMARY_REL,
    "tensor_map": EXPECTED_TENSOR_MAP,
    "transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META,
}
EXPECTED_TOP_KEYS = set(EXPECTED_CONTRACT_BODY) | {"checker_sha256"}

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks", "constants_sha256",
    "converter_sha256", "cycle_audit_required", "description", "differing_bytes",
    "emitted_names", "emitted_shapes", "force_quant_values", "frozen_on",
    "full_checkpoint", "info", "item_b", "lazy_sha256", "no_engine_run",
    "no_graph_execution", "no_timing", "note", "real_weight_slice", "scope",
    "slice_digests", "speed_claim", "summary_path", "tensor_mapping_sha256", "verdict",
} | {name + "_f32_sha256" for name in SLICE_NAMES}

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
    "tensor_map_pins",
    "converter_needles",
    "tensor_map_needles",
    "filtered_names_live",
    "mapped_names_live",
    "force_quant_f32_live",
    "modify_tensors_live",
    "finite_values",
    "scope_flags",
    "summary_expectations",
    "no_network",
    "no_probe_read",
    "sentinel_write",
    "run_completed",
    "summary_shape",
    "committed_summary_authentic",
    "committed_summary_digest",
    "verdict_integrity",
    "transitive_source_pins",
]
for _slice_name in SLICE_NAMES:
    CHECK_NAMES += [
        _slice_name + "_torch_bf16_digest",
        _slice_name + "_python_bf16_digest",
        _slice_name + "_bit_exact",
    ]
NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
HEX_DIGITS = frozenset("0123456789abcdef")
LIVE_CHECK_NAMES = (
    "filtered_names_live", "mapped_names_live",
    "force_quant_f32_live", "modify_tensors_live",
)
IMPORT_GATE_CHECKS = (
    "frozen_contract", "frozen_checker_sha256", "converter_live_sha256",
    "base_live_sha256", "tensor_mapping_live_sha256", "constants_live_sha256",
    "lazy_live_sha256", "dependency_pins", "tensor_map_pins",
    "converter_needles", "tensor_map_needles", "committed_summary_authentic",
    "transitive_source_pins",
)
_CONVERTER_CACHE = {}


def ccf_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def ccf_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def ccf_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ccf_json_bytes(payload)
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


def ccf_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(path, ccf_json_bytes(
            ccf_fail_closed_summary(ccf_display_summary_path(REPO_ROOT, path))
        ))
        return True
    except OSError:
        return False


def ccf_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def ccf_measure_sha256(path):
    try:
        return ccf_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) if path.is_file() else None
    except OSError:
        return None


def ccf_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def ccf_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def ccf_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def ccf_display_summary_path(root, summary_path):
    """Report the actual output path, relative to root when possible."""
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def ccf_strip_embedded_content(facts):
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


def ccf_build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL):
    summary = {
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
        "converter_sha256": None,
        "base_sha256": None,
        "tensor_mapping_sha256": None,
        "constants_sha256": None,
        "lazy_sha256": None,
        "differing_bytes": dict(differing),
        "emitted_names": {name: None for name in SLICE_NAMES},
        "emitted_shapes": {name: None for name in SLICE_NAMES},
        "force_quant_values": {name: None for name in SLICE_NAMES},
        "slice_digests": {name: EXPECTED_SLICES[name]["slice_sha256"] for name in SLICE_NAMES},
    }
    for name in SLICE_NAMES:
        summary[name + "_f32_sha256"] = None
    return summary


def ccf_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = ccf_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {name: 0 for name in SLICE_NAMES}, summary_path,
    )
    summary["sentinel"] = True
    return summary


def ccf_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def ccf_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = ccf_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def ccf_check_embedded_slice_blobs(facts):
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
            if len(raw) != expected["slice_bytes"] or ccf_sha256_bytes(raw) != expected["slice_sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def ccf_check_slice_identity(facts):
    try:
        section = facts["slice"]
        if set(section) != set(EXPECTED_SLICES):
            return False
        for name, expected in EXPECTED_SLICES.items():
            entry = section[name]
            start, stop = entry["data_offsets"]
            if not ccf_is_int(start) or not ccf_is_int(stop) or not 0 <= start < stop:
                return False
            if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                return False
            if stop - start != entry["slice_bytes"]:
                return False
            if entry["slice_bytes"] % 2 or entry["slice_values"] != entry["slice_bytes"] // 2:
                return False
            for dims in (entry["shape"], entry["output_shape"]):
                if (
                    not isinstance(dims, list) or not dims
                    or not all(ccf_is_int(dim) and dim > 0 for dim in dims)
                ):
                    return False
            if entry["shape"] != expected["shape"] or entry["output_shape"] != expected["output_shape"]:
                return False
            if math.prod(entry["shape"]) != math.prod(entry["output_shape"]):
                return False
            if entry["transform"] not in TRANSFORMS or entry["transform"] != expected["transform"]:
                return False
            if entry["dtype"] != "BF16" or entry["emitted_dtype"] != "F32":
                return False
            if entry["n_dims"] != 2 or entry["n_dims"] != len(entry["output_shape"]):
                return False
            if not 0 < entry["slice_values"] <= math.prod(entry["shape"]):
                return False
            if entry["filtered_tensor"] != expected["filtered_tensor"]:
                return False
            if entry["mapped_name"] != expected["mapped_name"] or entry["source_tensor"] != expected["source_tensor"]:
                return False
            if entry["slice_sha256"] != expected["slice_sha256"]:
                return False
        starts = [section[name]["data_offsets"][0] for name in SLICE_NAMES]
        if starts != sorted(set(starts)):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def ccf_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
    )


def ccf_check_live_hash(path, expected):
    return path.is_file() and ccf_sha256_bytes(path.read_bytes()) == expected


def ccf_check_converter_needles(root, facts):
    text = ccf_read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == CONVERTER_NEEDLES and all(needle in text for needle in pinned)


def ccf_check_tensor_map_needles(root, facts):
    text = ccf_read_text(root / TENSOR_MAPPING_REL)
    try:
        pinned = facts["tensor_map"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == TENSOR_MAP_NEEDLES and all(needle in text for needle in pinned)


def ccf_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def ccf_check_tensor_map_pins(facts):
    return isinstance(facts, dict) and facts.get("tensor_map") == EXPECTED_TENSOR_MAP


def ccf_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = ccf_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != EXPECTED_TRANSITIVE_SOURCES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def ccf_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = ccf_collect_source_snapshot(root, facts)
    return ok


def ccf_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def ccf_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def ccf_check_no_network():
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


def ccf_check_no_probe_read():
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


def ccf_check_summary_shape(summary):
    """Check structure and bind verdict, blocker and counts to the checks dict."""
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
        or not all(ccf_is_int(value) for value in counts.values())
    ):
        return False
    failed = sorted(name for name, ok in checks.items() if not ok)
    expected_verdict = "PASS" if not failed else "NO_GO"
    expected_blocker = "" if not failed else ", ".join(failed)
    expected_counts = {
        "total": len(checks),
        "passed": len(checks) - len(failed),
        "failed": len(failed),
    }
    if summary["verdict"] != expected_verdict or summary["blocker"] != expected_blocker:
        return False
    if counts != expected_counts:
        return False
    if expected_verdict == "PASS" and not all(checks.values()):
        return False
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required", "frozen_on", "summary_path", "item_b"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_weight_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    if summary["converter_sha256"] is not None and not ccf_is_sha256(summary["converter_sha256"]):
        return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not ccf_is_sha256(summary[key]):
            return False
    for key in ("emitted_names", "emitted_shapes", "force_quant_values", "slice_digests", "differing_bytes"):
        blob = summary[key]
        if not isinstance(blob, dict) or set(blob) != set(SLICE_NAMES):
            return False
    for name in SLICE_NAMES:
        mapped = summary["emitted_names"][name]
        if mapped is not None and not isinstance(mapped, str):
            return False
        shape = summary["emitted_shapes"][name]
        if shape is not None and (
            not isinstance(shape, list) or not shape
            or not all(ccf_is_int(dim) and dim > 0 for dim in shape)
        ):
            return False
        forced = summary["force_quant_values"][name]
        if forced is not None and not ccf_is_int(forced):
            return False
        if not ccf_is_sha256(summary["slice_digests"][name]):
            return False
        if not ccf_is_int(summary["differing_bytes"][name]) or summary["differing_bytes"][name] != 0:
            return False
        digest = summary[name + "_f32_sha256"]
        if digest is not None and not ccf_is_sha256(digest):
            return False
    return "sentinel" not in summary


def ccf_decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in SLICE_NAMES
    }


def ccf_torch_bf16_bytes(raw):
    """Torch interpretation of the embedded BF16 bytes, widened to F32."""
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
    return tensor.float().numpy().tobytes()


def ccf_python_bf16_bytes(raw):
    """Independent BF16 decode: code<<16 into F32 bits, no torch and no gguf."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return struct.pack("<%dI" % len(codes), *[code << 16 for code in codes])


def ccf_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(a != b for a, b in zip(left, right))


class _CCFSnapshotLoader:
    """Execute exact bytes from the immutable source snapshot, never from disk."""

    def __init__(self, fullname, source, origin, is_package=False):
        self._fullname = fullname
        self._source = source
        self._origin = origin
        self._is_package = is_package

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = self._origin
        code = compile(self._source, self._origin, "exec", dont_inherit=True)
        exec(code, module.__dict__)


class _CCFSnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M60: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _CCFSnapshotLoader(fullname, source, origin, is_package)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _ccf_preload_external_modules():
    for name in EXTERNAL_PRELOAD_MODULES:
        try:
            __import__(name)
        except ImportError:
            pass
    # transformers resolves AutoConfig lazily; force that import before the
    # snapshot loader is installed so no unpinned submodule is needed later.
    try:
        import transformers as _ccf_tf
        getattr(_ccf_tf, "AutoConfig", None)
    except Exception:
        pass


def ccf_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m60_conv_" + ccf_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def ccf_install_snapshot_loader(root, snapshot, converter_path):
    _ccf_preload_external_modules()
    module_map, prefix = ccf_build_module_map(root, snapshot, converter_path)
    finder = _CCFSnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def ccf_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def ccf_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = ccf_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M60: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M60: converter source is not in the pinned snapshot")
    key = (str(path), ccf_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = ccf_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _CCFSnapshotLoader(prefix + ".inkling2", source, str(path), False),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        ccf_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def ccf_make_minimal_instance(module):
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
    return dummy, gguf, cls


def ccf_run_real_code_checks(facts, module, blobs, info):
    """Call the real filter, name map, force-quant and modify paths for all slices."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    observations = {
        "emitted_names": {name: None for name in SLICE_NAMES},
        "emitted_shapes": {name: None for name in SLICE_NAMES},
        "force_quant_values": {name: None for name in SLICE_NAMES},
    }
    try:
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
        dummy, _, _ = ccf_make_minimal_instance(module)
        filtered_ok = True
        mapped_ok = True
        quant_ok = True
        modify_ok = True
        for name in SLICE_NAMES:
            entry = facts["slice"][name]
            raw_name = entry["source_tensor"]
            filtered, _ = cls.filter_tensors((raw_name, lambda: None))
            filtered_ok = filtered_ok and filtered == entry["filtered_tensor"]
            mapped = tensor_map.get_name(filtered, try_suffixes=TRY_SUFFIXES)
            emitted = None
            if mapped is not None:
                emitted = mapped if mapped.endswith(".weight") else mapped + ".weight"
                observations["emitted_names"][name] = emitted
            mapped_ok = mapped_ok and emitted == entry["mapped_name"]
            quant = dummy.tensor_force_quant(raw_name, emitted, BID, entry["n_dims"])
            observations["force_quant_values"][name] = int(quant)
            quant_ok = (
                quant_ok
                and quant == gguf.GGMLQuantizationType.F32
                and int(quant) == 0
            )
            shape = tuple(entry["shape"])
            full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            decoded = ccf_python_bf16_bytes(blobs[name])
            values = torch.frombuffer(bytearray(decoded), dtype=torch.float32).clone()
            full.view(-1)[:values.numel()].copy_(values)
            emitted_tensors = list(dummy.modify_tensors(full, filtered, BID))
            ok = len(emitted_tensors) == 1 and emitted_tensors[0][0] == entry["mapped_name"]
            if ok:
                out_name, out_tensor = emitted_tensors[0]
                observations["emitted_shapes"][name] = list(out_tensor.shape)
                ok = (
                    out_tensor.dtype == torch.float32
                    and tuple(out_tensor.shape) == tuple(entry["output_shape"])
                    and out_tensor.numel() == full.numel()
                )
            if ok:
                out_bytes = out_tensor.contiguous().view(torch.uint8).numpy().tobytes()
                full_bytes = full.contiguous().view(torch.uint8).numpy().tobytes()
                if entry["transform"] == "transpose":
                    column = out_tensor[:, 0].contiguous().view(torch.uint8).numpy().tobytes()
                    ok = (
                        bool(torch.equal(out_tensor, full.T))
                        and column[:len(decoded)] == decoded
                        and out_bytes != full_bytes
                    )
                elif entry["transform"] == "squeeze_dim_1":
                    ok = out_bytes == full_bytes and out_bytes[:len(decoded)] == decoded
                else:
                    ok = (
                        out_bytes == full_bytes
                        and out_bytes[:len(decoded)] == decoded
                        and tuple(out_tensor.shape) == shape
                    )
            modify_ok = modify_ok and ok
        result["filtered_names_live"] = bool(filtered_ok)
        result["mapped_names_live"] = bool(mapped_ok)
        result["force_quant_f32_live"] = bool(quant_ok)
        result["modify_tensors_live"] = bool(modify_ok)
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result, observations


def ccf_run_bf16_checks(facts, blobs):
    """Compare torch and independent BF16 decoders byte-for-byte for all slices."""
    result = {
        name + suffix: False
        for name in SLICE_NAMES
        for suffix in ("_torch_bf16_digest", "_python_bf16_digest", "_bit_exact")
    }
    result["finite_values"] = True
    differing = {name: 0 for name in SLICE_NAMES}
    f32_digests = {name: None for name in SLICE_NAMES}
    for name in SLICE_NAMES:
        raw = blobs[name]
        expected = facts["slice"][name]["slice_sha256"]
        values = facts["slice"][name]["slice_values"]
        torch_bytes = ccf_torch_bf16_bytes(raw)
        python_bytes = ccf_python_bf16_bytes(raw)
        diff = ccf_count_differing_bytes(torch_bytes, python_bytes)
        differing[name] = diff
        codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
        finite = (
            len(torch_bytes) == values * 4
            and len(python_bytes) == values * 4
            and all(math.isfinite(struct.unpack("<f", struct.pack("<I", code << 16))[0]) for code in codes)
        )
        result[name + "_torch_bf16_digest"] = (
            torch_bytes == python_bytes
            and ccf_sha256_bytes(raw) == expected
        )
        result[name + "_python_bf16_digest"] = (
            len(python_bytes) == values * 4
            and ccf_sha256_bytes(python_bytes) == ccf_sha256_bytes(torch_bytes)
            and ccf_sha256_bytes(raw) == expected
        )
        result[name + "_bit_exact"] = bool(
            diff == 0 and torch_bytes == python_bytes and ccf_sha256_bytes(raw) == expected
        )
        result["finite_values"] = result["finite_values"] and finite
        if result[name + "_torch_bf16_digest"] and result[name + "_python_bf16_digest"]:
            f32_digests[name] = ccf_sha256_bytes(python_bytes)
    result["finite_values"] = bool(result["finite_values"])
    return result, differing, f32_digests


def ccf_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = ccf_verdict_counts
    trusted_build_summary = ccf_build_summary
    trusted_json_bytes = ccf_json_bytes
    trusted_write_json = ccf_write_json
    trusted_sha256_bytes = ccf_sha256_bytes
    trusted_check_summary_shape = ccf_check_summary_shape
    trusted_fail_closed_summary = ccf_fail_closed_summary
    trusted_neutralize_summary = ccf_neutralize_summary
    trusted_display_path = ccf_display_summary_path
    trusted_load_module = ccf_load_converter_module
    trusted_run_real_code = ccf_run_real_code_checks
    trusted_run_bf16 = ccf_run_bf16_checks
    trusted_restore = _ccf_restore_trusted_state
    trusted_check_transitive = ccf_check_transitive_source_pins
    trusted_collect_snapshot = ccf_collect_source_snapshot
    trusted_sha256 = hashlib.sha256
    trusted_json_loads = json.loads
    trusted_json_dumps = json.dumps
    trusted_os_replace = os.replace
    trusted_read_bytes = Path.read_bytes
    trusted_read_text = Path.read_text

    def measure(path):
        return (
            trusted_sha256(trusted_read_bytes(path)).hexdigest()
            if path.is_file() else None
        )

    root = Path(root).resolve()
    summary_path = Path(out).resolve() if out is not None else root / SUMMARY_REL
    canonical_path = root / SUMMARY_REL
    shown_path = SUMMARY_REL if bootstrap else trusted_display_path(root, summary_path)
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure(canonical_path)
    differing = {name: 0 for name in SLICE_NAMES}
    observations = {
        "emitted_names": {name: None for name in SLICE_NAMES},
        "emitted_shapes": {name: None for name in SLICE_NAMES},
        "force_quant_values": {name: None for name in SLICE_NAMES},
    }
    f32_digests = {name: None for name in SLICE_NAMES}
    base_sha = measure(root / BASE_REL)
    mapping_sha = measure(root / TENSOR_MAPPING_REL)
    constants_sha = measure(root / CONSTANTS_REL)
    lazy_sha = measure(root / LAZY_REL)
    converter_sha = measure(root / CONVERTER_REL)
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
            "NO_GO", "sentinel_write", failed, counts, info, differing, shown_path,
        )
    try:
        facts = trusted_json_loads(trusted_read_text(root / CONTRACT_REL, encoding="utf-8"))
        info.append(BOOTSTRAP_INFO)
        checker_sha = trusted_sha256(trusted_read_bytes(Path(__file__))).hexdigest()
        checks["frozen_contract"] = ccf_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            ccf_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_slice_blobs"] = ccf_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = ccf_check_slice_identity(facts)
        checks["frozen_header_provenance"] = ccf_check_header_provenance(facts)
        checks["converter_live_sha256"] = ccf_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = ccf_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = ccf_check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = ccf_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = ccf_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = ccf_check_dependency_pins(facts)
        checks["tensor_map_pins"] = ccf_check_tensor_map_pins(facts)
        checks["converter_needles"] = ccf_check_converter_needles(root, facts)
        checks["tensor_map_needles"] = ccf_check_tensor_map_needles(root, facts)
        snapshot_ok, source_snapshot = trusted_collect_snapshot(root, facts)
        checks["transitive_source_pins"] = snapshot_ok
        checks["scope_flags"] = ccf_check_scope_flags(facts)
        checks["summary_expectations"] = ccf_check_summary_expectations(facts)
        checks["no_network"] = ccf_check_no_network()
        checks["no_probe_read"] = ccf_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        live_ok = False
        if integrity_ok:
            module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
            blobs = ccf_decode_slices(facts)
            real_code, observations = trusted_run_real_code(facts, module, blobs, info)
            for name in LIVE_CHECK_NAMES:
                checks[name] = bool(real_code[name])
            computed, differing, f32_digests = trusted_run_bf16(facts, blobs)
            for name in SLICE_NAMES:
                for suffix in ("_torch_bf16_digest", "_python_bf16_digest", "_bit_exact"):
                    checks[name + suffix] = bool(computed[name + suffix])
            checks["finite_values"] = bool(computed["finite_values"])
            live_ok = all(real_code[name] for name in LIVE_CHECK_NAMES)
        else:
            info.append(
                "integrity gate closed: external converter and gguf modules were "
                "not imported; all live checks are False"
            )
            for name in LIVE_CHECK_NAMES:
                checks[name] = False
        trusted_restore()
        info.append(
            "evidence: real HF slice from %s, header len %d, data base %d, sha256 %s, %d tensors; "
            "checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: core layer 6 F32-forced attention helpers, %d real BF16 slices; %s"
            % (
                len(SLICE_NAMES),
                ", ".join(
                    "%s sha256 %s at %d -> %s shape %s"
                    % (
                        name, EXPECTED_SLICES[name]["slice_sha256"],
                        EXPECTED_SLICES[name]["absolute_start"],
                        EXPECTED_SLICES[name]["mapped_name"],
                        EXPECTED_SLICES[name]["output_shape"],
                    )
                    for name in SLICE_NAMES
                ),
            )
        )
        info.append(
            "BF16 decode: values per slice %s; %s"
            % (
                ", ".join("%s %d" % (name, EXPECTED_SLICES[name]["slice_values"]) for name in SLICE_NAMES),
                ", ".join("%s F32 sha256 %s" % (name, f32_digests[name]) for name in SLICE_NAMES),
            )
        )
        differing_line = ", ".join(
            "%s %d/%d" % (
                name, differing[name], EXPECTED_SLICES[name]["slice_values"] * 4,
            )
            for name in SLICE_NAMES
        )
        info.append(
            ("bit-exact: torch bfloat16 to F32 and independent code<<16 decoder agree; "
             if all(differing[name] == 0 for name in SLICE_NAMES) else "bit-exact check FAILED; ")
            + "differing F32 bytes " + differing_line
        )
        info.append(
            "real converter: filter_tensors and TensorNameMap give the frozen filtered and "
            "emitted names; tensor_force_quant returns F32 (0) and modify_tensors emits one "
            "F32 tensor with squeeze, transpose or no-op shape and byte-exact decoded values "
            "for all seven slices" if live_ok
            else "real converter name, force-quant or modify check FAILED"
        )
        info.append(
            "needles: converter source pins the name normalization, the F32 force-quant "
            "suffix set, the sconv squeeze and rel-bias transpose; the tensor map pins all "
            "seven source entries and the try-suffix tuple"
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s"
            % (
                BASE_REL, BASE_SHA256, TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256,
                CONSTANTS_REL, CONSTANTS_SHA256, LAZY_REL, LAZY_SHA256,
            )
        )
        info.append(
            "transitive source pins: %d Python files under conversion/ and "
            "gguf-py/gguf/ are frozen and verified before any import; no bytecode "
            "cache is read or written" % len(EXPECTED_TRANSITIVE_SOURCES)
        )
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
        summary = trusted_build_summary(verdict, blocker, checks, counts, info, differing, shown)
        summary["base_sha256"] = base_sha
        summary["converter_sha256"] = converter_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        for key in ("emitted_names", "emitted_shapes", "force_quant_values"):
            summary[key] = dict(observations[key])
        for name in SLICE_NAMES:
            summary[name + "_f32_sha256"] = f32_digests[name]
        return summary

    trusted_restore()
    summary = assemble()
    checks["summary_shape"] = trusted_check_summary_shape(summary)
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


def ccf_print_summary(summary):
    print("verdict: " + summary["verdict"])
    if summary["blocker"]:
        print("blocker: " + summary["blocker"])
    for name in sorted(summary["checks"]):
        print("  %-38s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    counts = summary["check_counts"]
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  emitted: %s" % ", ".join(
        "%s -> %s %s F32=%s" % (
            name, summary["emitted_names"][name],
            summary["emitted_shapes"][name], summary["force_quant_values"][name],
        )
        for name in SLICE_NAMES
    ))
    print("  differing_bytes: %s" % ", ".join(
        "%s %d" % (name, summary["differing_bytes"][name]) for name in SLICE_NAMES
    ))
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def ccf_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def ccf_main(argv=None):
    trusted_run = ccf_run_check
    trusted_print = ccf_print_summary
    args = ccf_parse_args(argv)
    if args.bootstrap:
        print("bootstrap opt-in: missing canonical summary permitted for first-time generation")
    try:
        summary = trusted_run(args.root, args.out, args.bootstrap)
    except Exception as exc:
        print("error: could not write summary: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    trusted_print(summary)
    if summary["verdict"] != "PASS":
        for line in summary["info"]:
            if line.startswith("stale_summary_cleanup_failed:"):
                print("WARNING: " + line, file=sys.stderr)
    return 0 if summary["verdict"] == "PASS" else 1


_TRUSTED_BUILTINS_SNAPSHOT = dict(vars(builtins))
_TRUSTED_GLOBAL_NAMES = (
    "ccf_verdict_counts", "ccf_build_summary", "ccf_json_bytes", "ccf_sha256_bytes",
    "ccf_check_summary_shape", "ccf_write_json", "ccf_fail_closed_summary",
    "ccf_neutralize_summary", "ccf_display_summary_path", "ccf_load_json",
    "ccf_measure_sha256", "ccf_read_text", "ccf_is_sha256", "ccf_is_int",
    "ccf_check_frozen_contract", "ccf_check_embedded_slice_blobs",
    "ccf_check_slice_identity", "ccf_check_header_provenance",
    "ccf_check_live_hash", "ccf_check_dependency_pins", "ccf_check_tensor_map_pins",
    "ccf_check_transitive_source_pins", "ccf_check_converter_needles",
    "ccf_check_tensor_map_needles", "ccf_check_scope_flags",
    "ccf_check_summary_expectations", "ccf_check_no_network", "ccf_check_no_probe_read",
    "ccf_decode_slices", "ccf_torch_bf16_bytes", "ccf_python_bf16_bytes",
    "ccf_count_differing_bytes", "ccf_load_converter_module",
    "ccf_make_minimal_instance", "ccf_run_real_code_checks", "ccf_run_bf16_checks",
    "ccf_collect_source_snapshot", "ccf_build_module_map", "ccf_install_snapshot_loader",
    "ccf_remove_snapshot_loader", "_ccf_preload_external_modules",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _ccf_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(ccf_main())
