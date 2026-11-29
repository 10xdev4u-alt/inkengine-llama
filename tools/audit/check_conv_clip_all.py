#!/usr/bin/env python3
"""Offline, fail-closed F32-forced attention helper export gate for all 12 core loop layers."""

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
CONTRACT_REL = "tools/audit/CONV_CLIP_ALL.json"
SUMMARY_REL = "tools/audit/M66_CONV_CLIP_ALL_SUMMARY.json"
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
    "F32-forced export of 88 bounded real BF16 attention helper slices across all "
    "12 core loop layers 6..17; normal layers use the M60 seven-family shape and "
    "attention-res boundaries 11 and 17 add static_w and weight_proj helpers; "
    "full checkpoints, engine runs and timing excluded"
)
DESCRIPTION = (
    "M66 generalizes the M60 gate to every core loop layer. It embeds 88 bounded "
    "real BF16 HF slices fetched out of band from the real checkpoint. The offline "
    "checker loads the real converter class, derives filtered and emitted names "
    "with filter_tensors and TensorNameMap, checks the declared force-quant token "
    "with strict type identity, and checks modify_tensors emits one F32 tensor per "
    "slice with the expected squeeze, transpose, flip-transpose, or no-op shape and "
    "byte-exact decoded real values. Layers 11 and 17 are attention-res boundaries "
    "with static_w and weight_proj variants of the short convs. An independent "
    "pure-python code<<16 decoder is compared bit-exactly with torch bfloat16. "
    "Scope is storage and export byte pass-through only: no full checkpoint "
    "conversion, no tensor or logits parity, no engine run, no graph execution, "
    "no timing and no speed claim."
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
    "real_rel_bias.bin", "real_slices.json", "conv_clip_slices.json",
    "ink_hf_header.bin", "ink_hf_header", ".bin",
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

M60_LAYER6_DIGESTS = {
    "k_sconv": "dc968c796a580ea4ef3220505558b685818968ccebb1e93b42b9a5724dc7067f",
    "q_clip": "89876a5131d2b15674c1413dfdaac7b1a4d78eb9de9b88646812a9a9c74e9f54",
    "rel_clip": "40eb8018890bf65dd5ee210ae129cda9682e92da6f09c5b8ff1814501fbe28db",
    "rel_bias": "0f960b12df995f228c927fc97d29c067cfee55035e3d86dd61eb28e47b65d4fc",
    "v_sconv": "f0c030b5b744cafacc5d8dd83e73f5d735fb868e0b4aae6042721f8c49ed499b",
    "attn_sconv": "adfe9a5887b5125f77360863c553a0721d18e6aa46166a3d0d7e62bede34cd14",
    "mlp_sconv": "04a5edd6833f6d63b30fbb5864c183db5ebbcc28b07fa1e1b71158e902e61197",
}

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
GGUF_WRITER_SHA256 = "695dc73b302ee7b5bd98038cd07c842f5873c90e7b54c66b986166b6a353c1e0"
EXPECTED_SUMMARY_SHA256 = "ce7a454545d05615ac9dbe5a016e3f4dadc22ef132a336c1ded8b80f768b139f"

MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
CORE_LAYERS = tuple(range(6, 18))
BOUNDARY_LAYERS = (11, 17)
NORMAL_FAMILIES = (
    "K_SCONV", "Q_CLIP", "REL_CLIP", "REL_BIAS", "V_SCONV", "ATTN_SCONV", "MLP_SCONV",
)
BOUNDARY_FAMILIES = (
    "K_STATIC", "K_PROJ", "Q_CLIP", "REL_CLIP", "REL_BIAS", "V_STATIC", "V_PROJ",
    "ATTN_SCONV", "MLP_SCONV",
)
TRY_SUFFIXES = (".weight", ".bias", ".scale", ".proj")
SLICE_KEYS = [
    "L06_K_SCONV",
    "L06_Q_CLIP",
    "L06_REL_CLIP",
    "L06_REL_BIAS",
    "L06_V_SCONV",
    "L06_ATTN_SCONV",
    "L06_MLP_SCONV",
    "L07_K_SCONV",
    "L07_Q_CLIP",
    "L07_REL_CLIP",
    "L07_REL_BIAS",
    "L07_V_SCONV",
    "L07_ATTN_SCONV",
    "L07_MLP_SCONV",
    "L08_K_SCONV",
    "L08_Q_CLIP",
    "L08_REL_CLIP",
    "L08_REL_BIAS",
    "L08_V_SCONV",
    "L08_ATTN_SCONV",
    "L08_MLP_SCONV",
    "L09_K_SCONV",
    "L09_Q_CLIP",
    "L09_REL_CLIP",
    "L09_REL_BIAS",
    "L09_V_SCONV",
    "L09_ATTN_SCONV",
    "L09_MLP_SCONV",
    "L10_K_SCONV",
    "L10_Q_CLIP",
    "L10_REL_CLIP",
    "L10_REL_BIAS",
    "L10_V_SCONV",
    "L10_ATTN_SCONV",
    "L10_MLP_SCONV",
    "L11_K_STATIC",
    "L11_K_PROJ",
    "L11_Q_CLIP",
    "L11_REL_CLIP",
    "L11_REL_BIAS",
    "L11_V_STATIC",
    "L11_V_PROJ",
    "L11_ATTN_SCONV",
    "L11_MLP_SCONV",
    "L12_K_SCONV",
    "L12_Q_CLIP",
    "L12_REL_CLIP",
    "L12_REL_BIAS",
    "L12_V_SCONV",
    "L12_ATTN_SCONV",
    "L12_MLP_SCONV",
    "L13_K_SCONV",
    "L13_Q_CLIP",
    "L13_REL_CLIP",
    "L13_REL_BIAS",
    "L13_V_SCONV",
    "L13_ATTN_SCONV",
    "L13_MLP_SCONV",
    "L14_K_SCONV",
    "L14_Q_CLIP",
    "L14_REL_CLIP",
    "L14_REL_BIAS",
    "L14_V_SCONV",
    "L14_ATTN_SCONV",
    "L14_MLP_SCONV",
    "L15_K_SCONV",
    "L15_Q_CLIP",
    "L15_REL_CLIP",
    "L15_REL_BIAS",
    "L15_V_SCONV",
    "L15_ATTN_SCONV",
    "L15_MLP_SCONV",
    "L16_K_SCONV",
    "L16_Q_CLIP",
    "L16_REL_CLIP",
    "L16_REL_BIAS",
    "L16_V_SCONV",
    "L16_ATTN_SCONV",
    "L16_MLP_SCONV",
    "L17_K_STATIC",
    "L17_K_PROJ",
    "L17_Q_CLIP",
    "L17_REL_CLIP",
    "L17_REL_BIAS",
    "L17_V_STATIC",
    "L17_V_PROJ",
    "L17_ATTN_SCONV",
    "L17_MLP_SCONV",
]
SLICE_NAMES = SLICE_KEYS
TRANSFORMS = ("squeeze_dim_1", "transpose", "none", "flip_transpose_column3")
QUANT_EXPECTATIONS = ("F32_ENUM", "BASE_FALSE")

CONVERTER_NEEDLES = [
    '        name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        if new_name.endswith(("_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight")):',
    "            return gguf.GGMLQuantizationType.F32",
    '        if name.endswith((".conv1d.weight", "sconv.weight")):',
    "            data_torch = data_torch.squeeze(1) if data_torch.ndim == 3 else data_torch",
    '        elif name.endswith(".rel_logits_proj.proj"):',
    "            data_torch = data_torch.T.contiguous()",
    '        for static, conv in ((".static_weight", ".conv1d.weight"), (".static_w", ".weight")):',
    "                data_torch = data_torch.flip(0).T.contiguous()",
]

TENSOR_MAP_NEEDLES = [
    '            "model.layers.{bid}.attn.k_sconv",              # inkling2',
    '            "model.layers.{bid}.attn.v_sconv",              # inkling2',
    '            "model.layers.{bid}.attn_sconv",                         # inkling2',
    '            "model.layers.{bid}.mlp_sconv",                    # inkling2',
    '            "model.layers.{bid}.attn.q_l2_clip.scale",       # inkling2',
    '            "model.layers.{bid}.attn.rel_l2_clip.scale",       # inkling2',
    '            "model.layers.{bid}.attn.rel_logits_proj.proj",       # inkling2',
    '            "model.layers.{bid}.attn.k_sconv.weight_proj",       # inkling2',
    '            "model.layers.{bid}.attn.v_sconv.weight_proj",       # inkling2',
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
        "The 88 bounded slices were fetched once out of band from the real HF "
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
    "L06_K_SCONV": {
        "absolute_start": 2070225504,
        "data_offsets": [2070077088, 2070078112],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.6.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "dc968c796a580ea4ef3220505558b685818968ccebb1e93b42b9a5724dc7067f",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.6.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L06_Q_CLIP": {
        "absolute_start": 2070233696,
        "data_offsets": [2070085280, 2070086304],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.6.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "89876a5131d2b15674c1413dfdaac7b1a4d78eb9de9b88646812a9a9c74e9f54",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.6.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L06_REL_CLIP": {
        "absolute_start": 2070239840,
        "data_offsets": [2070091424, 2070092192],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.6.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "40eb8018890bf65dd5ee210ae129cda9682e92da6f09c5b8ff1814501fbe28db",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.6.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.6.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L06_REL_BIAS": {
        "absolute_start": 2070240608,
        "data_offsets": [2070092192, 2070093216],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.6.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "0f960b12df995f228c927fc97d29c067cfee55035e3d86dd61eb28e47b65d4fc",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.6.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L06_V_SCONV": {
        "absolute_start": 2070273376,
        "data_offsets": [2070124960, 2070125984],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.6.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "f0c030b5b744cafacc5d8dd83e73f5d735fb868e0b4aae6042721f8c49ed499b",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.6.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L06_ATTN_SCONV": {
        "absolute_start": 2109804384,
        "data_offsets": [2109655968, 2109656992],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.6.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "adfe9a5887b5125f77360863c553a0721d18e6aa46166a3d0d7e62bede34cd14",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.attn_sconv.weight",
        "tensor_map_input": "model.layers.6.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L06_MLP_SCONV": {
        "absolute_start": 2115135840,
        "data_offsets": [2114987424, 2114988448],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.6.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 6,
        "mapped_name": "blk.6.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "04a5edd6833f6d63b30fbb5864c183db5ebbcc28b07fa1e1b71158e902e61197",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.6.mlp_sconv.weight",
        "tensor_map_input": "model.layers.6.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L07_K_SCONV": {
        "absolute_start": 2129420640,
        "data_offsets": [2129272224, 2129273248],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.7.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "b2d22d1e6159caf2bcad10ca96f9c3a0d255d46944515927322e4875b3e0c465",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.7.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L07_Q_CLIP": {
        "absolute_start": 2129428832,
        "data_offsets": [2129280416, 2129281440],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.7.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "747284173cdc0aa3465afce512ea2d5c5c07e5e96a63bd17975d49a198f5b238",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.7.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L07_REL_CLIP": {
        "absolute_start": 2129434976,
        "data_offsets": [2129286560, 2129287328],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.7.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "83245aa5a048d55eb8ce127cad78d274e9e5b2ab972ce6f7975a9a61a869b5a7",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.7.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.7.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L07_REL_BIAS": {
        "absolute_start": 2129435744,
        "data_offsets": [2129287328, 2129288352],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.7.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "19369b9822f5068118c7e9c732b0173f5ec8e6a6cabf33089481a205689acd20",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.7.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L07_V_SCONV": {
        "absolute_start": 2129468512,
        "data_offsets": [2129320096, 2129321120],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.7.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "1122272d6ca0ddfdb6f73462837f30d3749791e6057037d8d6fb0dc081a6e06a",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.7.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L07_ATTN_SCONV": {
        "absolute_start": 2168999520,
        "data_offsets": [2168851104, 2168852128],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.7.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "2af9151d4c65bfca0a07e72ef7ec6f9e453c8bedddaa4bf72fbd98cac6ed55ba",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.attn_sconv.weight",
        "tensor_map_input": "model.layers.7.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L07_MLP_SCONV": {
        "absolute_start": 2174330976,
        "data_offsets": [2174182560, 2174183584],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.7.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 7,
        "mapped_name": "blk.7.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "7e6153ee43d54af2c8c8caae2da774c835154a67c9f1361d218e9c083c13c17e",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.7.mlp_sconv.weight",
        "tensor_map_input": "model.layers.7.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L08_K_SCONV": {
        "absolute_start": 2188615776,
        "data_offsets": [2188467360, 2188468384],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.8.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "852550c90d07f0ae2c38585f83d606e8987dcfc36031f5057a85ba9da13b56e6",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.8.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L08_Q_CLIP": {
        "absolute_start": 2188623968,
        "data_offsets": [2188475552, 2188476576],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.8.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "6fab1e38667a41b770d2453aa953def1eb3e0209683f21f816827627b3831156",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.8.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L08_REL_CLIP": {
        "absolute_start": 2188630112,
        "data_offsets": [2188481696, 2188482464],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.8.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "35e57752a7ad8cdc49d99174f7ff87cc165e30d71da3d11c8146cf9f7040c943",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.8.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.8.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L08_REL_BIAS": {
        "absolute_start": 2188630880,
        "data_offsets": [2188482464, 2188483488],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.8.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "ae8aee3a44cb6506efbe5467002a928605ee9aab486a092e68421f74c3c91b01",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.8.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L08_V_SCONV": {
        "absolute_start": 2188663648,
        "data_offsets": [2188515232, 2188516256],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.8.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "a6148115a7c441dc12e111580367b233fa2a7dd2e5fc741d1e18ca0e73b46fcf",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.8.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L08_ATTN_SCONV": {
        "absolute_start": 2228194656,
        "data_offsets": [2228046240, 2228047264],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.8.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "599135162f962318bfef8f9ea1313897798cb94d6393beba2f3b9068405de238",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.attn_sconv.weight",
        "tensor_map_input": "model.layers.8.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L08_MLP_SCONV": {
        "absolute_start": 2233526112,
        "data_offsets": [2233377696, 2233378720],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.8.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 8,
        "mapped_name": "blk.8.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "f7055c38072def323535f276dc864e42814104ff6513ca82fc07a4902f95d042",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.8.mlp_sconv.weight",
        "tensor_map_input": "model.layers.8.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L09_K_SCONV": {
        "absolute_start": 2247810912,
        "data_offsets": [2247662496, 2247663520],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.9.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "89c398c94a6aad9103027d6817b49687d09aed1143606379e0f6b8ac479bccb9",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.9.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L09_Q_CLIP": {
        "absolute_start": 2247819104,
        "data_offsets": [2247670688, 2247671712],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.9.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "67e52a1bd4b3ba50827d221bbd222e34bfad12df2e28641e7ab9589590d46bbe",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.9.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L09_REL_CLIP": {
        "absolute_start": 2247825248,
        "data_offsets": [2247676832, 2247677600],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.9.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "1a9f463b066ef86557ac2587cb0de6c77c1ae9c98984dc1b09549d4c6bdc3a17",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.9.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.9.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L09_REL_BIAS": {
        "absolute_start": 2247826016,
        "data_offsets": [2247677600, 2247678624],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.9.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "ba40aa269bfd65742eae40b337a57385ce181e915b28de0f721ca1cf5e5f37c0",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.9.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L09_V_SCONV": {
        "absolute_start": 2247858784,
        "data_offsets": [2247710368, 2247711392],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.9.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "75fe83f7842f1371c2a6d0c244689cff295bfab8acb7c13409603cec457d3b22",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.9.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L09_ATTN_SCONV": {
        "absolute_start": 2287389792,
        "data_offsets": [2287241376, 2287242400],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.9.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "68109eccfce1d46d7eb5446e2ca0c78d1e9c18e4bfa07e00c9562ad089be045b",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.attn_sconv.weight",
        "tensor_map_input": "model.layers.9.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L09_MLP_SCONV": {
        "absolute_start": 2292721248,
        "data_offsets": [2292572832, 2292573856],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.9.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 9,
        "mapped_name": "blk.9.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "05a4e5041b72d00b29202d7b88ec380909b036f4252c8a1986173a1bb9db24ee",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.9.mlp_sconv.weight",
        "tensor_map_input": "model.layers.9.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L10_K_SCONV": {
        "absolute_start": 1050682464,
        "data_offsets": [1050534048, 1050535072],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.10.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "7ead1cfa445f4a3ab0ef8417aa46dd1a784ecbfeb4aff63241ae6411b89b4ca1",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.10.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L10_Q_CLIP": {
        "absolute_start": 1050690656,
        "data_offsets": [1050542240, 1050543264],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.10.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "fb985b20d2b5027d5a8a289166ec8fc6255b5a90f246631778d6440b13564a4e",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.10.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L10_REL_CLIP": {
        "absolute_start": 1050696800,
        "data_offsets": [1050548384, 1050549152],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.10.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "f2fe2445a8dffb5ea513cd0430c4f9ccfd8edfad9400bc7e3caaa7ff0ee80827",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.10.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.10.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L10_REL_BIAS": {
        "absolute_start": 1050697568,
        "data_offsets": [1050549152, 1050550176],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.10.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "3c86aad369e3f1c20a897142e855da1b4fa9ec06ea08ee737c3828b15ee97c71",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.10.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L10_V_SCONV": {
        "absolute_start": 1050730336,
        "data_offsets": [1050581920, 1050582944],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.10.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "6e95c35c1df6bb46800159437589d00f6947d1b53602dc728a253e459b3f7da3",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.10.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L10_ATTN_SCONV": {
        "absolute_start": 1090261344,
        "data_offsets": [1090112928, 1090113952],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.10.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "d318f1e2e91fe4c69f69a9620d89a76d713b20eeb75c7f68f9716b4ef4b6c97f",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.attn_sconv.weight",
        "tensor_map_input": "model.layers.10.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L10_MLP_SCONV": {
        "absolute_start": 1095592800,
        "data_offsets": [1095444384, 1095445408],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.10.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 10,
        "mapped_name": "blk.10.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "3ece00aff0d733fd3d33702e489c8738e09c90012b1d8b0da4f15369aa9af6e1",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.10.mlp_sconv.weight",
        "tensor_map_input": "model.layers.10.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L11_K_STATIC": {
        "absolute_start": 1109877600,
        "data_offsets": [1109729184, 1109730208],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_STATIC",
        "filtered_tensor": "model.layers.11.attn.k_sconv.static_w",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [4, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "824514b1c2e08e032a8776ecdf43f0c92f08799074bf98b91e5bb17eac7aa043",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.k_sconv.static_w",
        "tensor_map_input": "model.layers.11.attn.k_sconv.weight",
        "transform": "flip_transpose_column3",
    },
    "L11_K_PROJ": {
        "absolute_start": 1109885792,
        "data_offsets": [1109737376, 1109738400],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_PROJ",
        "filtered_tensor": "model.layers.11.attn.k_sconv.weight_proj",
        "force_quant_expectation": "BASE_FALSE",
        "layer": 11,
        "mapped_name": "blk.11.attn_k_conv_proj.weight",
        "n_dims": 2,
        "output_shape": [32, 2304],
        "shape": [32, 2304],
        "slice_bytes": 1024,
        "slice_sha256": "4fbcd8ee9960bdb9f8f5ba4cde3eb9202cd5dfcd0e7da0de88eff2ecffa97d3a",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.k_sconv.weight_proj",
        "tensor_map_input": "model.layers.11.attn.k_sconv.weight_proj",
        "transform": "none",
    },
    "L11_Q_CLIP": {
        "absolute_start": 1110033248,
        "data_offsets": [1109884832, 1109885856],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.11.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "7ee802b92b879e275d4a9b87e2b0ae121b94c15a36ada341c9b966d6901c8aa9",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.11.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L11_REL_CLIP": {
        "absolute_start": 1110039392,
        "data_offsets": [1109890976, 1109891744],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.11.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "fa2a16a8a96a0812ca478d9e5df3256b27d205a8d4aa4570037710091ebbd4cb",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.11.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.11.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L11_REL_BIAS": {
        "absolute_start": 1110040160,
        "data_offsets": [1109891744, 1109892768],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.11.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "950feb3ea3303b3ebeac8b4768bbd9b89b99602f78c158cf4ca4571c531a1fc1",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.11.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L11_V_STATIC": {
        "absolute_start": 1110072928,
        "data_offsets": [1109924512, 1109925536],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_STATIC",
        "filtered_tensor": "model.layers.11.attn.v_sconv.static_w",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [4, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "0d1e85e5255252e37bf3b8fa172db309737075ff17aeee195b3ebbc87dae751f",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.v_sconv.static_w",
        "tensor_map_input": "model.layers.11.attn.v_sconv.weight",
        "transform": "flip_transpose_column3",
    },
    "L11_V_PROJ": {
        "absolute_start": 1110081120,
        "data_offsets": [1109932704, 1109933728],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_PROJ",
        "filtered_tensor": "model.layers.11.attn.v_sconv.weight_proj",
        "force_quant_expectation": "BASE_FALSE",
        "layer": 11,
        "mapped_name": "blk.11.attn_v_conv_proj.weight",
        "n_dims": 2,
        "output_shape": [32, 2304],
        "shape": [32, 2304],
        "slice_bytes": 1024,
        "slice_sha256": "0e5198e4df789326f5c50e98cba6882df7c523a0b861beee72affda78f8928fd",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn.v_sconv.weight_proj",
        "tensor_map_input": "model.layers.11.attn.v_sconv.weight_proj",
        "transform": "none",
    },
    "L11_ATTN_SCONV": {
        "absolute_start": 1149746784,
        "data_offsets": [1149598368, 1149599392],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.11.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "88d94e4ade26c8e9374887b11ce97ab7f7c7ae4c4807ce73da43dd15b30a46c0",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.attn_sconv.weight",
        "tensor_map_input": "model.layers.11.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L11_MLP_SCONV": {
        "absolute_start": 1155082848,
        "data_offsets": [1154934432, 1154935456],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.11.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 11,
        "mapped_name": "blk.11.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "6f9a33400aa9cfdda2cc46d04307fd897bb05f9fdeddec62e714a35b978f15a2",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.11.mlp_sconv.weight",
        "tensor_map_input": "model.layers.11.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L12_K_SCONV": {
        "absolute_start": 1169376864,
        "data_offsets": [1169228448, 1169229472],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.12.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "df7350c9ac79ebd67b5d086951f83b90be5ec58e51c2f4a1db7868b39f307aeb",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.12.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L12_Q_CLIP": {
        "absolute_start": 1169385056,
        "data_offsets": [1169236640, 1169237664],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.12.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "134a4bb17746da7ce745418f5bb79888a226c02b18985cb409e151111814066e",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.12.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L12_REL_CLIP": {
        "absolute_start": 1169391200,
        "data_offsets": [1169242784, 1169243552],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.12.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "b337d909b952f9f6d75fb38b7cb90b235d57ce94c4fd92c16f84a5555f2f4ef7",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.12.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.12.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L12_REL_BIAS": {
        "absolute_start": 1169391968,
        "data_offsets": [1169243552, 1169244576],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.12.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "7e6c271e0a40396ddeeb8a435f913a794dbd26c36b4585663008cc68cc88f456",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.12.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L12_V_SCONV": {
        "absolute_start": 1169424736,
        "data_offsets": [1169276320, 1169277344],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.12.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "012c6649db28b7773b0ffd094e5bdb883b70c87e3427fb226a6a4ca49a34e23d",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.12.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L12_ATTN_SCONV": {
        "absolute_start": 1208955744,
        "data_offsets": [1208807328, 1208808352],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.12.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "fb052c5065c5f7a35d99930e59ca1062abab06ae2a0b2cb9d1699ce4ec2b52d6",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.attn_sconv.weight",
        "tensor_map_input": "model.layers.12.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L12_MLP_SCONV": {
        "absolute_start": 1214287200,
        "data_offsets": [1214138784, 1214139808],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.12.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 12,
        "mapped_name": "blk.12.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "f78ee0909bb41a25a35d6b4a14484a38b0f8ce86e279e0280ba7c6d5422b58d8",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.12.mlp_sconv.weight",
        "tensor_map_input": "model.layers.12.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L13_K_SCONV": {
        "absolute_start": 1228572000,
        "data_offsets": [1228423584, 1228424608],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.13.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "0fb0e611b0f5f390eced03822b96b5801802b2a9920e8e34fd14c671fb2c0b35",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.13.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L13_Q_CLIP": {
        "absolute_start": 1228580192,
        "data_offsets": [1228431776, 1228432800],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.13.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "03ddfa9575aa01993aa27f2012eec894c63b00ff68030904163889f6e2d55b6e",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.13.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L13_REL_CLIP": {
        "absolute_start": 1228586336,
        "data_offsets": [1228437920, 1228438688],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.13.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "34877fefd60ca84d261a8489501f4ec3a67a2de98e26468c4b3cc37ade59174f",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.13.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.13.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L13_REL_BIAS": {
        "absolute_start": 1228587104,
        "data_offsets": [1228438688, 1228439712],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.13.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "54a1a0272a9aedad618b186c09acb1f37bcf32e061c0e68a9967f79aedd2cafd",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.13.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L13_V_SCONV": {
        "absolute_start": 1228619872,
        "data_offsets": [1228471456, 1228472480],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.13.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "811c79fe6b6d682958ccaaa3afd4a28a40dbe42a34f341a0891079ebb565c7b3",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.13.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L13_ATTN_SCONV": {
        "absolute_start": 1268150880,
        "data_offsets": [1268002464, 1268003488],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.13.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "c9614265ffac56605b2522c7bcfb21867d731363e42efcc98becc94abe89ab1b",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.attn_sconv.weight",
        "tensor_map_input": "model.layers.13.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L13_MLP_SCONV": {
        "absolute_start": 1273482336,
        "data_offsets": [1273333920, 1273334944],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.13.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 13,
        "mapped_name": "blk.13.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "736a3ec4d52703be34f18dd4dbabc2e50eefab5a8de2d0d855853f03b5e58c34",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.13.mlp_sconv.weight",
        "tensor_map_input": "model.layers.13.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L14_K_SCONV": {
        "absolute_start": 1287767136,
        "data_offsets": [1287618720, 1287619744],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.14.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "8d067b19cd85df72b1a439d81f0e01c4422151ea82592927ddff567c7cec9d1b",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.14.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L14_Q_CLIP": {
        "absolute_start": 1287775328,
        "data_offsets": [1287626912, 1287627936],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.14.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "57c3d32ffa5bf24de750ab863c46888ffcebcbe482f315fd1115fdfa10040047",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.14.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L14_REL_CLIP": {
        "absolute_start": 1287781472,
        "data_offsets": [1287633056, 1287633824],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.14.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "e987c878109131988b3e11983bfe89705616aca2c4c27b158415cf9a6e3c4392",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.14.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.14.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L14_REL_BIAS": {
        "absolute_start": 1287782240,
        "data_offsets": [1287633824, 1287634848],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.14.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "b78da3acd6a3f9877154f4c459c067e2c20479eaeab91a0bd047982f9c2f6894",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.14.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L14_V_SCONV": {
        "absolute_start": 1287815008,
        "data_offsets": [1287666592, 1287667616],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.14.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "97169594dee8e9d7e0f24c43d0cf46b9593af5892543e4df7a5bb69b3e40d98d",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.14.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L14_ATTN_SCONV": {
        "absolute_start": 1327346016,
        "data_offsets": [1327197600, 1327198624],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.14.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "8213fd375a5888c0bc1851398b64c88872220a68a771567a329aea0efb96e295",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.attn_sconv.weight",
        "tensor_map_input": "model.layers.14.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L14_MLP_SCONV": {
        "absolute_start": 1332677472,
        "data_offsets": [1332529056, 1332530080],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.14.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 14,
        "mapped_name": "blk.14.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "41fe80ac8f5801f2092baa27dea998c33010b918f95b954134930380ecdeb543",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.14.mlp_sconv.weight",
        "tensor_map_input": "model.layers.14.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L15_K_SCONV": {
        "absolute_start": 1346962272,
        "data_offsets": [1346813856, 1346814880],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.15.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "f78f0c0eb3cb688d26b5d27ffa84f4df7954f06640816feea13acb51918bf0b7",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.15.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L15_Q_CLIP": {
        "absolute_start": 1346970464,
        "data_offsets": [1346822048, 1346823072],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.15.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "d55b0a2dc3b0c1d4979f892a0712cf412bb98a359b92e5ffe5f608f076f3f9c7",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.15.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L15_REL_CLIP": {
        "absolute_start": 1346976608,
        "data_offsets": [1346828192, 1346828960],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.15.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "d69839818ec6edb724beebeca97cb490941c61d7d5fc54804cb3baf7dbdb33b1",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.15.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.15.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L15_REL_BIAS": {
        "absolute_start": 1346977376,
        "data_offsets": [1346828960, 1346829984],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.15.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "6004d588b3ea99d037289143d19c6d6882bc378345a51b86be111d34ca2d0a32",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.15.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L15_V_SCONV": {
        "absolute_start": 1347010144,
        "data_offsets": [1346861728, 1346862752],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.15.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "faa4d671f250f9fb072022619fb9043b6f37c8d2b11bbf9a4a3ecda5996d7f1a",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.15.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L15_ATTN_SCONV": {
        "absolute_start": 1386541152,
        "data_offsets": [1386392736, 1386393760],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.15.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "95480f99fbc0bc3a14ec3d7e80faf7b9f8f647cecdd8b4b9476b78cac49c457b",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.attn_sconv.weight",
        "tensor_map_input": "model.layers.15.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L15_MLP_SCONV": {
        "absolute_start": 1391872608,
        "data_offsets": [1391724192, 1391725216],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.15.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 15,
        "mapped_name": "blk.15.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "6c8170f67018d20930c56c07c1077141ca58387d5c3d880e4ef4bab497a8bf63",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.15.mlp_sconv.weight",
        "tensor_map_input": "model.layers.15.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L16_K_SCONV": {
        "absolute_start": 1406157408,
        "data_offsets": [1406008992, 1406010016],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_SCONV",
        "filtered_tensor": "model.layers.16.attn.k_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "13ea9394b1cf19ee6479f30d31736c16ccc91b079e155a3589322624ad62c114",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.attn.k_sconv.weight",
        "tensor_map_input": "model.layers.16.attn.k_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L16_Q_CLIP": {
        "absolute_start": 1406165600,
        "data_offsets": [1406017184, 1406018208],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.16.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "3e3c3418b86e329db9c71c496b4433a885094dd9c9513160a738ac2ef99d5ffe",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.16.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L16_REL_CLIP": {
        "absolute_start": 1406171744,
        "data_offsets": [1406023328, 1406024096],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.16.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "06d17d8cc4c1c7f6ace9e4f7ff17ad0554dc3f073ed2d45f03bcca98c67fdd34",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.16.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.16.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L16_REL_BIAS": {
        "absolute_start": 1406172512,
        "data_offsets": [1406024096, 1406025120],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.16.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "a831523c3ccd4866a05b57bc065f06bd5734106e54c887fb5886db12eaefb77e",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.16.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L16_V_SCONV": {
        "absolute_start": 1406205280,
        "data_offsets": [1406056864, 1406057888],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_SCONV",
        "filtered_tensor": "model.layers.16.attn.v_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [1024, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "6d03c4916154c757da072ffae60002bfdd5c687b9ba18ca42e495e8292d2da3a",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.attn.v_sconv.weight",
        "tensor_map_input": "model.layers.16.attn.v_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L16_ATTN_SCONV": {
        "absolute_start": 1445736288,
        "data_offsets": [1445587872, 1445588896],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.16.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "90ac56b6f6d33c799b723f8e7f985b41f97a6c04c80f102ecbe5304aca4d7454",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.attn_sconv.weight",
        "tensor_map_input": "model.layers.16.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L16_MLP_SCONV": {
        "absolute_start": 1451067744,
        "data_offsets": [1450919328, 1450920352],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.16.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 16,
        "mapped_name": "blk.16.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "ac67db41bdb7b0c8cfbf6f70b6bf81b11ac145d6e599f1e04e80790f5273cfda",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.16.mlp_sconv.weight",
        "tensor_map_input": "model.layers.16.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L17_K_STATIC": {
        "absolute_start": 1465352544,
        "data_offsets": [1465204128, 1465205152],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_STATIC",
        "filtered_tensor": "model.layers.17.attn.k_sconv.static_w",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_k_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [4, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "b8fb03f11f68f35e2c61fbdd3df037e105533676e67a5bd1e5ccc7050135bdd6",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.k_sconv.static_w",
        "tensor_map_input": "model.layers.17.attn.k_sconv.weight",
        "transform": "flip_transpose_column3",
    },
    "L17_K_PROJ": {
        "absolute_start": 1465360736,
        "data_offsets": [1465212320, 1465213344],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "K_PROJ",
        "filtered_tensor": "model.layers.17.attn.k_sconv.weight_proj",
        "force_quant_expectation": "BASE_FALSE",
        "layer": 17,
        "mapped_name": "blk.17.attn_k_conv_proj.weight",
        "n_dims": 2,
        "output_shape": [32, 2304],
        "shape": [32, 2304],
        "slice_bytes": 1024,
        "slice_sha256": "e63518db9b04c54ac3814dde1f707d5986588f7187333c8615e2af468f2a39d9",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.k_sconv.weight_proj",
        "tensor_map_input": "model.layers.17.attn.k_sconv.weight_proj",
        "transform": "none",
    },
    "L17_Q_CLIP": {
        "absolute_start": 1465508192,
        "data_offsets": [1465359776, 1465360800],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "Q_CLIP",
        "filtered_tensor": "model.layers.17.attn.q_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_q_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 128],
        "shape": [24, 128],
        "slice_bytes": 1024,
        "slice_sha256": "d72b995bf56fdc5924d8ecb29f53f1da66a44899b2c099cdb6e7f1f203cead0c",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.q_l2_clip.scale",
        "tensor_map_input": "model.layers.17.attn.q_l2_clip.scale",
        "transform": "none",
    },
    "L17_REL_CLIP": {
        "absolute_start": 1465514336,
        "data_offsets": [1465365920, 1465366688],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_CLIP",
        "filtered_tensor": "model.layers.17.attn.rel_l2_clip.scale",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_rel_clip.weight",
        "n_dims": 2,
        "output_shape": [24, 16],
        "shape": [24, 16],
        "slice_bytes": 768,
        "slice_sha256": "5aa47a94719b7f2c98ae9787045d062637bfc62d7470d0e215019157c20c4a64",
        "slice_values": 384,
        "source_tensor": "model.llm.layers.17.attn.rel_l2_clip.scale",
        "tensor_map_input": "model.layers.17.attn.rel_l2_clip.scale",
        "transform": "none",
    },
    "L17_REL_BIAS": {
        "absolute_start": 1465515104,
        "data_offsets": [1465366688, 1465367712],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "REL_BIAS",
        "filtered_tensor": "model.layers.17.attn.rel_logits_proj.proj",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_rel_bias.weight",
        "n_dims": 2,
        "output_shape": [1024, 16],
        "shape": [16, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "a0a394abe742de34a7f6240b1aaf08d21ff534074fee3a96285179873b46e9a0",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.rel_logits_proj.proj",
        "tensor_map_input": "model.layers.17.attn.rel_logits_proj.proj",
        "transform": "transpose",
    },
    "L17_V_STATIC": {
        "absolute_start": 1465547872,
        "data_offsets": [1465399456, 1465400480],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_STATIC",
        "filtered_tensor": "model.layers.17.attn.v_sconv.static_w",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_v_conv.weight",
        "n_dims": 2,
        "output_shape": [1024, 4],
        "shape": [4, 1024],
        "slice_bytes": 1024,
        "slice_sha256": "62d5d4e1a1ec70c8cc285db2ac2cdb0e9e9f052f19b9bf40ba193c1f665cf1fc",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.v_sconv.static_w",
        "tensor_map_input": "model.layers.17.attn.v_sconv.weight",
        "transform": "flip_transpose_column3",
    },
    "L17_V_PROJ": {
        "absolute_start": 1465556064,
        "data_offsets": [1465407648, 1465408672],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "V_PROJ",
        "filtered_tensor": "model.layers.17.attn.v_sconv.weight_proj",
        "force_quant_expectation": "BASE_FALSE",
        "layer": 17,
        "mapped_name": "blk.17.attn_v_conv_proj.weight",
        "n_dims": 2,
        "output_shape": [32, 2304],
        "shape": [32, 2304],
        "slice_bytes": 1024,
        "slice_sha256": "48a170dee0e509396d25ff0988b2b83841e15992ca3309e00cd9d3ac3718bb1f",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn.v_sconv.weight_proj",
        "tensor_map_input": "model.layers.17.attn.v_sconv.weight_proj",
        "transform": "none",
    },
    "L17_ATTN_SCONV": {
        "absolute_start": 1505221728,
        "data_offsets": [1505073312, 1505074336],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "ATTN_SCONV",
        "filtered_tensor": "model.layers.17.attn_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.attn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "5800c26afce04329c0e510107bf884a729acb046f71b628a181cd95cb169cb30",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.attn_sconv.weight",
        "tensor_map_input": "model.layers.17.attn_sconv.weight",
        "transform": "squeeze_dim_1",
    },
    "L17_MLP_SCONV": {
        "absolute_start": 1510557792,
        "data_offsets": [1510409376, 1510410400],
        "dtype": "BF16",
        "emitted_dtype": "F32",
        "family": "MLP_SCONV",
        "filtered_tensor": "model.layers.17.mlp_sconv.weight",
        "force_quant_expectation": "F32_ENUM",
        "layer": 17,
        "mapped_name": "blk.17.ffn_post_conv.weight",
        "n_dims": 2,
        "output_shape": [2304, 4],
        "shape": [2304, 1, 4],
        "slice_bytes": 1024,
        "slice_sha256": "3d8a650e71184177e63bb4d9f803239f8b6aa4c9af450095c0c1fccc41721838",
        "slice_values": 512,
        "source_tensor": "model.llm.layers.17.mlp_sconv.weight",
        "tensor_map_input": "model.layers.17.mlp_sconv.weight",
        "transform": "squeeze_dim_1",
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
    "slice_coverage",
    "m60_layer6_digest_overlap",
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
    "transitive_source_pins", "slice_coverage", "m60_layer6_digest_overlap",
)
_CONVERTER_CACHE = {}


def cca_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def cca_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def cca_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = cca_json_bytes(payload)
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


def cca_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(path, cca_json_bytes(
            cca_fail_closed_summary(cca_display_summary_path(REPO_ROOT, path))
        ))
        return True
    except OSError:
        return False


def cca_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def cca_measure_sha256(path):
    try:
        return cca_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) if path.is_file() else None
    except OSError:
        return None


def cca_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def cca_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def cca_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def cca_display_summary_path(root, summary_path):
    """Report the actual output path, relative to root when possible."""
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def cca_strip_embedded_content(facts):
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


def cca_build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL):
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


def cca_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = cca_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"],
        {name: 0 for name in SLICE_NAMES}, summary_path,
    )
    summary["sentinel"] = True
    return summary


def cca_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def cca_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = cca_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def cca_check_embedded_slice_blobs(facts):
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
            if len(raw) != expected["slice_bytes"] or cca_sha256_bytes(raw) != expected["slice_sha256"]:
                return False
            if entry != dict(expected, base64=encoded):
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def cca_check_slice_identity(facts):
    try:
        section = facts["slice"]
        if set(section) != set(SLICE_KEYS):
            return False
        for key, expected in EXPECTED_SLICES.items():
            entry = section[key]
            start, stop = entry["data_offsets"]
            if not cca_is_int(start) or not cca_is_int(stop) or not 0 <= start < stop:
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
                    or not all(cca_is_int(dim) and dim > 0 for dim in dims)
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
            if entry["tensor_map_input"] != expected["tensor_map_input"]:
                return False
            if entry["mapped_name"] != expected["mapped_name"] or entry["source_tensor"] != expected["source_tensor"]:
                return False
            if entry["slice_sha256"] != expected["slice_sha256"]:
                return False
            if entry["layer"] != expected["layer"] or entry["family"] != expected["family"]:
                return False
            if (
                entry["force_quant_expectation"] not in QUANT_EXPECTATIONS
                or entry["force_quant_expectation"] != expected["force_quant_expectation"]
            ):
                return False
        starts = [section[key]["data_offsets"][0] for key in SLICE_KEYS]
        if sorted(starts) != sorted(set(starts)):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def cca_check_slice_coverage(facts):
    try:
        section = facts["slice"]
        if not isinstance(section, dict) or len(section) != 88:
            return False
        if set(section) != set(SLICE_KEYS):
            return False
        per_layer = {layer: 0 for layer in CORE_LAYERS}
        for key, entry in section.items():
            expected = EXPECTED_SLICES[key]
            layer = entry["layer"]
            family = entry["family"]
            if layer not in CORE_LAYERS or not cca_is_int(layer):
                return False
            if key != "L%02d_%s" % (layer, family):
                return False
            expected_families = BOUNDARY_FAMILIES if layer in BOUNDARY_LAYERS else NORMAL_FAMILIES
            if family not in expected_families:
                return False
            per_layer[layer] += 1
        for layer in CORE_LAYERS:
            wanted = len(BOUNDARY_FAMILIES) if layer in BOUNDARY_LAYERS else len(NORMAL_FAMILIES)
            if per_layer[layer] != wanted:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def cca_check_m60_overlap(facts):
    """Reproduce the seven frozen M60 layer-6 digests inside the all-layer set."""
    try:
        section = facts["slice"]
        for family, digest in M60_LAYER6_DIGESTS.items():
            key = "L06_" + family.upper()
            entry = section[key]
            if entry["layer"] != 6 or entry["family"] != family.upper():
                return False
            if entry["slice_sha256"] != digest:
                return False
            raw = base64.b64decode(entry["base64"].encode("ascii"), validate=True)
            if len(raw) != entry["slice_bytes"] or cca_sha256_bytes(raw) != digest:
                return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def cca_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
    )


def cca_check_live_hash(path, expected):
    return path.is_file() and cca_sha256_bytes(path.read_bytes()) == expected


def cca_check_converter_needles(root, facts):
    text = cca_read_text(root / CONVERTER_REL)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == CONVERTER_NEEDLES and all(needle in text for needle in pinned)


def cca_check_tensor_map_needles(root, facts):
    text = cca_read_text(root / TENSOR_MAPPING_REL)
    try:
        pinned = facts["tensor_map"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == TENSOR_MAP_NEEDLES and all(needle in text for needle in pinned)


def cca_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def cca_check_tensor_map_pins(facts):
    return isinstance(facts, dict) and facts.get("tensor_map") == EXPECTED_TENSOR_MAP


def cca_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = cca_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != EXPECTED_TRANSITIVE_SOURCES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def cca_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = cca_collect_source_snapshot(root, facts)
    return ok


def cca_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def cca_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def cca_check_no_network():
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


def cca_check_no_probe_read():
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


def cca_check_summary_shape(summary):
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
        or not all(cca_is_int(value) for value in counts.values())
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
    if summary["converter_sha256"] is not None and not cca_is_sha256(summary["converter_sha256"]):
        return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not cca_is_sha256(summary[key]):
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
            or not all(cca_is_int(dim) and dim > 0 for dim in shape)
        ):
            return False
        forced = summary["force_quant_values"][name]
        if forced is not None and not cca_is_int(forced):
            return False
        if not cca_is_sha256(summary["slice_digests"][name]):
            return False
        if not cca_is_int(summary["differing_bytes"][name]) or summary["differing_bytes"][name] != 0:
            return False
        digest = summary[name + "_f32_sha256"]
        if digest is not None and not cca_is_sha256(digest):
            return False
    return "sentinel" not in summary


def cca_decode_slices(facts):
    section = facts["slice"]
    return {
        name: base64.b64decode(section[name]["base64"].encode("ascii"), validate=True)
        for name in SLICE_NAMES
    }


def cca_torch_bf16_bytes(raw):
    """Torch interpretation of the embedded BF16 bytes, widened to F32."""
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
    return tensor.float().numpy().tobytes()


def cca_python_bf16_bytes(raw):
    """Independent BF16 decode: code<<16 into F32 bits, no torch and no gguf."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return struct.pack("<%dI" % len(codes), *[code << 16 for code in codes])


def cca_count_differing_bytes(left, right):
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
            raise ImportError("M66: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _CCFSnapshotLoader(fullname, source, origin, is_package)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _cca_preload_external_modules():
    for name in EXTERNAL_PRELOAD_MODULES:
        try:
            __import__(name)
        except ImportError:
            pass
    # transformers resolves AutoConfig lazily; force that import before the
    # snapshot loader is installed so no unpinned submodule is needed later.
    try:
        import transformers as _cca_tf
        getattr(_cca_tf, "AutoConfig", None)
    except Exception:
        pass


def cca_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m66_conv_all_" + cca_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def cca_install_snapshot_loader(root, snapshot, converter_path):
    _cca_preload_external_modules()
    module_map, prefix = cca_build_module_map(root, snapshot, converter_path)
    finder = _CCFSnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def cca_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def cca_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = cca_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M66: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M66: converter source is not in the pinned snapshot")
    key = (str(path), cca_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = cca_install_snapshot_loader(root, snapshot, path)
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
        cca_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def cca_make_minimal_instance(module):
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


def cca_run_real_code_checks(facts, module, blobs, info):
    """Call the real filter, name map, force-quant and modify paths for all 88 slices."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    observations = {
        "emitted_names": {key: None for key in SLICE_KEYS},
        "emitted_shapes": {key: None for key in SLICE_KEYS},
        "force_quant_values": {key: None for key in SLICE_KEYS},
    }
    try:
        gguf = module.gguf
        cls = module.Inkling2LoopModel
        tensor_map = gguf.TensorNameMap(getattr(gguf.MODEL_ARCH, MODEL_ARCH_NAME), N_BLOCKS)
        dummy, _, _ = cca_make_minimal_instance(module)
        filtered_ok = True
        mapped_ok = True
        quant_ok = True
        modify_ok = True
        for key in SLICE_KEYS:
            entry = facts["slice"][key]
            raw_name = entry["source_tensor"]
            layer = entry["layer"]
            filtered, _ = cls.filter_tensors((raw_name, lambda: None))
            filtered_ok = filtered_ok and filtered == entry["filtered_tensor"]
            mapped = tensor_map.get_name(entry["tensor_map_input"], try_suffixes=TRY_SUFFIXES)
            emitted = None
            if mapped is not None:
                emitted = mapped if mapped.endswith(".weight") else mapped + ".weight"
                observations["emitted_names"][key] = emitted
            mapped_ok = mapped_ok and emitted == entry["mapped_name"]
            quant = dummy.tensor_force_quant(raw_name, emitted, layer, entry["n_dims"])
            expectation = entry["force_quant_expectation"]
            if expectation == "F32_ENUM":
                quant_good = (
                    type(quant) is gguf.GGMLQuantizationType
                    and quant == gguf.GGMLQuantizationType.F32
                )
            elif expectation == "BASE_FALSE":
                quant_good = quant is False
            else:
                quant_good = False
            try:
                quant_int = int(quant)
            except (TypeError, ValueError):
                quant_int = None
            observations["force_quant_values"][key] = quant_int
            quant_ok = quant_ok and quant_good and quant_int == 0
            shape = tuple(entry["shape"])
            full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            decoded = cca_python_bf16_bytes(blobs[key])
            values = torch.frombuffer(bytearray(decoded), dtype=torch.float32).clone()
            full.view(-1)[:values.numel()].copy_(values)
            emitted_tensors = list(dummy.modify_tensors(full, filtered, layer))
            ok = len(emitted_tensors) == 1 and emitted_tensors[0][0] == entry["mapped_name"]
            if ok:
                out_name, out_tensor = emitted_tensors[0]
                observations["emitted_shapes"][key] = list(out_tensor.shape)
                ok = (
                    out_tensor.dtype == torch.float32
                    and tuple(out_tensor.shape) == tuple(entry["output_shape"])
                    and out_tensor.numel() == full.numel()
                )
            if ok:
                out_bytes = out_tensor.contiguous().view(torch.uint8).numpy().tobytes()
                full_bytes = full.contiguous().view(torch.uint8).numpy().tobytes()
                transform = entry["transform"]
                if transform == "transpose":
                    column = out_tensor[:, 0].contiguous().view(torch.uint8).numpy().tobytes()
                    ok = (
                        bool(torch.equal(out_tensor, full.T))
                        and column[:len(decoded)] == decoded
                        and out_bytes != full_bytes
                    )
                elif transform == "flip_transpose_column3":
                    column = out_tensor[:, 3].contiguous().view(torch.uint8).numpy().tobytes()
                    ok = (
                        bool(torch.equal(out_tensor, full.flip(0).T))
                        and column[:len(decoded)] == decoded
                        and out_bytes != full_bytes
                    )
                elif transform == "squeeze_dim_1":
                    ok = out_bytes == full_bytes and out_bytes[:len(decoded)] == decoded
                elif transform == "none":
                    ok = (
                        out_bytes == full_bytes
                        and out_bytes[:len(decoded)] == decoded
                        and tuple(out_tensor.shape) == shape
                    )
                else:
                    ok = False
            modify_ok = modify_ok and ok
        result["filtered_names_live"] = bool(filtered_ok)
        result["mapped_names_live"] = bool(mapped_ok)
        result["force_quant_f32_live"] = bool(quant_ok)
        result["modify_tensors_live"] = bool(modify_ok)
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result, observations


def cca_run_bf16_checks(facts, blobs):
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
        torch_bytes = cca_torch_bf16_bytes(raw)
        python_bytes = cca_python_bf16_bytes(raw)
        diff = cca_count_differing_bytes(torch_bytes, python_bytes)
        differing[name] = diff
        codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
        finite = (
            len(torch_bytes) == values * 4
            and len(python_bytes) == values * 4
            and all(math.isfinite(struct.unpack("<f", struct.pack("<I", code << 16))[0]) for code in codes)
        )
        result[name + "_torch_bf16_digest"] = (
            torch_bytes == python_bytes
            and cca_sha256_bytes(raw) == expected
        )
        result[name + "_python_bf16_digest"] = (
            len(python_bytes) == values * 4
            and cca_sha256_bytes(python_bytes) == cca_sha256_bytes(torch_bytes)
            and cca_sha256_bytes(raw) == expected
        )
        result[name + "_bit_exact"] = bool(
            diff == 0 and torch_bytes == python_bytes and cca_sha256_bytes(raw) == expected
        )
        result["finite_values"] = result["finite_values"] and finite
        if result[name + "_torch_bf16_digest"] and result[name + "_python_bf16_digest"]:
            f32_digests[name] = cca_sha256_bytes(python_bytes)
    result["finite_values"] = bool(result["finite_values"])
    return result, differing, f32_digests


def cca_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = cca_verdict_counts
    trusted_build_summary = cca_build_summary
    trusted_json_bytes = cca_json_bytes
    trusted_write_json = cca_write_json
    trusted_sha256_bytes = cca_sha256_bytes
    trusted_check_summary_shape = cca_check_summary_shape
    trusted_fail_closed_summary = cca_fail_closed_summary
    trusted_neutralize_summary = cca_neutralize_summary
    trusted_display_path = cca_display_summary_path
    trusted_load_module = cca_load_converter_module
    trusted_run_real_code = cca_run_real_code_checks
    trusted_run_bf16 = cca_run_bf16_checks
    trusted_restore = _cca_restore_trusted_state
    trusted_check_transitive = cca_check_transitive_source_pins
    trusted_collect_snapshot = cca_collect_source_snapshot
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
    differing_measured = False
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
        checks["frozen_contract"] = cca_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            cca_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["embedded_slice_blobs"] = cca_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = cca_check_slice_identity(facts)
        checks["slice_coverage"] = cca_check_slice_coverage(facts)
        checks["m60_layer6_digest_overlap"] = cca_check_m60_overlap(facts)
        checks["frozen_header_provenance"] = cca_check_header_provenance(facts)
        checks["converter_live_sha256"] = cca_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = cca_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = cca_check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = cca_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = cca_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = cca_check_dependency_pins(facts)
        checks["tensor_map_pins"] = cca_check_tensor_map_pins(facts)
        checks["converter_needles"] = cca_check_converter_needles(root, facts)
        checks["tensor_map_needles"] = cca_check_tensor_map_needles(root, facts)
        snapshot_ok, source_snapshot = trusted_collect_snapshot(root, facts)
        checks["transitive_source_pins"] = snapshot_ok
        checks["scope_flags"] = cca_check_scope_flags(facts)
        checks["summary_expectations"] = cca_check_summary_expectations(facts)
        checks["no_network"] = cca_check_no_network()
        checks["no_probe_read"] = cca_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        live_ok = False
        if integrity_ok:
            module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
            blobs = cca_decode_slices(facts)
            real_code, observations = trusted_run_real_code(facts, module, blobs, info)
            for name in LIVE_CHECK_NAMES:
                checks[name] = bool(real_code[name])
            computed, differing, f32_digests = trusted_run_bf16(facts, blobs)
            differing_measured = True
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
        measured = bool(integrity_ok and differing_measured)
        if measured:
            info.append(
                "evidence: real HF slice from %s, header len %d, data base %d, sha256 %s, %d tensors; "
                "checker decodes embedded bytes only, no network calls"
                % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
            )
            info.append(
                "slices: all 12 core loop layers 6..17, %d real BF16 slices; %s"
                % (
                    len(SLICE_KEYS),
                    ", ".join(
                        "%s sha256 %s at %d -> %s shape %s"
                        % (
                            key, EXPECTED_SLICES[key]["slice_sha256"],
                            EXPECTED_SLICES[key]["absolute_start"],
                            EXPECTED_SLICES[key]["mapped_name"],
                            EXPECTED_SLICES[key]["output_shape"],
                        )
                        for key in SLICE_KEYS
                    ),
                )
            )
        else:
            info.append(
                "evidence: NOT VERIFIED; integrity gate closed or BF16 measurement "
                "skipped, so embedded bytes, real-HF provenance and converter results "
                "are contract claims only, not authenticated; %d declared slice entries"
                % len(SLICE_KEYS)
            )
        info.append(
            "boundary layers 11 and 17 use static_w flip(0).T with the leading "
            "BF16 slice checked in emitted column 3, and weight_proj passthrough; "
            "the four weight_proj force-quant calls return the base fallback False "
            "(int 0), each pinned and type-checked separately from the F32 enum"
            if live_ok else
            "boundary layers 11 and 17 use static_w flip(0).T with the leading "
            "BF16 slice checked in emitted column 3, and weight_proj passthrough; "
            "NOT MEASURED on this NO_GO run; the four weight_proj force-quant tokens "
            "are contract-declared base-fallback False (int 0), not authenticated"
        )
        if measured:
            info.append(
                "BF16 decode: 88 slices, %d BF16 values, %d decoded F32 bytes; "
                "torch bfloat16 and pure-python code<<16 decoders agree; "
                "agreement digest %s"
                % (
                    sum(EXPECTED_SLICES[key]["slice_values"] for key in SLICE_KEYS),
                    sum(EXPECTED_SLICES[key]["slice_values"] * 4 for key in SLICE_KEYS),
                    cca_sha256_bytes("".join(
                        f32_digests[key] or "-" for key in SLICE_KEYS
                    ).encode("ascii")),
                )
            )
            differing_line = ", ".join(
                "%s %d/%d" % (
                    key, differing[key], EXPECTED_SLICES[key]["slice_values"] * 4,
                )
                for key in SLICE_KEYS
            )
            info.append(
                ("bit-exact: torch bfloat16 to F32 and independent code<<16 decoder agree; "
                 if all(differing[key] == 0 for key in SLICE_KEYS) else "bit-exact check FAILED; ")
                + "differing F32 bytes " + differing_line
            )
        else:
            info.append(
                "BF16 decode: NOT MEASURED; integrity gate closed or decode skipped, "
                "so no decoder agreement or digest was established"
            )
            info.append(
                "bit-exact: NOT MEASURED; any zero differing_bytes values in this "
                "NO_GO summary are structural placeholders, not a measurement"
            )
        info.append(
            "real converter: filter_tensors and TensorNameMap give the frozen filtered and "
            "emitted names; tensor_force_quant matches each strict declared token and "
            "modify_tensors emits one F32 tensor with squeeze, transpose, flip-transpose "
            "or no-op shape and byte-exact decoded values for all 88 slices" if live_ok
            else "real converter name, force-quant or modify check FAILED"
        )
        info.append(
            "needles: converter source pins the name normalization, the F32 force-quant "
            "suffix set, sconv squeeze, rel-bias transpose, static_w flip(0).T rewrite; "
            "the tensor map pins all nine source entries and the try-suffix tuple"
            if checks["converter_needles"] and checks["tensor_map_needles"] else
            "needles: NOT VERIFIED on this NO_GO run; converter and tensor-map pins are contract claims only"
        )
        if (
            base_sha == BASE_SHA256
            and mapping_sha == TENSOR_MAPPING_SHA256
            and constants_sha == CONSTANTS_SHA256
            and lazy_sha == LAZY_SHA256
        ):
            info.append(
                "dependency closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s"
                % (
                    BASE_REL, BASE_SHA256, TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256,
                    CONSTANTS_REL, CONSTANTS_SHA256, LAZY_REL, LAZY_SHA256,
                )
            )
        else:
            info.append(
                "dependency closure: NOT VERIFIED on this NO_GO run; measured "
                "%s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s; "
                "declared pins are contract claims only"
                % (
                    BASE_REL, base_sha, TENSOR_MAPPING_REL, mapping_sha,
                    CONSTANTS_REL, constants_sha, LAZY_REL, lazy_sha,
                )
            )
        info.append(
            ("transitive source pins: %d Python files under conversion/ and "
             "gguf-py/gguf/ are frozen and verified before any import; no bytecode "
             "cache is read or written" % len(EXPECTED_TRANSITIVE_SOURCES))
            if checks["transitive_source_pins"] else
            "transitive source pins: NOT VERIFIED on this NO_GO run; %d declared entries are contract claims only" % len(EXPECTED_TRANSITIVE_SOURCES)
        )
        info.append(DOC_NOTE)
        info.append(CYCLE_AUDIT_REQUIRED)
        checks["run_completed"] = integrity_ok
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


def cca_print_summary(summary):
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


def cca_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def cca_main(argv=None):
    trusted_run = cca_run_check
    trusted_print = cca_print_summary
    args = cca_parse_args(argv)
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
    "cca_verdict_counts", "cca_build_summary", "cca_json_bytes", "cca_sha256_bytes",
    "cca_check_summary_shape", "cca_write_json", "cca_fail_closed_summary",
    "cca_neutralize_summary", "cca_display_summary_path", "cca_load_json",
    "cca_measure_sha256", "cca_read_text", "cca_is_sha256", "cca_is_int",
    "cca_check_frozen_contract", "cca_check_embedded_slice_blobs",
    "cca_check_slice_identity", "cca_check_header_provenance",
    "cca_check_live_hash", "cca_check_dependency_pins", "cca_check_tensor_map_pins",
    "cca_check_transitive_source_pins", "cca_check_converter_needles",
    "cca_check_tensor_map_needles", "cca_check_scope_flags",
    "cca_check_summary_expectations", "cca_check_no_network", "cca_check_no_probe_read",
    "cca_decode_slices", "cca_torch_bf16_bytes", "cca_python_bf16_bytes",
    "cca_count_differing_bytes", "cca_load_converter_module",
    "cca_make_minimal_instance", "cca_run_real_code_checks", "cca_run_bf16_checks",
    "cca_collect_source_snapshot", "cca_build_module_map", "cca_install_snapshot_loader",
    "cca_remove_snapshot_loader", "_cca_preload_external_modules",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_GLOBAL_NAMES += ("cca_check_slice_coverage", "cca_check_m60_overlap")
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _cca_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(cca_main())
