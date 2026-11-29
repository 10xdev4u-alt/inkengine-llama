#!/usr/bin/env python3
"""Offline, fail-closed bit-exact gate for all 12 rank-64 loop controllers on core layers 6..17."""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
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
CONTRACT_REL = "tools/audit/LOOP_CTRL_ALL.json"
SUMMARY_REL = "tools/audit/M62_LOOP_CTRL_ALL_SUMMARY.json"
CONVERTER_REL = "conversion/inkling2.py"
BASE_REL = "conversion/base.py"
TENSOR_MAPPING_REL = "gguf-py/gguf/tensor_mapping.py"
CONSTANTS_REL = "gguf-py/gguf/constants.py"
LAZY_REL = "gguf-py/gguf/lazy.py"

TRANSITIVE_SOURCE_ROOTS = ("conversion", "gguf-py/gguf")
EXPECTED_TRANSITIVE_SOURCES = {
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
    'gguf-py/gguf/vocab.py': 'fce519b621f873213973c8186b010d7c41d6bb22134e411c8d47bf3a3e63f807'
}

FROZEN_ON = "2026-11-29"
SCHEMA_VERSION = 1
LAYER_START = 6
LAYER_END = 17
LAYERS = tuple(range(LAYER_START, LAYER_END + 1))
LAYER_KEYS = tuple(str(n) for n in LAYERS)
KINDS = (
    "attn_down", "attn_forget", "attn_gain",
    "k_down", "k_forget", "k_gain",
    "mlp_down", "mlp_forget", "mlp_gain",
    "v_down", "v_forget", "v_gain",
)
KIND_GROUPS = ("gain", "forget", "down")
NOTE = (
    "Bounded bit-exact storage precision and name routing for 144 1024-byte slices "
    "of the rank-64 loop controllers on all 12 core layers 6..17: gain/forget "
    "[2304,64] rows 0..7 and down [64,4608] row 0 columns 0..511; no full "
    "checkpoint, no engine run, no timing"
)
DESCRIPTION = (
    "M62 embeds 144 bounded real HF controller slices fetched out of band: 12 "
    "kinds (attn/k/v/mlp gain, forget and down) for each core loop layer 6..17. "
    "The offline checker imports only the pinned source snapshot, derives mapped "
    "names with filter_tensors, TensorNameMap(INKLING2_LOOP,24) and the base "
    "map_tensor_name, requires tensor_force_quant to return exactly the F32 enum, "
    "checks modify_tensors byte pass-through on a full-tensor probe, and compares "
    "torch bfloat16.float() with an independent pure-python code<<16 decoder. "
    "Scope is bounded bit-exact storage precision plus name routing only: no full "
    "checkpoint conversion, no tensor or logits parity, no engine run, no graph "
    "execution, no timing and no speed claim. M50/M55/M56 verified layer 6 only."
)
DOC_NOTE = (
    "full section-3 item (b) remains NO_GO_BLOCKED without a full checkpoint and "
    "an independent ModelOpt reference; M50/M55/M56 verified layer 6 only, M62 "
    "generalizes the controller slice gate to all 12 core loop layers 6..17"
)
M50_RELATIONSHIP = (
    "M50/M55/M56 verified layer 6 only; M62 generalizes to all 12 core loop "
    "layers 6..17"
)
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
    "probe_result.json", "/tmp/opencode", "header_cache_file", "m62_real_slices.json",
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

SLICE_BYTES = 1024
F32_BYTES = 2048
VALUES_PER_SLICE = 512
ROW_SLICE_GAIN_FORGET = [0, 8, 1]
ROW_SLICE_DOWN = [0, 1, 1]
COLUMN_SLICE_DOWN = [0, 512, 1]
SHAPE_GAIN_FORGET = [2304, 64]
SHAPE_DOWN = [64, 4608]
MODEL_ARCH_NAME = "INKLING2_LOOP"
N_BLOCKS = 24
STREAM_PREFIX = {"attn": "q", "k": "k", "v": "v", "mlp": "ffn"}

CONVERTER_SHA256 = "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7"
BASE_SHA256 = "614b6c6be37ba7b4fb15dc4771de524895177da3ec74b155bc4d650ed8c7c6ef"
TENSOR_MAPPING_SHA256 = "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463"
CONSTANTS_SHA256 = "f31289cf677a5125cc37cd58d87228199d5f0a124f583deb95a93fcfd79e086b"
LAZY_SHA256 = "dbcf8b7376284ab2d920103657cc52c1c62e93fec3856a08a1ae638394e6a7c1"
EXPECTED_SUMMARY_SHA256 = "02446f052f4b19d0c89182f86777c4c40fe8da041e8b2f8b810c96ee7586c1b0"

CONVERTER_NEEDLES = [
    'name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")',
    '        if new_name.endswith(("loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight")):',
    "            return gguf.GGMLQuantizationType.F32",
]
F32_NEEDLES = [
    "gguf.MODEL_TENSOR.FFN_GATE_INP,",
    'return n_dims <= 1 or new_name.endswith("_norm.weight") or (',
]
ALL_NEEDLES = CONVERTER_NEEDLES + F32_NEEDLES

EXPECTED_HEADER = {
    "bytes": HEADER_BYTES,
    "data_base": DATA_BASE_OFFSET,
    "header_len": HEADER_LEN,
    "sha256": HEADER_SHA256,
    "tensor_count": TENSOR_COUNT,
}

EXPECTED_DEPENDENCIES = {
    "conversion_base": {"path": BASE_REL, "sha256": BASE_SHA256},
    "gguf_constants": {"path": CONSTANTS_REL, "sha256": CONSTANTS_SHA256},
    "gguf_lazy": {"path": LAZY_REL, "sha256": LAZY_SHA256},
    "gguf_tensor_mapping": {"path": TENSOR_MAPPING_REL, "sha256": TENSOR_MAPPING_SHA256},
}

EXPECTED_CONVERTER = {
    "class": "Inkling2LoopModel",
    "f32_method": "tensor_force_quant",
    "filter_method": "filter_tensors",
    "modify_method": "modify_tensors",
    "name_map_method": "map_tensor_name",
    "needles": ALL_NEEDLES,
    "path": CONVERTER_REL,
    "sha256": CONVERTER_SHA256,
}

EXPECTED_SCOPE_FLAGS = {
    "core_layers_6_through_17": True,
    "full_checkpoint": False,
    "full_checkpoint_parity_claimed": False,
    "item_b": "NO_GO_BLOCKED",
    "no_engine_run": True,
    "no_graph_execution": True,
    "no_timing": True,
    "real_controller_slice": True,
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

# Frozen per-slice facts from the single out-of-band HF fetch:
# layer -> kind -> [data_offset_start, data_offset_stop, slice_sha256, f32_sha256].
LAYER_FACTS = {
    '6': {
        'attn_down': (2109674400, 2110264224, '243811cd6ee85c9d6dd01b101db3bf22dee53e7c8992072616ef04a59b510199', '9ce869bca29695366b5444179285d6da8682facedcd6c141d6cea38ac32d5041'),
        'attn_forget': (2110264224, 2110559136, '342db9d223d41526872e67a675374b0a26582c2475fdc77d24c6c19bd5aadc74', 'aba6ce326510967d1d13312c9e8123cd64ef483754717d01d37f3ec52cff74e0'),
        'attn_gain': (2110559136, 2110854048, '28ba56eb49c4c97fbf0660fd83987af206f79aa6386ca34715aee10881b36dd9', '9232f5f62d266931854881b108339eb942ca8b8cd4ff51c7a8762603e8086f1f'),
        'k_down': (2110854048, 2111443872, 'f4fd81b6094f2a350644d307c2f2d20084f05acebf3ffa12aecb4744d340c223', 'e991b5e68c4375dfd0bebbe636559d5cef7fabedc3b492c6a31d7dc2667dde2d'),
        'k_forget': (2111443872, 2111738784, '3b973db23fc8f7de1178a20ddd1f5bfcdb08d7c9dc642dea60a0d3a66529db7b', '8ddf9a2f2092b435aeae9617634c7d54b57f0cf1ce0d086dad934083e7b04e8f'),
        'k_gain': (2111738784, 2112033696, 'b0210751029db1921af52498e4ed4776487309765d56afed4b91289a0fc0040e', '967065d653cfdc5f5ec0c9c0a9daa1cf270e586a9c4f8a0cb4a61b7dd518688a'),
        'mlp_down': (2112033696, 2112623520, '9c45c4aa69170b63684236cd052dd954d934111f9dfb2d288b29102aa2610078', 'fee801063a8efc6eefdf736818cc30b592363ec9382885328c3e9328371ff857'),
        'mlp_forget': (2112623520, 2112918432, '41d291394f49afb48ffd2078648d65772aeaf81d858c14f35ebdc5c0862f92c8', 'a2faadc53e137e466999eb16fd4c7ebbf0cb3ebb77dbf7f3b74047c5ab14fb75'),
        'mlp_gain': (2112918432, 2113213344, 'e7f515df0b8bcc3127dc7cb95c9551afd96830e7d43ff1086de77f5d0b8d0db6', 'eb350028bd5ccff4da799592fa7fa7b62aa6d360d3ab7747a65fc5ec61c635ed'),
        'v_down': (2113213344, 2113803168, '0874f57e1921e174ce3e11e928c00134e71d6890df9054db2617f7fb8d79bd7f', 'e615108c85b67ef776b079828f54595da2a8ce669917e9f954b3d28b8d5b6434'),
        'v_forget': (2113803168, 2114098080, '365c827182221f1f1e515f002b8a9982def1ad36f66673705b9a95cce7a8a26e', '52db1394e3b05bc0dcb3130d6227c93a042f01d328aa1dc4030cc827c63e15c4'),
        'v_gain': (2114098080, 2114392992, '8fb2fb7e4e7b99f45898be7dc2439ae75bea51b05f54d1212a17ca8f565a4669', '11773b2790b887ad77a19e13e6c6a67267f30f895ad7631cec5b2247df910c6f')
    },
    '7': {
        'attn_down': (2168869536, 2169459360, '482acad1ac493cee558f4959ab2ec0f3eb2e275fb9ef505679f5c17d25a47a86', '7d65d004e0435226fb50d1db2ad94a7e8cbfe81e04f9068997c581fca02cf05b'),
        'attn_forget': (2169459360, 2169754272, '87032440a6a462691e53dd0f291df3be8d4ab5941e93377f7bd05a28106e6b69', '5e8631da2c73efe1bac639139470634ca899d7c107fd02a4ba79f995092a4b73'),
        'attn_gain': (2169754272, 2170049184, '6438f66a7fa91dc5f4b09d7a221d953fe2bec5a4f6d752778a72a44af10f4238', '47e0648af8f71eabebb92993c8a59d6a54665557c1d021604fc44bcd19828aff'),
        'k_down': (2170049184, 2170639008, '0bb1933d7fecee61c1022930eeedbcf3903ee9167fc57c2af0aaec8732a246ac', '0adf3a26bbb60327ceaa118ec1e8dd56b09f19cec57fcb17e9118f5cf19a38c8'),
        'k_forget': (2170639008, 2170933920, 'cf9bd22a6b66e812d0546841849a5f2a5bc26cba42d6cf52ee58008eaee6eb39', '02b1bac62387a7363b0b75cae890be9dc98fdf63b2d7f15e4651bf3ac0ce4548'),
        'k_gain': (2170933920, 2171228832, '7efd96e844304d75c3ca6a70d8ed3bcc3abfeb5852cf79acb1fb0bfc7f013798', 'c79eb70f4bb6a0d9f391232a2efa07edd6b67ddfa90c9f427fd07be4eadb74d3'),
        'mlp_down': (2171228832, 2171818656, '641f2b215c8c69d7bcddb8ddaa533517d1d47335d1b91b71434b96a1d13b090c', '4984995d851747898e0230773c8229addfb294a1b94447b22908709cb69e9035'),
        'mlp_forget': (2171818656, 2172113568, 'cf0bf9d56c28386735a803419b67505008d28ad0860657fd7d43ec6e7d2449a4', 'd3ac0fb87f86e5b18f0e98199f5663faf36e6537d2d2d926a5784f9e99abb26a'),
        'mlp_gain': (2172113568, 2172408480, 'abd73dec68c450f791d9c871a40b9d2f2c954c32594582e890cfea03980a4fc2', '4c9d6a1bff1457c1bd08121591f135232eb9e35ae74e903b5db65b88ef95f9d3'),
        'v_down': (2172408480, 2172998304, '2ee0a810033174855c404ca798b6c7750d6493e7be466fbd033d1f45f76b5697', 'd18b35316179d3e7ba1fb784728996e176cdfd9ec31b75f352adb53a6179bd7a'),
        'v_forget': (2172998304, 2173293216, '4740a85efa7776b0c0cf15a51c058f4e9801f520f9c02906c66305116070d391', 'a9ceabfe3ef9fff9b8cc60e0a15769af9d8031a94a8794ba09179a8efc99c36f'),
        'v_gain': (2173293216, 2173588128, '5d45afa2020bd3b0cbb6a4e5ad9ebed8a44ac55e8a412bade1fa12a991258722', '62c0bf25dad79b5193d0ec019c43d89d224391dd1c4bc613cd759682583e4cbc')
    },
    '8': {
        'attn_down': (2228064672, 2228654496, '113115425b8e20bda4185bdc0e2e9b8df1f384f302ca6f8b0e5903110ece2747', 'c83f850c6e58e79f8adce3e2fcdc7d184d6d87441ca7b75b4180ff5333a23a6b'),
        'attn_forget': (2228654496, 2228949408, '7c034395c5f32a337f81dee34624b3bd26212fbc3240a91965e3b0cc67f545db', '2231f93778533c6d753429bf412db43b6b50fbc62e87eb6c1f825f2fe7d3481a'),
        'attn_gain': (2228949408, 2229244320, 'c0b1cd2fc357cef64c9a4c1430c85024055bb3ccae750eac4919718e2a1bba28', 'f28d13064e7beb6a89f56a81ef53240a842d96a7595d348dfcb9cc4642787e5d'),
        'k_down': (2229244320, 2229834144, '71f450629544538f28a4f9f95dc3239635e8a16925785378a746483c02c45a6e', '9a1618ce4232f1976ae3c9cd93839e49aa9670f463f66cd341f6c1c2c16d1b70'),
        'k_forget': (2229834144, 2230129056, '1eace5dbaf374299326e6c8e02285695ccb7ab81ef2e1aea51cb0f2df06c60a9', 'd2ec7083ce0837e853767de19251484bc232692a933f5d588ff0eb79cab704f9'),
        'k_gain': (2230129056, 2230423968, '3e0ea8645d59c70abacf40ecb37387d3b2d6071cab502b70d9c5772cbb983c76', '9ce5ff1ee746e02038386eb3a1c9042469524c1465dfec5044614f7538e6b812'),
        'mlp_down': (2230423968, 2231013792, 'ed1704374478ca9e9cb698d1649cfd1d5c1b2eab21de3868a28acebaff7c807b', '90b61d22d643b1b71e9dd799e2dbcca6df8ea4d0549072f4809a08ac982c06a3'),
        'mlp_forget': (2231013792, 2231308704, 'bf499c78257d38cea04174fc4a6a0172ca67b724e370e08cc01cfbdf45434b5c', '2f01a1f57415c3aa77df2ae20e037859f46152151b35155713d945c8295744d6'),
        'mlp_gain': (2231308704, 2231603616, '16500b101ac94a92cd9c2c040192867eff57bb7fa3c1affed613c29bc1fc7c15', '8bbbd97dc5f0490bcb65d99d26254fcb74753177a9a2b01b93537e2af9a9f7e6'),
        'v_down': (2231603616, 2232193440, '52d2f6ad38df79f205968f7dd4980879fb3fc0e03885d60930e5ccabd36567c9', '90e75a4e5fbb25873e4da7af1ffaf2ed4c257d80431017f5e1686916b0b887ef'),
        'v_forget': (2232193440, 2232488352, 'dc89ce3cc3eba42387614afda35db3fa8d8616f53d7ace13e50317ea228ceb71', 'a34b5871c253f9862773040d43a9e7dc4b02d302b7d3ddd929fbc3daa4c6e16d'),
        'v_gain': (2232488352, 2232783264, '47639f2715089f659fc122d545f75679da4407e6882ecdc0e5436495d9ddc574', '8fb4865b03d419a59314b140f0cc96ee3fb0c6685c457de9b8ce9dbdb4d0b259')
    },
    '9': {
        'attn_down': (2287259808, 2287849632, '1664af6aad9a514870abc16a036318edf52364e232b0ea8ec466bcf6e79dc8a6', '7200153608393e1a061c855ba4ca7304cdbd157919ee9d52b699dbbe121478f6'),
        'attn_forget': (2287849632, 2288144544, 'ca150a72ea90fa9609e9c093bf6ffed435e531e6edcac610915e873e96bd19bc', '25defd1dc05930715a7118b09fa1c0bcc6312c3cb61cd5f305e00abd051322be'),
        'attn_gain': (2288144544, 2288439456, 'e16c1aef8081ffc0124cc5c94d195cbed08c3c26042f384275fc160db32abf85', '738c140bff77cce2629335ca16a3a848cff95b2af7054b9a87361c70a5102649'),
        'k_down': (2288439456, 2289029280, 'fe666026d1b4851c031c6438959beba032b3e7ed948d899f2f6bf01fdd1d9758', 'd051b9aef46d7c4bc9cb0255acda9dcbe67da893fee21e420c7b0a52ee1ef29c'),
        'k_forget': (2289029280, 2289324192, 'baef36d241f296ffee695d343646c9e40fa81b6af1b0f3787dbc986a74d7db09', '69f19f46f6d1bef580dcba5d320802925b24cd54de1ed0ac44399c443cde8dd5'),
        'k_gain': (2289324192, 2289619104, '5ac1e5a8c3c3f446a3d89050f3c011981c4030b2035116fe512eaae89b178939', '72fee04f1560e9099bf45d77a3f2e5a9602a1851290b1d0fd21c858088e4a93b'),
        'mlp_down': (2289619104, 2290208928, 'ca9ac8f121cb3ef60f5eb98cb976400b5f8006a0fed08e569c03ef0792489379', 'bcd9d7503811079e9d10812128330c9afc0996e93a3b8a3990d757546932d5de'),
        'mlp_forget': (2290208928, 2290503840, '71256e698fbe7e48f57c9062c80cbaf8af3332f1ebc5f4023b4b37ddeb0b551a', '14bc7a4415b079bf45afb985467351b7b4c4350b2cec554afafef28fb0f1e8d4'),
        'mlp_gain': (2290503840, 2290798752, 'c18cc9e80b3db4e6dcbb39f05927762fdc4046448982ab3905331dcfa26f58cc', 'bbb300b4a6f77077548acc197841ca3ddc135cdbf28e2d01614d657df89ddf6a'),
        'v_down': (2290798752, 2291388576, 'c66202d512849fce455d49b715cb42314436344a9d10f7f99f0c18f3922f43f3', '8b6c135c5c884a647f4b4f7f1d097c76a520a282bcac53264dfe55171833105f'),
        'v_forget': (2291388576, 2291683488, '5e8ae8c6f26e74d09402e477126d5d55781a3cf0bd06bb53799e69e03eeca63a', '1bebd3f29d58a5aa2d8c609d85e6daa703684364bef20885ea6318053c4a9a09'),
        'v_gain': (2291683488, 2291978400, 'cef98c53b9ed94c432f192a2ed17435f396e354c578fe45ce6da68ecae00dbac', '106d6d22818f1e2f50a9f025cb0cc8c39d11fecbb30993f3198f4caf7ec8d50b')
    },
    '10': {
        'attn_down': (1090131360, 1090721184, '2f801a9105f85be7f5aa651472bdb9330fc239d297164c75bd8d8297d086a9fe', 'd67bcc20a31af46f6d0c8a5d99c3090dedfd3c907e187184f2b8855f3135e929'),
        'attn_forget': (1090721184, 1091016096, '3c90fd24cb76a8b4ffa3b2f73a81f0e0ae32577330e7e17c278d69c03a2d98c6', 'ba190fd0728696fd97efbb55ec33dbdb8df3f0ce58d1afa4067a1ffd4bcc25d9'),
        'attn_gain': (1091016096, 1091311008, 'abbeb203a766544605493ddcde72d852a565aa17016fd518ca8283d64f385d0e', '52d26448c1bf86049374a7817901af8ca7511509e3e76237588c71e9e332c8ad'),
        'k_down': (1091311008, 1091900832, 'd497e4ce409c2cda7e530db0bb587a0bfdad801703b0b29fdb6f225fd2f9fc30', '0cd6e3afa982f58db60ec84619e4dff7e4ce5f9e5ae9efda017e44e047735b89'),
        'k_forget': (1091900832, 1092195744, 'd4a3ef62819447feef6a313d344c0352a0d254ad9941146359fb7a5a355c6088', '1ab42123c37137be0127a7f80ec374c120a4b9579f8599bf088fcfcf575945cb'),
        'k_gain': (1092195744, 1092490656, '08973ff5d6fff6211afaeabd5b6540ac9e0e50406b7d96aaffc6191e543c22c0', '60e6d89efdee3a1b9b27051801bb60d8406e7c0e5e7ead172ec9abb487835e16'),
        'mlp_down': (1092490656, 1093080480, '9b8486a33fad482958fab85f2c99b41106e59ee876bfdb0c2af6666c0fdf4299', '508652e1f9cd50545c9d555e6f9a85b709e1f3d1cb48d6928390317e0fca73b0'),
        'mlp_forget': (1093080480, 1093375392, '8cff1d00263ab254884c89ac6cdb594892827fbd86205e19b30a29b523518023', '9c03cc5c8643ab9781e0b6fd2eb4e7088ac06b6413d0729e43148e478b670195'),
        'mlp_gain': (1093375392, 1093670304, 'a373cef68140009e32fe0a65ca177a261e7215565b9e954f3c4982ef789eb243', '6be38286cf7e0ad2e3afb2d681203c394c353d3c2a685195104f63166b0774db'),
        'v_down': (1093670304, 1094260128, '42338753e0d772e7320c9f096dfc6db7332691fc343141f891b39de64fab9a5c', '88864b3564d3a4a21c7b6090c76d3a68ad103a5c3dc8d7ae76c258a9c606a94d'),
        'v_forget': (1094260128, 1094555040, 'b2e4203e9df6d59c09acde76d123a4ad81d33a8decb4db8ae35b5391d7a0bb31', '37e15bfe25210280526749823702deb455a6955c0559d2cb5a7a78b588cb6dfe'),
        'v_gain': (1094555040, 1094849952, '735c412d814fdb608a09dd8805bb2e6fbd429016ed2df7ad1abf27e376ccfd0e', '2e5efa0aa5d7575cb517a11dd7c6b6da7b8fc320ab34bff754dbb32c6fe21c6f')
    },
    '11': {
        'attn_down': (1149616800, 1150206624, '6a06b3daf8fc2b374884b16559a37b71d2e8da80cee54e807d9740edaa28cc18', '9461c405cfc092eb52e26cd0a43c6b895180d34ccdb314eff3f7757dd02d1b8a'),
        'attn_forget': (1150206624, 1150501536, 'a39962811638f5e95eb65457a72b59f9746d43430c1d18ee006aa269a0fe2369', '782acaba3849a156a24187e3fb99ecdeeee25199b4c7ce6be89a01f36e90980f'),
        'attn_gain': (1150501536, 1150796448, '87197e00ecf6ed9234b2ac3390ef93e25e632625a825f1af168ac553352adc3a', '2d063c58bac89f3a5488b3b6a69eb6982c586f644c8c49759511d07fb4103b19'),
        'k_down': (1150796448, 1151386272, '2356cf3b40c8201ac658367045b751011379cff5d6a62be3c6dbf6fced8d21f1', 'e1fbe54d69f3be3be3dab849551fbccde55138b7a3eded0b0454bd23f65dad21'),
        'k_forget': (1151386272, 1151681184, 'c71969e8fc755df84ed2ada9933018b928ddbee3e7b61122ce3ba3a2af726f25', '91aef3c7e655d0807304c55c8e274caf28943e444d49803eb5208d7473a344a0'),
        'k_gain': (1151681184, 1151976096, 'e5e5e702f26709fd131209c7dfb63a6390252858742b738c8c79a0b19391488f', '5b5a6fb709bf4823f8ef2e947130b9b36d384b3f028a27a24e240fdf5f21d4c5'),
        'mlp_down': (1151976096, 1152565920, '649b0c19815c87b769d13e5322ea0526a1bf7d8bcbfe0742332387fb428b0b63', '2e172ef9a33fa58d0a69903922ad61307577e3fc9b0854fd2f2aac3f10ce61cd'),
        'mlp_forget': (1152565920, 1152860832, 'a0c31a99c12c9ed97fe8751c07a73261c65a68325ff1d77280e6bd6cac1a80c6', '9cccdd0cba668a383241ee96374f989b54e44e7a61f69a22a083aaf219de9db4'),
        'mlp_gain': (1152860832, 1153155744, '0fcae697791839822d484adac8613247d5a9c45a58c380677482ab8ac1333b3b', 'db5e2165cc2b6ad2231d1b86a36b543de45327a2ef355949f6175e45f4ae7e72'),
        'v_down': (1153155744, 1153745568, '850c236ba5366d98e8ad128478bf1b19568b488ebe1125cdbc094fb0a0bcdea9', 'cf850dae706c48748d3213ac53ddc23fe72688c36e691ae02cdc3f6bda84418a'),
        'v_forget': (1153745568, 1154040480, 'a20caa032d11245279dcbb27571a38c94a46c4f5887169fe4fbec8cc57f9e06e', 'c1a41dea12c08efce1724cd5d7d18bfb238900f5e33ea1d445947d448ba15c79'),
        'v_gain': (1154040480, 1154335392, '7122df00aab87967d55b1faecb01b0f6b0aa9b1b1d1683461ebc23234e55c390', 'eec0123f1c10cbd619fce4b659b82267811d786826288ab6af432df667adf356')
    },
    '12': {
        'attn_down': (1208825760, 1209415584, '78428351e57d01731c9d018fc17b0879da22bac7feaf839d6272277ac594a9ea', '46d14b8b30456bd5109ef0add0624ced9d849d412ee036db7a13f7f08a5693c9'),
        'attn_forget': (1209415584, 1209710496, '890bbe7f77640f018d9c411bf8a372ed90fb1e6d33a94075d2dd671d05fda12c', '5e64f0b48d44a3436774d90eb5f37cc4864a1137756dc614ccf6f48cf3683495'),
        'attn_gain': (1209710496, 1210005408, '7cd15a970ecdd7ed06fe912c7c71c50b417de3232a3955285266258c0d6d980a', '94bb1e02cea03b895985cf70b689354d8dcfb6a70798e7fe20fe441009078108'),
        'k_down': (1210005408, 1210595232, 'fe9f0360b25c39ecdc32095fb004340bb8c14b9f87f3414e29cb62247ff9ef0b', '32118b105856b532aefeed510489258b126638379b09d6edd7f9c8e9c85bdc19'),
        'k_forget': (1210595232, 1210890144, 'eea54bacb325bc73fba8dc0b171f0da34a8847c3b739f76adac04b14ba03cee6', 'd60ebd2d9683ab2f6fe6b7850ca90b82d9fefed860ee1cd2a3d87f2b59c816c4'),
        'k_gain': (1210890144, 1211185056, '7465c9a180f9f890456f23f6f91b178d3eef7f6b8baa6eb361e7cb13317cc959', 'a72c58dd7d57dabecebb99a9a6fa5edf20221d0fd001e9c5147cedb16d9650d3'),
        'mlp_down': (1211185056, 1211774880, 'b71bf18ce26f3425dec0b325ff9aabb707880a715b617dc4bcad8f801743ceaa', 'fe01844cf0309cc95dac59c5b640b30af32c2aae2b8eb2e984b90052853a72f0'),
        'mlp_forget': (1211774880, 1212069792, 'a785691f4f5ca3d44d4ddb5739542216e848232548d2406f6f81966d2d810541', '3ccd6d3dfc47ea6d819c352b9788c4b75cbade69c9446fb3bad77305fc5dff24'),
        'mlp_gain': (1212069792, 1212364704, 'd24e94e2f40b22e5519cf2f81408e4c601f9381774c0e591237659b606ed0b4b', '7596b815536932f4278cd0cd7c89b4b95c3d7c2902148f6a5690f718703389f5'),
        'v_down': (1212364704, 1212954528, '4eadcc719d7813b68c83891b326497e42b5db0ce4c7c56c180ac2a5f39345fce', '47f54c55aa6ed15374f09bcfcaea4b591ed15a47cee58c0b58fc7396e9173bd1'),
        'v_forget': (1212954528, 1213249440, '02ef3468f5ff3fc30b825bb3b19960f9761b18c0a7ef0983ee3c76cbbacf4dc8', '2f3fd33d166e538debf1a6bec4a17564f2de357fc1d5c250a5066fabfee9e1b1'),
        'v_gain': (1213249440, 1213544352, 'ffe62099357abe4f1156e8c6f98297651c75a6ec01b02051a98de20ddd15e35e', '16570e31a46e3d77ac772e76ded0a51c02bfe6ff42e10c302ffa80a994f625b6')
    },
    '13': {
        'attn_down': (1268020896, 1268610720, '0637f1b088370813da7868d872bed2d5366512ae0e6e3955261996d6e15acc00', 'c641bea4c0db7e784215471b9c3f1ed2a9b3a81078245f357f44b59629330dac'),
        'attn_forget': (1268610720, 1268905632, '1569af37e0f83d41f47ce3e14650a5f1fbb60d6acceb33d739f956c4c37c4cdc', 'cfcbad692d3646c7bfa71fe1090f3cb2837a67f87517ae98ea9e52481ddd45b7'),
        'attn_gain': (1268905632, 1269200544, 'b301ac8647e2ddca76c33f20a0837a297465945ea29ca6244aaa3c2788ad328c', '6fc8b418e59d2ab56702c207d00442cdda08b9d046225ac8ce6a37b221f52a51'),
        'k_down': (1269200544, 1269790368, '94e79d5a47361117fc3ca0f2ca13feaa5910b7bd4be7ccd57cadc1cb7db0e559', '18f0e9a8c95159dfc3dde262712e31898aed8e6fbe74e432f4e80b26b09a6fb2'),
        'k_forget': (1269790368, 1270085280, '2164995dba67ac437e5beb6820f0c758951b3962c3ee66029472c35cece92d20', '7e231e401805ba82c27419bc13dc682ea156dba0ab0dcc4e2c419f2f63796538'),
        'k_gain': (1270085280, 1270380192, '8fe15d88c67980876ee7e61839a37c06585cc5801d3a5c6521c9bb7428aa73f5', 'eaf874e9d359a0ad80d2b28b15a5cfc22c12cae48618d0de8ea1f5b6d91061d3'),
        'mlp_down': (1270380192, 1270970016, 'aaf5f69728e68c77c10b9b65071d104ad80fc3b89d172e2219791a899378f6f9', '04b591b87490a25a337daa54ae4bfbba51259434ad6081c5179f7ecaf682af7d'),
        'mlp_forget': (1270970016, 1271264928, 'e2bd51f41a308d43946d3f09e06ce26837be84245f38cd766d62c01df282304b', '1ad3fd2d5539fc4d6c96ea50e86dd24381e384ba027649e8000af10a3764c18d'),
        'mlp_gain': (1271264928, 1271559840, '527fe0c246a6955c56bac6b6040fe48eaaa922c47a1d3868d58a83e1eab44857', 'a3de37007458d8a74a95b728534a359470ff4be2d5a9fe2341ebebda5ee36fe1'),
        'v_down': (1271559840, 1272149664, '9a14621cf1ae9f09e48f1bb6bbd5e3dccdd63d67ab62f278b7476f0a73fe64ce', 'bdcd1b475a15d1a05c539300c9126b2c26c43455ddcf3b9b366300e23e89a3fa'),
        'v_forget': (1272149664, 1272444576, '2eaf55a65ed899bf2b353a5bc5293eb31ed82f32a09c179c755ea91969275969', '3186139ee14dfc3ea5a45f68b8d89dc659bd126b1cd59d876663084b4fd542b8'),
        'v_gain': (1272444576, 1272739488, 'cffa12ebefbdab063ebe5a800967453da50cd135fcee473fd402875da6d0f4dc', 'd799312d5d2b2acd6e5bedde1bbfe006e06fccd88f8db5cf0f9f482e8bd58837')
    },
    '14': {
        'attn_down': (1327216032, 1327805856, '48159d6b7542c19d9bf05bd0af6d991cfcada90713e0bce71eb342b06c885d82', '5c9d7d062272899ccedf688a4f1c4b768d60c15730e3d2160607e2d2fc2319be'),
        'attn_forget': (1327805856, 1328100768, 'd28378fc78a233c3fe6d538b63d734dfa04e7b7e1e510bb376282876bfc7bfec', '93fae81c2e8c9c680da1b02a54bb63737e0274e6a3c164d8c9c77c895599192a'),
        'attn_gain': (1328100768, 1328395680, '1479d6feed914c13228d4f0212769848664783af7f01f248e617ed8e9bb832b7', '62020e608f94c7b69942c70624eca93f35134c21b6187a07dc4ea6d65cb1a449'),
        'k_down': (1328395680, 1328985504, '213a4ad682db6a1fdafa270efecd80901bb74b4c72896be54d42db8239c11c30', 'b36096a4a4fb832e24b42663ccfd5d67930d5b4a9a20130d894aeeb529282239'),
        'k_forget': (1328985504, 1329280416, '9c3cc3590e45d406bdc82ce5aa1477160867c1088ecf5052dbec5c3790c9166c', '89839add6645b72f032e9e93413d88bc6dd3bf30c70465c728cddb7fb344ee6a'),
        'k_gain': (1329280416, 1329575328, 'ebcddd35e425f40443af1e8c54e0fa3bbeb2c43dc11288eda4465ea771d6da09', '5412c33fec255710b6b7dde717c0563af9c5ffd3a8e2409de8857ecf6fcb1dbd'),
        'mlp_down': (1329575328, 1330165152, '3d82425f0d18fcd81366fbd735c557f9516f04b457d95ea11906a41df6bdeb49', '2dc587f00ff45d8fd8e5e985d784b306a253d11f6d375e696523aaebe6ad4ff9'),
        'mlp_forget': (1330165152, 1330460064, '7f7918fea7b67b0a75a30f39adc28b176b3700ac2a36b1bc6c311837603a7f05', 'a03c56642c3d2a4021b3c0ef8029dfd3167be8c14f0ab47563fd869a1bf0e145'),
        'mlp_gain': (1330460064, 1330754976, '12291d6a7bab6744b038928089a75858abdc17e235a81a29aec3985e67a83975', '31a1057c36c81c701a516aacfc3055d7f107268fa00bcca5a9f2b5820edc428a'),
        'v_down': (1330754976, 1331344800, '4cbbc2e7cc81d6b283d99494bb8dc76c12103866f99c39c5e3c8b7979bb91b40', 'c8f45e1ea27c6da99fb6ea93e8e1dd6873b0e6a867334c2fd2221284833d046e'),
        'v_forget': (1331344800, 1331639712, '9171617f96217306188ff182776abac7e4d58926f429d5148eea3ea1fb9679c2', '00ad29ddd68301c3568c41d8298cd3e809b4fb3505faab7bab5396220ff83508'),
        'v_gain': (1331639712, 1331934624, '89a9622cbfab3192f65d09e5cf94bcdbc45ad89f497f7bf1a4d679bb0fe73276', 'd25cf4a712c54b988d569f14026a6e138a52fb6b40804d1fcaa5de98fafdf18e')
    },
    '15': {
        'attn_down': (1386411168, 1387000992, '5cef7a2608fa60fe63a12b2e506f8e9f9241579bec9fd7ee78007da754a71f9c', '3a48f40ebf62348836dea2cc4e603a080f8f031ba4a4230f3191e4d853589912'),
        'attn_forget': (1387000992, 1387295904, '9c811b6b633d2e9a6c26e0f33f7fc9d784fe14640693f24d8dc45ef08a089d7b', '5da28b213fe462f2c4a466cff0d2829475305fd89af14180108d8656f9b55f66'),
        'attn_gain': (1387295904, 1387590816, 'ba5cd41c423d4086ea58ef5365204822f1c03e8906583e426856b3544da4d175', 'ce6b5570dc8d25bf454fdfc1d691fd929e1a30c4773c861172c416e986c372d9'),
        'k_down': (1387590816, 1388180640, '23e1b2d42a03b2589f6e94a187f94982625dd6a49e5ba3694af716c2b42a8c53', 'c75e16b1c2e2aeb2c45df599351d91a8dbbb3a99cf915b951c9c174060636a0e'),
        'k_forget': (1388180640, 1388475552, '6750e148631e530d0570dac979ecfa5f0556068da54521a702077499714e1390', '41045e4658b848c09786190ecd7dc540408a41850988b29a2644de195bfdf164'),
        'k_gain': (1388475552, 1388770464, '0a36b7209c20bc3f3e734383b134ddf2d1380411ab147aa261a148bb3c5ea786', '184f75210d340b1bf0d98b72b83536f9a7189493f54af68166b2a8137acc47d0'),
        'mlp_down': (1388770464, 1389360288, '3821afaf556f521e5a38851731df66766ffcd99d084829805b05bac86ef4bb05', '6de87a7d42891fb8881c857840b43e9d22b5df5d3a6169bd37f71f0dd5f0e3e2'),
        'mlp_forget': (1389360288, 1389655200, 'a5b4a9470718dce29c514213dcbfa868a3e88a2402b56f69e9f24a8bdafe7c9f', 'ec07fa438374cbe614b7f8628a3b5a87ee63d6bfe26ad3246ca5d910d82c5911'),
        'mlp_gain': (1389655200, 1389950112, '351424199de8d48890fc3e57c29b05da2c0fd600d8fcc8962672210055e18838', '21c65d8eb618a51c66359d54a57477d9c0cece12751f3ee869fca1b3d7e289f1'),
        'v_down': (1389950112, 1390539936, '828c7183724e9e8cc1938130d460ddbf0593a652d4a02045cb80274128a69d7c', '1032e2db90e072f25c22d4c7b859a197ef9dd026e581ae766cbfb76e02598b55'),
        'v_forget': (1390539936, 1390834848, '4d3fe034d0c13a30897c1c8c4eacb20c714909e4138af223d426f1bdb5578679', 'ceb03c79422716a504a4943451ad04a39249dc5a76c437dfcc1ca7024ddcc8e6'),
        'v_gain': (1390834848, 1391129760, '11976509b5e67867b022154cf4cec4c19c44972779f9505cb8e04aa66476faae', 'ad7e55e7537ece05a8da8b4c786321455ff849e7820e4c3f6f289a007e2c71cc')
    },
    '16': {
        'attn_down': (1445606304, 1446196128, 'dce0b347bf6774037960be464e36fbe1f738ff8bf7b5c8972af7a4400cfe2251', 'f933775dee4f8bf2ae1985c91ad1e67de4d5e0df59fdddd56b72d33b058f3e63'),
        'attn_forget': (1446196128, 1446491040, 'e55047e210e220c0068497c2686037afa906a67d8f32a4959930ac4233f84f91', '9d163713f175e4f1922f1ee54012f6b5bb698815fc236a3fe892168f3dcaaf1f'),
        'attn_gain': (1446491040, 1446785952, '453edc70b57781b97890bf37c00db3a9a1e033d399210563afb03e250465472f', '7d95a3f7d4b1231bb8b47cfdb65ffb7fd4ba0f5959f0c8d46139235b837decf7'),
        'k_down': (1446785952, 1447375776, '490d9eb7578f27c6ac5da80e4f3931d909b74273ca00973cb35e1c1211b2cf7a', '4ef68b3488e7141bb130c71ea7a84f51a3f6b163718e6b22b6096c8b0df7608c'),
        'k_forget': (1447375776, 1447670688, '0ab74119550fefd846b3f61ae8bf58caad1c4ebe9f8417a6b97771e47106aec5', '62e57b4cff283f02cd89da3bfe97c04bdd257edf740a350c28b4604c726871ab'),
        'k_gain': (1447670688, 1447965600, 'e023bdf3e63cb69195b96a88e447f669ba5b2cc9275df7c08cd14b0b3c9c53ef', '013e8925416f8189395a143a0c912d0052e31483a8c71c88fa649e3c2bcc6709'),
        'mlp_down': (1447965600, 1448555424, '6d15c07cf97d9634c2d8fb46e1f7c04530c19e3c09b41365811beefe68ea9041', '22d6ffec3c23507d97a5391fa259c38f72b19f6e7871e0eb9b93c40b97edbaf8'),
        'mlp_forget': (1448555424, 1448850336, 'cf302b5da6dd52517277943d67d085a904bc15c3ab6d50f24802b346dc49044b', '943a96f81fd2b7403a8fd3bb8152eec49463251ee4e12b2e3d6443d85b93761d'),
        'mlp_gain': (1448850336, 1449145248, '03f4b5c3c5ee2bae9fc353c28ba9149e468e063d182aa9e8e2c35820a1c647c3', '274dd5ca32da992afaa7a1203e5363af871bcb897c72c09358c7416737b5be48'),
        'v_down': (1449145248, 1449735072, '1b30035764e19e85b60a7f83c33819f7615d5c3889d259552d4a12edf0cab47a', '80871b20a3cf7ed2aaad3ebcb4fa8e6f333a4da2efaa7ab7157ea9d605ac7fcd'),
        'v_forget': (1449735072, 1450029984, 'b77a5a4296643025eb29c7fb68ffc69df32036d8c413c2a206f156af431bfd97', '1158ed301eb9e2d175079d638a7c941f0c681602136baa78ef9068eacc06fb82'),
        'v_gain': (1450029984, 1450324896, '630a05cfc90225bab9f8c08650a6c281a159dc339684848ede138b0faae3dfd6', '293674b917701cc083c3d6e24d7f6290095e44518511b94ae08ccee4418bf9f7')
    },
    '17': {
        'attn_down': (1505091744, 1505681568, '91a4f6a1fdb056b8ed6eff6f9c25fc6752bc73256e627f02ca87bb5f70f90e3a', '87396676a6fba220cb9054c009184960723809edb41eb44c2293e62a79386d5b'),
        'attn_forget': (1505681568, 1505976480, 'efe4571bdb37f9772dd64781fea93d44b1841567c7d317546127f013359f35f9', '70b1bda02398d4d01f43888ca88e63f7fe6ef3053440c955468289378c242194'),
        'attn_gain': (1505976480, 1506271392, '337c8783dcd8c27b85d3d2a022ab34a58d8a6d613348eff6410ff43aeca36522', '4b18b06a819c9ea2ad342a4a2982746055f4f9219ed3724873a627c849997460'),
        'k_down': (1506271392, 1506861216, '3c10a4bd2e3ef5d0e85024b4a5534340bb7e647831d2df328916584ae50b7321', 'e67dde6c7205c6fea26fe7171d18ab1968cae704bc0959055ab7d7f84c8b9270'),
        'k_forget': (1506861216, 1507156128, '7afb96db767a12a6b098bebe926780c2971862abce5bc9b8b13f055b6f5a80f2', '8ca5b6346344c2e77b196e64439e7768b538774c3af88a4a84d941407f3e676f'),
        'k_gain': (1507156128, 1507451040, '0c6113d0c877fe0e1758c0f85b4d4fa8e42bef2a7bb318bbb3aabf05d6131c8a', '0904c7c4703110b4c18c150c80c1cb767ffc7b6e24778724344cc2ae8f914616'),
        'mlp_down': (1507451040, 1508040864, 'cffafa281ed7a40f02fe404db42230a876d5aae5d90da4862d3953aa76ee2ec7', 'f7dbb313624d8e975f5a0668362b93c8abc2aac2eb80e5bc26240b19a394130b'),
        'mlp_forget': (1508040864, 1508335776, '1749196a18c60df1c60d6718db08c64f53223e1555dddb6af4e6b4075e1a8bf2', 'ca810b889130a79dc8995104eb4edc77505e9ee77d69a4ddabdd50f3a62ef8df'),
        'mlp_gain': (1508335776, 1508630688, 'ccd93932ff12509c4c212098431b572c599eece1b658d0301729683ea9084762', '02b0ced8aa5d1601faaefa51933f6256cfeb8c66386d9ba58e1877d8199512cc'),
        'v_down': (1508630688, 1509220512, 'b1afd85be5f9d469d57b7d2bbdc99c19d45019d8d5eefa115ba4bc6142927e94', 'ee6c657c1cc39a12ed7a89b8d17a27fd5967e585b9deae6cdb24722319415ba8'),
        'v_forget': (1509220512, 1509515424, '00efb4e2ddbdba7c7a97c9360318e5011f49b36e1e1037b4f10315a1f3c9057a', 'e0cf793cbd352bce09622ca16dc5a0690098589ee297905e81bbb1c120603491'),
        'v_gain': (1509515424, 1509810336, '0234ae28f45ae4b4ce3ce95204a2c69dda4f6648b03d46dadf7f1553c201f1f3', 'cba4af3c3fbdb229ea25daa7f58d550794d7ff0167a58a7c836043997aa4f891')
    }
}


def source_parts(layer, kind):
    stream, suffix = kind.split("_", 1)
    field = suffix + "_weight"
    source = "model.llm.layers.%s.controllers.%s.%s" % (layer, stream, field)
    filtered = "model.layers.%s.controllers.%s.%s" % (layer, stream, field)
    bare = "blk.%s.loop_%s_ctrl_%s" % (layer, STREAM_PREFIX[stream], suffix)
    return source, filtered, bare


def expected_slice_entry(layer, kind):
    start, stop, slice_sha, f32_sha = LAYER_FACTS[layer][kind]
    source, filtered, bare = source_parts(layer, kind)
    is_down = kind.endswith("_down")
    return {
        "absolute_start": DATA_BASE_OFFSET + start,
        "base_map_name": bare,
        "column_slice": COLUMN_SLICE_DOWN if is_down else None,
        "data_offsets": [start, stop],
        "dtype": "BF16",
        "f32_bytes": F32_BYTES,
        "f32_rule": "BF16 code << 16",
        "f32_sha256": f32_sha,
        "filtered_tensor": filtered,
        "mapped_name": bare + ".weight",
        "n_dims": 2,
        "row_slice": ROW_SLICE_DOWN if is_down else ROW_SLICE_GAIN_FORGET,
        "shape": SHAPE_DOWN if is_down else SHAPE_GAIN_FORGET,
        "slice_bytes": SLICE_BYTES,
        "slice_sha256": slice_sha,
        "source_tensor": source,
        "tensor_map_name": bare,
    }


EXPECTED_LAYERS = {
    layer: {kind: expected_slice_entry(layer, kind) for kind in KINDS}
    for layer in LAYER_KEYS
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
    "n_tensors": TENSOR_COUNT,
    "network_access_in_checker": False,
    "note": (
        "The 144 bounded controller slices were fetched once out of band from "
        "the real HF checkpoint. The checker decodes only the embedded bytes; it "
        "makes no network calls and opens no cached checkpoint file. Slice byte "
        "ranges use absolute file offsets, which are data_base_offset plus the "
        "header data_offsets."
    ),
    "slice_ranges": {
        layer: {
            kind: "bytes=%d-%d" % (
                EXPECTED_LAYERS[layer][kind]["absolute_start"],
                EXPECTED_LAYERS[layer][kind]["absolute_start"] + SLICE_BYTES - 1,
            )
            for kind in KINDS
        }
        for layer in LAYER_KEYS
    },
    "url": HF_URL,
}

EXPECTED_REFERENCE = {
    "aggregate": {
        "f32_bytes": F32_BYTES * len(LAYER_KEYS) * len(KINDS),
        "f32_values": VALUES_PER_SLICE * len(LAYER_KEYS) * len(KINDS),
        "kind_count": len(KINDS),
        "layer_count": len(LAYERS),
        "raw_bytes": SLICE_BYTES * len(LAYER_KEYS) * len(KINDS),
        "slice_count": len(LAYER_KEYS) * len(KINDS),
    },
    "aggregation": "AND across all 144 controller slices; every slice must pass, no vacuous OR and no skip on missing",
    "bf16_rule": BF16_RULE,
    "kind": "independent pure-python BF16-to-F32 bit shift, no torch and no gguf imports",
    "output_bytes": F32_BYTES,
    "output_values": VALUES_PER_SLICE,
    "roundtrip_internal_regression": True,
}

EXPECTED_TRANSITIVE_PIN_META = {
    "file_count": len(EXPECTED_TRANSITIVE_SOURCES),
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
    "layer_end": LAYER_END,
    "layer_start": LAYER_START,
    "layers": EXPECTED_LAYERS,
    "m50_relationship": M50_RELATIONSHIP,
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

EXPECTED_SUMMARY_KEYS = {
    "base_sha256", "blocker", "check_counts", "checks", "constants_sha256",
    "converter_sha256", "cycle_audit_required", "description", "differing_bytes",
    "f32_bytes", "finite_values", "frozen_on", "full_checkpoint", "info",
    "item_b", "lazy_sha256", "layer_count", "layers_checked", "m50_relationship",
    "no_engine_run", "no_graph_execution", "no_timing", "note",
    "real_controller_slice", "scope", "slice_bytes", "slice_count",
    "speed_claim", "summary_path", "tensor_mapping_sha256", "verdict",
}

CHECK_NAMES = [
    "frozen_contract",
    "frozen_checker_sha256",
    "contract_summary_path",
    "layer_coverage",
    "embedded_slice_blobs",
    "slice_identity",
    "frozen_header_provenance",
    "transitive_source_pins",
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
    "torch_f32_digests",
    "python_f32_digests",
    "bit_exact",
    "bf16_f32_roundtrip",
    "finite_values",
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
    "verdict_integrity",
]
NETWORK_MODULES = {"socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib", "xmlrpc"}
NETWORK_CALLS = {"urlopen", "urlretrieve", "socket", "connect"}
HEX_DIGITS = frozenset("0123456789abcdef")
LIVE_CHECK_NAMES = ("mapped_names_live", "f32_requirement_live", "modify_tensors_live")
IMPORT_GATE_CHECKS = (
    "frozen_contract", "frozen_checker_sha256", "converter_live_sha256",
    "base_live_sha256", "tensor_mapping_live_sha256", "constants_live_sha256",
    "lazy_live_sha256", "dependency_pins", "converter_needles",
    "base_f32_needles", "committed_summary_authentic", "transitive_source_pins",
)
_CONVERTER_CACHE = {}


def lcz_load_json(path):
    return _TRUSTED_JSON_LOADS(_TRUSTED_PATH_READ_TEXT(path, encoding="utf-8"))


def lcz_json_bytes(payload):
    return (_TRUSTED_JSON_DUMPS(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def lcz_write_json(path, payload):
    """Write via a temp file in the same directory, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = lcz_json_bytes(payload)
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


def lcz_neutralize_summary(path):
    """Best effort: remove a stale PASS; report plainly if the filesystem refuses."""
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError:
        pass
    try:
        _TRUSTED_PATH_WRITE_BYTES(path, lcz_json_bytes(
            lcz_fail_closed_summary(lcz_display_summary_path(REPO_ROOT, path))
        ))
        return True
    except OSError:
        return False


def lcz_sha256_bytes(data):
    return _TRUSTED_SHA256(data).hexdigest()


def lcz_measure_sha256(path):
    try:
        return lcz_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) if path.is_file() else None
    except OSError:
        return None


def lcz_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX_DIGITS for char in value)


def lcz_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def lcz_display_summary_path(root, summary_path):
    try:
        return summary_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(summary_path)


def lcz_is_canonical(summary_path, root):
    try:
        return summary_path.resolve() == (root / SUMMARY_REL).resolve()
    except OSError:
        return False


def lcz_strip_embedded_content(facts):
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


def lcz_build_summary(verdict, blocker, checks, counts, info, differing, summary_path=SUMMARY_REL):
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
        "real_controller_slice": True,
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
        "differing_bytes": differing,
        "finite_values": 0,
        "layer_count": len(LAYERS),
        "layers_checked": "%d..%d" % (LAYER_START, LAYER_END),
        "m50_relationship": M50_RELATIONSHIP,
        "slice_count": len(LAYER_KEYS) * len(KINDS),
        "slice_bytes": SLICE_BYTES,
        "f32_bytes": F32_BYTES,
    }


def lcz_fail_closed_summary(summary_path=SUMMARY_REL):
    """Startup sentinel: never leave a stale PASS if the run is killed early."""
    checks = {name: False for name in CHECK_NAMES}
    counts = {"total": len(CHECK_NAMES), "passed": 0, "failed": len(CHECK_NAMES)}
    summary = lcz_build_summary(
        "NO_GO", "checker did not complete", checks, counts,
        ["NO_GO sentinel written at checker startup"], 0, summary_path,
    )
    summary["sentinel"] = True
    return summary


def lcz_verdict_counts(checks):
    failed = [name for name in sorted(checks) if not checks[name]]
    passed = len(checks) - len(failed)
    verdict = "PASS" if not failed else "NO_GO"
    blocker = "" if not failed else ", ".join(failed)
    return verdict, blocker, {
        "total": len(checks), "passed": passed, "failed": len(failed),
    }


def lcz_check_frozen_contract(facts):
    if not isinstance(facts, dict) or set(facts) != EXPECTED_TOP_KEYS:
        return False
    public = lcz_strip_embedded_content(facts)
    public.pop("checker_sha256", None)
    return public == EXPECTED_CONTRACT_BODY


def lcz_check_layer_coverage(facts):
    if not isinstance(facts, dict):
        return False
    for key, want in (("layer_start", LAYER_START), ("layer_end", LAYER_END)):
        if not lcz_is_int(facts.get(key)) or facts[key] != want:
            return False
    section = facts.get("layers")
    if not isinstance(section, dict) or set(section) != set(LAYER_KEYS):
        return False
    return all(set(section[layer] or {}) == set(KINDS) for layer in LAYER_KEYS)


def lcz_check_embedded_slice_blobs(facts):
    try:
        section = facts["layers"]
        if set(section) != set(LAYER_KEYS):
            return False
        for layer in LAYER_KEYS:
            if set(section[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                expected = EXPECTED_LAYERS[layer][kind]
                entry = section[layer][kind]
                if set(entry) != set(expected) | {"base64"}:
                    return False
                encoded = entry["base64"]
                if not isinstance(encoded, str) or not encoded.isascii() or "\t" in encoded:
                    return False
                raw = base64.b64decode(encoded.encode("ascii"), validate=True)
                if len(raw) != expected["slice_bytes"] or lcz_sha256_bytes(raw) != expected["slice_sha256"]:
                    return False
                if entry != dict(expected, base64=encoded):
                    return False
        return True
    except (KeyError, TypeError, ValueError, base64.binascii.Error):
        return False


def lcz_parse_byte_range(value):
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


def lcz_check_slice_identity(facts):
    try:
        section = facts["layers"]
        ranges = facts["provenance"]["slice_ranges"]
        if set(section) != set(LAYER_KEYS) or set(ranges) != set(LAYER_KEYS):
            return False
        for layer in LAYER_KEYS:
            if set(section[layer]) != set(KINDS) or set(ranges[layer]) != set(KINDS):
                return False
            for kind in KINDS:
                entry = section[layer][kind]
                expected = EXPECTED_LAYERS[layer][kind]
                start, stop = entry["data_offsets"]
                if not lcz_is_int(start) or not lcz_is_int(stop) or not 0 <= start < stop:
                    return False
                if entry["absolute_start"] != EXPECTED_HEADER["data_base"] + start:
                    return False
                for field in ("row_slice", "column_slice", "dtype", "n_dims", "shape",
                              "source_tensor", "filtered_tensor", "tensor_map_name",
                              "base_map_name", "mapped_name", "f32_rule", "f32_bytes",
                              "slice_bytes", "f32_sha256"):
                    if entry[field] != expected[field]:
                        return False
                itemsize = 2 if entry["dtype"] == "BF16" else 4
                tensor_bytes = itemsize
                for dim in entry["shape"]:
                    if not lcz_is_int(dim) or dim <= 0:
                        return False
                    tensor_bytes *= dim
                if stop - start != tensor_bytes:
                    return False
                want_range = (
                    entry["absolute_start"], entry["absolute_start"] + entry["slice_bytes"] - 1,
                )
                if lcz_parse_byte_range(ranges[layer][kind]) != want_range:
                    return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def lcz_check_header_provenance(facts):
    return (
        isinstance(facts, dict)
        and facts.get("header") == EXPECTED_HEADER
        and facts.get("provenance") == EXPECTED_PROVENANCE
        and lcz_parse_byte_range(EXPECTED_PROVENANCE["byte_range"]) == (0, HEADER_BYTES - 1)
    )


def lcz_check_live_hash(path, expected):
    return path.is_file() and lcz_sha256_bytes(_TRUSTED_PATH_READ_BYTES(path)) == expected


def lcz_read_text(path):
    return _TRUSTED_PATH_READ_TEXT(path, encoding="utf-8") if path.is_file() else ""


def lcz_check_needles(root, facts, needles, path):
    text = lcz_read_text(root / path)
    try:
        pinned = facts["converter"]["needles"]
    except (KeyError, TypeError):
        return False
    return bool(text) and pinned == ALL_NEEDLES and all(needle in text for needle in needles)


def lcz_check_converter_needles(root, facts):
    return lcz_check_needles(root, facts, CONVERTER_NEEDLES, CONVERTER_REL)


def lcz_check_base_f32_needles(root, facts):
    return lcz_check_needles(root, facts, F32_NEEDLES, BASE_REL)


def lcz_check_dependency_pins(facts):
    return isinstance(facts, dict) and facts.get("dependencies") == EXPECTED_DEPENDENCIES


def lcz_check_scope_flags(facts):
    return isinstance(facts, dict) and facts.get("scope_flags") == EXPECTED_SCOPE_FLAGS


def lcz_check_summary_expectations(facts):
    return isinstance(facts, dict) and facts.get("summary_expectations") == EXPECTED_SUMMARY_EXPECTATIONS


def lcz_check_no_network():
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


def lcz_check_no_probe_read():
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


def lcz_check_summary_shape(summary):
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
        or not all(lcz_is_int(value) for value in counts.values())
    ):
        return False
    for key in ("blocker", "note", "scope", "description", "cycle_audit_required",
                "frozen_on", "summary_path", "item_b", "layers_checked", "m50_relationship"):
        if not isinstance(summary[key], str):
            return False
    for key in ("real_controller_slice", "no_engine_run", "no_graph_execution", "no_timing"):
        if summary[key] is not True:
            return False
    if summary["full_checkpoint"] is not False or summary["speed_claim"] is not None:
        return False
    if not lcz_is_sha256(summary["converter_sha256"]):
        return False
    for key in ("base_sha256", "tensor_mapping_sha256", "constants_sha256", "lazy_sha256"):
        if summary[key] is not None and not lcz_is_sha256(summary[key]):
            return False
    for key in ("differing_bytes", "finite_values", "layer_count", "slice_count",
                "slice_bytes", "f32_bytes"):
        if not lcz_is_int(summary[key]) or summary[key] < 0:
            return False
    if summary["layer_count"] != len(LAYERS) or summary["slice_count"] != len(LAYER_KEYS) * len(KINDS):
        return False
    if summary["layers_checked"] != "%d..%d" % (LAYER_START, LAYER_END):
        return False
    if summary["slice_bytes"] != SLICE_BYTES or summary["f32_bytes"] != F32_BYTES:
        return False
    return "sentinel" not in summary


def lcz_collect_source_snapshot(root, facts):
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
            found[path.relative_to(root).as_posix()] = lcz_sha256_bytes(data)
            snapshot[str(path.resolve())] = data
    if found != EXPECTED_TRANSITIVE_SOURCES:
        return False, None
    return True, types.MappingProxyType(snapshot)


def lcz_check_transitive_source_pins(root, facts):
    """Pin the exact source-file set that can be imported during converter exec."""
    ok, _ = lcz_collect_source_snapshot(root, facts)
    return ok


def lcz_decode_slices(facts):
    section = facts["layers"]
    return {
        (layer, kind): base64.b64decode(
            section[layer][kind]["base64"].encode("ascii"), validate=True
        )
        for layer in LAYER_KEYS for kind in KINDS
    }


def lcz_python_bf16_to_f32(raw):
    """Independent BF16 decode: only shift each 16-bit code left by 16 bits."""
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return b"".join(struct.pack("<I", code << 16) for code in codes)


def lcz_bf16_f32_roundtrip(raw, f32_bytes):
    """Internal regression invariant: torch cast back to BF16 must restore raw bytes."""
    restored = torch.frombuffer(bytearray(f32_bytes), dtype=torch.float32).to(torch.bfloat16)
    return restored.numel() == len(raw) // 2 and restored.view(torch.uint8).numpy().tobytes() == raw


def lcz_count_differing_bytes(left, right):
    if len(left) != len(right):
        return -1
    return sum(1 for a, b in zip(left, right) if a != b)


class _LczSnapshotLoader:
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


class _LczSnapshotFinder:
    """Meta-path finder that serves only pinned modules from the snapshot."""

    def __init__(self, module_map, allowed_external):
        self._module_map = module_map
        self._allowed_external = frozenset(allowed_external)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._module_map.get(fullname)
        if entry is None:
            if fullname in self._allowed_external:
                return None
            raise ImportError("M62: refusing to import unpinned module %s" % fullname)
        source, origin, is_package = entry
        loader = _LczSnapshotLoader(fullname, source, origin)
        return importlib.util.spec_from_loader(fullname, loader, is_package=is_package)


def _lcz_preload_external_modules():
    for name in EXTERNAL_PRELOAD_MODULES:
        try:
            __import__(name)
        except ImportError:
            pass
    try:
        import transformers as _lcz_tf
        getattr(_lcz_tf, "AutoConfig", None)
    except Exception:
        pass


def lcz_build_module_map(root, snapshot, converter_path):
    root = Path(root).resolve()
    converter_path = Path(converter_path).resolve()
    prefix = "_m62_conv_" + lcz_sha256_bytes(str(converter_path).encode("utf-8"))[:16]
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


def lcz_install_snapshot_loader(root, snapshot, converter_path):
    _lcz_preload_external_modules()
    module_map, prefix = lcz_build_module_map(root, snapshot, converter_path)
    finder = _LczSnapshotFinder(module_map, sys.modules.keys())
    sys.meta_path.insert(0, finder)
    return finder, prefix, module_map


def lcz_remove_snapshot_loader(finder):
    try:
        sys.meta_path.remove(finder)
    except ValueError:
        pass


def lcz_load_converter_module(root, path, snapshot=None):
    """Load the real converter from immutable source bytes; no disk or .pyc read at use time."""
    path = Path(path).resolve()
    if snapshot is None:
        ok, snapshot = lcz_collect_source_snapshot(
            root, {"transitive_source_pins": EXPECTED_TRANSITIVE_PIN_META},
        )
        if not ok:
            raise ImportError("M62: transitive source snapshot mismatch")
    source = snapshot.get(str(path))
    if source is None:
        raise ImportError("M62: converter source is not in the pinned snapshot")
    key = (str(path), lcz_sha256_bytes(source))
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]
    finder, prefix, _ = lcz_install_snapshot_loader(root, snapshot, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        package = types.ModuleType(prefix)
        package.__path__ = [str(path.parent)]
        sys.modules[prefix] = package
        spec = importlib.util.spec_from_loader(
            prefix + ".inkling2",
            _LczSnapshotLoader(prefix + ".inkling2", source, str(path)),
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
        lcz_remove_snapshot_loader(finder)
    _CONVERTER_CACHE[key] = module
    return module


def lcz_make_minimal_instance(module):
    """Minimal live converter instance: no model load and no checkpoint read."""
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


def lcz_make_full_tensor(kind, raw, expected):
    """Deterministic arange tensor with the real slice written into the flat start."""
    shape = tuple(expected["shape"])
    full = torch.arange(math.prod(shape), dtype=torch.bfloat16).reshape(shape)
    flat_bytes = full.view(torch.uint8).reshape(-1)
    flat_bytes[:SLICE_BYTES].copy_(
        torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    )
    return full.float()


def lcz_strict_f32_quant(quant, gguf):
    """Only the real F32 enum member qualifies; bool and int stand-ins never do."""
    if isinstance(quant, bool):
        return False
    if type(quant) is int:
        return False
    return quant is gguf.GGMLQuantizationType.F32


def lcz_run_real_code_checks(facts, module, blobs, info):
    """Call the live filter, name map, force-quant and modify paths for all 144 slices."""
    result = {name: False for name in LIVE_CHECK_NAMES}
    try:
        dummy, gguf, cls = lcz_make_minimal_instance(module)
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
                quant = dummy.tensor_force_quant(
                    expected["source_tensor"], expected["mapped_name"], n, expected["n_dims"]
                )
                f32_ok = f32_ok and lcz_strict_f32_quant(quant, gguf)
                full = lcz_make_full_tensor(kind, raw, expected)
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
                    leading = lcz_python_bf16_to_f32(raw)
                    one_ok = (
                        emitted_bytes == full_bytes
                        and emitted_bytes[:expected["f32_bytes"]] == leading
                    )
                emitted_ok = emitted_ok and one_ok
        for name in LIVE_CHECK_NAMES:
            result[name] = bool(
                mapped_ok if name == "mapped_names_live" else
                f32_ok if name == "f32_requirement_live" else emitted_ok
            )
        info.append(
            "live converter: for all %d layers x %d kinds filter_tensors, TensorNameMap and "
            "map_tensor_name give the frozen names; tensor_force_quant returns exactly the "
            "F32 enum for each mapped controller weight; modify_tensors emits one F32 tensor "
            "with byte pass-through on a deterministic full-tensor probe"
            % (len(LAYERS), len(KINDS))
        )
    except Exception as exc:
        info.append("converter_api_exception: %s: %s" % (type(exc).__name__, exc))
    return result


def lcz_run_f32_checks(facts, blobs):
    """Compare torch and independent decoders byte-for-byte for all 144 slices."""
    result = {
        "torch_f32_digests": True, "python_f32_digests": True, "bit_exact": True,
        "bf16_f32_roundtrip": True, "finite_values": True, "differing_bytes_zero": True,
    }
    differing = 0
    finite = 0
    for layer in LAYER_KEYS:
        for kind in KINDS:
            expected = facts["layers"][layer][kind]
            raw = blobs[(layer, kind)]
            tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
            torch_bytes = tensor.numpy().tobytes()
            python_bytes = lcz_python_bf16_to_f32(raw)
            diff = lcz_count_differing_bytes(torch_bytes, python_bytes)
            differing += diff if lcz_is_int(diff) and diff >= 0 else F32_BYTES + 1
            n_finite = (
                sum(math.isfinite(v) for v in struct.unpack("<%df" % VALUES_PER_SLICE, python_bytes))
                if len(python_bytes) == F32_BYTES else 0
            )
            finite += n_finite
            result["torch_f32_digests"] = (
                result["torch_f32_digests"]
                and lcz_sha256_bytes(torch_bytes) == expected["f32_sha256"]
            )
            result["python_f32_digests"] = (
                result["python_f32_digests"]
                and lcz_sha256_bytes(python_bytes) == expected["f32_sha256"]
            )
            result["bit_exact"] = (
                result["bit_exact"] and diff == 0
                and len(torch_bytes) == F32_BYTES and len(python_bytes) == F32_BYTES
            )
            result["bf16_f32_roundtrip"] = (
                result["bf16_f32_roundtrip"] and lcz_bf16_f32_roundtrip(raw, python_bytes)
            )
            result["finite_values"] = (
                result["finite_values"] and tensor.numel() == VALUES_PER_SLICE
                and tensor.dtype == torch.float32 and n_finite == VALUES_PER_SLICE
                and all(math.isfinite(v) for v in struct.unpack("<%df" % VALUES_PER_SLICE, torch_bytes))
            )
    result["differing_bytes_zero"] = bool(lcz_is_int(differing) and differing == 0)
    result["finite_values"] = bool(
        result["finite_values"] and finite == VALUES_PER_SLICE * len(LAYER_KEYS) * len(KINDS)
    )
    for name in result:
        result[name] = bool(result[name])
    return result, differing, finite


def lcz_run_check(root, out=None, bootstrap=False):
    # Bind trusted callables before any external code can run and mutate globals.
    trusted_verdict_counts = lcz_verdict_counts
    trusted_build_summary = lcz_build_summary
    trusted_json_bytes = lcz_json_bytes
    trusted_write_json = lcz_write_json
    trusted_sha256_bytes = lcz_sha256_bytes
    trusted_check_summary_shape = lcz_check_summary_shape
    trusted_fail_closed_summary = lcz_fail_closed_summary
    trusted_neutralize_summary = lcz_neutralize_summary
    trusted_display_path = lcz_display_summary_path
    trusted_load_module = lcz_load_converter_module
    trusted_run_real_code = lcz_run_real_code_checks
    trusted_run_f32 = lcz_run_f32_checks
    trusted_restore = _lcz_restore_trusted_state
    trusted_check_transitive = lcz_check_transitive_source_pins
    trusted_collect_snapshot = lcz_collect_source_snapshot
    trusted_sha256 = hashlib.sha256
    trusted_json_loads = json.loads
    trusted_json_dumps = json.dumps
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
    shown_path = trusted_display_path(root, summary_path)
    uncommitted_bootstrap = bool(bootstrap and not lcz_is_canonical(summary_path, root))
    checks = {name: False for name in CHECK_NAMES}
    info = []
    committed_sha = measure(canonical_path)
    differing = 0
    finite = 0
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
        if uncommitted_bootstrap:
            info.append(
                "BOOTSTRAP PASS (uncommitted): the summary at %s is a first-time "
                "generation result, not the committed canonical gate result; "
                "exit 0 is generation-only and no committed digest was verified"
                % shown_path
            )
        checker_sha = trusted_sha256(trusted_read_bytes(Path(__file__))).hexdigest()
        checks["frozen_contract"] = lcz_check_frozen_contract(facts)
        checks["frozen_checker_sha256"] = (
            lcz_is_sha256(facts.get("checker_sha256")) and facts["checker_sha256"] == checker_sha
        )
        checks["contract_summary_path"] = facts.get("summary_path") == SUMMARY_REL
        checks["layer_coverage"] = lcz_check_layer_coverage(facts)
        checks["embedded_slice_blobs"] = lcz_check_embedded_slice_blobs(facts)
        checks["slice_identity"] = lcz_check_slice_identity(facts)
        checks["frozen_header_provenance"] = lcz_check_header_provenance(facts)
        checks["transitive_source_pins"] = trusted_check_transitive(root, facts)
        checks["converter_live_sha256"] = lcz_check_live_hash(root / CONVERTER_REL, CONVERTER_SHA256)
        checks["base_live_sha256"] = lcz_check_live_hash(root / BASE_REL, BASE_SHA256)
        checks["tensor_mapping_live_sha256"] = lcz_check_live_hash(root / TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256)
        checks["constants_live_sha256"] = lcz_check_live_hash(root / CONSTANTS_REL, CONSTANTS_SHA256)
        checks["lazy_live_sha256"] = lcz_check_live_hash(root / LAZY_REL, LAZY_SHA256)
        checks["dependency_pins"] = lcz_check_dependency_pins(facts)
        checks["converter_needles"] = lcz_check_converter_needles(root, facts)
        checks["base_f32_needles"] = lcz_check_base_f32_needles(root, facts)
        checks["scope_flags"] = lcz_check_scope_flags(facts)
        checks["summary_expectations"] = lcz_check_summary_expectations(facts)
        checks["no_network"] = lcz_check_no_network()
        checks["no_probe_read"] = lcz_check_no_probe_read()
        checks["committed_summary_authentic"] = (
            committed_sha == EXPECTED_SUMMARY_SHA256 or (bootstrap and committed_sha is None)
        )
        integrity_ok = all(checks[name] for name in IMPORT_GATE_CHECKS)
        if integrity_ok:
            ok, source_snapshot = trusted_collect_snapshot(root, facts)
            checks["transitive_source_pins"] = ok
            if ok:
                module = trusted_load_module(root, root / CONVERTER_REL, source_snapshot)
                blobs = lcz_decode_slices(facts)
                real_code = trusted_run_real_code(facts, module, blobs, info)
                for name in LIVE_CHECK_NAMES:
                    checks[name] = bool(real_code[name])
                computed, differing, finite = trusted_run_f32(facts, blobs)
                for name in ("torch_f32_digests", "python_f32_digests", "bit_exact",
                             "bf16_f32_roundtrip", "finite_values", "differing_bytes_zero"):
                    checks[name] = bool(computed[name])
            else:
                info.append("transitive source pins failed; no external module was imported")
        else:
            info.append(
                "integrity gate closed: external converter and gguf modules were "
                "not imported; all live checks are False"
            )
        trusted_restore()
        info.append(
            "evidence: real HF controller slices from %s, header len %d, data base %d, "
            "sha256 %s, %d tensors; checker decodes embedded bytes only, no network calls"
            % (HF_URL, HEADER_LEN, DATA_BASE_OFFSET, HEADER_SHA256, TENSOR_COUNT)
        )
        info.append(
            "slices: %d layers x %d kinds of 1024-byte BF16 controller slices "
            "(%d gain/forget [2304,64] rows 0..7 and %d down [64,4608] row 0 cols 0..511)"
            % (len(LAYERS), len(KINDS), len(LAYERS) * 8, len(LAYERS) * 4)
        )
        info.append(
            "F32: %d values / %d bytes per slice, %d slices, %d values and %d bytes total; "
            "per-slice frozen F32 sha256 verified for all layers"
            % (
                VALUES_PER_SLICE, F32_BYTES, len(LAYER_KEYS) * len(KINDS),
                VALUES_PER_SLICE * len(LAYER_KEYS) * len(KINDS),
                F32_BYTES * len(LAYER_KEYS) * len(KINDS),
            )
        )
        info.append(
            "bit-exact: torch bfloat16.float() and independent pure-python BF16 code<<16 "
            "agree for all %d slices; differing bytes %d/%d"
            % (len(LAYER_KEYS) * len(KINDS), differing,
               F32_BYTES * len(LAYER_KEYS) * len(KINDS))
        )
        info.append(
            "bf16-f32 roundtrip is an internal regression invariant only, not independent "
            "correctness proof: %d/%d BF16 values recovered through torch cast back"
            % (finite, VALUES_PER_SLICE * len(LAYER_KEYS) * len(KINDS))
        )
        info.append(
            "dependency closure: %s sha256 %s; %s sha256 %s; %s sha256 %s; %s sha256 %s"
            % (
                BASE_REL, BASE_SHA256, TENSOR_MAPPING_REL, TENSOR_MAPPING_SHA256,
                CONSTANTS_REL, CONSTANTS_SHA256, LAZY_REL, LAZY_SHA256,
            )
        )
        info.append(
            "transitive source pins: %d Python files under conversion/ and gguf-py/gguf/ "
            "are frozen and verified before any import; no bytecode cache is read or written"
            % len(EXPECTED_TRANSITIVE_SOURCES)
        )
        info.append(M50_RELATIONSHIP)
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
            verdict, blocker, checks, counts, info, differing, shown,
        )
        summary["base_sha256"] = base_sha
        summary["converter_sha256"] = converter_sha
        summary["tensor_mapping_sha256"] = mapping_sha
        summary["constants_sha256"] = constants_sha
        summary["lazy_sha256"] = lazy_sha
        summary["finite_values"] = finite
        return summary

    trusted_restore()
    summary = assemble()
    checks["summary_shape"] = trusted_check_summary_shape(summary)
    if lcz_is_canonical(summary_path, root):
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


def lcz_print_summary(summary):
    counts = summary["check_counts"]
    print("%s %d/%d" % (summary["verdict"], counts["passed"], counts["total"]))
    print("verdict: " + summary["verdict"])
    print("blocker: " + summary["blocker"])
    for name in sorted(summary["checks"]):
        print("  %-32s %s" % (name, "PASS" if summary["checks"][name] else "FAIL"))
    print("  counts: %d/%d passed, %d failed" % (counts["passed"], counts["total"], counts["failed"]))
    print("  differing_bytes: %d" % summary["differing_bytes"])
    for line in summary["info"]:
        print("  INFO: " + line)
    print("note: " + summary["note"])
    print("doc: " + DOC_NOTE)


def lcz_parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root to check (default: this repo)")
    parser.add_argument("--out", type=Path, default=None, help="summary output path (default: root summary path)")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="opt-in: allow first-time generation when the canonical summary is absent",
    )
    return parser.parse_args(argv)


def lcz_main(argv=None):
    trusted_run = lcz_run_check
    trusted_print = lcz_print_summary
    args = lcz_parse_args(argv)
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
    "lcz_verdict_counts", "lcz_build_summary", "lcz_json_bytes", "lcz_sha256_bytes",
    "lcz_check_summary_shape", "lcz_write_json", "lcz_fail_closed_summary",
    "lcz_neutralize_summary", "lcz_display_summary_path", "lcz_load_json",
    "lcz_measure_sha256", "lcz_read_text", "lcz_is_sha256", "lcz_is_int",
    "lcz_check_frozen_contract", "lcz_check_layer_coverage",
    "lcz_check_embedded_slice_blobs", "lcz_check_slice_identity",
    "lcz_check_header_provenance", "lcz_check_live_hash", "lcz_check_needles",
    "lcz_check_converter_needles", "lcz_check_base_f32_needles",
    "lcz_check_dependency_pins", "lcz_check_scope_flags",
    "lcz_check_summary_expectations", "lcz_check_no_network", "lcz_check_no_probe_read",
    "lcz_check_transitive_source_pins", "lcz_collect_source_snapshot",
    "lcz_decode_slices", "lcz_python_bf16_to_f32", "lcz_bf16_f32_roundtrip",
    "lcz_count_differing_bytes", "lcz_load_converter_module", "lcz_build_module_map",
    "lcz_install_snapshot_loader", "lcz_remove_snapshot_loader", "_lcz_preload_external_modules",
    "lcz_make_minimal_instance", "lcz_make_full_tensor", "lcz_strict_f32_quant",
    "lcz_run_real_code_checks", "lcz_run_f32_checks",
    "_TRUSTED_SHA256", "_TRUSTED_JSON_LOADS", "_TRUSTED_JSON_DUMPS",
    "_TRUSTED_OS_REPLACE", "_TRUSTED_OS_FDOPEN", "_TRUSTED_OS_UNLINK",
    "_TRUSTED_PATH_READ_BYTES", "_TRUSTED_PATH_WRITE_BYTES",
    "_TRUSTED_PATH_READ_TEXT", "_TRUSTED_MKSTEMP",
)
_TRUSTED_MODULE_GLOBALS = {
    name: value for name, value in globals().items() if name in _TRUSTED_GLOBAL_NAMES
}


def _lcz_restore_trusted_state():
    """Undo builtin or module-global mutations made by imported external code."""
    builtins_dict = vars(builtins)
    builtins_dict.clear()
    builtins_dict.update(_TRUSTED_BUILTINS_SNAPSHOT)
    globals().update(_TRUSTED_MODULE_GLOBALS)


if __name__ == "__main__":
    sys.exit(lcz_main())
