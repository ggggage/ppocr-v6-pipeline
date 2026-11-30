# -*- coding: utf-8 -*-
"""从 PP-OCRv6 rec 的 inference.yml 生成字符表 v6_vocab.txt（每行一个字符）。

用法:
    python scripts\\make_vocab.py [inference.yml] [输出路径]

默认:
    models\\PP-OCRv6_medium_rec_onnx\\inference.yml  →  models\\v6_vocab.txt
"""
import io
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MODELS = os.environ.get('KB_MODELS', os.path.join(PKG, 'models'))

yml = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    MODELS, 'PP-OCRv6_medium_rec_onnx', 'inference.yml')
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(MODELS, 'v6_vocab.txt')

with io.open(yml, encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

chars = cfg.get('PostProcess', {}).get('character_dict')
if not chars:
    raise SystemExit('inference.yml 里没有 PostProcess.character_dict：%s' % yml)

with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
    for c in chars:
        f.write((c if c != '\n' else '\\n') + '\n')
print('wrote %s (%d chars)' % (out, len(chars)))
