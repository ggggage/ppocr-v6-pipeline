# -*- coding: utf-8 -*-
"""发布前隐私/路径复核：逐条正则扫描包内文本文件，任何命中都要解释或修掉。

用法:
    python scripts/scrub_check.py [包根]        # 默认当前目录
退出码: 0 = 干净；1 = 有命中
"""
import io
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'

EXT = {'.py', '.ps1', '.md', '.json', '.txt', '.yml', '.yaml', '.bat', '.cmd', '.cfg', '.ini'}

# 占位符盘符：文档示例里用的 X:\ 是刻意写成"明显假的"，不算泄漏
PLACEHOLDER_DRIVES = {'X'}

BS = re.escape('\\')
PATTERNS = [
    ('盘符绝对路径', re.compile(r'\b([A-Za-z]):' + BS)),
    ('用户目录', re.compile(r'[A-Za-z]:' + BS + BS + r'?Users')),
    ('用户名', re.compile(r'\bgage\b', re.I)),
    ('局域网 IP', re.compile(r'\b192\.168\.\d+\.\d+\b')),
    ('邮箱/SSH', re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+')),
    ('原工作区路径', re.compile('har' + 'ness')),
    ('知识库路径', re.compile(r'Knowledge[' + BS + r'/]')),
    ('书库路径', re.compile(r'pt[' + BS + r'/]book')),
]

SELF = os.path.basename(__file__)


def main():
    hits = []
    for root, _d, files in os.walk(ROOT):
        for fn in files:
            if os.path.splitext(fn)[1].lower() not in EXT:
                continue
            if fn == SELF:          # 本脚本自身含示例正则，跳过
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, ROOT)
            try:
                txt = io.open(p, encoding='utf-8', errors='replace').read()
            except Exception:
                continue
            for i, line in enumerate(txt.splitlines(), 1):
                for name, rx in PATTERNS:
                    m = rx.search(line)
                    if not m:
                        continue
                    if name == '盘符绝对路径' and m.group(1).upper() in PLACEHOLDER_DRIVES:
                        continue
                    if name == '用户目录' and m.group(0)[:1].upper() in PLACEHOLDER_DRIVES:
                        continue
                    hits.append((rel, i, name, m.group(0), line.strip()[:120]))

    if not hits:
        print('CLEAN: 0 hits  (%d patterns)' % len(PATTERNS))
        return 0

    print('HITS: %d' % len(hits))
    for rel, i, name, got, line in hits:
        print('  %-45s L%-5d [%s] %r\n      %s' % (rel, i, name, got, line))
    return 1


if __name__ == '__main__':
    sys.exit(main())
