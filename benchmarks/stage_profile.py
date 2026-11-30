# -*- coding: utf-8 -*-
"""分阶段计时：render → det_pre → det_infer → det_post → crop → rec_pre → rec_infer → rec_decode

用法（独占 GPU）:
    python benchmarks\\stage_profile.py [页数] [书数]

注意:
  · 必须预热（前两次调用含 cudnn 算法选择与显存池增长，会慢 2 个数量级）
  · 必须独占 GPU，否则 H2D/推理时间会被别的进程污染（实测差 3 倍）
  · 预置: V6_CUDNN_SEARCH=heuristic，否则每个新批宽都会做 exhaustive 搜索（5-10 s/次）
"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'src', 'engine'))
sys.path.insert(0, os.path.join(PKG, 'src'))

MODELS = os.environ.get('KB_MODELS', os.path.join(PKG, 'models'))
os.environ.setdefault('V6_PRECISION', 'fp32')
os.environ.setdefault('V6_REC_PRECISION', 'fp16')
os.environ.setdefault('V6_REC_PAD', 'exact')
os.environ.setdefault('V6_REC_ARGMAX', '1')
os.environ.setdefault('V6_ARGMAX_MIN_BATCH', '0')
os.environ.setdefault('V6_CUDNN_SEARCH', 'heuristic')
_am = os.path.join(MODELS, 'rec_fp16_argmax_v2.onnx')
if os.path.exists(_am):
    os.environ.setdefault('V6_REC_ARGMAX_ONNX', _am)

import numpy as np  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402

N_PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 12
N_BOOKS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MAX_PX = int(os.environ.get('V6_RENDER_MAX_PX', '5000'))
SRC = os.environ.get('KB_SRC', os.path.join(PKG, 'inbox'))


def pick_books(n):
    out = []
    for root, _d, files in os.walk(SRC):
        for fn in files:
            if fn.lower().endswith('.pdf'):
                out.append(os.path.join(root, fn))
                if len(out) >= n:
                    return out
    return out


def main():
    import v6fp16_engine as eng_mod
    eng = eng_mod.V6FP16Engine()
    print('argmax session:', getattr(eng, 'sess_rec_argmax', None) is not None, flush=True)

    books = pick_books(N_BOOKS)
    if not books:
        print('inbox 里没有 PDF；把几本测试书放进去，或设 KB_SRC')
        return

    stages = {k: [] for k in ('render', 'det_pre', 'det_gpu', 'det_post', 'crop',
                              'rec_pre', 'rec_gpu', 'rec_dec', 'page_total')}
    per_page = max(1, N_PAGES // max(1, len(books)))
    for path in books:
        doc = pdfium.PdfDocument(path)
        for k in range(per_page):
            pno = int(len(doc) * (k + 1) / (per_page + 2))
            t0 = time.perf_counter()
            pg = doc[pno]
            w, h = pg.get_size()
            s = min(2.0, MAX_PX / max(w, h))
            bmp = pg.render(scale=s)
            a = bmp.to_numpy()
            img = np.ascontiguousarray(a[..., :3]) if a.ndim == 3 else np.ascontiguousarray(a)
            bmp.close(); pg.close()
            stages['render'].append(time.perf_counter() - t0)

            t = time.perf_counter(); x, shape = eng.det_preprocess(img)
            stages['det_pre'].append(time.perf_counter() - t)
            t = time.perf_counter(); prob = eng.det_infer(x)
            stages['det_gpu'].append(time.perf_counter() - t)
            t = time.perf_counter(); boxes = eng.det_postprocess(prob, shape)
            stages['det_post'].append(time.perf_counter() - t)
            t = time.perf_counter(); crops = eng.crop_boxes(img, boxes)
            stages['crop'].append(time.perf_counter() - t)
            t = time.perf_counter(); chunks = eng.rec_preprocess_chunked(crops)
            stages['rec_pre'].append(time.perf_counter() - t)
            t = time.perf_counter()
            outs = [eng.rec_infer(b, n) for b, n, _w in chunks]
            stages['rec_gpu'].append(time.perf_counter() - t)
            t = time.perf_counter()
            for (b, n, _w), o in zip(chunks, outs):
                eng.rec_decode(o, n)
            stages['rec_dec'].append(time.perf_counter() - t)
            stages['page_total'].append(sum(stages[k][-1] for k in
                                            ('render', 'det_pre', 'det_gpu', 'det_post',
                                             'crop', 'rec_pre', 'rec_gpu', 'rec_dec')))
        doc.close()

    print('\n%-12s %9s %9s %9s %7s' % ('stage', 'mean_ms', 'median', 'max', 'share'))
    tot = statistics.mean(stages['page_total']) if stages['page_total'] else 1
    for k in ('render', 'det_pre', 'det_gpu', 'det_post', 'crop', 'rec_pre', 'rec_gpu', 'rec_dec'):
        xs = stages[k]
        if not xs:
            continue
        print('%-12s %9.1f %9.1f %9.1f %6.1f%%'
              % (k, statistics.mean(xs) * 1000, statistics.median(xs) * 1000,
                 max(xs) * 1000, 100 * statistics.mean(xs) / tot))
    print('%-12s %9.1f %9.1f %9.1f' % ('TOTAL', statistics.mean(stages['page_total']) * 1000,
                                       statistics.median(stages['page_total']) * 1000,
                                       max(stages['page_total']) * 1000))
    print('\n串行墙钟 %.2f 页/s（单线程；流水线实测约为 1.4-1.5 倍）'
          % (1000.0 / (statistics.mean(stages['page_total']) * 1000)))


if __name__ == '__main__':
    main()
