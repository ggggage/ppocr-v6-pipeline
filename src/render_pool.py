# -*- coding: utf-8 -*-
"""render_pool.py v2 — 限并发的**常驻** pdfium 渲染进程池（V6_RENDER_POOL=1 时启用）。

v1 两次把 pipe1 的 RSS 顶到 28GB 被 mem reaper 杀掉（历史事故），根因两条：
  ① outq 无界 ② 整本页任务一次性全投 + 书结束后从不 unregister
     ⇒ 残留任务继续渲染、结果推进"已无人消费的 rawq"，每本永久滞留 ~750MB。

v2 的设计（针对上面两条）：
  * outq **有界**（maxsize=64）；
  * **窗口化投递**：每本书同时在途的任务 ≤ window（默认 32），router 交付一页才补投下一页；
  * 书渲染完（所有页交付完）时，由 router **直接向该书的 rawq 投 n_shards 个 ("END", None)**
    （保持下游 prep crew 的"数满 n_shards 个 END"计数屏障不变），然后**自动注销**该书；
  * 注销后若仍有迟到的结果/任务，router 直接丢弃（不会推进任何人已放弃的队列）。

任务协议：(book_tag, kind, path, scale, idx)   kind = "__probe__" | "page"
回报协议：(book_tag, "n"|"page"|"err", idx, payload)
"""
import os
import queue
import threading
import time

import numpy as np


def _mem_take(mem, budget, n, factor=1.0, wait_s=180.0):
    """按字节占额度；超出预算就自旋等待（与 stage2_pipe1._mem_acquire 同语义，
    同样乘 MEM_FACTOR —— 否则与下游 _mem_release 的口径不一致）。
    硬上限 2× 预算：超过也要继续等，避免无界放行。"""
    if mem is None or n <= 0:
        return
    n = int(n * factor)
    lock, val = mem
    t0 = time.time()
    while True:
        lock.acquire()
        try:
            cur = val.value
            if cur == 0 or cur + n <= budget:
                val.value = cur + n
                return
        finally:
            lock.release()
        if time.time() - t0 > wait_s:
            lock.acquire()
            try:
                if val.value + n <= 2 * budget:
                    val.value += n
                    return
            finally:
                lock.release()
            t0 = time.time()
        time.sleep(0.004)


def _mem_give(mem, n, factor=1.0):
    if mem is None or n <= 0:
        return
    n = int(n * factor)
    lock, val = mem
    lock.acquire()
    try:
        val.value = max(0, val.value - n)
    finally:
        lock.release()


def _worker(taskq, outq, big_lock, big_bytes, mem=None, mem_budget=0, factor=1.0):
    import pypdfium2 as pdfium
    cache = {}

    def _open(path):
        pdf = cache.get(path)
        if pdf is None:
            # 2026-11-10: 保留最近 3 个 PDF 句柄。原来只留 1 个，两本书并行渲染时
            # 每个任务都在两本之间来回换 ⇒ 每次都重新解析 PDF（20MB 级，几百 ms），
            # 实测吞吐从 ~8.1 掉到 6.8 页/s。LRU 3 个即可消除抖动。
            while len(cache) >= 3:
                k = next(iter(cache))
                try:
                    cache[k].close()
                except Exception:
                    pass
                cache.pop(k, None)
            pdf = pdfium.PdfDocument(path)
            cache[path] = pdf
        return pdf

    while True:
        task = taskq.get()
        if task is None:
            break
        book_tag, kind, path, scale, idx = task
        _held = 0          # 2026-11-10 历史事故 修复: 必须在任何可能抛异常的语句之前初始化，
                           # 否则 `page = pdf[idx]` 之类失败时 except 里引用 _held 会
                           # UnboundLocalError，worker 进程直接死掉 → 池子逐渐哑火 → 产线停滞
                           # （11:49 book 80405 缺 117 页 + page_stall 533s 就是这么来的）。
        _locked = False
        try:
            if kind == "__probe__":
                # 2026-11-10 历史事故: probe 失败必须报 fatal（而不是普通页错误），
                # 否则 router 会拿 npages=None 去比较，抛 TypeError 把 router 线程打死。
                try:
                    outq.put((book_tag, "n", int(len(_open(path))), None))
                except Exception as e:
                    outq.put((book_tag, "fatal", 0, repr(e)))
                continue
            pdf = _open(path)
            page = pdf[idx]
            # 2026-11-10: 巨型页保护。池子里没有字节级记账（per-book 的 Lock/Value 传不进来），
            # 但超大页扫描件这类单页 675MB 的页若 8 个 worker 同时渲染会瞬间吃掉 5GB+。
            # 这里对"预估 > big_bytes"的页加一把全局锁：**同一时刻只允许渲染一个巨页**。
            _est = 0
            _scale = scale
            try:
                _w, _h = page.get_size()
                _est = int(_w * scale) * int(_h * scale) * 3
                # 2026-11-10 历史事故: 与产线主路径一致——按页面像素封顶
                _maxpx = int(os.environ.get("V6_RENDER_MAX_PX", "5000"))
                if _maxpx > 0 and max(_w, _h) * scale > _maxpx:
                    _scale = _maxpx / float(max(_w, _h))
                    _est = int(_w * _scale) * int(_h * _scale) * 3
            except Exception:
                _est = 0
            _locked = False
            if big_bytes > 0 and _est > big_bytes:
                big_lock.acquire()
                _locked = True
            _held = 0
            if _est > 0 and mem is not None:
                _mem_take(mem, mem_budget, _est, factor)
                _held = _est
            try:
                bmp = page.render(scale=_scale)
                a = bmp.to_numpy()
                arr = (np.ascontiguousarray(a[..., [2, 1, 0]])
                       if (a.ndim == 3 and a.shape[2] == 4) else np.ascontiguousarray(a))
                try:
                    bmp.close()
                except Exception:
                    pass
                # 实际字节若超过预估，补占差额；额度所有权随后交给下游（_det_post 负责 release）
                _nb = int(arr.nbytes)
                if mem is not None and _nb > _held:
                    _mem_take(mem, mem_budget, _nb - _held, factor)
                    _held = _nb
            finally:
                try:
                    page.close()
                except Exception:
                    pass
                if _locked:
                    big_lock.release()
            outq.put((book_tag, "page", int(idx), arr))
            _held = 0          # 所有权已交下游
        except Exception as e:
            if mem is not None and _held > 0:
                _mem_give(mem, _held, factor)
                _held = 0
            outq.put((book_tag, "err", int(idx if idx is not None else -1), repr(e)))


class RenderPool:
    def __init__(self, ctx, size=8, window=32, log=None):
        self.ctx = ctx
        self.size = size
        self.window = max(4, int(window))
        self.log = log
        self.taskq = ctx.Queue()
        self.outq = ctx.Queue(maxsize=64)
        self.procs = []
        self.books = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        # 2026-11-10 历史事故: 池级字节预算（独立于全局 MEM_BUDGET）。
        # 口径与 stage2_pipe1 一致：都乘 MEM_FACTOR（默认 3），否则 acquire/release 不对称。
        self.factor = float(os.environ.get("V6_MEM_FACTOR", "3") or 3)
        self.mem_budget = int(os.environ.get("V6_RENDER_POOL_MEM_MB", "8000")) * 1024 * 1024
        self.mem = (ctx.Lock(), ctx.Value('q', 0, lock=False))
        self.big_bytes = int(os.environ.get("V6_RENDER_BIG_PAGE_MB", "200")) * 1024 * 1024
        self.big_lock = ctx.Lock()
        self._args = (self.taskq, self.outq, self.big_lock, self.big_bytes, self.mem,
                      self.mem_budget, self.factor)
        for _ in range(size):
            p = ctx.Process(target=_worker, args=self._args, daemon=True)
            p.start()
            self.procs.append(p)
        self.router = threading.Thread(target=self._route, name="render_router", daemon=True)
        self.router.start()
        # 2026-11-10 历史事故: worker 看门狗。历史事故 事故里 worker 静默死掉后池子哑火、
        # 无人重启 ⇒ 产线停滞。现在每 5s 检查一次，死的补上。
        self.watchdog = threading.Thread(target=self._watch, name="render_watchdog", daemon=True)
        self.watchdog.start()

    def _watch(self):
        while not self._stop.is_set():
            time.sleep(5.0)
            for i, p in enumerate(list(self.procs)):
                if p.is_alive():
                    continue
                try:
                    np_ = self.ctx.Process(target=_worker, args=self._args, daemon=True)
                    np_.start()
                    self.procs[i] = np_
                    if self.log:
                        self.log.warning("[render_pool] worker %d 已死, 已补启 (pid %s)" % (i, np_.pid))
                except Exception:
                    pass

    # ---------- 书侧接口 ----------
    def register(self, book_tag, rawq, errq, n_shards, path, scale, window=None):
        with self.lock:
            self.books[book_tag] = {
                'rawq': rawq, 'errq': errq, 'shards': n_shards,
                'path': path, 'scale': scale,
                'window': int(window) if window else self.window,
                'npages': None, 'next': 0, 'inflight': 0, 'ended': False,
            }

    def set_current(self, book_tag, window=None):
        """2026-11-10 历史事故: 把某本书标为"当前书"，放大它的投递窗口。

        根因（bufq 常年 0）：平均 426 页、PRERENDER_TAIL=400 ⇒ 下一本几乎立刻开始渲染，
        两本书**长期共享**池子的 8 个 worker，当前书只拿到约一半渲染吞吐，rawq 刚进就被
        crew 取空 ⇒ bufq=0、det 饿、GPU 只有 63%。
        对策：下一本只给很小的窗口（够它铺开切书用的头几页），当前书窗口放大，
        让 worker 优先喂当前书；书切换时再把它升为当前。
        """
        with self.lock:
            info = self.books.get(book_tag)
        if info is None:
            return
        info['window'] = int(window) if window else max(self.window, 64)
        if info.get('npages'):
            self._fill_window(book_tag, info)

    def unregister(self, book_tag):
        with self.lock:
            self.books.pop(book_tag, None)

    def start_book(self, book_tag):
        """2026-11-10 历史事故: **页数在父进程里直接探测**，不再让 worker 回传。
        历史事故 的 probe 往返在 mp 队列上出现过"任务被取走但结果不回"的哑火，
        而且 probe 失败会把 npages=None 送进 router。父进程直接开 PDF（~几十 ms）
        既简单又没有这条失败路径。
        """
        with self.lock:
            info = self.books.get(book_tag)
        if info is None:
            return
        try:
            import pypdfium2 as pdfium
            _doc = pdfium.PdfDocument(info['path'])
            try:
                npages = int(len(_doc))
            finally:
                try:
                    _doc.close()
                except Exception:
                    pass
        except Exception as e:
            try:
                info['errq'].put(("err", repr(e)))
            except Exception:
                pass
            for _ in range(info['shards']):
                try:
                    info['rawq'].put(("END", None))
                except Exception:
                    pass
            with self.lock:
                self.books.pop(book_tag, None)
            return
        with self.lock:
            info['npages'] = npages
        try:
            info['errq'].put(("n", npages))
        except Exception:
            pass
        if npages <= 0:
            self._finish_book(book_tag, info)
        else:
            self._fill_window(book_tag, info)

    # ---------- 内部 ----------
    def _submit_one(self, book_tag, info):
        self.taskq.put((book_tag, "page", info['path'], info['scale'], info['next']))
        info['next'] += 1
        info['inflight'] += 1

    def _fill_window(self, book_tag, info):
        _w = info.get('window') or self.window
        while (info['inflight'] < _w
               and info['next'] < info['npages']):
            self._submit_one(book_tag, info)

    def _finish_book(self, book_tag, info):
        """所有页已交付 → 直接向 rawq 投 n_shards 个 END，然后注销（防泄漏）。"""
        info['ended'] = True
        for _ in range(info['shards']):
            try:
                info['rawq'].put(("END", None))
            except Exception:
                pass
        with self.lock:
            self.books.pop(book_tag, None)

    def _route(self):
        while not self._stop.is_set():
            try:
                book_tag, kind, idx, payload = self.outq.get(timeout=0.5)
            except queue.Empty:
                continue
            except Exception:
                continue
            with self.lock:
                info = self.books.get(book_tag)
            if info is None:
                continue                      # 已注销 → 丢弃（v1 的泄漏点）
            if kind == "n":
                info['npages'] = idx
                try:
                    info['errq'].put(("n", idx))
                except Exception:
                    pass
                if info['npages'] == 0:
                    self._finish_book(book_tag, info)
                else:
                    self._fill_window(book_tag, info)
                continue
            # 页 / 错误
            if info.get('npages') is None:      # probe 还没回来就收到页/错 → 丢弃，绝不崩 router
                continue
            info['inflight'] = max(0, info['inflight'] - 1)
            try:
                if kind == "page":
                    info['rawq'].put((idx, payload))
                else:
                    info['rawq'].put(("ERR", idx))
            except Exception:
                pass
            if info['next'] < info['npages']:
                self._fill_window(book_tag, info)
            elif info['inflight'] == 0:
                self._finish_book(book_tag, info)

    def release(self, n):
        """下游消费完一页后归还额度（与 stage2_pipe1._mem_release 等价，同样乘 MEM_FACTOR）。"""
        _mem_give(self.mem, n, self.factor)

    def close(self):
        self._stop.set()
        for _ in self.procs:
            try:
                self.taskq.put(None)
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=2)
            except Exception:
                pass


_POOL = None


def get_pool(ctx, size=8, window=32, log=None):
    global _POOL
    if _POOL is None:
        _POOL = RenderPool(ctx, size=size, window=window, log=log)
    return _POOL
