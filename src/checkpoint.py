#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
checkpoint.py - 页级断点台账 (page-level checkpoint ledger)
=========================================================================
目标(设计需求 2026-10-01):
  OCR 需要增加**页级断点**; 暂停 / 终止 / 重启时**丢弃删除未完成的页**。

设计(安全优先, 绝不产出半本):
  1) 每收到一页已完整解码的 OCR 结果, 立即把该页**逐页**追加到台账
     `<KB_DST>\\_work\\ckpt\\<hash>.jsonl` 并 flush(+fsync)。
     进程被 kill -9 也不会丢已确认页 —— 台账文件本身就是"已确认页"的凭证。
  2) **完成态只在整本收齐后产生**: 仅当一本书的 expected==received 且通过质量门,
     才写 `ocr/<ab>/<hash>.txt` 并落库 mark_status(done) + done_task。
     半本的状态**永远不落库**, 因此不存在"半本被当成完成"的可能。
  3) 暂停 / 终止 / 重启: 未完成书的台账(以及可能存在的半成品 .txt)是**残留**,
     由 `recover_stale()` 在管线启动时(以及 stop-all 时)一律删除;
     对应书按"未完成"重新入队, 从第 1 页重新跑(半本页被丢弃, 不污染产物)。
  4) 台账元信息里的 `bid` 用于把残留书**精确**重新入队 —— 只重排受影响的那些书,
     不动队列里的其他任务; 台账里记录的页数用于汇报"丢弃了多少页"。

台账格式(JSON Lines, 一行一页):
  {"t":"meta","v":1,"hash":...,"bid":...,"npages":...,"started":<epoch>,"pid":...}
  {"t":"p","i":<0基页号>,"c":<conf>,"x":<该页文本>}
  末行: {"t":"done", ...} 仅作标记(正常情况下整本完成后台账被删除, 不会留下)

环境变量:
  KB_CKPT=0        关闭页级断点(退化为旧行为, 仅用于 A/B 对比)
  KB_CKPT_FSYNC=1  每页额外 fsync(最强断电安全, 但每页一次同步 IO);
                   默认 0 = 只 flush。两者对"进程被 taskkill"都同样安全
                   (flush 后的数据对其它进程可见), 差异只在"整机突然断电"时
                   可能丢失最后几页 —— 而那几页本来就会被丢弃重跑。
"""
import io
import json
import os
import time

import config


def _log():
    """延迟取 logger, 避免 import 期循环依赖。"""
    try:
        from common import log
        return log
    except Exception:
        import logging
        return logging.getLogger("kb")


def ckpt_dir():
    """台账目录。**每次现算**而不在 import 期固化 —— 这样 config.WORK_DIR 可被
    测试/替代跑法覆盖(并且避免模块级常量与实际配置脱节)。"""
    return os.path.join(config.WORK_DIR, "ckpt")


def ledger_path(digest):
    return os.path.join(ckpt_dir(), "%s.jsonl" % digest)


# ---- 允许关闭/调优 ----
ENABLED = os.environ.get("KB_CKPT", "1") not in ("0", "false", "False")
# 默认 0(只 flush): 与 fsync 相比对 taskkill/断电进程同样安全, 且不给每页加一次同步 IO。
# 需要"整机断电也不丢最后几页"时置 KB_CKPT_FSYNC=1。
FSYNC = os.environ.get("KB_CKPT_FSYNC", "0") not in ("0", "false", "False")

VERSION = 1

# 残留台账在多久未被触碰后视为"陈旧可回收"(秒)。
# 运行中的管线每页都会刷新 mtime, 因此正常作业不会超过此阈值。
STALE_AFTER_S = 180


class Ckpt(object):
    """单本书的页级台账写入器。

    全部方法都不抛异常: 断点失败绝不能拖垮 OCR 主流程(仅告警降级)。
    """

    def __init__(self, digest, bid=None, npages=None, enabled=None):
        self.digest = digest
        self.bid = bid
        self.npages = npages
        self.path = ledger_path(digest)
        self.enabled = ENABLED if enabled is None else bool(enabled)
        self._fh = None
        self.pages_written = 0
        self.started = time.time()
        self.run_id = None

    # ---------------- 内部 ----------------
    def _write(self, obj):
        if not self.enabled:
            return False
        try:
            if self._fh is None:
                os.makedirs(ckpt_dir(), exist_ok=True)
                self._fh = io.open(self.path, "a", encoding="utf-8", errors="replace")
            self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self._fh.flush()
            if FSYNC:
                os.fsync(self._fh.fileno())
            return True
        except Exception as e:
            _log().warning("[ckpt] 写台账失败 hash=%s: %r" % (self.digest, e))
            return False

    # ---------------- 对外 ----------------
    def open(self, bid=None, npages=None):
        """写 meta 行(开账)。"""
        if bid is not None:
            self.bid = bid
        if npages is not None:
            self.npages = npages
        self.run_id = "%d-%d" % (os.getpid(), int(self.started))
        ok = self._write({"t": "meta", "v": VERSION, "hash": self.digest,
                          "bid": self.bid, "npages": self.npages,
                          "started": round(self.started, 3),
                          "run": self.run_id, "pid": os.getpid()})
        return ok

    def page(self, idx, text, conf):
        """逐页落盘: 一页一提交(durable)。"""
        if idx is None or idx < 0:
            return False
        ok = self._write({"t": "p", "i": int(idx),
                          "c": round(float(conf or 0.0), 4),
                          "x": text if isinstance(text, str) else ""})
        if ok:
            self.pages_written += 1
        return ok

    def close(self, aborted=None):
        """关闭句柄。aborted 给定时记一行原因(便于事后审计)。"""
        if aborted is not None:
            self._write({"t": "abort", "why": str(aborted)[:400],
                         "pages": self.pages_written,
                         "ts": round(time.time(), 3)})
        try:
            if self._fh is not None:
                self._fh.close()
        except Exception:
            pass
        finally:
            self._fh = None

    def finish_ok(self):
        """整本成功 → 台账是已完成页的**副本**, 删除(已确认页已在 .txt + DB 中)。"""
        self.close()
        return discard(self.digest)


def discard(digest, retries=3):
    """删除某本书的台账文件。返回 True 表示磁盘上已无残留。"""
    p = ledger_path(digest)
    for k in range(max(1, retries)):
        try:
            if not os.path.exists(p):
                return True
            os.remove(p)
            return True
        except Exception as e:
            if k == retries - 1:
                _log().warning("[ckpt] 删除残留台账失败 %s: %r" % (p, e))
            else:
                time.sleep(0.2)
    try:
        return not os.path.exists(p)
    except Exception:
        return False


def _listdir_retry(path, tries=3):
    """列目录并容忍瞬时错误。

    生产实测(2026-10-01): 管线正在高频追加台账时, Windows 上 os.listdir 偶发
    OSError [WinError 87] "参数错误"。这是**瞬时**的(重试即好), 但会让
    ckpt-control status / 启动恢复整个失败 —— 因此必须重试并按空处理。
    """
    last = None
    for k in range(max(1, tries)):
        try:
            return os.listdir(path)
        except FileNotFoundError:
            return []
        except OSError as e:
            last = e
            time.sleep(0.15 * (k + 1))
        except Exception as e:
            last = e
            break
    _log().warning("[ckpt] 列目录失败(已容忍) %s: %r" % (path, last))
    return []


# ==================================================================
#  残留扫描与恢复
# ==================================================================
def scan_stale(stale_after_s=STALE_AFTER_S):
    """扫描台账目录, 返回残留台账列表(排除正被运行中进程写着的)。

    返回 [{hash,bid,npages,started,run,pages,mtime,path,active}]
      active=True  → 有存活进程正在写它(仅按 pid 存活判断, 尽力而为)
    """
    out = []
    d = ckpt_dir()
    try:
        if not os.path.isdir(d):
            return out
    except OSError:
        return out
    now = time.time()
    for name in sorted(_listdir_retry(d)):
        if not name.endswith(".jsonl"):
            continue
        p = os.path.join(d, name)
        rec = {"path": p, "hash": name[:-6], "bid": None, "npages": None,
               "started": None, "run": None, "pages": 0, "mtime": None,
               "active": False, "bad": False}
        try:
            rec["mtime"] = os.path.getmtime(p)
        except Exception:
            rec["mtime"] = now
        try:
            with io.open(p, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except Exception:
                        continue
                    t = o.get("t")
                    if t == "meta":
                        rec["bid"] = o.get("bid")
                        rec["npages"] = o.get("npages")
                        rec["started"] = o.get("started")
                        rec["run"] = o.get("run")
                        rec["pid"] = o.get("pid")
                    elif t == "p":
                        rec["pages"] += 1
        except Exception as e:
            rec["bad"] = True
            _log().warning("[ckpt] 读残留台账失败 %s: %r" % (p, e))

        # 判定"是否仍有活进程在写"
        age = now - (rec["mtime"] or now)
        pid = rec.get("pid")
        if pid and age < stale_after_s:
            try:
                os.kill(int(pid), 0)      # Windows 上不做真正信号, 仅探测存在性
                rec["active"] = True
            except Exception:
                pass
        out.append(rec)
    return out


def recover_stale(db, stale_after_s=STALE_AFTER_S, also_delete_txt=True, log=None):
    """启动时清账: 删除未完成书的残留(台账 + 半成品 .txt), 把书重新入队。

    返回 dict 统计: {found, discarded_books, discarded_pages, requeued,
                     failed, skipped_active, deleted_txt, activated}
    """
    log = log or _log()
    st = {"found": 0, "discarded_books": 0, "discarded_pages": 0,
          "requeued": 0, "failed": 0, "skipped_active": 0,
          "deleted_txt": 0, "activated": 0}
    stale = scan_stale(stale_after_s=stale_after_s)
    st["found"] = len(stale)
    if not stale:
        return st

    for rec in stale:
        if rec.get("active"):
            st["skipped_active"] += 1
            log.info("[ckpt] 残留仍在被 pid=%s 写入, 跳过: %s" % (rec.get("pid"), rec["hash"]))
            continue

        pages = int(rec.get("pages") or 0)
        bid = rec.get("bid")

        # 1) 半成品 .txt: 正常情况下不存在(完成才写), 但若之前版本/异常写入过, 一并清理。
        if also_delete_txt:
            try:
                from common import shard_path
                out = shard_path(config.OCR_DIR, rec["hash"], ".txt")
                if os.path.exists(out):
                    os.remove(out)
                    st["deleted_txt"] += 1
                    log.warning("[ckpt] 删除未完成半成品: %s" % out)
            except Exception as e:
                log.warning("[ckpt] 清理半成品失败 %s: %r" % (rec["hash"], e))

        # 2) 删除台账残留(丢弃未完成的页)
        discard(rec["hash"])
        st["discarded_books"] += 1
        st["discarded_pages"] += pages

        # 3) 未完成书重新入队(从第 1 页重跑; 半本页已丢弃, 不污染产物)
        if bid:
            try:
                rc = _reactivate(db, int(bid), rec)
                st["activated"] += rc
                if rc:
                    st["requeued"] += 1
                else:
                    st["failed"] += 1
            except Exception as e:
                st["failed"] += 1
                log.error("[ckpt] 重新入队失败 bid=%s: %r" % (bid, e))
        else:
            # 没有 meta(损坏/半行) → 无法定位书, 只能计数
            log.warning("[ckpt] 残留台账缺 meta, 无法定位书: %s (丢弃 %d 页)"
                        % (rec["hash"], pages))

    log.warning(
        "[ckpt] 断点清理: 遗留 %d 本未完成 → 丢弃 %d 页并删除残留; "
        "重新入队 %d 本, 隔离 %d 本, 跳过在写 %d 本%s"
        % (st["found"], st["discarded_pages"], st["requeued"], st["failed"],
           st["skipped_active"],
           (", 删除半成品 %d 个" % st["deleted_txt"]) if st["deleted_txt"] else ""))
    return st


def _reactivate(db, bid, rec):
    """把一本未完成的书放回 ocr 队列。返回 1=已入队, 0=未处理。

    退避重启(5s) → 让 kill_router/监督器有时间完成自己的收尾, 避免
    "刚被杀就立刻重排同一本" 的重启竞态(见 README 关键教训)。
    """
    # 恢复次数记账: 同一本书反复被中断 → 递增; 达上限则隔离, 防止无限重跑。
    key = "ckpt_recover:%d" % bid
    try:
        n = int(db.get_meta(key, 0) or 0)
    except Exception:
        n = 0
    n += 1
    try:
        db.set_meta(key, n)
    except Exception:
        pass

    # 取 hash/stage(books.id → hash)以正确 mark_status
    b = None
    try:
        c = db.connect()
        c.row_factory = None
        r = c.execute("SELECT hash, status FROM books WHERE id=?", (bid,)).fetchone()
        if r:
            b = {"hash": r[0], "status": r[1]}
    except Exception:
        b = None

    if n > getattr(config, "MAX_ATTEMPTS", 3):
        if b:
            try:
                db.mark_status(b["hash"], "failed", stage="ocr",
                               error="页级断点: 连续 %d 次被中断(已隔离, 需人工复查)" % n)
            except Exception:
                pass
        return 0

    if b:
        try:
            db.mark_status(b["hash"], "pending", stage="ocr",
                           error="%s(已丢弃未完成页)" % _interrupt_reason(rec))
        except Exception:
            pass

    try:
        db.enqueue(bid, "ocr")
        db.requeue_with_backoff(_qid_of(db, bid), delay_s=5)
        return 1
    except Exception:
        try:
            db.enqueue(bid, "ocr")
            return 1
        except Exception:
            return 0


def _qid_of(db, bid):
    c = db.connect()
    r = c.execute("SELECT id FROM queue WHERE book_id=?", (bid,)).fetchone()
    return r[0] if r else -1


def _interrupt_reason(rec):
    age = None
    try:
        if rec.get("started"):
            age = max(0, int(time.time() - float(rec["started"])))
    except Exception:
        pass
    pages = int(rec.get("pages") or 0)
    if age is None:
        return "上次运行未完成(已丢弃 %d 页)" % pages
    return "上次运行中断(已丢弃 %d 页 / 累计 %ds)" % (pages, age)
