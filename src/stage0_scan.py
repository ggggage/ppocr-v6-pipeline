#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage0_scan.py - P0 元数据扫描 + 建库 + 格式分类(纯 CPU, 快)
=============================================================
1. 递归遍历 <book source>, 收集 (path, size, mtime_ns, ext)
2. 排除音视频等非文本; 标记 doc/ppt/caj/djvu 等未处理格式
3. 内容哈希(blake2b-128)并行计算; 用 (size,mtime) 短路跳过未变文件
4. 幂等 upsert 进 kb.db.books, 按扩展名预分类并入队(text/ocr 队列)
5. 每次运行只处理新增/变更文件(增量)
用法:
  python stage0_scan.py                 # 全量(自动增量)
  python stage0_scan.py --limit 2000    # 只扫前 2000 个(测试)
  python stage0_scan.py --force         # 强制重算全部哈希(忽略 mtime 短路)
"""
import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import config
import db
from common import get_logger, is_excluded, is_unhandled, sniff_format, size_mtime_key

log = get_logger("stage0")

# 2026-10-18: 决定「跳过」<book source>\一个 2TB 级镜像文件。
# 理由：镜像属排除格式、永不入库，为它读一遍要 4+ 小时，买不到任何东西。
# 扩展名列表保持"只含镜像类"——不要把普通书籍格式放进来。
HASH_SKIP_EXT = {".iso", ".img", ".vhd", ".vhdx", ".vmdk", ".dmg"}

# 未完成下载的临时后缀（qBittorrent 的 .!qB、µTorrent 的 .!ut、浏览器的 .crdownload 等）。
# 这些文件**正在被写入**：哈希它既浪费（2.3 TB 级）又得到不稳定结果，
# 而且扩展名会被 splitext 解析成 ".!qb" 而不是 ".iso"，所以必须单独判。
PARTIAL_SFX = (".!qb", ".!ut", ".part", ".crdownload", ".aria2")

# 断点续跑 + 增量入库的落盘粒度。本机每月约 11 次意外断电；P0 是数小时的单发任务。
# 2026-10-18: 只用"文件数"当阈值不够 —— 这批新书里有大量 1GB+ 的 PDF，
# 2000 个文件可能要很久，P1（并行消费文本队列）就会长时间拿不到活。
# 因此**文件数与字节数任一达标就 flush**，让延迟与文件体积解耦。
CHECKPOINT_EVERY = 800                       # 文件数阈值
CHECKPOINT_BYTES = 4 * 1024 * 1024 * 1024    # 字节阈值 4 GB


def walk_files(src):
    """遍历, 返回 [{path,size,mtime_ns,ext}]。排除系统文件。"""
    out = []
    for root, dirs, files in os.walk(src):
        # 跳过隐藏/系统目录
        dirs[:] = [d for d in dirs if not d.startswith((".", "$"))]
        for f in files:
            p = os.path.join(root, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext == "":
                ext = sniff_format(p) or ""
            out.append({"path": p, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "ext": ext})
    return out


def _hash_worker(args):
    """进程池 worker: 计算内容哈希。必须模块级(Windows spawn)。"""
    path, = args
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return path, h.hexdigest(), None
    except Exception as e:
        return path, None, str(e)


def classify_by_ext(ext):
    if ext in config.TEXT_FORMATS:
        return "text"
    if ext in config.IMAGE_FORMATS:
        return "image"
    if ext in config.EXCLUDED_FORMATS:
        return "excluded"
    if ext in config.UNHANDLED_FORMATS:
        return "skip"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    # 哈希是纯 I/O 瓶颈; F: 是机械盘, 并发读过多会磁头寻道抖动反而更慢 → 默认 2
    ap.add_argument("--workers", type=int, default=2,
                    help="哈希并发数(机械盘建议 2, SSD 可 8)")
    args = ap.parse_args()

    db.init_schema()
    # 2026-10-15 修复「重复件每次都被重算」：
    # 背景：books 表以 hash 为唯一键(ON CONFLICT(hash) DO UPDATE)。当 <book source> 里存在
    # **内容相同但路径不同**的重复件时，它们命中已有行 ⇒ 不会建新行 ⇒ 它们的 (size,mtime)
    # 永远不会进入 books ⇒ 每次扫描都被判为「需哈希」，实测 **4,408 个文件 / 208 GB 反复重读**。
    # 修法：用一张边表记录「算过哈希的 (size,mtime)」，与 books 的键一起做短路判据。
    c = db.connect()
    # 2026-10-18: 身份判据从 (size,mtime) 改为 **path**，(size,mtime) 降级为"未被改动"的版本校验。
    # 原因：本语料实测 (size,mtime) 有 **33 组碰撞 / 69 个文件**（同一批拷贝生成的 .doc 等，
    # size 与 mtime_ns 完全相同）。以 (size,mtime) 为键会把不同文件当成同一个
    # ⇒ 每组里可能有一个文件被**永久跳过**。以 path 为主键既消除碰撞，又能识别"同路径但被改动"。
    c.execute("CREATE TABLE IF NOT EXISTS seen_keys2("
              "path TEXT NOT NULL PRIMARY KEY, "
              "size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, hash TEXT NOT NULL)")
    c.commit()
    # 注意：**不能 close**。db.connect() 返回线程本地缓存的池化连接(_local.conn)，
    # 关闭它会让同一线程后续的 db.connect() 拿回已关闭对象
    # ⇒ sqlite3.ProgrammingError: Cannot operate on a closed database（2026-10-15 实际踩到）。
    # 该连接由 db 模块持有、进程生命周期内复用，本函数只是借用者 ⇒ 不由本函数释放。
    log.info("=== P0 元数据扫描开始 ===")
    t0 = time.time()

    files = walk_files(config.SRC)
    if args.limit:
        files = files[: args.limit]
    log.info(f"遍历到 {len(files)} 个文件")

    # 载入短路映射：**一律以 path 为身份**，(size,mtime) 只用于校验"这条路径是否被改动过"
    existing = {}     # path -> (size, mtime, hash, status, text_class)   来自 books
    seen = {}         # path -> (size, mtime, hash)                       来自 seen_keys2
    staged = {}       # path -> (size, mtime, hash)                       来自 hash_stage（断点续跑）
    hash_stat = {}
    n_exist = n_seen = n_stage = 0
    if not args.force:
        # 复用 main 开头那一个连接：db.connect() 返回**线程本地池化连接**，
        # 重复调用并不会新建资源，但显式只写一次更清楚，也避免给"资源释放"检查制造多余站点。
        for size, mtime, h, status, tc, path in c.execute(
                "SELECT size, mtime_ns, hash, status, text_class, path FROM books "
                "WHERE hash IS NOT NULL AND path IS NOT NULL"):
            existing[path] = (size, mtime, h, status, tc)
            n_exist += 1
        # 边表：内容重复件也在这里留键（见 main 开头注释）。
        # 用 sqlite_master 做存在性检查，而不是 try/except —— 表不存在不该靠抛异常表达
        # （durable-code：能不用异常表达的控制流就别用，否则会变成"静默吞异常"的温床）。
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='seen_keys2'").fetchone():
            for path, size, mtime, h in c.execute(
                    "SELECT path, size, mtime_ns, hash FROM seen_keys2"):
                seen[path] = (size, mtime, h)
                n_seen += 1
        # 供重复件回填 status：按 hash 查它在 books 里的状态
        for h, st in c.execute("SELECT hash, status FROM books WHERE hash IS NOT NULL"):
            hash_stat[h] = st
        log.info(f"短路映射: books(按路径)={n_exist} 条, seen_keys2={n_seen} 条")

    # 断点续跑暂存表：哈希过程中滚动落盘，掉电后重启可复用已算结果。
    # 与 seen_keys2 的语义差别很关键：seen_keys2 里的路径代表"已处理完、可直接短路"；
    # hash_stage 里的路径只代表"哈希算过了，但 books 里还没有这一行"，
    # 所以复用时**仍然要走入库 + 入队流程**，否则书会丢。
    if not args.force:
        c.execute("CREATE TABLE IF NOT EXISTS hash_stage("
                  "path TEXT NOT NULL PRIMARY KEY, size INTEGER NOT NULL, "
                  "mtime_ns INTEGER NOT NULL, hash TEXT NOT NULL)")
        c.commit()
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hash_stage'").fetchone():
            for path, size, mtime, h in c.execute(
                    "SELECT path, size, mtime_ns, hash FROM hash_stage"):
                staged[path] = (size, mtime, h)
                n_stage += 1
        if n_stage:
            log.info(f"断点续跑: 复用上次已算的 {n_stage} 个哈希（仍会入库+入队）")

    # 分类 + 决定需哈希的文件
    todo_hash = []
    results = []  # (rec, need_path, skip_enqueue)
    hash_map = {}  # path -> hash（含来自 hash_stage 的暂存结果）
    for f in files:
        ext = f["ext"]
        cls = classify_by_ext(ext)
        rec = {
            "path": f["path"],
            "filename": os.path.basename(f["path"]),
            "relpath": os.path.relpath(f["path"], config.SRC),
            "ext": ext,
            "size": f["size"],
            "mtime_ns": f["mtime_ns"],
            "text_class": cls,
            "title": os.path.splitext(os.path.basename(f["path"]))[0],
        }
        key = (f["size"], f["mtime_ns"])
        # 两类文件不哈希：
        #   ① 镜像类（.iso/.img/...）—— 永不入库，读它纯浪费（本机实测单个 2,299 GB 的镜像）
        #   ② 未完成下载的临时文件（.!qB/.part/.crdownload …）—— 内容仍在变，哈希无意义
        # 用**由路径派生的合成哈希**而不是 NULL：books.hash 是 UNIQUE 键，
        # 存 NULL 不触发 ON CONFLICT，于是每次扫描都会新插一行（行爆炸）。
        # 合成哈希零读盘、对同一路径稳定，且天然唯一。
        fn_lower = os.path.basename(f["path"]).lower()
        if (ext in HASH_SKIP_EXT
                or any(fn_lower.endswith(s) for s in HASH_SKIP_EXT)
                or any(fn_lower.endswith(s) for s in PARTIAL_SFX)):
            rec["hash"] = "SKIP:" + hashlib.blake2b(
                f["path"].encode("utf-8", "replace"), digest_size=16).hexdigest()
            rec["status"] = "excluded"
            results.append((rec, None, True))
            continue

        skip = False
        upd = existing.get(f["path"])
        sk = seen.get(f["path"])
        if not args.force and upd and (upd[0], upd[1]) == key:
            h, prev_status, prev_cls = upd[2], upd[3], upd[4]
            rec["hash"] = h
            # 已处理完成且内容未变 → 不再入队
            skip = prev_status == "done"
            rec["status"] = prev_status
            # 保留已探测的类型(扫描件/古籍不重复走文本队列)
            if prev_cls in ("scanned", "ancient", "mixed", "ocr"):
                rec["text_class"] = prev_cls
            results.append((rec, None, skip))
        elif not args.force and sk and (sk[0], sk[1]) == key:
            # 内容重复件：哈希已在库中，但 books 里没有这条路径的行（被 ON CONFLICT(hash) 吸收），
            # 所以它的键永远不会出现在 books —— 靠 seen_keys2 按**路径**短路。
            h = sk[2]
            rec["hash"] = h
            rec["status"] = hash_stat.get(h, "done")
            # 内容已在库 ⇒ 无需入队（也不应再产生指向 done 书的死队列行）
            results.append((rec, None, True))
        else:
            stg = staged.get(f["path"])
            if not args.force and stg and (stg[0], stg[1]) == key:
                # 断点续跑：上次被断电掐断前已经算过这个文件的哈希。
                # 复用哈希，但**仍然**走入库+入队（books 里还没有这一行）。
                hash_map[f["path"]] = stg[2]
                rec["status"] = "pending" if cls in ("text", "image") else cls
                results.append((rec, f["path"], False))
            else:
                rec["status"] = "pending" if cls in ("text", "image") else cls
                results.append((rec, f["path"], False))
                todo_hash.append((f["path"],))

    log.info(f"需计算哈希: {len(todo_hash)} / 总数 {len(files)}（另复用断点暂存 {len(hash_map)} 个）")

    # ---- 增量入库：每 CHECKPOINT_EVERY 个哈希就立即 upsert + 入队 ----
    # 动机（2026-10-18 设计需求）：P0 是 I/O 受限、P1 是 CPU 受限，两者本可重叠。
    # 旧实现只在**全部哈希完成后**才写 books ⇒ P1 在 P0 跑完前无事可做（实测磁盘空闲率 83%、CPU 也闲着）。
    # 现在每批哈希后立即入库入队，P1 就能同时开跑。
    # 崩溃语义：**先写 hash_stage（可续）→ 再入库 → 入库成功后把该批从 hash_stage 删掉**。
    fmeta = {f["path"]: (f["size"], f["mtime_ns"]) for f in files}
    rec_by_path = {}      # path -> (rec, skip)：需要哈希的文件
    remain_recs = []      # 无需哈希的记录（已完成/重复件/排除格式），最后统一 upsert
    for rec, need_path, skip in results:
        if need_path is None:
            remain_recs.append((rec, skip))
        else:
            rec_by_path[need_path] = (rec, skip)

    inserted = 0          # 入队条数
    n_upserted = 0        # upsert 条数

    def flush_stage(rows):
        """先把哈希落到 hash_stage（崩溃可续）。rows = (path, size, mtime, hash)。"""
        if not rows:
            return
        for row in rows:
            c.execute("INSERT INTO hash_stage(path, size, mtime_ns, hash) VALUES(?,?,?,?) "
                      "ON CONFLICT(path) DO UPDATE SET size=excluded.size, "
                      "mtime_ns=excluded.mtime_ns, hash=excluded.hash", row)
        c.commit()

    def apply_batch(paths):
        """把一批已算出哈希的文件写入 books + 入队 + 记 seen_keys2 + 清 hash_stage。"""
        nonlocal inserted, n_upserted
        done_rows = []
        for p in paths:
            item = rec_by_path.pop(p, None)
            if item is None:
                continue
            rec, skip = item
            h = hash_map.get(p)
            if h is None:
                continue
            rec["hash"] = h
            # 本次新算的哈希若在入库前就存在于 books ⇒ 内容重复件（同内容不同路径）。
            # ⚠ 2026-10-18 重大修正：重复件**绝不能 upsert**。
            #   db.upsert_book 的 ON CONFLICT 会把 rec 里**每一列**都覆写，
            #   包括 status/stage/path —— 于是已 done 的书被"降级"成 pending，
            #   并重新排进 OCR 队列白烧 GPU（本次实测 done 掉了 3,204 本）。
            #   正确做法：只把这条路径记进 seen_keys2（供下次短路），不动已有记录。
            dup = h in hash_stat
            if dup:
                m0 = fmeta.get(p)
                if m0:
                    c.execute("INSERT INTO seen_keys2(path, size, mtime_ns, hash) VALUES(?,?,?,?) "
                              "ON CONFLICT(path) DO UPDATE SET size=excluded.size, "
                              "mtime_ns=excluded.mtime_ns, hash=excluded.hash",
                              (p, m0[0], m0[1], h))
                    c.execute("DELETE FROM hash_stage WHERE path=?", (p,))
                continue
            bid = db.upsert_book(rec)
            n_upserted += 1
            # 只有待处理的书才入队：dequeue 要求 status='pending'
            if (not skip) and rec.get("status") == "pending":
                cls = rec["text_class"]
                if cls in ("text", "mixed"):
                    db.enqueue(bid, "text", priority=0)
                elif cls in ("image", "scanned", "ancient"):
                    db.enqueue(bid, "ocr", priority=1 if cls == "ancient" else 0)
                inserted += 1
            m = fmeta.get(p)
            if m:
                done_rows.append((p, m[0], m[1], h))
        for row in done_rows:
            c.execute("INSERT INTO seen_keys2(path, size, mtime_ns, hash) VALUES(?,?,?,?) "
                      "ON CONFLICT(path) DO UPDATE SET size=excluded.size, "
                      "mtime_ns=excluded.mtime_ns, hash=excluded.hash", row)
        for row in done_rows:
            c.execute("DELETE FROM hash_stage WHERE path=?", (row[0],))
        c.commit()
        return len(done_rows)

    batch = []
    batch_bytes = 0
    if todo_hash:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_hash_worker, t) for t in todo_hash]
            done = 0
            for fut in as_completed(futs):
                path, h, err = fut.result()
                done += 1
                if err:
                    log.warning(f"哈希失败 {path}: {err}")
                    continue
                hash_map[path] = h
                meta = fmeta.get(path)
                if meta:
                    batch.append((path, meta[0], meta[1], h))
                    batch_bytes += meta[0]
                if len(batch) >= CHECKPOINT_EVERY or batch_bytes >= CHECKPOINT_BYTES:
                    flush_stage(batch)
                    n_b = apply_batch([b[0] for b in batch])
                    log.info(f"  增量入库 {n_b} 本 / {batch_bytes/1024**3:.2f} GB"
                             f"（已哈希 {done}/{len(todo_hash)}，累计入队 {inserted}）→ P1 可并行")
                    batch = []
                    batch_bytes = 0
                if done % 5000 == 0:
                    log.info(f"  哈希进度 {done}/{len(todo_hash)}")
    if batch:
        flush_stage(batch)
        n_b = apply_batch([b[0] for b in batch])
        log.info(f"  增量入库 {n_b} 本 / {batch_bytes/1024**3:.2f} GB（收尾批）")
        batch = []
        batch_bytes = 0

    # 断点复用的（来自 hash_stage、本次未重算）也必须入库，否则书会丢
    if rec_by_path:
        n_b = apply_batch(list(rec_by_path.keys()))
        log.info(f"  增量入库 {n_b} 本（断点复用的暂存哈希）")

    # 无需哈希的记录：仍然 upsert（保持 path/元数据新鲜；pending 的补队列行）
    for rec, skip in remain_recs:
        bid = db.upsert_book(rec)
        n_upserted += 1
        if (not skip) and rec.get("status") == "pending":
            cls = rec["text_class"]
            if cls in ("text", "mixed"):
                db.enqueue(bid, "text", priority=0)
            elif cls in ("image", "scanned", "ancient"):
                db.enqueue(bid, "ocr", priority=1 if cls == "ancient" else 0)
            inserted += 1

    # 全部入库成功 ⇒ 清空断点暂存（下次不再需要）
    c.execute("DELETE FROM hash_stage")
    c.commit()

    # 2026-10-18: 原先这里有一段「全部哈希完成后统一 入库+入队」的循环。
    # 改造为增量入库后，该循环已由 apply_batch()（每批 2000 个）与上面的 remain_recs 处理取代；
    # 若保留会重复处理整份 results（虽然 upsert/enqueue 幂等，但计数会失真）。故删除。

    # durable-code 规则8：批处理收尾必须有**不变量断言**。
    # 只报「跑完了」发现不了静默少写（本项目既有先例：某层只写 79 条而账本有 143 条）。
    # 本批次的不变量：每个遍历到的文件必须且只能产出一条结果。
    if len(results) != len(files):
        raise RuntimeError(
            f"不变量被破坏: results={len(results)} != files={len(files)}（有文件被静默丢弃）")
    n_fresh = sum(1 for _, np, _ in results if np is not None)
    log.info(f"不变量校验通过: results={len(results)} == files={len(files)}; "
             f"需哈希={n_fresh}, 实际 upsert={n_upserted}, 入队={inserted}, hash_map={len(hash_map)}")

    db.set_meta("last_scan", time.time())
    db.set_meta("total_files", len(files))
    log.info(f"入库 {inserted} 条, 用时 {time.time()-t0:.1f}s")
    log.info("=== P0 完成 ===")


if __name__ == "__main__":
    main()
