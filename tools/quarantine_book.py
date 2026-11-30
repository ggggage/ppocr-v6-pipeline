import sqlite3, sys, io, json, os, time
# ---- 路径解析（去隐私化后的包内布局；均可用环境变量覆盖）----
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.environ.get("KB_TOOLS_DIR", os.path.join(_PKG_ROOT, "tools"))
SRCDIR = os.environ.get("KB_SRC_DIR", os.path.join(_PKG_ROOT, "src"))
RUNTIME = os.environ.get("KB_RUNTIME_DIR", os.path.join(_PKG_ROOT, "runtime"))
PKG = _PKG_ROOT
VENV = os.environ.get("KB_VENV", os.path.join(_PKG_ROOT, ".venv"))
VENV_MINERU = os.environ.get("KB_MINERU_VENV", "")
PLATFORM_TOOLS = os.environ.get("KB_PLATFORM_TOOLS", "")
LEGACY = ""
LOGDIR = os.environ.get("KB_LOGDIR", "")
WORKDIR = os.environ.get("KB_WORKDIR", "")
KBDATA = os.environ.get("KB_DST", os.path.join(_PKG_ROOT, "data"))
BOOKSRC = os.environ.get("KB_SRC", os.path.join(_PKG_ROOT, "inbox"))
PADDLEX = os.environ.get("KB_MODELS", os.path.join(_PKG_ROOT, "models"))
USERHOME = os.environ.get("USERPROFILE", "")
FONT = os.environ.get("KB_FONT", "")
NODE_ROOT = os.environ.get("KB_NODE_ROOT", "")
LAN_IP = ""
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DB = os.environ.get("KB_DB", os.path.join(_PKG, "data", "kb.db"))
BAK = os.environ.get("KB_QUARANTINE_BAK", os.path.join(_PKG, "data", "_work", "quarantine_bak"))
bid = int(sys.argv[1])
reason = sys.argv[2] if len(sys.argv) > 2 else "auto"
os.makedirs(BAK, exist_ok=True)
c = sqlite3.connect(DB, timeout=30)
cur = c.cursor()
cur.execute("BEGIN IMMEDIATE")
rows = cur.execute("SELECT q.id, q.book_id, q.stage, q.priority, q.attempts, b.status, b.pages, b.title FROM queue q JOIN books b ON b.id=q.book_id WHERE q.book_id=? AND q.stage='ocr'", (bid,)).fetchall()
snap = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "book_id": bid, "reason": reason, "before": rows}
io.open(os.path.join(BAK, f"quarantine_{bid}_{time.strftime('%Y%m%d-%H%M%S')}.json"), "w", encoding="utf-8").write(
    json.dumps(snap, ensure_ascii=False, indent=1))
cur.execute("UPDATE queue SET priority=-5000, attempts=0 WHERE book_id=? AND stage='ocr'", (bid,))
cur.execute("UPDATE books SET status='pending' WHERE id=?", (bid,))
c.commit()
after = cur.execute("SELECT priority FROM queue WHERE book_id=? AND stage='ocr'", (bid,)).fetchone()
c.close()
print(f"quarantined book {bid} -> priority={after[0] if after else 'NO-ROW'} reason={reason}")
