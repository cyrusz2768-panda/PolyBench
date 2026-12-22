"""SQLite request plans and per-attempt history."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    dataset_version TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_digest TEXT,
    temperature REAL NOT NULL,
    max_tokens INTEGER NOT NULL,
    timeout REAL NOT NULL,
    max_retries INTEGER NOT NULL,
    max_calls INTEGER NOT NULL,
    max_input_chars INTEGER NOT NULL,
    rpm INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    request_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs,
    question_id TEXT NOT NULL,
    question_sha256 TEXT NOT NULL,
    task TEXT NOT NULL,
    mode TEXT NOT NULL,
    input_language TEXT NOT NULL,
    target_language TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    input_text TEXT NOT NULL,
    UNIQUE(run_id, question_id, mode, input_language, target_language, round_no)
);
CREATE TABLE IF NOT EXISTS attempts (
    request_id INTEGER NOT NULL REFERENCES requests,
    attempt_no INTEGER NOT NULL,
    started_at REAL NOT NULL,
    elapsed_ms REAL,
    status TEXT NOT NULL DEFAULT 'in_flight',
    http_status INTEGER,
    actual_model TEXT,
    output_text TEXT,
    finish_reason TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    is_final INTEGER NOT NULL DEFAULT 0 CHECK(is_final IN (0, 1)),
    PRIMARY KEY(request_id, attempt_no)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_final ON attempts(request_id) WHERE is_final = 1;
CREATE TABLE IF NOT EXISTS reviews (
    review_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    request_id INTEGER NOT NULL,
    attempt_no INTEGER NOT NULL,
    scoring_version TEXT NOT NULL,
    language TEXT NOT NULL,
    format_ok INTEGER NOT NULL CHECK(format_ok IN (0, 1)),
    percent TEXT,
    reason TEXT NOT NULL,
    FOREIGN KEY(request_id, attempt_no) REFERENCES attempts(request_id, attempt_no)
);
CREATE VIEW IF NOT EXISTS trace AS
    SELECT runs.*, request_id, question_id, question_sha256, task, mode,
           input_language, target_language, round_no, input_text, attempt_no,
           started_at, elapsed_ms, status, http_status, actual_model, output_text,
           finish_reason, input_tokens, output_tokens, is_final
    FROM runs JOIN requests USING (run_id) JOIN attempts USING (request_id);
CREATE VIEW IF NOT EXISTS final_results AS SELECT * FROM trace WHERE is_final = 1;
"""


@contextmanager
def database(path, *, write=False):
    """Serialize runners without holding a write transaction during inference."""
    path = Path(path).resolve()
    if not write:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield db
        return

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A separate SQLite lock survives our commits and releases on process exit.
    with closing(sqlite3.connect(str(path) + ".lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ValueError("无法获取运行锁，请检查是否已有运行器打开该库") from exc
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            yield db


def get_run(db, run_id):
    return db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()


def create_plan(db, run_id, config, digest, samples, rounds):
    with db:
        db.execute("""
            INSERT INTO runs(run_id, dataset_version, provider, model, model_digest,
                             temperature, max_tokens, timeout, max_retries,
                             max_calls, max_input_chars, rpm)
            VALUES (:run_id, :version, :provider, :model, :digest, :temperature,
                    :max_tokens, :timeout, :max_retries, :max_calls, :max_input_chars, :rpm)
        """, dict(vars(config), run_id=run_id, version=samples[0].dataset_version, digest=digest))
        db.executemany("""
            INSERT INTO requests(run_id, question_id, question_sha256, task, mode,
                                 input_language, target_language, round_no, input_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ((run_id, s.question_id, s.question_sha256, s.task, s.mode,
               s.input_language, s.target_language, n, s.request_text)
              for n in range(1, rounds + 1) for s in samples))


def progress(db, run_id):
    row = db.execute("""
        SELECT COUNT(DISTINCT request_id) AS planned, COUNT(attempt_no) AS attempts,
               COALESCE(SUM(is_final), 0) AS finished,
               COALESCE(SUM(is_final AND status != 'ok'), 0) AS failed,
               MAX(started_at) AS last_start
        FROM requests LEFT JOIN attempts USING (request_id) WHERE run_id = ?
    """, (run_id,)).fetchone()
    if not row["planned"]:
        raise ValueError("找不到本次运行")
    return row


def status_counts(db, run_id):
    return db.execute("""
        SELECT status, COUNT(*) FROM trace WHERE run_id = ? GROUP BY status
    """, (run_id,))


def pending(db, run_id):
    return db.execute("""
        SELECT request_id, input_text, COUNT(attempt_no) AS tried
        FROM requests LEFT JOIN attempts USING (request_id)
        WHERE run_id = ? GROUP BY request_id HAVING COALESCE(MAX(is_final), 0) = 0
        ORDER BY request_id
    """, (run_id,)).fetchall()


def recover_attempt(db, request_id, number, exhausted):
    with db:
        db.execute("""
            UPDATE attempts SET status = 'interrupted', is_final = ?
            WHERE request_id = ? AND attempt_no = ? AND status = 'in_flight'
        """, (exhausted, request_id, number))


def start_attempt(db, request_id, number, started_at):
    with db:
        db.execute("""
            INSERT INTO attempts(request_id, attempt_no, started_at) VALUES (?, ?, ?)
        """, (request_id, number, started_at))


def finish_attempt(db, request_id, number, elapsed_ms, reply, final):
    with db:
        db.execute("""
            UPDATE attempts SET elapsed_ms = ?, status = ?, http_status = ?,
                   actual_model = ?, output_text = ?, input_tokens = ?, output_tokens = ?,
                   finish_reason = ?, is_final = ?
            WHERE request_id = ? AND attempt_no = ? AND status = 'in_flight'
        """, (elapsed_ms, reply.status, reply.http_status, reply.model, reply.text,
              reply.input_tokens, reply.output_tokens, reply.finish_reason, final, request_id, number))


def results(db, run_id, *, attempts=False):
    view = "trace" if attempts else "final_results"
    return db.execute(f"SELECT * FROM {view} WHERE run_id = ? ORDER BY request_id, attempt_no",
                      (run_id,))


def evaluation_rows(db, run_id):
    """Keep unanswered requests and count attempts without duplicating final rows."""
    return db.execute("""
        SELECT r.*, f.attempt_no, f.status, f.actual_model, f.output_text, f.elapsed_ms,
               f.input_tokens, f.output_tokens, f.finish_reason,
               (SELECT COUNT(*) FROM attempts a WHERE a.request_id = r.request_id) AS attempts
        FROM requests r LEFT JOIN attempts f ON f.request_id = r.request_id AND f.is_final = 1
        WHERE r.run_id = ? ORDER BY r.request_id
    """, (run_id,))


def reviews(db, run_id, version):
    # Reports must also work on read-only M3 databases.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reviews'").fetchone():
        return {}
    history = {}
    for row in db.execute("""
        SELECT v.* FROM reviews v JOIN requests USING(request_id)
        WHERE run_id = ? AND scoring_version = ? ORDER BY review_id
    """, (run_id, version)):
        history.setdefault((row["request_id"], row["attempt_no"]), []).append(dict(row))
    return history


def add_review(db, run_id, request_id, version, language, format_ok, percent, reason):
    with db:
        cursor = db.execute("""
            INSERT INTO reviews(request_id, attempt_no, scoring_version, language, format_ok,
                                percent, reason)
            SELECT request_id, attempt_no, ?, ?, ?, ?, ? FROM final_results
            WHERE run_id = ? AND request_id = ? AND mode = 'switch'
                  AND status = 'ok' AND output_text IS NOT NULL
        """, (version, language, format_ok, percent, reason, run_id, request_id))
        if cursor.rowcount != 1:
            raise ValueError("需要本次运行中已收到回答的切换实验请求编号")
