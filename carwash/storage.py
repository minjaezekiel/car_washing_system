"""Persistence.

SQLite via the standard library. The original system had three problems here:
SQLAlchemy was imported but never installed, two modules created two *different* shapes
for the same table under ``CREATE TABLE IF NOT EXISTS``, and there was no schema version
so neither could ever be changed safely (docs/DIAGNOSIS.md section 3.3).

Design choices:

* **One schema, one owner.** Only this module touches SQL.
* **Versioned migrations** via ``PRAGMA user_version``, applied in order inside a
  transaction. Upgrading an existing installation is a supported operation.
* **WAL journalling**, so the API can read while the pipeline writes.
* **Thread-local connections.** ``sqlite3`` connections are not safe to share across
  threads, and the pipeline and web server are different threads.
* **Money as INTEGER cents**, timestamps as ISO-8601 UTC text.
* **An append-only ``events`` table.** Anything that touches money is recorded with who
  did it and when. A billing dispute is only resolvable if the history exists.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from .models import Job, JobStatus, PaymentStatus
from .money import Money

log = logging.getLogger(__name__)

__all__ = ["Repository", "SCHEMA_VERSION", "StorageError"]

#: Bump this and append to ``_MIGRATIONS`` to change the schema.
SCHEMA_VERSION = 1


class StorageError(RuntimeError):
    """Raised when the database cannot be opened or migrated."""


_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE jobs (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_number      TEXT,
            plate_confidence  REAL,
            vehicle_class     TEXT    NOT NULL DEFAULT 'car',
            entry_time        TEXT    NOT NULL,
            exit_time         TEXT,
            bay_seconds       REAL    NOT NULL DEFAULT 0,
            site_seconds      REAL    NOT NULL DEFAULT 0,
            activity_score    REAL    NOT NULL DEFAULT 0,
            appearance_delta  REAL    NOT NULL DEFAULT 0,
            wash_detected     INTEGER NOT NULL DEFAULT 0,
            wash_confirmed    INTEGER,
            wash_reasons      TEXT    NOT NULL DEFAULT '[]',
            service_code      TEXT,
            -- Money is an INTEGER count of minor units. Never REAL: see carwash/money.py.
            amount_due        INTEGER NOT NULL DEFAULT 0,
            currency          TEXT    NOT NULL DEFAULT 'USD',
            status            TEXT    NOT NULL DEFAULT 'pending',
            payment_status    TEXT    NOT NULL DEFAULT 'not_applicable',
            payment_method    TEXT,
            snapshot_entry    TEXT,
            snapshot_exit     TEXT,
            camera            TEXT,
            notes             TEXT,
            created_at        TEXT    NOT NULL,
            updated_at        TEXT    NOT NULL
        );

        -- The dashboard filters by day and by status; without these every poll is a
        -- full table scan. The original code ran an unindexed aggregate per frame.
        CREATE INDEX idx_jobs_entry_time     ON jobs (entry_time);
        CREATE INDEX idx_jobs_status         ON jobs (status);
        CREATE INDEX idx_jobs_payment_status ON jobs (payment_status);
        CREATE INDEX idx_jobs_plate          ON jobs (plate_number);

        -- Append-only audit trail. Every status, price and payment change lands here.
        CREATE TABLE events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id     INTEGER REFERENCES jobs (id) ON DELETE CASCADE,
            kind       TEXT NOT NULL,
            detail     TEXT NOT NULL DEFAULT '{}',
            actor      TEXT NOT NULL DEFAULT 'system',
            created_at TEXT NOT NULL
        );
        CREATE INDEX idx_events_job     ON events (job_id);
        CREATE INDEX idx_events_created ON events (created_at);
        """,
    ),
]


# -- serialisation helpers ------------------------------------------------------
def _dt_to_text(value: datetime | None) -> str | None:
    """Store timestamps as ISO-8601 in UTC. Naive input is assumed to be UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _text_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _bool_to_int(value: bool | None) -> int | None:
    return None if value is None else int(bool(value))


def _int_to_bool(value: Any) -> bool | None:
    return None if value is None else bool(value)


class Repository:
    """All database access for the system.

    Safe to share between threads: each thread lazily gets its own connection.
    """

    def __init__(self, path: str | Path, *, timeout: float = 10.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._timeout = timeout
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self.migrate()

    # -- connection management --------------------------------------------------
    @property
    def connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=self._timeout,
                                   isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")      # readers never block writers
            conn.execute("PRAGMA synchronous=NORMAL")    # durable enough, far faster
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(f"PRAGMA busy_timeout={int(self._timeout * 1000)}")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """A serialised write transaction, rolled back on error."""
        with self._write_lock:
            conn = self.connection
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    # -- schema -----------------------------------------------------------------
    def migrate(self) -> int:
        """Apply any outstanding migrations. Idempotent; safe to call on every start."""
        conn = self.connection
        current = conn.execute("PRAGMA user_version").fetchone()[0]
        if current > SCHEMA_VERSION:
            raise StorageError(
                f"{self.path} has schema version {current}, but this build only "
                f"understands up to {SCHEMA_VERSION}. Upgrade the application."
            )
        for version, script in _MIGRATIONS:
            if version <= current:
                continue
            log.info("Applying database migration %d", version)
            # The transaction lives *inside* the script: sqlite3.executescript commits
            # any transaction that is already pending before it runs, so wrapping it in
            # an outer BEGIN/COMMIT would leave nothing to commit. PRAGMA user_version
            # writes to the database header and is itself transactional, so a failure
            # part-way through rolls back both the DDL and the version bump.
            with self._write_lock:
                conn = self.connection
                try:
                    conn.executescript(
                        "BEGIN IMMEDIATE;\n"
                        f"{script}\n"
                        f"PRAGMA user_version={version};\n"
                        "COMMIT;"
                    )
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            current = version
        return current

    @property
    def schema_version(self) -> int:
        return self.connection.execute("PRAGMA user_version").fetchone()[0]

    # -- job CRUD ---------------------------------------------------------------
    _COLUMNS = (
        "plate_number", "plate_confidence", "vehicle_class", "entry_time", "exit_time",
        "bay_seconds", "site_seconds", "activity_score", "appearance_delta",
        "wash_detected", "wash_confirmed", "wash_reasons", "service_code", "amount_due",
        "currency", "status", "payment_status", "payment_method", "snapshot_entry",
        "snapshot_exit", "camera", "notes", "created_at", "updated_at",
    )

    @staticmethod
    def _job_values(job: Job) -> list[Any]:
        return [
            job.plate_number, job.plate_confidence, job.vehicle_class,
            _dt_to_text(job.entry_time), _dt_to_text(job.exit_time),
            float(job.bay_seconds), float(job.site_seconds), float(job.activity_score),
            float(job.appearance_delta), _bool_to_int(job.wash_detected),
            _bool_to_int(job.wash_confirmed), json.dumps(list(job.wash_reasons)),
            job.service_code, int(job.amount_due), job.currency, str(job.status),
            str(job.payment_status), job.payment_method, job.snapshot_entry,
            job.snapshot_exit, job.camera, job.notes,
            _dt_to_text(job.created_at), _dt_to_text(job.updated_at),
        ]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            plate_number=row["plate_number"],
            plate_confidence=row["plate_confidence"],
            vehicle_class=row["vehicle_class"],
            entry_time=_text_to_dt(row["entry_time"]),
            exit_time=_text_to_dt(row["exit_time"]),
            bay_seconds=row["bay_seconds"],
            site_seconds=row["site_seconds"],
            activity_score=row["activity_score"],
            appearance_delta=row["appearance_delta"],
            wash_detected=bool(row["wash_detected"]),
            wash_confirmed=_int_to_bool(row["wash_confirmed"]),
            wash_reasons=tuple(json.loads(row["wash_reasons"] or "[]")),
            service_code=row["service_code"],
            amount_due=int(row["amount_due"]),
            currency=row["currency"],
            status=JobStatus(row["status"]),
            payment_status=PaymentStatus(row["payment_status"]),
            payment_method=row["payment_method"],
            snapshot_entry=row["snapshot_entry"],
            snapshot_exit=row["snapshot_exit"],
            camera=row["camera"],
            notes=row["notes"],
            created_at=_text_to_dt(row["created_at"]),
            updated_at=_text_to_dt(row["updated_at"]),
        )

    def create_job(self, job: Job, *, actor: str = "system") -> int:
        """Insert a job and return its new id, which is also written back onto ``job``."""
        placeholders = ", ".join("?" * len(self._COLUMNS))
        sql = f"INSERT INTO jobs ({', '.join(self._COLUMNS)}) VALUES ({placeholders})"
        with self._write() as conn:
            cursor = conn.execute(sql, self._job_values(job))
            job.id = int(cursor.lastrowid)
            self._insert_event(conn, job.id, "created",
                               {"vehicle_class": job.vehicle_class,
                                "camera": job.camera}, actor)
        return job.id

    def update_job(self, job: Job, *, actor: str = "system",
                   event: str | None = None,
                   detail: dict[str, Any] | None = None) -> None:
        """Write a job back. Raises if it has no id or no longer exists."""
        if job.id is None:
            raise ValueError("cannot update a job that has not been created")
        from .models import utcnow
        job.updated_at = utcnow()
        assignments = ", ".join(f"{c} = ?" for c in self._COLUMNS)
        with self._write() as conn:
            cursor = conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?",
                                  [*self._job_values(job), job.id])
            if cursor.rowcount == 0:
                raise KeyError(f"job {job.id} does not exist")
            if event:
                self._insert_event(conn, job.id, event, detail or {}, actor)

    def get_job(self, job_id: int) -> Job | None:
        row = self.connection.execute("SELECT * FROM jobs WHERE id = ?",
                                      (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        *,
        day: date | None = None,
        statuses: Sequence[JobStatus | str] | None = None,
        payment_statuses: Sequence[PaymentStatus | str] | None = None,
        plate: str | None = None,
        limit: int = 200,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[Job]:
        """Query jobs. ``day`` filters on the UTC calendar day of ``entry_time``."""
        clauses: list[str] = []
        params: list[Any] = []
        if day is not None:
            start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
            clauses.append("entry_time >= ? AND entry_time < ?")
            params += [_dt_to_text(start), _dt_to_text(start + timedelta(days=1))]
        if statuses:
            clauses.append(f"status IN ({', '.join('?' * len(statuses))})")
            params += [str(s) for s in statuses]
        if payment_statuses:
            clauses.append(
                f"payment_status IN ({', '.join('?' * len(payment_statuses))})")
            params += [str(s) for s in payment_statuses]
        if plate:
            clauses.append("plate_number LIKE ?")
            params.append(f"%{plate.upper()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "DESC" if newest_first else "ASC"
        rows = self.connection.execute(
            f"SELECT * FROM jobs {where} ORDER BY entry_time {order}, id {order} "
            f"LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def open_jobs(self) -> list[Job]:
        """Jobs still on site — used on startup to reconcile after a crash."""
        rows = self.connection.execute(
            "SELECT * FROM jobs WHERE status IN (?, ?) ORDER BY entry_time",
            (str(JobStatus.PENDING), str(JobStatus.IN_SERVICE)),
        ).fetchall()
        return [self._row_to_job(r) for r in rows]

    # -- reporting ---------------------------------------------------------------
    def daily_summary(self, day: date | None = None) -> dict[str, Any]:
        """Aggregate one calendar day (UTC).

        A single grouped query rather than the three the original ran, and the caller
        caches the result — it used to be recomputed on every rendered frame.
        """
        day = day or datetime.now(timezone.utc).date()
        start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        params = (_dt_to_text(start), _dt_to_text(start + timedelta(days=1)))
        row = self.connection.execute(
            """
            SELECT
                COUNT(*)                                                   AS total_vehicles,
                COALESCE(SUM(CASE WHEN COALESCE(wash_confirmed, wash_detected)
                                  THEN 1 ELSE 0 END), 0)                   AS washed,
                COALESCE(SUM(amount_due), 0)                               AS billed_cents,
                COALESCE(SUM(CASE WHEN payment_status = 'paid'
                                  THEN amount_due ELSE 0 END), 0)          AS collected_cents,
                COALESCE(SUM(CASE WHEN payment_status = 'unpaid'
                                  THEN amount_due ELSE 0 END), 0)          AS outstanding_cents,
                COALESCE(AVG(NULLIF(bay_seconds, 0)), 0)                   AS avg_bay_seconds,
                COALESCE(SUM(CASE WHEN status = 'awaiting_review'
                                  THEN 1 ELSE 0 END), 0)                   AS awaiting_review,
                COALESCE(SUM(CASE WHEN status IN ('pending', 'in_service')
                                  THEN 1 ELSE 0 END), 0)                   AS on_site
            FROM jobs
            WHERE entry_time >= ? AND entry_time < ?
            """,
            params,
        ).fetchone()
        return {
            "date": day.isoformat(),
            "total_vehicles": row["total_vehicles"],
            "washed": row["washed"],
            "billed_cents": int(row["billed_cents"]),
            "collected_cents": int(row["collected_cents"]),
            "outstanding_cents": int(row["outstanding_cents"]),
            "avg_bay_seconds": round(row["avg_bay_seconds"], 1),
            "awaiting_review": row["awaiting_review"],
            "on_site": row["on_site"],
        }

    def revenue_by_day(self, days: int = 14) -> list[dict[str, Any]]:
        """Billed and collected totals per day, oldest first — for the dashboard chart."""
        since = datetime.now(timezone.utc) - timedelta(days=max(1, days) - 1)
        since = since.replace(hour=0, minute=0, second=0, microsecond=0)
        rows = self.connection.execute(
            """
            SELECT substr(entry_time, 1, 10) AS day,
                   COUNT(*)                  AS vehicles,
                   COALESCE(SUM(amount_due), 0) AS billed_cents,
                   COALESCE(SUM(CASE WHEN payment_status = 'paid'
                                     THEN amount_due ELSE 0 END), 0) AS collected_cents
            FROM jobs
            WHERE entry_time >= ?
            GROUP BY day
            ORDER BY day
            """,
            (_dt_to_text(since),),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- audit trail ---------------------------------------------------------------
    @staticmethod
    def _insert_event(conn: sqlite3.Connection, job_id: int | None, kind: str,
                      detail: dict[str, Any], actor: str) -> None:
        from .models import utcnow
        conn.execute(
            "INSERT INTO events (job_id, kind, detail, actor, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (job_id, kind, json.dumps(detail, default=str), actor,
             _dt_to_text(utcnow())),
        )

    def record_event(self, job_id: int | None, kind: str,
                     detail: dict[str, Any] | None = None,
                     actor: str = "system") -> None:
        with self._write() as conn:
            self._insert_event(conn, job_id, kind, detail or {}, actor)

    def job_events(self, job_id: int) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM events WHERE job_id = ? ORDER BY id", (job_id,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"] or "{}")} for r in rows]

    # -- maintenance -----------------------------------------------------------------
    def import_legacy(self, legacy_db: str | Path, *, currency: str = "USD") -> int:
        """Import rows from an original ``car_records`` table. Returns rows imported.

        The old schema exists in two incompatible variants (DATETIME vs TEXT), so every
        field is read defensively. Old charges were time-based floats, which this system
        does not consider trustworthy, so they are imported as unreviewed history:
        amount preserved, ``wash_confirmed`` left NULL, and a note recording the origin.
        """
        legacy_path = Path(legacy_db)
        if not legacy_path.is_file():
            return 0
        source = sqlite3.connect(str(legacy_path))
        source.row_factory = sqlite3.Row
        try:
            has_table = source.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='car_records'"
            ).fetchone()
            if not has_table:
                return 0
            rows = source.execute("SELECT * FROM car_records").fetchall()
        finally:
            source.close()

        imported = 0
        for row in rows:
            keys = row.keys()

            def value(name: str, default: Any = None) -> Any:
                return row[name] if name in keys else default

            entry = _text_to_dt(str(value("entry_time"))) if value("entry_time") else None
            if entry is None:
                continue
            exit_time = _text_to_dt(str(value("exit_time"))) if value("exit_time") else None
            charge = value("charge_amount")
            job = Job(
                plate_number=value("plate_number"),
                entry_time=entry,
                exit_time=exit_time,
                site_seconds=float(value("total_time_minutes") or 0) * 60,
                snapshot_entry=value("snapshot_path"),
                amount_due=int(round(float(charge) * 100)) if charge else 0,
                currency=currency,
                status=JobStatus.COMPLETED if exit_time else JobStatus.PENDING,
                payment_status=PaymentStatus.UNPAID if charge
                else PaymentStatus.NOT_APPLICABLE,
                notes="Imported from legacy car_records; charge was time-based and "
                      "has not been reviewed.",
                created_at=entry,
                updated_at=entry,
            )
            self.create_job(job, actor="legacy-import")
            imported += 1
        log.info("Imported %d legacy records from %s", imported, legacy_path)
        return imported

    def vacuum(self) -> None:
        self.connection.execute("VACUUM")
