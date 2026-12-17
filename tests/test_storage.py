"""Persistence: schema versioning, round trips, reporting and the audit trail.

The original had two modules creating two different shapes for the same table under
``CREATE TABLE IF NOT EXISTS``, with no schema version, so neither could be changed
safely (docs/DIAGNOSIS.md section 3.3).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from carwash.models import Job, JobStatus, PaymentStatus, utcnow
from carwash.storage import SCHEMA_VERSION, Repository, StorageError


@pytest.fixture
def repo(tmp_path: Path) -> Repository:
    return Repository(tmp_path / "test.db")


def make_job(**kwargs) -> Job:
    defaults = dict(vehicle_class="car", entry_time=utcnow(), currency="USD")
    return Job(**{**defaults, **kwargs})


class TestSchema:
    def test_a_fresh_database_is_at_the_current_version(self, repo):
        assert repo.schema_version == SCHEMA_VERSION

    def test_migrate_is_idempotent(self, repo):
        for _ in range(3):
            repo.migrate()
        assert repo.schema_version == SCHEMA_VERSION

    def test_reopening_does_not_re_migrate(self, tmp_path):
        path = tmp_path / "t.db"
        Repository(path).create_job(make_job())
        reopened = Repository(path)
        assert reopened.schema_version == SCHEMA_VERSION
        assert len(reopened.list_jobs()) == 1

    def test_a_future_schema_is_refused_rather_than_corrupted(self, tmp_path):
        """Opening a database written by a newer build must fail loudly."""
        path = tmp_path / "future.db"
        connection = sqlite3.connect(path)
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION + 10}")
        connection.commit()
        connection.close()
        with pytest.raises(StorageError, match="only understands up to"):
            Repository(path)

    def test_expected_indexes_exist(self, repo):
        names = {row[0] for row in repo.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert {"idx_jobs_entry_time", "idx_jobs_status",
                "idx_jobs_payment_status", "idx_jobs_plate"} <= names

    def test_money_is_stored_as_an_integer_column(self, repo):
        """Never REAL: see carwash/money.py."""
        columns = {row[1]: row[2] for row in
                   repo.connection.execute("PRAGMA table_info(jobs)").fetchall()}
        assert columns["amount_due"] == "INTEGER"

    def test_wal_is_enabled_so_reads_do_not_block_writes(self, repo):
        mode = repo.connection.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"


class TestRoundTrip:
    def test_every_field_survives(self, repo):
        entry = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        job = make_job(
            plate_number="T123ABC", plate_confidence=0.82, vehicle_class="truck",
            entry_time=entry, exit_time=entry + timedelta(minutes=25),
            bay_seconds=900.5, site_seconds=1500.0, activity_score=0.12,
            appearance_delta=0.31, wash_detected=True, wash_confirmed=True,
            wash_reasons=("in bay 900s", "activity 0.12"), service_code="full",
            amount_due=3250, currency="USD", status=JobStatus.COMPLETED,
            payment_status=PaymentStatus.PAID, payment_method="cash",
            snapshot_entry="snapshots/a.jpg", snapshot_exit="snapshots/b.jpg",
            camera="Bay cam", notes="regular customer")
        job_id = repo.create_job(job)
        loaded = repo.get_job(job_id)

        assert loaded.plate_number == "T123ABC"
        assert loaded.vehicle_class == "truck"
        assert loaded.entry_time == entry
        assert loaded.bay_seconds == 900.5
        assert loaded.wash_detected is True
        assert loaded.wash_confirmed is True
        assert loaded.wash_reasons == ("in bay 900s", "activity 0.12")
        assert loaded.amount_due == 3250
        assert loaded.status is JobStatus.COMPLETED
        assert loaded.payment_status is PaymentStatus.PAID
        assert loaded.notes == "regular customer"

    def test_timestamps_come_back_timezone_aware_in_utc(self, repo):
        job_id = repo.create_job(make_job())
        loaded = repo.get_job(job_id)
        assert loaded.entry_time.tzinfo is not None
        assert loaded.entry_time.utcoffset() == timedelta(0)

    def test_a_naive_timestamp_is_stored_as_utc(self, repo):
        naive = datetime(2026, 6, 1, 9, 0)
        job_id = repo.create_job(make_job(entry_time=naive))
        assert repo.get_job(job_id).entry_time == naive.replace(tzinfo=timezone.utc)

    def test_wash_confirmed_distinguishes_unreviewed_from_rejected(self, repo):
        """None means nobody has looked; False means a person said no."""
        unreviewed = repo.get_job(repo.create_job(make_job(wash_confirmed=None)))
        rejected = repo.get_job(repo.create_job(make_job(wash_confirmed=False)))
        assert unreviewed.wash_confirmed is None
        assert rejected.wash_confirmed is False

    def test_a_missing_job_is_none_not_an_error(self, repo):
        assert repo.get_job(9999) is None

    def test_updating_a_missing_job_raises(self, repo):
        with pytest.raises(KeyError):
            repo.update_job(make_job(id=4242))

    def test_updating_an_uncreated_job_raises(self, repo):
        with pytest.raises(ValueError, match="has not been created"):
            repo.update_job(make_job())

    def test_update_refreshes_the_timestamp(self, repo):
        job = make_job()
        repo.create_job(job)
        before = job.updated_at
        job.notes = "changed"
        repo.update_job(job)
        assert job.updated_at >= before


class TestQueries:
    @pytest.fixture
    def populated(self, repo):
        today = utcnow()
        repo.create_job(make_job(entry_time=today, status=JobStatus.COMPLETED,
                                 payment_status=PaymentStatus.PAID, amount_due=2500,
                                 wash_detected=True, plate_number="T100AAA"))
        repo.create_job(make_job(entry_time=today, status=JobStatus.AWAITING_REVIEW,
                                 payment_status=PaymentStatus.UNPAID, amount_due=1000,
                                 wash_detected=True, plate_number="T200BBB"))
        repo.create_job(make_job(entry_time=today, status=JobStatus.COMPLETED,
                                 payment_status=PaymentStatus.NOT_APPLICABLE,
                                 amount_due=0, wash_detected=False))
        repo.create_job(make_job(entry_time=today - timedelta(days=3),
                                 status=JobStatus.COMPLETED,
                                 payment_status=PaymentStatus.PAID, amount_due=4500,
                                 wash_detected=True))
        repo.create_job(make_job(entry_time=today, status=JobStatus.IN_SERVICE))
        return repo

    def test_filter_by_day(self, populated):
        assert len(populated.list_jobs(day=utcnow().date())) == 4
        assert len(populated.list_jobs(day=None)) == 5

    def test_filter_by_status(self, populated):
        assert len(populated.list_jobs(statuses=[JobStatus.COMPLETED])) == 3
        assert len(populated.list_jobs(
            statuses=[JobStatus.AWAITING_REVIEW, JobStatus.IN_SERVICE])) == 2

    def test_filter_by_payment(self, populated):
        assert len(populated.list_jobs(payment_statuses=[PaymentStatus.UNPAID])) == 1
        assert len(populated.list_jobs(payment_statuses=[PaymentStatus.PAID])) == 2

    def test_filter_by_plate_is_a_case_insensitive_substring(self, populated):
        assert len(populated.list_jobs(plate="t100")) == 1
        assert len(populated.list_jobs(plate="AAA")) == 1
        assert len(populated.list_jobs(plate="ZZZ")) == 0

    def test_combined_filters(self, populated):
        jobs = populated.list_jobs(day=utcnow().date(),
                                   statuses=[JobStatus.COMPLETED],
                                   payment_statuses=[PaymentStatus.PAID])
        assert len(jobs) == 1

    def test_ordering_and_paging(self, populated):
        newest = populated.list_jobs(newest_first=True, limit=2)
        oldest = populated.list_jobs(newest_first=False, limit=2)
        assert newest[0].entry_time >= newest[1].entry_time
        assert oldest[0].entry_time <= oldest[1].entry_time
        assert populated.list_jobs(limit=2, offset=4)[0].id is not None

    def test_open_jobs_finds_vehicles_still_on_site(self, populated):
        open_jobs = populated.open_jobs()
        assert len(open_jobs) == 1
        assert open_jobs[0].status is JobStatus.IN_SERVICE


class TestReporting:
    def test_daily_summary(self, repo):
        today = utcnow()
        repo.create_job(make_job(entry_time=today, amount_due=2500, wash_detected=True,
                                 payment_status=PaymentStatus.PAID, bay_seconds=600))
        repo.create_job(make_job(entry_time=today, amount_due=1000, wash_detected=True,
                                 payment_status=PaymentStatus.UNPAID, bay_seconds=400,
                                 status=JobStatus.AWAITING_REVIEW))
        repo.create_job(make_job(entry_time=today, amount_due=0, wash_detected=False))

        summary = repo.daily_summary(today.date())
        assert summary["total_vehicles"] == 3
        assert summary["washed"] == 2
        assert summary["billed_cents"] == 3500
        assert summary["collected_cents"] == 2500
        assert summary["outstanding_cents"] == 1000
        assert summary["awaiting_review"] == 1
        assert summary["avg_bay_seconds"] == 500.0

    def test_summary_counts_a_human_override_not_the_detector(self, repo):
        """wash_confirmed beats wash_detected in the revenue figures."""
        repo.create_job(make_job(wash_detected=True, wash_confirmed=False))
        repo.create_job(make_job(wash_detected=False, wash_confirmed=True))
        assert repo.daily_summary()["washed"] == 1

    def test_summary_of_an_empty_day_is_zeros_not_an_error(self, repo):
        summary = repo.daily_summary(date(2020, 1, 1))
        assert summary["total_vehicles"] == 0
        assert summary["billed_cents"] == 0

    def test_revenue_by_day(self, repo):
        now = utcnow()
        for days_ago in (0, 0, 1, 5):
            repo.create_job(make_job(entry_time=now - timedelta(days=days_ago),
                                     amount_due=1000,
                                     payment_status=PaymentStatus.PAID))
        rows = repo.revenue_by_day(days=7)
        assert sum(r["vehicles"] for r in rows) == 4
        assert [r["day"] for r in rows] == sorted(r["day"] for r in rows)

    def test_revenue_respects_the_window(self, repo):
        repo.create_job(make_job(entry_time=utcnow() - timedelta(days=40),
                                 amount_due=9999))
        assert repo.revenue_by_day(days=7) == []


class TestAuditTrail:
    def test_creation_is_recorded(self, repo):
        job_id = repo.create_job(make_job())
        events = repo.job_events(job_id)
        assert [e["kind"] for e in events] == ["created"]
        assert events[0]["actor"] == "system"

    def test_updates_record_actor_and_detail(self, repo):
        job = make_job()
        job_id = repo.create_job(job)
        job.payment_status = PaymentStatus.PAID
        repo.update_job(job, actor="zeke", event="payment",
                        detail={"method": "cash", "amount": 2500})
        events = repo.job_events(job_id)
        assert events[-1]["kind"] == "payment"
        assert events[-1]["actor"] == "zeke"
        assert events[-1]["detail"]["method"] == "cash"

    def test_an_update_without_an_event_adds_no_noise(self, repo):
        job = make_job()
        job_id = repo.create_job(job)
        repo.update_job(job)
        assert len(repo.job_events(job_id)) == 1

    def test_events_are_ordered(self, repo):
        job = make_job()
        job_id = repo.create_job(job)
        for kind in ("entered_bay", "finalised", "wash_confirmed", "payment"):
            repo.update_job(job, event=kind)
        assert [e["kind"] for e in repo.job_events(job_id)] == [
            "created", "entered_bay", "finalised", "wash_confirmed", "payment"]

    def test_a_standalone_event_can_be_recorded(self, repo):
        repo.record_event(None, "startup", {"version": "2.0.0"}, actor="system")
        rows = repo.connection.execute(
            "SELECT kind FROM events WHERE job_id IS NULL").fetchall()
        assert rows[0]["kind"] == "startup"

    def test_events_are_removed_with_their_job(self, repo):
        job_id = repo.create_job(make_job())
        repo.connection.execute("PRAGMA foreign_keys=ON")
        with repo._write() as conn:
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        assert repo.job_events(job_id) == []


class TestConcurrency:
    def test_writes_from_several_threads_all_land(self, repo):
        """The API and the pipeline are different threads sharing one Repository."""
        errors: list[Exception] = []

        def worker(index: int) -> None:
            try:
                for _ in range(10):
                    repo.create_job(make_job(notes=f"thread-{index}"))
            except Exception as exc:  # pragma: no cover - only on failure
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert errors == []
        assert len(repo.list_jobs(limit=1000)) == 40

    def test_a_failed_write_rolls_back(self, repo):
        before = len(repo.list_jobs())
        with pytest.raises(RuntimeError):
            with repo._write() as conn:
                conn.execute("INSERT INTO events (kind, created_at) VALUES ('x', 'y')")
                raise RuntimeError("boom")
        assert len(repo.list_jobs()) == before
        assert repo.connection.execute(
            "SELECT COUNT(*) FROM events WHERE kind='x'").fetchone()[0] == 0


class TestLegacyImport:
    def _legacy_db(self, path: Path, *, datetime_column: bool) -> Path:
        """Recreate an original database, in either of its two incompatible shapes."""
        connection = sqlite3.connect(path)
        column_type = "DATETIME" if datetime_column else "TEXT"
        connection.execute(f"""
            CREATE TABLE car_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT,
                entry_time {column_type} NOT NULL,
                exit_time {column_type},
                total_time_minutes REAL,
                charge_amount REAL,
                snapshot_path TEXT,
                car_detected INTEGER DEFAULT 1,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        connection.execute(
            "INSERT INTO car_records (plate_number, entry_time, exit_time, "
            "total_time_minutes, charge_amount, snapshot_path) VALUES (?,?,?,?,?,?)",
            ("T999ZZZ", "2026-01-15 10:00:00", "2026-01-15 10:25:00",
             25.0, 60.0, "/old/path/car_1.jpg"))
        connection.execute(
            "INSERT INTO car_records (entry_time) VALUES (?)",
            ("2026-01-15 11:00:00",))
        connection.commit()
        connection.close()
        return path

    @pytest.mark.parametrize("datetime_column", [True, False])
    def test_imports_both_legacy_shapes(self, repo, tmp_path, datetime_column):
        legacy = self._legacy_db(tmp_path / "old.db", datetime_column=datetime_column)
        assert repo.import_legacy(legacy) == 2
        jobs = repo.list_jobs(day=None, newest_first=False)
        assert jobs[0].plate_number == "T999ZZZ"
        assert jobs[0].amount_due == 6000           # $60.00 -> 6000 cents
        assert jobs[0].site_seconds == pytest.approx(1500.0)

    def test_imported_charges_are_flagged_as_unreviewed(self, repo, tmp_path):
        legacy = self._legacy_db(tmp_path / "old.db", datetime_column=False)
        repo.import_legacy(legacy)
        job = repo.list_jobs(day=None, newest_first=False)[0]
        assert job.wash_confirmed is None
        assert "time-based" in job.notes

    def test_an_unfinished_legacy_record_stays_open(self, repo, tmp_path):
        legacy = self._legacy_db(tmp_path / "old.db", datetime_column=False)
        repo.import_legacy(legacy)
        assert len(repo.open_jobs()) == 1

    def test_a_missing_file_imports_nothing(self, repo, tmp_path):
        assert repo.import_legacy(tmp_path / "nope.db") == 0

    def test_a_database_without_the_table_imports_nothing(self, repo, tmp_path):
        path = tmp_path / "other.db"
        sqlite3.connect(path).execute("CREATE TABLE unrelated (x INTEGER)")
        assert repo.import_legacy(path) == 0
