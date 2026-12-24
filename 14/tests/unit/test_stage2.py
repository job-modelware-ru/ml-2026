from unittest import TestCase
from unittest.mock import patch

from fastapi import Response
from sqlalchemy.exc import OperationalError

from app.api.main import live, ready
from app.db.models import DocumentJob, JobStatus
from app.worker import __main__ as worker


class ApiHealthTests(TestCase):
    def test_live(self):
        self.assertEqual(live(), {"status": "ok"})

    @patch("app.api.main.database_engine")
    def test_ready_runs_database_query(self, engine):
        connection = engine.return_value.connect.return_value.__enter__.return_value
        response = Response()
        self.assertEqual(ready(response), {"status": "ready", "database": "ok"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(str(connection.execute.call_args.args[0]), "SELECT 1")
        connection.execute.return_value.scalar_one.assert_called_once()

    @patch("app.api.main.database_engine")
    def test_ready_reports_db_failure_without_leaking_error(self, engine):
        engine.return_value.connect.side_effect = OperationalError(
            "SELECT 1", {}, ValueError("private connection details")
        )
        response = Response()
        self.assertEqual(ready(response), {"status": "unavailable", "database": "unavailable"})
        self.assertEqual(response.status_code, 503)


class JobSchemaTests(TestCase):
    def test_statuses_match_database_enum(self):
        self.assertEqual(
            [status.value for status in JobStatus],
            ["pending", "processing", "completed", "failed"],
        )
        self.assertEqual(DocumentJob.__table__.c.status.type.enums, list(JobStatus))


class WorkerHealthTests(TestCase):
    @patch.object(worker, "pid_file")
    def test_missing_pid_is_unhealthy(self, pid_file):
        pid_file.read_text.side_effect = FileNotFoundError
        self.assertEqual(worker.health(), 1)

    @patch.object(worker.os, "kill")
    @patch.object(worker, "pid_file")
    def test_running_worker_is_healthy(self, pid_file, kill):
        pid_file.read_text.return_value = "7"
        self.assertEqual(worker.health(), 0)
        kill.assert_called_once_with(7, 0)
