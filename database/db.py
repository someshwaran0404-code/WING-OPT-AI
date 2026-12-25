"""SQLite project store for WING-OPT AI.

A small, dependency-free persistence layer (stdlib ``sqlite3``) used by the
desktop application to keep projects, wings, optimisation runs, AI model
records, CFD runs and generated reports.  Large nested payloads are stored as
JSON in TEXT columns; every public method opens its own short-lived
connection so the store is safe to call from Qt worker threads.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "wingopt.sqlite3"
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS designs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    data TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS optimizations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    algorithm TEXT NOT NULL,
    objective TEXT NOT NULL,
    created_at TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '{}',
    data TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS ai_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    task TEXT NOT NULL,
    created_at TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '{}',
    data TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS cfd_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    name TEXT NOT NULL,
    case_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '{}',
    data TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    title TEXT NOT NULL,
    fmt TEXT NOT NULL,
    path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_designs_project ON designs(project_id);
CREATE INDEX IF NOT EXISTS idx_optimizations_project ON optimizations(project_id);
CREATE INDEX IF NOT EXISTS idx_cfd_project ON cfd_runs(project_id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, ensure_ascii=False)


def _json_default(o: Any) -> Any:
    # numpy scalars / arrays / Paths that may sneak into payloads
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


class ProjectStore:
    """SQLite-backed project store with JSON payload columns."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Connections
    # ------------------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.DatabaseError:
                pass
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def create_project(self, name: str, description: str = "", data: dict[str, Any] | None = None) -> int:
        name = (name or "").strip()
        if not name:
            raise ValueError("Project name must not be empty.")
        now = utc_now()
        payload = {
            "design": None,
            "flight": None,
            "results": None,
            "notes": "",
            "cfd_case_dir": None,
            "ai_model_report": None,
            "optimization": None,
        }
        if data:
            payload.update(data)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO projects(name, description, created_at, updated_at, data) VALUES (?,?,?,?,?)",
                (name, description or "", now, now, _dumps(payload)),
            )
            return int(cur.lastrowid)

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, description, created_at, updated_at, data FROM projects ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["data"] = _loads(d.get("data"), {}) or {}
            out.append(d)
        return out

    def get_project(self, project_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT id, name, description, created_at, updated_at, data FROM projects WHERE id = ?",
                (int(project_id),),
            ).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["data"] = _loads(d.get("data"), {}) or {}
        return d

    def update_project(self, project_id: int, *, name: str | None = None, description: str | None = None,
                       data: dict[str, Any] | None = None) -> bool:
        cur_p = self.get_project(project_id)
        if cur_p is None:
            return False
        new_name = cur_p["name"] if name is None else name.strip()
        if not new_name:
            raise ValueError("Project name must not be empty.")
        new_desc = cur_p["description"] if description is None else description
        if data is not None:
            merged = dict(cur_p["data"] or {})
            merged.update(data)
        else:
            merged = cur_p["data"]
        with self._connect() as conn:
            conn.execute(
                "UPDATE projects SET name = ?, description = ?, updated_at = ?, data = ? WHERE id = ?",
                (new_name, new_desc, utc_now(), _dumps(merged), int(project_id)),
            )
        return True

    def delete_project(self, project_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (int(project_id),))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Designs
    # ------------------------------------------------------------------
    def save_design(self, project_id: int | None, design: dict[str, Any], name: str | None = None) -> int:
        payload = dict(design)
        label = name or str(payload.get("name", "Wing"))
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO designs(project_id, name, created_at, data) VALUES (?,?,?,?)",
                (project_id, label, utc_now(), _dumps(payload)),
            )
            return int(cur.lastrowid)

    def list_designs(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id is None:
                rows = conn.execute("SELECT * FROM designs ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM designs WHERE project_id = ? ORDER BY id DESC",
                                    (int(project_id),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = _loads(d.get("data"), {})
            out.append(d)
        return out

    def delete_design(self, design_id: int) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM designs WHERE id = ?", (int(design_id),)).rowcount > 0

    # ------------------------------------------------------------------
    # Optimisations
    # ------------------------------------------------------------------
    def save_optimization(self, project_id: int | None, output: dict[str, Any]) -> int:
        summary = {
            "algorithm": output.get("algorithm"),
            "objective": output.get("objective"),
            "objective_label": output.get("objective_label"),
            "best_objective": output.get("best_objective"),
            "best_fitness": output.get("best_fitness"),
            "feasible": output.get("feasible"),
            "best_metrics": output.get("best_metrics"),
            "best_design": output.get("best_design"),
            "n_evaluations": output.get("n_evaluations"),
            "runtime_s": output.get("runtime_s"),
            "front_size": output.get("front_size"),
        }
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO optimizations(project_id, algorithm, objective, created_at, summary, data) VALUES (?,?,?,?,?,?)",
                (project_id, str(output.get("algorithm", "")), str(output.get("objective", "")), utc_now(),
                 _dumps(summary), _dumps(output)),
            )
            return int(cur.lastrowid)

    def list_optimizations(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id is None:
                rows = conn.execute("SELECT * FROM optimizations ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM optimizations WHERE project_id = ? ORDER BY id DESC",
                                    (int(project_id),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = _loads(d.get("summary"), {})
            d["data"] = _loads(d.get("data"), {})
            out.append(d)
        return out

    def delete_optimization(self, run_id: int) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM optimizations WHERE id = ?", (int(run_id),)).rowcount > 0

    # ------------------------------------------------------------------
    # AI models
    # ------------------------------------------------------------------
    def save_ai_model(self, project_id: int | None, record: dict[str, Any]) -> int:
        report = record.get("report", record)
        summary = {
            "algorithm": record.get("algorithm"),
            "task": record.get("task"),
            "model_path": record.get("model_path"),
            "metrics": report.get("metrics"),
            "dataset": (report.get("dataset") or {}).get("provenance"),
            "n_samples": (report.get("dataset") or {}).get("n_samples"),
            "warnings": report.get("warnings"),
        }
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO ai_models(project_id, name, algorithm, task, created_at, summary, data) VALUES (?,?,?,?,?,?,?)",
                (project_id, str(record.get("name") or record.get("model_id") or "model"),
                 str(record.get("algorithm") or ""), str(record.get("task") or ""), utc_now(),
                 _dumps(summary), _dumps(record)),
            )
            return int(cur.lastrowid)

    def list_ai_models(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id is None:
                rows = conn.execute("SELECT * FROM ai_models ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM ai_models WHERE project_id = ? ORDER BY id DESC",
                                    (int(project_id),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = _loads(d.get("summary"), {})
            d["data"] = _loads(d.get("data"), {})
            out.append(d)
        return out

    def delete_ai_model_record(self, record_id: int) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM ai_models WHERE id = ?", (int(record_id),)).rowcount > 0

    # ------------------------------------------------------------------
    # CFD runs
    # ------------------------------------------------------------------
    def save_cfd_run(self, project_id: int | None, name: str, case_dir: str, status: str,
                     summary: dict[str, Any] | None = None, data: dict[str, Any] | None = None) -> int:
        if data is None:
            data = summary or {}
        if summary is None:
            summary = {}
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO cfd_runs(project_id, name, case_dir, status, created_at, summary, data) VALUES (?,?,?,?,?,?,?)",
                (project_id, name, str(case_dir), status, utc_now(), _dumps(summary), _dumps(data)),
            )
            return int(cur.lastrowid)

    def list_cfd_runs(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id is None:
                rows = conn.execute("SELECT * FROM cfd_runs ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM cfd_runs WHERE project_id = ? ORDER BY id DESC",
                                    (int(project_id),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = _loads(d.get("summary"), {})
            d["data"] = _loads(d.get("data"), {})
            out.append(d)
        return out

    def delete_cfd_run(self, run_id: int) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM cfd_runs WHERE id = ?", (int(run_id),)).rowcount > 0

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def save_report(self, project_id: int | None, title: str, fmt: str, path: str,
                    meta: dict[str, Any] | None = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reports(project_id, title, fmt, path, created_at, meta) VALUES (?,?,?,?,?,?)",
                (project_id, title, fmt, str(path), utc_now(), _dumps(meta or {})),
            )
            return int(cur.lastrowid)

    def list_reports(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if project_id is None:
                rows = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM reports WHERE project_id = ? ORDER BY id DESC",
                                    (int(project_id),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = _loads(d.get("meta"), {})
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            out = {}
            for table in ("projects", "designs", "optimizations", "ai_models", "cfd_runs", "reports"):
                out[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return out

    def export_project(self, project_id: int) -> dict[str, Any] | None:
        proj = self.get_project(project_id)
        if proj is None:
            return None
        return {
            "project": proj,
            "designs": self.list_designs(project_id),
            "optimizations": self.list_optimizations(project_id),
            "ai_models": self.list_ai_models(project_id),
            "cfd_runs": self.list_cfd_runs(project_id),
            "reports": self.list_reports(project_id),
            "exported_at": utc_now(),
        }

    def reset(self) -> None:
        """Delete all rows from all tables (used by tests / 'Reset workspace')."""
        with self._connect() as conn:
            for table in ("reports", "cfd_runs", "ai_models", "optimizations", "designs", "projects"):
                conn.execute(f"DELETE FROM {table}")
