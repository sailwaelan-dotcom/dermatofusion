"""SQLite WAL persistence store for longitudinal patient/lesion visits."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from dermatofusion.longitudinal.models import VisitRecord, validate_identifier

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS visits (
    visit_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    lesion_id TEXT NOT NULL,
    visit_index INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    image_path TEXT NOT NULL,
    raw_malignancy_prob REAL NOT NULL,
    calibrated_malignancy_prob REAL NOT NULL,
    triage_zone TEXT NOT NULL,
    escalation_flags_json TEXT NOT NULL,
    preflight_passed INTEGER NOT NULL,
    diameter_mm REAL,
    anatomical_site TEXT,
    clinical_red_flag INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    embedding_blob BLOB,
    UNIQUE(patient_id, lesion_id, visit_index)
);
CREATE INDEX IF NOT EXISTS idx_visits_patient_lesion
    ON visits(patient_id, lesion_id, visit_index);
"""


def _encode_embedding(embedding: np.ndarray | list[float] | None) -> bytes | None:
    if embedding is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32).ravel()
    if arr.size == 0:
        return None
    return arr.tobytes()


def _decode_embedding(blob: bytes | None) -> list[float] | None:
    if blob is None:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    return [float(x) for x in arr]


class LesionHistoryStore:
    """Thread/process-safe SQLite WAL store for patient lesion visit timelines."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _row_to_record(self, row: sqlite3.Row) -> VisitRecord:
        flags_raw = json.loads(str(row["escalation_flags_json"]))
        return VisitRecord(
            visit_id=str(row["visit_id"]),
            patient_id=str(row["patient_id"]),
            lesion_id=str(row["lesion_id"]),
            visit_index=int(row["visit_index"]),
            recorded_at=str(row["recorded_at"]),
            image_sha256=str(row["image_sha256"]),
            image_path=str(row["image_path"]),
            raw_malignancy_prob=float(row["raw_malignancy_prob"]),
            calibrated_malignancy_prob=float(row["calibrated_malignancy_prob"]),
            triage_zone=str(row["triage_zone"]),
            escalation_flags=[str(x) for x in flags_raw],
            preflight_passed=bool(row["preflight_passed"]),
            diameter_mm=(
                float(row["diameter_mm"]) if row["diameter_mm"] is not None else None
            ),
            anatomical_site=(
                str(row["anatomical_site"])
                if row["anatomical_site"] is not None
                else None
            ),
            clinical_red_flag=bool(row["clinical_red_flag"]),
            notes=str(row["notes"] or ""),
            dinov2_embedding=_decode_embedding(row["embedding_blob"]),
        )

    def get_latest_visit(self, patient_id: str, lesion_id: str) -> VisitRecord | None:
        """Return the most recent visit for ``(patient_id, lesion_id)`` if any."""
        pid = validate_identifier(patient_id, "patient_id")
        lid = validate_identifier(lesion_id, "lesion_id")
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM visits
                WHERE patient_id = ? AND lesion_id = ?
                ORDER BY visit_index DESC
                LIMIT 1
                """,
                (pid, lid),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_visit(self, visit_id: str) -> VisitRecord | None:
        """Fetch a single visit by its UUID."""
        vid = validate_identifier(visit_id, "visit_id")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM visits WHERE visit_id = ? LIMIT 1",
                (vid,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_lesion_timeline(self, patient_id: str, lesion_id: str) -> list[VisitRecord]:
        """Return all visits for a lesion ordered chronologically by ``visit_index``."""
        pid = validate_identifier(patient_id, "patient_id")
        lid = validate_identifier(lesion_id, "lesion_id")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM visits
                WHERE patient_id = ? AND lesion_id = ?
                ORDER BY visit_index ASC
                """,
                (pid, lid),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_lesions(self) -> list[dict[str, Any]]:
        """List all tracked lesions with visit counts and latest visit summary."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT v.patient_id, v.lesion_id, v.visit_id, v.visit_index,
                       v.recorded_at, v.calibrated_malignancy_prob, v.triage_zone,
                       agg.visit_count
                FROM visits v
                INNER JOIN (
                    SELECT patient_id, lesion_id,
                           MAX(visit_index) AS max_idx,
                           COUNT(*) AS visit_count
                    FROM visits
                    GROUP BY patient_id, lesion_id
                ) agg
                  ON v.patient_id = agg.patient_id
                 AND v.lesion_id = agg.lesion_id
                 AND v.visit_index = agg.max_idx
                ORDER BY v.recorded_at DESC
                """
            ).fetchall()
        return [
            {
                "patient_id": str(r["patient_id"]),
                "lesion_id": str(r["lesion_id"]),
                "latest_visit_id": str(r["visit_id"]),
                "latest_visit_index": int(r["visit_index"]),
                "visit_count": int(r["visit_count"]),
                "latest_recorded_at": str(r["recorded_at"]),
                "latest_calibrated_prob": round(float(r["calibrated_malignancy_prob"]), 6),
                "latest_triage_zone": str(r["triage_zone"]),
            }
            for r in rows
        ]

    def record_visit(
        self,
        *,
        patient_id: str,
        lesion_id: str,
        image_sha256: str,
        image_path: str,
        raw_malignancy_prob: float,
        calibrated_malignancy_prob: float,
        triage_zone: str,
        escalation_flags: list[str],
        preflight_passed: bool,
        diameter_mm: float | None = None,
        anatomical_site: str | None = None,
        clinical_red_flag: bool = False,
        notes: str = "",
        dinov2_embedding: np.ndarray | list[float] | None = None,
        recorded_at: str | None = None,
    ) -> VisitRecord:
        """Persist a new visit with monotonically increasing ``visit_index``."""
        pid = validate_identifier(patient_id, "patient_id")
        lid = validate_identifier(lesion_id, "lesion_id")
        visit_id = uuid.uuid4().hex
        ts = recorded_at or datetime.now(UTC).isoformat()
        blob = _encode_embedding(dinov2_embedding)
        flags_json = json.dumps(list(escalation_flags))

        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(MAX(visit_index), -1) AS max_idx
                FROM visits
                WHERE patient_id = ? AND lesion_id = ?
                """,
                (pid, lid),
            ).fetchone()
            next_index = int(row["max_idx"]) + 1
            conn.execute(
                """
                INSERT INTO visits (
                    visit_id, patient_id, lesion_id, visit_index, recorded_at,
                    image_sha256, image_path, raw_malignancy_prob,
                    calibrated_malignancy_prob, triage_zone, escalation_flags_json,
                    preflight_passed, diameter_mm, anatomical_site,
                    clinical_red_flag, notes, embedding_blob
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    visit_id,
                    pid,
                    lid,
                    next_index,
                    ts,
                    image_sha256,
                    image_path,
                    float(raw_malignancy_prob),
                    float(calibrated_malignancy_prob),
                    triage_zone,
                    flags_json,
                    1 if preflight_passed else 0,
                    diameter_mm,
                    anatomical_site,
                    1 if clinical_red_flag else 0,
                    notes,
                    blob,
                ),
            )
            conn.commit()

        return VisitRecord(
            visit_id=visit_id,
            patient_id=pid,
            lesion_id=lid,
            visit_index=next_index,
            recorded_at=ts,
            image_sha256=image_sha256,
            image_path=image_path,
            raw_malignancy_prob=float(raw_malignancy_prob),
            calibrated_malignancy_prob=float(calibrated_malignancy_prob),
            triage_zone=triage_zone,
            escalation_flags=list(escalation_flags),
            preflight_passed=preflight_passed,
            diameter_mm=diameter_mm,
            anatomical_site=anatomical_site,
            clinical_red_flag=clinical_red_flag,
            notes=notes,
            dinov2_embedding=_decode_embedding(blob),
        )
