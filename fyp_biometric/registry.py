"""SQLite-backed participant registry and authentication event log."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Generator

import numpy as np

from .core import cosine_similarity, unit_vector, validate_identity_name, validate_threshold


class SQLiteEnrollmentDB:
    """Persist participant metadata and face templates without storing photos."""

    def __init__(self, path: str | Path):
        """Create the database file and initialize tables on first use."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connection() as connection:
            connection.execute('PRAGMA foreign_keys = ON')
            connection.executescript(
                '''
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    consent_acknowledged INTEGER NOT NULL DEFAULT 0,
                    consent_timestamp TEXT,
                    registration_status TEXT NOT NULL DEFAULT 'active',
                    model_version TEXT
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    sample_number INTEGER NOT NULL,
                    dimension INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (user_id, sample_number)
                );
                CREATE TABLE IF NOT EXISTS authentication_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    user_id TEXT,
                    reason TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                '''
            )
            existing_columns = {row['name'] for row in connection.execute('PRAGMA table_info(users)').fetchall()}
            migrations = {
                'consent_acknowledged': 'ALTER TABLE users ADD COLUMN consent_acknowledged INTEGER NOT NULL DEFAULT 0',
                'consent_timestamp': 'ALTER TABLE users ADD COLUMN consent_timestamp TEXT',
                'registration_status': "ALTER TABLE users ADD COLUMN registration_status TEXT NOT NULL DEFAULT 'active'",
                'model_version': 'ALTER TABLE users ADD COLUMN model_version TEXT',
            }
            for column, statement in migrations.items():
                if column not in existing_columns:
                    connection.execute(statement)

    def _connect(self) -> sqlite3.Connection:
        """Open a row-addressable SQLite connection with foreign keys enabled."""
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Commit successful work, roll back failures, and always close the connection."""
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _validate_user(name: str, user_id: str) -> tuple[str, str]:
        """Normalize and validate a display name and path-safe unique ID."""
        name = name.strip() if isinstance(name, str) else ''
        user_id = user_id.strip() if isinstance(user_id, str) else ''
        validate_identity_name(user_id)
        if (not name or len(name) > 100
                or any(ord(char) < 32 for char in name)):
            raise ValueError('Name must contain 1-100 printable characters')
        return name, user_id

    def register(
        self,
        name: str,
        user_id: str,
        embeddings: list[np.ndarray],
        consent_acknowledged: bool = False,
        model_version: str = 'InsightFace-buffalo_l',
    ) -> dict:
        """Persist a participant and at least two dimension-consistent templates."""
        name, user_id = self._validate_user(name, user_id)
        vectors = [unit_vector(vector) for vector in embeddings]
        if len(vectors) < 2:
            raise ValueError('At least two face captures are required')
        dimensions = {vector.shape for vector in vectors}
        if len(dimensions) != 1:
            raise ValueError('Face embedding dimensions do not match')

        timestamp = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection() as connection:
            existing = connection.execute(
                'SELECT dimension FROM embeddings LIMIT 1'
            ).fetchone()
            dimension = vectors[0].size
            if existing is not None and existing['dimension'] != dimension:
                raise ValueError('Face embedding dimension mismatch')
            connection.execute(
                'INSERT INTO users '
                '(user_id, name, created_at, consent_acknowledged, consent_timestamp, '
                'registration_status, model_version) VALUES (?, ?, ?, ?, ?, ?, ?) ',
                (user_id, name, timestamp, int(bool(consent_acknowledged)),
                 timestamp if consent_acknowledged else None, 'active', model_version),
            )
            connection.executemany(
                'INSERT INTO embeddings (user_id, sample_number, dimension, vector) '
                'VALUES (?, ?, ?, ?)',
                [
                    (user_id, index, dimension, vector.astype(np.float32).tobytes())
                    for index, vector in enumerate(vectors)
                ],
            )
        return {
            'user_id': user_id,
            'name': name,
            'captures': len(vectors),
            'consent_acknowledged': bool(consent_acknowledged),
            'model_version': model_version,
        }

    def list_users(self) -> list[dict]:
        """Return participant metadata and sample counts without exposing vectors."""
        with self._connection() as connection:
            rows = connection.execute(
                'SELECT users.user_id, users.name, users.created_at, '
                'users.consent_acknowledged, users.consent_timestamp, '
                'users.registration_status, users.model_version, '
                'COUNT(embeddings.sample_number) AS captures '
                'FROM users LEFT JOIN embeddings USING (user_id) '
                'GROUP BY users.user_id ORDER BY users.created_at, users.user_id'
            ).fetchall()
        return [dict(row) for row in rows]

    def update_user(self, user_id: str, name: str) -> dict:
        """Update a participant display name while preserving biometric templates."""
        name, user_id = self._validate_user(name, user_id)
        with self._lock, self._connection() as connection:
            result = connection.execute(
                'UPDATE users SET name = ? WHERE user_id = ?', (name, user_id)
            )
            if result.rowcount == 0:
                raise KeyError('User ID is not registered')
        return {'user_id': user_id, 'name': name, 'updated': True}

    def delete_user(self, user_id: str) -> bool:
        """Delete a participant and cascade deletion to linked templates."""
        validate_identity_name(user_id)
        with self._lock, self._connection() as connection:
            result = connection.execute('DELETE FROM users WHERE user_id = ?', (user_id,))
        return result.rowcount > 0

    def identify(self, embedding: np.ndarray, threshold: float) -> dict:
        """Search stored templates and reject the closest match below threshold."""
        validate_threshold(threshold)
        query = unit_vector(embedding)
        with self._connection() as connection:
            rows = connection.execute(
                'SELECT users.user_id, users.name, embeddings.dimension, embeddings.vector '
                'FROM users JOIN embeddings USING (user_id)'
            ).fetchall()
        if not rows:
            return {'identity': 'unknown', 'accepted': False, 'similarity': None,
                    'threshold': threshold, 'reason': 'no_registered_users'}

        best_user = None
        best_score = -1.0
        for row in rows:
            if row['dimension'] != query.size:
                raise ValueError('Face embedding dimension mismatch')
            vector = np.frombuffer(row['vector'], dtype=np.float32)
            score = cosine_similarity(query, vector)
            if score > best_score:
                best_user, best_score = row, score
        accepted = best_score >= threshold
        return {
            'identity': best_user['user_id'] if accepted else 'unknown',
            'name': best_user['name'] if accepted else None,
            'accepted': bool(accepted),
            'similarity': round(best_score, 6),
            'threshold': threshold,
            'reason': 'match' if accepted else 'unknown_person',
        }

    def re_enroll(
        self,
        user_id: str,
        embeddings: list[np.ndarray],
        model_version: str = 'InsightFace-buffalo_l',
    ) -> dict:
        """Replace a participant's templates in one transaction."""
        validate_identity_name(user_id)
        vectors = [unit_vector(vector) for vector in embeddings]
        if len(vectors) < 2:
            raise ValueError('At least two face captures are required')
        if len({vector.shape for vector in vectors}) != 1:
            raise ValueError('Face embedding dimensions do not match')
        dimension = vectors[0].size
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection() as connection:
            exists = connection.execute(
                'SELECT 1 FROM users WHERE user_id = ?', (user_id,)
            ).fetchone()
            if exists is None:
                raise KeyError('User ID is not registered')
            connection.execute('DELETE FROM embeddings WHERE user_id = ?', (user_id,))
            connection.executemany(
                'INSERT INTO embeddings (user_id, sample_number, dimension, vector) '
                'VALUES (?, ?, ?, ?)',
                [(user_id, index, dimension, vector.astype(np.float32).tobytes())
                 for index, vector in enumerate(vectors)],
            )
            connection.execute(
                "UPDATE users SET model_version = ?, registration_status = 'active', created_at = ? WHERE user_id = ?",
                (model_version, timestamp, user_id),
            )
        return {'user_id': user_id, 'captures': len(vectors), 'model_version': model_version}

    def list_authentication_logs(self, limit: int = 100) -> list[dict]:
        """Return newest authentication events with decoded structured evidence."""
        if not 1 <= limit <= 500:
            raise ValueError('Log limit must be between 1 and 500')
        with self._connection() as connection:
            rows = connection.execute(
                'SELECT log_id, created_at, decision, user_id, reason, details '
                'FROM authentication_logs ORDER BY log_id DESC LIMIT ?',
                (limit,),
            ).fetchall()
        return [
            {**dict(row), 'details': json.loads(row['details'])}
            for row in rows
        ]

    def log_authentication(
        self, decision: str, reason: str, details: dict, user_id: str | None = None
    ) -> None:
        """Append one timestamped decision and structured evidence."""
        with self._lock, self._connection() as connection:
            connection.execute(
                'INSERT INTO authentication_logs '
                '(created_at, decision, user_id, reason, details) VALUES (?, ?, ?, ?, ?) ',
                (
                    datetime.now(timezone.utc).isoformat(),
                    decision,
                    user_id,
                    reason,
                    json.dumps(details, allow_nan=False, separators=(',', ':')),
                ),
            )
