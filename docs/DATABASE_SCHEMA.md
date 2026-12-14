# SQLite Database Schema

Default database: `outputs/biometric.sqlite3`.

## users

- `user_id TEXT PRIMARY KEY`
- `name TEXT NOT NULL`
- `created_at TEXT NOT NULL`
- `consent_acknowledged INTEGER NOT NULL DEFAULT 0`
- `consent_timestamp TEXT`
- `registration_status TEXT NOT NULL DEFAULT 'active'`
- `model_version TEXT`

## embeddings

- `user_id TEXT NOT NULL` references `users.user_id` with cascade delete
- `sample_number INTEGER NOT NULL`
- `dimension INTEGER NOT NULL`
- `vector BLOB NOT NULL`
- Composite primary key: `(user_id, sample_number)`

## authentication_logs

- `log_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `created_at TEXT NOT NULL`
- `decision TEXT NOT NULL`
- `user_id TEXT`
- `reason TEXT NOT NULL`
- `details TEXT NOT NULL` JSON

Foreign-key enforcement is enabled on application connections. Registration and re-enrollment use transactions. Raw facial images are not stored. Embeddings must be treated as sensitive biometric templates and protected against unauthorized access.
