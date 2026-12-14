"""Tests for consent metadata and participant management operations."""

import numpy as np

from fyp_biometric.registry import SQLiteEnrollmentDB


def test_consent_update_and_reenroll(tmp_path):
    db = SQLiteEnrollmentDB(tmp_path / 'registry.sqlite3')
    db.register(
        'Example Person', 'person-001',
        [np.array([1.0, 0.0]), np.array([0.99, 0.01])],
        consent_acknowledged=True,
    )
    users = db.list_users()
    assert users[0]['consent_acknowledged'] == 1
    assert users[0]['consent_timestamp'] is not None

    assert db.update_user('person-001', 'Updated Person')['updated'] is True
    result = db.re_enroll(
        'person-001',
        [np.array([0.0, 1.0]), np.array([0.01, 0.99])],
    )
    assert result['captures'] == 2
    assert db.list_users()[0]['name'] == 'Updated Person'
