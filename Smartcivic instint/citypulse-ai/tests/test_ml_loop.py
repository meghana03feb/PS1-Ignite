"""CityPulse AI — Anti-Leakage, Active Learning & Regression Rollback Tests."""
from __future__ import annotations

import json

from backend.db import Database, utc_now_iso
from backend.evaluation import load_heldout_ids
from backend.learning_loop import (
    build_feature_dict,
    get_clean_training_arrays,
    record_pair_feedback,
    retrain_model_version,
)
from backend.main import _seed_database_if_empty


def _make_temp_seeded_db(tmp_path) -> Database:
    db = Database(db_path=tmp_path / "test_ml.db")
    _seed_database_if_empty(db, force_recluster=True)
    return db


def test_anti_leakage_excludes_heldout_ids_from_training(tmp_path):
    db = _make_temp_seeded_db(tmp_path)
    heldout = sorted(load_heldout_ids())
    assert len(heldout) == 80

    # Find two non-heldout record IDs from DB
    with db.read_conn() as conn:
        all_ids = [r["record_id"] for r in conn.execute("SELECT record_id FROM complaints").fetchall()]
    non_heldout = [rid for rid in all_ids if rid not in heldout]

    # Insert one contaminated pair referencing a heldout ID
    fb_bad = record_pair_feedback(db, heldout[0], non_heldout[0], label=1, source="active_learning")
    assert fb_bad["excluded_from_training_heldout"] is True

    # Insert one clean pair
    fb_ok = record_pair_feedback(db, non_heldout[0], non_heldout[1], label=0, source="active_learning")
    assert fb_ok["excluded_from_training_heldout"] is False

    X_train, y_train, pair_ids, excluded = get_clean_training_arrays(db)
    assert excluded == 1
    assert len(y_train) == 1
    for pid in pair_ids:
        a, b = pid.split("::")
        assert a not in heldout and b not in heldout


def test_regression_guard_rejects_corrupted_feedback_batch(tmp_path):
    db = _make_temp_seeded_db(tmp_path)
    heldout = load_heldout_ids()

    # Force high active baseline F1 so an inverted/corrupted model is guaranteed to regress
    with db.write_transaction() as conn:
        conn.execute("UPDATE model_versions SET heldout_f1=0.99 WHERE status='active'")

    # Insert 8 intentionally inverted/corrupted training pairs
    with db.write_transaction() as conn:
        for i in range(4):
            # High similarity, 10m apart -> wrongly labeled 0 (separate)
            f_pos = build_feature_dict(0.95, 0.90, 10.0, 2.0, 0, 1)
            conn.execute(
                "INSERT INTO pair_feedback (rec_a, rec_b, label, features_json, source, actor_id, created_at) VALUES (?, ?, 0, ?, 'test', 'QA', ?)",
                (f"CLEAN-A-{i}", f"CLEAN-B-{i}", json.dumps(f_pos), utc_now_iso()),
            )
            # Zero similarity, 5000m apart -> wrongly labeled 1 (merge)
            f_neg = build_feature_dict(0.05, 0.00, 5000.0, 500.0, 1, 0)
            conn.execute(
                "INSERT INTO pair_feedback (rec_a, rec_b, label, features_json, source, actor_id, created_at) VALUES (?, ?, 1, ?, 'test', 'QA', ?)",
                (f"CLEAN-C-{i}", f"CLEAN-D-{i}", json.dumps(f_neg), utc_now_iso()),
            )
            assert f"CLEAN-A-{i}" not in heldout

    res = retrain_model_version(db, actor_id="QA")
    assert res["promoted"] is False
    assert res["status"] == "rejected_regression"

    active = db.get_active_model()
    assert active is not None
    assert active["version"] == "v1", "Regression guard must keep v1 active!"
