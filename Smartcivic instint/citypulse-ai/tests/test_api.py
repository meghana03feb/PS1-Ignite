"""CityPulse AI — API, Concurrency, Lifecycle, Audit & Demo Reset Tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from backend import main as app_main
from backend.db import Database


def _setup_isolated_client(tmp_path):
    test_db = Database(db_path=tmp_path / "test_api.db")
    app_main.db = test_db
    app_main._seed_database_if_empty(test_db, force_recluster=True)
    return TestClient(app_main.app), test_db


def test_concurrent_two_officer_bakery_calls_merge_into_one_cluster(tmp_path):
    client, _ = _setup_isolated_client(tmp_path)
    ts = "2026-12-22T18:05:00Z"

    def submit_call(payload):
        return client.post("/api/complaints", json=payload).json()

    p_a = {
        "text": "Major water pipe burst flooding road outside Main Bakery",
        "landmark": "main bakery",
        "officer_id": "Officer A",
        "caller_id": "CALL-THREAD-A",
        "timestamp": ts,
    }
    p_b = {
        "text": "Sinking road curb with water pipe leak near Main Bakery",
        "landmark": "main bakery",
        "officer_id": "Officer B",
        "caller_id": "CALL-THREAD-B",
        "timestamp": ts,
    }

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(submit_call, p_a)
        f2 = pool.submit(submit_call, p_b)
        r1 = f1.result()
        r2 = f2.result()

    assert r1["cluster_id"] == r2["cluster_id"], f"Concurrent calls split: {r1['cluster_id']} vs {r2['cluster_id']}"

    clusters = client.get("/api/clusters").json()["clusters"]
    target = next(c for c in clusters if c["cluster_id"] == r1["cluster_id"])
    rec_ids = {r["record_id"] for r in target["supporting_records"]}
    assert r1["record_id"] in rec_ids and r2["record_id"] in rec_ids
    assert "Officer A" in target["officers_involved"]
    assert "Officer B" in target["officers_involved"]


def test_unmerge_merge_status_override_ratelimit_and_demo_reset(tmp_path):
    client, db = _setup_isolated_client(tmp_path)

    # 1. Submit identical complaint twice within 10 minutes -> rate_limited flag on 2nd
    payload = {
        "text": "Sparking live wire dangling outside St Marys School gate, phone 9876543210",
        "landmark": "st marys school",
        "officer_id": "Officer A",
        "caller_id": "CALL-SPAM-99",
        "timestamp": "2026-12-22T18:10:00Z",
    }
    r1 = client.post("/api/complaints", json=payload).json()
    assert r1["rate_limited"] is False
    assert "[PHONE_REDACTED]" in r1["display_text"]
    assert r1["tier"].startswith("P0")

    r2 = client.post("/api/complaints", json=payload).json()
    assert r2["rate_limited"] is True

    # 2. Unmerge r2 into standalone cluster
    unm = client.post("/api/records/unmerge", json={
        "record_id": r2["record_id"], "actor_id": "Officer A", "reason": "Test split",
    })
    assert unm.status_code == 200
    new_cid = unm.json()["new_cluster_id"]
    assert new_cid != r1["cluster_id"]

    # 3. Merge it back
    mrg = client.post("/api/clusters/merge", json={
        "source_cluster_id": new_cid, "target_cluster_id": r1["cluster_id"],
        "actor_id": "Officer B", "reason": "Re-merged after field check",
    })
    assert mrg.status_code == 200

    # 4. Lifecycle status & priority override
    st = client.patch(f"/api/clusters/{r1['cluster_id']}/status", json={"status": "Crew Assigned", "actor_id": "Dispatcher"})
    assert st.status_code == 200
    assert st.json()["new_status"] == "Crew Assigned"

    ov = client.patch(f"/api/clusters/{r1['cluster_id']}/override", json={
        "tier": "P0 - Major Crisis", "actor_id": "Supervisor", "reason": "School zone peak dismissal hours",
    })
    assert ov.status_code == 200

    # 5. Ticket lookup & audit logs
    tk = client.get(f"/api/tickets/{r1['record_id']}")
    assert tk.status_code == 200
    assert tk.json()["cluster_id"] == r1["cluster_id"]

    logs = client.get("/api/audit-logs").json()["logs"]
    actions = {l["action"] for l in logs}
    assert "unmerge_record" in actions
    assert "merge_clusters" in actions
    assert "priority_override" in actions

    # 6. Demo Reset deletes ONLY is_sample=false live rows, preserving all 600 seed rows
    rst = client.post("/api/demo/reset").json()
    assert rst["deleted_live_rows"] == 2
    assert rst["remaining_sample_rows"] == 600
    assert db.get_complaint_count() == 600


def test_ablation_and_threshold_sweep_endpoints(tmp_path):
    client, _ = _setup_isolated_client(tmp_path)
    abl = client.get("/api/model/ablation")
    assert abl.status_code == 200
    body = abl.json()
    assert body["heldout_count"] == 80
    assert len(body["engines"]) == 4

    swp = client.get("/api/evaluation/sweep")
    assert swp.status_code == 200
    assert len(swp.json()["points"]) == 10
