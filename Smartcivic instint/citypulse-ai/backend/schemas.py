"""CityPulse AI — Pydantic v2 Request/Response Contracts."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PriorityBreakdown(BaseModel):
    freq_norm: float = 0.0
    geo_density: float = 0.0
    eff_severity: float = 0.0
    location_risk: float = 0.0
    age_boost: float = 0.0
    reason: str = ""


class SupportingRecord(BaseModel):
    record_id: str
    officer_id: str = "Citizen Portal"
    caller_id: str = "ANON"
    raw_text: str
    display_text: str
    created_at: str
    lat: float
    lon: float
    location_unverified: bool = False
    category: str = "general"
    sim_score: float = 1.0
    bm25_score: float = 0.0
    cross_enc_score: Optional[float] = None
    dist_m: float = 0.0
    threshold_margin: float = 0.0
    gps_margin_m: float = 0.0
    flip_reason: str = ""
    is_sample: bool = False
    match_feedback: Optional[str] = None
    needs_clarification: bool = False
    sub_issues: List[str] = Field(default_factory=list)


class ClusterContract(BaseModel):
    cluster_id: str
    title: str
    category: str
    track: str
    tier: str
    status: str
    parent_cluster_id: Optional[str] = None
    relation_type: str = "root_cause"
    linked_symptom_ids: List[str] = Field(default_factory=list)
    is_sample: bool = True
    call_count: int
    frequency_tier: str
    severity_score: float
    priority_score: float
    center_lat: float
    center_lon: float
    spatial_spread_m: float = 0.0
    burst_rate_per_hour: float = 0.0
    confidence_margin: float = 0.0
    priority_breakdown: PriorityBreakdown
    officers_involved: List[str] = Field(default_factory=list)
    supporting_records: List[SupportingRecord] = Field(default_factory=list)
    sla_label: str = ""
    manual_override_reason: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


class ComplaintCreateRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    landmark: Optional[str] = None
    officer_id: str = Field(default="Citizen Portal", max_length=64)
    caller_id: str = Field(default="CALL-LIVE", max_length=64)
    timestamp: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.30, le=0.98)
    radius_m: Optional[float] = Field(default=None, ge=50.0, le=5000.0)


class ComplaintIntakeResponse(BaseModel):
    record_id: str
    cluster_id: str
    is_new_cluster: bool
    cluster_title: str
    category: str
    track: str
    tier: str
    call_count: int
    sla_label: str
    display_text: str
    location_unverified: bool
    resolved_landmark: Optional[str] = None
    needs_clarification: bool = False
    sub_issues: List[str] = Field(default_factory=list)
    rate_limited: bool = False
    sim_score: float
    bm25_score: float
    cross_enc_score: Optional[float] = None
    dist_m: float
    threshold_margin: float
    gps_margin_m: float
    flip_reason: str
    confidence_margin: float
    parent_cluster_id: Optional[str] = None
    officers_involved: List[str] = Field(default_factory=list)
    active_model_version: str = "v1"


class ReclusterRequest(BaseModel):
    similarity_threshold: float = Field(default=0.62, ge=0.35, le=0.95)
    radius_m: float = Field(default=350.0, ge=50.0, le=2000.0)
    acute_window_hours: float = Field(default=6.0, ge=0.5, le=72.0)


class MergeClustersRequest(BaseModel):
    source_cluster_id: str
    target_cluster_id: str
    actor_id: str = "Officer A"
    reason: str = "Confirmed same physical incident"


class UnmergeRecordRequest(BaseModel):
    record_id: str
    actor_id: str = "Officer A"
    reason: str = "Distinct physical incident"


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(Open|Crew Assigned|Resolved|Reopened)$")
    actor_id: str = "Dispatcher"
    reason: str = ""


class PriorityOverrideRequest(BaseModel):
    tier: str = Field(..., min_length=2, max_length=64)
    severity_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    actor_id: str = "Supervisor"
    reason: str = Field(..., min_length=5, max_length=500)


class PairFeedbackRequest(BaseModel):
    rec_a: str
    rec_b: str
    label: int = Field(..., ge=0, le=1)
    source: str = "active_learning"
    actor_id: str = "Officer A"
    notes: Optional[str] = None


class AuditLogEntry(BaseModel):
    id: int
    actor_role: str
    actor_id: str
    action: str
    cluster_id: Optional[str] = None
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    reason: Optional[str] = None
    timestamp: str


class ModelVersionEntry(BaseModel):
    version: str
    decision_threshold: float
    heldout_f1: float
    bcubed_f1: float
    purity: float
    ari: float
    p0_recall: float
    status: str
    training_count: int
    created_at: str
    weights: Dict[str, Any] = Field(default_factory=dict)
