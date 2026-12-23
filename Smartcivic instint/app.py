"""
SmartCivic AI - Intelligent Public Grievance Management System.

Turning public complaints into actionable insights.

Two roles share one app:
  Citizen  submit a complaint, track it
  Officer  see duplicates grouped into incidents, review priority, act on them

The AI is real, not simulated: text similarity plus a civic concept layer plus
distance (see logic.py and concepts.py). Every number shown on screen comes from
that pipeline running on the data in smartcivic.db.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import concepts
import logic
import scoring
import store

DEFAULT_THRESHOLD = 0.55
LEVEL_COLORS = {"Critical": "#b3261e", "High": "#e8710a", "Medium": "#e0b000", "Low": "#2e7d32"}
STATUSES = ["Open", "In Progress", "Resolved"]

st.set_page_config(page_title="SmartCivic AI", page_icon="🏛️", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px;}
  h1, h2, h3 {color: #10284b;}
  div[data-testid="stMetricValue"] {color: #10284b; font-size: 1.6rem;}
  .badge {display:inline-block; padding:2px 9px; border-radius:11px; font-size:.78rem;
          font-weight:600; color:#fff;}
  .hero {background: linear-gradient(100deg,#10284b 0%,#125e6e 100%); color:#fff;
         padding:26px 30px; border-radius:16px;}
  .hero h1 {color:#fff; margin:0 0 6px 0;}
  .hero p {margin:0; opacity:.92;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- data access
@st.cache_resource
def get_conn():
    store.init()
    return store.connect()


def load(threshold: float):
    """Re-cluster only when the threshold actually changed."""
    conn = get_conn()
    key = round(float(threshold), 2)
    if st.session_state.get("_threshold") != key:
        store.recompute(conn, key)
        st.session_state["_threshold"] = key
    return conn, store.complaints_with_incident(conn), store.incidents_df(conn)


def after_write():
    st.session_state.pop("_threshold", None)
    st.rerun()


def badge(level: str) -> str:
    return f'<span class="badge" style="background:{LEVEL_COLORS.get(level, "#666")}">{level}</span>'


def sla_state(row) -> str:
    if row["status"] == "Resolved":
        return "Resolved"
    deadline = datetime.fromisoformat(row["sla_deadline"])
    if datetime.now() > deadline:
        return "Breached"
    hours = (deadline - datetime.now()).total_seconds() / 3600
    return f"{hours:.0f}h left"


# ----------------------------------------------------------------- chrome
with st.sidebar:
    st.markdown("### 🏛️ SmartCivic AI")
    st.caption("Turning public complaints into actionable insights")
    role = st.radio("I am a", ["Officer", "Citizen"], horizontal=True)

    if role == "Officer":
        page = st.radio("Page", [
            "Dashboard", "Incident clusters", "Complaints",
            "Priority review", "Map & analytics", "How it works",
        ], label_visibility="collapsed")
        threshold = st.slider(
            "Similarity threshold", 0.45, 0.70, DEFAULT_THRESHOLD, 0.01,
            help="Lower merges more complaints into one incident. Higher is stricter.")
        officer = st.text_input("Officer name", "Officer Rao")
    else:
        page = st.radio("Page", ["Submit a complaint", "My complaints"],
                        label_visibility="collapsed")
        officer = "citizen"
        threshold = DEFAULT_THRESHOLD

conn, complaints, incidents = load(threshold)


# ----------------------------------------------------------------- officer: dashboard
def officer_dashboard():
    st.markdown('<div class="hero"><h1>SmartCivic AI</h1>'
                '<p>Every complaint, grouped into the incident it belongs to.</p></div>',
                unsafe_allow_html=True)
    st.write("")

    total = len(complaints)
    n_inc = len(incidents)
    duplicates = total - n_inc
    crit = int((incidents["final_level"] == "Critical").sum())
    high = int((incidents["final_level"] == "High").sum())
    resolved = int((incidents["status"] == "Resolved").sum())
    breached = int(sum(1 for r in incidents.itertuples()
                       if sla_state(r._asdict()) == "Breached"))

    c = st.columns(4)
    c[0].metric("Complaints", f"{total:,}")
    c[1].metric("Incidents", f"{n_inc:,}")
    c[2].metric("Duplicate complaints", f"{duplicates:,}",
                help="Reports that describe an incident someone else already reported.")
    c[3].metric("Critical", f"{crit:,}")
    c = st.columns(4)
    c[0].metric("High priority", f"{high:,}")
    c[1].metric("Resolved", f"{resolved:,}")
    c[2].metric("SLA breached", f"{breached:,}")
    c[3].metric("Merge rate", f"{duplicates / total * 100:.0f}%" if total else "0%",
                help="Share of complaints absorbed into an existing incident.")

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Priority distribution")
        dist = incidents["final_level"].value_counts().reindex(
            ["Critical", "High", "Medium", "Low"]).fillna(0).reset_index()
        dist.columns = ["level", "incidents"]
        fig = px.bar(dist, x="level", y="incidents", color="level",
                     color_discrete_map=LEVEL_COLORS, height=280)
        fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Complaints by category")
        cat = complaints["category"].value_counts().reset_index()
        cat.columns = ["category", "complaints"]
        cat["category"] = cat["category"].str.replace("_", " ").str.title()
        fig = px.bar(cat, x="complaints", y="category", orientation="h", height=280,
                     color_discrete_sequence=["#125e6e"])
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Complaints over time")
    trend = (complaints.assign(day=complaints["created_at"].dt.date)
             .groupby("day").size().reset_index(name="complaints"))
    fig = px.line(trend, x="day", y="complaints", height=240)
    fig.update_traces(line_color="#10284b")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Most urgent incidents")
    show = incidents.head(10)[["incident_id", "title", "reports", "final_level",
                              "ai_score", "department", "status"]].copy()
    show["SLA"] = [sla_state(r._asdict()) for r in incidents.head(10).itertuples()]
    st.dataframe(show, width="stretch", hide_index=True)


# ----------------------------------------------------------------- officer: clusters
def officer_clusters():
    st.subheader("Incident clusters")
    st.caption("Complaints that describe the same real-world problem, grouped by the AI. "
               "Open one to read the reports it was built from.")

    min_size = st.slider("Show incidents with at least N reports", 1, 10, 2)
    only = st.multiselect("Priority", ["Critical", "High", "Medium", "Low"],
                          default=["Critical", "High", "Medium", "Low"])
    shown = incidents[(incidents["reports"] >= min_size) & (incidents["final_level"].isin(only))]
    st.caption(f"{len(shown)} incidents, {int(shown['reports'].sum())} complaints")

    for row in shown.head(40).itertuples():
        head = (f"{row.title}  ·  {row.reports} reports  ·  {row.final_level} "
                f"({row.final_score})  ·  {row.status}")
        with st.expander(head):
            st.markdown(f"**{row.incident_id}** · {row.area} · routed to {row.department} · "
                        f"SLA {sla_state(row._asdict())}")
            st.write(row.summary)
            members = store.incident_members(conn, row.incident_id)
            st.markdown(f"**{len(members)} supporting complaints** "
                        f"(similarity is the score that put each one here)")
            st.dataframe(
                members[["complaint_id", "similarity", "text", "area", "created_at", "status"]],
                width="stretch", hide_index=True)


# ----------------------------------------------------------------- officer: complaints
def officer_complaints():
    st.subheader("Complaint management")
    inc = incidents[["incident_id", "final_level", "ai_level", "department", "status"]].rename(
        columns={"final_level": "final_priority", "ai_level": "ai_priority",
                 "department": "assigned_department", "status": "incident_status"})
    view = complaints.merge(inc, on="incident_id", how="left")

    sizes = incidents.set_index("incident_id")["reports"].to_dict()
    view["similar_count"] = view["incident_id"].map(lambda i: max(sizes.get(i, 1) - 1, 0))

    f = st.columns(4)
    q = f[0].text_input("Search", "")
    cat = f[1].multiselect("Category", sorted(view["category"].unique()))
    lvl = f[2].multiselect("Priority", ["Critical", "High", "Medium", "Low"])
    area = f[3].multiselect("Area", sorted(view["area"].dropna().unique()))

    if q:
        view = view[view["text"].str.contains(q, case=False, na=False)]
    if cat:
        view = view[view["category"].isin(cat)]
    if lvl:
        view = view[view["final_priority"].isin(lvl)]
    if area:
        view = view[view["area"].isin(area)]

    st.caption(f"{len(view)} complaints")
    table = view[["complaint_id", "text", "category", "area", "created_at",
                  "similar_count", "incident_id", "ai_priority", "final_priority",
                  "status", "assigned_department"]].copy()
    table.columns = ["Complaint", "Description", "Category", "Area", "Submitted",
                     "Similar reports", "Incident", "AI priority", "Final priority",
                     "Status", "Department"]
    st.dataframe(table.sort_values("Submitted", ascending=False),
                 width="stretch", hide_index=True, height=520)


# ----------------------------------------------------------------- officer: priority review
def officer_priority():
    st.subheader("Priority review")
    st.caption("The AI recommends a priority and shows its working. An officer can override "
               "it, and both the recommendation and the override are kept.")

    if not len(incidents):
        st.info("No incidents yet.")
        return

    options = incidents["incident_id"].tolist()
    labels = {r.incident_id: f"{r.title} · {r.final_level} ({r.final_score}) · {r.reports} reports"
              for r in incidents.itertuples()}
    pick = st.selectbox("Incident", options, format_func=lambda i: labels.get(i, i))
    row = incidents[incidents["incident_id"] == pick].iloc[0]

    st.markdown(f"### {row['title']}")
    st.write(row["summary"])

    m = st.columns(4)
    m[0].metric("Severity", f"{row['severity']}/10")
    m[1].metric("Frequency", f"{row['frequency']}/10")
    m[2].metric("Urgency", f"{row['urgency']}/10")
    m[3].metric("Impact", f"{row['impact']}/10")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**How the score was built**")
        st.info(row["explanation"])
        st.markdown(
            f"**AI recommendation:** {badge(row['ai_level'])} {row['ai_score']}/10  \n"
            f"**Final priority:** {badge(row['final_level'])} {row['final_score']}/10",
            unsafe_allow_html=True)

    with right:
        st.markdown("**Override the priority**")
        with st.form("override"):
            level = st.selectbox("New priority", ["Critical", "High", "Medium", "Low"],
                                 index=["Critical", "High", "Medium", "Low"].index(row["final_level"]))
            score = st.number_input("New score", 1.0, 10.0, float(row["final_score"]), 0.1)
            reason = st.text_area("Reason (kept in the audit history)", height=90)
            if st.form_submit_button("Save override") and reason.strip():
                store.override_priority(conn, pick, level, float(score), reason.strip(), officer)
                after_write()

        st.markdown("**Assign and update**")
        with st.form("assign"):
            dept = st.selectbox("Department", sorted(set(scoring.DEPARTMENT.values())),
                                index=sorted(set(scoring.DEPARTMENT.values())).index(row["department"])
                                if row["department"] in scoring.DEPARTMENT.values() else 0)
            status = st.selectbox("Status", STATUSES,
                                  index=STATUSES.index(row["status"]) if row["status"] in STATUSES else 0)
            note = st.text_input("Note", "")
            if st.form_submit_button("Save"):
                if dept != row["department"]:
                    store.assign_department(conn, pick, dept, officer)
                if status != row["status"]:
                    store.set_status(conn, pick, status, officer, note)
                after_write()

    st.markdown("**Audit history**")
    hist = store.overrides(conn, pick)
    if len(hist):
        st.dataframe(hist[["created_at", "officer", "ai_level", "ai_score",
                           "new_level", "new_score", "reason"]],
                     width="stretch", hide_index=True)
    else:
        st.caption("No overrides. The AI recommendation stands.")

    st.markdown("**Timeline**")
    tl = store.updates(conn, pick)
    if len(tl):
        st.dataframe(tl[["ts", "actor", "action", "note"]], width="stretch", hide_index=True)
    else:
        st.caption("Nothing has happened on this incident yet.")


# ----------------------------------------------------------------- officer: map
def officer_map():
    st.subheader("Map and analytics")
    st.caption("Every incident at the place it was reported. Size is the number of reports.")

    lvl = st.multiselect("Priority", ["Critical", "High", "Medium", "Low"],
                         default=["Critical", "High", "Medium", "Low"])
    shown = incidents[incidents["final_level"].isin(lvl)]
    fig = px.scatter_map(
        shown, lat="lat", lon="lon", size="reports", color="final_level",
        color_discrete_map=LEVEL_COLORS, hover_name="title",
        hover_data={"reports": True, "ai_score": True, "area": True, "status": True},
        size_max=30, zoom=10.3, height=460, map_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=1.02, x=0))
    st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("**Complaints by area**")
        areas = complaints["area"].value_counts().head(10).reset_index()
        areas.columns = ["area", "complaints"]
        st.dataframe(areas, width="stretch", hide_index=True)
    with b:
        st.markdown("**Recurring problem locations**")
        rec = (incidents.groupby("area")
               .agg(incidents=("incident_id", "count"), reports=("reports", "sum"))
               .sort_values("reports", ascending=False).head(10).reset_index())
        st.dataframe(rec, width="stretch", hide_index=True)

    st.markdown("**Numbers**")
    total = len(complaints)
    resolved = incidents[incidents["status"] == "Resolved"]
    if len(resolved) and resolved["resolved_at"].notna().any():
        started = complaints.groupby("incident_id")["created_at"].min()
        durs = []
        for r in resolved.itertuples():
            if r.resolved_at and r.incident_id in started.index:
                durs.append((datetime.fromisoformat(r.resolved_at)
                             - started[r.incident_id]).total_seconds() / 3600)
        avg = f"{np.mean(durs):.1f} hours" if durs else "no resolved incidents yet"
    else:
        avg = "no resolved incidents yet"
    k = st.columns(3)
    k[0].metric("Duplicate complaint rate",
                f"{(total - len(incidents)) / total * 100:.0f}%" if total else "0%")
    k[1].metric("Average resolution time", avg)
    k[2].metric("Incidents per area",
                f"{len(incidents) / complaints['area'].nunique():.1f}" if total else "0")


# ----------------------------------------------------------------- officer: how it works
def officer_how():
    st.subheader("How it works")
    st.markdown("""
**The pipeline, in order**

1. A complaint arrives from the citizen page and is stored in the database.
2. Its text is vectorised: word frequencies (TF-IDF over words and word pairs).
3. A concept layer tags what it is about, so "taps are dry" and "water supply stopped"
   land on the same concept even with no shared words (see `concepts.py`).
4. Its similarity to every existing complaint is the blend of three signals: word
   overlap, concept overlap, and physical distance.
5. Complaints above the threshold are grouped by average-linkage clustering into one
   incident.
6. Each incident is scored on four factors and given a priority, a department and an
   SLA (see `scoring.py`).
7. Officers review, override and act. Both the AI recommendation and the override are
   stored, so nothing is silently rewritten.

**Why three signals.** Words alone miss differently worded reports of the same problem.
Meaning alone merges a pothole on one road with a pothole on another. Distance alone
merges unrelated problems on the same street. Each covers what the others cannot.

**The priority formula** (from the problem statement):

`Priority = 0.4 x Severity + 0.2 x Frequency + 0.2 x Urgency + 0.2 x Impact`

Severity carries the most weight, so volume alone cannot make a minor complaint
Critical: if severity is 3 or below, the score is capped at 7.9.
""")

    st.markdown("**Measured accuracy on the sample data**")
    df = complaints.copy()
    df["incident_id"] = df["incident_id_truth"]  # ground truth, for measurement only
    matrix = logic.vectorise(df["text"])
    sim = logic.similarity(df, matrix)
    labels = logic.cluster(sim, threshold)
    m = logic.evaluate(df, labels)
    k = st.columns(4)
    k[0].metric("Duplicate precision", f"{m['precision']:.2f}")
    k[1].metric("Recall", f"{m['recall']:.2f}")
    k[2].metric("F1", f"{m['f1']:.2f}")
    k[3].metric("Cluster purity", f"{m['purity']:.2f}")

    rows = []
    for t in np.arange(0.45, 0.71, 0.05):
        e = logic.evaluate(df, logic.cluster(sim, round(float(t), 2)))
        rows.append({"threshold": round(float(t), 2), **e})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Measured against the ground truth in the generated sample data, not on "
               "real complaints, so read these as a benchmark of the method, not a claim "
               "about a live city.")

    st.markdown("""
**Where it fails, on the record**

- Recall is about 0.78: some differently worded reports of the same incident still are
  not grouped. The concept layer is hand-built for civic language, so an unusual phrasing
  can fall outside it.
- A fixed pothole and a new pothole at the same spot look identical, because there is no
  status field in the complaint text.
- The sample data is generated, so the numbers are honest about the method and not about
  a real city.

**Next steps:** sentence embeddings in place of TF-IDF, a duplicate-resolution state per
complaint, and a feedback loop where officer overrides retrain the threshold.
""")


# ----------------------------------------------------------------- citizen pages
def citizen_signin():
    with st.form("signin"):
        name = st.text_input("Your name", "")
        phone = st.text_input("Phone number", "")
        if st.form_submit_button("Continue") and name.strip():
            st.session_state["citizen"] = {"name": name.strip(), "phone": phone.strip()}
            st.rerun()


def citizen_submit():
    if "citizen" not in st.session_state:
        st.subheader("Sign in to submit a complaint")
        st.caption("Demo sign-in: a name is enough. The production build uses Supabase Auth.")
        citizen_signin()
        return

    who = st.session_state["citizen"]
    st.subheader(f"Submit a complaint, {who['name']}")
    st.caption("Describe the problem in your own words. If someone else already reported "
               "it, the system will add yours to their incident.")

    with st.form("complaint"):
        text = st.text_area("What is the problem?", height=110,
                            placeholder="No water in our street since yesterday morning.")
        c = st.columns(2)
        category = c[0].selectbox("Category", sorted(scoring.SEVERITY.keys()),
                                  format_func=lambda s: s.replace("_", " ").title())
        area = c[1].selectbox("Area", sorted(complaints["area"].dropna().unique()))
        c = st.columns(2)
        ward = c[0].text_input("Ward", "")
        district = c[1].text_input("District", "Bengaluru Urban")
        image = st.file_uploader("Photo (optional)", type=["png", "jpg", "jpeg"])
        submitted = st.form_submit_button("Submit complaint")

    if submitted:
        if len(text.strip()) < 10:
            st.error("Please describe the problem in a sentence or two.")
            return
        image_name = None
        if image is not None:
            os.makedirs("uploads", exist_ok=True)
            image_name = f"{datetime.now():%Y%m%d%H%M%S}_{image.name}"
            with open(os.path.join("uploads", image_name), "wb") as f:
                f.write(image.getbuffer())
        lat = float(complaints.loc[complaints["area"] == area, "lat"].mean())
        lon = float(complaints.loc[complaints["area"] == area, "lon"].mean())
        result = store.add_complaint(conn, text.strip(), category, area, ward or None,
                                     district or None, lat, lon,
                                     submitted_by=who["name"], image_name=image_name,
                                     threshold=threshold)
        st.session_state["last_submission"] = result
        st.session_state.pop("_threshold", None)
        st.rerun()

    result = st.session_state.get("last_submission")
    if result:
        st.success(f"Complaint {result['complaint_id']} saved.")
        st.write(f"Concept detected: **{concepts.describe(st.session_state.get('last_text', ''))}**"
                 if False else "")
        inc = incidents[incidents["incident_id"].str.contains(
            result["complaint_id"].replace("C", ""), regex=False)]
        st.write(f"Best match in the existing data: similarity "
                 f"**{result['similarity']:.2f}** against *{result['closest_complaint']}*")
        st.caption("Anything at or above the threshold joins that incident; below it, the "
                   "complaint opens a new incident of its own.")


def citizen_mine():
    if "citizen" not in st.session_state:
        st.subheader("Sign in to see your complaints")
        citizen_signin()
        return
    who = st.session_state["citizen"]
    mine = complaints[complaints["submitted_by"] == who["name"]]
    st.subheader(f"Your complaints, {who['name']}")
    if not len(mine):
        st.info("Nothing submitted yet.")
        return
    view = mine.merge(
        incidents[["incident_id", "title", "final_level", "status"]].rename(
            columns={"status": "incident_status"}), on="incident_id", how="left")
    st.dataframe(view[["complaint_id", "text", "category", "area", "created_at",
                       "title", "final_level", "incident_status"]],
                 width="stretch", hide_index=True)
    st.caption("Status follows the incident your complaint belongs to.")


# ----------------------------------------------------------------- route
if role == "Officer":
    {"Dashboard": officer_dashboard,
     "Incident clusters": officer_clusters,
     "Complaints": officer_complaints,
     "Priority review": officer_priority,
     "Map & analytics": officer_map,
     "How it works": officer_how}[page]()
else:
    {"Submit a complaint": citizen_submit, "My complaints": citizen_mine}[page]()
