import copy
import io
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. MONEY & DETERMINISTIC HELPER FUNCTIONS (INTEGER CENTS / DECIMAL)
# ==============================================================================


def to_cents(amount: float | int | str | Decimal) -> int:
    """Convert a dollar figure to exact integer cents using ROUND_HALF_UP."""
    d = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(d * 100)


def cents_to_dollars(cents: int) -> float:
    """Convert integer cents to a 2-decimal float for display/charts."""
    return float((Decimal(cents) / Decimal(100)).quantize(Decimal("0.01")))


def fmt_usd(cents: int) -> str:
    """Format integer cents cleanly as USD."""
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    dollars = abs_cents // 100
    rem = abs_cents % 100
    return f"{sign}${dollars:,}.{rem:02d}"


# ==============================================================================
# 2. NUR-2 BASELINE STATE & CONSTANTS (HANDBOOK PAGES 27, 83-87)
# ==============================================================================

PATHWAY_META = {
    "pathway_id": "NUR-2",
    "course": "Precalculus",
    "career": "Healthcare / Nursing",
    "business_name": "Nurse-Led Health Education Simulation",
    "primary_offering": "General Wellness Education Workshop",
    "secondary_offerings": [
        "Caregiver Information Session",
        "First-Aid Awareness Demonstration",
    ],
    "notice": (
        "SIMULATION ONLY: Fictional nonclinical general health education. "
        "No medical diagnosis, treatment, or real patient/student data."
    ),
}

MONTHLY_FIXTURE_CSV = """month,requested,capacity_override,ad_cost
2027-01,80,60,0
2027-02,88,60,100
2027-03,72,45,0
"""


def default_state(team_id: str = "TEAM-NUR2") -> Dict[str, Any]:
    """Return a clean baseline snapshot matching NUR-2 handbook defaults."""
    return {
        "team_id": team_id,
        "course": "Precalculus",
        "pathway_id": "NUR-2",
        "snapshot_id": "SNAP-000",
        "state_version": 1,
        "simulation_date": "2026-12-31",
        "base_period": "month",
        "working_days": 20,
        "currency": "USD",
        "random_seed": 2027,
        "selected_level": "Advanced",
        "teacher_approved_level": "Advanced",
        "level_by_skill": {
            "Rational Average Cost A(s)": "Foundation",
            "Composed Price-Demand-Profit P(p)": "Applied",
            "Seasonal Trigonometric Demand D(t)": "Advanced",
        },
        "startup": {
            "owner_contribution_cents": to_cents(6000),
            "equipment_assets_cents": to_cents(1500),
            "pre_opening_expense_cents": to_cents(500),
            "opening_inventory_cents": 0,
            "post_startup_cash_cents": to_cents(4000),
            "loan_balance_cents": 0,
        },
        "cash_cents": to_cents(4000),
        "equipment_cents": to_cents(1500),
        "loan_debt_cents": 0,
        "retained_earnings_cents": to_cents(-500),
        "params": {
            "base_price_cents": to_cents(25),
            "D0": 80,
            "staff_hours": 30.0,
            "hours_per_unit": 0.5,
            "venue_seats": 60,
            "no_show_rate": 0.0,
            "satisfaction_mean": 4.0,
            "seasonal_amplitude": 0.20,
        },
        "variable_cost_lines_cents": {
            "educator_delivery": to_cents(2.00),
            "materials": to_cents(2.00),
            "cleaning_consumables": to_cents(1.00),
        },
        "fixed_cost_lines_cents": {
            "venue": to_cents(250.00),
            "scheduling_software": to_cents(100.00),
            "accessibility_support": to_cents(200.00),
            "admin_insurance_assumption": to_cents(150.00),
        },
        "ledger": [],
        "executed_run_ids": [],
        "pending_recommendations": [],
        "decisions": [],
        "assumptions": [
            "Fictional nonclinical health education workshop seats ($25 baseline).",
            "Revenue and per-seat variable costs recognize only on attended seats.",
            "Startup equipment ($1,500) is capitalized, not expensed again.",
            "Borrowing, interest, refunds, depreciation, and sales tax are $0 at baseline.",
        ],
    }


# ==============================================================================
# 3. CORE NUR-2 SIMULATION & ACCOUNTING ENGINE
# ==============================================================================


def compute_normal_capacity(params: Dict[str, Any]) -> Tuple[int, int, int]:
    """Return (educator_capacity, venue_capacity, binding_capacity)."""
    if params["hours_per_unit"] <= 0:
        educator_cap = 0
    else:
        educator_cap = math.floor(params["staff_hours"] / params["hours_per_unit"])
    venue_cap = int(params["venue_seats"])
    return educator_cap, venue_cap, max(0, min(educator_cap, venue_cap))


def variable_unit_cost_cents(state: Dict[str, Any]) -> int:
    return sum(int(v) for v in state["variable_cost_lines_cents"].values())


def fixed_monthly_cost_cents(state: Dict[str, Any]) -> int:
    return sum(int(v) for v in state["fixed_cost_lines_cents"].values())


def simulate_period(
    state: Dict[str, Any],
    *,
    month_label: str,
    requested: int,
    run_id: str,
    ad_cost_cents: int = 0,
    capacity_override: Optional[int] = None,
    refund_cents: int = 0,
    new_loan_cents: int = 0,
    loan_principal_repaid_cents: int = 0,
    interest_expense_cents: int = 0,
    additional_capex_cents: int = 0,
    new_owner_cash_cents: int = 0,
    commit: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    if run_id in state["executed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected; no transaction recorded.", {}

    if requested < 0 or ad_cost_cents < 0 or refund_cents < 0:
        return False, "Negative demand, ad cost, or refund rejected.", {}

    params = state["params"]
    price_cents = int(params["base_price_cents"])
    no_show_rate = float(params["no_show_rate"])
    if not (0.0 <= no_show_rate <= 1.0):
        return False, "no_show_rate must be in [0, 1].", {}

    educator_cap, venue_cap, derived_cap = compute_normal_capacity(params)
    mode = "FIXTURE_OVERRIDE" if capacity_override is not None else "NORMAL"
    effective_capacity = int(capacity_override) if capacity_override is not None else derived_cap

    booked = min(int(requested), effective_capacity)
    attended = math.floor(booked * (1.0 - no_show_rate))
    sold = attended
    unserved_demand = max(0, int(requested) - booked)
    no_show_units = max(0, booked - attended)

    v_unit_cents = variable_unit_cost_cents(state)
    f_month_cents = fixed_monthly_cost_cents(state)

    gross_revenue_cents = price_cents * sold
    net_revenue_cents = gross_revenue_cents - int(refund_cents)
    variable_expense_cents = v_unit_cents * sold
    total_operating_expense_cents = (
        variable_expense_cents + f_month_cents + int(ad_cost_cents)
    )
    operating_profit_cents = net_revenue_cents - total_operating_expense_cents
    net_profit_cents = operating_profit_cents - int(interest_expense_cents)

    opening_cash_cents = int(state["cash_cents"])
    closing_cash_cents = (
        opening_cash_cents
        + net_revenue_cents
        - variable_expense_cents
        - f_month_cents
        - int(ad_cost_cents)
        - int(interest_expense_cents)
        - int(loan_principal_repaid_cents)
        - int(additional_capex_cents)
        + int(new_owner_cash_cents)
        + int(new_loan_cents)
    )

    record = {
        "run_id": run_id,
        "month": month_label,
        "mode": mode,
        "state_version_before": state["state_version"],
        "state_version_after": state["state_version"] + 1,
        "requested": int(requested),
        "derived_capacity": derived_cap,
        "effective_capacity": effective_capacity,
        "booked": booked,
        "no_show_units": no_show_units,
        "sold": sold,
        "unserved_demand": unserved_demand,
        "price_cents": price_cents,
        "gross_revenue_cents": gross_revenue_cents,
        "refund_cents": int(refund_cents),
        "net_revenue_cents": net_revenue_cents,
        "variable_expense_cents": variable_expense_cents,
        "fixed_expense_cents": f_month_cents,
        "marketing_expense_cents": int(ad_cost_cents),
        "total_operating_expense_cents": total_operating_expense_cents,
        "interest_expense_cents": int(interest_expense_cents),
        "operating_profit_cents": operating_profit_cents,
        "net_profit_cents": net_profit_cents,
        "new_loan_cents": int(new_loan_cents),
        "loan_principal_repaid_cents": int(loan_principal_repaid_cents),
        "additional_capex_cents": int(additional_capex_cents),
        "new_owner_cash_cents": int(new_owner_cash_cents),
        "opening_cash_cents": opening_cash_cents,
        "closing_cash_cents": closing_cash_cents,
    }

    if commit:
        state["cash_cents"] = closing_cash_cents
        state["equipment_cents"] += int(additional_capex_cents)
        state["loan_debt_cents"] += int(new_loan_cents) - int(loan_principal_repaid_cents)
        state["retained_earnings_cents"] += net_profit_cents
        state["startup"]["owner_contribution_cents"] += int(new_owner_cash_cents)
        state["state_version"] += 1
        state["simulation_date"] = f"{month_label}-28"
        state["snapshot_id"] = f"SNAP-{state['state_version']:03d}"
        state["ledger"].append(record)
        state["executed_run_ids"].append(run_id)

    return True, f"Recorded {month_label} ({mode}) as state v{record['state_version_after']}.", record


def import_snapshot_json(
    current_state: Dict[str, Any], raw_json: str
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        incoming = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON syntax: {exc}", None

    required_keys = {
        "team_id",
        "course",
        "pathway_id",
        "snapshot_id",
        "state_version",
        "cash_cents",
        "params",
        "variable_cost_lines_cents",
        "fixed_cost_lines_cents",
        "ledger",
    }
    missing = required_keys - set(incoming.keys())
    if missing:
        return False, f"Missing required snapshot fields: {sorted(missing)}", None

    if incoming["team_id"] != current_state["team_id"]:
        return (
            False,
            f"Team mismatch: expected '{current_state['team_id']}', got '{incoming['team_id']}'.",
            None,
        )

    if incoming["pathway_id"] != "NUR-2":
        return False, f"Wrong pathway_id '{incoming['pathway_id']}'; expected 'NUR-2'.", None

    if int(incoming["state_version"]) < int(current_state["state_version"]):
        return (
            False,
            f"Stale state_version v{incoming['state_version']} rejected (current is v{current_state['state_version']}).",
            None,
        )

    return True, f"Restored snapshot {incoming['snapshot_id']} (v{incoming['state_version']}).", incoming


def validate_recommendation_payload(
    current_state: Dict[str, Any], raw_json: str
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        rec = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}", None

    if rec.get("team_id") != current_state["team_id"]:
        return False, "Rejected: team_id does not match current business.", None

    if int(rec.get("state_version", -1)) != int(current_state["state_version"]):
        return (
            False,
            f"Rejected stale/mismatched recommendation (v{rec.get('state_version')}); current state is v{current_state['state_version']}.",
            None,
        )

    rec["approval_status"] = "pending"
    return True, "Recommendation imported with approval_status=pending.", rec


# ==============================================================================
# 4. PRECALCULUS MATHEMATICAL MODELS (FOUNDATION / APPLIED / ADVANCED)
# ==============================================================================


def precalc_average_cost(s: float, fixed_dollars: float, var_dollars: float) -> Optional[float]:
    if s <= 0:
        return None
    return (fixed_dollars / s) + var_dollars


def precalc_composed_profit(
    p: float,
    D0: int,
    p0: float,
    capacity: int,
    fixed_dollars: float,
    var_dollars: float,
) -> Dict[str, float]:
    q = max(0.0, 2.0 * D0 - (D0 / p0) * p)
    s_cont = min(float(capacity), q)
    s_int = math.floor(s_cont)

    rev_cont = p * s_cont
    cost_cont = fixed_dollars + var_dollars * s_cont
    prof_cont = rev_cont - cost_cont

    rev_int = p * s_int
    cost_int = fixed_dollars + var_dollars * s_int
    prof_int = rev_int - cost_int

    return {
        "price": p,
        "demand_q": q,
        "sales_cont": s_cont,
        "sales_int": s_int,
        "rev_cont": rev_cont,
        "cost_cont": cost_cont,
        "prof_cont": prof_cont,
        "rev_int": rev_int,
        "cost_int": cost_int,
        "prof_int": prof_int,
    }


def precalc_seasonal_demand(
    t: int, D0: int, amplitude: float, capacity: int
) -> Dict[str, float]:
    raw_demand = D0 * (1.0 + amplitude * math.sin(2.0 * math.pi * (t - 1) / 12.0))
    int_demand = math.floor(raw_demand + 1e-9)
    realized_cont = min(float(capacity), raw_demand)
    realized_int = min(int(capacity), int_demand)
    return {
        "month_index_t": t,
        "unclipped_demand_cont": raw_demand,
        "unclipped_demand_int": int_demand,
        "realized_sales_cont": realized_cont,
        "realized_sales_int": realized_int,
        "unserved_int": max(0, int_demand - realized_int),
    }


# ==============================================================================
# 5. STREAMLIT USER INTERFACE (STAGE 1 COMPLETE + STAGE 2-4 PLACEHOLDERS)
# ==============================================================================


def init_session():
    if "cvl_state" not in st.session_state:
        st.session_state["cvl_state"] = default_state()


def render_sidebar(state: Dict[str, Any]):
    st.sidebar.title("Career Venture Lab")
    st.sidebar.caption(f"{PATHWAY_META['pathway_id']} | {PATHWAY_META['course']}")
    st.sidebar.info(PATHWAY_META["notice"])

    st.sidebar.subheader("Active Snapshot")
    st.sidebar.write(f"**Team ID:** `{state['team_id']}`")
    st.sidebar.write(f"**Snapshot:** `{state['snapshot_id']}` (v{state['state_version']})")
    st.sidebar.write(f"**Date:** `{state['simulation_date']}`")
    st.sidebar.write(f"**Approved Level:** `{state['selected_level']}`")

    st.sidebar.divider()
    st.sidebar.subheader("Durable State (JSON)")

    snapshot_str = json.dumps(state, indent=2)
    st.sidebar.download_button(
        label="Export Snapshot JSON",
        data=snapshot_str,
        file_name=f"{state['team_id']}_{state['snapshot_id']}_v{state['state_version']}.json",
        mime="application/json",
        use_container_width=True,
    )

    uploaded = st.sidebar.file_uploader("Restore Snapshot JSON", type=["json"])
    if uploaded is not None:
        if st.sidebar.button("Validate & Load Snapshot", use_container_width=True):
            ok, msg, loaded = import_snapshot_json(state, uploaded.read().decode("utf-8"))
            if ok and loaded is not None:
                st.session_state["cvl_state"] = loaded
                st.sidebar.success(msg)
                st.rerun()
            else:
                st.sidebar.error(msg)

    if st.sidebar.button("Reset to Opening Baseline", use_container_width=True):
        team_keep = state["team_id"]
        st.session_state["cvl_state"] = default_state(team_id=team_keep)
        st.sidebar.warning("Reset to post-startup baseline ($4,000 cash, v1).")
        st.rerun()


def render_overview(state: Dict[str, Any]):
    st.header(f"{PATHWAY_META['business_name']} ({PATHWAY_META['pathway_id']})")
    st.caption(
        "Stage 1 Build: Inputs, Precalculus Models, Deterministic Ledger, Save/Restore & Fixture Tests"
    )

    ed_cap, ven_cap, bind_cap = compute_normal_capacity(state["params"])
    v_unit = variable_unit_cost_cents(state)
    f_month = fixed_monthly_cost_cents(state)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Cash", fmt_usd(state["cash_cents"]))
    c2.metric("Derived Monthly Capacity", f"{bind_cap} seats", f"Staff: {ed_cap} | Venue: {ven_cap}")
    c3.metric("Unit Price / Var Cost", f"{fmt_usd(state['params']['base_price_cents'])} / {fmt_usd(v_unit)}")
    c4.metric("Monthly Fixed Cost", fmt_usd(f_month), f"Ledger Runs: {len(state['ledger'])}")

    with st.container(border=True):
        st.subheader("Math Skills & Challenge Level Panel (Persistent Overview)")
        col_a, col_b, col_c = st.columns(3)
        col_a.write(f"**Course:** {state['course']}")
        col_b.write(f"**Active Level:** {state['selected_level']}")
        col_c.write(f"**Primary Offering:** {PATHWAY_META['primary_offering']}")

        st.markdown(
            """
- **Foundation (`A(s) = F/s + v`):** Rational average cost per attended seat on $0 < s \le \text{capacity}$. Vertical asymptote $s=0$ (undefined); horizontal asymptote $y=v$.
- **Applied (`P(p) = R(p) - C(s(p))`):** Piece-wise composition of linear demand $q(p) = \max(0, 2D_0 - (D_0/p_0)p)$ with capacity cap $s(p) = \min(\text{capacity}, q(p))$.
- **Advanced (`D(t) = D_0(1 + 0.20\sin(2\pi(t-1)/12))`):** 12-month seasonal demand model clipped at capacity (`t=4` peak $1.2D_0$; `t=10` trough $0.8D_0$).
            """
        )

    st.subheader("Balance Check (Simplified Accrual Baseline)")
    assets = state["cash_cents"] + state["equipment_cents"]
    liab_eq = (
        state["loan_debt_cents"]
        + state["startup"]["owner_contribution_cents"]
        + state["retained_earnings_cents"]
    )
    b1, b2, b3 = st.columns(3)
    b1.metric("Total Assets (Cash + Equipment)", fmt_usd(assets))
    b2.metric("Debt + Owner Equity + Retained Earnings", fmt_usd(liab_eq))
    b3.metric("Reconciliation Difference", fmt_usd(assets - liab_eq))


def render_inputs_and_ledger(state: Dict[str, Any]):
    st.header("Inputs, Startup Balances & Simulation Ledger")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Operational & Capacity Parameters")
        new_team = st.text_input("Team ID", value=state["team_id"])
        p0_dollars = st.number_input(
            "Base Price per Seat ($)", min_value=1.0, value=cents_to_dollars(state["params"]["base_price_cents"]), step=1.0
        )
        d0_val = st.number_input("Baseline Monthly Demand D0 (seats)", min_value=0, value=int(state["params"]["D0"]), step=1)
        staff_hrs = st.number_input("Educator Staff Hours / Month", min_value=0.0, value=float(state["params"]["staff_hours"]), step=1.0)
        hrs_unit = st.number_input("Hours per Workshop Seat", min_value=0.1, value=float(state["params"]["hours_per_unit"]), step=0.1)
        venue_sts = st.number_input("Venue Seat Capacity / Month", min_value=0, value=int(state["params"]["venue_seats"]), step=1)
        no_show = st.slider("No-Show Rate [0, 1]", min_value=0.0, max_value=1.0, value=float(state["params"]["no_show_rate"]), step=0.05)

        if st.button("Save Operational Parameters"):
            state["team_id"] = new_team.strip() or state["team_id"]
            state["params"]["base_price_cents"] = to_cents(p0_dollars)
            state["params"]["D0"] = int(d0_val)
            state["params"]["staff_hours"] = float(staff_hrs)
            state["params"]["hours_per_unit"] = float(hrs_unit)
            state["params"]["venue_seats"] = int(venue_sts)
            state["params"]["no_show_rate"] = float(no_show)
            st.success("Operational parameters updated (no ledger transactions created).")
            st.rerun()

    with col2:
        st.subheader("2. Editable Cost Lines")
        st.markdown("**Per-Attended-Seat Variable Costs**")
        v_updates = {}
        for k, cents_val in state["variable_cost_lines_cents"].items():
            v_updates[k] = to_cents(
                st.number_input(f"Var: {k} ($/seat)", min_value=0.0, value=cents_to_dollars(cents_val), step=0.25)
            )

        st.markdown("**Monthly Fixed Costs**")
        f_updates = {}
        for k, cents_val in state["fixed_cost_lines_cents"].items():
            f_updates[k] = to_cents(
                st.number_input(f"Fixed: {k} ($/month)", min_value=0.0, value=cents_to_dollars(cents_val), step=10.0)
            )

        if st.button("Save Cost Lines"):
            state["variable_cost_lines_cents"] = v_updates
            state["fixed_cost_lines_cents"] = f_updates
            st.success(
                f"Saved: Variable = {fmt_usd(variable_unit_cost_cents(state))}/seat, "
                f"Fixed = {fmt_usd(fixed_monthly_cost_cents(state))}/month."
            )
            st.rerun()

    st.divider()
    st.subheader("3. Advance Simulation (Normal Mode — Derives Capacity from Resources)")
    with st.form("advance_month_form"):
        fc1, fc2, fc3, fc4 = st.columns(4)
        month_str = fc1.text_input("Period (YYYY-MM)", value=f"2027-{len(state['ledger']) + 1:02d}")
        req_units = fc2.number_input("Requested Seats", min_value=0, value=int(state["params"]["D0"]), step=1)
        ad_dollars = fc3.number_input("Approved Campaign Spend ($)", min_value=0.0, value=0.0, step=25.0)
        run_id_input = fc4.text_input("Unique Run ID", value=f"RUN-{len(state['ledger']) + 1:03d}")

        with st.expander("Optional Financing / Capex / Refund Events (Baseline = $0)"):
            oc1, oc2, oc3, oc4 = st.columns(4)
            loan_in = oc1.number_input("New Loan Received ($)", min_value=0.0, value=0.0, step=100.0)
            prin_paid = oc2.number_input("Loan Principal Repaid ($)", min_value=0.0, value=0.0, step=50.0)
            int_paid = oc3.number_input("Interest Expense ($)", min_value=0.0, value=0.0, step=10.0)
            capex_in = oc4.number_input("Additional Equipment Capex ($)", min_value=0.0, value=0.0, step=100.0)

        submitted = st.form_submit_button("Approve & Advance One Month")
        if submitted:
            ok, msg, _ = simulate_period(
                state,
                month_label=month_str.strip(),
                requested=int(req_units),
                run_id=run_id_input.strip(),
                ad_cost_cents=to_cents(ad_dollars),
                new_loan_cents=to_cents(loan_in),
                loan_principal_repaid_cents=to_cents(prin_paid),
                interest_expense_cents=to_cents(int_paid),
                additional_capex_cents=to_cents(capex_in),
                commit=True,
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    st.subheader("Dated Event Ledger (Actual Simulated Transactions)")
    if not state["ledger"]:
        st.info("No simulated months committed yet. Advance a month above or run the fixture test tab.")
    else:
        df_led = pd.DataFrame(state["ledger"])
        display_df = pd.DataFrame(
            {
                "Run ID": df_led["run_id"],
                "Month": df_led["month"],
                "Mode": df_led["mode"],
                "Requested": df_led["requested"],
                "Capacity": df_led["effective_capacity"],
                "Booked": df_led["booked"],
                "Sold (Attended)": df_led["sold"],
                "Unserved": df_led["unserved_demand"],
                "Net Revenue ($)": df_led["net_revenue_cents"].apply(cents_to_dollars),
                "Operating Exp ($)": df_led["total_operating_expense_cents"].apply(cents_to_dollars),
                "Operating Profit ($)": df_led["operating_profit_cents"].apply(cents_to_dollars),
                "Closing Cash ($)": df_led["closing_cash_cents"].apply(cents_to_dollars),
            }
        )
        st.dataframe(display_df, use_container_width=True)
        st.download_button(
            "Download Ledger CSV",
            data=display_df.to_csv(index=False),
            file_name=f"{state['team_id']}_ledger_v{state['state_version']}.csv",
            mime="text/csv",
        )


def render_precalculus_panel(state: Dict[str, Any]):
    st.header("Precalculus Analysis Panel (Foundation / Applied / Advanced)")

    level = st.radio(
        "Select Precalculus Challenge Mode (Teacher Approval Required to Advance Level):",
        ["Foundation", "Applied", "Advanced"],
        index=["Foundation", "Applied", "Advanced"].index(state["selected_level"]),
        horizontal=True,
    )
    if level != state["selected_level"]:
        state["selected_level"] = level

    p0 = cents_to_dollars(state["params"]["base_price_cents"])
    D0 = int(state["params"]["D0"])
    v_dol = cents_to_dollars(variable_unit_cost_cents(state))
    f_dol = cents_to_dollars(fixed_monthly_cost_cents(state))
    _, _, cap = compute_normal_capacity(state["params"])

    if level == "Foundation":
        st.subheader("Foundation: Rational Average Cost Function A(s) = F/s + v")
        st.latex(rf"A(s) = rac{{{f_dol:.2f}}}{{s}} + {v_dol:.2f}, \quad 0 < s \le {cap}")
        st.warning(
            f"Domain Warning: s = 0 is excluded (vertical asymptote s = 0; A(0) is Undefined). "
            f"Horizontal asymptote is y = ${v_dol:.2f}/seat. Practical integer domain: s in {{1, 2, ..., {cap}}}."
        )

        s_test = st.slider("Inspect Seat Volume s", min_value=0, max_value=max(1, cap), value=min(60, cap))
        a_val = precalc_average_cost(s_test, f_dol, v_dol)
        c_val = f_dol + v_dol * s_test

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Cost C(s)", f"${c_val:,.2f}")
        m2.metric("Average Cost A(s)", "Undefined (s=0)" if a_val is None else f"${a_val:,.2f} / seat")
        m3.metric("A(capacity)", "Undefined" if cap == 0 else f"${precalc_average_cost(cap, f_dol, v_dol):,.2f} / seat")

        if cap > 0:
            s_grid = np.linspace(1, cap, 200)
            a_grid = f_dol / s_grid + v_dol
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=s_grid, y=a_grid, mode="lines", name="A(s) = F/s + v"))
            fig.add_hline(y=v_dol, line_dash="dash", annotation_text=f"Horizontal Asymptote y = ${v_dol:.2f}")
            fig.add_vline(x=0, line_dash="dot", annotation_text="Vertical Asymptote s = 0")
            fig.update_layout(
                title=f"Average Cost Curve A(s) | Snapshot {state['snapshot_id']} (v{state['state_version']})",
                xaxis_title="Attended Workshop Seats s (seats/month)",
                yaxis_title="Average Cost A(s) ($/seat)",
                yaxis_range=[0, max(a_grid) * 1.1],
            )
            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "**Interpretation Prompt:** Explain the difference between C(60) and A(60) with units, "
            "and why A(s) rises without bound as s approaches 0 from the right."
        )

    elif level == "Applied":
        st.subheader("Applied: Composed Functions q(p), s(p), R(p), C(s(p)), and P(p)")
        slope = D0 / p0
        breakpoint_p = p0 * (2.0 - (cap / D0)) if D0 > 0 else 0.0

        st.latex(
            rf"q(p) = \max\left(0, {2*D0} - {slope:.2f}pight), \quad "
            rf"s(p) = \min({cap}, q(p)), \quad P(p) = p \cdot s(p) - ({f_dol:.2f} + {v_dol:.2f}s(p))"
        )
        st.caption(
            f"Price domain: $0.00 <= p <= ${2*p0:.2f}. "
            f"Capacity breakpoint occurs at p = ${breakpoint_p:.2f} (where q(p) = {cap} seats)."
        )

        p_slider = st.slider("Test Workshop Price p ($)", min_value=0.0, max_value=float(2 * p0), value=float(p0), step=0.5)
        res = precalc_composed_profit(p_slider, D0, p0, cap, f_dol, v_dol)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Demand q(p)", f"{res['demand_q']:.2f} seats")
        c2.metric("Completed Sales s(p)", f"{res['sales_cont']:.2f} cont | {res['sales_int']} int")
        c3.metric("Continuous Profit P(p)", f"${res['prof_cont']:,.2f}")
        c4.metric("Integer Ledger Profit", f"${res['prof_int']:,.2f}")

        prices = np.linspace(0, 2 * p0, 201)
        rows = [precalc_composed_profit(float(px), D0, p0, cap, f_dol, v_dol) for px in prices]
        df_comp = pd.DataFrame(rows)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_comp["price"], y=df_comp["rev_cont"], name="Revenue R(p) [Continuous]"))
        fig.add_trace(go.Scatter(x=df_comp["price"], y=df_comp["cost_cont"], name="Cost C(s(p)) [Continuous]"))
        fig.add_trace(go.Scatter(x=df_comp["price"], y=df_comp["prof_cont"], name="Profit P(p) [Continuous]", line=dict(width=3)))
        fig.add_hline(y=0, line_dash="dash", annotation_text="Zero Profit Line")
        if 0 <= breakpoint_p <= 2 * p0:
            fig.add_vline(x=breakpoint_p, line_dash="dot", annotation_text=f"Capacity Breakpoint p=${breakpoint_p:.2f}")
        fig.update_layout(
            title=f"Composed Revenue, Cost & Piecewise Profit | {state['snapshot_id']}",
            xaxis_title="Price p ($/seat)",
            yaxis_title="Monthly Dollars ($)",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Three-Price Comparison Table (Continuous vs. Integer Transaction Rounding)")
        sample_prices = [round(p0 * 0.8, 2), round(p0, 2), round(breakpoint_p, 2)]
        comp_table = pd.DataFrame(
            [precalc_composed_profit(px, D0, p0, cap, f_dol, v_dol) for px in sample_prices]
        )
        st.dataframe(comp_table, use_container_width=True)

    else:
        st.subheader("Advanced: Seasonal Trigonometric Demand Model D(t)")
        amp = st.slider(
            "Seasonal Amplitude (Handbook Baseline = 0.20)",
            min_value=0.0,
            max_value=0.50,
            value=float(state["params"]["seasonal_amplitude"]),
            step=0.05,
        )
        state["params"]["seasonal_amplitude"] = amp

        st.latex(
            rf"D(t) = {D0}\left(1 + {amp:.2f}\sin\left(rac{{2\pi(t-1)}}{{12}}ight)ight), \quad t \in \{{1, 2, \dots, 12\}}"
        )
        st.caption(
            f"Assumed fictional seasonality (period = 12 months): Peak at t=4 gives {D0*(1+amp):.1f} seats; "
            f"Trough at t=10 gives {D0*(1-amp):.1f} seats. Realized sales are clipped at capacity = {cap} seats."
        )

        months = list(range(1, 13))
        season_rows = [precalc_seasonal_demand(t, D0, amp, cap) for t in months]
        df_season = pd.DataFrame(season_rows)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_season["month_index_t"],
                y=df_season["unclipped_demand_cont"],
                mode="lines+markers",
                name="Unclipped Seasonal Demand D(t)",
            )
        )
        fig.add_trace(
            go.Bar(
                x=df_season["month_index_t"],
                y=df_season["realized_sales_int"],
                name="Realized Integer Sales min(cap, floor(D(t)))",
                opacity=0.65,
            )
        )
        fig.add_hline(y=cap, line_dash="dash", annotation_text=f"Capacity Limit ({cap} seats)")
        fig.update_layout(
            title=f"12-Month Seasonal Demand vs. Capacity-Clipped Sales | {state['snapshot_id']}",
            xaxis_title="Month Index t (1 = Jan, 4 = Apr Peak, 10 = Oct Trough)",
            yaxis_title="Workshop Seats",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_season, use_container_width=True)
        st.info(
            "**Transfer & Limitation Check:** Identify which months lose demand to the capacity ceiling, "
            "and explain why extrapolating this synthetic sinusoidal curve beyond 12 months without real enrollment data is risky."
        )


def render_fixture_and_acceptance_tests(state: Dict[str, Any]):
    st.header("NUR-2 Fixture Runner & Handbook Acceptance Checks")
    st.warning(
        "FIXTURE MODE NOTICE: monthly_fixture.csv uses explicit capacity_override values solely to verify "
        "the ledger against handbook fixtures. Reset to baseline before running fixture mode, and never mix modes."
    )

    df_fix = pd.read_csv(io.StringIO(MONTHLY_FIXTURE_CSV))
    st.subheader("Handbook Fixture (`sample_data/monthly_fixture.csv`)")
    st.dataframe(df_fix, use_container_width=True)

    if st.button("Run All Handbook Acceptance Checks (Isolated Sandbox State)"):
        results = []

        s_fix = default_state(team_id=state["team_id"])
        expected_rows = [
            ("2027-01", 60, 150000, 100000, 50000, 450000),
            ("2027-02", 60, 150000, 110000, 40000, 490000),
            ("2027-03", 45, 112500, 92500, 20000, 510000),
        ]
        for idx, row in df_fix.iterrows():
            ok, msg, rec = simulate_period(
                s_fix,
                month_label=str(row["month"]),
                requested=int(row["requested"]),
                run_id=f"FIX-{row['month']}",
                ad_cost_cents=to_cents(float(row["ad_cost"])),
                capacity_override=int(row["capacity_override"]),
                commit=True,
            )
            exp_m, exp_sold, exp_rev, exp_exp, exp_prof, exp_cash = expected_rows[idx]
            passed = (
                ok
                and rec["sold"] == exp_sold
                and rec["net_revenue_cents"] == exp_rev
                and rec["total_operating_expense_cents"] == exp_exp
                and rec["operating_profit_cents"] == exp_prof
                and rec["closing_cash_cents"] == exp_cash
            )
            results.append(
                {
                    "Test Case": f"Fixture {exp_m}",
                    "Expected": f"Sold={exp_sold}, Rev={fmt_usd(exp_rev)}, Exp={fmt_usd(exp_exp)}, Prof={fmt_usd(exp_prof)}, Cash={fmt_usd(exp_cash)}",
                    "Actual": f"Sold={rec['sold']}, Rev={fmt_usd(rec['net_revenue_cents'])}, Exp={fmt_usd(rec['total_operating_expense_cents'])}, Prof={fmt_usd(rec['operating_profit_cents'])}, Cash={fmt_usd(rec['closing_cash_cents'])}",
                    "Status": "PASS" if passed else "FAIL",
                }
            )

        dup_ok, dup_msg, _ = simulate_period(
            s_fix, month_label="2027-01", requested=80, run_id="FIX-2027-01", commit=True
        )
        results.append(
            {
                "Test Case": "Duplicate run_id rejected",
                "Expected": "Rejected (False), no duplicate ledger entry",
                "Actual": f"ok={dup_ok}: {dup_msg}",
                "Status": "PASS" if (not dup_ok and len(s_fix["ledger"]) == 3) else "FAIL",
            }
        )

        s_ns = default_state()
        s_ns["params"]["no_show_rate"] = 0.20
        _, _, rec_ns = simulate_period(s_ns, month_label="2027-01", requested=80, run_id="NS-TEST", commit=True)
        ns_pass = (
            rec_ns["booked"] == 60
            and rec_ns["sold"] == 48
            and rec_ns["net_revenue_cents"] == 120000
            and rec_ns["variable_expense_cents"] == 24000
            and rec_ns["operating_profit_cents"] == 26000
        )
        results.append(
            {
                "Test Case": "NUR No-Show Rate 20% Test",
                "Expected": "booked=60, attended=48, rev=$1,200, var=$240, prof=$260",
                "Actual": f"booked={rec_ns['booked']}, attended={rec_ns['sold']}, rev={fmt_usd(rec_ns['net_revenue_cents'])}, var={fmt_usd(rec_ns['variable_expense_cents'])}, prof={fmt_usd(rec_ns['operating_profit_cents'])}",
                "Status": "PASS" if ns_pass else "FAIL",
            }
        )

        s_zero = default_state()
        _, _, rec_zero = simulate_period(s_zero, month_label="2027-01", requested=0, run_id="ZERO-TEST", commit=True)
        a_zero = precalc_average_cost(0, 700.0, 5.0)
        z_pass = (
            rec_zero["net_revenue_cents"] == 0
            and rec_zero["variable_expense_cents"] == 0
            and rec_zero["operating_profit_cents"] == -70000
            and a_zero is None
        )
        results.append(
            {
                "Test Case": "Zero Sales & A(0) Undefined Check",
                "Expected": "rev=$0, var=$0, prof=-$700.00, A(0)=None",
                "Actual": f"rev={fmt_usd(rec_zero['net_revenue_cents'])}, var={fmt_usd(rec_zero['variable_expense_cents'])}, prof={fmt_usd(rec_zero['operating_profit_cents'])}, A(0)={a_zero}",
                "Status": "PASS" if z_pass else "FAIL",
            }
        )

        stale_snap = copy.deepcopy(s_fix)
        stale_snap["state_version"] = 1
        stale_ok, stale_msg, _ = import_snapshot_json(s_fix, json.dumps(stale_snap))
        wrong_team = copy.deepcopy(s_fix)
        wrong_team["team_id"] = "OTHER-TEAM"
        team_ok, team_msg, _ = import_snapshot_json(s_fix, json.dumps(wrong_team))
        results.append(
            {
                "Test Case": "Stale Version & Wrong Team Rejection",
                "Expected": "Both imports rejected",
                "Actual": f"stale_ok={stale_ok} | team_ok={team_ok}",
                "Status": "PASS" if (not stale_ok and not team_ok) else "FAIL",
            }
        )

        a_60 = precalc_average_cost(60, 700.0, 5.0)
        d_4 = precalc_seasonal_demand(4, 80, 0.20, 60)["unclipped_demand_cont"]
        d_10 = precalc_seasonal_demand(10, 80, 0.20, 60)["unclipped_demand_cont"]
        pc_pass = abs(a_60 - (700.0 / 60.0 + 5.0)) < 1e-6 and abs(d_4 - 96.0) < 1e-6 and abs(d_10 - 64.0) < 1e-6
        results.append(
            {
                "Test Case": "Precalculus A(60) & Seasonal D(4)/D(10)",
                "Expected": "A(60)=$16.67, D(4)=96.0, D(10)=64.0",
                "Actual": f"A(60)=${a_60:.2f}, D(4)={d_4:.1f}, D(10)={d_10:.1f}",
                "Status": "PASS" if pc_pass else "FAIL",
            }
        )

        st.dataframe(pd.DataFrame(results), use_container_width=True)


def render_staged_roadmap(state: Dict[str, Any]):
    st.header("Staged Build Status & Manual AI Handoff")
    st.info(
        "Honest Build Disclosure: Stage 1 (Inputs, Precalculus Panel, Deterministic Ledger, Save/Load JSON, "
        "and Acceptance Tests) is active. Stage 2-4 modules below are scoped for Quarter 2-3 progression."
    )

    st.subheader("AI Recommendation Handoff Validator (Manual Workflow)")
    rec_text = st.text_area(
        "Paste Specialist JSON Recommendation (validates team_id & current state_version):",
        height=120,
        placeholder='{"team_id": "TEAM-NUR2", "state_version": 1, "role": "Finance", "recommendation": "..."}',
    )
    if st.button("Validate & Queue Pending Recommendation"):
        ok, msg, rec_obj = validate_recommendation_payload(state, rec_text)
        if ok and rec_obj:
            state["pending_recommendations"].append(rec_obj)
            st.success(msg)
        else:
            st.error(msg)

    if state["pending_recommendations"]:
        st.write("**Pending Human Review Queue:**")
        st.json(state["pending_recommendations"])

    st.divider()
    st.markdown(
        """
### Remaining Handbook Stages (Not Yet Implemented)
- **Stage 2 (Quarter 2):** Full Report Center (Income Statement, Cash Flow, Budget Variance, Balance Sheet CSV/PDF), Costed Marketing Studio (`campaign_id` duplicate protection), and Operations/Marketing/Reviewer tabs.
- **Stage 3 (Quarter 3):** Frozen-snapshot Practice Assessment generator, Cross-Course Connections panel (health-education source critique + accessible flyer revision), and 2-report Decision Memo log.
- **Stage 4 (Optional Final Extension):** Demonstration storefront with simulated payment tokens and no real transactions (only after Stages 1-3 pass).
        """
    )


def main():
    st.set_page_config(
        page_title="Career Venture Lab | NUR-2 Precalculus",
        layout="wide",
    )
    init_session()
    state = st.session_state["cvl_state"]

    render_sidebar(state)

    tabs = st.tabs(
        [
            "1. Overview & Math Panel",
            "2. Inputs & Ledger",
            "3. Precalculus Analysis (Advanced)",
            "4. Fixture & Acceptance Tests",
            "5. AI Handoff & Stage Roadmap",
        ]
    )

    with tabs[0]:
        render_overview(state)
    with tabs[1]:
        render_inputs_and_ledger(state)
    with tabs[2]:
        render_precalculus_panel(state)
    with tabs[3]:
        render_fixture_and_acceptance_tests(state)
    with tabs[4]:
        render_staged_roadmap(state)


if __name__ == "__main__":
    main()
