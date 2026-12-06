import json
from pathlib import Path
import re
import sys

# Ensure repository root is in sys.path so 'import src.*' works in Docker & Streamlit Cloud
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="FMCG Multi-Branch Sales Forecasting",
    page_icon="bar_chart",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #cccccc;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 14px;
        color: #cccccc;
        margin-bottom: 20px;
    }
    .kpi-card {
        background-color: #F8F9FA;
        border-radius: 8px;
        padding: 14px 18px;
        border-left: 4px solid #0E3A5D;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .kpi-title {
        font-size: 11px;
        text-transform: uppercase;
        color: #6C757D;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 22px;
        font-weight: 700;
        color: #111111;
        margin-top: 4px;
    }
    .kpi-sub {
        font-size: 11px;
        color: #28A745;
        font-weight: 500;
        margin-top: 2px;
    }
    .badge-model {
        background-color: #E3F2FD;
        color: #0D47A1;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
    .section-title {
        font-size: 18px;
        font-weight: 600;
        color: #cccccc;
        margin-top: 15px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = DATA_DIR / "forecast_results"


@st.cache_data
def load_all_data():
    """Load monthly actuals, forecast tables, model comparisons, and item mappings."""
    monthly_df = pd.read_csv(DATA_DIR / "monthly_sales.csv")
    monthly_df["month"] = pd.to_datetime(monthly_df["month"])

    fcst_df = pd.read_csv(RESULTS_DIR / "forecast_10_months.csv")
    comp_df = pd.read_csv(RESULTS_DIR / "forecast_model_comparison.csv")
    sel_df = pd.read_csv(RESULTS_DIR / "forecast_selected_models.csv")
    map_df = pd.read_csv(DATA_DIR / "item_mapping.csv")

    return monthly_df, fcst_df, comp_df, sel_df, map_df


monthly_df, fcst_df, comp_df, sel_df, map_df = load_all_data()


# Sidebar Filters
st.sidebar.markdown("### Business Filters")

branches = sorted(monthly_df["branch"].unique().tolist())
selected_branch = st.sidebar.selectbox("Regional Branch", branches, index=0)

item_options = {}
for _, r in map_df.iterrows():
    iid = r["item_id"]
    cat = str(r["category"])
    sku_count = len(str(r["skus"]).split("|"))
    item_options[iid] = f"{iid} — {cat} ({sku_count} SKUs)"

selected_item = st.sidebar.selectbox(
    "Unified Product Family",
    options=list(item_options.keys()),
    format_func=lambda x: item_options[x],
    index=0,
)

metric_options = {"revenue": "Revenue (USD)", "quantity": "Quantity (Units)"}
selected_metric = st.sidebar.radio(
    "Metric",
    options=["revenue", "quantity"],
    format_func=lambda x: metric_options[x],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Governance")
st.sidebar.info(
    "**Source:** Kaggle FMCG Daily Sales (2022–2024)\n\n"
    "**Baseline:** Feb 2022 – Dec 2024\n\n"
    "**Forecast Horizon:** 10 Months (Jan 2025 – Oct 2025)"
)


# Header
st.markdown('<div class="main-header">FMCG Multi-Branch Demand Planning & Forecasting</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-header">Multi-Model Demand Forecast for <b>{selected_branch}</b> | Item: <b>{selected_item}</b> | Metric: <b>{metric_options[selected_metric]}</b></div>',
    unsafe_allow_html=True,
)

# Filter series data
actual_series = (
    monthly_df[(monthly_df["branch"] == selected_branch) & (monthly_df["item_id"] == selected_item)]
    .sort_values("month")
)
forecast_series = (
    fcst_df[
        (fcst_df["branch"] == selected_branch)
        & (fcst_df["item_id"] == selected_item)
        & (fcst_df["metric"] == selected_metric)
    ]
    .sort_values("period")
)
best_model_info = sel_df[
    (sel_df["branch"] == selected_branch)
    & (sel_df["item_id"] == selected_item)
    & (sel_df["metric"] == selected_metric)
]

if not best_model_info.empty:
    chosen_model = best_model_info.iloc[0]["selected_model"]
    model_wape = best_model_info.iloc[0]["wape"]
    model_mae = best_model_info.iloc[0]["mae"]
else:
    chosen_model = "Holt"
    model_wape = 0.0
    model_mae = 0.0

last_actual_val = actual_series[selected_metric].iloc[-1]
fcst_10m_sum = forecast_series["value"].sum()
fcst_avg = forecast_series["value"].mean()
mom_pct = ((fcst_avg - last_actual_val) / last_actual_val) * 100 if last_actual_val else 0.0

unit_label = "USD" if selected_metric == "revenue" else "Units"


def format_metric_value(val: float, metric: str) -> str:
    if metric == "quantity":
        return f"{int(round(float(val))):,}"
    return f"{float(val):,.2f}"


# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Last Observed ({actual_series['month'].iloc[-1].strftime('%b %Y')})</div>
        <div class="kpi-value">{format_metric_value(last_actual_val, selected_metric)} <span style="font-size:13px;font-weight:normal;">{unit_label}</span></div>
        <div class="kpi-sub">Source Baseline</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">10-Month Cumulative Forecast</div>
        <div class="kpi-value">{format_metric_value(fcst_10m_sum, selected_metric)} <span style="font-size:13px;font-weight:normal;">{unit_label}</span></div>
        <div class="kpi-sub">Jan 2025 – Oct 2025 Total</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Projected MoM Change</div>
        <div class="kpi-value">{'▲' if mom_pct >= 0 else '▼'} {abs(mom_pct):.1f}%</div>
        <div class="kpi-sub">Mean Forecast vs Dec-24</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Selected Model (Backtested)</div>
        <div class="kpi-value"><span class="badge-model">{chosen_model}</span></div>
        <div class="kpi-sub">WAPE: {model_wape:.2f}% | MAE: {model_mae:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# Main Visual Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Forecast",
    "Model Comparison & Backtesting",
    "Unified Item Mapping",
    "REST API & Protocol Query",
])

with tab1:
    fig = go.Figure()
    plot_fmt = ":,.0f" if selected_metric == "quantity" else ":,.2f"

    fig.add_trace(go.Scatter(
        x=actual_series["month"],
        y=actual_series[selected_metric],
        mode="lines+markers",
        name="Historical Actuals",
        line=dict(color="#0E3A5D", width=2.5),
        marker=dict(size=5),
        hovertemplate=f"<b>Actual</b><br>Period: %{{x|%b %Y}}<br>Value: %{{y{plot_fmt}}} {unit_label}<extra></extra>",
    ))

    fcst_dates = pd.to_datetime(forecast_series["period"] + "-01")
    stitch_dates = [actual_series["month"].iloc[-1]] + list(fcst_dates)
    stitch_values = [last_actual_val] + list(forecast_series["value"])

    fig.add_trace(go.Scatter(
        x=stitch_dates,
        y=[last_actual_val] + list(forecast_series["upper"]),
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=stitch_dates,
        y=[last_actual_val] + list(forecast_series["lower"]),
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(242, 142, 43, 0.20)",
        name="80% Prediction Interval",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=stitch_dates,
        y=stitch_values,
        mode="lines+markers",
        name=f"10-Month Forecast ({chosen_model})",
        line=dict(color="#E65100", width=3, dash="dash"),
        marker=dict(size=6, symbol="diamond"),
        hovertemplate=f"<b>Forecast</b><br>Period: %{{x|%b %Y}}<br>Value: %{{y{plot_fmt}}} {unit_label}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=f"Historical Demand vs 10-Month Forecast: {selected_branch} — {selected_item} ({metric_options[selected_metric]})",
            font=dict(size=15, color="#cccccc"),
        ),
        xaxis=dict(title="Timeline (Monthly)", showgrid=True, gridcolor="#EAEAEA"),
        yaxis=dict(title=f"{metric_options[selected_metric]}", showgrid=True, gridcolor="#EAEAEA"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        height=480,
        plot_bgcolor="#FFFFFF",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">10-Month Forecast Data Table</div>', unsafe_allow_html=True)
    display_fcst = forecast_series[["period", "value", "lower", "upper", "model"]].copy()
    display_fcst.columns = ["Period", f"Forecast ({unit_label})", "Lower Bound (80%)", "Upper Bound (80%)", "Selected Model"]

    if selected_metric == "quantity":
        st.dataframe(
            display_fcst.style.format({
                f"Forecast ({unit_label})": "{:,.0f}",
                "Lower Bound (80%)": "{:,.0f}",
                "Upper Bound (80%)": "{:,.0f}",
            }),
            use_container_width=True,
        )
    else:
        st.dataframe(
            display_fcst.style.format({
                f"Forecast ({unit_label})": "{:,.2f}",
                "Lower Bound (80%)": "{:,.2f}",
                "Upper Bound (80%)": "{:,.2f}",
            }),
            use_container_width=True,
        )

with tab2:
    st.markdown('<div class="section-title">Multi-Model Backtesting Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        "Candidate models (**Naive Baseline**, **SES**, **Holt Damped**, **Prophet**) are evaluated "
        "using 3-fold rolling-origin backtesting across a 3-month validation horizon. The model with lowest WAPE is automatically selected."
    )

    series_comp = comp_df[
        (comp_df["branch"] == selected_branch)
        & (comp_df["item_id"] == selected_item)
        & (comp_df["metric"] == selected_metric)
    ].sort_values(["wape", "mae"])

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown("**Evaluation Metric Leaderboard**")
        st.dataframe(
            series_comp[["model", "wape", "mae", "rmse", "fold_count"]].style.format({
                "wape": "{:.2f}%",
                "mae": "{:,.2f}",
                "rmse": "{:,.2f}",
            }).map(
                lambda x: "background-color: #D4EDDA; color: #155724; font-weight: bold"
                if x == series_comp["wape"].min()
                else "",
                subset=["wape"],
            ),
            use_container_width=True,
        )

    with c2:
        bar_fig = go.Figure()
        colors = ["#2E7D32" if m == chosen_model else "#90A4AE" for m in series_comp["model"]]
        bar_fig.add_trace(go.Bar(
            x=series_comp["model"],
            y=series_comp["wape"],
            marker_color=colors,
            text=series_comp["wape"].apply(lambda v: f"{v:.2f}%"),
            textposition="auto",
        ))
        bar_fig.update_layout(
            title="Validation WAPE Error (%) — Lower is Better",
            xaxis_title="Candidate Model",
            yaxis_title="WAPE (%)",
            height=300,
            plot_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    st.markdown(f"**Overall Model Performance Across All {len(sel_df)} Series**")
    all_summary = comp_df.groupby("model")[["mae", "rmse", "wape"]].mean().reset_index().sort_values("wape")
    st.dataframe(
        all_summary.style.format({
            "wape": "{:.2f}%",
            "mae": "{:,.2f}",
            "rmse": "{:,.2f}",
        }),
        use_container_width=True,
    )

with tab3:
    st.markdown('<div class="section-title">Unified Item Mapping (Connected Components via Union-Find)</div>', unsafe_allow_html=True)
    st.markdown(
        "SKUs sharing **Brand** or **Product Segment** relationships are unified into canonical product families using Disjoint-Set Union-Find. "
        "Below is the resolution catalog shared across the REST API and MCP protocol layer."
    )

    st.dataframe(map_df, use_container_width=True)

    st.markdown("**Test Identifier / Alias Resolution**")
    query_input = st.text_input("Enter any SKU, Brand, Segment, or Item ID (e.g., 'MI-026', 'MiBrand4', 'Milk-Seg2', 'YO-029'):", "MI-026")
    if query_input:
        from src.api import load_cache, resolve_item_id
        load_cache()
        resolved = resolve_item_id(query_input)
        if resolved:
            st.success(f"Identifier **'{query_input}'** resolves to canonical item: **{resolved}**")
            st.dataframe(map_df[map_df["item_id"] == resolved], use_container_width=True)
        else:
            st.error(f"Identifier '{query_input}' not found in catalog.")

with tab4:
    st.markdown('<div class="section-title">MCP Protocol & REST API</div>', unsafe_allow_html=True)
    st.markdown(
        "Implements a read-only **LLM Integration Protocol Layer (MCP)**. "
        "LLMs consume precomputed grounded data via strictly typed tools returning a standardized JSON audit envelope."
    )

    st.markdown("#### 1. MCP Tool Execution")
    st.markdown("Select an MCP tool, customize parameters, and execute to inspect the live JSON envelope.")

    tool_col1, tool_col2 = st.columns([1, 2])
    with tool_col1:
        tool_selected = st.selectbox(
            "Select Protocol Tool",
            options=["get_forecast", "search_items", "get_item_mapping", "list_branches", "get_sales_data"],
            index=0,
        )

    tool_kwargs = {}
    with tool_col2:
        if tool_selected == "get_forecast":
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                t_branch = st.selectbox("Branch", options=branches, index=0)
                t_item = st.text_input("Item ID or Alias", value=selected_item, help="Accepts canonical ID (e.g. ITEM-MI-006) or alias (e.g. MI-026, MiBrand4)")
            with p_c2:
                t_metric = st.selectbox("Metric", options=["revenue", "quantity"], index=0)
                t_months = st.slider("Forecast Horizon (Months)", min_value=1, max_value=10, value=3)
            tool_kwargs = {"branch": t_branch, "item_id": t_item, "metric": t_metric, "months": t_months}

        elif tool_selected == "search_items":
            t_query = st.text_input("Search Query (SKU / Brand / Segment)", value="MI-026", help="e.g. MI-026, MiBrand4, Milk-Seg2, YO-029")
            tool_kwargs = {"query": t_query}

        elif tool_selected == "get_item_mapping":
            t_map_item = st.text_input("Item ID or Alias", value="ITEM-MI-006", help="e.g. ITEM-MI-006, MI-026, MiBrand4")
            tool_kwargs = {"item_id": t_map_item}

        elif tool_selected == "get_sales_data":
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                t_sd_branch = st.selectbox("Branch Filter (Optional)", options=["(All)"] + branches, index=0)
                t_sd_item = st.text_input("Item Filter (Optional)", value="", help="Leave blank for all items")
            with p_c2:
                t_sd_limit = st.number_input("Max Records", min_value=1, max_value=250, value=5)
            tool_kwargs = {
                "branch": None if t_sd_branch == "(All)" else t_sd_branch,
                "item_id": None if not t_sd_item.strip() else t_sd_item.strip(),
                "limit": int(t_sd_limit),
            }

        elif tool_selected == "list_branches":
            st.info("Tool 'list_branches' requires no parameters.")
            tool_kwargs = {}

    if st.button("Execute Protocol Tool", type="primary"):
        from src.protocol import LLMProtocol
        try:
            proto = LLMProtocol()
            if tool_selected == "get_forecast":
                res = proto.get_forecast(**tool_kwargs)
            elif tool_selected == "search_items":
                res = proto.search_items(**tool_kwargs)
            elif tool_selected == "get_item_mapping":
                res = proto.get_item_mapping(**tool_kwargs)
            elif tool_selected == "list_branches":
                res = proto.list_branches()
            elif tool_selected == "get_sales_data":
                res = proto.get_sales_data(**tool_kwargs)
            else:
                res = {"error": "Unknown tool"}

            st.markdown("**Protocol JSON Envelope Response:**")
            st.json(res)
            if res.get("is_stale"):
                st.warning(res.get("stale_warning", "Warning: Forecast is stale."))
        except Exception as ex:
            st.error(f"Protocol execution error: {ex}")

    st.markdown("---")
    st.markdown("#### 2. Natural Language Query Grounding Simulator")
    st.markdown(
        "Demonstrates how an enterprise LLM translates natural language requests into deterministic protocol tool calls."
    )

    sample_questions = [
        "What is the forecasted revenue for MI-026 in PL-Central for the next 3 months?",
        "How many units of ITEM-YO-001 are projected for PL-North in the next 6 months?",
        "Which unified product family corresponds to SKU RE-017 and brand ReBrand2?",
        "List all active regional distribution branches.",
    ]
    selected_nl_q = st.selectbox("Select or type a business question:", sample_questions)
    user_nl_input = st.text_input("Or customize your question:", value=selected_nl_q)

    if st.button("Simulate LLM Grounded Answer"):
        from src.api import resolve_item_id
        from src.protocol import LLMProtocol

        proto = LLMProtocol()
        q_lower = user_nl_input.lower()

        branch_match = next((b for b in branches if b.lower() in q_lower), branches[0])
        metric_match = "quantity" if any(k in q_lower for k in ["unit", "qty", "quantity", "how many"]) else "revenue"

        if "branch" in q_lower and any(k in q_lower for k in ["list", "which", "all"]):
            call_info = {"tool": "list_branches", "params": {}}
            result = proto.list_branches()
            answer_text = f"Active distribution branches: **{', '.join(result['data']['branches'])}**."
        elif any(k in q_lower for k in ["correspond", "mapping", "brand", "segment"]):
            tokens = re.findall(r"[A-Za-z0-9-]+", user_nl_input)
            matched_token = next((t for t in tokens if resolve_item_id(t)), "RE-017")
            call_info = {"tool": "search_items", "params": {"query": matched_token}}
            result = proto.search_items(query=matched_token)
            items = result["data"]["items"]
            if items:
                answer_text = (
                    f"Query **'{matched_token}'** resolves to **{items[0]['item_id']}** "
                    f"(Category: {items[0]['category']}, SKUs: {items[0]['skus']}, Brands: {items[0]['brands']})."
                )
            else:
                answer_text = "No matching item found."
        else:
            tokens = re.findall(r"[A-Za-z0-9-]+", user_nl_input)
            item_match = next((resolve_item_id(t) for t in tokens if resolve_item_id(t)), selected_item)
            months_match_obj = re.search(r"(\d+)\s*month", q_lower)
            months_match = min(10, max(1, int(months_match_obj.group(1)))) if months_match_obj else 3

            call_info = {
                "tool": "get_forecast",
                "params": {"branch": branch_match, "item_id": item_match, "metric": metric_match, "months": months_match},
            }
            result = proto.get_forecast(branch=branch_match, item_id=item_match, metric=metric_match, months=months_match)

            if result["data"].get("found"):
                unit = "Units" if metric_match == "quantity" else "USD"
                fc_list = result["data"]["forecast"]
                fc_summary = ", ".join([f"{p['period']}: {format_metric_value(p['value'], metric_match)} {unit}" for p in fc_list])
                answer_text = (
                    f"Based on grounded forecast data (Model: **{result['model']}**):\n\n"
                    f"Projected {metric_match} for **{item_match}** in **{branch_match}** for the next {months_match} months:\n"
                    f"- {fc_summary}\n\n"
                    f"*Data snapshot: {result['data_as_of']} | Source: {result['source']} | Stale: {result['is_stale']}*"
                )
            else:
                answer_text = result["data"].get("error", "Forecast unavailable.")

        sim_c1, sim_c2 = st.columns([1, 1])
        with sim_c1:
            st.markdown("**LLM Tool Call Executed:**")
            st.code(json.dumps(call_info, indent=2), language="json")
            st.markdown("**Protocol Envelope Returned:**")
            st.json(result)
        with sim_c2:
            st.markdown("**Grounded Answer (Zero Hallucination):**")
            st.success(answer_text)

    st.markdown("---")
    st.markdown("#### 3. REST API Endpoint Specifications & Curl Examples")
    st.code(f"""
# 1. Health check (public, no auth required)
curl -X GET http://localhost:8000/health

# 2. Get available branches (HTTP Basic Auth: admin / admin)
curl -u admin:admin -X GET http://localhost:8000/branches

# 3. Search items with alias resolution (e.g. MI-026 -> ITEM-MI-006)
curl -u admin:admin -X GET "http://localhost:8000/items?search=MI-026"

# 4. Get unified item mapping for canonical item
curl -u admin:admin -X GET http://localhost:8000/items/{selected_item}/mapping

# 5. Get 10-month forecast (revenue or quantity)
curl -u admin:admin -X GET "http://localhost:8000/forecast?branch={selected_branch}&item_id={selected_item}&metric={selected_metric}"
    """, language="bash")
