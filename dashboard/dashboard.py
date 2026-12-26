import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# ZIPTTO NIGHT OWL ANALYTICS
# Complete Streamlit dashboard
# ============================================================

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🌙",
    layout="wide",
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LAUNCH_DATE = pd.Timestamp("2026-09-28").date()
LOCAL_TIMEZONE = "Asia/Kolkata"
NIGHT_END_HOUR = 4  # Night orders are 00:00 through 03:59 local time.

CITY_MAPPING = {
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
}


# ------------------------------------------------------------
# 1. HELPER FUNCTIONS
# ------------------------------------------------------------

def normalize_city(series: pd.Series) -> pd.Series:
    """Normalize known city aliases and title-case unknown city names."""
    cleaned = series.astype("string").str.strip()
    lowered = cleaned.str.lower()
    mapped = lowered.map(CITY_MAPPING)
    return mapped.fillna(cleaned.str.title()).replace("<NA>", pd.NA)


def parse_bool(series: pd.Series) -> pd.Series:
    """Convert common CSV boolean representations into real booleans."""
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def parse_date_range(value, minimum_date, maximum_date):
    """Safely handle Streamlit date_input returning a date or a date tuple."""
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            start, end = value
        elif len(value) == 1:
            start = end = value[0]
        else:
            start, end = minimum_date, maximum_date
    else:
        start = end = value

    if start is None:
        start = minimum_date
    if end is None:
        end = maximum_date
    if start > end:
        start, end = end, start
    return start, end


@st.cache_data(show_spinner=False)
def load_data(data_dir_string: str):
    """Load project CSV and JSON files from the dashboard folder."""
    data_dir = Path(data_dir_string)
    orders = pd.read_csv(data_dir / "orders.csv")
    stores = pd.read_csv(data_dir / "stores.csv")
    customers = pd.read_csv(data_dir / "customers.csv")
    riders = pd.read_csv(data_dir / "riders.csv")
    rider_cost = pd.read_csv(data_dir / "cost_rider_by_hour.csv")

    with open(data_dir / "cost_sheet.json", "r", encoding="utf-8") as file:
        cost_sheet = json.load(file)

    return orders, stores, customers, riders, rider_cost, cost_sheet


def require_columns(dataframe, required, filename):
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        st.error(f"{filename} is missing required column(s): {', '.join(missing)}")
        st.stop()


def money(value):
    if pd.isna(value):
        return "—"
    return f"₹{value:,.2f}"


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

try:
    orders_raw, stores_raw, customers, riders, rider_cost_raw, cost_sheet = load_data(str(DATA_DIR))
except FileNotFoundError as error:
    st.error(f"A required project file was not found: {error.filename}")
    st.info(
        "Keep dashboard.py, orders.csv, stores.csv, customers.csv, riders.csv, "
        "cost_rider_by_hour.csv and cost_sheet.json in the same folder."
    )
    st.stop()
except (json.JSONDecodeError, pd.errors.ParserError, OSError) as error:
    st.error(f"Could not read a project data file: {error}")
    st.stop()
except Exception as error:
    st.error(f"Unexpected error while loading project data: {error}")
    st.stop()

require_columns(
    orders_raw,
    [
        "order_id", "customer_id", "city", "created_at", "status",
        "gmv", "discount", "delivery_fee", "is_test",
    ],
    "orders.csv",
)
require_columns(stores_raw, ["city", "night_enabled"], "stores.csv")
require_columns(
    rider_cost_raw,
    ["hour", "rider_cost_per_order"],
    "cost_rider_by_hour.csv",
)

required_cost_keys = [
    "gross_margin_on_goods",
    "packaging_cost_per_order",
    "night_store_cost_per_store_per_night_inr",
]
missing_cost_keys = [key for key in required_cost_keys if key not in cost_sheet]
if missing_cost_keys:
    st.error(f"cost_sheet.json is missing: {', '.join(missing_cost_keys)}")
    st.stop()

try:
    gross_margin = float(cost_sheet["gross_margin_on_goods"])
    packaging_cost = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
except (TypeError, ValueError) as error:
    st.error(f"A cost_sheet.json value is not numeric: {error}")
    st.stop()

# Support either decimal margin (0.30) or percentage margin (30).
if 1 < gross_margin <= 100:
    gross_margin /= 100

if not 0 <= gross_margin <= 1:
    st.error(
        "gross_margin_on_goods must be between 0 and 1 (for example 0.30), "
        "or between 0 and 100 (for example 30)."
    )
    st.stop()
if packaging_cost < 0 or night_store_cost < 0:
    st.error("Packaging cost and night-store cost cannot be negative.")
    st.stop()


# ------------------------------------------------------------
# 3. DATA PREPROCESSING
# ------------------------------------------------------------

orders = orders_raw.copy()
stores = stores_raw.copy()
rider_cost = rider_cost_raw.copy()

# Assumption: timestamps without an explicit timezone are UTC.
# If your CSV stores naive timestamps that are already Indian local time,
# change this conversion to localize them to Asia/Kolkata instead.
orders["created_at"] = pd.to_datetime(
    orders["created_at"], errors="coerce", utc=True
).dt.tz_convert(LOCAL_TIMEZONE)

invalid_timestamp_count = int(orders["created_at"].isna().sum())
orders = orders.dropna(subset=["created_at"]).copy()

# Numeric fields: invalid/missing monetary inputs are reported and treated as 0.
# Confirm this policy against the source data before using the dashboard financially.
for column in ["gmv", "discount", "delivery_fee"]:
    orders[column] = pd.to_numeric(orders[column], errors="coerce")

missing_money_counts = orders[["gmv", "discount", "delivery_fee"]].isna().sum().to_dict()
orders[["gmv", "discount", "delivery_fee"]] = orders[
    ["gmv", "discount", "delivery_fee"]
].fillna(0)

orders["is_test"] = parse_bool(orders["is_test"])
orders["city"] = normalize_city(orders["city"])
orders["status_clean"] = orders["status"].astype("string").str.strip().str.upper()

# The project assumes one row per order. Remove duplicate order IDs so totals
# are not inflated; the debug panel reports how many rows were removed.
duplicate_order_rows = int(orders["order_id"].duplicated(keep="last").sum())
if duplicate_order_rows:
    orders = orders.drop_duplicates(subset=["order_id"], keep="last").copy()

stores["city"] = normalize_city(stores["city"])
stores["night_enabled_clean"] = parse_bool(stores["night_enabled"])

# Validate hourly rider-cost lookup before merging.
rider_cost["hour"] = pd.to_numeric(rider_cost["hour"], errors="coerce")
rider_cost["rider_cost_per_order"] = pd.to_numeric(
    rider_cost["rider_cost_per_order"], errors="coerce"
)
rider_cost = rider_cost.dropna(subset=["hour", "rider_cost_per_order"]).copy()
rider_cost["hour"] = rider_cost["hour"].astype(int)

if not rider_cost["hour"].between(0, 23).all():
    st.error("cost_rider_by_hour.csv contains an hour outside the range 0–23.")
    st.stop()

if rider_cost["hour"].duplicated().any():
    duplicate_hours = sorted(
        rider_cost.loc[rider_cost["hour"].duplicated(keep=False), "hour"].unique().tolist()
    )
    st.error(
        "cost_rider_by_hour.csv has more than one row for these hours: "
        f"{duplicate_hours}. Keep exactly one rider-cost value per hour."
    )
    st.stop()

if (rider_cost["rider_cost_per_order"] < 0).any():
    st.error("Rider cost per order cannot be negative. Check cost_rider_by_hour.csv.")
    st.stop()

# Keep only successfully delivered, non-test orders.
delivered = orders[
    (orders["status_clean"] == "DELIVERED") & (~orders["is_test"])
].copy()

if delivered.empty:
    st.error("No delivered, non-test orders remain after preprocessing.")
    st.stop()

# Derive local order hour and local calendar date.
delivered["order_hour"] = delivered["created_at"].dt.hour
delivered["order_date"] = delivered["created_at"].dt.date

# Merge hourly rider costs. validate prevents accidental row multiplication.
delivered = delivered.merge(
    rider_cost[["hour", "rider_cost_per_order"]],
    left_on="order_hour",
    right_on="hour",
    how="left",
    validate="many_to_one",
)

missing_rider_cost_orders = int(delivered["rider_cost_per_order"].isna().sum())
missing_rider_hours = sorted(
    delivered.loc[delivered["rider_cost_per_order"].isna(), "order_hour"].unique().tolist()
)

# Do not silently treat missing rider cost as zero: that would overstate margin.
if missing_rider_cost_orders:
    st.error(
        f"Rider cost is missing for {missing_rider_cost_orders:,} delivered order(s). "
        f"Missing hour(s): {missing_rider_hours}. Update cost_rider_by_hour.csv "
        "before relying on contribution-margin results."
    )
    st.stop()

# Business calculation assumptions from the original project:
# net revenue = gross margin on (GMV - discount) + delivery fee
# base CM = net revenue - rider cost - packaging cost
# Confirm this formula with your assignment/business definition.
delivered["net_revenue"] = (
    gross_margin * (delivered["gmv"] - delivered["discount"])
    + delivered["delivery_fee"]
)

delivered["base_cm"] = (
    delivered["net_revenue"]
    - delivered["rider_cost_per_order"]
    - packaging_cost
)

# Night definition: orders placed from 00:00 up to (but not including) 04:00.
delivered["period"] = np.where(
    delivered["order_hour"] < NIGHT_END_HOUR,
    "Night",
    "Day",
)


# ------------------------------------------------------------
# 4. DASHBOARD HEADER
# ------------------------------------------------------------

st.title("🌙 ZIPTTO NIGHT OWL")
st.subheader("Business Performance & Night Operations Analytics")
st.caption(
    "Data-driven insights into delivery operations, rider costs and night-time profitability."
)
st.info(
    f"Night delivery launch date: **{LAUNCH_DATE:%d %B %Y}** | "
    f"Night window: **00:00–03:59 ({LOCAL_TIMEZONE})**"
)
st.divider()


# ------------------------------------------------------------
# 5. INTERACTIVE FILTERS
# ------------------------------------------------------------

st.sidebar.header("Dashboard Filters")

available_cities = sorted(delivered["city"].dropna().unique().tolist())
if not available_cities:
    st.error("No valid city values were found in delivered orders.")
    st.stop()

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    options=available_cities,
    default=available_cities,
)

# Minimum and maximum order dates
minimum_order_date = delivered["order_date"].min()
maximum_order_date = delivered["order_date"].max()

# Night delivery launch date
LAUNCH_DATE = pd.Timestamp("2026-09-28").date()

# Restrict date selection to post-launch dates
minimum_order_date = max(minimum_order_date, LAUNCH_DATE)

date_range_value = st.sidebar.date_input(
    "Select Date Range",
    value=(minimum_order_date, maximum_order_date),
    min_value=minimum_order_date,
    max_value=maximum_order_date,
)
start_date, finish_date = parse_date_range(
    date_range_value,
    minimum_order_date,
    maximum_order_date
)

filtered = delivered[
    (delivered["city"].isin(selected_cities))
    & (delivered["order_date"] >= start_date)
    & (delivered["order_date"] <= finish_date)
    & (delivered["order_date"] >= LAUNCH_DATE)
].copy()

if filtered.empty:
    st.warning(
        "No delivered orders found for the selected cities "
        "and post-launch date range."
    )
    st.stop()


# ------------------------------------------------------------
# 6. CITY-WISE NIGHT CONTRIBUTION MARGIN
# ------------------------------------------------------------

# Calculate the selected period's overlap with the night-service operating period.
operating_start = max(start_date, LAUNCH_DATE)
operating_end = min(finish_date, maximum_order_date)

if operating_end >= operating_start:
    total_operating_nights = (operating_end - operating_start).days + 1
else:
    total_operating_nights = 0

# Only post-launch night orders contribute to the night-service calculation.
night_filtered = filtered[
    (filtered["period"] == "Night")
    & (filtered["order_date"] >= LAUNCH_DATE)
].copy()

# Aggregate night order count and order-level base contribution margin by city.
city_analysis = (
    night_filtered.dropna(subset=["city"])
    .groupby("city")
    .agg(
        night_orders=("order_id", "nunique"),
        base_cm=("base_cm", "sum"),
    )
)

# Count night-enabled stores by normalized city.
night_store_count = (
    stores.loc[stores["night_enabled_clean"]]
    .dropna(subset=["city"])
    .groupby("city")
    .size()
)

city_analysis["night_stores"] = (
    night_store_count.reindex(city_analysis.index).fillna(0).astype(int)
)

# Assumption: every currently night-enabled store operated on every night
# in the selected post-launch date interval. If activation/closure dates vary,
# the stores dataset needs per-store activation dates for exact cost allocation.
city_analysis["store_cost"] = (
    city_analysis["night_stores"]
    * total_operating_nights
    * night_store_cost
)

city_analysis["total_night_cm"] = (
    city_analysis["base_cm"] - city_analysis["store_cost"]
)

city_analysis["cm_per_order"] = (
    city_analysis["total_night_cm"]
    / city_analysis["night_orders"].replace(0, np.nan)
)

# Keep selected cities in the analysis. Cities with no post-launch night orders
# are not assigned a fabricated CM/order value.
city_analysis = city_analysis.sort_values("cm_per_order", ascending=True)
filtered_city = city_analysis.reset_index()


# ------------------------------------------------------------
# 7. DATA QUALITY / DEBUGGING PANEL
# ------------------------------------------------------------

with st.expander("🛠️ Data quality checks and calculation details", expanded=False):
    debug_left, debug_right = st.columns(2)
    with debug_left:
        st.write("**Input and filtering checks**")
        st.write(f"Rows loaded from orders.csv: {len(orders_raw):,}")
        st.write(f"Rows with invalid timestamps removed: {invalid_timestamp_count:,}")
        st.write(f"Duplicate order rows removed: {duplicate_order_rows:,}")
        st.write(f"Delivered, non-test orders: {len(delivered):,}")
        st.write(f"Orders after current filters: {len(filtered):,}")
        st.write(f"Orders after night launch: {len(night_filtered):,}")
        st.write(f"Selected date range: {start_date} to {finish_date}")
    with debug_right:
        st.write("**Night-cost calculation checks**")
        st.write(f"Launch date: {LAUNCH_DATE}")
        st.write(f"Operating interval: {operating_start} to {operating_end}")
        st.write(f"Total operating nights: {total_operating_nights:,}")
        st.write(f"Night store cost/store/night: {money(night_store_cost)}")
        st.write(f"Packaging cost/order: {money(packaging_cost)}")
        st.write(f"Gross margin rate: {gross_margin:.2%}")
        st.write(f"Night-enabled stores: {int(stores['night_enabled_clean'].sum()):,}")

    if any(missing_money_counts.values()):
        st.warning(
            "Some GMV/discount/delivery-fee values were missing or invalid and were "
            f"filled with zero: {missing_money_counts}. Check the source CSV."
        )
    if delivered["city"].isna().any():
        st.warning(
            f"{int(delivered['city'].isna().sum()):,} delivered order(s) have no city. "
            "They are excluded from city-level analysis."
        )
    if stores["city"].isna().any():
        st.warning(
            f"{int(stores['city'].isna().sum()):,} store row(s) have no city and "
            "are excluded from city-level store counts."
        )

    st.write("**City-wise night calculation table**")
    if not filtered_city.empty:
        st.dataframe(filtered_city, use_container_width=True)
    else:
        st.info("No post-launch night orders are available for these filters.")


# ------------------------------------------------------------
# 8. KEY PERFORMANCE INDICATORS
# ------------------------------------------------------------

total_orders = filtered["order_id"].nunique()
total_gmv = filtered["gmv"].sum()
total_revenue = filtered["net_revenue"].sum()
avg_delivery_fee = filtered["delivery_fee"].mean()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Delivered Orders", f"{total_orders:,}")
kpi2.metric("Total GMV", money(total_gmv))
kpi3.metric("Net Revenue", money(total_revenue))
kpi4.metric("Average Delivery Fee", money(avg_delivery_fee))
st.divider()


# ------------------------------------------------------------
# 9. DAY VS NIGHT ANALYSIS
# ------------------------------------------------------------

st.header("☀️ Day vs 🌙 Night Performance")

period_analysis = (
    filtered.groupby("period")
    .agg(
        total_orders=("order_id", "nunique"),
        total_gmv=("gmv", "sum"),
        avg_delivery_fee=("delivery_fee", "mean"),
        total_base_cm=("base_cm", "sum"),
    )
    .reindex(["Day", "Night"])
    .dropna(how="all")
    .reset_index()
)

chart_left, chart_right = st.columns(2)
with chart_left:
    fig = px.bar(
        period_analysis,
        x="period",
        y="total_orders",
        color="period",
        title="Day vs Night Delivered Orders",
        text_auto=True,
    )
    st.plotly_chart(fig, use_container_width=True)

with chart_right:
    fig = px.bar(
        period_analysis,
        x="period",
        y="avg_delivery_fee",
        color="period",
        title="Average Delivery Fee by Period",
        text_auto=".2f",
    )
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------
# 10. CITY-WISE NIGHT PERFORMANCE
# ------------------------------------------------------------

st.header("🏙️ City-wise Night Performance")
st.caption(
    "Contribution margin per order is calculated only from post-launch night orders. "
    "Store operating cost is allocated across the selected post-launch operating nights."
)

if not filtered_city.empty:
    chart_data = filtered_city.dropna(subset=["cm_per_order"])
    if not chart_data.empty:
        fig = px.bar(
            chart_data.sort_values("cm_per_order"),
            x="city",
            y="cm_per_order",
            color="cm_per_order",
            title="Night Contribution Margin per Order",
            text_auto=".2f",
            labels={"cm_per_order": "CM per order (₹)", "city": "City"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No post-launch night orders are available for the selected filters.")

    display_city = filtered_city.copy()
    for column in ["base_cm", "store_cost", "total_night_cm", "cm_per_order"]:
        if column in display_city.columns:
            display_city[column] = display_city[column].round(2)
    st.dataframe(display_city, use_container_width=True)
else:
    st.info("No city-level post-launch night results are available.")


# ------------------------------------------------------------
# 11. HOURLY RIDER COST ANALYSIS
# ------------------------------------------------------------

st.header("🛵 Hourly Rider Cost Analysis")

hourly = (
    filtered.groupby("order_hour")
    .agg(
        total_orders=("order_id", "nunique"),
        avg_rider_cost=("rider_cost_per_order", "mean"),
    )
    .reset_index()
    .sort_values("order_hour")
)

hourly_left, hourly_right = st.columns(2)
with hourly_left:
    fig = px.bar(
        hourly,
        x="order_hour",
        y="total_orders",
        title="Delivered Orders by Hour",
        labels={"order_hour": "Hour (24-hour clock)", "total_orders": "Orders"},
    )
    st.plotly_chart(fig, use_container_width=True)

with hourly_right:
    fig = px.line(
        hourly,
        x="order_hour",
        y="avg_rider_cost",
        markers=True,
        title="Average Rider Cost by Hour",
        labels={"order_hour": "Hour (24-hour clock)", "avg_rider_cost": "Average cost (₹)"},
    )
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------
# 12. POST-LAUNCH NIGHT REPEAT CUSTOMER ANALYSIS
# ------------------------------------------------------------

st.header("🔁 Night Repeat Customer Analysis")

night_customer_orders = (
    night_filtered.dropna(subset=["customer_id"])
    .groupby("customer_id")["order_id"]
    .nunique()
)

if not night_customer_orders.empty:
    repeat_customers = int((night_customer_orders > 1).sum())
    total_night_customers = int(night_customer_orders.shape[0])
    repeat_rate = repeat_customers / total_night_customers * 100

    repeat_col1, repeat_col2, repeat_col3 = st.columns(3)
    repeat_col1.metric("Post-launch Night Customers", f"{total_night_customers:,}")
    repeat_col2.metric("Repeat Night Customers", f"{repeat_customers:,}")
    repeat_col3.metric("Night Repeat Rate", f"{repeat_rate:.2f}%")

    repeat_df = pd.DataFrame(
        {
            "Customer Type": ["Repeat", "One-time"],
            "Customers": [
                repeat_customers,
                total_night_customers - repeat_customers,
            ],
        }
    )
    fig = px.pie(
        repeat_df,
        names="Customer Type",
        values="Customers",
        title="Post-launch Night Customer Distribution",
        hole=0.45,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No post-launch night customer records are available for these filters.")


# ------------------------------------------------------------
# 13. BUSINESS RECOMMENDATIONS
# ------------------------------------------------------------

st.header("💡 Business Recommendations")

if not filtered_city.empty:
    valid_city_results = filtered_city.dropna(subset=["cm_per_order"])
    if not valid_city_results.empty:
        lowest_city = valid_city_results.sort_values("cm_per_order").iloc[0]
        highest_city = valid_city_results.sort_values("cm_per_order").iloc[-1]

        if lowest_city["cm_per_order"] < 0:
            st.warning(
                f"Prioritize a review of {lowest_city['city']}: its night contribution "
                f"margin is {money(lowest_city['cm_per_order'])} per order. "
                "Investigate order economics, rider costs and store operating costs."
            )
        else:
            st.success(
                "All cities with available post-launch night data have a non-negative "
                "contribution margin per order in the selected period."
            )

        st.write(
            f"Highest night contribution margin per order: **{highest_city['city']}** "
            f"({money(highest_city['cm_per_order'])})."
        )
    else:
        st.info("Recommendations will appear when post-launch night data is available.")
else:
    st.info("Recommendations will appear when post-launch night data is available.")

st.markdown(
    """
    - Review rider allocation during expensive delivery hours.
    - Investigate cities with negative night contribution margins.
    - Monitor post-launch night repeat-customer behaviour.
    - Evaluate delivery-fee and discount strategies.
    - Verify night-enabled store operating costs and activation dates.
    """
)


# ------------------------------------------------------------
# 14. FOOTER
# ------------------------------------------------------------

st.divider()
st.caption(
    "Zippto Night Owl | Business Analytics Project | "
    "Built with Python, Pandas, Streamlit and Plotly"
)
