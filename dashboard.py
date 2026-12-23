
import json
import os
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="TicketPilot AI Dashboard",
    page_icon="🎫",
    layout="wide"
)

st.title("🎫 TicketPilot AI Dashboard")
st.caption("AI-Powered Customer Support Ticket Management")

# Load JSON files
def load_json(filename):
    if not os.path.exists(filename):
        return []

    try:
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return []

tickets = load_json("tickets.json")
results = load_json("processed_tickets.json")

# Refresh button
if st.button("🔄 Refresh Dashboard"):
    st.rerun()

if not results:
    st.warning("No processed tickets found. Run main.py first.")
    st.stop()

# Combine original tickets and processing results
data = []

for index, result in enumerate(results):
    original = (
        tickets[index]
        if index < len(tickets)
        else {}
    )

    data.append({
        "Subject": original.get("subject", "Unknown"),
        "Customer Email": original.get("customer_email", "Unknown"),
        "Order ID": original.get("order_id", "N/A"),
        "Category": result.get("category", "Unknown"),
        "Priority": result.get("priority", "Low"),
        "Status": result.get("status", "Unknown"),
        "Reply": result.get("reply", ""),
        "Tools Called": ", ".join(
            result.get("tools_called", [])
        )
    })

df = pd.DataFrame(data)

# Dashboard metrics
total = len(df)
high = (df["Priority"] == "High").sum()
medium = (df["Priority"] == "Medium").sum()
low = (df["Priority"] == "Low").sum()
review = (df["Status"] == "Needs Human Review").sum()

st.subheader("📊 Ticket Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Tickets", total)
col2.metric("🔴 High Priority", int(high))
col3.metric("🟠 Medium Priority", int(medium))
col4.metric("🟢 Low Priority", int(low))
col5.metric("👨‍💼 Human Review", int(review))

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Priority Distribution")

    priority_counts = (
        df["Priority"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    st.bar_chart(priority_counts)

with right:
    st.subheader("Ticket Category Distribution")

    st.bar_chart(df["Category"].value_counts())

st.divider()

# Filters
st.subheader("🔍 Ticket Management")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    priority_filter = st.selectbox(
        "Filter by Priority",
        ["All", "High", "Medium", "Low"]
    )

with filter_col2:
    status_filter = st.selectbox(
        "Filter by Status",
        ["All"] + sorted(df["Status"].unique().tolist())
    )

filtered_df = df.copy()

if priority_filter != "All":
    filtered_df = filtered_df[
        filtered_df["Priority"] == priority_filter
    ]

if status_filter != "All":
    filtered_df = filtered_df[
        filtered_df["Status"] == status_filter
    ]

st.dataframe(
    filtered_df[
        ["Subject", "Customer Email", "Category",
         "Priority", "Status"]
    ],
    use_container_width=True,
    hide_index=True
)

# Individual ticket details
st.divider()
st.subheader("📩 Ticket Details")

for index, row in filtered_df.iterrows():

    with st.expander(f"{row['Subject']} | {row['Priority']}"):

        st.write("**Customer:**", row["Customer Email"])
        st.write("**Order ID:**", row["Order ID"])
        st.write("**Category:**", row["Category"])
        st.write("**Priority:**", row["Priority"])
        st.write("**Status:**", row["Status"])
        st.write("**Tools Called:**", row["Tools Called"])

        st.markdown("**AI Generated Reply:**")
        st.info(row["Reply"])

# Export
st.divider()

st.subheader("📥 Export Results")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Ticket Report (CSV)",
    data=csv,
    file_name="ticketpilot_report.csv",
    mime="text/csv"
)

st.success("TicketPilot Dashboard Loaded Successfully!")
