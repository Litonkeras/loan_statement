import io
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from openpyxl.styles import Font, PatternFill, Alignment
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - POMIS-2 Dashboard (Cols 1-11)",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 26px; font-weight: bold; color: #1E3A8A; margin-bottom: 4px; }
    .sub-title { font-size: 14px; color: #4B5563; margin-bottom: 16px; }
    .ai-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E3A8A;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 14px;
        line-height: 1.65;
    }
    .warn-box {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">📊 SDI Khulsi - POMIS-2 Loan Statement Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">কলাম ১–১১ পর্যন্ত সম্পূর্ণ বিশ্লেষণ, সূত্র যাচাই (8=2+4-7, 9=3+5-6), AI অ্যানোমালি ডিটেকশন ও মাল্টি-শিট Excel এক্সপোর্ট।</div>',
    unsafe_allow_html=True,
)

COL_1_TO_11 = [
    "1. Component",
    "Category",  # Male / Female / Total
    "2. Last Month Borrower No.",
    "3. Last Month Loan Outstanding",
    "4. Current Disbursement Borrower No.",
    "5. Current Disbursement Amount",
    "6. Total Loan Recovery Amount",
    "7. Fully Paid Borrower",
    "8. End Month Borrower No.",
    "9. End Month Amount",
    "10. Cumulative No of Loanee",
    "11. Cumulative No of Loan",
]

NUMERIC_COLS = COL_1_TO_11[2:]


def clean_num(val):
    """PDF/OCR থেকে আসা কমা, স্পেস ও ব্র্যাকেটযুক্ত সংখ্যা (যেমন '3635 (3598+37*)') পরিষ্কার করে"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).replace(",", "").strip()
    # ব্র্যাকেটের আগের মূল সংখ্যা নেওয়া
    s = s.split("(")[0].strip()
    if s.lower() in ("", "-", "none", "nan", "o"):
        return 0.0
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[0]) if m else 0.0


def parse_pomis2_pdf(uploaded_file):
    """POMIS-2 PDF এর সব পেজ থেকে ১–১১ নম্বর কলামের ডেটা এক্সট্রাক্ট করে"""
    rows = []
    report_month = "Unknown Month"
    current_group = "PKSF"
    current_component = ""

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            mm = re.search(r"Reporting Month\s*:\s*([A-Za-z0-9,\s]+)", text)
            if mm:
                report_month = mm.group(1).split("\n")[0].strip()

            tables = page.extract_tables() or []
            for tbl in tables:
                for raw_row in tbl:
                    if not raw_row:
                        continue
                    cells = [
                        re.sub(r"\s+", " ", str(c or "").replace("\n", " ")).strip()
                        for c in raw_row
                    ]
                    joined = " ".join(cells).lower()

                    if "pksf" in joined and len([c for c in cells if c]) <= 2:
                        current_group = "PKSF"
                        continue
                    if "bank" in joined and len([c for c in cells if c]) <= 2:
                        current_group = "Bank"
                        continue

                    # হেডার ও ক্রমিক সংখ্যা রো বাদ দেওয়া
                    if any(k in joined for k in ["at the end of last month", "component", "signature", "8=2+4-7"]):
                        continue

                    # Male / Female / Total শনাক্ত করা
                    cat_idx = -1
                    for i, c in enumerate(cells[:4]):
                        if c.lower() in ("male", "female", "total"):
                            cat_idx = i
                            break
                    if cat_idx == -1:
                        continue

                    category = cells[cat_idx].capitalize()
                    comp_candidate = " ".join([c for c in cells[:cat_idx] if c]).strip()
                    if comp_candidate:
                        current_component = comp_candidate

                    # সংখ্যার কলামগুলো (কলাম ২ থেকে ১১ = ১০টি সংখ্যা)
                    nums = [clean_num(c) for c in cells[cat_idx + 1 :] if c != ""]
                    while len(nums) < 10:
                        nums.append(0.0)

                    # PDF-এ কখনো 10 ও 11 এক সেলে থাকলে আলাদা করা
                    if len(nums) == 9 and " " in str(cells[-1]):
                        parts = re.findall(r"\d+", str(cells[-1]))
                        if len(parts) >= 2:
                            nums[-1] = float(parts[0])
                            nums.append(float(parts[1]))

                    rec = {
                        "Group": current_group,
                        "1. Component": current_component,
                        "Category": category,
                    }
                    for i, col in enumerate(NUMERIC_COLS):
                        rec[col] = nums[i] if i < len(nums) else 0.0

                    rows.append(rec)

    df = pd.DataFrame(rows)
    return (None if df.empty else df), report_month


def load_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, r_month = parse_pomis2_pdf(uploaded_file)
        return df, f"{uploaded_file.name} ({r_month})"
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), uploaded_file.name
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), uploaded_file.name
    return None, "Unsupported"


def check_formulas_and_ai(df):
    out = df.copy()
    # ফর্মুলা ভ্যালিডেশন: 8 = 2 + 4 - 7 এবং 9 = 3 + 5 - 6
    if set(NUMERIC_COLS[:8]).issubset(out.columns):
        calc_8 = out["2. Last Month Borrower No."] + out["4. Current Disbursement Borrower No."] - out["7. Fully Paid Borrower"]
        calc_9 = out["3. Last Month Loan Outstanding"] + out["5. Current Disbursement Amount"] - out["6. Total Loan Recovery Amount"]
        out["Col8_Check"] = np.where((out["8. End Month Borrower No."] - calc_8).abs() <= 1, "✅", "⚠️ অমিল")
        out["Col9_Check"] = np.where((out["9. End Month Amount"] - calc_9).abs() <= 5, "✅", "⚠️ অমিল")

    # AI Anomaly Detection (শুধু Total রো-এর ওপর)
    feats = [
        c for c in ["3. Last Month Loan Outstanding", "5. Current Disbursement Amount", "6. Total Loan Recovery Amount", "9. End Month Amount"]
        if c in out.columns
    ]
    if len(out) >= 4 and len(feats) >= 2:
        model = IsolationForest(contamination=0.2, random_state=42)
        preds = model.fit_predict(out[feats].fillna(0))
        out["AI_Status"] = ["⚠️ নজরদারি" if p == -1 else "✅ স্বাভাবিক" for p in preds]
    else:
        out["AI_Status"] = "ℹ️ পর্যাপ্ত ডেটা নেই"
    return out


def build_excel(df_full, df_summary):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary_Total", index=False)
        df_full.to_excel(writer, sheet_name="All_Rows_1_to_11", index=False)

        h_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        h_font = Font(color="FFFFFF", bold=True)
        for ws in writer.book.worksheets:
            for cell in ws[1]:
                cell.fill = h_fill
                cell.font = h_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells[:25])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 3, 14), 34)
            ws.freeze_panes = "B2"

    output.seek(0)
    return output.getvalue()


def make_whatsapp_text(df_tot, label):
    b_last = df_tot["2. Last Month Borrower No."].sum()
    amt_last = df_tot["3. Last Month Loan Outstanding"].sum()
    disb_b = df_tot["4. Current Disbursement Borrower No."].sum()
    disb_a = df_tot["5. Current Disbursement Amount"].sum()
    rec_a = df_tot["6. Total Loan Recovery Amount"].sum()
    fp_b = df_tot["7. Fully Paid Borrower"].sum()
    b_end = df_tot["8. End Month Borrower No."].sum()
    amt_end = df_tot["9. End Month Amount"].sum()
    return (
        f"*SDI Khulsi - POMIS-2 Summary*\n"
        f"📅 ফাইল: {label}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"• গত মাসের শেষে: {b_last:,.0f} জন | ৳ {amt_last:,.0f}\n"
        f"• চলতি মাসে বিতরণ: {disb_b:,.0f} জন | ৳ {disb_a:,.0f}\n"
        f"• মোট আদায় (Recovery): ৳ {rec_a:,.0f}\n"
        f"• পূর্ণ পরিশোধ: {fp_b:,.0f} জন\n"
        f"• মাসের শেষে স্থিতি: {b_end:,.0f} জন | ৳ {amt_end:,.0f}\n"
        f"━━━━━━━━━━━━━━━"
    )


# ------------------------------------------------------------------
# সাইডবার ও মূল UI
# ------------------------------------------------------------------
st.sidebar.header("📂 ফাইল আপলোড")
uploaded = st.sidebar.file_uploader("POMIS-2 / যেকোনো ফাইল (PDF, XLSX, CSV)", type=["pdf", "xlsx", "csv"])
cat_filter = st.sidebar.radio("ক্যাটাগরি ফিল্টার:", ["Total", "Male", "Female", "সবগুলো (All)"])

if uploaded is not None:
    df_raw, label = load_any_file(uploaded)
    if df_raw is None or df_raw.empty:
        st.error("ফাইল থেকে ডেটা পড়া যায়নি। অনুগ্রহ করে ফাইলের ফরম্যাট যাচাই করুন।")
    else:
        st.subheader(f"📌 সারসংক্ষেপ — {label}")

        # মূল কম্পোনেন্ট (Sub Total ও Grand Total বাদ দিয়ে হিসাব)
        base_df = df_raw.copy()
        if "1. Component" in base_df.columns:
            comp_only = base_df[~base_df["1. Component"].str.lower().str.contains("sub total|grand total", na=False)]
        else:
            comp_only = base_df

        if cat_filter != "সবগুলো (All)" and "Category" in comp_only.columns:
            view_df = comp_only[comp_only["Category"] == cat_filter].copy()
        else:
            view_df = comp_only.copy()

        view_ai = check_formulas_and_ai(view_df)

        # KPI কার্ডসমূহ (Total ফিল্টার অনুযায়ী)
        tot_rows = comp_only[comp_only["Category"] == "Total"] if "Category" in comp_only.columns else comp_only
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("মোট স্থিতি (কলাম ৯)", f"৳ {tot_rows['9. End Month Amount'].sum():,.0f}")
        k2.metric("ঋণগ্রহীতা (কলাম ৮)", f"{tot_rows['8. End Month Borrower No.'].sum():,.0f} জন")
        k3.metric("বিতরণ (কলাম ৫)", f"৳ {tot_rows['5. Current Disbursement Amount'].sum():,.0f}")
        k4.metric("আদায় (কলাম ৬)", f"৳ {tot_rows['6. Total Loan Recovery Amount'].sum():,.0f}")
        k5.metric("পূর্ণ পরিশোধ (কলাম ৭)", f"{tot_rows['7. Fully Paid Borrower'].sum():,.0f} জন")

        # Total রো যোগ করা
        sum_row = {"1. Component": "📌 Grand Total", "Category": cat_filter}
        for c in NUMERIC_COLS:
            if c in view_ai.columns:
                sum_row[c] = view_ai[c].sum()
        table_with_total = pd.concat([view_ai, pd.DataFrame([sum_row])], ignore_index=True)

        st.dataframe(table_with_total, use_container_width=True, hide_index=True)

        # AI অবজারভেশন ও সূত্র যাচাই
        st.markdown("### 🤖 AI বিস্তারিত অবজারভেশন ও সূত্র যাচাই")
        obs = []
        if "9. End Month Amount" in tot_rows.columns and not tot_rows.empty:
            top_c = tot_rows.loc[tot_rows["9. End Month Amount"].idxmax()]
            obs.append(f"**সর্ববৃহৎ পোর্টফোলিও:** **{top_c['1. Component']}** — ৳ {top_c['9. End Month Amount']:,.0f} ({top_c['8. End Month Borrower No.']:,.0f} জন)।")
        if "5. Current Disbursement Amount" in tot_rows.columns and not tot_rows.empty:
            top_d = tot_rows.loc[tot_rows["5. Current Disbursement Amount"].idxmax()]
            obs.append(f"**সর্বোচ্চ বিতরণ (কলাম ৫):** **{top_d['1. Component']}** — ৳ {top_d['5. Current Disbursement Amount']:,.0f}।")
        if "6. Total Loan Recovery Amount" in tot_rows.columns and not tot_rows.empty:
            top_r = tot_rows.loc[tot_rows["6. Total Loan Recovery Amount"].idxmax()]
            obs.append(f"**সর্বোচ্চ আদায় (কলাম ৬):** **{top_r['1. Component']}** — ৳ {top_r['6. Total Loan Recovery Amount']:,.0f}।")

        flagged = view_ai[view_ai["AI_Status"].str.contains("নজরদারি", na=False)]
        if not flagged.empty and "1. Component" in flagged.columns:
            obs.append(f"**AI Anomaly (ভিন্ন প্যাটার্ন):** {', '.join(flagged['1. Component'].astype(str).unique())}।")

        st.markdown(f'<div class="ai-box">{"<br>".join(f"• {x}" for x in obs)}</div>', unsafe_allow_html=True)

        # নিচের অ্যাকশন এরিয়া: WhatsApp সামারি ও Excel ডাউনলোড
        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.markdown("#### 💬 WhatsApp ডেইলি সামারি")
            st.code(make_whatsapp_text(tot_rows, label), language=None)
        with c2:
            st.markdown("#### 📥 রিপোর্ট ডাউনলোড")
            excel_bytes = build_excel(df_raw, table_with_total)
            st.download_button(
                label="📊 মাল্টি-শিট Excel ডাউনলোড (.xlsx)",
                data=excel_bytes,
                file_name="POMIS2_Summary_1_to_11.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
else:
    st.info("শুরু করতে বাম পাশের সাইডবার থেকে আপনার `POMIS-2 Report.pdf` (অথবা Excel/CSV) ফাইলটি আপলোড করুন।")
