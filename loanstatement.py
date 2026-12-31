import io
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="SDI Khulsi - POMIS-2 MoM Dashboard",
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
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">📊 SDI Khulsi - POMIS-2 Month-over-Month Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">কলাম ১–১১ বিশ্লেষণ, সূত্র যাচাই (8=2+4-7, 9=3+5-6), মাস ১ বনাম মাস ২ তুলনা ও মাল্টি-শিট Excel এক্সপোর্ট।</div>',
    unsafe_allow_html=True,
)

NUMERIC_COLS = [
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

POSITIVE_COLS = {
    "4. Current Disbursement Borrower No.",
    "5. Current Disbursement Amount",
    "6. Total Loan Recovery Amount",
    "7. Fully Paid Borrower",
    "8. End Month Borrower No.",
    "9. End Month Amount",
    "10. Cumulative No of Loanee",
    "11. Cumulative No of Loan",
}


def clean_num(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).replace(",", "").split("(")[0].strip()
    if s.lower() in ("", "-", "none", "nan", "o"):
        return 0.0
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[0]) if m else 0.0


def parse_pomis2_pdf(uploaded_file):
    rows = []
    footnotes = []
    report_month = "Unknown Month"
    print_date = "Unknown"
    current_group = "PKSF"
    current_component = ""

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            mm = re.search(r"Reporting Month\s*:\s*([A-Za-z0-9,\s]+)", text)
            if mm:
                report_month = mm.group(1).split("\n")[0].strip()
            pm = re.search(r"Print Date\s*:\s*([0-9\-]+)", text)
            if pm:
                print_date = pm.group(1).strip()

            for line in text.splitlines():
                ls = line.strip()
                if ls.startswith(("*", "#", "Signature", "Name", "Designation")):
                    footnotes.append(ls)

            for tbl in page.extract_tables() or []:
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
                    if any(
                        k in joined
                        for k in ["at the end of last month", "component", "signature", "8=2+4-7"]
                    ):
                        continue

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

                    nums = [clean_num(c) for c in cells[cat_idx + 1 :] if c != ""]
                    while len(nums) < 10:
                        nums.append(0.0)

                    rec = {
                        "Group": current_group,
                        "1. Component": current_component,
                        "Category": category,
                    }
                    for i, col in enumerate(NUMERIC_COLS):
                        rec[col] = nums[i] if i < len(nums) else 0.0
                    rows.append(rec)

    df = pd.DataFrame(rows)
    meta = {"report_month": report_month, "print_date": print_date, "footnotes": list(dict.fromkeys(footnotes))}
    return (None if df.empty else df), meta


def load_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, meta = parse_pomis2_pdf(uploaded_file)
        return df, f"{uploaded_file.name} ({meta['report_month']})", meta
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file), uploaded_file.name, {"report_month": uploaded_file.name, "footnotes": []}
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), uploaded_file.name, {"report_month": uploaded_file.name, "footnotes": []}
    return None, "Unsupported", {"footnotes": []}


def check_formulas_and_ai(df):
    out = df.copy()
    if set(NUMERIC_COLS[:8]).issubset(out.columns):
        calc_8 = (
            out["2. Last Month Borrower No."]
            + out["4. Current Disbursement Borrower No."]
            - out["7. Fully Paid Borrower"]
        )
        calc_9 = (
            out["3. Last Month Loan Outstanding"]
            + out["5. Current Disbursement Amount"]
            - out["6. Total Loan Recovery Amount"]
        )
        out["Col8_Check"] = np.where((out["8. End Month Borrower No."] - calc_8).abs() <= 1, "✅", "⚠️ অমিল")
        out["Col9_Check"] = np.where((out["9. End Month Amount"] - calc_9).abs() <= 5, "✅", "⚠️ অমিল")

    feats = [
        c
        for c in [
            "3. Last Month Loan Outstanding",
            "5. Current Disbursement Amount",
            "6. Total Loan Recovery Amount",
            "9. End Month Amount",
        ]
        if c in out.columns
    ]
    if len(out) >= 4 and len(feats) >= 2:
        model = IsolationForest(contamination=0.2, random_state=42)
        preds = model.fit_predict(out[feats].fillna(0))
        out["AI_Status"] = ["⚠️ নজরদারি" if p == -1 else "✅ স্বাভাবিক" for p in preds]
    else:
        out["AI_Status"] = "ℹ️ পর্যাপ্ত ডেটা নেই"
    return out


def prepare_filtered_summary(df_raw, cat_filter, only_issues=False):
    base = df_raw.copy()
    if "1. Component" in base.columns:
        comp = base[~base["1. Component"].str.lower().str.contains("sub total|grand total", na=False)]
    else:
        comp = base

    if cat_filter != "সবগুলো (All)" and "Category" in comp.columns:
        filtered = comp[comp["Category"] == cat_filter].copy()
    else:
        filtered = comp.copy()

    ai_df = check_formulas_and_ai(filtered)
    if only_issues:
        mask = ai_df["AI_Status"].astype(str).str.contains("নজরদারি", na=False)
        if "Col8_Check" in ai_df.columns:
            mask = mask | ai_df["Col8_Check"].astype(str).str.contains("অমিল", na=False)
        if "Col9_Check" in ai_df.columns:
            mask = mask | ai_df["Col9_Check"].astype(str).str.contains("অমিল", na=False)
        ai_df = ai_df[mask].copy()

    tot_rows = comp[comp["Category"] == "Total"] if "Category" in comp.columns else comp
    total_row = {"1. Component": "📌 Grand Total", "Category": cat_filter}
    for c in NUMERIC_COLS:
        if c in ai_df.columns:
            total_row[c] = ai_df[c].sum()
    tbl = pd.concat([ai_df, pd.DataFrame([total_row])], ignore_index=True)
    return comp, tot_rows, ai_df, tbl


def style_diff(val):
    if isinstance(val, (int, float)):
        if val > 0:
            return "color: #065F46; background-color: #D1FAE5; font-weight: bold;"
        if val < 0:
            return "color: #991B1B; background-color: #FEE2E2; font-weight: bold;"
    return ""


def build_excel(m1_tbl, m2_tbl, mom_tbl, notes_list):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        if m1_tbl is not None:
            m1_tbl.to_excel(writer, sheet_name="Month1_Summary", index=False)
        if m2_tbl is not None:
            m2_tbl.to_excel(writer, sheet_name="Month2_Summary", index=False)
        if mom_tbl is not None:
            mom_tbl.to_excel(writer, sheet_name="MoM_Comparison", index=False)
        pd.DataFrame({"Audit_Footnotes_and_AI": notes_list or ["No notes."]}).to_excel(
            writer, sheet_name="Audit_Footnotes", index=False
        )

        h_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        h_font = Font(color="FFFFFF", bold=True)
        for ws in writer.book.worksheets:
            for cell in ws[1]:
                cell.fill = h_fill
                cell.font = h_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells[:25])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 3, 14), 36)
            ws.freeze_panes = "B2"

    out.seek(0)
    return out.getvalue()


def render_month_block(title, label, meta, comp_df, tot_rows, tbl):
    st.subheader(f"📌 {title} — {label}")

    amt_end = tot_rows["9. End Month Amount"].sum()
    amt_prev = tot_rows["3. Last Month Loan Outstanding"].sum()
    disb = tot_rows["5. Current Disbursement Amount"].sum()
    rec = tot_rows["6. Total Loan Recovery Amount"].sum()
    growth_pct = ((amt_end - amt_prev) / amt_prev * 100) if amt_prev > 0 else 0.0
    rec_disb_pct = (rec / disb * 100) if disb > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("End Month Amount (কলাম ৯)", f"৳ {amt_end:,.0f}", f"{growth_pct:+.2f}% vs Last")
    k2.metric("Borrowers (কলাম ৮)", f"{tot_rows['8. End Month Borrower No.'].sum():,.0f}")
    k3.metric("Disbursement (কলাম ৫)", f"৳ {disb:,.0f}")
    k4.metric("Recovery (কলাম ৬)", f"৳ {rec:,.0f}", f"{rec_disb_pct:.1f}% of Disb.")
    k5.metric("Fully Paid (কলাম ৭)", f"{tot_rows['7. Fully Paid Borrower'].sum():,.0f}")

    # PKSF বনাম Bank সাব-সামারি
    if "Group" in comp_df.columns and "Category" in comp_df.columns:
        g_tot = comp_df[comp_df["Category"] == "Total"].groupby("Group", as_index=False)[
            ["8. End Month Borrower No.", "9. End Month Amount", "5. Current Disbursement Amount", "6. Total Loan Recovery Amount"]
        ].sum()
        if not g_tot.empty:
            st.caption("PKSF বনাম Bank সাব-সামারি (Total ক্যাটাগরি)")
            st.dataframe(g_tot, use_container_width=True, hide_index=True)

    st.dataframe(tbl, use_container_width=True, hide_index=True)

    notes = list(meta.get("footnotes", []))
    if not comp_df.empty and "9. End Month Amount" in comp_df.columns:
        top_row = comp_df[comp_df["Category"] == "Total"].sort_values("9. End Month Amount", ascending=False).head(1)
        if not top_row.empty:
            r = top_row.iloc[0]
            notes.append(f"Top Component ({title}): {r['1. Component']} — ৳ {r['9. End Month Amount']:,.0f}")
    return notes


# ------------------------------------------------------------------
# সাইডবার ও ডুয়াল MoM ফ্লো
# ------------------------------------------------------------------
st.sidebar.header("📂 মাসিক ফাইল আপলোড (MoM)")
m1_file = st.sidebar.file_uploader("মাস ১ (পূর্ববর্তী মাস)", type=["pdf", "xlsx", "csv"], key="m1")
m2_file = st.sidebar.file_uploader("মাস ২ (বর্তমান মাস)", type=["pdf", "xlsx", "csv"], key="m2")

cat_filter = st.sidebar.radio("ক্যাটাগরি ফিল্টার:", ["Total", "Male", "Female", "সবগুলো (All)"])
only_issues = st.sidebar.checkbox("শুধু ⚠️ অমিল / নজরদারি সারি দেখান", value=False)

m1_ai = m2_ai = m1_tbl = m2_tbl = mom_tbl = None
lbl1 = lbl2 = ""
all_notes = []

if m1_file is not None:
    d1, lbl1, meta1 = load_any_file(m1_file)
    if d1 is not None and not d1.empty:
        comp1, tot1, m1_ai, m1_tbl = prepare_filtered_summary(d1, cat_filter, only_issues)
        n1 = render_month_block("মাস ১", lbl1, meta1, comp1, tot1, m1_tbl)
        all_notes.extend([f"[M1] {x}" for x in n1])
    else:
        st.error("মাস ১-এর ফাইল থেকে ডেটা পড়া যায়নি।")

if m2_file is not None:
    st.markdown("---")
    d2, lbl2, meta2 = load_any_file(m2_file)
    if d2 is not None and not d2.empty:
        comp2, tot2, m2_ai, m2_tbl = prepare_filtered_summary(d2, cat_filter, only_issues)
        n2 = render_month_block("মাস ২", lbl2, meta2, comp2, tot2, m2_tbl)
        all_notes.extend([f"[M2] {x}" for x in n2])
    else:
        st.error("মাস ২-এর ফাইল থেকে ডেটা পড়া যায়নি।")

if m1_ai is not None and m2_ai is not None:
    st.markdown("---")
    st.subheader(f"⚖️ Month-over-Month তুলনা: {lbl1} বনাম {lbl2}")

    keys = [k for k in ["1. Component", "Category"] if k in m1_ai.columns and k in m2_ai.columns]
    avail_num = [c for c in NUMERIC_COLS if c in m1_ai.columns and c in m2_ai.columns]

    merged = pd.merge(
        m1_ai[keys + avail_num],
        m2_ai[keys + avail_num],
        on=keys,
        suffixes=("_M1", "_M2"),
        how="outer",
    ).fillna(0.0)

    mom_df = merged[keys].copy()
    diff_cols = []
    for c in avail_num:
        dcol = f"{c} (Diff)"
        pcol = f"{c} (%)"
        mom_df[dcol] = merged[f"{c}_M2"] - merged[f"{c}_M1"]
        mom_df[pcol] = np.where(
            merged[f"{c}_M1"].abs() > 0,
            (mom_df[dcol] / merged[f"{c}_M1"].replace(0, np.nan)) * 100.0,
            0.0,
        )
        mom_df[pcol] = mom_df[pcol].fillna(0.0).round(2)
        diff_cols.append(dcol)

    # MoM Total রো
    tot_mom = {k: ("📌 MoM Total" if k == "1. Component" else "") for k in keys}
    for c in avail_num:
        dcol = f"{c} (Diff)"
        pcol = f"{c} (%)"
        m1_sum = merged[f"{c}_M1"].sum()
        m2_sum = merged[f"{c}_M2"].sum()
        tot_mom[dcol] = m2_sum - m1_sum
        tot_mom[pcol] = round(((m2_sum - m1_sum) / m1_sum * 100.0), 2) if m1_sum != 0 else 0.0

    mom_tbl = pd.concat([mom_df, pd.DataFrame([tot_mom])], ignore_index=True)

    styled = mom_tbl.style.format(precision=2)
    if diff_cols:
        styled = styled.map(style_diff, subset=diff_cols)
    st.dataframe(styled, use_container_width=True, hide_index=True)

    net_amt_diff = tot_mom.get("9. End Month Amount (Diff)", 0.0)
    net_rec_diff = tot_mom.get("6. Total Loan Recovery Amount (Diff)", 0.0)
    st.markdown(
        f'<div class="ai-box"><b>🤖 AI MoM সারসংক্ষেপ:</b><br>'
        f"• End Month Amount পরিবর্তন (কলাম ৯): <b>৳ {net_amt_diff:+,.0f}</b><br>"
        f"• Loan Recovery পরিবর্তন (কলাম ৬): <b>৳ {net_rec_diff:+,.0f}</b></div>",
        unsafe_allow_html=True,
    )

if m1_tbl is not None or m2_tbl is not None:
    st.markdown("---")
    excel_bytes = build_excel(m1_tbl, m2_tbl, mom_tbl, all_notes)
    st.download_button(
        label="📥 সম্পূর্ণ MoM মাল্টি-শিট Excel ডাউনলোড (.xlsx)",
        data=excel_bytes,
        file_name="POMIS2_MoM_Comparison.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
elif m1_file is None and m2_file is None:
    st.info("বাম পাশের সাইডবার থেকে মাস ১ এবং মাস ২-এর POMIS-2 ফাইল আপলোড করুন।")
