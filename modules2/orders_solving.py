# -*- coding: utf-8 -*-
import datetime as dt
import math
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.utils_master import free_memory, to_float_series

PROVINCE_KEYWORDS = {
    "Hà Nội":      ["hà nội", "ha noi", "hn"],
    "Hải Phòng":   ["hải phòng", "hai phong", "hp"],
    "Quảng Ninh":  ["quảng ninh", "quang ninh"],
    "Hải Dương":   ["hải dương", "hai duong"],
    "Bắc Ninh":    ["bắc ninh", "bac ninh"],
    "Hưng Yên":    ["hưng yên", "hung yen"],
    "Bắc Giang":   ["bắc giang", "bac giang"],
    "Thái Nguyên": ["thái nguyên", "thai nguyen"],
    "Nam Định":    ["nam định", "nam dinh"],
    "Ninh Bình":   ["ninh bình", "ninh binh"],
    "Thái Bình":   ["thái bình", "thai binh"],
    "Vĩnh Phúc":   ["vĩnh phúc", "vinh phuc"],
    "Hà Nam":      ["hà nam", "ha nam"],
    "Phú Thọ":     ["phú thọ", "phu tho"]
}

def detect_province(location_str: str) -> str:
    if not location_str or pd.isna(location_str):
        return "Chưa xác định"
    loc_clean = str(location_str).lower()
    for province, keywords in PROVINCE_KEYWORDS.items():
        if any(kw in loc_clean for kw in keywords):
            return province
    return "Tỉnh/Thành khác"

def _get_shift_labels(m_start: dt.time, m_end: dt.time, a_start: dt.time, a_end: dt.time) -> tuple[str, str]:
    m_lbl = f"Ca Sáng ({m_start.strftime('%H:%M')} - {m_end.strftime('%H:%M')})"
    a_lbl = f"Ca Chiều ({a_start.strftime('%H:%M')} - {a_end.strftime('%H:%M')})"
    return m_lbl, a_lbl

def normalize_shift_two_only(shift_raw, morning_lbl: str, afternoon_lbl: str) -> str:
    """Chuẩn hóa mọi giá trị ca về đúng 2 ca: Ca Sáng hoặc Ca Chiều."""
    s = str(shift_raw or "").strip().lower()
    if any(k in s for k in ["chiều", "pm", "tối", "đêm", "13:", "14:", "15:", "16:", "17:", "18:"]):
        return afternoon_lbl
    return morning_lbl

def _suggest_batch_count(df: pd.DataFrame) -> tuple[int, str]:
    n_orders = len(df)
    if n_orders <= 1:
        return 1, "Pool có 1 đơn hàng nên đề xuất gom 1 mẻ."

    total_wt = df["TOTAL_WEIGHT_KG"].sum()
    total_vol = df["TOTAL_VOLUME_M3"].sum()

    fleet_df = st.session_state.get("fleet_final_df")
    if fleet_df is not None and not fleet_df.empty:
        wt_cols = [c for c in fleet_df.columns if "WEIGHT" in c.upper() or "PAYLOAD" in c.upper() or "CAP_KG" in c.upper()]
        vol_cols = [c for c in fleet_df.columns if "VOL" in c.upper() or "CBM" in c.upper() or "CAP_M3" in c.upper()]
        qty_cols = [c for c in fleet_df.columns if "QTY" in c.upper() or "COUNT" in c.upper() or "SL" in c.upper()]

        veh_count = to_float_series(fleet_df[qty_cols[0]]).clip(lower=1) if qty_cols else 1
        fleet_wt = (to_float_series(fleet_df[wt_cols[0]]) * veh_count).sum() if wt_cols else 0
        fleet_vol = (to_float_series(fleet_df[vol_cols[0]]) * veh_count).sum() if vol_cols else 0

        ratios = []
        if fleet_wt > 0:
            ratios.append(total_wt / fleet_wt)
        if fleet_vol > 0:
            ratios.append(total_vol / fleet_vol)

        if ratios:
            est = max(2, min(n_orders, math.ceil(max(ratios))))
            return est, f"Dựa trên tổng hàng ({total_wt:,.1f} kg / {total_vol:,.2f} m³) so với sức chứa 1 lượt của đội xe."

    est = max(2, min(n_orders, math.ceil(n_orders / 45)))
    return est, f"Dựa trên quy mô {n_orders} đơn hàng chia đều cho 2 ca Sáng & Chiều."

def _build_default_batch_schedule(
    num_batches: int,
    m_start: dt.time, m_end: dt.time,
    a_start: dt.time, a_end: dt.time
) -> pd.DataFrame:
    """Sinh khung giờ nhập kho mặc định phân bổ trong 2 khung Ca Sáng & Ca Chiều."""
    m_s_min = m_start.hour * 60 + m_start.minute
    m_e_min = max(m_s_min + 30, m_end.hour * 60 + m_end.minute)
    a_s_min = a_start.hour * 60 + a_start.minute
    a_e_min = max(a_s_min + 30, a_end.hour * 60 + a_end.minute)

    n_morning = math.ceil(num_batches / 2)
    n_afternoon = max(0, num_batches - n_morning)

    rows = []
    # Các mẻ Ca Sáng
    step_m = max(15, (m_e_min - m_s_min) // max(1, n_morning))
    for i in range(n_morning):
        st_m = m_s_min + i * step_m
        en_m = min(m_e_min, st_m + step_m)
        rows.append({
            "BATCH_ID":   f"Mẻ {len(rows) + 1}",
            "START_TIME": dt.time((st_m // 60) % 24, st_m % 60),
            "END_TIME":   dt.time((en_m // 60) % 24, en_m % 60),
            "NOTE":       "Đợt nhập kho Ca Sáng"
        })

    # Các mẻ Ca Chiều
    if n_afternoon > 0:
        step_a = max(15, (a_e_min - a_s_min) // n_afternoon)
        for j in range(n_afternoon):
            st_a = a_s_min + j * step_a
            en_a = min(a_e_min, st_a + step_a)
            rows.append({
                "BATCH_ID":   f"Mẻ {len(rows) + 1}",
                "START_TIME": dt.time((st_a // 60) % 24, st_a % 60),
                "END_TIME":   dt.time((en_a // 60) % 24, en_a % 60),
                "NOTE":       "Đợt nhập kho Ca Chiều"
            })

    return pd.DataFrame(rows)

def _assign_orders_to_batches(df: pd.DataFrame, batch_names: list[str]) -> pd.Series:
    k = len(batch_names)
    if k <= 1 or df.empty:
        return pd.Series([batch_names[0]] * len(df), index=df.index)

    sort_cols = [c for c in ["SHIFT", "INBOUND_TIME", "PROVINCE", "ORDER_ID"] if c in df.columns]
    sorted_idx = df.sort_values(by=sort_cols).index
    chunks = np.array_split(sorted_idx, k)
    assigned = pd.Series(index=df.index, dtype="object")
    for b_name, idx_chunk in zip(batch_names, chunks):
        assigned.loc[idx_chunk] = b_name
    return assigned

def _render_pie(df: pd.DataFrame, group_col: str, title: str, values_col: str = None, palette=None):
    if values_col:
        agg = df.groupby(group_col, as_index=False)[values_col].sum()
    else:
        agg = df.groupby(group_col, as_index=False).size()
        values_col = "size"
    fig = px.pie(
        agg,
        names=group_col,
        values=values_col,
        title=title,
        hole=0.4,
        color_discrete_sequence=palette
    )
    fig.update_traces(textinfo="percent+label+value")
    st.plotly_chart(fig, use_container_width=True)
    del fig, agg

def render_orders_solving_tab():
    st.header("🧩 Phân Tích Đơn Hàng, Chia Mẻ Nhập Kho & Ca Giao (Orders Solving)")
    st.caption("📊 *Chỉ áp dụng 2 ca vận hành (Ca Sáng & Ca Chiều — tùy chỉnh linh hoạt khung giờ), đề xuất chia mẻ và theo dõi tải trọng từng mẻ.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng sạch trong Pool. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    # ========================================================================
    # 0. CẤU HÌNH KHUNG GIỜ LINH HOẠT CHO 2 CA (SÁNG & CHIỀU)
    # ========================================================================
    st.markdown("### ⏰ 0. Thiết Lập Khung Giờ Ca Sáng & Ca Chiều (Linh Hoạt)")
    sc1, sc2, sc3, sc4 = st.columns(4)
    m_start = sc1.time_input("🌅 Bắt đầu Ca Sáng:", value=dt.time(6, 0), key="cfg_m_start")
    m_end   = sc2.time_input("🌅 Kết thúc Ca Sáng:", value=dt.time(11, 0), key="cfg_m_end")
    a_start = sc3.time_input("🌇 Bắt đầu Ca Chiều:", value=dt.time(13, 0), key="cfg_a_start")
    a_end   = sc4.time_input("🌇 Kết thúc Ca Chiều:", value=dt.time(18, 0), key="cfg_a_end")

    morning_lbl, afternoon_lbl = _get_shift_labels(m_start, m_end, a_start, a_end)
    shift_options = [morning_lbl, afternoon_lbl]

    # Lưu khung giờ 2 ca vào session_state để Module 3 (Routing) dùng đồng bộ
    st.session_state["shift_windows"] = {
        morning_lbl:   (m_start.hour * 60 + m_start.minute, m_end.hour * 60 + m_end.minute),
        afternoon_lbl: (a_start.hour * 60 + a_start.minute, a_end.hour * 60 + a_end.minute),
    }

    needed_cols = [
        "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "INBOUND_TIME", "SHIFT", "PRODUCT_ID",
        "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "SHIPPING_FEE", "COD_AMOUNT", "TYPE"
    ]
    df_orders = st.session_state["ord_final_df"].reindex(columns=needed_cols)
    df_orders["TOTAL_VOLUME_M3"] = to_float_series(df_orders["TOTAL_VOLUME_M3"])
    df_orders["TOTAL_WEIGHT_KG"] = to_float_series(df_orders["TOTAL_WEIGHT_KG"])
    df_orders["SHIPPING_FEE"]    = to_float_series(df_orders["SHIPPING_FEE"])
    df_orders["COD_AMOUNT"]      = to_float_series(df_orders["COD_AMOUNT"])
    df_orders["QUANTITY"]        = np.maximum(1, np.trunc(to_float_series(df_orders["QUANTITY"]))).astype("int64")
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)
    df_orders["SHIFT"]           = df_orders["SHIFT"].apply(lambda x: normalize_shift_two_only(x, morning_lbl, afternoon_lbl))

    # ========================================================================
    # 1. CHIA MẺ NHẬP KHO & KHUNG GIỜ (ĐỀ XUẤT + TÙY CHỈNH LINH HOẠT)
    # ========================================================================
    st.divider()
    st.markdown("### 🗂️ 1. Kế Hoạch Chia Mẻ & Khung Giờ Nhập Kho")

    suggested_n, suggest_reason = _suggest_batch_count(df_orders)
    st.info(f"💡 **Hệ thống đề xuất chia thành `{suggested_n} mẻ`** ({suggest_reason}) — *Cậu có thể tự do thay đổi số mẻ bên dưới:*")

    col_b1, col_b2 = st.columns([1, 2.5])
    with col_b1:
        num_batches = st.number_input(
            "🔢 Số lượng mẻ thực tế muốn chia:",
            min_value=1,
            max_value=max(1, len(df_orders)),
            value=min(suggested_n, len(df_orders)),
            step=1,
            key="solving_num_batches"
        )
        auto_split = st.button("🔄 Tự động chia đều đơn vào các mẻ", use_container_width=True, key="btn_auto_split_batch")

    sched_key = "solving_batch_schedule_df"
    if sched_key not in st.session_state or len(st.session_state[sched_key]) != num_batches:
        st.session_state[sched_key] = _build_default_batch_schedule(num_batches, m_start, m_end, a_start, a_end)

    with col_b2:
        st.caption("⏰ **Cấu hình khung giờ nhập kho cho từng mẻ** *(Chỉnh trực tiếp giờ đơn đầu tiên & đơn cuối cùng)*:")
        edited_schedule = st.data_editor(
            st.session_state[sched_key],
            num_rows="fixed",
            use_container_width=True,
            disabled=["BATCH_ID"],
            column_config={
                "BATCH_ID":   st.column_config.TextColumn("Tên Mẻ", width="small"),
                "START_TIME": st.column_config.TimeColumn("🟢 Đơn đầu tiên (Bắt đầu)", format="HH:mm", required=True),
                "END_TIME":   st.column_config.TimeColumn("🔴 Đơn cuối cùng (Kết thúc)", format="HH:mm", required=True),
                "NOTE":       st.column_config.TextColumn("Ghi chú mẻ nhập kho"),
            },
            key="batch_schedule_editor"
        )
        st.session_state[sched_key] = edited_schedule

    batch_names = edited_schedule["BATCH_ID"].tolist()

    if (
        "BATCH" not in st.session_state["ord_final_df"].columns
        or auto_split
        or not set(st.session_state["ord_final_df"]["BATCH"].dropna()).issubset(set(batch_names))
    ):
        assigned_batches = _assign_orders_to_batches(df_orders, batch_names)
        st.session_state["ord_final_df"]["BATCH"] = assigned_batches
        df_orders["BATCH"] = assigned_batches
    else:
        df_orders["BATCH"] = st.session_state["ord_final_df"]["BATCH"].fillna(batch_names[0])

    # Cập nhật luôn SHIFT chuẩn 2 ca về session_state
    st.session_state["ord_final_df"]["SHIFT"] = df_orders["SHIFT"]

    # ========================================================================
    # 2. BẢNG TỔNG HỢP CHI TIẾT TỪNG MẺ
    # ========================================================================
    st.markdown("#### 📦 Tổng Hợp Chi Tiết Từng Mẻ Nhập Kho")
    batch_agg = (
        df_orders.groupby("BATCH", as_index=False)
        .agg(
            SO_DON=("ORDER_ID", "count"),
            TONG_KIEN=("QUANTITY", "sum"),
            TONG_THE_TICH_M3=("TOTAL_VOLUME_M3", "sum"),
            TONG_TRONG_TAI_KG=("TOTAL_WEIGHT_KG", "sum"),
            TONG_PHI_SHIP=("SHIPPING_FEE", "sum"),
        )
    )
    batch_summary = pd.merge(
        edited_schedule[["BATCH_ID", "START_TIME", "END_TIME", "NOTE"]],
        batch_agg,
        left_on="BATCH_ID",
        right_on="BATCH",
        how="left"
    ).drop(columns=["BATCH"])

    batch_summary[["SO_DON", "TONG_KIEN"]] = batch_summary[["SO_DON", "TONG_KIEN"]].fillna(0).astype(int)
    batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP"]] = batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP"]].fillna(0.0)
    batch_summary["KHUNG_GIO_NHAP_KHO"] = batch_summary.apply(
        lambda r: f"{r['START_TIME'].strftime('%H:%M')} ➔ {r['END_TIME'].strftime('%H:%M')}"
        if pd.notna(r["START_TIME"]) and pd.notna(r["END_TIME"]) else "—",
        axis=1
    )

    time_map = dict(zip(batch_summary["BATCH_ID"], batch_summary["KHUNG_GIO_NHAP_KHO"]))
    st.session_state["ord_final_df"]["BATCH_WINDOW"] = st.session_state["ord_final_df"]["BATCH"].map(time_map)

    st.dataframe(
        batch_summary[[
            "BATCH_ID", "KHUNG_GIO_NHAP_KHO", "SO_DON", "TONG_KIEN",
            "TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP", "NOTE"
        ]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "BATCH_ID":          st.column_config.TextColumn("Mẻ"),
            "KHUNG_GIO_NHAP_KHO":st.column_config.TextColumn("⏱️ Khung Giờ (Đầu ➔ Cuối)"),
            "SO_DON":            st.column_config.NumberColumn("Số Đơn Hàng", format="%d đơn"),
            "TONG_KIEN":         st.column_config.NumberColumn("Tổng SL/Kiện", format="%d"),
            "TONG_THE_TICH_M3":  st.column_config.NumberColumn("Tổng Thể Tích (m³)", format="%.3f m³"),
            "TONG_TRONG_TAI_KG": st.column_config.NumberColumn("Tổng Trọng Tải (kg)", format="%.1f kg"),
            "TONG_PHI_SHIP":     st.column_config.NumberColumn("Doanh Thu Cước (VNĐ)", format="%,.0f đ"),
            "NOTE":              st.column_config.TextColumn("Ghi Chú"),
        }
    )

    # ========================================================================
    # 3. BỘ LỌC & BẢNG ĐIỀU PHỐI TRỰC TIẾP ĐƠN HÀNG (MẺ + 2 CA GIAO)
    # ========================================================================
    st.divider()
    st.markdown("### 📋 2. Bảng Điều Phối Chi Tiết Đơn Hàng (Theo Mẻ & Ca Giao)")

    f1, f2 = st.columns(2)
    with f1:
        selected_batch = st.selectbox(
            "🗂️ Lọc theo Mẻ nhập kho:",
            options=["Tất cả các mẻ", *batch_names],
            index=0,
            key="solving_filter_batch"
        )
    with f2:
        selected_shift = st.selectbox(
            "⏰ Lọc theo Ca giao hàng:",
            options=["Tất cả các ca", *shift_options],
            index=0,
            key="solving_filter_shift"
        )

    view_df = df_orders.copy()
    if selected_batch != "Tất cả các mẻ":
        view_df = view_df[view_df["BATCH"] == selected_batch]
    if selected_shift != "Tất cả các ca":
        view_df = view_df[view_df["SHIFT"] == selected_shift]

    if view_df.empty:
        st.info("Không có đơn hàng nào khớp với bộ lọc hiện tại.")
        return

    display_cols = [
        "BATCH", "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "PROVINCE", "SHIFT",
        "PRODUCT_ID", "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "SHIPPING_FEE"
    ]
    locked_cols = [c for c in display_cols if c not in ("SHIFT", "BATCH")]

    edited_df = st.data_editor(
        view_df[display_cols],
        num_rows="fixed",
        use_container_width=True,
        disabled=locked_cols,
        column_config={
            "BATCH":           st.column_config.SelectboxColumn("🗂️ Mẻ Nhập Kho", options=batch_names, required=True, width="small"),
            "ORDER_ID":        st.column_config.TextColumn("Mã Đơn", pinned=True),
            "CUSTOMER_NAME":   st.column_config.TextColumn("Khách Hàng"),
            "LOCATION":        st.column_config.TextColumn("Địa Chỉ Giao"),
            "PROVINCE":        st.column_config.TextColumn("Tỉnh/Thành"),
            "SHIFT":           st.column_config.SelectboxColumn("⏰ Ca Giao", options=shift_options, required=True, width="medium"),
            "PRODUCT_ID":      st.column_config.TextColumn("Loại Hàng / SP"),
            "QUANTITY":        st.column_config.NumberColumn("Số Lượng", format="%d"),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Thể Tích (m³)", format="%.4f"),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Trọng Lượng (kg)", format="%.2f"),
            "SHIPPING_FEE":    st.column_config.NumberColumn("Phí Ship (VNĐ)", format="%,.0f"),
        },
        key="orders_solving_shift_editor"
    )

    need_rerun = False
    if not edited_df["SHIFT"].equals(view_df["SHIFT"]):
        st.session_state["ord_final_df"].loc[edited_df.index, "SHIFT"] = edited_df["SHIFT"]
        need_rerun = True
    if not edited_df["BATCH"].equals(view_df["BATCH"]):
        st.session_state["ord_final_df"].loc[edited_df.index, "BATCH"] = edited_df["BATCH"]
        need_rerun = True
    if need_rerun:
        st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng Số Đơn (Đang lọc)", f"{len(edited_df):,} đơn")
    k2.metric("Tổng Thể Tích", f"{edited_df['TOTAL_VOLUME_M3'].sum():,.2f} m³")
    k3.metric("Tổng Trọng Lượng", f"{edited_df['TOTAL_WEIGHT_KG'].sum():,.1f} kg")
    k4.metric("Doanh Thu Phí Ship", f"{edited_df['SHIPPING_FEE'].sum():,.0f} đ")

    st.divider()
    st.markdown("### 📊 3. Phân Bổ Theo Đơn Vị: SỐ LƯỢNG ĐƠN HÀNG")
    c1, c2, c3 = st.columns(3)
    with c1:
        _render_pie(edited_df, "BATCH", "Số Lượng Đơn Theo Mẻ", palette=px.colors.qualitative.Set2)
    with c2:
        _render_pie(edited_df, "PROVINCE", "Số Lượng Đơn Theo Tỉnh/Thành", palette=px.colors.qualitative.Pastel)
    with c3:
        _render_pie(edited_df, "SHIFT", "Số Lượng Đơn Theo Ca Giao", palette=px.colors.qualitative.Set3)

    st.divider()
    st.markdown("### 📦 4. Phân Bổ Theo Đơn Vị: THỂ TÍCH (m³)")
    c4, c5, c6 = st.columns(3)
    with c4:
        _render_pie(edited_df, "BATCH", "Thể Tích (m³) Theo Mẻ", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Set2)
    with c5:
        _render_pie(edited_df, "PROVINCE", "Thể Tích (m³) Theo Tỉnh/Thành", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Bold)
    with c6:
        _render_pie(edited_df, "SHIFT", "Thể Tích (m³) Theo Ca Giao", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Safe)

    st.divider()
    st.markdown("### ⚖️ 5. Phân Bổ Theo Đơn Vị: TRỌNG LƯỢNG (kg)")
    c7, c8, c9 = st.columns(3)
    with c7:
        _render_pie(edited_df, "BATCH", "Trọng Lượng (kg) Theo Mẻ", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Set2)
    with c8:
        _render_pie(edited_df, "PROVINCE", "Trọng Lượng (kg) Theo Tỉnh/Thành", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Prism)
    with c9:
        _render_pie(edited_df, "SHIFT", "Trọng Lượng (kg) Theo Ca Giao", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Vivid)

    del df_orders, view_df, edited_df, batch_summary
    free_memory()
