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

SHIFT_OPTIONS = [
    "Ca Sáng (06:00 - 12:00)",
    "Ca Chiều (13:00 - 17:30)",
    "Ca Đêm (18:00 - 22:00)"
]

def detect_province(location_str: str) -> str:
    """Trích xuất Tỉnh/Thành phố từ chuỗi địa chỉ."""
    if not location_str or pd.isna(location_str):
        return "Chưa xác định"
    loc_clean = str(location_str).lower()
    for province, keywords in PROVINCE_KEYWORDS.items():
        if any(kw in loc_clean for kw in keywords):
            return province
    return "Tỉnh/Thành khác"

def normalize_shift(shift_raw) -> str:
    """Chuẩn hóa tên ca về định dạng kèm khung giờ bắt đầu - kết thúc."""
    s = str(shift_raw or "").strip().lower()
    if any(k in s for k in ["chiều", "pm", "13:00", "17:30"]):
        return SHIFT_OPTIONS[1]
    if any(k in s for k in ["đêm", "tối", "flexible", "night", "18:00", "22:00"]):
        return SHIFT_OPTIONS[2]
    return SHIFT_OPTIONS[0]

def _suggest_batch_count(df: pd.DataFrame) -> tuple[int, str]:
    """Đề xuất số mẻ tối ưu (không ép cứng) dựa trên tổng tải trọng/thể tích so với hạm đội xe hoặc số lượng đơn."""
    n_orders = len(df)
    if n_orders <= 1:
        return 1, "Pool có 1 đơn hàng nên đề xuất gom 1 mẻ."

    total_wt = df["TOTAL_WEIGHT_KG"].sum()
    total_vol = df["TOTAL_VOLUME_M3"].sum()

    fleet_df = st.session_state.get("fleet_final_df")
    if fleet_df is not None and not fleet_df.empty:
        # Tính tổng sức chứa 1 lượt của toàn hạm đội xe (nếu có cột tải trọng/thể tích)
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
            est = max(1, min(n_orders, math.ceil(max(ratios))))
            return est, f"Dựa trên tỷ lệ tổng hàng ({total_wt:,.0f} kg / {total_vol:,.2f} m³) so với sức chứa 1 lượt của đội xe."

    # Fallback: đề xuất theo mật độ ~12-15 đơn/mẻ hoặc theo số ca thực tế có đơn
    active_shifts = max(1, df["SHIFT"].nunique())
    est = max(active_shifts, min(n_orders, math.ceil(n_orders / 12)))
    return est, f"Dựa trên quy mô {n_orders} đơn hàng và {active_shifts} ca giao thực tế (~12 đơn/mẻ)."

def _build_default_batch_schedule(num_batches: int) -> pd.DataFrame:
    """Tạo khung giờ nhập kho mặc định (Đơn đầu tiên -> Đơn cuối cùng) chia đều từ 06:00 đến 20:00."""
    start_base = dt.datetime(2026, 1, 1, 6, 0)
    total_minutes = 14 * 60  # 06:00 -> 20:00
    step_mins = max(30, total_minutes // max(1, num_batches))

    rows = []
    for i in range(num_batches):
        t_start = start_base + dt.timedelta(minutes=i * step_mins)
        t_end = min(dt.datetime(2026, 1, 1, 22, 0), t_start + dt.timedelta(minutes=step_mins))
        rows.append({
            "BATCH_ID":   f"Mẻ {i + 1}",
            "START_TIME": t_start.time(),
            "END_TIME":   t_end.time(),
            "NOTE":       f"Đợt nhập kho #{i + 1}"
        })
    return pd.DataFrame(rows)

def _assign_orders_to_batches(df: pd.DataFrame, batch_names: list[str]) -> pd.Series:
    """Phân bổ đơn hàng vào các mẻ theo thứ tự ưu tiên Ca giao -> Tỉnh/Thành để gom tuyến gọn."""
    k = len(batch_names)
    if k <= 1 or df.empty:
        return pd.Series([batch_names[0]] * len(df), index=df.index)

    # Sắp xếp theo Ca và Tỉnh để các đơn cùng khung giờ/khu vực nằm cùng mẻ
    sorted_idx = df.sort_values(by=["SHIFT", "PROVINCE", "ORDER_ID"]).index
    chunks = np.array_split(sorted_idx, k)
    assigned = pd.Series(index=df.index, dtype="object")
    for b_name, idx_chunk in zip(batch_names, chunks):
        assigned.loc[idx_chunk] = b_name
    return assigned

def _render_pie(df: pd.DataFrame, group_col: str, title: str, values_col: str = None, palette=None):
    """Hàm vẽ biểu đồ tròn dùng chung."""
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
    st.caption("📊 *Lấy dữ liệu từ Pool Đơn hàng, đề xuất & tùy chỉnh số mẻ nhập kho (giờ đơn đầu → đơn cuối), đồng thời theo dõi tải trọng từng mẻ.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng trong Pool. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    needed_cols = [
        "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "SHIFT", "PRODUCT_ID",
        "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "TYPE"
    ]
    df_orders = st.session_state["ord_final_df"].reindex(columns=needed_cols)
    df_orders["TOTAL_VOLUME_M3"] = to_float_series(df_orders["TOTAL_VOLUME_M3"])
    df_orders["TOTAL_WEIGHT_KG"] = to_float_series(df_orders["TOTAL_WEIGHT_KG"])
    df_orders["QUANTITY"]        = np.maximum(1, np.trunc(to_float_series(df_orders["QUANTITY"]))).astype("int64")
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)
    df_orders["SHIFT"]           = df_orders["SHIFT"].apply(normalize_shift)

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

    # Khởi tạo hoặc cập nhật bảng khung giờ từng mẻ khi số mẻ thay đổi
    sched_key = "solving_batch_schedule_df"
    if sched_key not in st.session_state or len(st.session_state[sched_key]) != num_batches:
        st.session_state[sched_key] = _build_default_batch_schedule(num_batches)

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

    # Phân bổ hoặc giữ nguyên mẻ đã gán cho từng đơn hàng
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

    # ========================================================================
    # 2. BẢNG TỔNG HỢP CHI TIẾT TỪNG MẺ (SỐ ĐƠN, TỔNG TRỌNG TẢI, KHUNG GIỜ)
    # ========================================================================
    st.markdown("#### 📦 Tổng Hợp Chi Tiết Từng Mẻ Nhập Kho")
    batch_agg = (
        df_orders.groupby("BATCH", as_index=False)
        .agg(
            SO_DON=("ORDER_ID", "count"),
            TONG_KIEN=("QUANTITY", "sum"),
            TONG_THE_TICH_M3=("TOTAL_VOLUME_M3", "sum"),
            TONG_TRONG_TAI_KG=("TOTAL_WEIGHT_KG", "sum"),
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
    batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG"]] = batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG"]].fillna(0.0)
    batch_summary["KHUNG_GIO_NHAP_KHO"] = batch_summary.apply(
        lambda r: f"{r['START_TIME'].strftime('%H:%M')} ➔ {r['END_TIME'].strftime('%H:%M')}"
        if pd.notna(r["START_TIME"]) and pd.notna(r["END_TIME"]) else "—",
        axis=1
    )

    # Lưu khung giờ nhập kho vào ord_final_df để đồng bộ sang Tab Routing
    time_map = dict(zip(batch_summary["BATCH_ID"], batch_summary["KHUNG_GIO_NHAP_KHO"]))
    st.session_state["ord_final_df"]["BATCH_WINDOW"] = st.session_state["ord_final_df"]["BATCH"].map(time_map)

    st.dataframe(
        batch_summary[[
            "BATCH_ID", "KHUNG_GIO_NHAP_KHO", "SO_DON", "TONG_KIEN",
            "TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "NOTE"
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
            "NOTE":              st.column_config.TextColumn("Ghi Chú"),
        }
    )

    # ========================================================================
    # 3. BỘ LỌC & BẢNG ĐIỀU PHỐI TRỰC TIẾP ĐƠN HÀNG (MẺ + CA GIAO)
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
            options=["Tất cả các ca", *SHIFT_OPTIONS],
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
        "PRODUCT_ID", "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "TYPE"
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
            "SHIFT":           st.column_config.SelectboxColumn("⏰ Ca Giao", options=SHIFT_OPTIONS, required=True, width="medium"),
            "PRODUCT_ID":      st.column_config.TextColumn("Mã SP / Hàng"),
            "QUANTITY":        st.column_config.NumberColumn("Số Lượng", format="%d"),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Thể Tích (m³)", format="%.4f"),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Trọng Lượng (kg)", format="%.2f"),
            "TYPE":            st.column_config.TextColumn("Loại Đơn"),
        },
        key="orders_solving_shift_editor"
    )

    # Đồng bộ ngược thay đổi Mẻ hoặc Ca giao hàng vào Session State gốc
    need_rerun = False
    if not edited_df["SHIFT"].equals(view_df["SHIFT"]):
        st.session_state["ord_final_df"].loc[edited_df.index, "SHIFT"] = edited_df["SHIFT"]
        need_rerun = True
    if not edited_df["BATCH"].equals(view_df["BATCH"]):
        st.session_state["ord_final_df"].loc[edited_df.index, "BATCH"] = edited_df["BATCH"]
        need_rerun = True
    if need_rerun:
        st.rerun()

    # ========================================================================
    # 4. KPI TỔNG QUAN & BIỂU ĐỒ PHÂN BỔ
    # ========================================================================
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng Số Đơn (Đang lọc)", f"{len(edited_df):,} đơn")
    k2.metric("Tổng Sản Phẩm / Kiện", f"{edited_df['QUANTITY'].sum():,} units")
    k3.metric("Tổng Thể Tích", f"{edited_df['TOTAL_VOLUME_M3'].sum():,.2f} m³")
    k4.metric("Tổng Trọng Lượng", f"{edited_df['TOTAL_WEIGHT_KG'].sum():,.1f} kg")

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
