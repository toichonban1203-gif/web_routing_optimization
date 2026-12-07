# -*- coding: utf-8 -*-
import datetime as dt
import math
import zlib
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
    "Hưng Yên":   ["hưng yên", "hung yen"],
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

def _hhmm_to_min(hhmm_str) -> int | None:
    s = str(hhmm_str or "").strip()
    if ":" not in s:
        return None
    try:
        parts = s.split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return None

def _min_to_hhmm(mins: int) -> str:
    m = int(round(mins))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"

def _get_inbound_bounds(df: pd.DataFrame, fallback_ceiling_time: dt.time) -> tuple[int, int]:
    """
    Lấy mốc mở kho (đơn đầu tiên) và TRẦN THỜI GIAN NHẬP KHO (đơn cuối cùng của toàn bộ pool).
    """
    ceiling_min = fallback_ceiling_time.hour * 60 + fallback_ceiling_time.minute
    valid_mins = [m for m in df["INBOUND_TIME"].apply(_hhmm_to_min) if m is not None and m <= ceiling_min]
    if valid_mins:
        s_min = min(valid_mins)
        e_min = max(valid_mins)
        if e_min <= s_min:
            e_min = min(ceiling_min, s_min + 15)
        return s_min, e_min
    return 360, max(375, ceiling_min)

def _build_strict_inbound_schedule(
    df: pd.DataFrame,
    num_batches: int,
    inb_ceiling_time: dt.time
) -> pd.DataFrame:
    """
    Chia N mẻ CHỈ NẰM TRONG GIỚI HẠN [Đơn đầu tiên -> Đơn cuối cùng của toàn bộ Pool].
    Tuyệt đối không đẻ thêm ca chiều rỗng đơn.
    """
    s_min, e_min = _get_inbound_bounds(df, inb_ceiling_time)
    span = max(num_batches, e_min - s_min)
    step = span / num_batches

    rows = []
    for i in range(num_batches):
        b_s = int(round(s_min + i * step))
        b_e = int(round(s_min + (i + 1) * step)) if i < num_batches - 1 else e_min
        rows.append({
            "BATCH_ID":   f"Mẻ {i + 1}",
            "START_TIME": dt.time((b_s // 60) % 24, b_s % 60),
            "END_TIME":   dt.time((b_e // 60) % 24, b_e % 60),
            "NOTE":       f"Đợt nhập kho #{i + 1}"
        })
    return pd.DataFrame(rows)

def _assign_orders_within_inbound_bounds(df: pd.DataFrame, schedule_df: pd.DataFrame) -> pd.Series:
    """Gom đơn vào đúng Mẻ theo giờ nhập kho INBOUND_TIME."""
    if schedule_df.empty:
        return pd.Series(["Mẻ 1"] * len(df), index=df.index)

    intervals = []
    for _, r in schedule_df.iterrows():
        b_id = r["BATCH_ID"]
        st_t, en_t = r["START_TIME"], r["END_TIME"]
        s_m = st_t.hour * 60 + st_t.minute if isinstance(st_t, dt.time) else 360
        e_m = en_t.hour * 60 + en_t.minute if isinstance(en_t, dt.time) else 660
        intervals.append((b_id, s_m, e_m))

    assigned = []
    for _, row in df.iterrows():
        inb_m = _hhmm_to_min(row.get("INBOUND_TIME"))
        if inb_m is None:
            assigned.append(intervals[0][0])
            continue

        matched_b = None
        for idx, (b_id, s_m, e_m) in enumerate(intervals):
            is_last = (idx == len(intervals) - 1)
            if (s_m <= inb_m < e_m) or (is_last and s_m <= inb_m <= e_m):
                matched_b = b_id
                break

        if matched_b is None:
            matched_b = intervals[0][0] if inb_m < intervals[0][1] else intervals[-1][0]
        assigned.append(matched_b)

    return pd.Series(assigned, index=df.index)

def _assign_transport_shifts(
    df: pd.DataFrame,
    morning_lbl: str,
    afternoon_lbl: str,
    morning_ratio_pct: int
) -> pd.Series:
    """Phân bổ CA GIAO HÀNG, không dựa vào giờ nhập kho hay mẻ."""
    assigned = pd.Series(index=df.index, dtype="object")
    undecided_indices = []

    for idx, row in df.iterrows():
        s_raw = str(row.get("SHIFT") or "").strip().lower()
        note_raw = str(row.get("DELIVERY_NOTE") or "").strip().lower()

        if any(k in s_raw for k in ["chiều", "pm", "tối", "đêm"]) or any(k in note_raw for k in ["buổi chiều", "chiều", "sau 18h", "sau 17h", "sau 12h", "tối"]):
            assigned.loc[idx] = afternoon_lbl
        elif any(k in s_raw for k in ["sáng", "am"]) or any(k in note_raw for k in ["buổi sáng", "sáng", "hành chính"]):
            assigned.loc[idx] = morning_lbl
        else:
            undecided_indices.append(idx)

    if undecided_indices:
        sub = df.loc[undecided_indices].copy()
        # Thứ tự giả ngẫu nhiên nhưng cố định theo mã đơn (không theo giờ nhập kho)
        sub["_key"] = sub["ORDER_ID"].astype(str).apply(lambda x: zlib.crc32(x.encode("utf-8")))
        sub = sub.sort_values("_key")

        n_m_target = int(round(len(df) * (morning_ratio_pct / 100.0)))
        current_m = int((assigned == morning_lbl).sum())
        need_m = max(0, min(len(sub), n_m_target - current_m))

        assigned.loc[sub.index[:need_m]] = morning_lbl
        assigned.loc[sub.index[need_m:]] = afternoon_lbl

    return assigned

URGENT_KEYWORDS = ["hỏa tốc", "hoả tốc", "hoa toc", "giao gấp", "khẩn", "express", "urgent"]

def detect_urgent(text) -> bool:
    s = str(text or "").lower()
    if any("không " + k in s for k in URGENT_KEYWORDS):
        return False
    return any(k in s for k in URGENT_KEYWORDS)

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
    st.header("🧩 Phân Tích Đơn Hàng: Trần Thời Gian Nhập Kho & Ca Vận Chuyển")
    st.caption("📊 *Tách bạch dứt khoát: **Mẻ Nhập Kho** chỉ chia trong giới hạn đến đơn cuối cùng của toàn bộ pool; **Ca Sáng / Ca Chiều** là **Ca Vận Chuyển** đi giao hàng.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng sạch trong Pool. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    raw = st.session_state["ord_final_df"]
    text = pd.Series("", index=raw.index)
    for col in ("STATUS", "TINH_TRANG", "TÌNH_TRẠNG", "DELIVERY_NOTE"):
        if col in raw.columns:
            text = text + " | " + raw[col].fillna("").astype(str)
    raw["HOA_TOC"] = text.apply(detect_urgent)

    needed_cols = [
        "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "INBOUND_TIME", "SHIFT", "DELIVERY_NOTE",
        "PRODUCT_ID", "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "SHIPPING_FEE", "COD_AMOUNT"
    ]
    df_orders = st.session_state["ord_final_df"].reindex(columns=needed_cols)
    df_orders["TOTAL_VOLUME_M3"] = to_float_series(df_orders["TOTAL_VOLUME_M3"])
    df_orders["TOTAL_WEIGHT_KG"] = to_float_series(df_orders["TOTAL_WEIGHT_KG"])
    df_orders["SHIPPING_FEE"]    = to_float_series(df_orders["SHIPPING_FEE"])
    df_orders["COD_AMOUNT"]      = to_float_series(df_orders["COD_AMOUNT"])
    df_orders["QUANTITY"]        = np.maximum(1, np.trunc(to_float_series(df_orders["QUANTITY"]))).astype("int64")
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)

    # ========================================================================
    # 0. TÁCH BẠCH TRẦN NHẬP KHO & CA VẬN CHUYỂN
    # ========================================================================
    st.markdown("### ⏰ 0. Thiết Lập Trần Nhập Kho & Ca Vận Chuyển")

    col_inb, col_tr = st.columns([1.2, 2.2])
    with col_inb:
        st.markdown("**📥 A. Giới Hạn Nhập Kho**")
        inb_ceiling = st.time_input(
            "🛑 Trần thời gian nhập kho tối đa:",
            value=dt.time(11, 0),
            help="Hệ thống tự lấy giờ đơn cuối cùng của toàn bộ pool (không vượt quá trần này) làm mốc kết thúc chia mẻ.",
            key="cfg_inb_ceiling"
        )
        buffer_mins = st.number_input(
            "⏱️ Đệm xử lý sau đơn cuối mỗi mẻ (phút):",
            min_value=0, max_value=60, value=15, step=5,
            key="cfg_batch_buffer_mins"
        )

    with col_tr:
        st.markdown("**🚚 B. Khung Giờ Ca Vận Chuyển (Giao Hàng)**")
        t1, t2, t3, t4 = st.columns(4)
        m_start = t1.time_input("🌅 Bắt đầu Ca VC Sáng:", value=dt.time(6, 0), key="cfg_m_start")
        m_end   = t2.time_input("🌅 Kết thúc Ca VC Sáng:", value=dt.time(11, 0), key="cfg_m_end")
        a_start = t3.time_input("🌇 Bắt đầu Ca VC Chiều:", value=dt.time(13, 0), key="cfg_a_start")
        a_end   = t4.time_input("🌇 Kết thúc Ca VC Chiều:", value=dt.time(18, 0), key="cfg_a_end")

    morning_lbl = f"Ca Vận Chuyển Sáng ({m_start.strftime('%H:%M')} - {m_end.strftime('%H:%M')})"
    afternoon_lbl = f"Ca Vận Chuyển Chiều ({a_start.strftime('%H:%M')} - {a_end.strftime('%H:%M')})"
    shift_options = [morning_lbl, afternoon_lbl]

    st.session_state["shift_windows"] = {
        morning_lbl:   (m_start.hour * 60 + m_start.minute, m_end.hour * 60 + m_end.minute),
        afternoon_lbl: (a_start.hour * 60 + a_start.minute, a_end.hour * 60 + a_end.minute),
    }
    st.session_state["batch_buffer_mins"] = int(buffer_mins)

    # ========================================================================
    # 1. CHIA MẺ NHẬP KHO TRONG GIỚI HẠN POOL & PHÂN BỔ CA VẬN CHUYỂN
    # ========================================================================
    st.divider()
    st.markdown("### 🗂️ 1. Chia Mẻ Nhập Kho (Trong Giới Hạn Pool) & Phân Bổ Ca Vận Chuyển")

    pool_s_min, pool_e_min = _get_inbound_bounds(df_orders, inb_ceiling)
    pool_span = max(1, pool_e_min - pool_s_min)
    suggested_n = max(2, min(5, math.ceil(pool_span / 35)))

    st.info(
        f"📥 **Dải thời gian nhập kho thực tế của toàn bộ {len(df_orders)} đơn:** "
        f"`{_min_to_hhmm(pool_s_min)}` (đơn đầu tiên) ➔ **`{_min_to_hhmm(pool_e_min)}`** (trần đơn cuối cùng toàn pool, kéo dài `{pool_span} phút`). "
        f"Hệ thống chỉ chia mẻ nằm gọn trong khung này!"
    )

    col_b1, col_b2 = st.columns([1.15, 2.35])
    with col_b1:
        num_batches = st.number_input(
            "🔢 Số lượng mẻ nhập kho muốn chia:",
            min_value=1,
            max_value=max(1, min(10, len(df_orders))),
            value=min(suggested_n, len(df_orders)),
            step=1,
            key="solving_num_batches"
        )
        morning_ratio = st.slider(
            "⚖️ Tỷ lệ Ca Vận Chuyển Sáng (%):",
            min_value=10, max_value=90, value=50, step=5,
            help="Tỷ lệ phân bổ đơn đi giao ở Ca Vận Chuyển Sáng (phần còn lại giao Ca Vận Chuyển Chiều).",
            key="solving_morning_ratio"
        )
        recalc_btn = st.button("🔄 Tính lại Mẻ & Ca Vận Chuyển", use_container_width=True, key="btn_auto_split_batch")

    sched_key = "solving_batch_schedule_df"
    sched_sig_key = "solving_batch_sig"
    cur_sig = (num_batches, pool_s_min, pool_e_min)

    if sched_key not in st.session_state or st.session_state.get(sched_sig_key) != cur_sig or recalc_btn:
        st.session_state[sched_key] = _build_strict_inbound_schedule(df_orders, num_batches, inb_ceiling)
        st.session_state[sched_sig_key] = cur_sig

    with col_b2:
        st.caption(f"📥 **Khung giờ các Mẻ Nhập Kho** *(Giới hạn đến trần `{_min_to_hhmm(pool_e_min)}` — có thể chỉnh tay)*:")
        edited_schedule = st.data_editor(
            st.session_state[sched_key],
            num_rows="fixed",
            use_container_width=True,
            disabled=["BATCH_ID"],
            column_config={
                "BATCH_ID":   st.column_config.TextColumn("Tên Mẻ", width="small"),
                "START_TIME": st.column_config.TimeColumn("🟢 Bắt đầu nhập kho", format="HH:mm", required=True),
                "END_TIME":   st.column_config.TimeColumn("🔴 Đơn cuối mẻ (Trần mẻ)", format="HH:mm", required=True),
                "NOTE":       st.column_config.TextColumn("Ghi chú đợt nhập kho"),
            },
            key="batch_schedule_editor"
        )
        st.session_state[sched_key] = edited_schedule

    batch_names = edited_schedule["BATCH_ID"].tolist()

    assigned_batches = _assign_orders_within_inbound_bounds(df_orders, edited_schedule)
    st.session_state["ord_final_df"]["BATCH"] = assigned_batches
    df_orders["BATCH"] = assigned_batches

    need_shift_recalc = (
        recalc_btn
        or "SHIFT_NORMALIZED_DONE" not in st.session_state
        or not set(st.session_state["ord_final_df"]["SHIFT"].dropna()).issubset(set(shift_options))
    )
    if need_shift_recalc:
        assigned_shifts = _assign_transport_shifts(df_orders, morning_lbl, afternoon_lbl, morning_ratio)
        st.session_state["ord_final_df"]["SHIFT"] = assigned_shifts
        st.session_state["SHIFT_NORMALIZED_DONE"] = True
        df_orders["SHIFT"] = assigned_shifts
    else:
        df_orders["SHIFT"] = st.session_state["ord_final_df"]["SHIFT"]

    # ========================================================================
    # 2. TỔNG HỢP MẺ NHẬP KHO & MỐC SẴN SÀNG VẬN CHUYỂN (+15 PHÚT)
    # ========================================================================
    st.markdown("#### 📦 Tổng Hợp Mẻ Nhập Kho & Mốc Sẵn Sàng Vận Chuyển")

    df_orders["_inb_min"] = df_orders["INBOUND_TIME"].apply(_hhmm_to_min)

    batch_agg = (
        df_orders.groupby("BATCH", as_index=False)
        .agg(
            SO_DON=("ORDER_ID", "count"),
            DON_VC_SANG=("SHIFT", lambda s: int((s == morning_lbl).sum())),
            DON_VC_CHIEU=("SHIFT", lambda s: int((s == afternoon_lbl).sum())),
            TONG_THE_TICH_M3=("TOTAL_VOLUME_M3", "sum"),
            TONG_TRONG_TAI_KG=("TOTAL_WEIGHT_KG", "sum"),
            TONG_PHI_SHIP=("SHIPPING_FEE", "sum"),
            LAST_INBOUND_MIN=("_inb_min", "max")
        )
    )
    batch_summary = pd.merge(
        edited_schedule[["BATCH_ID", "START_TIME", "END_TIME", "NOTE"]],
        batch_agg,
        left_on="BATCH_ID",
        right_on="BATCH",
        how="left"
    ).drop(columns=["BATCH"])

    batch_summary[["SO_DON", "DON_VC_SANG", "DON_VC_CHIEU"]] = batch_summary[["SO_DON", "DON_VC_SANG", "DON_VC_CHIEU"]].fillna(0).astype(int)
    batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP"]] = batch_summary[["TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP"]].fillna(0.0)

    ready_mins_map = {}
    win_str_map = {}
    ready_str_list = []

    for _, r in batch_summary.iterrows():
        b_id = r["BATCH_ID"]
        st_t, en_t = r["START_TIME"], r["END_TIME"]
        sched_end_m = en_t.hour * 60 + en_t.minute if isinstance(en_t, dt.time) else pool_e_min
        actual_last_m = int(r["LAST_INBOUND_MIN"]) if pd.notna(r["LAST_INBOUND_MIN"]) else sched_end_m

        last_inb_m = actual_last_m if r["SO_DON"] > 0 else sched_end_m
        ready_m = last_inb_m + int(buffer_mins)

        ready_mins_map[b_id] = ready_m
        win_str_map[b_id] = f"{st_t.strftime('%H:%M')} ➔ {en_t.strftime('%H:%M')}"
        ready_str_list.append(f"{_min_to_hhmm(ready_m)} (Đơn cuối {_min_to_hhmm(last_inb_m)} + {buffer_mins}p)")

    batch_summary["KHUNG_GIO_NHAP_KHO"] = batch_summary["BATCH_ID"].map(win_str_map)
    batch_summary["MOC_XUAT_BEN_SAN_SANG"] = ready_str_list

    st.session_state["batch_ready_mins_map"] = ready_mins_map

    late = df_orders[(df_orders["SHIFT"] == morning_lbl)
                     & (df_orders["BATCH"].map(ready_mins_map) >= m_end.hour * 60 + m_end.minute)]
    if not late.empty:
        st.warning(f"⚠️ {len(late)} đơn chọn ca sáng nhưng hàng chỉ sẵn sàng khi ca sáng đã hết. Hãy chuyển các đơn này sang ca chiều.")
    st.session_state["ord_final_df"]["BATCH_WINDOW"] = st.session_state["ord_final_df"]["BATCH"].map(win_str_map)

    st.dataframe(
        batch_summary[[
            "BATCH_ID", "KHUNG_GIO_NHAP_KHO", "MOC_XUAT_BEN_SAN_SANG",
            "SO_DON", "DON_VC_SANG", "DON_VC_CHIEU",
            "TONG_THE_TICH_M3", "TONG_TRONG_TAI_KG", "TONG_PHI_SHIP"
        ]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "BATCH_ID":              st.column_config.TextColumn("Mẻ Nhập Kho"),
            "KHUNG_GIO_NHAP_KHO":    st.column_config.TextColumn("📥 Khung Nhập Kho"),
            "MOC_XUAT_BEN_SAN_SANG": st.column_config.TextColumn(f"🚀 Xuất Bến Sớm Nhất (+{buffer_mins}p)"),
            "SO_DON":                st.column_config.NumberColumn("Tổng Đơn Mẻ", format="%d đơn"),
            "DON_VC_SANG":           st.column_config.NumberColumn("🌅 Ca VC Sáng", format="%d"),
            "DON_VC_CHIEU":          st.column_config.NumberColumn("🌇 Ca VC Chiều", format="%d"),
            "TONG_THE_TICH_M3":      st.column_config.NumberColumn("Thể Tích (m³)", format="%.3f"),
            "TONG_TRONG_TAI_KG":     st.column_config.NumberColumn("Trọng Lượng (kg)", format="%.1f"),
            "TONG_PHI_SHIP":         st.column_config.NumberColumn("Doanh Thu Ship", format="%,.0f đ"),
        }
    )

    st.markdown("#### ⚡ Đơn Hỏa Tốc & Đơn Nặng")
    urgent = raw["HOA_TOC"]
    heavy_limit = st.number_input("⚖️ Ngưỡng đơn nặng (kg):", min_value=1.0, value=50.0, step=5.0, key="cfg_heavy_kg")
    st.session_state["heavy_limit_kg"] = float(heavy_limit)
    heavy = df_orders[df_orders["TOTAL_WEIGHT_KG"] > heavy_limit]
    u1, u2, u3 = st.columns(3)
    u1.metric("⚡ Đơn hỏa tốc", f"{int(urgent.sum())} đơn ({urgent.mean() * 100:.1f}%)")
    u2.metric("📦 Không hỏa tốc", f"{int((~urgent).sum())} đơn ({(~urgent).mean() * 100:.1f}%)")
    u3.metric("🚛 Đơn nặng", f"{len(heavy)} đơn / {heavy['TOTAL_WEIGHT_KG'].sum():,.0f} kg")
    if not heavy.empty:
        st.info("🚛 Đề xuất: điều đội xe lớn cho nhóm đơn nặng dưới đây (Tab 3 chỉ xếp các đơn này lên xe lớn).")
        st.dataframe(heavy[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "BATCH", "SHIFT", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3"]],
                     hide_index=True, use_container_width=True)

    # ========================================================================
    # 3. BẢNG ĐIỀU PHỐI CHI TIẾT ĐƠN HÀNG
    # ========================================================================
    st.divider()
    st.markdown("### 📋 2. Bảng Điều Phối Chi Tiết Đơn Hàng (Mẻ Nhập Kho & Ca Vận Chuyển)")

    f1, f2 = st.columns(2)
    with f1:
        selected_batch = st.selectbox(
            "📥 Lọc theo Mẻ nhập kho:",
            options=["Tất cả các mẻ", *batch_names],
            index=0,
            key="solving_filter_batch"
        )
    with f2:
        selected_shift = st.selectbox(
            "🚚 Lọc theo Ca vận chuyển:",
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
        "BATCH", "INBOUND_TIME", "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "PROVINCE",
        "SHIFT", "DELIVERY_NOTE", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "SHIPPING_FEE"
    ]
    locked_cols = [c for c in display_cols if c not in ("SHIFT", "BATCH")]

    edited_df = st.data_editor(
        view_df[display_cols],
        num_rows="fixed",
        use_container_width=True,
        disabled=locked_cols,
        column_config={
            "BATCH":           st.column_config.SelectboxColumn("📥 Mẻ Nhập Kho", options=batch_names, required=True, width="small"),
            "INBOUND_TIME":    st.column_config.TextColumn("Giờ Nhập Kho", width="small"),
            "ORDER_ID":        st.column_config.TextColumn("Mã Đơn", pinned=True),
            "CUSTOMER_NAME":   st.column_config.TextColumn("Khách Hàng"),
            "LOCATION":        st.column_config.TextColumn("Địa Chỉ Giao"),
            "PROVINCE":        st.column_config.TextColumn("Tỉnh/Thành"),
            "SHIFT":           st.column_config.SelectboxColumn("🚚 Ca Vận Chuyển", options=shift_options, required=True, width="medium"),
            "DELIVERY_NOTE":   st.column_config.TextColumn("Ghi Chú Giao"),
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
        _render_pie(edited_df, "BATCH", "Số Lượng Đơn Theo Mẻ Nhập Kho", palette=px.colors.qualitative.Set2)
    with c2:
        _render_pie(edited_df, "PROVINCE", "Số Lượng Đơn Theo Tỉnh/Thành", palette=px.colors.qualitative.Pastel)
    with c3:
        _render_pie(edited_df, "SHIFT", "Số Lượng Đơn Theo Ca Vận Chuyển", palette=px.colors.qualitative.Set3)

    st.divider()
    st.markdown("### 📦 4. Phân Bổ Theo Đơn Vị: THỂ TÍCH (m³)")
    c4, c5, c6 = st.columns(3)
    with c4:
        _render_pie(edited_df, "BATCH", "Thể Tích (m³) Theo Mẻ Nhập Kho", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Set2)
    with c5:
        _render_pie(edited_df, "PROVINCE", "Thể Tích (m³) Theo Tỉnh/Thành", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Bold)
    with c6:
        _render_pie(edited_df, "SHIFT", "Thể Tích (m³) Theo Ca Vận Chuyển", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Safe)

    st.divider()
    st.markdown("### ⚖️ 5. Phân Bổ Theo Đơn Vị: TRỌNG LƯỢNG (kg)")
    c7, c8, c9 = st.columns(3)
    with c7:
        _render_pie(edited_df, "BATCH", "Trọng Lượng (kg) Theo Mẻ Nhập Kho", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Set2)
    with c8:
        _render_pie(edited_df, "PROVINCE", "Trọng Lượng (kg) Theo Tỉnh/Thành", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Prism)
    with c9:
        _render_pie(edited_df, "SHIFT", "Trọng Lượng (kg) Theo Ca Vận Chuyển", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Vivid)

    del df_orders, view_df, edited_df, batch_summary
    free_memory()
