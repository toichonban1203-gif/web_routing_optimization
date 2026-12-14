# -*- coding: utf-8 -*-
import datetime as dt
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from modules.utils_master import parse_num, free_memory, to_float_series
from modules3.matrix_runner import (
    NO_CLUSTER_LABEL,
    CLUSTER_METHODS,
    ALL_CLUSTER_OPTIONS,
    ROUTING_METHODS,
    VALID_COMBO_KEYS,
    run_methods_matrix,
    compute_weighted_ranking,
)
from modules3.routing_timeline import render_dispatch_timeline, _fetch_osrm_road_geometry, ROUTE_PALETTE

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
ORD_NUM_COLS = ["TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT"]

DEFAULT_DISTRICT_MAP_DF = pd.DataFrame([
    {"Từ khóa Quận/Huyện": "hoàn kiếm",    "Tên Cụm": "Cụm 1: Trung Tâm Lõi"},
    {"Từ khóa Quận/Huyện": "ba đình",      "Tên Cụm": "Cụm 1: Trung Tâm Lõi"},
    {"Từ khóa Quận/Huyện": "đống đa",      "Tên Cụm": "Cụm 1: Trung Tâm Lõi"},
    {"Từ khóa Quận/Huyện": "hai bà trưng", "Tên Cụm": "Cụm 2: Phía Nam & Đông"},
    {"Từ khóa Quận/Huyện": "hoàng mai",    "Tên Cụm": "Cụm 2: Phía Nam & Đông"},
    {"Từ khóa Quận/Huyện": "long biên",    "Tên Cụm": "Cụm 2: Phía Nam & Đông"},
    {"Từ khóa Quận/Huyện": "cầu giấy",     "Tên Cụm": "Cụm 3: Phía Tây"},
    {"Từ khóa Quận/Huyện": "thanh xuân",   "Tên Cụm": "Cụm 3: Phía Tây"},
    {"Từ khóa Quận/Huyện": "nam từ liêm",  "Tên Cụm": "Cụm 3: Phía Tây"},
    {"Từ khóa Quận/Huyện": "bắc từ liêm",  "Tên Cụm": "Cụm 3: Phía Tây"},
    {"Từ khóa Quận/Huyện": "tây hồ",       "Tên Cụm": "Cụm 3: Phía Tây"},
    {"Từ khóa Quận/Huyện": "hà đông",      "Tên Cụm": "Cụm 4: Vành Đai & Ngoại Thành"},
    {"Từ khóa Quận/Huyện": "thanh trì",    "Tên Cụm": "Cụm 4: Vành Đai & Ngoại Thành"},
    {"Từ khóa Quận/Huyện": "gia lâm",      "Tên Cụm": "Cụm 4: Vành Đai & Ngoại Thành"},
    {"Từ khóa Quận/Huyện": "đông anh",     "Tên Cụm": "Cụm 4: Vành Đai & Ngoại Thành"},
])


# ============================================================================
# 🎨 HELPER VẼ THẺ KPI Ô VUÔNG CHỮ TO MÀU SINH ĐỘNG
# ============================================================================
def _render_kpi_cards(cards: list[dict], cols_per_row: int = 4):
    for start in range(0, len(cards), cols_per_row):
        row_cards = cards[start:start + cols_per_row]
        cols = st.columns(len(row_cards))
        for col, c in zip(cols, row_cards):
            bg = c.get("bg", "#F8FAFC")
            border = c.get("border", "#CBD5E1")
            accent = c.get("accent", "#0F172A")
            icon = c.get("icon", "📊")
            col.markdown(
                f"""
                <div style="
                    background: {bg};
                    border: 2px solid {border};
                    border-radius: 14px;
                    padding: 16px 18px;
                    margin-bottom: 12px;
                    box-shadow: 0 3px 8px rgba(15, 23, 42, 0.05);
                    min-height: 132px;
                    display: flex;
                    flex-direction: column;
                    justify-content: space-between;
                ">
                    <div style="font-size: 13px; font-weight: 700; color: #334155; text-transform: uppercase; letter-spacing: 0.3px;">
                        {icon} {c['title']}
                    </div>
                    <div style="font-size: 27px; font-weight: 800; color: {accent}; line-height: 1.2; margin: 6px 0;">
                        {c['value']}
                    </div>
                    <div style="font-size: 12.5px; font-weight: 600; color: #475569;">
                        {c.get('sub', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================================
# 🛡️ 1. CHUẨN HÓA ĐẦU VÀO & MA TRẬN OSRM DÙNG CHUNG
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str, keep_cols: list) -> pd.DataFrame:
    clean = df.reindex(columns=keep_cols)
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[clean["LAT"].between(8.0, 24.5) & clean["LNG"].between(102.0, 110.0)]
    clean[id_col] = clean[id_col].astype(str).str.strip()
    return clean[clean[id_col] != ""].drop_duplicates(subset=[id_col]).reset_index(drop=True)


def _hhmm_to_min(hhmm_str) -> float:
    s = str(hhmm_str or "").strip()
    if ":" not in s:
        return 360.0
    try:
        parts = s.split(":")
        return int(parts[0]) * 60.0 + int(parts[1])
    except Exception:
        return 360.0


def _get_batch_ready_min(batch_id: str, batch_window: str = "") -> float:
    buffer_m = float(st.session_state.get("batch_buffer_mins", 15))
    ready_map = st.session_state.get("batch_ready_mins_map", {})
    if batch_id in ready_map:
        return float(ready_map[batch_id])
    if "➔" in str(batch_window):
        try:
            hh, mm = str(batch_window).split("➔")[1].strip().split(":")[:2]
            return int(hh) * 60.0 + int(mm) + buffer_m
        except Exception:
            pass
    return 510.0


@st.cache_data(ttl=1800, max_entries=3, show_spinner=False)
def fetch_osrm_matrix_cached(coords_tuple: tuple, chunk_size: int = 45) -> np.ndarray:
    """Tính ma trận khoảng cách OSRM một lần duy nhất cho toàn bộ điểm."""
    n = len(coords_tuple)
    dist_km = np.zeros((n, n), dtype=np.float64)
    coords = [f"{lng:.6f},{lat:.6f}" for lat, lng in coords_tuple]

    with requests.Session() as session:
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            for d0 in range(0, n, chunk_size):
                d1 = min(d0 + chunk_size, n)
                local = list(range(s0, s1)) + [i for i in range(d0, d1) if not (s0 <= i < s1)]
                pos = {node: k for k, node in enumerate(local)}
                resp = session.get(
                    f"{OSRM_TABLE_URL}/{';'.join(coords[i] for i in local)}",
                    params={
                        "sources": ";".join(str(pos[i]) for i in range(s0, s1)),
                        "destinations": ";".join(str(pos[i]) for i in range(d0, d1)),
                        "annotations": "distance",
                    },
                    timeout=25,
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("code") != "Ok" or "distances" not in data:
                    raise RuntimeError(f"OSRM lỗi: {data.get('message', 'Không xác định')}")
                block = np.array(data["distances"], dtype=np.float64) / 1000.0
                dist_km[s0:s1, d0:d1] = np.where(np.isfinite(block) & (block >= 0), np.round(block, 3), 9999.0)

    np.fill_diagonal(dist_km, 0.0)
    return dist_km


def _load_shared_inputs():
    missing = [
        lbl for key, lbl in [("fleet_final_df", "Hạm đội xe"), ("wh_final_df", "Danh sách kho"), ("ord_final_df", "Danh sách đơn hàng")]
        if key not in st.session_state or st.session_state[key].empty
    ]
    if missing:
        st.error("⛔ Thiếu dữ liệu đầu vào từ Tab 1: **" + ", ".join(missing) + "**.")
        return None

    df_wh = _sanitize_geo_df(st.session_state["wh_final_df"], "ID_WAREHOUSE", ["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG"])
    df_ord = _sanitize_geo_df(
        st.session_state["ord_final_df"], "ORDER_ID",
        ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "DELIVERY_NOTE", "INBOUND_TIME", "BATCH", "BATCH_WINDOW", *ORD_NUM_COLS, "LAT", "LNG", "HOA_TOC"],
    )
    df_ord["HOA_TOC"] = df_ord["HOA_TOC"].fillna(False).astype(bool)
    for c in ORD_NUM_COLS:
        df_ord[c] = to_float_series(df_ord[c])

    df_ord["BATCH"] = df_ord["BATCH"].fillna("Mẻ 1").astype(str).str.strip().replace("", "Mẻ 1")
    df_ord["BATCH_WINDOW"] = df_ord["BATCH_WINDOW"].fillna("07:00 ➔ 08:15").astype(str).str.strip()
    df_ord["INBOUND_MIN"] = df_ord["INBOUND_TIME"].apply(_hhmm_to_min)
    df_ord["READY_MIN"] = [_get_batch_ready_min(b, w) for b, w in zip(df_ord["BATCH"], df_ord["BATCH_WINDOW"])]

    veh_cols = ["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]
    df_veh = st.session_state["fleet_final_df"].reindex(columns=veh_cols)
    for c in ["MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST"]:
        df_veh[c] = to_float_series(df_veh[c])
    df_veh["MAX_DISTANCE"] = df_veh["MAX_DISTANCE"].apply(lambda x: parse_num(x) or 150.0)
    df_veh = df_veh[(df_veh["MAX_WEIGHT_KG"] > 0) & (df_veh["MAX_VOLUME_M3"] > 0)].reset_index(drop=True)

    if df_wh.empty or df_veh.empty or df_ord.empty:
        st.error("⛔ Dữ liệu Kho, Xe hoặc Đơn hàng hợp lệ đang trống!")
        return None

    total_uploaded = int(st.session_state.get("ord_total_uploaded", len(df_ord)))
    return df_wh, df_ord, df_veh, max(total_uploaded, len(df_ord))


# ============================================================================
# ⚙️ 2. CẤU HÌNH SÂN CHƠI CHUNG & LỰA CHỌN CÓ / KHÔNG PHÂN CỤM
# ============================================================================
def _render_shared_config(pr_cfg: dict, df_veh: pd.DataFrame) -> tuple[dict, list[tuple[str, str]], bool]:
    st.markdown("### ⚙️ 1. Cấu Hình Sân Chơi Chung & Chế Độ Phân Cụm")

    # Thanh chọn chế độ Có phân cụm hay Không phân cụm nổi bật
    cluster_mode = st.radio(
        "🧩 Chế độ gom cụm trước khi định tuyến:",
        [
            "✅ Có phân cụm (6 phương án: Gán cứng / Theo thời gian / K-Medoids × NN / OR-Tools)",
            "⚡ Không phân cụm (2 phương án: Chạy thẳng toàn bộ đơn trong mẻ với NN / OR-Tools)",
        ],
        index=0,
        horizontal=True,
        key="m6_cluster_mode_toggle",
    )
    use_clustering = cluster_mode.startswith("✅")

    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1.2, 1.2])
    run_date = c1.date_input(
        "📅 Ngày vận hành (YYYY-MM-DD):",
        value=dt.date.today(),
        format="YYYY-MM-DD",
        key="m6_run_date",
    )
    weekday_idx = run_date.weekday()
    weekday_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ Nhật"]
    speed_divisor = 2.0 if weekday_idx in (0, 4) else 1.5
    c1.caption(f"🗓️ **{run_date.strftime('%d/%m/%Y')} ({weekday_names[weekday_idx]})** ➔ Chia vận tốc **{speed_divisor}x**")

    base_speed = c2.number_input(
        "🚀 Vận tốc cơ sở TB (km/h):", min_value=10.0, max_value=80.0,
        value=float(pr_cfg.get("avg_base_speed_kmh", 35.0) or 35.0), step=1.0, key="m6_base_spd"
    )
    service_mins = c3.number_input(
        "⏱️ Bốc/dỡ mỗi điểm (phút):", min_value=1.0, max_value=30.0, value=3.0, step=0.5, key="m6_srv"
    )
    time_limit_sec = c4.number_input(
        "⏱️ Time Limit OR-Tools (giây/cụm):", min_value=1, max_value=20, value=3, step=1, key="m6_tlim"
    )

    k1, k2, k3, k4 = st.columns([1.1, 1.1, 1.1, 1.4])
    moto_cap = k1.number_input("🏍️ Tối đa đơn/Xe máy:", min_value=10, max_value=200, value=60, step=5, key="m6_moto_cap")
    van_cap = k2.number_input("🚐 Tối đa đơn/Xe Van:", min_value=20, max_value=400, value=120, step=10, key="m6_van_cap")
    angle_weight = k3.slider(
        "🥧 Trọng số góc Pie-Cake:", 0.0, 1.0, 0.65, 0.05,
        disabled=not use_clustering, key="m6_angle_w"
    )
    seed = k4.number_input("🎲 Seed cố định (Reproducible):", min_value=1, max_value=9999, value=42, step=1, key="m6_seed")

    t1, t2, t3, t4 = st.columns([1.1, 1.1, 1.1, 1.6])
    biz_start = t1.time_input("🕗 Bắt đầu giờ nhận hàng:", value=dt.time(8, 30), key="m6_biz_start")
    biz_end = t2.time_input("🕠 Kết thúc giờ nhận hàng:", value=dt.time(17, 30), key="m6_biz_end")
    fill_penalty = t3.number_input("📦 Phạt ép đầy xe (đ/kg):", min_value=0, value=2500, step=200, key="m6_fill_pen")
    fc_once = t4.radio(
        "💰 Tính Fixed Cost xe nội bộ:",
        ["Tính 1 lần / Ngày", "Tính trên mỗi chuyến"],
        index=0, horizontal=True, key="m6_fc_mode"
    ) == "Tính 1 lần / Ngày"

    district_map = {}
    if use_clustering:
        with st.expander("📍 Bảng ánh xạ Quận/Huyện cho phương pháp Gán cứng (Tùy chỉnh)", expanded=False):
            st.caption("Các địa chỉ không khớp từ khóa Quận/Huyện sẽ tự động gán về tâm cụm gần nhất.")
            edited_dist_df = st.data_editor(
                DEFAULT_DISTRICT_MAP_DF, num_rows="dynamic", use_container_width=True, key="m6_district_editor"
            )
        district_map = {
            str(r["Từ khóa Quận/Huyện"]).strip().lower(): str(r["Tên Cụm"]).strip()
            for _, r in edited_dist_df.iterrows()
            if str(r.get("Từ khóa Quận/Huyện") or "").strip() and str(r.get("Tên Cụm") or "").strip()
        }

    spd_matrix = pr_cfg.get("fleet_speed_matrix", [])
    base_lookup = {}
    for r in spd_matrix:
        vid = str(r.get("ID_VEHICLE") or "").strip()
        vals = [float(r.get(k) or 0) for k in ("SPD_CORE", "SPD_ARTERIAL", "SPD_SATELLITE", "SPD_SUBURBAN") if float(r.get(k) or 0) > 0]
        if vid and vals:
            base_lookup[vid] = float(np.mean(vals))

    vehicles_base = []
    for _, v in df_veh.iterrows():
        vid = str(v["ID_VEHICLE"]).strip()
        t_name = str(v.get("TRUCK") or "").lower()
        w_kg = float(v["MAX_WEIGHT_KG"])
        max_ord = int(van_cap) if ("van" in t_name or "tải" in t_name or w_kg > 150.0) else int(moto_cap)
        eff_spd = round(max(8.0, base_lookup.get(vid, base_speed) / speed_divisor), 2)
        vehicles_base.append({
            "ID_VEHICLE": vid,
            "TRUCK": str(v["TRUCK"]),
            "MAX_WEIGHT_KG": w_kg,
            "MAX_VOLUME_M3": float(v["MAX_VOLUME_M3"]),
            "FIXED_COST": float(v["FIXED_COST"]),
            "VARIABLE_COST": float(v["VARIABLE_COST"]),
            "MAX_DISTANCE": float(v["MAX_DISTANCE"]),
            "MAX_ORDERS": max_ord,
            "EFF_SPEED_KMH": eff_spd,
        })

    cfg = {
        "run_date": run_date.strftime("%Y-%m-%d"),
        "weekday_label": f"{weekday_names[weekday_idx]} (chia {speed_divisor}x)",
        "service_mins": float(service_mins),
        "time_limit_sec": int(time_limit_sec),
        "angle_weight": float(angle_weight),
        "seed": int(seed),
        "biz_start_min": biz_start.hour * 60.0 + biz_start.minute,
        "biz_end_min": biz_end.hour * 60.0 + biz_end.minute,
        "fill_penalty": float(fill_penalty),
        "fc_once_per_day": fc_once,
        "district_map": district_map,
        "vehicles_base": vehicles_base,
    }

    st.divider()
    if use_clustering:
        b1, b2, b3, b4 = st.columns([1.3, 1.3, 1.4, 1.6])
        sel_c = b1.selectbox("Chọn Phân cụm:", CLUSTER_METHODS, index=2, key="m6_pick_c")
        sel_r = b2.selectbox("Chọn Phân tuyến:", ROUTING_METHODS, index=1, key="m6_pick_r")
        run_one = b3.button("▶️ Chạy riêng 1 phương án", use_container_width=True, key="btn_run_1_method")
        run_all = b4.button("🚀 Chạy cả 6 phương án (Có phân cụm)", type="primary", use_container_width=True, key="btn_run_all_methods")
        combos_to_run = [(c, r) for c in CLUSTER_METHODS for r in ROUTING_METHODS] if run_all else [(sel_c, sel_r)]
    else:
        b1, b2, b3 = st.columns([1.4, 1.5, 1.7])
        sel_r = b1.selectbox("Chọn thuật toán Phân tuyến:", ROUTING_METHODS, index=1, key="m6_pick_r_nocl")
        run_one = b2.button("▶️ Chạy riêng 1 thuật toán", use_container_width=True, key="btn_run_1_nocl")
        run_all = b3.button("⚡ Chạy cả 2 phương án (Không phân cụm)", type="primary", use_container_width=True, key="btn_run_all_nocl")
        combos_to_run = [(NO_CLUSTER_LABEL, r) for r in ROUTING_METHODS] if run_all else [(NO_CLUSTER_LABEL, sel_r)]

    triggered = run_one or run_all
    return cfg, combos_to_run, triggered, run_all


# ============================================================================
# 🗺️ 3. BẢNG 3: HAI BẢN ĐỒ (CỤM & LỘ TRÌNH LAZY-LOAD)
# ============================================================================
def _render_two_maps(stops_list: list, routes_list: list, wh_row: dict, combo_key: str):
    if not stops_list or not routes_list:
        st.info("ℹ️ Không có dữ liệu tuyến để hiển thị bản đồ.")
        return

    df_s = pd.DataFrame(stops_list)
    df_r = pd.DataFrame(routes_list)

    m_f1, m_f2, m_f3 = st.columns([2.0, 1.3, 1.3])
    veh_opts = ["Tất cả các xe"] + sorted(df_r["Mã Xe"].unique().tolist())
    sel_veh = m_f1.selectbox("🚚 Lọc theo xe:", veh_opts, key=f"map6_veh_{combo_key}")
    use_road = m_f2.checkbox("🛣️ Bám đường thật OSRM (Lazy)", value=True, key=f"map6_road_{combo_key}")
    show_nums = m_f3.checkbox("🔢 Hiện số thứ tự điểm giao", value=False, key=f"map6_num_{combo_key}")

    if sel_veh != "Tất cả các xe":
        df_r = df_r[df_r["Mã Xe"] == sel_veh]
        df_s = df_s[df_s["Mã Xe"] == sel_veh]

    wh_lat, wh_lng = float(wh_row["LAT"]), float(wh_row["LNG"])
    center_lat, center_lng = float(df_s["LAT"].mean()), float(df_s["LNG"].mean())

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### 🧩 Bản Đồ Phân Cụm / Vùng Phục Vụ")
        fig_cl = go.Figure()
        fig_cl.add_trace(go.Scattermap(
            lat=[wh_lat], lon=[wh_lng], mode="markers+text",
            marker=dict(size=16, color="#111827"), text=[f"🏭 {wh_row['NAME']}"],
            textposition="top center", name="🏭 Kho Xuất Phát",
        ))
        is_piecake = "K-Medoids" in combo_key
        for idx, (cl_lbl, grp) in enumerate(df_s.groupby("Cụm", sort=False)):
            color = "#8B5CF6" if combo_key.startswith(NO_CLUSTER_LABEL) else ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
            if is_piecake:
                fig_cl.add_trace(go.Scattermap(
                    lat=[wh_lat, float(grp["LAT"].mean())],
                    lon=[wh_lng, float(grp["LNG"].mean())],
                    mode="lines", line=dict(width=1.5, color=color),
                    showlegend=False, hoverinfo="skip",
                ))
            hovers = [
                f"<b>{cl_lbl}</b><br>• Đơn: {r['Mã Đơn']} ({r['Nhóm POI']})<br>"
                f"• Khách: {r['Khách Hàng']}<br>• Địa chỉ: {r['Địa Chỉ']}"
                for _, r in grp.iterrows()
            ]
            fig_cl.add_trace(go.Scattermap(
                lat=grp["LAT"], lon=grp["LNG"], mode="markers",
                marker=dict(size=9, color=color, opacity=0.88),
                name=f"{cl_lbl} ({len(grp)} đơn)", hoverinfo="text", hovertext=hovers,
            ))
        fig_cl.update_layout(
            map=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lng), zoom=11.2),
            margin=dict(l=0, r=0, t=5, b=0), height=500,
            legend=dict(orientation="v", y=0.99, x=0.01, bgcolor="rgba(255,255,255,0.9)"),
        )
        st.plotly_chart(fig_cl, use_container_width=True, key=f"fig_cl_{combo_key}_{sel_veh}")

    with col_right:
        st.markdown("##### 🛣️ Bản Đồ Tuyến Đường Giao Hàng")
        fig_rt = go.Figure()
        fig_rt.add_trace(go.Scattermap(
            lat=[wh_lat], lon=[wh_lng], mode="markers+text",
            marker=dict(size=16, color="#111827"), text=[f"🏭 {wh_row['NAME']}"],
            textposition="top center", name="🏭 Kho Xuất Phát",
        ))
        for idx, (_, r_row) in enumerate(df_r.iterrows()):
            color = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
            t_stops = df_s[df_s["Mã Chuyến"] == r_row["Mã Chuyến"]].sort_values("Thứ Tự")
            if t_stops.empty:
                continue

            wps = [(wh_lat, wh_lng)] + list(zip(t_stops["LAT"], t_stops["LNG"])) + [(wh_lat, wh_lng)]
            if use_road and len(wps) <= 45:
                path_pts = _fetch_osrm_road_geometry(tuple((round(float(a), 5), round(float(b), 5)) for a, b in wps))
            else:
                path_pts = wps

            fig_rt.add_trace(go.Scattermap(
                lat=[p[0] for p in path_pts], lon=[p[1] for p in path_pts],
                mode="lines", line=dict(width=3.2, color=color),
                name=f"{r_row['Mã Xe']} | {r_row['Mẻ']} ({len(t_stops)} đơn)",
                legendgroup=f"g_{idx}",
                hoverinfo="text",
                hovertext=(
                    f"<b>🚚 {r_row['Mã Xe']} ({r_row['Loại Xe']})</b><br>"
                    f"• Chuyến: {r_row['Mã Chuyến']}<br>"
                    f"• Giờ: {r_row['Giờ Xuất']} ➔ {r_row['Giờ Về']} ({r_row['Quãng Đường (km)']} km)<br>"
                    f"• Chi phí: {r_row['Tổng Chi Phí (VNĐ)']:,.0f} đ | LN: {r_row['Lợi Nhuận (VNĐ)']:,.0f} đ"
                ),
            ))

            s_hovers = [
                f"<b>📦 #{int(s['Thứ Tự'])} — {s['Mã Đơn']} {'⚡' if s['Hỏa Tốc'] else ''}</b><br>"
                f"• Xe: {s['Mã Xe']} | Chuyến: {s['Mã Chuyến']}<br>"
                f"• Cụm: {s['Cụm']}<br>"
                f"• Khách: {s['Khách Hàng']} — {s['Địa Chỉ']}<br>"
                f"• Giờ đến/rời: <b>{s['Giờ Đến']} ➔ {s['Giờ Rời']}</b><br>"
                f"• Hàng: {s['Tải Trọng (kg)']} kg | {s['Thể Tích (m³)']} m³<br>"
                f"• Ship: {s['Phí Ship (VNĐ)']:,.0f} đ | COD: {s['Tiền COD (VNĐ)']:,.0f} đ"
                for _, s in t_stops.iterrows()
            ]
            fig_rt.add_trace(go.Scattermap(
                lat=t_stops["LAT"], lon=t_stops["LNG"],
                mode="markers+text" if show_nums else "markers",
                marker=dict(size=9, color=color),
                text=[f"#{int(x)}" for x in t_stops["Thứ Tự"]],
                textposition="top right",
                legendgroup=f"g_{idx}", showlegend=False,
                hoverinfo="text", hovertext=s_hovers,
            ))

        fig_rt.update_layout(
            map=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lng), zoom=11.2),
            margin=dict(l=0, r=0, t=5, b=0), height=500,
            legend=dict(orientation="v", y=0.99, x=0.01, bgcolor="rgba(255,255,255,0.9)"),
        )
        st.plotly_chart(fig_rt, use_container_width=True, key=f"fig_rt_{combo_key}_{sel_veh}")


# ============================================================================
# 📊 4. HIỂN THỊ BẢNG 1–3 (THẺ KPI Ô VUÔNG) & BẢNG 4 (BIỂU ĐỒ CỘT TRỰC QUAN)
# ============================================================================
@st.cache_data(max_entries=2, ttl=600, show_spinner=False)
def _export_methods_excel(summary_records: list, active_routes: list, active_stops: list) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(summary_records).to_excel(writer, sheet_name="SO_SANH_PHUONG_AN", index=False)
        if active_routes:
            pd.DataFrame(active_routes).to_excel(writer, sheet_name="CHI_TIET_TUYEN_DANG_CHON", index=False)
        if active_stops:
            pd.DataFrame(active_stops).drop(columns=["LAT", "LNG"], errors="ignore").to_excel(
                writer, sheet_name="CHI_TIET_DIEM_DANG_CHON", index=False
            )
    return buf.getvalue()


def _render_dashboard(wh_row: dict):
    raw_store = st.session_state.get("matrix_6_results")
    if not raw_store:
        return

    store = {k: v for k, v in raw_store.items() if k in VALID_COMBO_KEYS}
    if not store:
        return

    st.divider()
    available_keys = [
        f"{c} × {r}" for c in ALL_CLUSTER_OPTIONS for r in ROUTING_METHODS if f"{c} × {r}" in store
    ]
    active_key = st.selectbox(
        "🎯 Chọn phương án xem chi tiết (Bảng 1 ➔ Bảng 3):",
        options=available_keys,
        index=len(available_keys) - 1,
        key="m6_view_selector",
    )

    pack = store[active_key]
    m = pack["metrics"]

    # ------------------------------------------------------------------------
    # BẢNG 1: DAILY OPERATIONS OVERVIEW (THẺ KPI Ô VUÔNG MÀU + PHỄU)
    # ------------------------------------------------------------------------
    st.markdown(f"### 📥 Bảng 1: Daily Operations Overview — `{active_key}`")
    tot_up = m["Tổng Đơn Tải Lên"]
    tot_val = m["Đơn Hợp Lệ"]
    tot_disp = m["Đơn Xuất Kho"]
    tot_succ = m["Đơn Thành Công"]
    tot_unass = m.get("Đơn Chưa Xếp", max(0, tot_val - tot_disp))

    funnel_cards = [
        {
            "icon": "📂",
            "title": "1. Tổng Đơn Qua Xử Lý",
            "value": f"{tot_up:,} đơn",
            "sub": "100.0% dữ liệu đầu vào",
            "bg": "linear-gradient(135deg, #F1F5F9 0%, #E2E8F0 100%)",
            "border": "#94A3B8",
            "accent": "#1E293B",
        },
        {
            "icon": "✅",
            "title": "2. Đơn Hợp Lệ (Sạch)",
            "value": f"{tot_val:,} đơn",
            "sub": f"Đạt {tot_val / max(1, tot_up) * 100:.1f}% tổng đơn tải lên",
            "bg": "linear-gradient(135deg, #E0F2FE 0%, #BAE6FD 100%)",
            "border": "#38BDF8",
            "accent": "#0369A1",
        },
        {
            "icon": "🚚",
            "title": "3. Đơn Đã Xuất Kho",
            "value": f"{tot_disp:,} đơn",
            "sub": f"{tot_disp / max(1, tot_val) * 100:.1f}% đơn hợp lệ (Chưa xếp: {tot_unass})",
            "bg": "linear-gradient(135deg, #EDE9FE 0%, #DDD6FE 100%)",
            "border": "#A78BFA",
            "accent": "#5B21B6",
        },
        {
            "icon": "🎯",
            "title": "4. Giao Thành Công (8:30–17:30)",
            "value": f"{tot_succ:,} đơn",
            "sub": f"{tot_succ / max(1, tot_disp) * 100:.1f}% xuất kho • {tot_succ / max(1, tot_up) * 100:.1f}% E2E",
            "bg": "linear-gradient(135deg, #DCFCE7 0%, #BBF7D0 100%)",
            "border": "#4ADE80",
            "accent": "#15803D",
        },
    ]
    _render_kpi_cards(funnel_cards, cols_per_row=4)

    fig_funnel = go.Figure(go.Funnel(
        y=["Tổng đơn tải lên", "Đơn hợp lệ", "Đơn đã xuất kho", "Đơn giao thành công"],
        x=[tot_up, tot_val, tot_disp, tot_succ],
        textinfo="value+percent initial+percent previous",
        marker=dict(color=["#475569", "#0284C7", "#7C3AED", "#16A34A"]),
    ))
    fig_funnel.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=10))
    st.plotly_chart(fig_funnel, use_container_width=True, key=f"funnel_{active_key}")

    # ------------------------------------------------------------------------
    # BẢNG 2: PERFORMANCE KPI (8 THẺ Ô VUÔNG CHỮ TO MÀU SINH ĐỘNG)
    # ------------------------------------------------------------------------
    st.markdown(f"### 📊 Bảng 2: Performance KPI — `{active_key}`")
    perf_cards = [
        {
            "icon": "🛣️",
            "title": "Tổng Quãng Đường",
            "value": f"{m['Tổng Km']:,.1f} km",
            "sub": f"Trung bình {m['Km / Đơn']} km / đơn",
            "bg": "linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%)",
            "border": "#60A5FA",
            "accent": "#1D4ED8",
        },
        {
            "icon": "⏱️",
            "title": "Giờ Chạy & Makespan",
            "value": f"{m['Tổng Giờ Chạy (h)']} giờ",
            "sub": f"Chuyến cuối về kho lúc {m['Makespan']}",
            "bg": "linear-gradient(135deg, #ECFEFF 0%, #CFFAFE 100%)",
            "border": "#22D3EE",
            "accent": "#0E7490",
        },
        {
            "icon": "🚛",
            "title": "Quy Mô Đội Xe Sử Dụng",
            "value": m["Số Xe / Chuyến"],
            "sub": f"Mật độ TB: {m['Đơn TB / Chuyến']} đơn / chuyến",
            "bg": "linear-gradient(135deg, #F5F3FF 0%, #EDE9FE 100%)",
            "border": "#8B5CF6",
            "accent": "#6D28D9",
        },
        {
            "icon": "📦",
            "title": "Độ Lấp Đầy Đội Xe",
            "value": f"{m['Lấp Đầy Tải (%)']}%",
            "sub": f"Lấp đầy thể tích: {m['Lấp Đầy Thể Tích (%)']}%",
            "bg": "linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%)",
            "border": "#FBBF24",
            "accent": "#B45309",
        },
        {
            "icon": "⚡",
            "title": "Hỏa Tốc & Dịch Vụ (CSL)",
            "value": f"{m['CSL Score']} điểm",
            "sub": f"Hỏa tốc đúng hạn: {m['Hỏa Tốc Đúng Hạn']}",
            "bg": "linear-gradient(135deg, #FFF1F2 0%, #FFE4E6 100%)",
            "border": "#FB7185",
            "accent": "#BE123C",
        },
        {
            "icon": "💵",
            "title": "Tổng Doanh Thu Cước",
            "value": f"{m['Doanh Thu (VNĐ)']:,.0f} đ",
            "sub": f"Lead time TB: {m['Lead Time TB (phút)']:.0f} phút",
            "bg": "linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%)",
            "border": "#34D399",
            "accent": "#047857",
        },
        {
            "icon": "🧾",
            "title": "Tổng Chi Phí Vận Hành",
            "value": f"{m['Tổng Chi Phí (VNĐ)']:,.0f} đ",
            "sub": f"Chi phí bình quân: {m['Chi Phí / Đơn (VNĐ)']:,.0f} đ/đơn",
            "bg": "linear-gradient(135deg, #FFF7ED 0%, #FFEDD5 100%)",
            "border": "#FB923C",
            "accent": "#C2410C",
        },
        {
            "icon": "🏆",
            "title": "Lợi Nhuận Ròng Tuyến",
            "value": f"{m['Lợi Nhuận (VNĐ)']:,.0f} đ",
            "sub": f"Biên LN: {m['Biên LN (%)']}% • Giải trong {m['Thời Gian Giải (s)']}s",
            "bg": "linear-gradient(135deg, #ECFDF5 0%, #A7F3D0 100%)",
            "border": "#10B981",
            "accent": "#065F46",
        },
    ]
    _render_kpi_cards(perf_cards, cols_per_row=4)

    # ------------------------------------------------------------------------
    # BẢNG 3: HAI BẢN ĐỒ (PHÂN CỤM & TUYẾN ĐƯỜNG) + TIMELINE
    # ------------------------------------------------------------------------
    st.markdown(f"### 🗺️ Bảng 3: Trực Quan Hóa Phân Cụm & Tuyến Đường — `{active_key}`")
    _render_two_maps(pack["stops"], pack["routes"], wh_row, active_key)

    with st.expander(f"🕒 Xem Gantt Timeline & Bảng Tuyến Chi Tiết ({active_key})", expanded=False):
        if pack["routes"]:
            df_r_show = pd.DataFrame(pack["routes"])
            tl_routes = df_r_show.rename(columns={
                "Giờ Xuất": "Giờ Xuất Phát",
                "Giờ Về": "Giờ Về Kho",
                "Mẻ": "Mẻ Nhập Kho",
                "Cụm": "Cụm Địa Lý",
                "Lợi Nhuận (VNĐ)": "Lợi Nhuận Tuyến (VNĐ)",
            }).to_dict("records")
            render_dispatch_timeline(tl_routes, pack["stops"], key_suffix=f"tl6_{active_key}")
            st.dataframe(df_r_show, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------------
    # BẢNG 4: SO SÁNH TỔNG HỢP CÁC PHƯƠNG ÁN ĐÃ CHẠY (CÓ & KHÔNG PHÂN CỤM)
    # ------------------------------------------------------------------------
    st.divider()
    st.markdown(f"### 🏆 Bảng 4: So Sánh Tổng Hợp Các Phương Án ({len(available_keys)} Phương Án Đã Chạy)")

    w1, w2, w3, w4 = st.columns(4)
    w_prof = w1.slider("⚖️ Trọng số Lợi nhuận:", 0.0, 1.0, 0.30, 0.05, key="m6_w_prof")
    w_csl = w2.slider("⚖️ Trọng số CSL (Dịch vụ KH):", 0.0, 1.0, 0.30, 0.05, key="m6_w_csl")
    w_km = w3.slider("⚖️ Trọng số Tiết kiệm Km:", 0.0, 1.0, 0.20, 0.05, key="m6_w_km")
    w_fill = w4.slider("⚖️ Trọng số Lấp đầy tải:", 0.0, 1.0, 0.20, 0.05, key="m6_w_fill")

    raw_summary_df = pd.DataFrame([store[k]["metrics"] for k in available_keys])
    ranked_df = compute_weighted_ranking(
        raw_summary_df, {"profit": w_prof, "csl": w_csl, "km": w_km, "fill": w_fill}
    )

    disp_cols = [
        "Hạng", "Điểm KPI", "Phương Án", "Đơn Thành Công", "Đơn Chưa Xếp", "Tỷ Lệ Thành Công (%)",
        "Tổng Km", "Km / Đơn", "Tổng Giờ Chạy (h)", "Makespan", "Số Xe / Chuyến",
        "Lấp Đầy Tải (%)", "Hỏa Tốc Đúng Hạn", "CSL Score",
        "Doanh Thu (VNĐ)", "Tổng Chi Phí (VNĐ)", "Lợi Nhuận (VNĐ)", "Biên LN (%)",
        "Chi Phí / Đơn (VNĐ)", "Thời Gian Giải (s)",
    ]
    show_df = ranked_df[[c for c in disp_cols if c in ranked_df.columns]]

    max_cols = [c for c in ("Điểm KPI", "Đơn Thành Công", "Tỷ Lệ Thành Công (%)", "Lấp Đầy Tải (%)", "CSL Score", "Lợi Nhuận (VNĐ)", "Biên LN (%)") if c in show_df.columns]
    min_cols = [c for c in ("Đơn Chưa Xếp", "Tổng Km", "Km / Đơn", "Tổng Chi Phí (VNĐ)", "Chi Phí / Đơn (VNĐ)", "Thời Gian Giải (s)") if c in show_df.columns]

    styled_df = (
        show_df.style
        .highlight_max(subset=max_cols, color="#DCFCE7")
        .highlight_min(subset=min_cols, color="#DCFCE7")
        .format({
            "Điểm KPI": "{:.1f}",
            "Tỷ Lệ Thành Công (%)": "{:.1f}%",
            "Tổng Km": "{:,.1f}",
            "Km / Đơn": "{:.2f}",
            "Lấp Đầy Tải (%)": "{:.1f}%",
            "CSL Score": "{:.1f}",
            "Doanh Thu (VNĐ)": "{:,.0f}",
            "Tổng Chi Phí (VNĐ)": "{:,.0f}",
            "Lợi Nhuận (VNĐ)": "{:,.0f}",
            "Biên LN (%)": "{:.1f}%",
            "Chi Phí / Đơn (VNĐ)": "{:,.0f}",
            "Thời Gian Giải (s)": "{:.2f}s",
        })
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("#### 📊 Biểu Đồ Cột Trực Quan So Sánh Các Phương Án")
    chart_metric = st.selectbox(
        "🔎 Chọn chỉ số hiển thị trên biểu đồ cột:",
        [
            "Điểm KPI",
            "Lợi Nhuận (VNĐ)",
            "Tổng Chi Phí (VNĐ)",
            "Tổng Km",
            "CSL Score",
            "Tỷ Lệ Thành Công (%)",
            "Lấp Đầy Tải (%)",
        ],
        key="m6_bar_metric",
    )

    chart_df = ranked_df.sort_values(chart_metric, ascending=(chart_metric in ("Tổng Km", "Tổng Chi Phí (VNĐ)")))
    is_money = "VNĐ" in chart_metric
    text_fmt = "%{y:,.0f}" if is_money else "%{y:,.1f}"

    fig_bar = px.bar(
        chart_df,
        x="Phương Án",
        y=chart_metric,
        color="Phân Cụm",
        text=chart_metric,
        color_discrete_map={
            NO_CLUSTER_LABEL: "#8B5CF6",
            "Gán cứng": "#3B82F6",
            "Theo thời gian": "#10B981",
            "K-Medoids": "#F59E0B",
        },
        title=f"So Sánh Các Phương Án Theo Chỉ Số: {chart_metric}",
    )
    fig_bar.update_traces(
        texttemplate=text_fmt,
        textposition="outside",
        marker_line_color="#1E293B",
        marker_line_width=1,
    )
    mean_val = float(chart_df[chart_metric].mean())
    fig_bar.add_hline(
        y=mean_val,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Trung bình: {mean_val:,.1f}",
        annotation_position="top left",
    )
    fig_bar.update_layout(
        height=440,
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="white",
        xaxis_title="Tổ hợp Phương án (Chế độ Phân cụm × Thuật toán Phân tuyến)",
        yaxis_title=chart_metric,
        xaxis_tickangle=-15,
        legend_title="Chế độ Phân Cụm",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True, key="m6_clean_bar_chart")

    st.download_button(
        label="⬇️ Xuất Báo Cáo So Sánh Các Phương Án (.xlsx)",
        data=_export_methods_excel(ranked_df.to_dict("records"), pack["routes"], pack["stops"]),
        file_name=f"SO_SANH_PHUONG_AN_{dt.date.today().strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        use_container_width=True,
    )


# ============================================================================
# 🚀 5. ĐIỂM VÀO CHÍNH CỦA TAB 3
# ============================================================================
def render_routing_engine_tab():
    st.header("🚛 Module 3: Đánh Giá & So Sánh Phương Án Định Tuyến (Có & Không Phân Cụm)")
    st.caption(
        "⚖️ *Nguyên tắc chơi trên cùng một sân: Dùng chung ma trận khoảng cách OSRM, vận tốc theo thứ trong tuần, "
        "ràng buộc hàng về theo mẻ và Lớp đánh giá chung (Common Evaluator) trên toàn bộ đội xe nội bộ.*"
    )

    loaded = _load_shared_inputs()
    if loaded is None:
        return
    df_wh, df_ord, df_veh, total_uploaded = loaded
    wh_row = df_wh.iloc[0].to_dict()

    pr_cfg = st.session_state.get("pre_routing_config", {})
    cfg, combos_to_run, triggered, run_all = _render_shared_config(pr_cfg, df_veh)

    if triggered:
        try:
            with st.spinner("🌐 Đang đồng bộ ma trận khoảng cách OSRM dùng chung cho toàn bộ điểm..."):
                all_coords = [(float(wh_row["LAT"]), float(wh_row["LNG"]))] + list(
                    zip(df_ord["LAT"].round(6), df_ord["LNG"].round(6))
                )
                full_dist_mat = fetch_osrm_matrix_cached(tuple(all_coords))

            run_methods_matrix(
                df_ord=df_ord,
                full_dist_mat=full_dist_mat,
                wh_lat=float(wh_row["LAT"]),
                wh_lng=float(wh_row["LNG"]),
                vehicles_base=cfg["vehicles_base"],
                cfg=cfg,
                total_uploaded=total_uploaded,
                combos_to_run=combos_to_run,
            )
            first_pack = next(iter(st.session_state["matrix_6_results"].values()))
            st.session_state["m3_view"] = {
                "res": {"ok": True, "routes": first_pack["routes"]}
            }
            if run_all:
                st.balloons()
            free_memory()
        except requests.exceptions.RequestException as net_err:
            st.error(f"🌐 Lỗi kết nối máy chủ OSRM: {net_err}")
            return
        except Exception as e:
            st.error(f"❌ Lỗi thực thi ma trận phương án: {e}")
            return

    _render_dashboard(wh_row)
