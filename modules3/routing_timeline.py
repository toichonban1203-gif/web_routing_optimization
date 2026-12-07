# -*- coding: utf-8 -*-
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROUTE_PALETTE = [
    "#1E62D0", "#D93025", "#188038", "#E37400", "#8E24AA",
    "#00838F", "#C2185B", "#558B2F", "#3949AB", "#6D4C41"
]


def _hhmm_to_min(t_str):
    try:
        parts = str(t_str or "").strip().split(":")
        return int(parts[0]) * 60.0 + int(parts[1])
    except Exception:
        return 360.0


def _min_to_hhmm(mins):
    m = int(round(mins))
    return "%02d:%02d" % ((m // 60) % 24, m % 60)


SHIFTS = [("Ca sáng", 360, 660, "#FFF4D6"), ("Ca chiều", 780, 1080, "#E3F0FF")]


def _get_shifts():
    windows = st.session_state.get("shift_windows") or {}
    if not windows:
        return SHIFTS
    return [("Ca chiều" if "chiều" in k.lower() else "Ca sáng", a, b,
             "#E3F0FF" if "chiều" in k.lower() else "#FFF4D6") for k, (a, b) in windows.items()]


def _in_shift(start, end):
    return any(a <= start and end <= b for _, a, b, _ in _get_shifts())


def render_dispatch_timeline(routes, stops, key_suffix="default"):
    if not routes:
        return

    st.markdown("#### 🕒 Dòng Thời Gian Điều Phối Phương Tiện (Dispatch Timeline)")
    routes_df = pd.DataFrame(routes)
    stops_df = pd.DataFrame(stops) if stops else pd.DataFrame()
    show_nums = st.checkbox("Hiện số thứ tự điểm giao", value=False, key="tl_num_" + str(key_suffix))

    fig = go.Figure()
    labels, overlaps, all_starts, all_ends = [], [], [], []
    violations = []

    for veh_id in sorted(routes_df["Mã Xe"].unique().tolist()):
        trips = []
        for _, r in routes_df[routes_df["Mã Xe"] == veh_id].iterrows():
            s = _hhmm_to_min(r["Giờ Xuất Phát"])
            e = _hhmm_to_min(r["Giờ Về Kho"])
            if e < s:  # chuyến chạy qua nửa đêm
                e += 1440
            trips.append((s, e, r))
        trips.sort(key=lambda t: t[0])

        # Các chuyến trùng giờ được tách xuống dòng riêng
        lane_ends, placed = [], []
        for s, e, r in trips:
            lane = next((i for i, end in enumerate(lane_ends) if end <= s), None)
            if lane is None:
                lane = len(lane_ends)
                lane_ends.append(e)
            else:
                lane_ends[lane] = e
            placed.append((s, e, r, lane))
        base_row = len(labels)
        labels += [str(veh_id) if i == 0 else str(veh_id) + " (trùng giờ)" for i in range(len(lane_ends))]
        if len(lane_ends) > 1:
            overlaps.append(str(veh_id))

        for t_idx, (s, e, r, lane) in enumerate(placed):
            row = base_row + lane
            color = ROUTE_PALETTE[t_idx % len(ROUTE_PALETTE)]
            all_starts.append(s)
            all_ends.append(e)

            trip_stops = pd.DataFrame()
            if not stops_df.empty:
                trip_stops = stops_df[stops_df["Mã Chuyến"] == r["Mã Chuyến"]].sort_values("Thứ Tự")

            time_txt = str(r["Giờ Xuất Phát"]) + " ➔ " + str(r["Giờ Về Kho"])
            ok = _in_shift(s, e)
            if not ok:
                violations.append({"Xe": veh_id, "Chuyến": t_idx + 1, "Giờ chạy": time_txt})
            fig.add_trace(go.Bar(
                orientation="h", base=[s], x=[max(e - s, 5)], y=[row], width=0.42,
                marker=dict(color=color, opacity=0.35, line=dict(color=color if ok else "#D93025", width=1.5 if ok else 3)),
                showlegend=False, hoverinfo="text",
                hovertext="<b>🚚 " + str(veh_id) + " — Chuyến " + str(t_idx + 1) + "</b><br>"
                + str(r.get("Mẻ Nhập Kho", "")) + " - " + str(r.get("Cụm Địa Lý", "")) + "<br>"
                + "Thời gian: " + time_txt + "<br>"
                + "Lợi nhuận: {:,.0f} đ".format(float(r.get("Lợi Nhuận Tuyến (VNĐ)", 0)))
            ))
            fig.add_annotation(
                x=s, y=row - 0.38, xanchor="left", showarrow=False,
                text=("" if ok else "⚠️ ") + "Chuyến %d · %d điểm · %s" % (t_idx + 1, len(trip_stops), time_txt),
                font=dict(size=11, color=color)
            )

            xs, nums, hovers = [], [], []
            for _, p in trip_stops.iterrows():
                x = (_hhmm_to_min(p["Giờ Đến"]) + _hhmm_to_min(p["Giờ Rời"])) / 2.0
                xs.append(x + 1440 if x < s and e > 1440 else x)
                nums.append(str(int(p["Thứ Tự"])))
                hovers.append(
                    "<b>📦 Điểm #" + nums[-1] + " — " + str(p["Mã Đơn"]) + "</b><br>"
                    + "Khách: " + str(p["Khách Hàng"]) + "<br>"
                    + "Giờ giao: " + str(p["Giờ Đến"]) + " ➔ " + str(p["Giờ Rời"])
                )
            if xs:
                fig.add_trace(go.Scatter(
                    x=xs, y=[row] * len(xs),
                    mode="markers+text" if show_nums else "markers",
                    marker=dict(size=8, color=color, line=dict(color="#FFFFFF", width=1)),
                    text=nums, textposition="bottom center", textfont=dict(size=9),
                    showlegend=False, hoverinfo="text", hovertext=hovers
                ))

    if overlaps:
        st.warning("⚠️ Xe có chuyến trùng giờ, cần kiểm tra lịch: " + ", ".join(overlaps))

    if violations:
        st.error("⚠️ Có %d chuyến không nằm trọn trong ca đã cài ở Tab 2." % len(violations))
        st.dataframe(pd.DataFrame(violations), hide_index=True)

    # Tô nền hai ca giao
    for name, a, b, fill in _get_shifts():
        fig.add_vrect(x0=a, x1=b, fillcolor=fill, opacity=0.6, line_width=0, layer="below",
                      annotation_text=name, annotation_position="bottom left")

    min_t = int(min(360, min(all_starts)) // 60) * 60
    max_t = max(1080, int(-(-max(all_ends) // 60)) * 60)
    ticks = list(range(min_t, max_t + 1, 60))

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(tickmode="array", tickvals=ticks, ticktext=[_min_to_hhmm(v) for v in ticks],
                   side="top", gridcolor="#E5E7EB", range=[min_t, max_t]),
        yaxis=dict(tickmode="array", tickvals=list(range(len(labels))), ticktext=labels,
                   range=[len(labels) - 0.5, -0.6], showgrid=False, zeroline=False),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=40, b=30),
        font=dict(family="Arial, sans-serif", size=12, color="#374151"),
        height=len(labels) * 70 + 100
    )

    st.plotly_chart(fig, use_container_width=True, key="timeline_chart_" + str(key_suffix))


@st.cache_data(ttl=1800, max_entries=30, show_spinner=False)
def _fetch_osrm_road_geometry(waypoints):
    if len(waypoints) < 2:
        return list(waypoints)
    coords_str = ";".join("%.6f,%.6f" % (lng, lat) for lat, lng in waypoints)
    url = "http://router.project-osrm.org/route/v1/driving/" + coords_str
    try:
        resp = requests.get(url, params={"overview": "full", "geometries": "geojson"}, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("code") == "Ok" and data.get("routes"):
                coords = data["routes"][0]["geometry"]["coordinates"]
                return [(pt[1], pt[0]) for pt in coords]
    except Exception:
        pass
    return list(waypoints)


def render_routing_map(routes, stops, key_suffix="default"):
    if not routes or not stops:
        return

    st.markdown("#### 🗺️ Bản Đồ Lộ Trình Trực Quan & Hiệu Quả Tài Chính Tuyến")

    routes_df = pd.DataFrame(routes)
    stops_df = pd.DataFrame(stops)

    if "LAT" not in stops_df.columns or "LNG" not in stops_df.columns:
        st.info("ℹ️ Chưa có tọa độ LAT/LNG để vẽ bản đồ lộ trình.")
        return

    m_col1, m_col2, m_col3 = st.columns([2.2, 1.3, 1.2])
    veh_options = ["Tất cả các xe"] + sorted(routes_df["Mã Xe"].unique().tolist())
    sel_veh = m_col1.selectbox("🚚 Chọn xe hiển thị trên bản đồ:", veh_options, key="map_veh_" + str(key_suffix))
    use_road_shape = m_col2.checkbox("🛣️ Bám sát đường bộ (OSRM)", value=True, key="map_road_" + str(key_suffix))
    show_stop_labels = m_col3.checkbox("🔢 Hiện số thứ tự & Phí/COD", value=True, key="map_lbl_" + str(key_suffix))

    if sel_veh != "Tất cả các xe":
        f_routes = routes_df[routes_df["Mã Xe"] == sel_veh].copy()
        f_stops = stops_df[stops_df["Mã Xe"] == sel_veh].copy()
    else:
        f_routes = routes_df.copy()
        f_stops = stops_df.copy()

    if f_routes.empty or f_stops.empty:
        return

    m_rev = float(f_routes["Doanh Thu Phí Ship (VNĐ)"].sum())
    m_fc = float(f_routes["Chi Phí Cố Định (VNĐ)"].sum())
    m_vc = float(f_routes["Chi Phí Biến Đổi (VNĐ)"].sum())
    m_cost = float(f_routes["Chi Phí Vận Hành (VNĐ)"].sum())
    m_prof = m_rev - m_cost
    m_cod = float(f_routes["Tổng Tiền COD (VNĐ)"].sum())
    m_km = float(f_routes["Quãng Đường OSRM (km)"].sum())

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Số Chuyến / Điểm Giao", "%d chuyến / %d điểm" % (len(f_routes), len(f_stops)), delta="%.1f km" % m_km, delta_color="off")
    mc2.metric("Doanh Thu Cước (Ship)", "{:,.0f} đ".format(m_rev))
    mc3.metric("Chi Phí Xe (FC + VC)", "{:,.0f} đ".format(m_cost), delta="FC: {:,.0f}đ | VC: {:,.0f}đ".format(m_fc, m_vc), delta_color="off")
    margin_str = "%.1f%%" % (m_prof / m_rev * 100.0) if m_rev > 0 else "0%"
    mc4.metric("Lợi Nhuận Tuyến", "{:,.0f} đ".format(m_prof), delta="Biên LN: " + margin_str)
    mc5.metric("Tiền Thu Hộ (COD)", "{:,.0f} đ".format(m_cod))

    fig = go.Figure()

    if "Kho LAT" in f_routes.columns and "Kho LNG" in f_routes.columns:
        wh_unique = f_routes[["Kho Xuất Phát", "Kho LAT", "Kho LNG"]].dropna().drop_duplicates()
        if not wh_unique.empty:
            fig.add_trace(go.Scattermap(
                lat=wh_unique["Kho LAT"],
                lon=wh_unique["Kho LNG"],
                mode="markers+text",
                marker=dict(size=16, color="#111827"),
                text=["🏭 " + str(w) for w in wh_unique["Kho Xuất Phát"]],
                textposition="top center",
                name="🏭 Kho Xuất Phát",
                hovertemplate="<b>🏭 KHO: %{text}</b><br>Tọa độ: %{lat:.5f}, %{lon:.5f}<extra></extra>"
            ))

    for idx, r_row in f_routes.reset_index(drop=True).iterrows():
        color = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
        veh_id = r_row["Mã Xe"]
        batch_id = r_row.get("Mẻ Nhập Kho", "")
        cluster_id = r_row.get("Cụm Địa Lý", "")

        trip_stops = f_stops[f_stops["Mã Chuyến"] == r_row["Mã Chuyến"]].sort_values("Thứ Tự")

        if trip_stops.empty:
            continue

        wh_lat = float(r_row.get("Kho LAT", trip_stops["LAT"].iloc[0]))
        wh_lng = float(r_row.get("Kho LNG", trip_stops["LNG"].iloc[0]))

        waypoints = [(wh_lat, wh_lng)] + list(zip(trip_stops["LAT"], trip_stops["LNG"])) + [(wh_lat, wh_lng)]
        if use_road_shape and len(waypoints) <= 35:
            rounded_wp = tuple((round(float(a), 5), round(float(b), 5)) for a, b in waypoints)
            path_pts = _fetch_osrm_road_geometry(rounded_wp)
        else:
            path_pts = waypoints

        trip_name = (
            str(veh_id) + " | " + str(batch_id)
            + " (" + str(r_row.get("Giờ Xuất Phát", "")) + "➔" + str(r_row.get("Giờ Về Kho", "")) + ")"
            + " | LN: " + "{:,.0f}".format(float(r_row["Lợi Nhuận Tuyến (VNĐ)"])) + "đ"
        )

        line_hover = (
            "<b>🚚 " + str(veh_id) + " (" + str(r_row.get("Loại Xe", "")) + ")</b><br>"
            + "• Mẻ / Cụm: " + str(batch_id) + " - " + str(cluster_id) + "<br>"
            + "• Giờ chạy: " + str(r_row.get("Giờ Xuất Phát", "")) + " ➔ " + str(r_row.get("Giờ Về Kho", ""))
            + " (" + str(r_row["Quãng Đường OSRM (km)"]) + " km)<br>"
            + "• Doanh thu cước: <b>" + "{:,.0f}".format(float(r_row["Doanh Thu Phí Ship (VNĐ)"])) + " đ</b><br>"
            + "• Chi phí xe: <b>" + "{:,.0f}".format(float(r_row["Chi Phí Vận Hành (VNĐ)"])) + " đ</b><br>"
            + "• Lợi nhuận tuyến: <b>" + "{:,.0f}".format(float(r_row["Lợi Nhuận Tuyến (VNĐ)"])) + " đ</b><br>"
            + "• Tổng COD thu hộ: <b>" + "{:,.0f}".format(float(r_row["Tổng Tiền COD (VNĐ)"])) + " đ</b>"
        )

        fig.add_trace(go.Scattermap(
            lat=[p[0] for p in path_pts],
            lon=[p[1] for p in path_pts],
            mode="lines",
            line=dict(width=3.5, color=color),
            name=trip_name,
            legendgroup="grp_" + str(idx),
            hoverinfo="text",
            hovertext=line_hover
        ))

        marker_texts = []
        hover_texts = []
        for _, s in trip_stops.iterrows():
            st_num = int(s["Thứ Tự"])
            fee_val = float(s.get("Phí Ship (VNĐ)", 0))
            cod_val = float(s.get("Tiền COD (VNĐ)", 0))
            if show_stop_labels:
                marker_texts.append("#%d (%dk)" % (st_num, int(round(fee_val / 1000.0))))
            else:
                marker_texts.append("#%d" % st_num)

            h_item = (
                "<b>📦 Điểm #" + str(st_num) + " — " + str(s["Mã Đơn"]) + "</b><br>"
                + "• Xe: <b>" + str(veh_id) + "</b> | " + str(batch_id) + " - " + str(cluster_id) + "<br>"
                + "• Khách hàng: " + str(s["Khách Hàng"]) + "<br>"
                + "• Địa chỉ: " + str(s["Địa Chỉ"]) + "<br>"
                + "• Giờ dự kiến: <b>" + str(s["Giờ Đến"]) + " ➔ " + str(s["Giờ Rời"]) + "</b><br>"
                + "• Tải trọng: " + str(s["Tải Trọng (kg)"]) + " kg | " + str(s["Thể Tích (m³)"]) + " m³<br>"
                + "• Phí Ship thu: <b>" + "{:,.0f}".format(fee_val) + " đ</b><br>"
                + "• Tiền COD thu hộ: <b>" + "{:,.0f}".format(cod_val) + " đ</b>"
            )
            hover_texts.append(h_item)

        fig.add_trace(go.Scattermap(
            lat=trip_stops["LAT"],
            lon=trip_stops["LNG"],
            mode="markers+text",
            marker=dict(size=11, color=color),
            text=marker_texts,
            textfont=dict(size=10, color="#111827"),
            textposition="top right",
            name="Điểm dừng (" + str(veh_id) + ")",
            legendgroup="grp_" + str(idx),
            showlegend=False,
            hoverinfo="text",
            hovertext=hover_texts
        ))

    center_lat = float(f_stops["LAT"].mean())
    center_lng = float(f_stops["LNG"].mean())

    fig.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=center_lat, lon=center_lng),
            zoom=11.5
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        height=560,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#E5E7EB",
            borderwidth=1
        )
    )

    st.plotly_chart(fig, use_container_width=True, key="plotly_map_" + str(key_suffix))
