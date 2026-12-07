import requests
import plotly.graph_objects as go

ROUTE_PALETTE = [
    "#1E62D0", "#D93025", "#188038", "#E37400", "#8E24AA",
    "#00838F", "#C2185B", "#558B2F", "#3949AB", "#6D4C41"
]

@st.cache_data(ttl=1800, max_entries=30, show_spinner=False)
def _fetch_osrm_road_geometry(waypoints: tuple[tuple[float, float], ...]) -> list[tuple[float, float]]:
    """Lấy tọa độ đường bộ thực tế từ OSRM Route API để vẽ đường bám sát phố phường."""
    if len(waypoints) < 2:
        return list(waypoints)
    coords_str = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in waypoints)
    url = f"http://router.project-osrm.org/route/v1/driving/{coords_str}"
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

def render_routing_map(routes: list, stops: list, key_suffix: str = "default"):
    """Vẽ bản đồ lộ trình trực quan kèm đầy đủ chỉ số Doanh thu, Chi phí, Lợi nhuận, COD & Thứ tự giao."""
    if not routes or not stops:
        return

    st.markdown("#### 🗺️ Bản Đồ Lộ Trình Trực Quan & Hiệu Quả Tài Chính Tuyến")

    routes_df = pd.DataFrame(routes)
    stops_df = pd.DataFrame(stops)

    if "LAT" not in stops_df.columns or "LNG" not in stops_df.columns:
        st.info("ℹ️ Chưa có tọa độ LAT/LNG để vẽ bản đồ lộ trình.")
        return

    # Tạo nhãn định danh duy nhất cho từng chuyến xuất bến
    routes_df["TRIP_LABEL"] = routes_df.apply(
        lambda r: f"{r['Mã Xe']} ({r.get('Loại Xe', '')}) | {r.get('Mẻ Nhập Kho', '')} - {r.get('Cụm Địa Lý', '')} [{r.get('Giờ Xuất Phát', '')}➔{r.get('Giờ Về Kho', '')}]",
        axis=1
    )
    stops_df["TRIP_LABEL"] = stops_df.apply(
        lambda s: f"{s['Mã Xe']} ({s.get('Loại Xe', '')}) | {s.get('Mẻ Nhập Kho', '')} - {s.get('Cụm Địa Lý', '')}",
        axis=1
    )

    m_col1, m_col2, m_col3 = st.columns([2.2, 1.3, 1.2])
    veh_options = ["Tất cả các xe"] + sorted(routes_df["Mã Xe"].unique().tolist())
    sel_veh = m_col1.selectbox("🚚 Chọn xe hiển thị trên bản đồ:", veh_options, key=f"map_veh_{key_suffix}")

    use_road_shape = m_col2.checkbox("🛣️ Bám sát đường bộ (OSRM)", value=True, key=f"map_road_{key_suffix}")
    show_stop_labels = m_col3.checkbox("🔢 Hiện số thứ tự & Phí/COD", value=True, key=f"map_lbl_{key_suffix}")

    if sel_veh != "Tất cả các xe":
        f_routes = routes_df[routes_df["Mã Xe"] == sel_veh].copy()
        f_stops = stops_df[stops_df["Mã Xe"] == sel_veh].copy()
    else:
        f_routes = routes_df.copy()
        f_stops = stops_df.copy()

    if f_routes.empty or f_stops.empty:
        return

    # 4 thẻ KPI tài chính ngay phía trên bản đồ cho phạm vi xe đang xem
    m_rev = f_routes["Doanh Thu Phí Ship (VNĐ)"].sum()
    m_fc = f_routes["Chi Phí Cố Định (VNĐ)"].sum()
    m_vc = f_routes["Chi Phí Biến Đổi (VNĐ)"].sum()
    m_cost = f_routes["Chi Phí Vận Hành (VNĐ)"].sum()
    m_prof = m_rev - m_cost
    m_cod = f_routes["Tổng Tiền COD (VNĐ)"].sum()
    m_km = f_routes["Quãng Đường OSRM (km)"].sum()

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Số Chuyến / Điểm Giao", f"{len(f_routes)} chuyến / {len(f_stops)} điểm", delta=f"{m_km:,.1f} km", delta_color="off")
    mc2.metric("Doanh Thu Cước (Ship)", f"{m_rev:,.0f} đ")
    mc3.metric("Chi Phí Xe (FC + VC)", f"{m_cost:,.0f} đ", delta=f"FC: {m_fc:,.0f}đ | VC: {m_vc:,.0f}đ", delta_color="off")
    mc4.metric("Lợi Nhuận Tuyến", f"{m_prof:,.0f} đ", delta=f"Biên LN: {(m_prof / m_rev * 100):.1f}%" if m_rev > 0 else "0%")
    mc5.metric("Tiền Thu Hộ (COD)", f"{m_cod:,.0f} đ")

    fig = go.Figure()

    # 1. Vẽ các điểm Kho xuất phát
    wh_unique = f_routes[["Kho Xuất Phát", "Kho LAT", "Kho LNG"]].dropna().drop_duplicates()
    if not wh_unique.empty:
        fig.add_trace(go.Scattermapbox(
            lat=wh_unique["Kho LAT"],
            lon=wh_unique["Kho LNG"],
            mode="markers+text",
            marker=dict(size=16, color="#111827"),
            text=["🏭 " + str(w) for w in wh_unique["Kho Xuất Phát"]],
            textposition="top center",
            name="🏭 Kho Xuất Phát",
            hovertemplate="<b>🏭 KHO: %{text}</b><br>Tọa độ: %{lat:.5f}, %{lon:.5f}<extra></extra>"
        ))

    # 2. Vẽ từng chuyến xuất bến (Đường nối + Marker điểm giao kèm đầy đủ thông tin)
    for idx, r_row in f_routes.reset_index(drop=True).iterrows():
        color = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]
        veh_id = r_row["Mã Xe"]
        batch_id = r_row.get("Mẻ Nhập Kho", "")
        cluster_id = r_row.get("Cụm Địa Lý", "")

        trip_stops = f_stops[
            (f_stops["Mã Xe"] == veh_id) &
            (f_stops["Mẻ Nhập Kho"] == batch_id) &
            (f_stops["Cụm Địa Lý"] == cluster_id)
        ].sort_values("Thứ Tự")

        if trip_stops.empty:
            continue

        wh_lat = float(r_row.get("Kho LAT", trip_stops["LAT"].iloc[0]))
        wh_lng = float(r_row.get("Kho LNG", trip_stops["LNG"].iloc[0]))

        waypoints = [(wh_lat, wh_lng)] + list(zip(trip_stops["LAT"], trip_stops["LNG"])) + [(wh_lat, wh_lng)]
        if use_road_shape and len(waypoints) <= 35:
            path_pts = _fetch_osrm_road_geometry(tuple((round(a, 5), round(b, 5)) for a, b in waypoints))
        else:
            path_pts = waypoints

        trip_name = (
            f"{veh_id} | {batch_id} ({r_row.get('Giờ Xuất Phát', '')}➔{r_row.get('Giờ Về Kho', '')}) "
            f"| LN: {r_row['Lợi Nhuận Tuyến (VNĐ)']:,.0f}đ"
        )

        # Vẽ tuyến đường
        fig.add_trace(go.Scattermapbox(
            lat=[p[0] for p in path_pts],
            lon=[p[1] for p in path_pts],
            mode="lines",
            line=dict(width=3.5, color=color),
            name=trip_name,
            legendgroup=f"grp_{idx}",
            hoverinfo="text",
            hovertext=(
                f"<b>🚚 {veh_id} ({r_row.get('Loại Xe', '')})</b><br>"
                f"• Mẻ / Cụm: {batch_id} - {cluster_id}<br>"
                f"• Giờ chạy: {r_row.get('Giờ Xuất Phát', '')} ➔ {r_row.get('Giờ Về Kho', '')} ({r_row['Quãng Đường OSRM (km)']} km)<br>"
                f"• Doanh thu cước: <b>{r_row['Doanh Thu Phí Ship (VNĐ)']:,.0f} đ</b><br>"
                f"• Chi phí xe: <b>{r_row['Chi Phí Vận Hành (VNĐ)']:,.0f} đ</b> (FC: {r_row['Chi Phí Cố Định (VNĐ)']:,.0f}đ | VC: {r_row['Chi Phí Biến Đổi (VNĐ)']:,.0f}đ)<br>"
                f"• Lợi nhuận tuyến: <b>{r_row['Lợi Nhuận Tuyến (VNĐ)']:,.0f} đ</b><br>"
                f"• Tổng COD thu hộ: <b>{r_row['Tổng Tiền COD (VNĐ)']:,.0f} đ</b>"
            )
        ))

        # Vẽ các điểm giao trên tuyến đó kèm nhãn & hover chi tiết
        marker_texts = [
            f"#{int(s['Thứ Tự'])} ({s['Phí Ship (VNĐ)']/1000:.0f}k)" if show_stop_labels else f"#{int(s['Thứ Tự'])}"
            for _, s in trip_stops.iterrows()
        ]
        hover_texts = [
            (
                f"<b>📦 Điểm #{int(s['Thứ Tự'])} — {s['Mã Đơn']}</b><br>"
                f"• Xe: <b>{veh_id}</b> | {batch_id} - {cluster_id}<br>"
                f"• Khách hàng: {s['Khách Hàng']}<br>"
                f"• Địa chỉ: {s['Địa Chỉ']}<br>"
                f"• Giờ dự kiến: <b>{s['Giờ Đến']} ➔ {s['Giờ Rời']}</b><br>"
                f"• Tải trọng: {s['Tải Trọng (kg)']} kg | {s['Thể Tích (m³)']} m³<br>"
                f"• Phí Ship thu: <b>{s['Phí Ship (VNĐ)']:,.0f} đ</b><br>"
                f"• Tiền COD thu hộ: <b>{s['Tiền COD (VNĐ)']:,.0f} đ</b>"
            )
            for _, s in trip_stops.iterrows()
        ]

        fig.add_trace(go.Scattermapbox(
            lat=trip_stops["LAT"],
            lon=trip_stops["LNG"],
            mode="markers+text",
            marker=dict(size=11, color=color),
            text=marker_texts,
            textfont=dict(size=10, color="#111827"),
            textposition="top right",
            name=f"Điểm dừng ({veh_id})",
            legendgroup=f"grp_{idx}",
            showlegend=False,
            hoverinfo="text",
            hovertext=hover_texts
        ))

    center_lat = float(f_stops["LAT"].mean())
    center_lng = float(f_stops["LNG"].mean())

    fig.update_layout(
        mapbox=dict(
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

    st.plotly_chart(fig, use_container_width=True, key=f"plotly_map_{key_suffix}")
