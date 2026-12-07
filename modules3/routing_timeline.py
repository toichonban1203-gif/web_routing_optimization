# -*- coding: utf-8 -*-
import html
import json
import streamlit as st
import streamlit.components.v1 as components


def _time_to_minutes(t_str: str, default_min: int = 360) -> int:
    """Chuyển chuỗi HH:MM sang tổng số phút tính từ 00:00."""
    try:
        parts = str(t_str).strip().split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return default_min


def _minutes_to_hhmm(mins: int) -> str:
    h = (mins // 60) % 24
    m = mins % 60
    return f"{h:02d}:{m:02d}"


def render_dispatch_timeline(routes: list[dict], stops: list[dict], key_suffix: str = "main"):
    """
    Vẽ giao diện Dòng thời gian điều phối (Dispatch Timeline) phong cách Abivin vRoute:
    - Cột trái cố định: Thẻ phương tiện (Mã xe, Loại xe, Tổng lượt chạy, nút ẩn/hiện mắt).
    - Khung phải cuộn ngang: Trục giờ chia từng 30 phút, thanh màu hành trình từng mẻ,
      biểu tượng Kho (🏭) tại điểm xuất phát/quay về và ô vuông đánh số thứ tự điểm giao.
    """
    if not routes:
        st.info("Chưa có dữ liệu tuyến để hiển thị dòng thời gian.")
        return

    # Bảng màu rực rỡ giống giao diện Abivin (Hồng, Xanh dương, Cam, Xanh ngọc, Tím, Vàng...)
    palette = [
        "#E91E63", "#2962FF", "#FF9100", "#00BFA5",
        "#8E24AA", "#D81B60", "#00897B", "#F4511E",
        "#3949AB", "#43A047"
    ]

    # Gom các điểm dừng theo (Mã Xe, Ca Giao, Mẻ Nhập Kho, Cụm Địa Lý)
    stops_by_trip = {}
    for s in stops:
        trip_key = (
            str(s.get("Mã Xe", "")),
            str(s.get("Ca Giao", "")),
            str(s.get("Mẻ Nhập Kho", "")),
            str(s.get("Cụm Địa Lý", "")),
        )
        stops_by_trip.setdefault(trip_key, []).append(s)

    # Gom các chuyến (trips) theo từng Mã Xe
    vehicles_map = {}
    min_axis_min = 24 * 60
    max_axis_min = 0

    for r in routes:
        veh_id = str(r.get("Mã Xe", "XE_01"))
        veh_type = str(r.get("Loại Xe", "Xe Tải"))
        wh_name = str(r.get("Kho Xuất Phát", "Kho"))
        shift_lbl = str(r.get("Ca Giao", ""))
        batch_lbl = str(r.get("Mẻ Nhập Kho", ""))
        cluster_lbl = str(r.get("Cụm Địa Lý", ""))

        start_str = r.get("Giờ Xuất Phát", "07:00")
        end_str = r.get("Giờ Về Kho", "09:00")
        s_min = _time_to_minutes(start_str, 420)
        e_min = max(s_min + 20, _time_to_minutes(end_str, s_min + 60))

        min_axis_min = min(min_axis_min, s_min)
        max_axis_min = max(max_axis_min, e_min)

        trip_key = (veh_id, shift_lbl, batch_lbl, cluster_lbl)
        trip_stops = sorted(stops_by_trip.get(trip_key, []), key=lambda x: int(x.get("Thứ Tự", 0)))

        formatted_stops = []
        for st_item in trip_stops:
            arr_str = st_item.get("Giờ Đến", start_str)
            dep_str = st_item.get("Giờ Rời", arr_str)
            arr_m = max(s_min, min(e_min, _time_to_minutes(arr_str, s_min)))
            formatted_stops.append({
                "step": int(st_item.get("Thứ Tự", 1)),
                "order_id": str(st_item.get("Mã Đơn", "")),
                "customer": str(st_item.get("Khách Hàng", "")),
                "address": str(st_item.get("Địa Chỉ", "")),
                "arrive": arr_str,
                "depart": dep_str,
                "minute": arr_m,
                "weight": st_item.get("Tải Trọng (kg)", 0),
                "volume": st_item.get("Thể Tích (m³)", 0),
            })

        if veh_id not in vehicles_map:
            color = palette[len(vehicles_map) % len(palette)]
            vehicles_map[veh_id] = {
                "veh_id": veh_id,
                "veh_type": veh_type,
                "color": color,
                "trips": []
            }

        vehicles_map[veh_id]["trips"].append({
            "shift": shift_lbl,
            "batch": batch_lbl,
            "cluster": cluster_lbl,
            "warehouse": wh_name,
            "start_str": start_str,
            "end_str": end_str,
            "start_min": s_min,
            "end_min": e_min,
            "dist_km": r.get("Quãng Đường OSRM (km)", 0),
            "cost": r.get("Chi Phí Dự Kiến (VNĐ)", 0),
            "load_str": r.get("Tải Trọng Xe (kg)", ""),
            "stops": formatted_stops
        })

    # Làm tròn trục thời gian theo mốc 30 phút (có lề trái/phải 30 phút)
    axis_start = max(0, ((min_axis_min - 30) // 30) * 30)
    axis_end = min(24 * 60 + 120, ((max_axis_min + 60) // 30) * 30)
    if axis_end - axis_start < 240:
        axis_end = axis_start + 240

    ticks = list(range(axis_start, axis_end + 1, 30))
    px_per_min = 3.2  # 30 phút = 96px (rộng rãi, không đè chữ)
    timeline_width_px = int((axis_end - axis_start) * px_per_min)

    vehicles_list = list(vehicles_map.values())
    # Sắp xếp các trip bên trong mỗi xe theo giờ xuất phát
    for v in vehicles_list:
        v["trips"].sort(key=lambda t: t["start_min"])

    # Tạo danh sách mã thẻ xe/mẻ hiển thị trên thanh sub-header
    batch_tags = sorted({f"{r.get('Mẻ Nhập Kho', '')} ({r.get('Ca Giao', '')})" for r in routes if r.get("Mẻ Nhập Kho")})

    # Build HTML
    ticks_html = "".join(
        f'<div class="tl-tick" style="left:{int((t - axis_start) * px_per_min)}px;">{_minutes_to_hhmm(t)}</div>'
        for t in ticks
    )
    grid_lines_html = "".join(
        f'<div class="tl-grid-line" style="left:{int((t - axis_start) * px_per_min)}px;"></div>'
        for t in ticks
    )
    tags_html = "".join(f'<span class="tl-tag">{html.escape(tag)}</span>' for tag in batch_tags)

    rows_html = []
    for idx, v in enumerate(vehicles_list):
        v_color = v["color"]
        v_id_esc = html.escape(v["veh_id"])
        v_type_esc = html.escape(v["veh_type"])
        trip_count = len(v["trips"])

        # Dựng các chặng (trips) trên làn đường của xe
        trips_segments_html = []
        for t in v["trips"]:
            left_px = int((t["start_min"] - axis_start) * px_per_min)
            width_px = max(44, int((t["end_min"] - t["start_min"]) * px_per_min))

            trip_tip = html.escape(
                f"{t['shift']} | {t['batch']} ({t['cluster']})\n"
                f"Kho: {t['warehouse']} | {t['start_str']} ➔ {t['end_str']}\n"
                f"Quãng đường: {t['dist_km']} km | Tải: {t['load_str']} kg"
            )

            # Thanh nối + đường nét đứt phía trên giống hệt Abivin
            seg_html = f"""
            <div class="tl-trip-wrap" style="left:{left_px}px; width:{width_px}px;" title="{trip_tip}">
                <div class="tl-dashed-cap" style="border-color:{v_color};"></div>
                <div class="tl-bar" style="background:{v_color};"></div>
                <div class="tl-wh-node" style="left:-14px;" title="Xuất phát: {html.escape(t['warehouse'])} ({t['start_str']})">
                    🏭
                </div>
                <div class="tl-wh-node" style="right:-14px;" title="Về kho: {html.escape(t['warehouse'])} ({t['end_str']})">
                    🏭
                </div>
            """

            # Các điểm dừng đánh số 1, 2, 3...
            used_positions = []
            for st_node in t["stops"]:
                rel_px = int((st_node["minute"] - t["start_min"]) * px_per_min)
                rel_px = max(22, min(width_px - 24, rel_px))
                # Tránh đè icon nếu 2 điểm quá sát giờ nhau
                while any(abs(rel_px - p) < 26 for p in used_positions):
                    rel_px += 26
                used_positions.append(rel_px)

                stop_tip = html.escape(
                    f"Điểm #{st_node['step']} - Đơn: {st_node['order_id']}\n"
                    f"KH: {st_node['customer']}\n"
                    f"Đ/c: {st_node['address']}\n"
                    f"Giờ giao: {st_node['arrive']} - {st_node['depart']}\n"
                    f"Hàng: {st_node['weight']} kg | {st_node['volume']} m³"
                )
                seg_html += f"""
                <div class="tl-stop-node" style="left:{rel_px - 12}px; border-color:{v_color};" title="{stop_tip}">
                    {st_node['step']}
                </div>
                """

            seg_html += "</div>"
            trips_segments_html.append(seg_html)

        row_html = f"""
        <div class="tl-row" id="tl-row-{idx}">
            <div class="tl-veh-card">
                <button class="tl-eye-btn" onclick="toggleRow({idx}, this)" title="Ẩn/Hiện lộ trình xe">👁️</button>
                <div class="tl-veh-info">
                    <div class="tl-veh-type">{v_type_esc}</div>
                    <div class="tl-veh-id" style="color:{v_color};">{v_id_esc}</div>
                    <div class="tl-veh-sub">{trip_count} lượt chạy</div>
                </div>
                <div class="tl-truck-icon">🚛</div>
            </div>
            <div class="tl-lane" id="tl-lane-{idx}" style="width:{timeline_width_px}px;">
                {grid_lines_html}
                {''.join(trips_segments_html)}
            </div>
        </div>
        """
        rows_html.append(row_html)

    # Chiều cao iframe tự co giãn theo số xe
    iframe_height = min(680, max(260, 115 + len(vehicles_list) * 92))

    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        * {{ box-sizing: border-box; font-family: 'Segoe UI', Roboto, Arial, sans-serif; }}
        body {{ margin: 0; padding: 0; background: #f4f6f9; }}
        .tl-wrapper {{
            border: 1px solid #cfd8dc;
            border-radius: 8px;
            overflow: hidden;
            background: #ffffff;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        /* Thanh Header xanh kiểu Abivin */
        .tl-top-bar {{
            background: #1558b0;
            color: #fff;
            padding: 8px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 13px;
            font-weight: 600;
        }}
        .tl-sub-bar {{
            background: #1e6fd9;
            color: #fff;
            padding: 6px 12px;
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            border-bottom: 1px solid #134a94;
        }}
        .tl-tag {{
            background: #ffffff;
            color: #1558b0;
            font-size: 11px;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 4px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.15);
        }}
        /* Vùng cuộn chính */
        .tl-scroll-container {{
            overflow-x: auto;
            overflow-y: auto;
            max-height: 560px;
            position: relative;
        }}
        .tl-header-row {{
            display: flex;
            position: sticky;
            top: 0;
            z-index: 20;
            background: #1967d2;
            color: #fff;
            height: 34px;
            border-bottom: 1px solid #1558b0;
        }}
        .tl-corner {{
            position: sticky;
            left: 0;
            z-index: 25;
            min-width: 215px;
            max-width: 215px;
            background: #1558b0;
            display: flex;
            align-items: center;
            padding: 0 12px;
            font-size: 12px;
            font-weight: 600;
            border-right: 1px solid rgba(255,255,255,0.25);
        }}
        .tl-time-axis {{
            position: relative;
            height: 34px;
            flex-shrink: 0;
        }}
        .tl-tick {{
            position: absolute;
            top: 9px;
            transform: translateX(-50%);
            font-size: 11px;
            font-weight: 600;
            color: #e8f0fe;
            white-space: nowrap;
        }}
        /* Từng dòng xe */
        .tl-row {{
            display: flex;
            border-bottom: 1px solid #e0e6ed;
            min-height: 88px;
            background: #fff;
            transition: opacity 0.2s;
        }}
        .tl-row:nth-child(even) {{ background: #fafbfd; }}
        .tl-veh-card {{
            position: sticky;
            left: 0;
            z-index: 15;
            min-width: 215px;
            max-width: 215px;
            background: #ffffff;
            border-right: 2px solid #d0d7de;
            padding: 10px 10px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            box-shadow: 2px 0 5px rgba(0,0,0,0.03);
        }}
        .tl-eye-btn {{
            border: none;
            background: #f1f3f4;
            border-radius: 50%;
            width: 28px;
            height: 28px;
            cursor: pointer;
            font-size: 13px;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .tl-eye-btn:hover {{ background: #e2e6ea; }}
        .tl-veh-info {{ flex: 1; line-height: 1.25; }}
        .tl-veh-type {{ font-size: 11px; color: #5f6368; font-weight: 600; }}
        .tl-veh-id {{ font-size: 13px; font-weight: 800; }}
        .tl-veh-sub {{ font-size: 11px; color: #80868b; }}
        .tl-truck-icon {{ font-size: 24px; }}

        /* Làn timeline bên phải */
        .tl-lane {{
            position: relative;
            min-height: 88px;
            flex-shrink: 0;
        }}
        .tl-grid-line {{
            position: absolute;
            top: 0;
            bottom: 0;
            width: 1px;
            background: #eef1f5;
        }}
        .tl-trip-wrap {{
            position: absolute;
            top: 22px;
            height: 44px;
            cursor: pointer;
        }}
        .tl-dashed-cap {{
            position: absolute;
            top: 2px;
            left: 0;
            right: 0;
            height: 18px;
            border-top: 1.5px dashed;
            border-left: 1.5px dashed;
            border-right: 1.5px dashed;
            opacity: 0.65;
            pointer-events: none;
        }}
        .tl-bar {{
            position: absolute;
            top: 20px;
            left: 0;
            right: 0;
            height: 5px;
            border-radius: 3px;
        }}
        .tl-wh-node {{
            position: absolute;
            top: 8px;
            width: 28px;
            height: 28px;
            background: #ffffff;
            border: 2px solid #37474f;
            border-radius: 5px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            z-index: 5;
            box-shadow: 0 1px 3px rgba(0,0,0,0.2);
        }}
        .tl-stop-node {{
            position: absolute;
            top: 10px;
            width: 24px;
            height: 24px;
            background: #ffffff;
            border: 2px solid;
            border-radius: 5px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 800;
            color: #202124;
            z-index: 6;
            box-shadow: 0 1px 3px rgba(0,0,0,0.18);
            transition: transform 0.12s;
        }}
        .tl-stop-node:hover, .tl-wh-node:hover {{
            transform: scale(1.22);
            z-index: 12;
        }}
    </style>
    </head>
    <body>
        <div class="tl-wrapper">
            <div class="tl-top-bar">
                <span>📅 KẾ HOẠCH ĐIỀU PHỐI — DÒNG THỜI GIAN PHƯƠNG TIỆN</span>
                <span style="font-size:11px; font-weight:400;">💡 Rê chuột vào biểu tượng Kho (🏭) hoặc số thứ tự điểm giao để xem chi tiết</span>
            </div>
            <div class="tl-sub-bar">
                <span style="font-size:11px; font-weight:600;">Mẻ đang hiển thị:</span>
                {tags_html}
            </div>
            <div class="tl-scroll-container">
                <div class="tl-header-row">
                    <div class="tl-corner">🚛 Phương tiện ({len(vehicles_list)} xe)</div>
                    <div class="tl-time-axis" style="width:{timeline_width_px}px;">
                        {ticks_html}
                    </div>
                </div>
                {''.join(rows_html)}
            </div>
        </div>
        <script>
            function toggleRow(idx, btn) {{
                const lane = document.getElementById('tl-lane-' + idx);
                const row = document.getElementById('tl-row-' + idx);
                if (lane.style.visibility === 'hidden') {{
                    lane.style.visibility = 'visible';
                    row.style.opacity = '1';
                    btn.style.opacity = '1';
                }} else {{
                    lane.style.visibility = 'hidden';
                    row.style.opacity = '0.45';
                    btn.style.opacity = '0.4';
                }}
            }}
        </script>
    </body>
    </html>
    """
    components.html(full_html, height=iframe_height, scrolling=False)
