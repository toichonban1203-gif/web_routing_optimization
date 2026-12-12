# -*- coding: utf-8 -*-
import numpy as np
from modules3.clustering import classify_poi_time_group


def fmt_hhmm(mins: float) -> str:
    m = int(round(mins))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def check_poi_golden_window(poi_group: str, arrival_min: float) -> bool:
    """Kiểm tra giờ đến có rơi vào khung giờ vàng của nhóm địa điểm không."""
    if poi_group == "HC_NE_TRUA":
        return (510 <= arrival_min <= 690) or (810 <= arrival_min <= 990)   # 08:30-11:30 | 13:30-16:30
    if poi_group == "NHA_DAN":
        return (660 <= arrival_min <= 810) or (990 <= arrival_min <= 1110)  # 11:00-13:30 | 16:30-18:30
    return True


def evaluate_solution_routes(
    raw_routes: list[dict],
    orders: list[dict],
    dist_mat: np.ndarray,
    vehicles: list[dict],
    depart_min: float,
    cfg: dict,
    cluster_name: str,
    batch_name: str,
    veh_free_min: dict,
    fc_charged: set,
) -> tuple[list[dict], list[dict], set[int]]:
    """
    Lớp đánh giá chung cho MỌI thuật toán trên đội xe nội bộ:
    Nhận chuỗi đơn -> Tính giờ thực tế, chi phí, ràng buộc, cập nhật lịch rảnh xe.
    """
    routes_out, stops_out, assigned_local = [], [], set()
    srv_min = float(cfg["service_mins"])
    biz_start, biz_end = float(cfg["biz_start_min"]), float(cfg["biz_end_min"])

    for r_item in raw_routes:
        v_idx = r_item["veh_idx"]
        seq = [i for i in r_item["order_indices"] if i not in assigned_local]
        if not seq:
            continue

        veh = vehicles[v_idx]
        vid = veh["ID_VEHICLE"]
        spd = max(8.0, float(veh["EFF_SPEED_KMH"]))
        t = max(depart_min, float(veh_free_min.get(vid, depart_min)))
        t_start = t

        prev, km, load_w, load_v, rev, cod = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        route_code = f"{vid}|{batch_name}|{cluster_name}|{len(routes_out) + 1}"

        for step, o_idx in enumerate(seq, start=1):
            assigned_local.add(o_idx)
            o = orders[o_idx]
            seg_km = float(dist_mat[prev, o_idx + 1])
            km += seg_km
            t += (seg_km / spd) * 60.0

            poi_grp = classify_poi_time_group(o["LOCATION"], o.get("DELIVERY_NOTE", ""))
            in_biz_hours = biz_start <= t <= biz_end
            in_golden = check_poi_golden_window(poi_grp, t)

            w, vol = float(o["TOTAL_WEIGHT_KG"]), float(o["TOTAL_VOLUME_M3"])
            fee, cod_amt = float(o.get("SHIPPING_FEE", 0.0)), float(o.get("COD_AMOUNT", 0.0))
            load_w, load_v, rev, cod = load_w + w, load_v + vol, rev + fee, cod + cod_amt

            stops_out.append({
                "Mã Chuyến": route_code, "Mẻ": batch_name, "Cụm": cluster_name, "Mã Xe": vid,
                "Thứ Tự": step, "Mã Đơn": o["ORDER_ID"], "Hỏa Tốc": bool(o.get("HOA_TOC", False)),
                "Nhóm POI": poi_grp, "Khách Hàng": o["CUSTOMER_NAME"], "Địa Chỉ": o["LOCATION"],
                "LAT": o["LAT"], "LNG": o["LNG"],
                "Giờ Đến": fmt_hhmm(t), "Giờ Rời": fmt_hhmm(t + srv_min),
                "Arrival_Min": round(t, 1),
                "Inbound_Min": float(o.get("INBOUND_MIN", depart_min)),
                "Đạt Giờ HC": in_biz_hours,
                "Đạt Giờ Vàng": in_golden,
                "Tải Trọng (kg)": w, "Thể Tích (m³)": vol,
                "Phí Ship (VNĐ)": fee, "Tiền COD (VNĐ)": cod_amt,
            })
            t += srv_min
            prev = o_idx + 1

        # Quay về kho
        back_km = float(dist_mat[prev, 0])
        km += back_km
        t += (back_km / spd) * 60.0
        veh_free_min[vid] = t + 10.0

        fc_key = f"{vid}__DAY" if cfg["fc_once_per_day"] else ""
        fc = 0.0 if (fc_key and fc_key in fc_charged) else float(veh["FIXED_COST"])
        if fc > 0 and fc_key:
            fc_charged.add(fc_key)

        vc = km * float(veh["VARIABLE_COST"])
        routes_out.append({
            "Mã Chuyến": route_code, "Mẻ": batch_name, "Cụm": cluster_name,
            "Mã Xe": vid, "Loại Xe": veh["TRUCK"],
            "Giờ Xuất": fmt_hhmm(t_start), "Giờ Về": fmt_hhmm(t),
            "Start_Min": t_start, "End_Min": t,
            "Số Điểm": len(seq), "Quãng Đường (km)": round(km, 2),
            "Tải (kg)": round(load_w, 1), "Sức Chứa (kg)": veh["MAX_WEIGHT_KG"],
            "Thể Tích (m³)": round(load_v, 3), "Sức Chứa (m³)": veh["MAX_VOLUME_M3"],
            "Doanh Thu (VNĐ)": round(rev, 0), "Fixed Cost (VNĐ)": round(fc, 0),
            "Variable Cost (VNĐ)": round(vc, 0), "Tổng Chi Phí (VNĐ)": round(fc + vc, 0),
            "Lợi Nhuận (VNĐ)": round(rev - fc - vc, 0), "COD (VNĐ)": round(cod, 0),
        })

    return routes_out, stops_out, assigned_local


def compute_method_metrics(
    combo_name: str,
    cluster_method: str,
    routing_method: str,
    total_uploaded: int,
    total_valid: int,
    routes: list[dict],
    stops: list[dict],
    unassigned_count: int,
    solve_sec: float,
) -> dict:
    """Tính toàn bộ chỉ số Bảng 1, Bảng 2 và Bảng 4 cho 1 trong 9 phương án."""
    n_dispatched = len(stops)
    n_success = sum(1 for s in stops if s["Đạt Giờ HC"])
    n_golden = sum(1 for s in stops if s["Đạt Giờ Vàng"])
    urgent_stops = [s for s in stops if s["Hỏa Tốc"]]
    urgent_ok = sum(1 for s in urgent_stops if s["Đạt Giờ HC"])

    tot_km = sum(r["Quãng Đường (km)"] for r in routes)
    tot_run_mins = sum(r["End_Min"] - r["Start_Min"] for r in routes)
    makespan = max((r["End_Min"] for r in routes), default=0.0)
    tot_rev = sum(r["Doanh Thu (VNĐ)"] for r in routes)
    tot_cost = sum(r["Tổng Chi Phí (VNĐ)"] for r in routes)
    profit = tot_rev - tot_cost

    fill_w = (sum(r["Tải (kg)"] for r in routes) / max(1.0, sum(r["Sức Chứa (kg)"] for r in routes))) * 100.0
    fill_v = (sum(r["Thể Tích (m³)"] for r in routes) / max(0.01, sum(r["Sức Chứa (m³)"] for r in routes))) * 100.0
    avg_lead_mins = float(np.mean([max(0.0, s["Arrival_Min"] - s["Inbound_Min"]) for s in stops])) if stops else 0.0

    csl_score = (
        0.40 * (n_success / max(1, total_valid) * 100.0)
        + 0.30 * (n_golden / max(1, n_dispatched) * 100.0)
        + 0.30 * (urgent_ok / max(1, len(urgent_stops)) * 100.0 if urgent_stops else 100.0)
    )

    return {
        "Phương Án": combo_name,
        "Phân Cụm": cluster_method,
        "Phân Tuyến": routing_method,
        "Tổng Đơn Tải Lên": total_uploaded,
        "Đơn Hợp Lệ": total_valid,
        "Đơn Xuất Kho": n_dispatched,
        "Đơn Chưa Xếp": unassigned_count,
        "Đơn Thành Công": n_success,
        "Tỷ Lệ Thành Công (%)": round(n_success / max(1, total_valid) * 100.0, 1),
        "Tổng Km": round(tot_km, 1),
        "Km / Đơn": round(tot_km / max(1, n_dispatched), 2),
        "Tổng Giờ Chạy (h)": round(tot_run_mins / 60.0, 1),
        "Makespan": fmt_hhmm(makespan),
        "Số Xe / Chuyến": f"{len(set(r['Mã Xe'] for r in routes))} xe / {len(routes)} chuyến",
        "Đơn TB / Chuyến": round(n_dispatched / max(1, len(routes)), 1),
        "Lấp Đầy Tải (%)": round(fill_w, 1),
        "Lấp Đầy Thể Tích (%)": round(fill_v, 1),
        "Hỏa Tốc Đúng Hạn": f"{urgent_ok}/{len(urgent_stops)}",
        "Lead Time TB (phút)": round(avg_lead_mins, 0),
        "CSL Score": round(csl_score, 1),
        "Doanh Thu (VNĐ)": round(tot_rev, 0),
        "Tổng Chi Phí (VNĐ)": round(tot_cost, 0),
        "Lợi Nhuận (VNĐ)": round(profit, 0),
        "Biên LN (%)": round(profit / max(1.0, tot_rev) * 100.0, 1),
        "Chi Phí / Đơn (VNĐ)": round(tot_cost / max(1, n_dispatched), 0),
        "Thời Gian Giải (s)": round(solve_sec, 2),
    }
