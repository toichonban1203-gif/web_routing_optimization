# -*- coding: utf-8 -*-
import math
import numpy as np
import pandas as pd
from modules3.clustering import classify_poi_time_group

def fmt_hhmm(mins: float) -> str:
    m = int(round(mins))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def check_poi_golden_window(poi_group: str, arrival_min: float) -> bool:
    """Kiểm tra giờ đến có rơi vào khung giờ vàng của nhóm địa điểm không."""
    if poi_group == "HC_NE_TRUA":
        return (510 <= arrival_min <= 690) or (810 <= arrival_min <= 990)  # 08:30-11:30 | 13:30-16:30
    if poi_group == "NHA_DAN":
        return (660 <= arrival_min <= 810) or (990 <= arrival_min <= 1110) # 11:00-13:30 | 16:30-18:30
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
    Lớp đánh giá chung cho MỌI thuật toán:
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
            "Mã Xe": vid, "Loại Xe": veh["TRUCK"], "Thuê Ngoài": False,
            "Giờ Xuất": fmt_hhmm(t_start), "Giờ Về": fmt_hhmm(t),
            "Start_Min": t_start, "End_Min": t,
            "Số Điểm": len(seq), "Quãng Đường (km)": round(km, 2),
            "Tải (kg)": round(load_w, 1), "Sức Chứa (kg)": veh["MAX_WEIGHT_KG"],
            "Thể Tích (m³)": round(load_v, 3), "Sức Chứa (m³)": veh["MAX_VOLUME_M3"],
            "Doanh Thu (VNĐ)": round(rev, 0), "Fixed Cost (VNĐ)": round(fc, 0),
            "Variable Cost (VNĐ)": round(vc, 0), "Tổng Chi Phí (VNĐ)": round(fc + vc, 0),
            "Lợi Nhuận (VNĐ)": round(rev - fc - vc, 0), "COD (VNĐ)": round(cod, 0),
            "Ghi Chú": "Nội bộ",
        })

    return routes_out, stops_out, assigned_local


def route_unassigned_to_outsourced(
    unassigned_orders: list[dict],
    full_dist_mat: np.ndarray,
    ord_id_to_mat_idx: dict,
    cfg: dict,
) -> tuple[list[dict], list[dict]]:
    """
    Xử lý đơn rớt & đơn siêu trường qua Thuê ngoài (40 km/h, nghỉ trưa 12:00-13:00):
    - < 20 kg và < 1 m³  -> Thuê ngoài Loại 2
    - 20-100 kg hoặc 1-5 m³ -> Tiết kiệm Loại 1
    - > 100 kg hoặc > 5 m³ -> Xe tải Full
    """
    if not unassigned_orders:
        return [], []

    tiers = {"LOAI_2": [], "LOAI_1": [], "FULL": []}
    for o in unassigned_orders:
        w, v = float(o["TOTAL_WEIGHT_KG"]), float(o["TOTAL_VOLUME_M3"])
        if w > 100.0 or v > 5.0:
            tiers["FULL"].append(o)
        elif w >= 20.0 or v >= 1.0:
            tiers["LOAI_1"].append(o)
        else:
            tiers["LOAI_2"].append(o)

    tier_specs = {
        "LOAI_2": ("Thuê ngoài Loại 2 (<20kg)", 50.0, 1.0, 150000.0, 4500.0),
        "LOAI_1": ("Tiết kiệm Loại 1 (20-100kg)", 100.0, 5.0, 350000.0, 7500.0),
        "FULL":   (cfg.get("full_truck_name", "Xe Tải Full (>100kg)"),
                   float(cfg.get("full_truck_kg", 2500.0)),
                   float(cfg.get("full_truck_m3", 15.0)),
                   float(cfg.get("full_truck_fc", 950000.0)),
                   float(cfg.get("full_truck_vc", 11000.0))),
    }

    out_routes, out_stops = [], []
    spd = 40.0  # Quy định xe thuê ngoài chạy 40 km/h
    srv_min = float(cfg["service_mins"])

    for t_key, group_orders in tiers.items():
        if not group_orders:
            continue
        label, cap_kg, cap_m3, fc, vc_rate = tier_specs[t_key]

        # Gom tuyến tham lam gần nhất cho từng gói thuê ngoài
        rem = list(group_orders)
        trip_no = 0
        while rem:
            trip_no += 1
            t = max(510.0, max(float(o.get("READY_MIN", 510.0)) for o in rem))
            t_start = t
            prev_idx, km, lw, lv, rev, cod = 0, 0.0, 0.0, 0.0, 0.0, 0.0
            seq = []
            lunch_added = False

            while rem:
                rem.sort(key=lambda o: float(full_dist_mat[prev_idx, ord_id_to_mat_idx[o["ORDER_ID"]]]))
                cand = rem[0]
                if lw + cand["TOTAL_WEIGHT_KG"] > cap_kg or lv + cand["TOTAL_VOLUME_M3"] > cap_m3:
                    break
                rem.pop(0)
                m_idx = ord_id_to_mat_idx[cand["ORDER_ID"]]
                seg_km = float(full_dist_mat[prev_idx, m_idx])
                km += seg_km
                t += (seg_km / spd) * 60.0

                # Nghỉ trưa 12:00 - 13:00 (720 - 780)
                if not lunch_added and t >= 720.0:
                    t += 60.0
                    lunch_added = True

                seq.append(cand)
                lw += cand["TOTAL_WEIGHT_KG"]
                lv += cand["TOTAL_VOLUME_M3"]
                rev += cand.get("SHIPPING_FEE", 0.0)
                cod += cand.get("COD_AMOUNT", 0.0)

                r_code = f"OUT_{t_key}_{trip_no}"
                out_stops.append({
                    "Mã Chuyến": r_code, "Mẻ": "Thuê Ngoài", "Cụm": label, "Mã Xe": f"EXT_{t_key}_{trip_no}",
                    "Thứ Tự": len(seq), "Mã Đơn": cand["ORDER_ID"], "Hỏa Tốc": bool(cand.get("HOA_TOC", False)),
                    "Nhóm POI": classify_poi_time_group(cand["LOCATION"], cand.get("DELIVERY_NOTE", "")),
                    "Khách Hàng": cand["CUSTOMER_NAME"], "Địa Chỉ": cand["LOCATION"],
                    "LAT": cand["LAT"], "LNG": cand["LNG"],
                    "Giờ Đến": fmt_hhmm(t), "Giờ Rời": fmt_hhmm(t + srv_min),
                    "Arrival_Min": round(t, 1), "Inbound_Min": float(cand.get("INBOUND_MIN", t_start)),
                    "Đạt Giờ HC": cfg["biz_start_min"] <= t <= cfg["biz_end_min"],
                    "Đạt Giờ Vàng": True,
                    "Tải Trọng (kg)": cand["TOTAL_WEIGHT_KG"], "Thể Tích (m³)": cand["TOTAL_VOLUME_M3"],
                    "Phí Ship (VNĐ)": cand.get("SHIPPING_FEE", 0.0), "Tiền COD (VNĐ)": cand.get("COD_AMOUNT", 0.0),
                })
                t += srv_min
                prev_idx = m_idx

            if not seq:
                # Đơn đơn lẻ vượt cả sức chứa tối đa của gói -> cho đi 1 chuyến riêng
                cand = rem.pop(0)
                m_idx = ord_id_to_mat_idx[cand["ORDER_ID"]]
                km = float(full_dist_mat[0, m_idx]) * 2.0
                t += (km / spd) * 60.0 + srv_min
                seq = [cand]
                lw, lv = cand["TOTAL_WEIGHT_KG"], cand["TOTAL_VOLUME_M3"]
                rev, cod = cand.get("SHIPPING_FEE", 0.0), cand.get("COD_AMOUNT", 0.0)
            else:
                back_km = float(full_dist_mat[prev_idx, 0])
                km += back_km
                t += (back_km / spd) * 60.0

            vc = km * vc_rate
            out_routes.append({
                "Mã Chuyến": f"OUT_{t_key}_{trip_no}", "Mẻ": "Thuê Ngoài", "Cụm": label,
                "Mã Xe": f"EXT_{t_key}_{trip_no}", "Loại Xe": label, "Thuê Ngoài": True,
                "Giờ Xuất": fmt_hhmm(t_start), "Giờ Về": fmt_hhmm(t),
                "Start_Min": t_start, "End_Min": t,
                "Số Điểm": len(seq), "Quãng Đường (km)": round(km, 2),
                "Tải (kg)": round(lw, 1), "Sức Chứa (kg)": cap_kg,
                "Thể Tích (m³)": round(lv, 3), "Sức Chứa (m³)": cap_m3,
                "Doanh Thu (VNĐ)": round(rev, 0), "Fixed Cost (VNĐ)": round(fc, 0),
                "Variable Cost (VNĐ)": round(vc, 0), "Tổng Chi Phí (VNĐ)": round(fc + vc, 0),
                "Lợi Nhuận (VNĐ)": round(rev - fc - vc, 0), "COD (VNĐ)": round(cod, 0),
                "Ghi Chú": "Đã bao gồm nghỉ trưa" if lunch_added else "Thuê ngoài",
            })

    return out_routes, out_stops


def compute_method_metrics(
    combo_name: str,
    cluster_method: str,
    routing_method: str,
    total_uploaded: int,
    total_valid: int,
    routes: list[dict],
    stops: list[dict],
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

    # Customer Service Level tổng hợp (0 - 100 điểm)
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
