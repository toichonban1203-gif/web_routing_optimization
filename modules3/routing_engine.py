# -*- coding: utf-8 -*-
import datetime as dt
import gc
import io
import math
import numpy as np
import requests
import pandas as pd
import streamlit as st
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
from modules.utils_master import parse_num, free_memory, to_float_series
from modules3.routing_timeline import render_dispatch_timeline, render_routing_map

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
MAX_NODES_LIMIT = 150
OVERSIZED_WEIGHT_LIMIT_KG = 50.0

# ============================================================================
# 🛡️ 1. VALIDATION & LÀM SẠCH ĐẦU VÀO
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str, keep_cols: list) -> pd.DataFrame:
    clean = df.reindex(columns=keep_cols)
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[(clean["LAT"].between(8.0, 24.5)) & (clean["LNG"].between(102.0, 110.0))]
    clean[id_col] = clean[id_col].astype(str).str.strip()
    return clean[clean[id_col] != ""].drop_duplicates(subset=[id_col]).reset_index(drop=True)

def _match_node_traffic_factor(location_str: str, ward_factors: list) -> float:
    if not ward_factors or not location_str:
        return 1.0
    loc_low = str(location_str).lower()
    for ward, val in ward_factors:
        if ward and ward in loc_low:
            return val
    return round(sum(v for _, v in ward_factors) / len(ward_factors), 2)

def _get_shift_order(shift_name: str) -> int:
    s_low = str(shift_name or "").lower()
    if "chiều" in s_low or "pm" in s_low:
        return 2
    return 1

def _get_shift_default_start_min(shift_name: str) -> int:
    shift_windows = st.session_state.get("shift_windows", {})
    if shift_name in shift_windows:
        return int(shift_windows[shift_name][0])
    s_low = str(shift_name or "").lower()
    return 780 if ("chiều" in s_low or "pm" in s_low) else 360

def _get_batch_ready_depart_minutes(batch_id: str, batch_window: str = "", shift_name: str = "") -> int:
    """
    Tính giờ xuất bến sớm nhất của Mẻ:
    = max(Giờ bắt đầu Ca giao, Giờ đơn cuối cùng của mẻ nhập kho + 15 phút đệm xử lý).
    """
    shift_start_m = _get_shift_default_start_min(shift_name)
    buffer_m = int(st.session_state.get("batch_buffer_mins", 15))

    ready_map = st.session_state.get("batch_ready_mins_map", {})
    if batch_id in ready_map:
        return max(shift_start_m, int(ready_map[batch_id]))

    sched_df = st.session_state.get("solving_batch_schedule_df")
    if sched_df is not None and not sched_df.empty and "BATCH_ID" in sched_df.columns:
        matched = sched_df[sched_df["BATCH_ID"] == batch_id]
        if not matched.empty and pd.notna(matched.iloc[0]["END_TIME"]):
            t = matched.iloc[0]["END_TIME"]
            if isinstance(t, dt.time):
                return max(shift_start_m, t.hour * 60 + t.minute + buffer_m)

    if batch_window and "➔" in str(batch_window):
        try:
            hh, mm = str(batch_window).split("➔")[1].strip().split(":")[:2]
            return max(shift_start_m, int(hh) * 60 + int(mm) + buffer_m)
        except Exception:
            pass

    return shift_start_m + buffer_m

def _get_shift_end_min(shift_name: str) -> int:
    shift_windows = st.session_state.get("shift_windows", {})
    if shift_name in shift_windows:
        return int(shift_windows[shift_name][1])
    return 1080 if _get_shift_order(shift_name) == 2 else 660

def _fmt_minutes(total_mins: float) -> str:
    m_int = int(round(total_mins))
    hh = (m_int // 60) % 24
    mm = m_int % 60
    return f"{hh:02d}:{mm:02d}"

def _get_fc_charge_key(veh_id: str, shift_lbl: str, batch_lbl: str, cluster_lbl: str, fc_mode: str) -> str:
    if "Ngày" in fc_mode:
        return f"{veh_id}__DAY"
    if "Ca" in fc_mode:
        return f"{veh_id}__{shift_lbl}"
    return ""

# ============================================================================
# 🧭 2. THUẬT TOÁN PHÂN CỤM K-MEANS & K-MEDOIDS
# ============================================================================
def _k_optimal(df_pool, df_veh, ready_map, wh_lat, wh_lng, speed_kmh, service_mins):
    """K = min(ceil(max(K_capacity, K_time) * 1.1), số xe thực có)."""
    k_cap = max(
        df_pool["TOTAL_WEIGHT_KG"].sum() / df_veh["MAX_WEIGHT_KG"].mean(),
        df_pool["TOTAL_VOLUME_M3"].sum() / df_veh["MAX_VOLUME_M3"].mean(),
    )
    events = []
    for _, o in df_pool[df_pool["HOA_TOC"]].iterrows():
        start = ready_map[o["BATCH"]]
        km = math.hypot((o["LAT"] - wh_lat) * 111.0, (o["LNG"] - wh_lng) * 104.0) * 1.3
        events += [(start, 1), (start + 2 * km / speed_kmh * 60 + service_mins, -1)]
    k_time = running = 0
    for _, step in sorted(events):
        running += step
        k_time = max(k_time, running)
    k = max(1, min(math.ceil(max(k_cap, k_time) * 1.1), len(df_veh)))
    return k, math.ceil(k_cap), k_time

def _bearing_distance(df_sub, road_mat, wh_lat, wh_lng, angle_weight):
    """Ma trận khoảng cách trộn đường bộ với góc phương vị nhìn từ kho (chia kiểu miếng bánh)."""
    lat = df_sub["LAT"].to_numpy(dtype=np.float64)
    lng = df_sub["LNG"].to_numpy(dtype=np.float64)
    if road_mat is None:
        road_mat = np.hypot((lat[:, None] - lat[None, :]) * 111.0, (lng[:, None] - lng[None, :]) * 104.0)
    road = (road_mat + road_mat.T) / 2.0
    road = road / max(road.max(), 1e-9)
    theta = np.arctan2((lng - wh_lng) * math.cos(math.radians(wh_lat)), lat - wh_lat)
    diff = np.abs(theta[:, None] - theta[None, :])
    angle = np.minimum(diff, 2 * np.pi - diff) / np.pi
    return (1 - angle_weight) * road + angle_weight * angle

def _cluster_orders(
    df_sub: pd.DataFrame,
    n_clusters: int,
    method: str = "K-Medoids",
    ord_dist_mat: np.ndarray = None,
    seed: int = 42
) -> np.ndarray:
    n = len(df_sub)
    k = max(1, min(int(n_clusters), n))
    if k == 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)

    rng = np.random.default_rng(seed)

    if method == "K-Means":
        coords = df_sub[["LAT", "LNG"]].to_numpy(dtype=np.float64)
        centroids = np.empty((k, 2), dtype=np.float64)
        centroids[0] = coords[rng.integers(0, n)]
        for c_idx in range(1, k):
            dist_sq = np.min(np.sum((coords[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=2), axis=1)
            probs = dist_sq / dist_sq.sum() if dist_sq.sum() > 0 else np.ones(n) / n
            centroids[c_idx] = coords[rng.choice(n, p=probs)]

        labels = np.zeros(n, dtype=np.int32)
        for _ in range(40):
            dists = np.sum((coords[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            for c_idx in range(k):
                mask = labels == c_idx
                if np.any(mask):
                    centroids[c_idx] = coords[mask].mean(axis=0)
                else:
                    centroids[c_idx] = coords[rng.integers(0, n)]
        return labels

    if ord_dist_mat is not None and ord_dist_mat.shape == (n, n):
        D = ord_dist_mat
    else:
        coords = df_sub[["LAT", "LNG"]].to_numpy(dtype=np.float64)
        D = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))

    medoids = [int(rng.integers(0, n))]
    for _ in range(1, k):
        min_d = np.min(D[:, medoids], axis=1)
        probs = min_d / min_d.sum() if min_d.sum() > 0 else np.ones(n) / n
        medoids.append(int(rng.choice(n, p=probs)))
    medoids = np.array(medoids, dtype=np.int32)

    labels = np.argmin(D[:, medoids], axis=1).astype(np.int32)
    for _ in range(30):
        new_medoids = medoids.copy()
        for c_idx in range(k):
            cluster_nodes = np.where(labels == c_idx)[0]
            if len(cluster_nodes) > 0:
                sub_D = D[np.ix_(cluster_nodes, cluster_nodes)]
                best_local = int(np.argmin(sub_D.sum(axis=1)))
                new_medoids[c_idx] = cluster_nodes[best_local]
        new_labels = np.argmin(D[:, new_medoids], axis=1).astype(np.int32)
        if np.array_equal(medoids, new_medoids) and np.array_equal(labels, new_labels):
            break
        medoids, labels = new_medoids, new_labels

    return labels

# ============================================================================
# ⚡ 3. OSRM & OR-TOOLS SOLVER ENGINE
# ============================================================================
@st.cache_data(ttl=1800, max_entries=5, show_spinner=False)
def fetch_osrm_matrix_cached(coords_tuple: tuple[tuple[float, float], ...], chunk_size: int = 45) -> np.ndarray:
    n = len(coords_tuple)
    dist_km = np.zeros((n, n), dtype=np.float64)
    coords_str_list = [f"{lng:.6f},{lat:.6f}" for lat, lng in coords_tuple]

    with requests.Session() as session:
        for s_start in range(0, n, chunk_size):
            s_end = min(s_start + chunk_size, n)
            for d_start in range(0, n, chunk_size):
                d_end = min(d_start + chunk_size, n)

                local_idx = list(range(s_start, s_end)) + [i for i in range(d_start, d_end) if not (s_start <= i < s_end)]
                pos = {node: k for k, node in enumerate(local_idx)}
                url = f"{OSRM_TABLE_URL}/{';'.join(coords_str_list[i] for i in local_idx)}"
                params = {
                    "sources": ";".join(str(pos[i]) for i in range(s_start, s_end)),
                    "destinations": ";".join(str(pos[i]) for i in range(d_start, d_end)),
                    "annotations": "distance"
                }

                resp = session.get(url, params=params, timeout=20)
                resp.raise_for_status()
                data = resp.json()
                resp.close()
                if data.get("code") != "Ok" or "distances" not in data:
                    raise RuntimeError(f"OSRM lỗi: {data.get('message', 'Không xác định')}")

                block = np.array(data["distances"], dtype=np.float64) / 1000.0
                block = np.where(np.isfinite(block) & (block >= 0), np.round(block, 3), 9999.0)
                dist_km[s_start:s_end, d_start:d_end] = block
                del data, block, resp

    np.fill_diagonal(dist_km, 0.0)
    return dist_km

def _solve_vrp(
    wh_records, ord_records, veh_records, raw_dist_km, adj_dist_km, time_limit_sec,
    context_meta: dict,
    veh_free_min_map: dict,
    veh_fc_charged_set: set
) -> dict:
    num_wh, num_ord, num_veh = len(wh_records), len(ord_records), len(veh_records)
    total_nodes = num_wh + num_ord

    raw_dist_km = np.asarray(raw_dist_km, dtype=np.float64)
    adj_dist_km = np.asarray(adj_dist_km, dtype=np.float64)

    shift_lbl = context_meta.get("SHIFT", "")
    batch_lbl = context_meta.get("BATCH", "")
    window_lbl = context_meta.get("BATCH_WINDOW", "")
    cluster_lbl = context_meta.get("CLUSTER", "")
    fc_mode = context_meta.get("FC_MODE", "Ngày")
    batch_depart_min = float(context_meta.get("DEPART_MIN", 375.0))
    avg_speed_kmh = max(10.0, float(context_meta.get("SPEED_KMH", 35.0)))
    service_mins = max(2.0, float(context_meta.get("SERVICE_MINS", 15.0)))

    starts = [v % num_wh for v in range(num_veh)]
    ends = [v % num_wh for v in range(num_veh)]

    manager = pywrapcp.RoutingIndexManager(total_nodes, num_veh, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    cost_cb_by_var = {}
    eff_fc_by_vidx = []

    for v_idx, veh in enumerate(veh_records):
        vid = veh["ID_VEHICLE"]
        vc = max(1.0, float(veh["VARIABLE_COST"]))
        raw_fc = max(0.0, float(veh["FIXED_COST"]))

        c_key = _get_fc_charge_key(vid, shift_lbl, batch_lbl, cluster_lbl, fc_mode)
        eff_fc = 0.0 if c_key in veh_fc_charged_set else raw_fc
        eff_fc_by_vidx.append(eff_fc)

        if vc not in cost_cb_by_var:
            cost_mat = np.rint(adj_dist_km * vc).astype(np.int64).tolist()
            cost_cb_by_var[vc] = routing.RegisterTransitCallback(
                lambda f_i, t_i, m=cost_mat: m[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)]
            )
        routing.SetArcCostEvaluatorOfVehicle(cost_cb_by_var[vc], v_idx)
        routing.SetFixedCostOfVehicle(int(round(eff_fc)), v_idx)

    demands_w = [0] * num_wh + [max(0, int(round(float(o["TOTAL_WEIGHT_KG"]) * 1000))) for o in ord_records]
    cap_w = [max(1, int(round(float(v["MAX_WEIGHT_KG"]) * 1000))) for v in veh_records]
    w_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_w[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(w_cb, 0, cap_w, True, "WeightCap")

    demands_v = [0] * num_wh + [max(0, int(round(float(o["TOTAL_VOLUME_M3"]) * 10000))) for o in ord_records]
    cap_v = [max(1, int(round(float(v["MAX_VOLUME_M3"]) * 10000))) for v in veh_records]
    v_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_v[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(v_cb, 0, cap_v, True, "VolCap")

    dist_m = np.rint(raw_dist_km * 1000).astype(np.int64).tolist()
    dist_cb = routing.RegisterTransitCallback(
        lambda f_i, t_i: dist_m[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)]
    )
    max_dists = [max(1000, int(round((float(v["MAX_DISTANCE"]) or 150.0) * 1000))) for v in veh_records]
    routing.AddDimensionWithVehicleCapacity(dist_cb, 0, max_dists, True, "DistLimit")

    # Ràng buộc ca giao: mỗi xe phải giao xong và VỀ KHO trước giờ hết ca
    shift_end_min = float(context_meta.get("SHIFT_END_MIN", 1080.0))
    sec_mat = np.ceil(adj_dist_km / avg_speed_kmh * 3600.0)
    sec_mat[num_wh:, :] += math.ceil(service_mins * 60)
    sec_mat = sec_mat.astype(np.int64).tolist()
    time_cb = routing.RegisterTransitCallback(
        lambda f_i, t_i: sec_mat[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)]
    )
    avail_sec = [
        max(0, int((shift_end_min - max(batch_depart_min, float(veh_free_min_map.get(v["ID_VEHICLE"], 0.0)))) * 60))
        for v in veh_records
    ]
    routing.AddDimensionWithVehicleCapacity(time_cb, 0, avail_sec, True, "ShiftTime")

    for node_idx in range(num_wh, total_nodes):
        o = ord_records[node_idx - num_wh]
        urgent = bool(o.get("HOA_TOC", False))
        routing.AddDisjunction([manager.NodeToIndex(node_idx)], 100_000_000_000 if urgent else 10_000_000_000)

    time_dim = routing.GetDimensionOrDie("ShiftTime")
    late_cost_per_sec = max(1, int(round(float(context_meta.get("URGENT_COST_MIN", 1000)) / 60.0)))
    for i, o in enumerate(ord_records):
        if o.get("HOA_TOC", False):
            index = manager.NodeToIndex(num_wh + i)
            time_dim.SetCumulVarSoftUpperBound(index, 0, late_cost_per_sec)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(int(time_limit_sec))

    solution = routing.SolveWithParameters(params)
    if not solution:
        return {"ok": False, "routes": [], "stops": [], "unassigned": [o["ORDER_ID"] for o in ord_records]}

    routes_summary, stop_details, assigned_set = [], [], set()

    for v_idx in range(num_veh):
        index = routing.Start(v_idx)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue

        veh = veh_records[v_idx]
        veh_id = veh["ID_VEHICLE"]
        trip_id = f"{veh_id}|{shift_lbl}|{batch_lbl}|{cluster_lbl}|{context_meta.get('PASS', 1)}"
        wh = wh_records[starts[v_idx]]
        route_nodes, tot_raw, tot_adj, tot_w, tot_v, tot_rev, tot_cod, step = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0

        cur_time_min = max(batch_depart_min, float(veh_free_min_map.get(veh_id, batch_depart_min)))
        depart_str = _fmt_minutes(cur_time_min)

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            next_index = solution.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)

            seg_raw = float(raw_dist_km[node, next_node])
            seg_adj = float(adj_dist_km[node, next_node])
            tot_raw += seg_raw
            tot_adj += seg_adj
            travel_mins = (seg_adj / avg_speed_kmh) * 60.0

            if node < num_wh:
                route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
            else:
                o_idx = node - num_wh
                assigned_set.add(o_idx)
                o = ord_records[o_idx]
                tot_w += float(o["TOTAL_WEIGHT_KG"])
                tot_v += float(o["TOTAL_VOLUME_M3"])
                tot_rev += float(o.get("SHIPPING_FEE", 0.0))
                tot_cod += float(o.get("COD_AMOUNT", 0.0))
                route_nodes.append(f"📦 {o['ORDER_ID']}")
                step += 1

                arr_str = _fmt_minutes(cur_time_min)
                dep_str = _fmt_minutes(cur_time_min + service_mins)

                stop_details.append({
                    "Mã Chuyến": trip_id,
                    "Ca Giao": shift_lbl,
                    "Mẻ Nhập Kho": batch_lbl,
                    "Khung Nhập Kho": window_lbl,
                    "Cụm Địa Lý": cluster_lbl,
                    "Mã Xe": veh_id,
                    "Loại Xe": veh["TRUCK"],
                    "Kho Xuất Phát": wh["ID_WAREHOUSE"],
                    "Kho Tên": wh["NAME"],
                    "Kho LAT": float(wh["LAT"]),
                    "Kho LNG": float(wh["LNG"]),
                    "Thứ Tự": step,
                    "Mã Đơn": o["ORDER_ID"],
                    "Hỏa Tốc": "⚡" if o.get("HOA_TOC") else "",
                    "Khách Hàng": o["CUSTOMER_NAME"],
                    "Địa Chỉ": o["LOCATION"],
                    "LAT": float(o["LAT"]),
                    "LNG": float(o["LNG"]),
                    "Giờ Đến": arr_str,
                    "Giờ Rời": dep_str,
                    "Tải Trọng (kg)": round(float(o["TOTAL_WEIGHT_KG"]), 2),
                    "Thể Tích (m³)": round(float(o["TOTAL_VOLUME_M3"]), 3),
                    "Phí Ship (VNĐ)": round(float(o.get("SHIPPING_FEE", 0.0)), 0),
                    "Tiền COD (VNĐ)": round(float(o.get("COD_AMOUNT", 0.0)), 0),
                })
                cur_time_min += service_mins

            cur_time_min += travel_mins
            index = next_index

        return_str = _fmt_minutes(cur_time_min)
        veh_free_min_map[veh_id] = cur_time_min + 10.0

        c_key = _get_fc_charge_key(veh_id, shift_lbl, batch_lbl, cluster_lbl, fc_mode)
        applied_fc = eff_fc_by_vidx[v_idx]
        if applied_fc > 0 and c_key:
            veh_fc_charged_set.add(c_key)

        var_cost = tot_adj * float(veh["VARIABLE_COST"])
        total_cost = applied_fc + var_cost
        profit = tot_rev - total_cost

        route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
        routes_summary.append({
            "Mã Chuyến": trip_id,
            "Ca Giao": shift_lbl,
            "Mẻ Nhập Kho": batch_lbl,
            "Khung Nhập Kho": window_lbl,
            "Cụm Địa Lý": cluster_lbl,
            "Mã Xe": veh_id,
            "Loại Xe": veh["TRUCK"],
            "Kho Xuất Phát": wh["NAME"],
            "Kho LAT": float(wh["LAT"]),
            "Kho LNG": float(wh["LNG"]),
            "Giờ Xuất Phát": depart_str,
            "Giờ Về Kho": return_str,
            "Số Điểm": step,
            "Lộ Trình": " ➔ ".join(route_nodes),
            "Quãng Đường OSRM (km)": round(tot_raw, 2),
            "Quãng Đường Quy Đổi K_ij (km)": round(tot_adj, 2),
            "Tổng Tải (kg)": round(tot_w, 1),
            "Tải Trọng Xe (kg)": f"{tot_w:,.1f} / {float(veh['MAX_WEIGHT_KG']):,.0f}",
            "Tổng Thể Tích (m³)": round(tot_v, 3),
            "Thể Tích Xe (m³)": f"{tot_v:,.2f} / {float(veh['MAX_VOLUME_M3']):,.1f}",
            "Doanh Thu Phí Ship (VNĐ)": round(tot_rev, 0),
            "Chi Phí Cố Định (VNĐ)": round(applied_fc, 0),
            "Chi Phí Biến Đổi (VNĐ)": round(var_cost, 0),
            "Chi Phí Vận Hành (VNĐ)": round(total_cost, 0),
            "Lợi Nhuận Tuyến (VNĐ)": round(profit, 0),
            "Tổng Tiền COD (VNĐ)": round(tot_cod, 0),
        })

    unassigned = [ord_records[i]["ORDER_ID"] for i in range(num_ord) if i not in assigned_set]
    return {"ok": True, "routes": routes_summary, "stops": stop_details, "unassigned": unassigned}

@st.cache_data(max_entries=2, ttl=600, show_spinner=False)
def _build_hierarchical_excel(
    shift_summary: list,
    batch_summary: list,
    cluster_summary: list,
    routes: list,
    stops: list,
    oversized_orders: list = None
) -> bytes:
    drop_geo_cols = ["Kho LAT", "Kho LNG", "LAT", "LNG", "Kho Tên"]
    with io.BytesIO() as buf:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            pd.DataFrame(shift_summary).to_excel(writer, sheet_name="1_TONG_HOP_THEO_CA", index=False)
            pd.DataFrame(batch_summary).to_excel(writer, sheet_name="2_TONG_HOP_THEO_ME", index=False)
            pd.DataFrame(cluster_summary).to_excel(writer, sheet_name="3_TONG_HOP_THEO_CUM", index=False)
            pd.DataFrame(routes).drop(columns=drop_geo_cols, errors="ignore").to_excel(writer, sheet_name="4_CHI_TIET_TUYEN_XE", index=False)
            pd.DataFrame(stops).drop(columns=drop_geo_cols, errors="ignore").to_excel(writer, sheet_name="5_CHI_TIET_DIEM_GIAO", index=False)
            if oversized_orders:
                pd.DataFrame(oversized_orders).drop(columns=drop_geo_cols, errors="ignore").to_excel(
                    writer, sheet_name="6_POOL_DON_SIEU_TRUONG", index=False
                )
        return buf.getvalue()

# ============================================================================
# 🖥️ 4. GIAO DIỆN MODULE 3: HIERARCHICAL ROUTING ENGINE
# ============================================================================
def render_routing_engine_tab():
    st.header("🚛 Module 3: Tối Ưu Định Tuyến Phân Cấp (Ca Sáng/Chiều ➔ Mẻ Nhập Kho ➔ Cụm ➔ OR-Tools)")
    st.caption("⚡ *Các đơn siêu trường (> 50 kg) được tách sang Pool riêng không đưa vào phân tuyến; xe chỉ xuất bến sau khi đơn cuối của mẻ + đệm xử lý (15p) và về kho trước giờ hết ca.*")

    missing = [
        lbl for key, lbl in [("fleet_final_df", "Hạm đội xe"), ("wh_final_df", "Danh sách kho"), ("ord_final_df", "Danh sách đơn hàng")]
        if key not in st.session_state or st.session_state[key].empty
    ]
    if missing:
        st.error("⛔ Thiếu dữ liệu đầu vào từ Tab 1: **" + ", ".join(missing) + "**.")
        return

    df_wh = _sanitize_geo_df(st.session_state["wh_final_df"], "ID_WAREHOUSE", ["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG"])
    df_ord_all = _sanitize_geo_df(
        st.session_state["ord_final_df"], "ORDER_ID",
        ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "SHIFT", "BATCH", "BATCH_WINDOW",
         "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT", "LAT", "LNG", "HOA_TOC"]
    )
    df_ord_all["HOA_TOC"] = df_ord_all["HOA_TOC"].fillna(False).astype(bool)
    df_ord_all["TOTAL_WEIGHT_KG"] = to_float_series(df_ord_all["TOTAL_WEIGHT_KG"])
    df_ord_all["TOTAL_VOLUME_M3"] = to_float_series(df_ord_all["TOTAL_VOLUME_M3"])
    df_ord_all["SHIPPING_FEE"] = to_float_series(df_ord_all["SHIPPING_FEE"])
    df_ord_all["COD_AMOUNT"] = to_float_series(df_ord_all["COD_AMOUNT"])

    # Tách dứt khoát các đơn siêu trường (> 50 kg) sang Pool riêng, không cho vào phân tuyến
    oversized_limit_kg = float(st.session_state.get("oversized_limit_kg", OVERSIZED_WEIGHT_LIMIT_KG))
    oversized_mask = df_ord_all["TOTAL_WEIGHT_KG"] > oversized_limit_kg
    df_oversized = df_ord_all[oversized_mask].copy().reset_index(drop=True)
    df_ord = df_ord_all[~oversized_mask].copy().reset_index(drop=True)
    st.session_state["oversized_orders_df"] = df_oversized

    veh_cols = ["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]
    df_veh = st.session_state["fleet_final_df"].reindex(columns=veh_cols)

    for num_col in ["MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST"]:
        df_veh[num_col] = to_float_series(df_veh[num_col])
    df_veh["MAX_DISTANCE"] = df_veh["MAX_DISTANCE"].apply(lambda x: parse_num(x) or 150.0)
    df_veh = df_veh[(df_veh["MAX_WEIGHT_KG"] > 0) & (df_veh["MAX_VOLUME_M3"] > 0)].reset_index(drop=True)

    if df_wh.empty or df_veh.empty:
        st.error("⛔ Dữ liệu Kho hoặc Xe hợp lệ đang trống. Vui lòng kiểm tra lại Tab 1!")
        return

    if not df_oversized.empty:
        st.warning(
            f"📦 **Đã tách {len(df_oversized)} đơn siêu trường (> {oversized_limit_kg:g} kg)** sang **Pool riêng** "
            f"(Tổng tải: `{df_oversized['TOTAL_WEIGHT_KG'].sum():,.1f} kg`) — **không đưa vào phân tuyến** để tránh làm rớt các đơn nhỏ."
        )
        with st.expander(f"📋 Xem danh sách {len(df_oversized)} đơn siêu trường (> {oversized_limit_kg:g} kg) trong Pool riêng", expanded=False):
            st.dataframe(
                df_oversized[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "SHIFT", "BATCH", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT"]],
                use_container_width=True,
                hide_index=True
            )

    if df_ord.empty:
        st.info("ℹ️ Toàn bộ đơn hàng hiện tại đều thuộc Pool siêu trường (> 50 kg), không còn đơn chuẩn để phân tuyến.")
        return

    shift_windows = st.session_state.get("shift_windows", {})
    m_lbl = next((k for k in shift_windows if "sáng" in k.lower()), "Ca Sáng (06:00 - 11:00)")
    a_lbl = next((k for k in shift_windows if "chiều" in k.lower()), "Ca Chiều (13:00 - 18:00)")
    buffer_m = int(st.session_state.get("batch_buffer_mins", 15))

    df_ord["SHIFT"] = df_ord["SHIFT"].fillna(m_lbl).astype(str).apply(
        lambda s: a_lbl if ("chiều" in s.lower() or "pm" in s.lower() or "tối" in s.lower() or "đêm" in s.lower()) else m_lbl
    )
    df_ord["BATCH"] = df_ord["BATCH"].fillna("Mẻ 1").astype(str).str.strip()
    df_ord.loc[df_ord["BATCH"] == "", "BATCH"] = "Mẻ 1"
    df_ord["BATCH_WINDOW"] = df_ord["BATCH_WINDOW"].fillna("06:00 ➔ 07:30").astype(str).str.strip()

    unique_shifts = sorted(df_ord["SHIFT"].unique(), key=_get_shift_order)
    st.info(
        f"📊 **Quy mô hàng đợi phân tuyến:** `{len(df_ord)} đơn chuẩn` (đã loại `{len(df_oversized)}` đơn > {oversized_limit_kg:g} kg) | `{len(df_wh)} kho` | `{len(df_veh)} xe` — "
        f"Phân bổ giao trên **{len(unique_shifts)} ca**: `{' ➔ '.join(unique_shifts)}` (Đệm xử lý sau nhập kho: **+{buffer_m} phút**)"
    )

    st.markdown("### ⚙️ Cấu Hình Phân Cụm & Tham Số Định Tuyến")
    c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.5, 1.5])
    cluster_method = c1.selectbox(
        "🧭 Thuật toán phân cụm trong mỗi mẻ:",
        options=["K-Medoids + Góc phương vị", "K-Means (Theo tọa độ LAT/LNG)"],
        index=0,
        key="m3_cluster_method"
    )
    cluster_mode = c2.selectbox(
        "🔢 Cách chia số cụm / mẻ:",
        options=["K tối ưu theo ca", "Cố định số cụm mỗi mẻ"],
        index=0,
        key="m3_cluster_mode"
    )
    fixed_k = c3.number_input(
        "Số cụm (nếu chọn cố định):",
        min_value=1, max_value=15, value=2, step=1,
        disabled=(cluster_mode != "Cố định số cụm mỗi mẻ"),
        key="m3_fixed_k"
    )
    time_limit = c4.number_input(
        "⏱️ Thời gian giải / cụm (giây):",
        min_value=1, max_value=30, value=2, step=1,
        key="m3_tlim"
    )

    d1, d2, d2b, d3, d4 = st.columns(5)
    day_opt = d1.selectbox("📅 Ngày mô phỏng tắc đường:", ["T2", "T3", "T4", "T5", "T6", "T7", "CN"], key="m3_day")
    tf_am = d2.selectbox("🚦 Khung GT cho ca sáng:", ["CA1", "CA2", "CA3", "CA4"], index=0, key="m3_tf_am")
    tf_pm = d2b.selectbox("🚦 Khung GT cho ca chiều:", ["CA1", "CA2", "CA3", "CA4"], index=2, key="m3_tf_pm")

    pr_cfg = st.session_state.get("pre_routing_config", {})
    default_speed = float(pr_cfg.get("avg_speed_kmh", 35.0) or 35.0)
    default_service = float(pr_cfg.get("service_time_mins", 10.0) or 10.0)

    avg_speed = d3.number_input("🚀 Vận tốc TB (km/h):", min_value=10.0, max_value=80.0, value=default_speed, step=5.0, key="m3_speed")
    service_mins = d4.number_input("⏱️ Bốc/dỡ mỗi điểm (phút):", min_value=2.0, max_value=60.0, value=default_service, step=1.0, key="m3_srv")

    e1, e2 = st.columns(2)
    angle_weight = e1.slider("🥧 Trọng số góc phương vị:", 0.0, 1.0, 0.6, 0.1, key="m3_angle_w")
    urgent_cost = e2.number_input("⚡ Phạt hỏa tốc (đ/phút chờ):", min_value=60, value=1000, step=100, key="m3_urgent_cost")

    fixed_cost_mode = st.radio(
        "💰 Đơn vị tính Chi phí cố định (Fixed Cost) của mỗi xe:",
        options=[
            "Tính 1 lần / Ngày (Chỉ tính ở chuyến đầu tiên trong ngày)",
            "Tính 1 lần / Ca (Mỗi Ca Sáng / Ca Chiều tính 1 lần)",
            "Tính trên mỗi chuyến xuất bến"
        ],
        index=0,
        horizontal=True,
        key="m3_fc_mode"
    )

    if st.button("🚀 Chạy Phân Tuyến (Ca Giao ➔ Mẻ ➔ Cụm)", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0)
        status_box = st.empty()

        try:
            traffic_raw = pr_cfg.get("traffic_matrix", [])
            wh_tup = tuple(df_wh[["ID_WAREHOUSE", "NAME", "LAT", "LNG"]].to_dict("records"))
            veh_tup = tuple(df_veh.to_dict("records"))
            num_wh = len(df_wh)

            all_routes, all_stops, all_unassigned = [], [], []
            cluster_records, batch_records, shift_records = [], [], []

            total_batches = sum(df_ord[df_ord["SHIFT"] == sh]["BATCH"].nunique() for sh in unique_shifts)
            done_batches = 0
            method_short = "K-Medoids" if "K-Medoids" in cluster_method else "K-Means"

            veh_free_min_map = {v["ID_VEHICLE"]: 0.0 for v in veh_tup}
            veh_fc_charged_set = set()

            for shift_name in unique_shifts:
                df_shift = df_ord[df_ord["SHIFT"] == shift_name].copy()
                if df_shift.empty:
                    continue

                shift_start_min = _get_shift_default_start_min(shift_name)
                shift_end_min = _get_shift_end_min(shift_name)
                time_col = f"{day_opt}_{tf_pm if _get_shift_order(shift_name) == 2 else tf_am}"
                ward_factors = [
                    (str(r.get("WARD", "")).strip().lower(), max(1.0, float(r.get(time_col, 1.0))))
                    for r in traffic_raw
                ]
                for vid in veh_free_min_map:
                    veh_free_min_map[vid] = max(veh_free_min_map[vid], float(shift_start_min))

                batch_meta_list = []
                for b_id, grp in df_shift.groupby("BATCH"):
                    b_win = grp["BATCH_WINDOW"].iloc[0] if "BATCH_WINDOW" in grp.columns else ""
                    depart_mins = _get_batch_ready_depart_minutes(b_id, b_win, shift_name)
                    batch_meta_list.append((depart_mins, b_id, b_win))
                batch_meta_list.sort(key=lambda x: (x[0], str(x[1])))

                k_shift, k_cap, k_time = _k_optimal(
                    df_shift, df_veh, {b: d for d, b, _ in batch_meta_list},
                    float(df_wh["LAT"].iloc[0]), float(df_wh["LNG"].iloc[0]), avg_speed, service_mins
                )
                st.caption(f"🧮 {shift_name}: K_capacity={k_cap}, K_time={k_time}, K_optimal={k_shift}")

                shift_routes_cnt, shift_raw_km, shift_adj_km, shift_cost, shift_rev, shift_cod = 0, 0.0, 0.0, 0.0, 0.0, 0.0
                shift_assigned_orders = 0

                for batch_depart_mins, batch_id, batch_win in batch_meta_list:
                    df_batch = df_shift[df_shift["BATCH"] == batch_id].reset_index(drop=True)
                    n_batch_ord = len(df_batch)

                    status_box.info(
                        f"🔄 Đang xử lý **{shift_name}** ➔ **{batch_id}** (Nhập kho: `{batch_win}` | Xuất bến từ: `{_fmt_minutes(batch_depart_mins)}`) — {n_batch_ord} đơn..."
                    )

                    batch_nodes_df = pd.concat([
                        df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"}),
                        df_batch[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})
                    ], ignore_index=True)

                    if len(batch_nodes_df) <= MAX_NODES_LIMIT:
                        coords_tup = tuple(zip(batch_nodes_df["LAT"].round(6), batch_nodes_df["LNG"].round(6)))
                        batch_raw_mat = fetch_osrm_matrix_cached(coords_tup)
                        ord_sub_mat = batch_raw_mat[num_wh:, num_wh:]
                    else:
                        batch_raw_mat = None
                        ord_sub_mat = None

                    if cluster_mode == "Cố định số cụm mỗi mẻ":
                        k_clusters = min(int(fixed_k), n_batch_ord)
                    else:
                        min_k_safe = math.ceil(n_batch_ord / max(1, MAX_NODES_LIMIT - num_wh))
                        k_batch = max(1, round(k_shift * n_batch_ord / len(df_shift)))
                        k_clusters = max(min_k_safe, min(n_batch_ord, k_batch))

                    eff_method = method_short
                    mix_mat = None
                    if eff_method == "K-Medoids":
                        mix_mat = _bearing_distance(
                            df_batch, ord_sub_mat, float(df_wh["LAT"].iloc[0]), float(df_wh["LNG"].iloc[0]), angle_weight
                        )
                    labels = _cluster_orders(df_batch, k_clusters, method=eff_method, ord_dist_mat=mix_mat)
                    df_batch["CLUSTER_ID"] = labels

                    batch_routes_cnt, batch_raw_km, batch_adj_km, batch_cost, batch_rev, batch_cod = 0, 0.0, 0.0, 0.0, 0.0, 0.0
                    batch_assigned_orders = 0

                    urgent_per_cluster = df_batch.groupby("CLUSTER_ID")["HOA_TOC"].sum()
                    for c_idx in urgent_per_cluster.sort_values(ascending=False).index:
                        ord_mask = np.where(df_batch["CLUSTER_ID"].to_numpy() == c_idx)[0]
                        df_cluster = df_batch.iloc[ord_mask].reset_index(drop=True)
                        cluster_name = f"Cụm {c_idx + 1} ({eff_method})"

                        if batch_raw_mat is not None:
                            keep_node_idx = list(range(num_wh)) + [num_wh + int(i) for i in ord_mask]
                            c_raw_mat = batch_raw_mat[np.ix_(keep_node_idx, keep_node_idx)]
                            c_nodes_df = batch_nodes_df.iloc[keep_node_idx].reset_index(drop=True)
                        else:
                            c_nodes_df = pd.concat([
                                df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"}),
                                df_cluster[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})
                            ], ignore_index=True)
                            c_coords = tuple(zip(c_nodes_df["LAT"].round(6), c_nodes_df["LNG"].round(6)))
                            c_raw_mat = fetch_osrm_matrix_cached(c_coords)

                        k_factors = [_match_node_traffic_factor(loc, ward_factors) for loc in c_nodes_df["LOCATION"]]
                        k_arr = np.asarray(k_factors, dtype=np.float64)
                        c_adj_mat = np.round(c_raw_mat * ((k_arr[:, None] + k_arr[None, :]) / 2.0), 3)
                        np.fill_diagonal(c_adj_mat, 0.0)

                        df_c_clean = df_cluster.assign(
                            TOTAL_WEIGHT_KG=to_float_series(df_cluster["TOTAL_WEIGHT_KG"]),
                            TOTAL_VOLUME_M3=to_float_series(df_cluster["TOTAL_VOLUME_M3"]),
                            SHIPPING_FEE=to_float_series(df_cluster["SHIPPING_FEE"]),
                            COD_AMOUNT=to_float_series(df_cluster["COD_AMOUNT"]),
                            LAT=pd.to_numeric(df_cluster["LAT"], errors="coerce"),
                            LNG=pd.to_numeric(df_cluster["LNG"], errors="coerce"),
                        )[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "LAT", "LNG", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT", "HOA_TOC"]]
                        c_ord_tup = tuple(df_c_clean.to_dict("records"))

                        c_routes, c_stops = [], []
                        pending = list(range(len(c_ord_tup)))
                        pass_no = 0
                        while pending:
                            pass_no += 1
                            nodes = list(range(num_wh)) + [num_wh + i for i in pending]
                            sorted_veh_tup = tuple(sorted(
                                veh_tup,
                                key=lambda v: (
                                    0 if _get_fc_charge_key(v["ID_VEHICLE"], shift_name, batch_id, cluster_name, fixed_cost_mode) in veh_fc_charged_set else 1,
                                    veh_free_min_map.get(v["ID_VEHICLE"], 0.0)
                                )
                            ))

                            ctx_meta = {
                                "SHIFT": shift_name,
                                "BATCH": batch_id,
                                "BATCH_WINDOW": batch_win,
                                "CLUSTER": cluster_name,
                                "FC_MODE": fixed_cost_mode,
                                "DEPART_MIN": batch_depart_mins,
                                "SHIFT_END_MIN": shift_end_min,
                                "SPEED_KMH": avg_speed,
                                "SERVICE_MINS": service_mins,
                                "PASS": pass_no,
                                "URGENT_COST_MIN": urgent_cost,
                            }
                            res_c = _solve_vrp(
                                wh_tup, tuple(c_ord_tup[i] for i in pending), sorted_veh_tup,
                                c_raw_mat[np.ix_(nodes, nodes)], c_adj_mat[np.ix_(nodes, nodes)],
                                int(time_limit), ctx_meta, veh_free_min_map, veh_fc_charged_set
                            )

                            if not res_c.get("routes"):
                                break
                            c_routes.extend(res_c["routes"])
                            c_stops.extend(res_c["stops"])
                            left = set(res_c["unassigned"])
                            pending = [i for i in pending if c_ord_tup[i]["ORDER_ID"] in left]

                        c_unassigned = [c_ord_tup[i]["ORDER_ID"] for i in pending]
                        all_routes.extend(c_routes)
                        all_stops.extend(c_stops)
                        all_unassigned.extend(c_unassigned)

                        c_raw_sum = sum(r["Quãng Đường OSRM (km)"] for r in c_routes)
                        c_adj_sum = sum(r["Quãng Đường Quy Đổi K_ij (km)"] for r in c_routes)
                        c_cost_sum = sum(r["Chi Phí Vận Hành (VNĐ)"] for r in c_routes)
                        c_rev_sum = sum(r["Doanh Thu Phí Ship (VNĐ)"] for r in c_routes)
                        c_cod_sum = sum(r["Tổng Tiền COD (VNĐ)"] for r in c_routes)
                        c_assigned = len(df_cluster) - len(c_unassigned)

                        cluster_records.append({
                            "Ca Giao": shift_name,
                            "Mẻ Nhập Kho": batch_id,
                            "Khung Nhập Kho": batch_win,
                            "Cụm Địa Lý": cluster_name,
                            "Số Đơn Cụm": len(df_cluster),
                            "Đơn Đã Xếp": c_assigned,
                            "Số Tuyến Xe": len(c_routes),
                            "Tổng Tải (kg)": round(df_c_clean["TOTAL_WEIGHT_KG"].sum(), 1),
                            "Quãng Đường OSRM (km)": round(c_raw_sum, 2),
                            "Doanh Thu Ship (VNĐ)": round(c_rev_sum, 0),
                            "Chi Phí Xe (VNĐ)": round(c_cost_sum, 0),
                            "Lợi Nhuận (VNĐ)": round(c_rev_sum - c_cost_sum, 0),
                        })

                        batch_routes_cnt += len(c_routes)
                        batch_raw_km += c_raw_sum
                        batch_adj_km += c_adj_sum
                        batch_cost += c_cost_sum
                        batch_rev += c_rev_sum
                        batch_cod += c_cod_sum
                        batch_assigned_orders += c_assigned

                    batch_records.append({
                        "Ca Giao": shift_name,
                        "Mẻ Nhập Kho": batch_id,
                        "Khung Nhập Kho": batch_win,
                        "Mốc Xuất Bến": _fmt_minutes(batch_depart_mins),
                        "Số Cụm Chia": len(df_batch["CLUSTER_ID"].unique()),
                        "Tổng Đơn Mẻ": n_batch_ord,
                        "Đơn Đã Xếp": batch_assigned_orders,
                        "Tổng Tuyến Xe": batch_routes_cnt,
                        "Tổng Tải Mẻ (kg)": round(df_batch["TOTAL_WEIGHT_KG"].sum(), 1),
                        "Quãng Đường OSRM (km)": round(batch_raw_km, 2),
                        "Doanh Thu Ship (VNĐ)": round(batch_rev, 0),
                        "Chi Phí Xe (VNĐ)": round(batch_cost, 0),
                        "Lợi Nhuận Mẻ (VNĐ)": round(batch_rev - batch_cost, 0),
                        "Tiền COD (VNĐ)": round(batch_cod, 0),
                    })

                    shift_routes_cnt += batch_routes_cnt
                    shift_raw_km += batch_raw_km
                    shift_adj_km += batch_adj_km
                    shift_cost += batch_cost
                    shift_rev += batch_rev
                    shift_cod += batch_cod
                    shift_assigned_orders += batch_assigned_orders

                    done_batches += 1
                    progress_bar.progress(done_batches / max(1, total_batches))

                shift_records.append({
                    "Ca Giao": shift_name,
                    "Số Mẻ Đã Chạy": len(batch_meta_list),
                    "Tổng Đơn Ca": len(df_shift),
                    "Đơn Đã Xếp": shift_assigned_orders,
                    "Tổng Tuyến Xe": shift_routes_cnt,
                    "Tổng Tải Ca (kg)": round(df_shift["TOTAL_WEIGHT_KG"].sum(), 1),
                    "Quãng Đường OSRM (km)": round(shift_raw_km, 2),
                    "Doanh Thu Ship (VNĐ)": round(shift_rev, 0),
                    "Chi Phí Xe (VNĐ)": round(shift_cost, 0),
                    "Lợi Nhuận Ca (VNĐ)": round(shift_rev - shift_cost, 0),
                    "Tiền COD (VNĐ)": round(shift_cod, 0),
                })

            status_box.empty()
            progress_bar.empty()
            gc.collect()

            st.session_state["m3_view"] = {
                "res": {
                    "ok": len(all_routes) > 0,
                    "routes": all_routes,
                    "stops": all_stops,
                    "unassigned": all_unassigned
                },
                "shift_summary": shift_records,
                "batch_summary": batch_records,
                "cluster_summary": cluster_records,
                "oversized_orders": df_oversized.to_dict("records"),
                "total_veh": len(df_veh)
            }
            free_memory()

        except requests.exceptions.RequestException as net_err:
            status_box.empty()
            st.error(f"🌐 Lỗi kết nối tới máy chủ OSRM (vui lòng thử lại sau vài giây): {net_err}")
            return
        except Exception as e:
            status_box.empty()
            st.error(f"❌ Lỗi xử lý định tuyến phân cấp: {e}")
            return

    if "m3_view" in st.session_state and "shift_summary" in st.session_state["m3_view"]:
        view = st.session_state["m3_view"]
        res = view["res"]
        shift_df = pd.DataFrame(view["shift_summary"])
        batch_df = pd.DataFrame(view["batch_summary"])
        cluster_df = pd.DataFrame(view["cluster_summary"])

        if not res["ok"] or not res["routes"]:
            st.warning("⚠️ OR-Tools không tìm được phương án phù hợp. Hãy kiểm tra tải trọng xe hoặc tăng thời gian giải!")
            return

        routes_df = pd.DataFrame(res["routes"])
        stops_df = pd.DataFrame(res["stops"])

        tot_rev = routes_df["Doanh Thu Phí Ship (VNĐ)"].sum()
        tot_fc = routes_df["Chi Phí Cố Định (VNĐ)"].sum()
        tot_vc = routes_df["Chi Phí Biến Đổi (VNĐ)"].sum()
        tot_cost = routes_df["Chi Phí Vận Hành (VNĐ)"].sum()
        tot_profit = tot_rev - tot_cost
        tot_cod = routes_df["Tổng Tiền COD (VNĐ)"].sum()
        active_veh_cnt = routes_df["Mã Xe"].nunique()

        st.divider()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Số Xe / Lượt Chạy", f"{active_veh_cnt} xe / {len(routes_df)} lượt")
        k2.metric("Quãng Đường OSRM", f"{routes_df['Quãng Đường OSRM (km)'].sum():,.1f} km")
        k3.metric("Doanh Thu Phí Ship", f"{tot_rev:,.0f} đ")
        k4.metric("Tổng Chi Phí Vận Hành", f"{tot_cost:,.0f} đ", delta=f"FC: {tot_fc:,.0f}đ | VC: {tot_vc:,.0f}đ", delta_color="off")
        k5.metric("Lợi Nhuận Gộp", f"{tot_profit:,.0f} đ", delta=f"COD: {tot_cod:,.0f} đ")

        if res["unassigned"]:
            st.warning(f"⚠️ Có **{len(res['unassigned'])} đơn** chưa xếp được do không đủ tải, quãng đường hoặc thời gian trong ca: `{', '.join(res['unassigned'])}`")

        st.markdown("### 🌅 1. Tổng Hợp Theo CA GIAO CẢ NGÀY (Ca Sáng ➔ Ca Chiều)")
        st.dataframe(shift_df, use_container_width=True, hide_index=True)

        st.markdown("### 🗂️ 2. Tổng Hợp Theo MẺ NHẬP KHO & MỐC XUẤT BẾN")
        st.dataframe(batch_df, use_container_width=True, hide_index=True)

        st.markdown("### 🧭 3. Chi Tiết Phân Cụm Địa Lý Trong Từng Mẻ")
        st.dataframe(cluster_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### 🕒 4. Dòng Thời Gian Điều Phối, Bản Đồ Lộ Trình & Tài Chính Tuyến")
        f1, f2 = st.columns(2)
        sel_shift = f1.selectbox("Lọc theo Ca:", ["Tất cả các ca", *shift_df["Ca Giao"].tolist()], key="m3_res_shift")
        avail_batches = batch_df["Mẻ Nhập Kho"].unique().tolist() if sel_shift == "Tất cả các ca" else batch_df[batch_df["Ca Giao"] == sel_shift]["Mẻ Nhập Kho"].unique().tolist()
        sel_batch = f2.selectbox("Lọc theo Mẻ:", ["Tất cả các mẻ", *avail_batches], key="m3_res_batch")

        disp_routes = routes_df.copy()
        disp_stops = stops_df.copy()
        if sel_shift != "Tất cả các ca":
            disp_routes = disp_routes[disp_routes["Ca Giao"] == sel_shift]
            disp_stops = disp_stops[disp_stops["Ca Giao"] == sel_shift]
        if sel_batch != "Tất cả các mẻ":
            disp_routes = disp_routes[disp_routes["Mẻ Nhập Kho"] == sel_batch]
            disp_stops = disp_stops[disp_stops["Mẻ Nhập Kho"] == sel_batch]

        render_dispatch_timeline(
            disp_routes.to_dict("records"),
            disp_stops.to_dict("records"),
            key_suffix=f"{sel_shift}_{sel_batch}"
        )

        render_routing_map(
            disp_routes.to_dict("records"),
            disp_stops.to_dict("records"),
            key_suffix=f"map_{sel_shift}_{sel_batch}"
        )

        st.markdown("#### 🚚 Bảng Điều Phối Tuyến Xe")
        st.dataframe(
            disp_routes.drop(columns=["Kho LAT", "Kho LNG"], errors="ignore"),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("📋 Xem Chi Tiết Thứ Tự & Giờ Dự Kiến Từng Điểm Giao Hàng", expanded=True):
            st.dataframe(
                disp_stops.drop(columns=["Kho LAT", "Kho LNG", "LAT", "LNG", "Kho Tên"], errors="ignore"),
                use_container_width=True,
                hide_index=True
            )

        st.download_button(
            label="⬇️ Tải Kế Hoạch Định Tuyến Đa Tầng (ROUTING_PLAN_HIERARCHICAL.xlsx)",
            data=_build_hierarchical_excel(
                view["shift_summary"],
                view["batch_summary"],
                view["cluster_summary"],
                res["routes"],
                res["stops"],
                view.get("oversized_orders", [])
            ),
            file_name="ROUTING_PLAN_HIERARCHICAL.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
