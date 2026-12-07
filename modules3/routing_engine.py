# -*- coding: utf-8 -*-
import datetime as dt
import io
import math
import numpy as np
import pandas as pd
import requests
import streamlit as st
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
from modules.utils_master import parse_num, free_memory, to_float_series
from modules3.routing_timeline import render_dispatch_timeline, render_routing_map

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
MAX_NODES_LIMIT = 150
OVERSIZED_WEIGHT_LIMIT_KG = 50.0
FILL_PENALTY_DEFAULT = 500  # đ / kg sức chứa xe, tính cho MỖI tuyến được kích hoạt (ép gom tải, dồn đầy xe)

GEO_COLS = ["Kho LAT", "Kho LNG", "LAT", "LNG", "Kho Tên"]
ORD_NUM_COLS = ["TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT"]
ORD_SOLVE_COLS = ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "LAT", "LNG", *ORD_NUM_COLS, "HOA_TOC"]


# ============================================================================
# 🛡️ 1. TIỆN ÍCH: LÀM SẠCH ĐẦU VÀO, CA / MẺ, ĐỊNH DẠNG
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str, keep_cols: list) -> pd.DataFrame:
    clean = df.reindex(columns=keep_cols)
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[clean["LAT"].between(8.0, 24.5) & clean["LNG"].between(102.0, 110.0)]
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
    s = str(shift_name or "").lower()
    return 2 if ("chiều" in s or "pm" in s) else 1


def _shift_window(shift_name: str) -> tuple:
    """(phút bắt đầu ca, phút kết thúc ca)."""
    win = st.session_state.get("shift_windows", {}).get(shift_name)
    if win:
        return int(win[0]), int(win[1])
    return (780, 1080) if _get_shift_order(shift_name) == 2 else (360, 660)


def _get_batch_ready_depart_minutes(batch_id: str, batch_window: str = "", shift_name: str = "") -> int:
    """Giờ xuất bến sớm nhất của mẻ = max(giờ bắt đầu ca, giờ đơn cuối nhập kho + đệm xử lý)."""
    start = _shift_window(shift_name)[0]
    buffer_m = int(st.session_state.get("batch_buffer_mins", 15))

    ready_map = st.session_state.get("batch_ready_mins_map", {})
    if batch_id in ready_map:
        return max(start, int(ready_map[batch_id]))

    sched = st.session_state.get("solving_batch_schedule_df")
    if sched is not None and not sched.empty and "BATCH_ID" in sched.columns:
        matched = sched[sched["BATCH_ID"] == batch_id]
        if not matched.empty and pd.notna(matched.iloc[0]["END_TIME"]):
            t = matched.iloc[0]["END_TIME"]
            if isinstance(t, dt.time):
                return max(start, t.hour * 60 + t.minute + buffer_m)

    if "➔" in str(batch_window):
        try:
            hh, mm = str(batch_window).split("➔")[1].strip().split(":")[:2]
            return max(start, int(hh) * 60 + int(mm) + buffer_m)
        except Exception:
            pass
    return start + buffer_m


def _fmt_minutes(total_mins: float) -> str:
    m = int(round(total_mins))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole > 0 else 0.0


def _get_fc_charge_key(veh_id: str, shift_lbl: str, fc_mode: str) -> str:
    if "Ngày" in fc_mode:
        return f"{veh_id}__DAY"
    if "Ca" in fc_mode:
        return f"{veh_id}__{shift_lbl}"
    return ""


# ============================================================================
# 🧭 2. PHÂN CỤM K-MEANS & K-MEDOIDS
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


def _kpp_pick(min_d: np.ndarray, n: int, rng) -> int:
    """Chọn hạt giống k-means++ theo xác suất tỉ lệ khoảng cách tới tâm gần nhất."""
    s = min_d.sum()
    return int(rng.choice(n, p=min_d / s if s > 0 else np.full(n, 1.0 / n)))


def _cluster_orders(df_sub, n_clusters, method="K-Medoids", ord_dist_mat=None, seed=42) -> np.ndarray:
    n = len(df_sub)
    k = max(1, min(int(n_clusters), n))
    if k == 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)

    rng = np.random.default_rng(seed)
    xy = df_sub[["LAT", "LNG"]].to_numpy(dtype=np.float64)

    if method == "K-Means":
        cent = np.empty((k, 2), dtype=np.float64)
        cent[0] = xy[rng.integers(0, n)]
        for c in range(1, k):
            d2 = np.sum((xy[:, None, :] - cent[None, :c, :]) ** 2, axis=2).min(axis=1)
            cent[c] = xy[_kpp_pick(d2, n, rng)]
        labels = np.zeros(n, dtype=np.int32)
        for _ in range(40):
            new_labels = np.argmin(np.sum((xy[:, None, :] - cent[None, :, :]) ** 2, axis=2), axis=1).astype(np.int32)
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            for c in range(k):
                m = labels == c
                cent[c] = xy[m].mean(axis=0) if m.any() else xy[rng.integers(0, n)]
        return labels

    if ord_dist_mat is not None and ord_dist_mat.shape == (n, n):
        D = ord_dist_mat
    else:
        D = np.sqrt(np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2))

    medoids = [int(rng.integers(0, n))]
    for _ in range(1, k):
        medoids.append(_kpp_pick(D[:, medoids].min(axis=1), n, rng))
    medoids = np.array(medoids, dtype=np.int32)

    labels = np.argmin(D[:, medoids], axis=1).astype(np.int32)
    for _ in range(30):
        new_medoids = medoids.copy()
        for c in range(k):
            nodes = np.where(labels == c)[0]
            if len(nodes):
                new_medoids[c] = nodes[int(np.argmin(D[np.ix_(nodes, nodes)].sum(axis=1)))]
        new_labels = np.argmin(D[:, new_medoids], axis=1).astype(np.int32)
        if np.array_equal(medoids, new_medoids) and np.array_equal(labels, new_labels):
            break
        medoids, labels = new_medoids, new_labels
    return labels


def _batch_cluster_count(cfg: dict, n_batch: int, n_shift: int, k_shift: int, num_wh: int, load_ratio: float) -> int:
    """Số cụm của 1 mẻ. Ở chế độ tự động, mỗi cụm được gom ≈ 1 xe đầy tải (không chẻ nhỏ hơn mức cần)."""
    if cfg["cluster_mode"] == "Cố định số cụm mỗi mẻ":
        return min(int(cfg["fixed_k"]), n_batch)
    min_k_safe = math.ceil(n_batch / max(1, MAX_NODES_LIMIT - num_wh))
    k_share = max(1, round(k_shift * n_batch / n_shift))
    k_fill = max(1, math.floor(load_ratio + 0.5))
    return max(min_k_safe, min(n_batch, k_share, k_fill))


# ============================================================================
# ⚡ 3. OSRM & OR-TOOLS SOLVER
# ============================================================================
@st.cache_data(ttl=1800, max_entries=5, show_spinner=False)
def fetch_osrm_matrix_cached(coords_tuple: tuple, chunk_size: int = 45) -> np.ndarray:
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
                    timeout=20,
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("code") != "Ok" or "distances" not in data:
                    raise RuntimeError(f"OSRM lỗi: {data.get('message', 'Không xác định')}")
                block = np.array(data["distances"], dtype=np.float64) / 1000.0
                dist_km[s0:s1, d0:d1] = np.where(np.isfinite(block) & (block >= 0), np.round(block, 3), 9999.0)

    np.fill_diagonal(dist_km, 0.0)
    return dist_km


def _solve_vrp(wh_records, ord_records, veh_records, raw_dist_km, adj_dist_km, time_limit_sec,
               ctx: dict, veh_free_min_map: dict, veh_fc_charged_set: set) -> dict:
    num_wh, num_ord, num_veh = len(wh_records), len(ord_records), len(veh_records)
    total_nodes = num_wh + num_ord
    raw_dist_km = np.asarray(raw_dist_km, dtype=np.float64)
    adj_dist_km = np.asarray(adj_dist_km, dtype=np.float64)

    shift_lbl, batch_lbl = ctx.get("SHIFT", ""), ctx.get("BATCH", "")
    window_lbl, cluster_lbl = ctx.get("BATCH_WINDOW", ""), ctx.get("CLUSTER", "")
    fc_mode = ctx.get("FC_MODE", "Ngày")
    depart_min = float(ctx.get("DEPART_MIN", 375.0))
    shift_end_min = float(ctx.get("SHIFT_END_MIN", 1080.0))
    speed = max(10.0, float(ctx.get("SPEED_KMH", 35.0)))
    service = max(2.0, float(ctx.get("SERVICE_MINS", 15.0)))
    fill_pen = max(0.0, float(ctx.get("FILL_PENALTY", 0.0)))

    starts = [v % num_wh for v in range(num_veh)]
    manager = pywrapcp.RoutingIndexManager(total_nodes, num_veh, starts, starts)
    routing = pywrapcp.RoutingModel(manager)

    def transit(mat):
        m = np.asarray(mat).astype(np.int64).tolist()
        return routing.RegisterTransitCallback(
            lambda f, t: m[manager.IndexToNode(f)][manager.IndexToNode(t)]
        )

    def capacity_dim(name, demands, caps):
        cb = routing.RegisterUnaryTransitCallback(lambda i: demands[manager.IndexToNode(i)])
        routing.AddDimensionWithVehicleCapacity(cb, 0, caps, True, name)

    # --- Chi phí: biến đổi theo km quy đổi + cố định + phạt kích hoạt tuyến theo sức chứa (ép lấp đầy) ---
    cost_cb, eff_fc = {}, []
    for v_idx, veh in enumerate(veh_records):
        vc = max(1.0, float(veh["VARIABLE_COST"]))
        key = _get_fc_charge_key(veh["ID_VEHICLE"], shift_lbl, fc_mode)
        fc = 0.0 if key in veh_fc_charged_set else max(0.0, float(veh["FIXED_COST"]))
        eff_fc.append(fc)
        if vc not in cost_cb:
            cost_cb[vc] = transit(np.rint(adj_dist_km * vc))
        routing.SetArcCostEvaluatorOfVehicle(cost_cb[vc], v_idx)
        # Tổng tải cố định nên Σ(sức chứa xe được dùng) càng nhỏ ⇔ tỉ lệ lấp đầy càng cao.
        routing.SetFixedCostOfVehicle(int(round(fc + fill_pen * float(veh["MAX_WEIGHT_KG"]))), v_idx)

    # --- Ràng buộc tải trọng, thể tích, quãng đường, thời gian ca ---
    capacity_dim("WeightCap",
                 [0] * num_wh + [max(0, int(round(float(o["TOTAL_WEIGHT_KG"]) * 1000))) for o in ord_records],
                 [max(1, int(round(float(v["MAX_WEIGHT_KG"]) * 1000))) for v in veh_records])
    capacity_dim("VolCap",
                 [0] * num_wh + [max(0, int(round(float(o["TOTAL_VOLUME_M3"]) * 10000))) for o in ord_records],
                 [max(1, int(round(float(v["MAX_VOLUME_M3"]) * 10000))) for v in veh_records])

    routing.AddDimensionWithVehicleCapacity(
        transit(np.rint(raw_dist_km * 1000)), 0,
        [max(1000, int(round((float(v["MAX_DISTANCE"]) or 150.0) * 1000))) for v in veh_records],
        True, "DistLimit")

    # Mỗi xe phải giao xong và VỀ KHO trước giờ hết ca
    sec_mat = np.ceil(adj_dist_km / speed * 3600.0)
    sec_mat[num_wh:, :] += math.ceil(service * 60)
    avail_sec = [
        max(0, int((shift_end_min - max(depart_min, float(veh_free_min_map.get(v["ID_VEHICLE"], 0.0)))) * 60))
        for v in veh_records
    ]
    routing.AddDimensionWithVehicleCapacity(transit(sec_mat), 0, avail_sec, True, "ShiftTime")
    time_dim = routing.GetDimensionOrDie("ShiftTime")

    # --- Đơn có thể bỏ (phạt rất nặng); hỏa tốc phạt nặng hơn + phạt trễ ---
    late_cost_per_sec = max(1, int(round(float(ctx.get("URGENT_COST_MIN", 1000)) / 60.0)))
    for i, o in enumerate(ord_records):
        index = manager.NodeToIndex(num_wh + i)
        urgent = bool(o.get("HOA_TOC", False))
        routing.AddDisjunction([index], 100_000_000_000 if urgent else 10_000_000_000)
        if urgent:
            time_dim.SetCumulVarSoftUpperBound(index, 0, late_cost_per_sec)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(int(time_limit_sec))

    solution = routing.SolveWithParameters(params)
    if not solution:
        return {"ok": False, "routes": [], "stops": [], "unassigned": [o["ORDER_ID"] for o in ord_records]}

    # --- Trích xuất lời giải ---
    routes, stops, assigned = [], [], set()
    for v_idx in range(num_veh):
        index = routing.Start(v_idx)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue

        veh, wh = veh_records[v_idx], wh_records[starts[v_idx]]
        vid = veh["ID_VEHICLE"]
        head = {
            "Mã Chuyến": f"{vid}|{shift_lbl}|{batch_lbl}|{cluster_lbl}|{ctx.get('PASS', 1)}",
            "Ca Giao": shift_lbl, "Mẻ Nhập Kho": batch_lbl, "Khung Nhập Kho": window_lbl,
            "Cụm Địa Lý": cluster_lbl, "Mã Xe": vid, "Loại Xe": veh["TRUCK"],
        }
        wh_geo = {"Kho LAT": float(wh["LAT"]), "Kho LNG": float(wh["LNG"])}
        nodes, raw_km, adj_km, load_w, load_v, rev, cod, step = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0

        t = max(depart_min, float(veh_free_min_map.get(vid, depart_min)))
        depart_str = _fmt_minutes(t)

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            nxt = solution.Value(routing.NextVar(index))
            nxt_node = manager.IndexToNode(nxt)
            raw_km += float(raw_dist_km[node, nxt_node])
            seg_adj = float(adj_dist_km[node, nxt_node])
            adj_km += seg_adj

            if node < num_wh:
                nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
            else:
                o_idx = node - num_wh
                o = ord_records[o_idx]
                assigned.add(o_idx)
                w, vol = float(o["TOTAL_WEIGHT_KG"]), float(o["TOTAL_VOLUME_M3"])
                fee, cod_amt = float(o.get("SHIPPING_FEE", 0.0)), float(o.get("COD_AMOUNT", 0.0))
                load_w, load_v, rev, cod, step = load_w + w, load_v + vol, rev + fee, cod + cod_amt, step + 1
                nodes.append(f"📦 {o['ORDER_ID']}")
                stops.append({
                    **head,
                    "Kho Xuất Phát": wh["ID_WAREHOUSE"], "Kho Tên": wh["NAME"], **wh_geo,
                    "Thứ Tự": step, "Mã Đơn": o["ORDER_ID"], "Hỏa Tốc": "⚡" if o.get("HOA_TOC") else "",
                    "Khách Hàng": o["CUSTOMER_NAME"], "Địa Chỉ": o["LOCATION"],
                    "LAT": float(o["LAT"]), "LNG": float(o["LNG"]),
                    "Giờ Đến": _fmt_minutes(t), "Giờ Rời": _fmt_minutes(t + service),
                    "Tải Trọng (kg)": round(w, 2), "Thể Tích (m³)": round(vol, 3),
                    "Phí Ship (VNĐ)": round(fee, 0), "Tiền COD (VNĐ)": round(cod_amt, 0),
                })
                t += service

            t += seg_adj / speed * 60.0
            index = nxt

        veh_free_min_map[vid] = t + 10.0
        fc = eff_fc[v_idx]
        fc_key = _get_fc_charge_key(vid, shift_lbl, fc_mode)
        if fc > 0 and fc_key:
            veh_fc_charged_set.add(fc_key)

        var_cost = adj_km * float(veh["VARIABLE_COST"])
        cap_w, cap_v = float(veh["MAX_WEIGHT_KG"]), float(veh["MAX_VOLUME_M3"])
        nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
        routes.append({
            **head,
            "Kho Xuất Phát": wh["NAME"], **wh_geo,
            "Giờ Xuất Phát": depart_str, "Giờ Về Kho": _fmt_minutes(t),
            "Số Điểm": step, "Lộ Trình": " ➔ ".join(nodes),
            "Quãng Đường OSRM (km)": round(raw_km, 2),
            "Quãng Đường Quy Đổi K_ij (km)": round(adj_km, 2),
            "Tổng Tải (kg)": round(load_w, 1),
            "Tải Trọng Xe (kg)": f"{load_w:,.1f} / {cap_w:,.0f}",
            "Sức Chứa Xe (kg)": cap_w,
            "Lấp Đầy Tải (%)": _pct(load_w, cap_w),
            "Tổng Thể Tích (m³)": round(load_v, 3),
            "Thể Tích Xe (m³)": f"{load_v:,.2f} / {cap_v:,.1f}",
            "Lấp Đầy Thể Tích (%)": _pct(load_v, cap_v),
            "Doanh Thu Phí Ship (VNĐ)": round(rev, 0),
            "Chi Phí Cố Định (VNĐ)": round(fc, 0),
            "Chi Phí Biến Đổi (VNĐ)": round(var_cost, 0),
            "Chi Phí Vận Hành (VNĐ)": round(fc + var_cost, 0),
            "Lợi Nhuận Tuyến (VNĐ)": round(rev - fc - var_cost, 0),
            "Tổng Tiền COD (VNĐ)": round(cod, 0),
        })

    unassigned = [ord_records[i]["ORDER_ID"] for i in range(num_ord) if i not in assigned]
    return {"ok": True, "routes": routes, "stops": stops, "unassigned": unassigned}


def _solve_cluster(c_ord, c_raw, c_adj, wh_tup, veh_tup, ctx, time_limit, veh_free_min_map, veh_fc_charged_set):
    """Giải 1 cụm nhiều lượt: đơn chưa xếp được quay lại giải tiếp với xe còn rảnh."""
    num_wh = len(wh_tup)
    pending, routes, stops, pass_no = list(range(len(c_ord))), [], [], 0
    while pending:
        pass_no += 1
        nodes = list(range(num_wh)) + [num_wh + i for i in pending]
        ordered_veh = tuple(sorted(veh_tup, key=lambda v: (
            0 if _get_fc_charge_key(v["ID_VEHICLE"], ctx["SHIFT"], ctx["FC_MODE"]) in veh_fc_charged_set else 1,
            veh_free_min_map.get(v["ID_VEHICLE"], 0.0),
        )))
        res = _solve_vrp(
            wh_tup, tuple(c_ord[i] for i in pending), ordered_veh,
            c_raw[np.ix_(nodes, nodes)], c_adj[np.ix_(nodes, nodes)],
            time_limit, {**ctx, "PASS": pass_no}, veh_free_min_map, veh_fc_charged_set,
        )
        if not res.get("routes"):
            break
        routes += res["routes"]
        stops += res["stops"]
        left = set(res["unassigned"])
        pending = [i for i in pending if c_ord[i]["ORDER_ID"] in left]
    return routes, stops, [c_ord[i]["ORDER_ID"] for i in pending]


def _fin_cols(routes: list, profit_label: str) -> dict:
    """Các cột tài chính + tỉ lệ lấp đầy dùng chung cho bảng Cụm / Mẻ / Ca."""
    def s(k):
        return sum(r[k] for r in routes)
    rev, cost = s("Doanh Thu Phí Ship (VNĐ)"), s("Chi Phí Vận Hành (VNĐ)")
    return {
        "Lấp Đầy Tải TB (%)": _pct(s("Tổng Tải (kg)"), s("Sức Chứa Xe (kg)")),
        "Quãng Đường OSRM (km)": round(s("Quãng Đường OSRM (km)"), 2),
        "Doanh Thu Ship (VNĐ)": round(rev, 0),
        "Chi Phí Xe (VNĐ)": round(cost, 0),
        profit_label: round(rev - cost, 0),
        "Tiền COD (VNĐ)": round(s("Tổng Tiền COD (VNĐ)"), 0),
    }


@st.cache_data(max_entries=2, ttl=600, show_spinner=False)
def _build_hierarchical_excel(shift_summary: list, batch_summary: list, cluster_summary: list,
                              routes: list, stops: list, oversized_orders: list = None) -> bytes:
    sheets = [
        ("1_TONG_HOP_THEO_CA", pd.DataFrame(shift_summary)),
        ("2_TONG_HOP_THEO_ME", pd.DataFrame(batch_summary)),
        ("3_TONG_HOP_THEO_CUM", pd.DataFrame(cluster_summary)),
        ("4_CHI_TIET_TUYEN_XE", pd.DataFrame(routes).drop(columns=GEO_COLS, errors="ignore")),
        ("5_CHI_TIET_DIEM_GIAO", pd.DataFrame(stops).drop(columns=GEO_COLS, errors="ignore")),
    ]
    if oversized_orders:
        sheets.append(("6_POOL_DON_SIEU_TRUONG", pd.DataFrame(oversized_orders).drop(columns=GEO_COLS, errors="ignore")))
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


# ============================================================================
# 🖥️ 4. GIAO DIỆN MODULE 3
# ============================================================================
def _load_inputs():
    """Đọc + làm sạch dữ liệu Tab 1. Trả về None nếu thiếu dữ liệu."""
    missing = [
        lbl for key, lbl in [("fleet_final_df", "Hạm đội xe"), ("wh_final_df", "Danh sách kho"), ("ord_final_df", "Danh sách đơn hàng")]
        if key not in st.session_state or st.session_state[key].empty
    ]
    if missing:
        st.error("⛔ Thiếu dữ liệu đầu vào từ Tab 1: **" + ", ".join(missing) + "**.")
        return None

    df_wh = _sanitize_geo_df(st.session_state["wh_final_df"], "ID_WAREHOUSE", ["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG"])
    df_all = _sanitize_geo_df(
        st.session_state["ord_final_df"], "ORDER_ID",
        ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "SHIFT", "BATCH", "BATCH_WINDOW", *ORD_NUM_COLS, "LAT", "LNG", "HOA_TOC"],
    )
    df_all["HOA_TOC"] = df_all["HOA_TOC"].fillna(False).astype(bool)
    for c in ORD_NUM_COLS:
        df_all[c] = to_float_series(df_all[c])

    # Đơn siêu trường tách sang Pool riêng, không đưa vào phân tuyến
    limit = float(st.session_state.get("oversized_limit_kg", OVERSIZED_WEIGHT_LIMIT_KG))
    big = df_all["TOTAL_WEIGHT_KG"] > limit
    df_big, df_ord = df_all[big].reset_index(drop=True), df_all[~big].reset_index(drop=True)
    st.session_state["oversized_orders_df"] = df_big

    veh_cols = ["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]
    df_veh = st.session_state["fleet_final_df"].reindex(columns=veh_cols)
    for c in ["MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST"]:
        df_veh[c] = to_float_series(df_veh[c])
    df_veh["MAX_DISTANCE"] = df_veh["MAX_DISTANCE"].apply(lambda x: parse_num(x) or 150.0)
    df_veh = df_veh[(df_veh["MAX_WEIGHT_KG"] > 0) & (df_veh["MAX_VOLUME_M3"] > 0)].reset_index(drop=True)

    if df_wh.empty or df_veh.empty:
        st.error("⛔ Dữ liệu Kho hoặc Xe hợp lệ đang trống. Vui lòng kiểm tra lại Tab 1!")
        return None

    if not df_big.empty:
        st.warning(
            f"📦 **Đã tách {len(df_big)} đơn siêu trường (> {limit:g} kg)** sang **Pool riêng** "
            f"(Tổng tải: `{df_big['TOTAL_WEIGHT_KG'].sum():,.1f} kg`) — **không đưa vào phân tuyến** để tránh làm rớt các đơn nhỏ."
        )
        with st.expander(f"📋 Xem danh sách {len(df_big)} đơn siêu trường (> {limit:g} kg) trong Pool riêng", expanded=False):
            st.dataframe(
                df_big[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "SHIFT", "BATCH", *ORD_NUM_COLS]],
                use_container_width=True, hide_index=True,
            )
    if df_ord.empty:
        st.info(f"ℹ️ Toàn bộ đơn hàng hiện tại đều thuộc Pool siêu trường (> {limit:g} kg), không còn đơn chuẩn để phân tuyến.")
        return None

    windows = st.session_state.get("shift_windows", {})
    am_lbl = next((k for k in windows if "sáng" in k.lower()), "Ca Sáng (06:00 - 11:00)")
    pm_lbl = next((k for k in windows if "chiều" in k.lower()), "Ca Chiều (13:00 - 18:00)")
    df_ord["SHIFT"] = df_ord["SHIFT"].fillna(am_lbl).astype(str).apply(
        lambda s: pm_lbl if any(x in s.lower() for x in ("chiều", "pm", "tối", "đêm")) else am_lbl
    )
    df_ord["BATCH"] = df_ord["BATCH"].fillna("Mẻ 1").astype(str).str.strip().replace("", "Mẻ 1")
    df_ord["BATCH_WINDOW"] = df_ord["BATCH_WINDOW"].fillna("06:00 ➔ 07:30").astype(str).str.strip()
    return df_wh, df_ord, df_big, df_veh, limit


def _render_config(pr_cfg: dict) -> dict:
    st.markdown("### ⚙️ Cấu Hình Phân Cụm & Tham Số Định Tuyến")
    c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.5, 1.5])
    method = c1.selectbox("🧭 Thuật toán phân cụm trong mỗi mẻ:",
                          ["K-Medoids + Góc phương vị", "K-Means (Theo tọa độ LAT/LNG)"], key="m3_cluster_method")
    cluster_mode = c2.selectbox("🔢 Cách chia số cụm / mẻ:",
                                ["K tối ưu theo ca", "Cố định số cụm mỗi mẻ"], key="m3_cluster_mode")
    fixed_k = c3.number_input("Số cụm (nếu chọn cố định):", min_value=1, max_value=15, value=2, step=1,
                              disabled=(cluster_mode != "Cố định số cụm mỗi mẻ"), key="m3_fixed_k")
    time_limit = c4.number_input("⏱️ Thời gian giải / cụm (giây):", min_value=1, max_value=30, value=2, step=1, key="m3_tlim")

    d1, d2, d2b, d3, d4 = st.columns(5)
    day = d1.selectbox("📅 Ngày mô phỏng tắc đường:", ["T2", "T3", "T4", "T5", "T6", "T7", "CN"], key="m3_day")
    tf_am = d2.selectbox("🚦 Khung GT cho ca sáng:", ["CA1", "CA2", "CA3", "CA4"], index=0, key="m3_tf_am")
    tf_pm = d2b.selectbox("🚦 Khung GT cho ca chiều:", ["CA1", "CA2", "CA3", "CA4"], index=2, key="m3_tf_pm")
    speed = d3.number_input("🚀 Vận tốc TB (km/h):", min_value=10.0, max_value=80.0,
                            value=float(pr_cfg.get("avg_speed_kmh", 35.0) or 35.0), step=5.0, key="m3_speed")
    service = d4.number_input("⏱️ Bốc/dỡ mỗi điểm (phút):", min_value=2.0, max_value=60.0,
                              value=float(pr_cfg.get("service_time_mins", 10.0) or 10.0), step=1.0, key="m3_srv")

    e1, e2, e3 = st.columns(3)
    angle_w = e1.slider("🥧 Trọng số góc phương vị:", 0.0, 1.0, 0.6, 0.1, key="m3_angle_w")
    urgent_cost = e2.number_input("⚡ Phạt hỏa tốc (đ/phút chờ):", min_value=60, value=1000, step=100, key="m3_urgent_cost")
    fill_w = e3.number_input(
        "📦 Ưu tiên lấp đầy tải xe (đ/kg sức chứa / tuyến):", min_value=0, value=FILL_PENALTY_DEFAULT, step=100,
        key="m3_fill_w",
        help="Mỗi tuyến được kích hoạt bị phạt = giá trị này × tải trọng tối đa của xe. Càng cao, solver càng gom đơn "
             "để dùng ít xe hơn và dồn đầy từng xe (0 = tắt).",
    )

    fc_mode = st.radio(
        "💰 Đơn vị tính Chi phí cố định (Fixed Cost) của mỗi xe:",
        ["Tính 1 lần / Ngày (Chỉ tính ở chuyến đầu tiên trong ngày)",
         "Tính 1 lần / Ca (Mỗi Ca Sáng / Ca Chiều tính 1 lần)",
         "Tính trên mỗi chuyến xuất bến"],
        index=0, horizontal=True, key="m3_fc_mode",
    )
    return {
        "method": "K-Medoids" if "K-Medoids" in method else "K-Means",
        "cluster_mode": cluster_mode, "fixed_k": fixed_k, "time_limit": int(time_limit),
        "day": day, "tf_am": tf_am, "tf_pm": tf_pm, "speed": speed, "service": service,
        "angle_w": angle_w, "urgent_cost": urgent_cost, "fill_w": float(fill_w), "fc_mode": fc_mode,
    }


def _run_routing(df_wh, df_ord, df_veh, df_big, unique_shifts, cfg, pr_cfg):
    progress, status = st.progress(0.0), st.empty()
    try:
        num_wh = len(df_wh)
        wh_tup = tuple(df_wh[["ID_WAREHOUSE", "NAME", "LAT", "LNG"]].to_dict("records"))
        veh_tup = tuple(df_veh.to_dict("records"))
        wh_lat, wh_lng = float(df_wh["LAT"].iloc[0]), float(df_wh["LNG"].iloc[0])
        mean_w, mean_v = df_veh["MAX_WEIGHT_KG"].mean(), df_veh["MAX_VOLUME_M3"].mean()
        traffic_raw = pr_cfg.get("traffic_matrix", [])

        wh_nodes = df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"})

        def nodes_of(df_o):
            return pd.concat([wh_nodes, df_o[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})],
                             ignore_index=True)

        def osrm(df_nodes):
            return fetch_osrm_matrix_cached(tuple(zip(df_nodes["LAT"].round(6), df_nodes["LNG"].round(6))))

        all_routes, all_stops, all_unassigned = [], [], []
        cluster_rows, batch_rows, shift_rows = [], [], []
        veh_free_min_map = {v["ID_VEHICLE"]: 0.0 for v in veh_tup}
        veh_fc_charged_set = set()
        total_batches = int(df_ord.groupby("SHIFT")["BATCH"].nunique().sum())
        done = 0

        for shift_name in unique_shifts:
            df_shift = df_ord[df_ord["SHIFT"] == shift_name]
            shift_start, shift_end = _shift_window(shift_name)
            time_col = f"{cfg['day']}_{cfg['tf_pm'] if _get_shift_order(shift_name) == 2 else cfg['tf_am']}"
            ward_factors = [
                (str(r.get("WARD", "")).strip().lower(), max(1.0, float(r.get(time_col, 1.0)))) for r in traffic_raw
            ]
            for vid in veh_free_min_map:
                veh_free_min_map[vid] = max(veh_free_min_map[vid], float(shift_start))

            batches = sorted(
                ((_get_batch_ready_depart_minutes(b, g["BATCH_WINDOW"].iloc[0], shift_name), b, g["BATCH_WINDOW"].iloc[0])
                 for b, g in df_shift.groupby("BATCH")),
                key=lambda x: (x[0], str(x[1])),
            )
            k_shift, k_cap, k_time = _k_optimal(
                df_shift, df_veh, {b: d for d, b, _ in batches}, wh_lat, wh_lng, cfg["speed"], cfg["service"]
            )
            st.caption(f"🧮 {shift_name}: K_capacity={k_cap}, K_time={k_time}, K_optimal={k_shift}")

            s_routes, s_assigned = [], 0
            for depart, batch_id, batch_win in batches:
                df_batch = df_shift[df_shift["BATCH"] == batch_id].reset_index(drop=True)
                n_b = len(df_batch)
                status.info(
                    f"🔄 Đang xử lý **{shift_name}** ➔ **{batch_id}** (Nhập kho: `{batch_win}` | "
                    f"Xuất bến từ: `{_fmt_minutes(depart)}`) — {n_b} đơn..."
                )

                batch_nodes = nodes_of(df_batch)
                raw_mat = osrm(batch_nodes) if len(batch_nodes) <= MAX_NODES_LIMIT else None
                ord_sub = raw_mat[num_wh:, num_wh:] if raw_mat is not None else None

                load_ratio = max(df_batch["TOTAL_WEIGHT_KG"].sum() / mean_w, df_batch["TOTAL_VOLUME_M3"].sum() / mean_v)
                k = _batch_cluster_count(cfg, n_b, len(df_shift), k_shift, num_wh, load_ratio)
                method = cfg["method"]
                mix = _bearing_distance(df_batch, ord_sub, wh_lat, wh_lng, cfg["angle_w"]) if method == "K-Medoids" else None
                df_batch["CLUSTER_ID"] = _cluster_orders(df_batch, k, method=method, ord_dist_mat=mix)

                ctx = {
                    "SHIFT": shift_name, "BATCH": batch_id, "BATCH_WINDOW": batch_win, "FC_MODE": cfg["fc_mode"],
                    "DEPART_MIN": depart, "SHIFT_END_MIN": shift_end, "SPEED_KMH": cfg["speed"],
                    "SERVICE_MINS": cfg["service"], "URGENT_COST_MIN": cfg["urgent_cost"], "FILL_PENALTY": cfg["fill_w"],
                }

                b_routes, b_left = [], 0
                urgent_per_cluster = df_batch.groupby("CLUSTER_ID")["HOA_TOC"].sum()
                for c_idx in urgent_per_cluster.sort_values(ascending=False).index:
                    pos = np.flatnonzero(df_batch["CLUSTER_ID"].to_numpy() == c_idx)
                    df_cluster = df_batch.iloc[pos].reset_index(drop=True)
                    cluster_name = f"Cụm {c_idx + 1} ({method})"

                    c_nodes = nodes_of(df_cluster)
                    if raw_mat is not None:
                        keep = list(range(num_wh)) + [num_wh + int(i) for i in pos]
                        c_raw = raw_mat[np.ix_(keep, keep)]
                    else:
                        c_raw = osrm(c_nodes)
                    k_arr = np.asarray([_match_node_traffic_factor(loc, ward_factors) for loc in c_nodes["LOCATION"]], dtype=np.float64)
                    c_adj = np.round(c_raw * ((k_arr[:, None] + k_arr[None, :]) / 2.0), 3)
                    np.fill_diagonal(c_adj, 0.0)

                    c_routes, c_stops, c_unassigned = _solve_cluster(
                        df_cluster[ORD_SOLVE_COLS].to_dict("records"), c_raw, c_adj, wh_tup, veh_tup,
                        {**ctx, "CLUSTER": cluster_name}, cfg["time_limit"], veh_free_min_map, veh_fc_charged_set,
                    )
                    all_routes += c_routes
                    all_stops += c_stops
                    all_unassigned += c_unassigned
                    b_routes += c_routes
                    b_left += len(c_unassigned)

                    cluster_rows.append({
                        "Ca Giao": shift_name, "Mẻ Nhập Kho": batch_id, "Khung Nhập Kho": batch_win,
                        "Cụm Địa Lý": cluster_name, "Số Đơn Cụm": len(df_cluster),
                        "Đơn Đã Xếp": len(df_cluster) - len(c_unassigned), "Số Tuyến Xe": len(c_routes),
                        "Tổng Tải (kg)": round(df_cluster["TOTAL_WEIGHT_KG"].sum(), 1),
                        **_fin_cols(c_routes, "Lợi Nhuận (VNĐ)"),
                    })

                batch_rows.append({
                    "Ca Giao": shift_name, "Mẻ Nhập Kho": batch_id, "Khung Nhập Kho": batch_win,
                    "Mốc Xuất Bến": _fmt_minutes(depart), "Số Cụm Chia": df_batch["CLUSTER_ID"].nunique(),
                    "Tổng Đơn Mẻ": n_b, "Đơn Đã Xếp": n_b - b_left, "Tổng Tuyến Xe": len(b_routes),
                    "Tổng Tải Mẻ (kg)": round(df_batch["TOTAL_WEIGHT_KG"].sum(), 1),
                    **_fin_cols(b_routes, "Lợi Nhuận Mẻ (VNĐ)"),
                })
                s_routes += b_routes
                s_assigned += n_b - b_left
                done += 1
                progress.progress(done / max(1, total_batches))

            shift_rows.append({
                "Ca Giao": shift_name, "Số Mẻ Đã Chạy": len(batches), "Tổng Đơn Ca": len(df_shift),
                "Đơn Đã Xếp": s_assigned, "Tổng Tuyến Xe": len(s_routes),
                "Tổng Tải Ca (kg)": round(df_shift["TOTAL_WEIGHT_KG"].sum(), 1),
                **_fin_cols(s_routes, "Lợi Nhuận Ca (VNĐ)"),
            })

        st.session_state["m3_view"] = {
            "res": {"ok": len(all_routes) > 0, "routes": all_routes, "stops": all_stops, "unassigned": all_unassigned},
            "shift_summary": shift_rows, "batch_summary": batch_rows, "cluster_summary": cluster_rows,
            "oversized_orders": df_big.to_dict("records"), "total_veh": len(df_veh),
        }
        free_memory()
    finally:
        status.empty()
        progress.empty()


def _render_results():
    view = st.session_state.get("m3_view")
    if not view or "shift_summary" not in view:
        return
    res = view["res"]
    if not res["ok"] or not res["routes"]:
        st.warning("⚠️ OR-Tools không tìm được phương án phù hợp. Hãy kiểm tra tải trọng xe hoặc tăng thời gian giải!")
        return

    shift_df, batch_df, cluster_df = (pd.DataFrame(view[k]) for k in ("shift_summary", "batch_summary", "cluster_summary"))
    routes_df, stops_df = pd.DataFrame(res["routes"]), pd.DataFrame(res["stops"])

    tot_rev = routes_df["Doanh Thu Phí Ship (VNĐ)"].sum()
    tot_fc = routes_df["Chi Phí Cố Định (VNĐ)"].sum()
    tot_vc = routes_df["Chi Phí Biến Đổi (VNĐ)"].sum()
    tot_cost = routes_df["Chi Phí Vận Hành (VNĐ)"].sum()
    tot_cod = routes_df["Tổng Tiền COD (VNĐ)"].sum()
    fill_avg = _pct(routes_df["Tổng Tải (kg)"].sum(), routes_df["Sức Chứa Xe (kg)"].sum())

    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Số Xe / Lượt Chạy", f"{routes_df['Mã Xe'].nunique()} xe / {len(routes_df)} lượt",
              delta=f"Lấp đầy TB: {fill_avg:.1f}%", delta_color="off")
    k2.metric("Quãng Đường OSRM", f"{routes_df['Quãng Đường OSRM (km)'].sum():,.1f} km")
    k3.metric("Doanh Thu Phí Ship", f"{tot_rev:,.0f} đ")
    k4.metric("Tổng Chi Phí Vận Hành", f"{tot_cost:,.0f} đ", delta=f"FC: {tot_fc:,.0f}đ | VC: {tot_vc:,.0f}đ", delta_color="off")
    k5.metric("Lợi Nhuận Gộp", f"{tot_rev - tot_cost:,.0f} đ", delta=f"COD: {tot_cod:,.0f} đ")

    if res["unassigned"]:
        st.warning(f"⚠️ Có **{len(res['unassigned'])} đơn** chưa xếp được do không đủ tải, quãng đường hoặc thời gian trong ca: "
                   f"`{', '.join(res['unassigned'])}`")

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
    b_scope = batch_df if sel_shift == "Tất cả các ca" else batch_df[batch_df["Ca Giao"] == sel_shift]
    sel_batch = f2.selectbox("Lọc theo Mẻ:", ["Tất cả các mẻ", *b_scope["Mẻ Nhập Kho"].unique().tolist()], key="m3_res_batch")

    disp_routes, disp_stops = routes_df, stops_df
    if sel_shift != "Tất cả các ca":
        disp_routes = disp_routes[disp_routes["Ca Giao"] == sel_shift]
        disp_stops = disp_stops[disp_stops["Ca Giao"] == sel_shift]
    if sel_batch != "Tất cả các mẻ":
        disp_routes = disp_routes[disp_routes["Mẻ Nhập Kho"] == sel_batch]
        disp_stops = disp_stops[disp_stops["Mẻ Nhập Kho"] == sel_batch]

    route_recs, stop_recs = disp_routes.to_dict("records"), disp_stops.to_dict("records")
    render_dispatch_timeline(route_recs, stop_recs, key_suffix=f"{sel_shift}_{sel_batch}")
    render_routing_map(route_recs, stop_recs, key_suffix=f"map_{sel_shift}_{sel_batch}")

    st.markdown("#### 🚚 Bảng Điều Phối Tuyến Xe")
    st.dataframe(disp_routes.drop(columns=["Kho LAT", "Kho LNG"], errors="ignore"), use_container_width=True, hide_index=True)

    with st.expander("📋 Xem Chi Tiết Thứ Tự & Giờ Dự Kiến Từng Điểm Giao Hàng", expanded=True):
        st.dataframe(disp_stops.drop(columns=GEO_COLS, errors="ignore"), use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Tải Kế Hoạch Định Tuyến Đa Tầng (ROUTING_PLAN_HIERARCHICAL.xlsx)",
        data=_build_hierarchical_excel(
            view["shift_summary"], view["batch_summary"], view["cluster_summary"],
            res["routes"], res["stops"], view.get("oversized_orders", []),
        ),
        file_name="ROUTING_PLAN_HIERARCHICAL.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )


def render_routing_engine_tab():
    st.header("🚛 Module 3: Tối Ưu Định Tuyến Phân Cấp (Ca Sáng/Chiều ➔ Mẻ Nhập Kho ➔ Cụm ➔ OR-Tools)")
    st.caption("⚡ *Các đơn siêu trường (> 50 kg) được tách sang Pool riêng không đưa vào phân tuyến; xe chỉ xuất bến sau khi đơn cuối "
               "của mẻ + đệm xử lý (15p) và về kho trước giờ hết ca. Tuyến được dồn để lấp đầy tải trọng xe tối đa.*")

    data = _load_inputs()
    if data is None:
        return
    df_wh, df_ord, df_big, df_veh, limit = data

    unique_shifts = sorted(df_ord["SHIFT"].unique(), key=_get_shift_order)
    st.info(
        f"📊 **Quy mô hàng đợi phân tuyến:** `{len(df_ord)} đơn chuẩn` (đã loại `{len(df_big)}` đơn > {limit:g} kg) | "
        f"`{len(df_wh)} kho` | `{len(df_veh)} xe` — Phân bổ giao trên **{len(unique_shifts)} ca**: "
        f"`{' ➔ '.join(unique_shifts)}` (Đệm xử lý sau nhập kho: **+{int(st.session_state.get('batch_buffer_mins', 15))} phút**)"
    )

    pr_cfg = st.session_state.get("pre_routing_config", {})
    cfg = _render_config(pr_cfg)

    if st.button("🚀 Chạy Phân Tuyến (Ca Giao ➔ Mẻ ➔ Cụm)", type="primary", use_container_width=True):
        try:
            _run_routing(df_wh, df_ord, df_veh, df_big, unique_shifts, cfg, pr_cfg)
        except requests.exceptions.RequestException as net_err:
            st.error(f"🌐 Lỗi kết nối tới máy chủ OSRM (vui lòng thử lại sau vài giây): {net_err}")
            return
        except Exception as e:
            st.error(f"❌ Lỗi xử lý định tuyến phân cấp: {e}")
            return

    _render_results()
