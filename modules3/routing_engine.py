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
from modules3.routing_timeline import render_dispatch_timeline, render_routing_map, render_cluster_map

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
MAX_NODES_LIMIT = 150
OVERSIZED_WEIGHT_LIMIT_KG = 50.0
FILL_PENALTY_DEFAULT = 2500

GEO_COLS = ["Kho LAT", "Kho LNG", "LAT", "LNG", "Kho Tên"]
ORD_NUM_COLS = ["TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT"]
ORD_SOLVE_COLS = ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "LAT", "LNG", *ORD_NUM_COLS, "HOA_TOC"]

DAY_OPTIONS = [
    ("T2", "Thứ 2 (Chia 2.0x vận tốc cơ sở)", 2.0),
    ("T3", "Thứ 3 (Chia 1.5x vận tốc cơ sở)", 1.5),
    ("T4", "Thứ 4 (Chia 1.5x vận tốc cơ sở)", 1.5),
    ("T5", "Thứ 5 (Chia 1.5x vận tốc cơ sở)", 1.5),
    ("T6", "Thứ 6 (Chia 2.0x vận tốc cơ sở)", 2.0),
    ("T7", "Thứ 7 (Chia 1.5x vận tốc cơ sở)", 1.5),
    ("CN", "Chủ Nhật (Chia 1.5x vận tốc cơ sở)", 1.5),
]

# Danh mục gói thuê xe tải ngoài cho hàng siêu trường siêu trọng
RENTAL_TRUCK_CATALOG = [
    {
        "LABEL": "Xe Tải 1.25 Tấn — Vận Tải Thành Hưng (Tài xế: 350k | FC: 500k | VC: 6.5k/km)",
        "VENDOR": "Công ty Vận Tải Thành Hưng",
        "TRUCK_TYPE": "Xe Tải 1.25 Tấn",
        "PAYLOAD_KG": 1250.0,
        "VOLUME_M3": 8.0,
        "DRIVER_COST": 350000.0,
        "FIXED_COST": 500000.0,
        "VARIABLE_COST": 6500.0,
    },
    {
        "LABEL": "Xe Tải 2.5 Tấn — Logistics Minh Phát (Tài xế: 450k | FC: 750k | VC: 8.5k/km)",
        "VENDOR": "Logistics Minh Phát",
        "TRUCK_TYPE": "Xe Tải 2.5 Tấn",
        "PAYLOAD_KG": 2500.0,
        "VOLUME_M3": 15.0,
        "DRIVER_COST": 450000.0,
        "FIXED_COST": 750000.0,
        "VARIABLE_COST": 8500.0,
    },
    {
        "LABEL": "Xe Tải 3.5 Tấn — Vận Tải Hoàng Long (Tài xế: 550k | FC: 950k | VC: 10.5k/km)",
        "VENDOR": "Vận Tải Hoàng Long",
        "TRUCK_TYPE": "Xe Tải 3.5 Tấn",
        "PAYLOAD_KG": 3500.0,
        "VOLUME_M3": 20.0,
        "DRIVER_COST": 550000.0,
        "FIXED_COST": 950000.0,
        "VARIABLE_COST": 10500.0,
    },
    {
        "LABEL": "Xe Tải 5 Tấn (Có Bửng Nâng) — Transimex (Tài xế: 650k | FC: 1.200k | VC: 13.0k/km)",
        "VENDOR": "Transimex Logistics",
        "TRUCK_TYPE": "Xe Tải 5 Tấn (Bửng nâng)",
        "PAYLOAD_KG": 5000.0,
        "VOLUME_M3": 26.0,
        "DRIVER_COST": 650000.0,
        "FIXED_COST": 1200000.0,
        "VARIABLE_COST": 13000.0,
    },
    {
        "LABEL": "Xe Tải 8 Tấn Siêu Trường — Vận Tải Bắc Nam (Tài xế: 800k | FC: 1.650k | VC: 16.5k/km)",
        "VENDOR": "Vận Tải Bắc Nam",
        "TRUCK_TYPE": "Xe Tải 8 Tấn",
        "PAYLOAD_KG": 8000.0,
        "VOLUME_M3": 42.0,
        "DRIVER_COST": 800000.0,
        "FIXED_COST": 1650000.0,
        "VARIABLE_COST": 16500.0,
    },
]


# ============================================================================
# 🛡️ 1. TIỆN ÍCH: LÀM SẠCH ĐẦU VÀO & TÍNH TOÁN CÔNG SUẤT ĐƠN CỦA XE
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str, keep_cols: list) -> pd.DataFrame:
    clean = df.reindex(columns=keep_cols)
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[clean["LAT"].between(8.0, 24.5) & clean["LNG"].between(102.0, 110.0)]
    clean[id_col] = clean[id_col].astype(str).str.strip()
    return clean[clean[id_col] != ""].drop_duplicates(subset=[id_col]).reset_index(drop=True)


def _get_batch_ready_depart_minutes(batch_id: str, batch_window: str = "") -> int:
    buffer_m = int(st.session_state.get("batch_buffer_mins", 15))
    ready_map = st.session_state.get("batch_ready_mins_map", {})
    if batch_id in ready_map:
        return int(ready_map[batch_id])

    sched = st.session_state.get("solving_batch_schedule_df")
    if sched is not None and not sched.empty and "BATCH_ID" in sched.columns:
        matched = sched[sched["BATCH_ID"] == batch_id]
        if not matched.empty and pd.notna(matched.iloc[0]["END_TIME"]):
            t = matched.iloc[0]["END_TIME"]
            if isinstance(t, dt.time):
                return t.hour * 60 + t.minute + buffer_m

    if "➔" in str(batch_window):
        try:
            hh, mm = str(batch_window).split("➔")[1].strip().split(":")[:2]
            return int(hh) * 60 + int(mm) + buffer_m
        except Exception:
            pass
    return 360 + buffer_m


def _fmt_minutes(total_mins: float) -> str:
    m = int(round(total_mins))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def _hhmm_to_minutes(hhmm: str) -> float:
    try:
        parts = str(hhmm).strip().split(":")
        return int(parts[0]) * 60.0 + int(parts[1])
    except Exception:
        return 360.0


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole > 0 else 0.0


def _get_fc_charge_key(veh_id: str, fc_mode: str) -> str:
    if "Ngày" in fc_mode:
        return f"{veh_id}__DAY"
    return ""


def _estimate_avg_max_orders_per_vehicle(df_veh: pd.DataFrame, moto_cap: int = 60, van_cap: int = 120) -> tuple[float, int, int]:
    n_moto, n_van = 0, 0
    caps = []
    for _, row in df_veh.iterrows():
        t_name = str(row.get("TRUCK") or "").lower()
        w_kg = float(row.get("MAX_WEIGHT_KG") or 0.0)
        if "van" in t_name or "tải" in t_name or w_kg > 150.0:
            n_van += 1
            caps.append(van_cap)
        else:
            n_moto += 1
            caps.append(moto_cap)
    avg_cap = float(np.mean(caps)) if caps else float(moto_cap)
    return avg_cap, n_moto, n_van


def _build_vehicle_speed_map(df_veh: pd.DataFrame, pr_cfg: dict, fallback_base_speed: float, speed_divisor: float) -> dict:
    spd_matrix = pr_cfg.get("fleet_speed_matrix", [])
    base_lookup = {}
    for r in spd_matrix:
        vid = str(r.get("ID_VEHICLE") or "").strip()
        if vid:
            vals = [float(r.get(k) or 0) for k in ("SPD_CORE", "SPD_ARTERIAL", "SPD_SATELLITE", "SPD_SUBURBAN") if float(r.get(k) or 0) > 0]
            if vals:
                base_lookup[vid] = float(np.mean(vals))

    eff_map = {}
    for _, row in df_veh.iterrows():
        vid = str(row["ID_VEHICLE"]).strip()
        base_spd = base_lookup.get(vid, fallback_base_speed)
        eff_map[vid] = round(max(8.0, base_spd / speed_divisor), 2)
    return eff_map


# ============================================================================
# 🧭 2. PHÂN CỤM K-MEDOIDS + BEARING ANGLE (MIẾNG BÁNH PIE-CAKE)
# ============================================================================
def _bearing_distance(df_sub, road_mat, wh_lat, wh_lng, angle_weight):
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
    s = min_d.sum()
    return int(rng.choice(n, p=min_d / s if s > 0 else np.full(n, 1.0 / n)))


def _cluster_orders_kmedoids(df_sub, n_clusters, ord_dist_mat=None, seed=42) -> np.ndarray:
    n = len(df_sub)
    k = max(1, min(int(n_clusters), n))
    if k == 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)

    rng = np.random.default_rng(seed)
    xy = df_sub[["LAT", "LNG"]].to_numpy(dtype=np.float64)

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


def _solve_vrp(wh_records, ord_records, veh_records, raw_dist_km, time_limit_sec,
               ctx: dict, veh_free_min_map: dict, veh_fc_charged_set: set) -> dict:
    num_wh, num_ord, num_veh = len(wh_records), len(ord_records), len(veh_records)
    total_nodes = num_wh + num_ord
    raw_dist_km = np.asarray(raw_dist_km, dtype=np.float64)

    batch_lbl = ctx.get("BATCH", "")
    window_lbl, cluster_lbl = ctx.get("BATCH_WINDOW", ""), ctx.get("CLUSTER", "")
    fc_mode = ctx.get("FC_MODE", "Ngày")
    depart_min = float(ctx.get("DEPART_MIN", 375.0))
    day_end_min = float(ctx.get("DAY_END_MIN", 1170.0))
    veh_speed_map = ctx.get("VEH_SPEED_MAP", {})
    default_speed = max(8.0, float(ctx.get("DEFAULT_SPEED_KMH", 20.0)))
    service = max(1.0, float(ctx.get("SERVICE_MINS", 3.0)))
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

    cost_cb, eff_fc = {}, []
    for v_idx, veh in enumerate(veh_records):
        vc = max(1.0, float(veh["VARIABLE_COST"]))
        key = _get_fc_charge_key(veh["ID_VEHICLE"], fc_mode)
        fc = 0.0 if key in veh_fc_charged_set else max(0.0, float(veh["FIXED_COST"]))
        eff_fc.append(fc)
        if vc not in cost_cb:
            cost_cb[vc] = transit(np.rint(raw_dist_km * vc))
        routing.SetArcCostEvaluatorOfVehicle(cost_cb[vc], v_idx)
        routing.SetFixedCostOfVehicle(int(round(fc + fill_pen * float(veh["MAX_WEIGHT_KG"]))), v_idx)

    capacity_dim("WeightCap",
                 [0] * num_wh + [max(0, int(round(float(o["TOTAL_WEIGHT_KG"]) * 1000))) for o in ord_records],
                 [max(1, int(round(float(v["MAX_WEIGHT_KG"]) * 1000))) for v in veh_records])
    capacity_dim("VolCap",
                 [0] * num_wh + [max(0, int(round(float(o["TOTAL_VOLUME_M3"]) * 10000))) for o in ord_records],
                 [max(1, int(round(float(v["MAX_VOLUME_M3"]) * 10000))) for v in veh_records])
    capacity_dim("OrderCap",
                 [0] * num_wh + [1] * num_ord,
                 [int(v.get("MAX_ORDERS", 60)) for v in veh_records])

    routing.AddDimensionWithVehicleCapacity(
        transit(np.rint(raw_dist_km * 1000)), 0,
        [max(1000, int(round((float(v["MAX_DISTANCE"]) or 150.0) * 1000))) for v in veh_records],
        True, "DistLimit")

    time_cbs, avail_sec = [], []
    for v_idx, veh in enumerate(veh_records):
        vid = veh["ID_VEHICLE"]
        v_spd = max(8.0, float(veh_speed_map.get(vid, default_speed)))
        sec_mat = np.ceil(raw_dist_km / v_spd * 3600.0)
        sec_mat[num_wh:, :] += math.ceil(service * 60)
        time_cbs.append(transit(sec_mat))
        avail_sec.append(max(0, int((day_end_min - max(depart_min, float(veh_free_min_map.get(vid, 0.0)))) * 60)))

    routing.AddDimensionWithVehicleTransitAndCapacity(time_cbs, 0, avail_sec, True, "DayTime")
    time_dim = routing.GetDimensionOrDie("DayTime")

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

    routes, stops, assigned = [], [], set()
    for v_idx in range(num_veh):
        index = routing.Start(v_idx)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue

        veh, wh = veh_records[v_idx], wh_records[starts[v_idx]]
        vid = veh["ID_VEHICLE"]
        v_spd = max(8.0, float(veh_speed_map.get(vid, default_speed)))
        route_code = f"{vid}|{batch_lbl}|{cluster_lbl}|{ctx.get('PASS', 1)}"
        head = {
            "Mã Chuyến": route_code,
            "Mẻ Nhập Kho": batch_lbl, "Khung Nhập Kho": window_lbl,
            "Cụm Địa Lý": cluster_lbl, "Mã Xe": vid, "Loại Xe": veh["TRUCK"],
        }
        wh_geo = {"Kho LAT": float(wh["LAT"]), "Kho LNG": float(wh["LNG"])}
        nodes, raw_km, load_w, load_v, rev, cod, step = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0

        t = max(depart_min, float(veh_free_min_map.get(vid, depart_min)))
        depart_str = _fmt_minutes(t)

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            nxt = solution.Value(routing.NextVar(index))
            nxt_node = manager.IndexToNode(nxt)
            seg_km = float(raw_dist_km[node, nxt_node])
            raw_km += seg_km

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

            t += seg_km / v_spd * 60.0
            index = nxt

        veh_free_min_map[vid] = t + 10.0
        fc = eff_fc[v_idx]
        fc_key = _get_fc_charge_key(vid, fc_mode)
        if fc > 0 and fc_key:
            veh_fc_charged_set.add(fc_key)

        var_cost = raw_km * float(veh["VARIABLE_COST"])
        cap_w, cap_v = float(veh["MAX_WEIGHT_KG"]), float(veh["MAX_VOLUME_M3"])
        nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
        routes.append({
            **head,
            "Kho Xuất Phát": wh["NAME"], **wh_geo,
            "Giờ Xuất Phát": depart_str, "Giờ Về Kho": _fmt_minutes(t),
            "Vận Tốc Thực Tế (km/h)": v_spd,
            "Số Điểm": step, "Lộ Trình": " ➔ ".join(nodes),
            "Quãng Đường OSRM (km)": round(raw_km, 2),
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


def _solve_cluster(c_ord, c_raw, wh_tup, veh_tup, ctx, time_limit, veh_free_min_map, veh_fc_charged_set):
    num_wh = len(wh_tup)
    pending, routes, stops, pass_no = list(range(len(c_ord))), [], [], 0
    while pending:
        pass_no += 1
        nodes = list(range(num_wh)) + [num_wh + i for i in pending]
        ordered_veh = tuple(sorted(veh_tup, key=lambda v: (
            0 if _get_fc_charge_key(v["ID_VEHICLE"], ctx["FC_MODE"]) in veh_fc_charged_set else 1,
            veh_free_min_map.get(v["ID_VEHICLE"], 0.0),
        )))
        res = _solve_vrp(
            wh_tup, tuple(c_ord[i] for i in pending), ordered_veh,
            c_raw[np.ix_(nodes, nodes)],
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
def _build_hierarchical_excel(batch_summary: list, cluster_summary: list,
                              routes: list, stops: list, oversized_orders: list = None) -> bytes:
    sheets = [
        ("1_TONG_HOP_THEO_ME", pd.DataFrame(batch_summary)),
        ("2_TONG_HOP_THEO_CUM", pd.DataFrame(cluster_summary)),
        ("3_CHI_TIET_TUYEN_XE", pd.DataFrame(routes).drop(columns=GEO_COLS, errors="ignore")),
        ("4_CHI_TIET_DIEM_GIAO", pd.DataFrame(stops).drop(columns=GEO_COLS, errors="ignore")),
    ]
    if oversized_orders:
        sheets.append(("5_POOL_DON_SIEU_TRUONG", pd.DataFrame(oversized_orders).drop(columns=GEO_COLS, errors="ignore")))
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


# ============================================================================
# 🖥️ 4. GIAO DIỆN MODULE 3
# ============================================================================
def _load_inputs():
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
        ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "BATCH", "BATCH_WINDOW", *ORD_NUM_COLS, "LAT", "LNG", "HOA_TOC"],
    )
    df_all["HOA_TOC"] = df_all["HOA_TOC"].fillna(False).astype(bool)
    for c in ORD_NUM_COLS:
        df_all[c] = to_float_series(df_all[c])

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

    if df_ord.empty:
        st.info(f"ℹ️ Toàn bộ đơn hàng đều thuộc Pool siêu trường (> {limit:g} kg), không còn đơn chuẩn để phân tuyến.")
        return None

    df_ord["BATCH"] = df_ord["BATCH"].fillna("Mẻ 1").astype(str).str.strip().replace("", "Mẻ 1")
    df_ord["BATCH_WINDOW"] = df_ord["BATCH_WINDOW"].fillna("06:00 ➔ 07:30").astype(str).str.strip()
    return df_wh, df_ord, df_big, df_veh, limit


def _render_config(pr_cfg: dict, df_ord: pd.DataFrame, df_veh: pd.DataFrame) -> dict:
    st.markdown("### ⚙️ Cấu Hình Phân Cụm Pie-Cake & Tham Số Định Tuyến")

    c1, c2, c3, c4 = st.columns([1.8, 1.2, 1.2, 1.2])
    day_idx = c1.selectbox(
        "📅 Chọn Thứ trong tuần:",
        options=range(len(DAY_OPTIONS)),
        format_func=lambda i: DAY_OPTIONS[i][1],
        key="m3_day_idx"
    )
    day_code, _, speed_divisor = DAY_OPTIONS[day_idx]

    base_speed = c2.number_input(
        "🚀 Vận tốc cơ sở TB (km/h):",
        min_value=10.0, max_value=80.0,
        value=float(pr_cfg.get("avg_base_speed_kmh", 35.0) or 35.0),
        step=1.0, key="m3_base_speed"
    )
    service = c3.number_input(
        "⏱️ Bốc/dỡ mỗi điểm (phút):",
        min_value=1.0, max_value=30.0,
        value=3.0, step=0.5, key="m3_srv"
    )
    time_limit = c4.number_input(
        "⏱️ Thời gian giải / cụm (giây):",
        min_value=1, max_value=30, value=4, step=1, key="m3_tlim"
    )

    k1, k2, k3, k4 = st.columns([1.2, 1.2, 1.2, 1.4])
    moto_cap = k1.number_input("🏍️ Tối đa đơn / Xe máy:", min_value=10, max_value=200, value=60, step=5, key="m3_moto_cap")
    van_cap = k2.number_input("🚐 Tối đa đơn / Xe Van:", min_value=20, max_value=400, value=120, step=10, key="m3_van_cap")
    angle_w = k3.slider("🥧 Trọng số góc Pie-Cake:", 0.0, 1.0, 0.65, 0.05, key="m3_angle_w")
    end_hour = k4.time_input("🏁 Giờ xe về kho muộn nhất:", value=dt.time(19, 30), key="m3_day_end")

    avg_order_cap, n_moto, n_van = _estimate_avg_max_orders_per_vehicle(df_veh, int(moto_cap), int(van_cap))
    total_k_auto = max(1, math.ceil(len(df_ord) / avg_order_cap))

    st.info(
        f"🧮 **Chia cụm K-Medoids (Pie-Cake):** `{len(df_ord)} đơn` ÷ `{avg_order_cap:.1f} đơn/xe` "
        f"({n_moto} xe máy, {n_van} xe van) ➔ **Tổng K = {total_k_auto} cụm** | "
        f"🏎️ Vận tốc **{day_code}**: `{base_speed / speed_divisor:.1f} km/h`"
    )

    e1, e2, e3, e4 = st.columns([1.2, 1.1, 1.1, 2.0])
    sparse_threshold = e1.number_input(
        "🔄 Gom lại chuyến ≤ (đơn):", min_value=0, max_value=40, value=20, step=1, key="m3_sparse_thresh",
        help="Các chuyến ở vòng 1 có số điểm <= ngưỡng này sẽ được hủy, gom đơn cùng đơn rớt và chạy lại 1 lần không giới hạn cụm."
    )
    urgent_cost = e2.number_input("⚡ Phạt hỏa tốc (đ/phút):", min_value=60, value=1000, step=100, key="m3_urgent_cost")
    fill_w = e3.number_input("📦 Ép gom đầy xe (đ/kg):", min_value=0, value=FILL_PENALTY_DEFAULT, step=200, key="m3_fill_w")
    fc_mode = e4.radio(
        "💰 Tính Fixed Cost:",
        ["Tính 1 lần / Ngày", "Tính trên mỗi chuyến xuất bến"],
        index=0, horizontal=True, key="m3_fc_mode",
    )

    return {
        "day_code": day_code, "speed_divisor": speed_divisor, "base_speed": base_speed,
        "service": service, "time_limit": int(time_limit),
        "moto_cap": int(moto_cap), "van_cap": int(van_cap), "avg_order_cap": avg_order_cap,
        "angle_w": angle_w, "day_end_min": end_hour.hour * 60 + end_hour.minute,
        "sparse_threshold": int(sparse_threshold),
        "urgent_cost": urgent_cost, "fill_w": float(fill_w), "fc_mode": fc_mode,
    }


def _run_routing(df_wh, df_ord, df_veh, df_big, cfg, pr_cfg):
    progress, status = st.progress(0.0), st.empty()
    try:
        num_wh = len(df_wh)
        wh_tup = tuple(df_wh[["ID_WAREHOUSE", "NAME", "LAT", "LNG"]].to_dict("records"))

        veh_list = df_veh.to_dict("records")
        for v in veh_list:
            t_name = str(v.get("TRUCK") or "").lower()
            w_kg = float(v.get("MAX_WEIGHT_KG") or 0.0)
            v["MAX_ORDERS"] = cfg["van_cap"] if ("van" in t_name or "tải" in t_name or w_kg > 150.0) else cfg["moto_cap"]
        veh_tup = tuple(veh_list)

        veh_speed_map = _build_vehicle_speed_map(df_veh, pr_cfg, cfg["base_speed"], cfg["speed_divisor"])
        default_eff_speed = round(cfg["base_speed"] / cfg["speed_divisor"], 2)

        wh_lat, wh_lng = float(df_wh["LAT"].iloc[0]), float(df_wh["LNG"].iloc[0])
        wh_nodes = df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"})

        def nodes_of(df_o):
            return pd.concat([wh_nodes, df_o[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})],
                             ignore_index=True)

        def osrm(df_nodes):
            return fetch_osrm_matrix_cached(tuple(zip(df_nodes["LAT"].round(6), df_nodes["LNG"].round(6))))

        all_routes, all_stops, all_unassigned = [], [], []
        all_clustered_orders = []
        cluster_rows, batch_rows = [], []
        veh_free_min_map = {v["ID_VEHICLE"]: 0.0 for v in veh_tup}
        veh_fc_charged_set = set()

        batches = sorted(
            ((_get_batch_ready_depart_minutes(b, g["BATCH_WINDOW"].iloc[0]), b, g["BATCH_WINDOW"].iloc[0])
             for b, g in df_ord.groupby("BATCH")),
            key=lambda x: (x[0], str(x[1])),
        )
        total_batches = len(batches)
        batch_depart_lookup = {b: dep for dep, b, _ in batches}

        # ====================================================================
        # VÒNG 1: PHÂN CỤM PIE-CAKE THEO TỪNG MẺ & CHẠY OR-TOOLS
        # ====================================================================
        for b_idx, (depart, batch_id, batch_win) in enumerate(batches):
            df_batch = df_ord[df_ord["BATCH"] == batch_id].reset_index(drop=True)
            n_b = len(df_batch)

            k_batch = max(1, math.ceil(n_b / cfg["avg_order_cap"]))
            min_k_safe = math.ceil(n_b / max(1, MAX_NODES_LIMIT - num_wh))
            k = max(min_k_safe, min(n_b, k_batch))

            status.info(f"🔄 [Vòng 1] Đang phân cụm Pie-Cake ({k} cụm) & tối ưu **{batch_id}** ({n_b} đơn)...")

            batch_nodes = nodes_of(df_batch)
            raw_mat = osrm(batch_nodes) if len(batch_nodes) <= MAX_NODES_LIMIT else None
            ord_sub = raw_mat[num_wh:, num_wh:] if raw_mat is not None else None

            mix = _bearing_distance(df_batch, ord_sub, wh_lat, wh_lng, cfg["angle_w"])
            df_batch["CLUSTER_ID"] = _cluster_orders_kmedoids(df_batch, k, ord_dist_mat=mix)
            df_batch["CLUSTER_LABEL"] = df_batch["CLUSTER_ID"].apply(lambda c: f"{batch_id} - Cụm {c + 1}")
            all_clustered_orders.extend(df_batch[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "LAT", "LNG", "TOTAL_WEIGHT_KG", "CLUSTER_LABEL"]].to_dict("records"))

            ctx = {
                "BATCH": batch_id, "BATCH_WINDOW": batch_win, "FC_MODE": cfg["fc_mode"],
                "DEPART_MIN": depart, "DAY_END_MIN": cfg["day_end_min"],
                "VEH_SPEED_MAP": veh_speed_map, "DEFAULT_SPEED_KMH": default_eff_speed,
                "SERVICE_MINS": cfg["service"], "URGENT_COST_MIN": cfg["urgent_cost"],
                "FILL_PENALTY": cfg["fill_w"],
            }

            b_routes, b_left = [], 0
            urgent_per_cluster = df_batch.groupby("CLUSTER_ID")["HOA_TOC"].sum()
            for c_idx in urgent_per_cluster.sort_values(ascending=False).index:
                pos = np.flatnonzero(df_batch["CLUSTER_ID"].to_numpy() == c_idx)
                df_cluster = df_batch.iloc[pos].reset_index(drop=True)
                cluster_name = f"Cụm {c_idx + 1} (Pie-Cake)"

                c_nodes = nodes_of(df_cluster)
                if raw_mat is not None:
                    keep = list(range(num_wh)) + [num_wh + int(i) for i in pos]
                    c_raw = raw_mat[np.ix_(keep, keep)]
                else:
                    c_raw = osrm(c_nodes)

                c_routes, c_stops, c_unassigned = _solve_cluster(
                    df_cluster[ORD_SOLVE_COLS].to_dict("records"), c_raw, wh_tup, veh_tup,
                    {**ctx, "CLUSTER": cluster_name}, cfg["time_limit"], veh_free_min_map, veh_fc_charged_set,
                )
                all_routes += c_routes
                all_stops += c_stops
                all_unassigned += c_unassigned
                b_routes += c_routes
                b_left += len(c_unassigned)

                cluster_rows.append({
                    "Mẻ Nhập Kho": batch_id, "Khung Nhập Kho": batch_win,
                    "Cụm Địa Lý": cluster_name, "Số Đơn Cụm": len(df_cluster),
                    "Đơn Đã Xếp": len(df_cluster) - len(c_unassigned), "Số Tuyến Xe": len(c_routes),
                    "Tổng Tải (kg)": round(df_cluster["TOTAL_WEIGHT_KG"].sum(), 1),
                    **_fin_cols(c_routes, "Lợi Nhuận (VNĐ)"),
                })

            batch_rows.append({
                "Mẻ Nhập Kho": batch_id, "Khung Nhập Kho": batch_win,
                "Mốc Xuất Bến": _fmt_minutes(depart), "Số Cụm K": k,
                "Tổng Đơn Mẻ": n_b, "Đơn Đã Xếp": n_b - b_left, "Tổng Tuyến Xe": len(b_routes),
                "Tổng Tải Mẻ (kg)": round(df_batch["TOTAL_WEIGHT_KG"].sum(), 1),
                **_fin_cols(b_routes, "Lợi Nhuận Mẻ (VNĐ)"),
            })
            progress.progress(0.8 * (b_idx + 1) / max(1, total_batches))

        # ====================================================================
        # VÒNG 2 (CONSOLIDATION PASS): GOM CÁC CHUYẾN ÍT ĐƠN (<= 20) + ĐƠN RỚT
        # CHẠY LẠI KHÔNG GIỚI HẠN CỤM
        # ====================================================================
        sparse_thresh = cfg["sparse_threshold"]
        sparse_route_codes = {
            r["Mã Chuyến"] for r in all_routes if int(r.get("Số Điểm", 0)) <= sparse_thresh
        }
        sparse_order_ids = [
            s["Mã Đơn"] for s in all_stops if s["Mã Chuyến"] in sparse_route_codes
        ]
        pool_reopt_ids = list(dict.fromkeys(sparse_order_ids + all_unassigned))
        consolidation_info = None

        if pool_reopt_ids:
            status.info(
                f"🔄 [Vòng 2 - Gom Tuyến] Đang hủy {len(sparse_route_codes)} chuyến ít đơn (≤ {sparse_thresh} đơn), "
                f"gom {len(sparse_order_ids)} đơn lẻ + {len(all_unassigned)} đơn rớt = **{len(pool_reopt_ids)} đơn** chạy lại không giới hạn cụm..."
            )

            # 1. Loại bỏ các chuyến ít đơn khỏi kết quả Vòng 1
            kept_routes = [r for r in all_routes if r["Mã Chuyến"] not in sparse_route_codes]
            kept_stops = [s for s in all_stops if s["Mã Chuyến"] not in sparse_route_codes]

            # 2. Cập nhật lại lịch rảnh của từng xe & trạng thái Fixed Cost dựa trên các chuyến được giữ lại
            veh_free_min_map = {v["ID_VEHICLE"]: 0.0 for v in veh_tup}
            veh_fc_charged_set = set()
            for r in kept_routes:
                vid = r["Mã Xe"]
                end_m = _hhmm_to_minutes(r["Giờ Về Kho"])
                veh_free_min_map[vid] = max(veh_free_min_map.get(vid, 0.0), end_m + 10.0)
                if float(r.get("Chi Phí Cố Định (VNĐ)", 0)) > 0:
                    fc_k = _get_fc_charge_key(vid, cfg["fc_mode"])
                    if fc_k:
                        veh_fc_charged_set.add(fc_k)

            # 3. Lấy DataFrame tập đơn gom & tính mốc xuất bến (lấy theo mẻ muộn nhất trong nhóm)
            df_reopt = df_ord[df_ord["ORDER_ID"].isin(pool_reopt_ids)].reset_index(drop=True)
            max_depart_reopt = max(
                (batch_depart_lookup.get(b, 375) for b in df_reopt["BATCH"].unique()),
                default=375
            )
            reopt_nodes = nodes_of(df_reopt)
            reopt_raw = osrm(reopt_nodes)

            reopt_ctx = {
                "BATCH": "Gom Tổng Hợp",
                "BATCH_WINDOW": f"Từ {_fmt_minutes(max_depart_reopt)}",
                "CLUSTER": "Không giới hạn cụm (Vòng 2)",
                "FC_MODE": cfg["fc_mode"],
                "DEPART_MIN": max_depart_reopt,
                "DAY_END_MIN": cfg["day_end_min"],
                "VEH_SPEED_MAP": veh_speed_map,
                "DEFAULT_SPEED_KMH": default_eff_speed,
                "SERVICE_MINS": cfg["service"],
                "URGENT_COST_MIN": cfg["urgent_cost"],
                "FILL_PENALTY": cfg["fill_w"] * 1.5,  # Tăng lực ép gom đầy tuyến
            }

            new_routes, new_stops, final_unassigned = _solve_cluster(
                df_reopt[ORD_SOLVE_COLS].to_dict("records"),
                reopt_raw,
                wh_tup,
                veh_tup,
                reopt_ctx,
                max(cfg["time_limit"] * 2, 6),  # Dành thêm thời gian giải cho bài toán gom toàn vùng
                veh_free_min_map,
                veh_fc_charged_set,
            )

            all_routes = kept_routes + new_routes
            all_stops = kept_stops + new_stops
            all_unassigned = final_unassigned

            cluster_rows.append({
                "Mẻ Nhập Kho": "Gom Tổng Hợp",
                "Khung Nhập Kho": f"Từ {_fmt_minutes(max_depart_reopt)}",
                "Cụm Địa Lý": "Không giới hạn cụm (Vòng 2)",
                "Số Đơn Cụm": len(df_reopt),
                "Đơn Đã Xếp": len(df_reopt) - len(final_unassigned),
                "Số Tuyến Xe": len(new_routes),
                "Tổng Tải (kg)": round(df_reopt["TOTAL_WEIGHT_KG"].sum(), 1),
                **_fin_cols(new_routes, "Lợi Nhuận (VNĐ)"),
            })

            consolidation_info = {
                "cancelled_routes": len(sparse_route_codes),
                "sparse_orders": len(sparse_order_ids),
                "prev_unassigned": len(pool_reopt_ids) - len(sparse_order_ids),
                "total_reopt": len(df_reopt),
                "new_routes": len(new_routes),
                "recovered_orders": len(df_reopt) - len(final_unassigned),
                "final_unassigned": len(final_unassigned),
            }

        progress.progress(1.0)
        st.session_state["m3_view"] = {
            "res": {"ok": len(all_routes) > 0, "routes": all_routes, "stops": all_stops, "unassigned": all_unassigned},
            "batch_summary": batch_rows,
            "cluster_summary": cluster_rows,
            "clustered_orders": all_clustered_orders,
            "wh_records": list(wh_tup),
            "oversized_orders": df_big.to_dict("records"),
            "consolidation_info": consolidation_info,
            "day_info": f"{cfg['day_code']} (Vận tốc chia {cfg['speed_divisor']}x)",
            "celebrate": True,
        }
        free_memory()
    finally:
        status.empty()
        progress.empty()


def _render_oversized_and_rental_section(oversized_orders: list, wh_records: list):
    """Hiển thị Pool đơn siêu trường siêu trọng + Bảng chọn Dropdown thuê xe tải ngoài."""
    st.divider()
    st.markdown("### 🚛 4. Xử Lý Pool Đơn Siêu Trường Siêu Trọng & Thuê Xe Tải Ngoài")

    if not oversized_orders:
        st.success("✅ Không có đơn hàng siêu trường siêu trọng nào phát sinh trong tập dữ liệu.")
        return {"has_oversized": False, "rental_total_cost": 0.0, "oversized_rev": 0.0, "oversized_cod": 0.0}

    df_big = pd.DataFrame(oversized_orders)
    tot_big_orders = len(df_big)
    tot_big_wt = float(df_big["TOTAL_WEIGHT_KG"].sum())
    tot_big_vol = float(df_big["TOTAL_VOLUME_M3"].sum())
    tot_big_rev = float(df_big["SHIPPING_FEE"].sum())
    tot_big_cod = float(df_big["COD_AMOUNT"].sum())

    # Ước tính quãng đường trung bình từ kho tới các điểm siêu trường (khứ hồi)
    est_km = 25.0
    if wh_records and "LAT" in df_big.columns and "LNG" in df_big.columns:
        wh_lat, wh_lng = float(wh_records[0]["LAT"]), float(wh_records[0]["LNG"])
        dists = np.hypot((df_big["LAT"] - wh_lat) * 111.0, (df_big["LNG"] - wh_lng) * 104.0) * 1.35
        est_km = round(float(dists.sum() * 1.4 + 10.0), 1)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Số Đơn Siêu Trường", f"{tot_big_orders} đơn")
    m2.metric("Tổng Khối Lượng", f"{tot_big_wt:,.1f} kg")
    m3.metric("Tổng Thể Tích", f"{tot_big_vol:,.2f} m³")
    m4.metric("Doanh Thu Cước", f"{tot_big_rev:,.0f} đ")
    m5.metric("Tiền Thu Hộ (COD)", f"{tot_big_cod:,.0f} đ")

    with st.expander(f"📋 Xem Bảng Chi Tiết {tot_big_orders} Đơn Hàng Siêu Trường Siêu Trọng", expanded=True):
        show_cols = [
            "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "BATCH",
            "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "SHIPPING_FEE", "COD_AMOUNT"
        ]
        avail_cols = [c for c in show_cols if c in df_big.columns]
        st.dataframe(
            df_big[avail_cols].rename(columns={
                "ORDER_ID": "Mã Đơn",
                "CUSTOMER_NAME": "Khách Hàng",
                "LOCATION": "Địa Chỉ Giao Hàng",
                "BATCH": "Mẻ Nhập Kho",
                "TOTAL_WEIGHT_KG": "Khối Lượng (kg)",
                "TOTAL_VOLUME_M3": "Thể Tích (m³)",
                "SHIPPING_FEE": "Phí Ship (VNĐ)",
                "COD_AMOUNT": "Tiền COD (VNĐ)",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### 🤝 Chọn Đơn Vị & Gói Thuê Xe Tải Ngoài Cho Nhóm Đơn Siêu Trường")
    c_rent1, c_rent2, c_rent3 = st.columns([2.5, 1.0, 1.0])
    selected_idx = c_rent1.selectbox(
        "🔽 Chọn gói thuê xe tải (Trọng tải | Đơn vị thuê | Tài xế | FC | VC):",
        options=range(len(RENTAL_TRUCK_CATALOG)),
        format_func=lambda i: RENTAL_TRUCK_CATALOG[i]["LABEL"],
        key="m3_rental_truck_idx",
    )
    chosen_truck = RENTAL_TRUCK_CATALOG[selected_idx]

    suggested_trucks = max(1, math.ceil(tot_big_wt / chosen_truck["PAYLOAD_KG"]))
    num_rented = c_rent2.number_input(
        "🚛 Số lượng xe thuê:", min_value=1, max_value=20, value=suggested_trucks, step=1, key="m3_rental_qty"
    )
    est_rental_km = c_rent3.number_input(
        "🛣️ Quãng đường dự kiến (km):", min_value=1.0, max_value=1000.0, value=est_km, step=5.0, key="m3_rental_km"
    )

    # Bảng thông số chi tiết xe thuê đã chọn
    driver_total = chosen_truck["DRIVER_COST"] * num_rented
    fc_total = chosen_truck["FIXED_COST"] * num_rented
    vc_total = chosen_truck["VARIABLE_COST"] * est_rental_km
    rental_total_cost = driver_total + fc_total + vc_total

    spec_df = pd.DataFrame([{
        "Đơn Vị Cho Thuê": chosen_truck["VENDOR"],
        "Loại Xe & Trọng Tải": f"{chosen_truck['TRUCK_TYPE']} ({chosen_truck['PAYLOAD_KG']:,.0f} kg / {chosen_truck['VOLUME_M3']} m³)",
        "Số Xe Thuê": f"{num_rented} xe",
        "Chi Phí Thuê Tài Xế": f"{driver_total:,.0f} đ ({chosen_truck['DRIVER_COST']:,.0f} đ/xe)",
        "Fixed Cost Thuê Xe": f"{fc_total:,.0f} đ ({chosen_truck['FIXED_COST']:,.0f} đ/xe)",
        "Variable Cost": f"{vc_total:,.0f} đ ({chosen_truck['VARIABLE_COST']:,.0f} đ/km × {est_rental_km:.1f} km)",
        "Tổng Chi Phí Thuê Ngoài": f"{rental_total_cost:,.0f} đ",
    }])
    st.dataframe(spec_df, use_container_width=True, hide_index=True)

    return {
        "has_oversized": True,
        "vendor": chosen_truck["VENDOR"],
        "truck_type": chosen_truck["TRUCK_TYPE"],
        "num_rented": int(num_rented),
        "driver_total": driver_total,
        "fc_total": fc_total,
        "vc_total": vc_total,
        "rental_total_cost": rental_total_cost,
        "oversized_orders": tot_big_orders,
        "oversized_wt": tot_big_wt,
        "oversized_rev": tot_big_rev,
        "oversized_cod": tot_big_cod,
    }


def _render_results():
    view = st.session_state.get("m3_view")
    if not view or "batch_summary" not in view:
        return
    res = view["res"]
    if not res["ok"] or not res["routes"]:
        st.warning("⚠️ OR-Tools không tìm được phương án phù hợp. Hãy kiểm tra lại đội xe hoặc giờ về kho!")
        return

    # Bắn hiệu ứng bóng bay ngay khi có kết quả chạy mới
    if view.get("celebrate"):
        st.balloons()
        view["celebrate"] = False

    batch_df, cluster_df = pd.DataFrame(view["batch_summary"]), pd.DataFrame(view["cluster_summary"])
    routes_df, stops_df = pd.DataFrame(res["routes"]), pd.DataFrame(res["stops"])

    # Thông báo kết quả Vòng 2 (Gom tuyến ít đơn + đơn rớt)
    c_info = view.get("consolidation_info")
    if c_info:
        st.success(
            f"🔄 **Đã chạy Vòng 2 (Gom Tuyến Không Giới Hạn Cụm):** Hủy **{c_info['cancelled_routes']} chuyến lẻ** "
            f"({c_info['sparse_orders']} đơn) + **{c_info['prev_unassigned']} đơn rớt** = **{c_info['total_reopt']} đơn** "
            f"➔ Gom gọn thành **{c_info['new_routes']} tuyến mới** (Xếp thành công **{c_info['recovered_orders']}/{c_info['total_reopt']} đơn**)."
        )

    if res["unassigned"]:
        st.warning(f"⚠️ Còn **{len(res['unassigned'])} đơn** chưa thể xếp do chạm trần giờ làm việc hoặc tải trọng: `{', '.join(res['unassigned'])}`")

    # 1. Hiển thị song song 2 bản đồ: Cụm K-Medoids Pie-Cake & Lộ trình thực tế
    st.divider()
    st.markdown("### 🗺️ 1. Trực Quan Hóa Phân Cụm K-Medoids (Pie-Cake) & Lộ Trình Thực Tế")
    sel_batch = st.selectbox(
        "🔎 Lọc theo Mẻ Nhập Kho:",
        ["Tất cả các mẻ", *routes_df["Mẻ Nhập Kho"].unique().tolist()],
        key="m3_res_batch"
    )

    disp_routes, disp_stops = routes_df, stops_df
    disp_clustered = view.get("clustered_orders", [])
    if sel_batch != "Tất cả các mẻ":
        disp_routes = disp_routes[disp_routes["Mẻ Nhập Kho"] == sel_batch]
        disp_stops = disp_stops[disp_stops["Mẻ Nhập Kho"] == sel_batch]
        disp_clustered = [o for o in disp_clustered if o["CLUSTER_LABEL"].startswith(f"{sel_batch} -")]

    col_map_left, col_map_right = st.columns(2)
    with col_map_left:
        render_cluster_map(disp_clustered, view.get("wh_records", []), key_suffix=f"cl_{sel_batch}")
    with col_map_right:
        route_recs, stop_recs = disp_routes.to_dict("records"), disp_stops.to_dict("records")
        render_routing_map(route_recs, stop_recs, key_suffix=f"rt_{sel_batch}")

    # 2. Tổng hợp theo Mẻ & Cụm
    st.divider()
    st.markdown("### 🗂️ 2. Tổng Hợp Theo MẺ NHẬP KHO & CỤM PIE-CAKE")
    c_tbl1, c_tbl2 = st.columns(2)
    with c_tbl1:
        st.caption("**Bảng Tổng Hợp Theo Mẻ (Vòng 1)**")
        st.dataframe(batch_df, use_container_width=True, hide_index=True)
    with c_tbl2:
        st.caption("**Bảng Chi Tiết Từng Cụm & Vòng Gom Tổng Hợp**")
        st.dataframe(cluster_df, use_container_width=True, hide_index=True)

    # 3. Timeline & Bảng tuyến chi tiết
    st.divider()
    render_dispatch_timeline(disp_routes.to_dict("records"), disp_stops.to_dict("records"), key_suffix=f"tl_{sel_batch}")

    st.markdown("#### 🚚 3. Bảng Điều Phối Tuyến Xe Nội Bộ Chi Tiết")
    st.dataframe(disp_routes.drop(columns=["Kho LAT", "Kho LNG"], errors="ignore"), use_container_width=True, hide_index=True)

    with st.expander("📋 Xem Chi Tiết Thứ Tự & Giờ Dự Kiến Từng Điểm Giao Hàng", expanded=False):
        st.dataframe(disp_stops.drop(columns=GEO_COLS, errors="ignore"), use_container_width=True, hide_index=True)

    # 4. Xử lý đơn siêu trường siêu trọng & Thuê xe tải ngoài
    rental_summary = _render_oversized_and_rental_section(
        view.get("oversized_orders", []), view.get("wh_records", [])
    )

    # 5. CHỐT TỔNG KẾT CHI PHÍ & KẾT QUẢ CUỐI CÙNG TOÀN CHIẾN DỊCH
    st.divider()
    st.markdown("### 🏆 5. BẢNG CHỐT TỔNG KẾT CHI PHÍ & HIỆU QUẢ VẬN HÀNH CUỐI CÙNG")

    fleet_rev = float(routes_df["Doanh Thu Phí Ship (VNĐ)"].sum())
    fleet_fc = float(routes_df["Chi Phí Cố Định (VNĐ)"].sum())
    fleet_vc = float(routes_df["Chi Phí Biến Đổi (VNĐ)"].sum())
    fleet_cost = float(routes_df["Chi Phí Vận Hành (VNĐ)"].sum())
    fleet_cod = float(routes_df["Tổng Tiền COD (VNĐ)"].sum())
    fleet_km = float(routes_df["Quãng Đường OSRM (km)"].sum())
    fill_avg = _pct(routes_df["Tổng Tải (kg)"].sum(), routes_df["Sức Chứa Xe (kg)"].sum())

    rental_cost = float(rental_summary.get("rental_total_cost", 0.0))
    oversized_rev = float(rental_summary.get("oversized_rev", 0.0))
    oversized_cod = float(rental_summary.get("oversized_cod", 0.0))

    grand_rev = fleet_rev + oversized_rev
    grand_cost = fleet_cost + rental_cost
    grand_profit = grand_rev - grand_cost
    grand_cod = fleet_cod + oversized_cod
    total_delivered = len(stops_df) + int(rental_summary.get("oversized_orders", 0))

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("Tổng Đơn Hoàn Thành", f"{total_delivered:,} đơn", delta=f"Chưa xếp: {len(res['unassigned'])} đơn", delta_color="off")
    f2.metric("Đội Xe Nội Bộ", f"{routes_df['Mã Xe'].nunique()} xe / {len(routes_df)} chuyến", delta=f"Lấp đầy TB: {fill_avg:.1f}%", delta_color="off")
    f3.metric("Tổng Doanh Thu Cước", f"{grand_rev:,.0f} đ", delta=f"COD thu hộ: {grand_cod:,.0f} đ", delta_color="off")
    f4.metric("TỔNG CHI PHÍ VẬN TẢI", f"{grand_cost:,.0f} đ", delta=f"Nội bộ: {fleet_cost:,.0f}đ | Thuê ngoài: {rental_cost:,.0f}đ", delta_color="off")
    f5.metric("LỢI NHUẬN RÒNG CHỐT", f"{grand_profit:,.0f} đ", delta=f"Biên LN: {_pct(grand_profit, grand_rev):.1f}%")

    final_breakdown_df = pd.DataFrame([
        {
            "Hạng Mục Vận Hành": "1. Đội Xe Nội Bộ (Xe máy / Xe Van)",
            "Số Lượng & Quy Mô": f"{routes_df['Mã Xe'].nunique()} xe ({len(routes_df)} chuyến · {fleet_km:,.1f} km · {len(stops_df)} đơn)",
            "Fixed Cost / Thuê Xe": f"{fleet_fc:,.0f} đ",
            "Chi Phí Tài Xế": "Đã tính trong định biên",
            "Variable Cost (Nhiên liệu/km)": f"{fleet_vc:,.0f} đ",
            "Tổng Chi Phí": f"{fleet_cost:,.0f} đ",
            "Doanh Thu Cước": f"{fleet_rev:,.0f} đ",
            "Lợi Nhuận": f"{fleet_rev - fleet_cost:,.0f} đ",
        },
        {
            "Hạng Mục Vận Hành": f"2. Thuê Xe Tải Ngoài ({rental_summary.get('vendor', 'Không phát sinh')})",
            "Số Lượng & Quy Mô": (
                f"{rental_summary.get('num_rented', 0)} {rental_summary.get('truck_type', 'xe')} ({rental_summary.get('oversized_orders', 0)} đơn siêu trường · {rental_summary.get('oversized_wt', 0):,.1f} kg)"
                if rental_summary.get("has_oversized") else "0 xe"
            ),
            "Fixed Cost / Thuê Xe": f"{rental_summary.get('fc_total', 0.0):,.0f} đ",
            "Chi Phí Tài Xế": f"{rental_summary.get('driver_total', 0.0):,.0f} đ",
            "Variable Cost (Nhiên liệu/km)": f"{rental_summary.get('vc_total', 0.0):,.0f} đ",
            "Tổng Chi Phí": f"{rental_cost:,.0f} đ",
            "Doanh Thu Cước": f"{oversized_rev:,.0f} đ",
            "Lợi Nhuận": f"{oversized_rev - rental_cost:,.0f} đ",
        },
        {
            "Hạng Mục Vận Hành": "TỔNG CỘNG TOÀN BỘ CHIẾN DỊCH",
            "Số Lượng & Quy Mô": f"{total_delivered} đơn giao thành công ({view.get('day_info', '')})",
            "Fixed Cost / Thuê Xe": f"{fleet_fc + rental_summary.get('fc_total', 0.0):,.0f} đ",
            "Chi Phí Tài Xế": f"{rental_summary.get('driver_total', 0.0):,.0f} đ",
            "Variable Cost (Nhiên liệu/km)": f"{fleet_vc + rental_summary.get('vc_total', 0.0):,.0f} đ",
            "Tổng Chi Phí": f"{grand_cost:,.0f} đ",
            "Doanh Thu Cước": f"{grand_rev:,.0f} đ",
            "Lợi Nhuận": f"{grand_profit:,.0f} đ",
        },
    ])
    st.dataframe(final_breakdown_df, use_container_width=True, hide_index=True)

    col_btn_dl, col_btn_cel = st.columns([3, 1])
    with col_btn_dl:
        st.download_button(
            label="⬇️ Tải Toàn Bộ Kế Hoạch Định Tuyến & Chốt Chi Phí (ROUTING_PLAN_FINAL.xlsx)",
            data=_build_hierarchical_excel(
                view["batch_summary"], view["cluster_summary"],
                res["routes"], res["stops"], view.get("oversized_orders", []),
            ),
            file_name="ROUTING_PLAN_FINAL.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with col_btn_cel:
        if st.button("🎈 Chốt Phương Án", use_container_width=True):
            st.balloons()


def render_routing_engine_tab():
    st.header("🚛 Module 3: Phân Cụm Pie-Cake (K-Medoids) & Tối Ưu Định Tuyến OR-Tools")
    st.caption("⚡ *Phân cụm Pie-Cake theo công suất đơn (60 đơn/xe máy, 120 đơn/xe van) ➔ Tự động gom lại các tuyến ít đơn (≤ 20 đơn) & đơn rớt để chạy Vòng 2 không giới hạn cụm ➔ Thuê xe tải ngoài cho đơn siêu trường & Chốt tổng chi phí.*")

    data = _load_inputs()
    if data is None:
        return
    df_wh, df_ord, df_big, df_veh, limit = data

    pr_cfg = st.session_state.get("pre_routing_config", {})
    cfg = _render_config(pr_cfg, df_ord, df_veh)

    if st.button("🚀 Chạy Phân Cụm Pie-Cake, Gom Tuyến Vòng 2 & Tối Ưu", type="primary", use_container_width=True):
        try:
            _run_routing(df_wh, df_ord, df_veh, df_big, cfg, pr_cfg)
        except requests.exceptions.RequestException as net_err:
            st.error(f"🌐 Lỗi kết nối tới máy chủ OSRM: {net_err}")
            return
        except Exception as e:
            st.error(f"❌ Lỗi xử lý định tuyến: {e}")
            return

    _render_results()
