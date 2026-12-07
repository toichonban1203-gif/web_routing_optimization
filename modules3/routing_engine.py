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

OSRM_TABLE_URL = "[http://router.project-osrm.org/table/v1/driving](http://router.project-osrm.org/table/v1/driving)"
MAX_NODES_LIMIT = 150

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

    # 1. Lấy từ bảng batch_ready_mins_map đã tính chuẩn xác tại Tab 2
    ready_map = st.session_state.get("batch_ready_mins_map", {})
    if batch_id in ready_map:
        return max(shift_start_m, int(ready_map[batch_id]))

    # 2. Fallback từ bảng lịch nhập kho (END_TIME + buffer_m)
    sched_df = st.session_state.get("solving_batch_schedule_df")
    if sched_df is not None and not sched_df.empty and "BATCH_ID" in sched_df.columns:
        matched = sched_df[sched_df["BATCH_ID"] == batch_id]
        if not matched.empty and pd.notna(matched.iloc[0]["END_TIME"]):
            t = matched.iloc[0]["END_TIME"]
            if isinstance(t, dt.time):
                return max(shift_start_m, t.hour * 60 + t.minute + buffer_m)

    # 3. Fallback từ chuỗi khung giờ "HH:MM -> HH:MM" (lấy vế sau + buffer_m)
    if batch_window and "➔" in str(batch_window):
        try:
            hh, mm = str(batch_window).split("➔")[1].strip().split(":")[:2]
            return max(shift_start_m, int(hh) * 60 + int(mm) + buffer_m)
        except Exception:
            pass

    return shift_start_m + buffer_m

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
    return f"{veh_id}__{shift_lbl}__{batch_lbl}__{cluster_lbl}"

# ============================================================================
# 🧭 2. THUẬT TOÁN PHÂN CỤM K-MEANS & K-MEDOIDS
# ============================================================================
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
    window_
