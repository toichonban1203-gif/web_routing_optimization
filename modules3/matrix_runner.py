# -*- coding: utf-8 -*-
import gc
import time
import numpy as np
import pandas as pd
import streamlit as st
from modules3.clustering import cluster_hard_admin, cluster_time_poi, cluster_kmedoids_piecake
from modules3.solvers import solve_nearest_neighbor, solve_ortools
from modules3.evaluator import evaluate_solution_routes, compute_method_metrics

NO_CLUSTER_LABEL = "Không phân cụm"
CLUSTER_METHODS = ["Gán cứng", "Theo thời gian", "K-Medoids"]
ALL_CLUSTER_OPTIONS = [NO_CLUSTER_LABEL, *CLUSTER_METHODS]
ROUTING_METHODS = ["Nearest Neighbor", "OR-Tools"]
VALID_COMBO_KEYS = {f"{c} × {r}" for c in ALL_CLUSTER_OPTIONS for r in ROUTING_METHODS}

SLIM_ROUTE_COLS = [
    "Mã Chuyến", "Mẻ", "Cụm", "Mã Xe", "Loại Xe",
    "Giờ Xuất", "Giờ Về", "Số Điểm", "Quãng Đường (km)",
    "Tải (kg)", "Thể Tích (m³)", "Doanh Thu (VNĐ)", "Tổng Chi Phí (VNĐ)", "Lợi Nhuận (VNĐ)"
]
SLIM_STOP_COLS = [
    "Mã Chuyến", "Mẻ", "Cụm", "Mã Xe", "Thứ Tự", "Mã Đơn", "Hỏa Tốc", "Nhóm POI",
    "Khách Hàng", "Địa Chỉ", "LAT", "LNG", "Giờ Đến", "Giờ Rời",
    "Đạt Giờ HC", "Đạt Giờ Vàng", "Tải Trọng (kg)", "Thể Tích (m³)", "Phí Ship (VNĐ)", "Tiền COD (VNĐ)"
]


def run_single_combination(
    c_method: str,
    r_method: str,
    df_ord: pd.DataFrame,
    full_dist_mat: np.ndarray,
    wh_lat: float,
    wh_lng: float,
    vehicles_base: list[dict],
    cfg: dict,
    total_uploaded: int,
) -> dict:
    """Chạy 1 tổ hợp (Có/Không phân cụm × Phân tuyến) trên đội xe nội bộ."""
    t0 = time.perf_counter()
    combo_name = f"{c_method} × {r_method}"
    ord_id_to_mat_idx = {oid: idx + 1 for idx, oid in enumerate(df_ord["ORDER_ID"])}

    all_routes, all_stops, unassigned_ids = [], [], []
    veh_free_min = {v["ID_VEHICLE"]: 0.0 for v in vehicles_base}
    fc_charged = set()

    avg_order_cap = float(np.mean([v["MAX_ORDERS"] for v in vehicles_base])) if vehicles_base else 60.0

    for batch_name, df_batch in df_ord.groupby("BATCH", sort=False):
        df_batch = df_batch.reset_index(drop=True)
        depart_min = float(df_batch["READY_MIN"].iloc[0])

        if c_method == NO_CLUSTER_LABEL:
            c_labels = ["Toàn bộ khu vực (Không phân cụm)"] * len(df_batch)
        elif c_method == "Gán cứng":
            c_labels = cluster_hard_admin(df_batch, cfg.get("district_map", {}))
        elif c_method == "Theo thời gian":
            c_labels = cluster_time_poi(df_batch)
        else:
            b_mat_idx = [ord_id_to_mat_idx[oid] for oid in df_batch["ORDER_ID"]]
            b_road = full_dist_mat[np.ix_(b_mat_idx, b_mat_idx)]
            c_labels = cluster_kmedoids_piecake(
                df_batch, b_road, wh_lat, wh_lng, avg_order_cap,
                angle_weight=cfg.get("angle_weight", 0.65), seed=cfg.get("seed", 42)
            )
            del b_road

        df_batch["CLUSTER_LABEL"] = c_labels

        for cl_name, df_cl in df_batch.groupby("CLUSTER_LABEL", sort=False):
            cl_orders = df_cl.to_dict("records")
            sub_idx = [0] + [ord_id_to_mat_idx[o["ORDER_ID"]] for o in cl_orders]
            sub_mat = full_dist_mat[np.ix_(sub_idx, sub_idx)]

            cur_vehs = []
            for v in vehicles_base:
                vid = v["ID_VEHICLE"]
                avail_m = max(0.0, cfg["biz_end_min"] - max(depart_min, veh_free_min[vid]))
                eff_fc = 0.0 if (cfg["fc_once_per_day"] and f"{vid}__DAY" in fc_charged) else v["FIXED_COST"]
                cur_vehs.append({**v, "AVAIL_MINS": avail_m, "EFF_FIXED_COST": eff_fc})

            if r_method == "Nearest Neighbor":
                raw_routes = solve_nearest_neighbor(cl_orders, sub_mat, cur_vehs, cfg)
            else:
                raw_routes = solve_ortools(cl_orders, sub_mat, cur_vehs, cfg)

            r_eval, s_eval, assigned_set = evaluate_solution_routes(
                raw_routes, cl_orders, sub_mat, cur_vehs, depart_min, cfg,
                str(cl_name), str(batch_name), veh_free_min, fc_charged
            )
            all_routes.extend(r_eval)
            all_stops.extend(s_eval)

            for i, o in enumerate(cl_orders):
                if i not in assigned_set:
                    unassigned_ids.append(o["ORDER_ID"])
            del sub_mat

    solve_sec = time.perf_counter() - t0
    metrics = compute_method_metrics(
        combo_name, c_method, r_method, total_uploaded, len(df_ord),
        all_routes, all_stops, len(unassigned_ids), solve_sec
    )

    slim_routes = pd.DataFrame(all_routes).reindex(columns=SLIM_ROUTE_COLS).to_dict("records") if all_routes else []
    slim_stops = pd.DataFrame(all_stops).reindex(columns=SLIM_STOP_COLS).to_dict("records") if all_stops else []

    del all_routes, all_stops
    gc.collect()

    return {
        "metrics": metrics,
        "routes": slim_routes,
        "stops": slim_stops,
        "unassigned_ids": unassigned_ids,
    }


def run_methods_matrix(
    df_ord: pd.DataFrame,
    full_dist_mat: np.ndarray,
    wh_lat: float,
    wh_lng: float,
    vehicles_base: list[dict],
    cfg: dict,
    total_uploaded: int,
    combos_to_run: list[tuple[str, str]],
) -> dict:
    """Chạy danh sách tổ hợp được chọn (2 tổ hợp nếu Không phân cụm, 6 tổ hợp nếu Có phân cụm)."""
    raw_store = st.session_state.get("matrix_6_results", {})
    store = {k: v for k, v in raw_store.items() if k in VALID_COMBO_KEYS}
    st.session_state["matrix_6_results"] = store

    prog = st.progress(0.0)
    stat = st.empty()
    for idx, (c_m, r_m) in enumerate(combos_to_run, start=1):
        key = f"{c_m} × {r_m}"
        stat.info(f"⚙️ [{idx}/{len(combos_to_run)}] Đang chạy phương án: **{key}**...")
        store[key] = run_single_combination(
            c_m, r_m, df_ord, full_dist_mat, wh_lat, wh_lng, vehicles_base, cfg, total_uploaded
        )
        prog.progress(idx / len(combos_to_run))

    stat.empty()
    prog.empty()
    gc.collect()
    return store


def compute_weighted_ranking(summary_df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Chuẩn hóa Min-Max từng chỉ số và xếp hạng cho Bảng 4."""
    if summary_df.empty:
        return summary_df
    df = summary_df.copy()

    def norm(col: str, higher_is_better: bool = True) -> pd.Series:
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        span = float(s.max() - s.min())
        if span <= 1e-9:
            return pd.Series(1.0, index=df.index)
        return (s - s.min()) / span if higher_is_better else (s.max() - s) / span

    score = (
        weights.get("profit", 0.30) * norm("Lợi Nhuận (VNĐ)", True)
        + weights.get("csl", 0.30) * norm("CSL Score", True)
        + weights.get("km", 0.20) * norm("Tổng Km", False)
        + weights.get("fill", 0.20) * norm("Lấp Đầy Tải (%)", True)
    )
    df["Điểm KPI"] = (score * 100.0).round(1)
    df["Hạng"] = df["Điểm KPI"].rank(ascending=False, method="min").astype(int)
    return df.sort_values(["Hạng", "Lợi Nhuận (VNĐ)"], ascending=[True, False]).reset_index(drop=True)
