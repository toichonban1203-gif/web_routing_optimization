# -*- coding: utf-8 -*-
import gc
import io
import numpy as np
import requests
import pandas as pd
import streamlit as st
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
from modules.utils_master import parse_num, free_memory, to_float_series

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
MAX_NODES_LIMIT = 150  # Giới hạn an toàn chống tràn RAM & timeout OSRM

# ============================================================================
# 🛡️ 1. VALIDATION & LÀM SẠCH ĐẦU VÀO CHỐNG CRASH
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str, keep_cols: list) -> pd.DataFrame:
    """Lọc tọa độ hợp lệ (trong lãnh thổ VN) và loại bỏ dòng lỗi/rỗng.
    Chỉ giữ các cột routing cần (keep_cols) để không nhân bản cả bảng 16 cột."""
    clean = df.reindex(columns=keep_cols)
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[(clean["LAT"].between(8.0, 24.5)) & (clean["LNG"].between(102.0, 110.0))]
    clean[id_col] = clean[id_col].astype(str).str.strip()
    return clean[clean[id_col] != ""].drop_duplicates(subset=[id_col]).reset_index(drop=True)

def _match_node_traffic_factor(location_str: str, ward_factors: list) -> float:
    """Ánh xạ hệ số tắc đường K_i của điểm i.
    ward_factors = [(tên phường viết thường, hệ số của khung giờ đang chọn)] - chỉ 1 cột thay vì cả 28 cột/phường."""
    if not ward_factors or not location_str:
        return 1.0
    loc_low = str(location_str).lower()
    for ward, val in ward_factors:
        if ward and ward in loc_low:
            return val
    return round(sum(v for _, v in ward_factors) / len(ward_factors), 2)

# ============================================================================
# ⚡ 2. OSRM & SIGNATURE ENGINE (CÓ @st.cache_data CHỐNG TRÀN RAM)
# ============================================================================
@st.cache_data(ttl=1800, max_entries=3, show_spinner=False)
def fetch_osrm_matrix_cached(coords_tuple: tuple[tuple[float, float], ...], chunk_size: int = 45) -> np.ndarray:
    """
    Gọi OSRM Table API có cache RAM (tối đa 3 phiên, tự hủy sau 30 phút).
    Tự động chia lô (chunking) và bắt lỗi mạng an toàn.
    Trả về ndarray float64 (n×n): nhỏ hơn ~4 lần so với list-of-list các float Python.
    """
    n = len(coords_tuple)
    dist_km = np.zeros((n, n), dtype=np.float64)
    coords_str_list = [f"{lng:.6f},{lat:.6f}" for lat, lng in coords_tuple]

    with requests.Session() as session:  # tự đóng kết nối khi xong
        for s_start in range(0, n, chunk_size):
            s_end = min(s_start + chunk_size, n)
            for d_start in range(0, n, chunk_size):
                d_end = min(d_start + chunk_size, n)

                local_idx = list(range(s_start, s_end)) + [i for i in range(d_start, d_end) if not (s_start <= i < s_end)]
                pos = {node: k for k, node in enumerate(local_idx)}  # tra vị trí O(1) thay vì list.index O(n)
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

                # None (không có đường) -> NaN; NaN hoặc âm -> 9999.0 như logic cũ
                block = np.array(data["distances"], dtype=np.float64) / 1000.0
                block = np.where(np.isfinite(block) & (block >= 0), np.round(block, 3), 9999.0)
                dist_km[s_start:s_end, d_start:d_end] = block
                del data, block, resp  # giải phóng JSON của lô vừa xử lý

    np.fill_diagonal(dist_km, 0.0)
    return dist_km

def _solve_vrp(wh_records, ord_records, veh_records, raw_dist_km, adj_dist_km, time_limit_sec) -> dict:
    """Thân hàm giải OR-Tools. Tách riêng để toàn bộ biến cục bộ (model, ma trận chi phí, callback)
    được giải phóng ngay khi hàm kết thúc."""
    num_wh, num_ord, num_veh = len(wh_records), len(ord_records), len(veh_records)
    total_nodes = num_wh + num_ord

    raw_dist_km = np.asarray(raw_dist_km, dtype=np.float64)
    adj_dist_km = np.asarray(adj_dist_km, dtype=np.float64)

    starts = [v % num_wh for v in range(num_veh)]
    ends = [v % num_wh for v in range(num_veh)]

    manager = pywrapcp.RoutingIndexManager(total_nodes, num_veh, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    # 1. Chi phí cung đường (Fixed Cost + Variable Cost * D'_ij)
    #    Các xe CÙNG VARIABLE_COST dùng chung 1 callback + 1 ma trận chi phí số nguyên
    #    (np.rint = làm tròn half-even giống round() của Python nên kết quả không đổi).
    cost_cb_by_var = {}
    for v_idx, veh in enumerate(veh_records):
        vc = max(1.0, float(veh["VARIABLE_COST"]))
        fc = max(0, int(round(float(veh["FIXED_COST"]))))

        if vc not in cost_cb_by_var:
            cost_mat = np.rint(adj_dist_km * vc).astype(np.int64).tolist()
            cost_cb_by_var[vc] = routing.RegisterTransitCallback(
                lambda f_i, t_i, m=cost_mat: m[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)]
            )
        routing.SetArcCostEvaluatorOfVehicle(cost_cb_by_var[vc], v_idx)
        routing.SetFixedCostOfVehicle(fc, v_idx)

    # 2. Ràng buộc Trọng tải (gram)
    demands_w = [0] * num_wh + [max(0, int(round(float(o["TOTAL_WEIGHT_KG"]) * 1000))) for o in ord_records]
    cap_w = [max(1, int(round(float(v["MAX_WEIGHT_KG"]) * 1000))) for v in veh_records]
    w_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_w[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(w_cb, 0, cap_w, True, "WeightCap")

    # 3. Ràng buộc Thể tích (x10000)
    demands_v = [0] * num_wh + [max(0, int(round(float(o["TOTAL_VOLUME_M3"]) * 10000))) for o in ord_records]
    cap_v = [max(1, int(round(float(v["MAX_VOLUME_M3"]) * 10000))) for v in veh_records]
    v_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_v[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(v_cb, 0, cap_v, True, "VolCap")

    # 4. Ràng buộc Quãng đường tối đa (mét - tính trên OSRM thực tế)
    dist_m = np.rint(raw_dist_km * 1000).astype(np.int64).tolist()
    dist_cb = routing.RegisterTransitCallback(
        lambda f_i, t_i: dist_m[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)]
    )
    max_dists = [max(1000, int(round((float(v["MAX_DISTANCE"]) or 150.0) * 1000))) for v in veh_records]
    routing.AddDimensionWithVehicleCapacity(dist_cb, 0, max_dists, True, "DistLimit")

    # 5. Cho phép bỏ đơn (Penalty lớn) nếu quá tải toàn hạm đội
    for node_idx in range(num_wh, total_nodes):
        routing.AddDisjunction([manager.NodeToIndex(node_idx)], 10_000_000_000)

    # 6. Path Cheapest Arc + Guided Local Search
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
        wh = wh_records[starts[v_idx]]
        route_nodes, tot_raw, tot_adj, tot_w, tot_v, step = [], 0.0, 0.0, 0.0, 0.0, 0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            next_index = solution.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)

            tot_raw += float(raw_dist_km[node, next_node])
            tot_adj += float(adj_dist_km[node, next_node])

            if node < num_wh:
                route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
            else:
                o_idx = node - num_wh
                assigned_set.add(o_idx)
                o = ord_records[o_idx]
                tot_w += float(o["TOTAL_WEIGHT_KG"])
                tot_v += float(o["TOTAL_VOLUME_M3"])
                route_nodes.append(f"📦 {o['ORDER_ID']}")
                step += 1
                stop_details.append({
                    "Mã Xe": veh["ID_VEHICLE"], "Loại Xe": veh["TRUCK"], "Kho Xuất Phát": wh["ID_WAREHOUSE"],
                    "Thứ Tự": step, "Mã Đơn": o["ORDER_ID"], "Khách Hàng": o["CUSTOMER_NAME"],
                    "Địa Chỉ": o["LOCATION"], "Tải Trọng (kg)": round(float(o["TOTAL_WEIGHT_KG"]), 2),
                    "Thể Tích (m³)": round(float(o["TOTAL_VOLUME_M3"]), 3)
                })
            index = next_index

        route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
        total_cost = float(veh["FIXED_COST"]) + tot_adj * float(veh["VARIABLE_COST"])

        routes_summary.append({
            "Mã Xe": veh["ID_VEHICLE"], "Loại Xe": veh["TRUCK"], "Kho Xuất Phát": wh["NAME"],
            "Số Điểm": step, "Lộ Trình": " ➔ ".join(route_nodes),
            "Quãng Đường OSRM (km)": round(tot_raw, 2),
            "Quãng Đường Quy Đổi Tắc Đường (km)": round(tot_adj, 2),
            "Tải Trọng (kg)": f"{tot_w:,.1f} / {float(veh['MAX_WEIGHT_KG']):,.0f}",
            "Thể Tích (m³)": f"{tot_v:,.2f} / {float(veh['MAX_VOLUME_M3']):,.1f}",
            "Chi Phí Dự Kiến (VNĐ)": round(total_cost, 0)
        })

    unassigned = [ord_records[i]["ORDER_ID"] for i in range(num_ord) if i not in assigned_set]
    return {"ok": True, "routes": routes_summary, "stops": stop_details, "unassigned": unassigned}

@st.cache_data(ttl=1800, max_entries=3, show_spinner=False)
def solve_vrp_cached(
    wh_records: tuple,
    ord_records: tuple,
    veh_records: tuple,
    raw_dist_km: np.ndarray,
    adj_dist_km: np.ndarray,
    time_limit_sec: int
) -> dict:
    """
    Giải OR-Tools Multi-Depot Heterogeneous CVRP + Guided Local Search
    (cache tối đa 3 kết quả/30 phút; model C++ được giải phóng + gc.collect() ngay sau khi giải xong).
    """
    try:
        return _solve_vrp(wh_records, ord_records, veh_records, raw_dist_km, adj_dist_km, time_limit_sec)
    finally:
        gc.collect()  # trả RAM model OR-Tools & ma trận chi phí tạm

@st.cache_data(max_entries=2, ttl=600, show_spinner=False)
def _build_plan_excel(routes: list, stops: list, adj_mat: np.ndarray, raw_mat: np.ndarray, node_ids: tuple) -> bytes:
    """Ghi ROUTING_PLAN.xlsx 1 lần/kết quả (cache), DataFrame ma trận chỉ tồn tại tạm trong hàm."""
    ids = list(node_ids)
    with io.BytesIO() as buf:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            pd.DataFrame(routes).to_excel(writer, sheet_name="TONG_HOP_TUYEN", index=False)
            pd.DataFrame(stops).to_excel(writer, sheet_name="CHI_TIET_DIEM_GIAO", index=False)
            pd.DataFrame(adj_mat, index=ids, columns=ids).to_excel(writer, sheet_name="MA_TRAN_K_IJ")
            pd.DataFrame(raw_mat, index=ids, columns=ids).to_excel(writer, sheet_name="MA_TRAN_OSRM_GOC")
        return buf.getvalue()

# ============================================================================
# 🖥️ 3. GIAO DIỆN MODULE 3: ROUTING & DISPATCH ENGINE
# ============================================================================
def render_routing_engine_tab():
    st.header("🚛 Module 3: OSRM + OR-Tools Routing Engine")
    st.caption("⚡ *Gom đơn Full Flexible ➔ Quét OSRM đường bộ × Hệ số K_ij = (K_i + K_j)/2 ➔ Tối ưu đa kho & đội xe bằng OR-Tools.*")

    # 1. Rào chắn kiểm tra dữ liệu đầu vào
    missing = [
        lbl for key, lbl in [("fleet_final_df", "Hạm đội xe"), ("wh_final_df", "Danh sách kho"), ("ord_final_df", "Danh sách đơn hàng")]
        if key not in st.session_state or st.session_state[key].empty
    ]
    if missing:
        st.error("⛔ Thiếu dữ liệu đầu vào từ Tab 1: **" + ", ".join(missing) + "**.")
        return

    df_wh = _sanitize_geo_df(st.session_state["wh_final_df"], "ID_WAREHOUSE", ["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG"])
    df_ord = _sanitize_geo_df(
        st.session_state["ord_final_df"], "ORDER_ID",
        ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3", "LAT", "LNG"]
    )
    veh_cols = ["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]
    df_veh = st.session_state["fleet_final_df"].reindex(columns=veh_cols)  # chỉ 7 cột cần, không copy cả bảng

    # Lọc xe hợp lệ (tải trọng & thể tích > 0)
    for num_col in ["MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST"]:
        df_veh[num_col] = to_float_series(df_veh[num_col])
    df_veh["MAX_DISTANCE"] = df_veh["MAX_DISTANCE"].apply(lambda x: parse_num(x) or 150.0)
    df_veh = df_veh[(df_veh["MAX_WEIGHT_KG"] > 0) & (df_veh["MAX_VOLUME_M3"] > 0)].reset_index(drop=True)

    if df_wh.empty or df_ord.empty or df_veh.empty:
        st.error("⛔ Dữ liệu Kho, Đơn hàng (có tọa độ VN) hoặc Xe hợp lệ đang trống. Vui lòng kiểm tra lại Tab 1!")
        return

    if len(df_wh) + len(df_ord) > MAX_NODES_LIMIT:
        st.error(f"⛔ Tổng số điểm ({len(df_wh) + len(df_ord)}) vượt quá giới hạn an toàn ({MAX_NODES_LIMIT} điểm) để tránh tràn RAM.")
        return

    # 2. Tham số chạy mô phỏng
    c1, c2, c3 = st.columns([2, 2, 1.5])
    day_opt = c1.selectbox("📅 Ngày mô phỏng tắc đường:", ["T2", "T3", "T4", "T5", "T6", "T7", "CN"], key="m3_day")
    ca_opt = c2.selectbox("🚦 Khung giao thông áp dụng:", ["CA1", "CA2", "CA3", "CA4"], key="m3_ca")
    time_limit = c3.number_input("⏱️ Thời gian giải OR-Tools (giây):", min_value=2, max_value=45, value=8, key="m3_tlim")
    time_col = f"{day_opt}_{ca_opt}"

    if st.button("🚀 Quét Ma Trận OSRM & Chạy Tối Ưu OR-Tools", type="primary", use_container_width=True):
        with st.spinner("Đang lấy khoảng cách thực tế OSRM, tính K_ij = (K_i + K_j)/2 và tối ưu OR-Tools..."):
            try:
                nodes_df = pd.concat([
                    df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"}),
                    df_ord[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})
                ], ignore_index=True)

                # Chuyển sang tuple bất biến để hash cache cực nhẹ
                coords_tuple = tuple(zip(nodes_df["LAT"].round(6), nodes_df["LNG"].round(6)))
                raw_mat = fetch_osrm_matrix_cached(coords_tuple)  # ndarray float64 (n×n)
                del coords_tuple

                # Chỉ giữ hệ số của ĐÚNG khung giờ đang mô phỏng (1 cột thay vì 28 cột/phường)
                traffic_raw = st.session_state.get("pre_routing_config", {}).get("traffic_matrix", [])
                ward_factors = [
                    (str(r.get("WARD", "")).strip().lower(), max(1.0, float(r.get(time_col, 1.0))))
                    for r in traffic_raw
                ]

                k_factors = [_match_node_traffic_factor(loc, ward_factors) for loc in nodes_df["LOCATION"]]
                nodes_df["TRAFFIC_K"] = k_factors
                del ward_factors, traffic_raw

                # D'_ij = D_ij × (K_i + K_j)/2 tính vector hóa bằng numpy (không dựng list-of-list)
                k_arr = np.asarray(k_factors, dtype=np.float64)
                adj_mat = np.round(raw_mat * ((k_arr[:, None] + k_arr[None, :]) / 2.0), 3)
                np.fill_diagonal(adj_mat, 0.0)
                del k_arr, k_factors

                # Đóng gói bản ghi dạng tuple gọn nhẹ đưa vào solver cache
                wh_tup = tuple(df_wh[["ID_WAREHOUSE", "NAME"]].to_dict("records"))
                df_ord_clean = df_ord.assign(
                    TOTAL_WEIGHT_KG=to_float_series(df_ord["TOTAL_WEIGHT_KG"]),
                    TOTAL_VOLUME_M3=to_float_series(df_ord["TOTAL_VOLUME_M3"]),
                )[["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3"]]
                ord_tup = tuple(df_ord_clean.to_dict("records"))
                veh_tup = tuple(df_veh.to_dict("records"))
                del df_ord_clean

                res = solve_vrp_cached(wh_tup, ord_tup, veh_tup, raw_mat, adj_mat, int(time_limit))

                st.session_state["m3_view"] = {
                    "res": res, "nodes_df": nodes_df, "raw_mat": raw_mat, "adj_mat": adj_mat, "total_veh": len(df_veh)
                }
                del wh_tup, ord_tup, veh_tup, raw_mat, adj_mat, nodes_df, res
                free_memory()  # dọn model OR-Tools & dữ liệu tạm ngay sau khi giải xong
            except requests.exceptions.RequestException as net_err:
                st.error(f"🌐 Lỗi kết nối tới máy chủ OSRM (vui lòng thử lại sau vài giây): {net_err}")
                return
            except Exception as e:
                st.error(f"❌ Lỗi xử lý định tuyến: {e}")
                return

    # 3. Hiển thị kết quả
    if "m3_view" in st.session_state:
        view = st.session_state["m3_view"]
        res, nodes_df, raw_mat, adj_mat = view["res"], view["nodes_df"], view["raw_mat"], view["adj_mat"]

        st.divider()
        with st.expander("📐 Xem Ma Trận OSRM Gốc (D_ij) & Quy Đổi Tắc Đường D'_ij = D_ij × (K_i + K_j)/2", expanded=False):
            st.dataframe(nodes_df[["NODE_ID", "LOCATION", "TRAFFIC_K"]], use_container_width=True, hide_index=True)
            # Ma trận n×n chỉ được dựng thành DataFrame khi người dùng bật (st.tabs luôn chạy cả 2 tab mỗi lần rerun)
            if st.checkbox("👁️ Hiển thị ma trận chi tiết (tốn thêm RAM, mặc định tắt)", value=False, key="m3_show_matrices"):
                node_ids = nodes_df["NODE_ID"].tolist()
                t1, t2 = st.tabs(["🚦 Ma trận quy đổi tắc đường D'_ij (km)", "🛣️ Ma trận OSRM gốc D_ij (km)"])
                with t1:
                    st.dataframe(pd.DataFrame(adj_mat, index=node_ids, columns=node_ids), use_container_width=True)
                with t2:
                    st.dataframe(pd.DataFrame(raw_mat, index=node_ids, columns=node_ids), use_container_width=True)

        if not res["ok"] or not res["routes"]:
            st.warning("⚠️ OR-Tools không tìm được phương án phù hợp. Hãy tăng thời gian giải hoặc kiểm tra tải trọng xe!")
            return

        routes_df = pd.DataFrame(res["routes"])
        stops_df = pd.DataFrame(res["stops"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Số Xe Huy Động", f"{len(routes_df)} / {view['total_veh']} xe")
        k2.metric("Quãng Đường OSRM Gốc", f"{routes_df['Quãng Đường OSRM (km)'].sum():,.1f} km")
        k3.metric("Quãng Đường Quy Đổi K_ij", f"{routes_df['Quãng Đường Quy Đổi Tắc Đường (km)'].sum():,.1f} km")
        k4.metric("Tổng Chi Phí Dự Kiến", f"{routes_df['Chi Phí Dự Kiến (VNĐ)'].sum():,.0f} đ")

        if res["unassigned"]:
            st.warning(f"⚠️ Có **{len(res['unassigned'])} đơn** chưa xếp được do vượt sức chứa hạm đội: `{', '.join(res['unassigned'])}`")

        st.markdown("### 🚚 1. Bảng Điều Phối Tuyến Đường Tối Ưu")
        st.dataframe(routes_df, use_container_width=True, hide_index=True)

        st.markdown("### 📋 2. Chi Tiết Thứ Tự Điểm Giao Hàng")
        st.dataframe(stops_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="⬇️ Tải Kết Quả Định Tuyến (ROUTING_PLAN.xlsx)",
            data=_build_plan_excel(res["routes"], res["stops"], adj_mat, raw_mat, tuple(nodes_df["NODE_ID"])),
            file_name="ROUTING_PLAN.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )

        del routes_df, stops_df
