# -*- coding: utf-8 -*-
import math
import numpy as np
from ortools.constraint_solver import routing_enums_pb2, pywrapcp


def _check_route_feasible(ord_seq: list[int], orders: list[dict], dist_mat: np.ndarray, veh: dict, cfg: dict) -> bool:
    """Kiểm tra nhanh tải trọng, thể tích, số đơn, MAX_DISTANCE và quỹ thời gian trong ngày."""
    if len(ord_seq) > veh["MAX_ORDERS"]:
        return False
    tot_w = sum(orders[i]["TOTAL_WEIGHT_KG"] for i in ord_seq)
    if tot_w > veh["MAX_WEIGHT_KG"]:
        return False
    tot_v = sum(orders[i]["TOTAL_VOLUME_M3"] for i in ord_seq)
    if tot_v > veh["MAX_VOLUME_M3"]:
        return False

    prev = 0
    km = 0.0
    for i in ord_seq:
        km += float(dist_mat[prev, i + 1])
        prev = i + 1
    km += float(dist_mat[prev, 0])

    if km > veh["MAX_DISTANCE"]:
        return False

    run_mins = (km / veh["EFF_SPEED_KMH"]) * 60.0 + len(ord_seq) * cfg["service_mins"]
    return run_mins <= veh["AVAIL_MINS"]


def solve_nearest_neighbor(orders: list[dict], dist_mat: np.ndarray, vehicles: list[dict], cfg: dict) -> list[dict]:
    """1. Nearest Neighbor: Ưu tiên đơn hỏa tốc trước, luôn chọn điểm gần nhất thỏa ràng buộc."""
    n = len(orders)
    unvisited = set(range(n))
    routes = []

    for v_idx, veh in enumerate(vehicles):
        if not unvisited or veh["AVAIL_MINS"] <= 15:
            continue
        seq, curr = [], 0
        while unvisited:
            urgent_pool = [i for i in unvisited if orders[i].get("HOA_TOC")]
            pool = urgent_pool if urgent_pool else list(unvisited)
            candidates = sorted(pool, key=lambda i: float(dist_mat[curr, i + 1]))

            picked = None
            for cand in candidates:
                if _check_route_feasible(seq + [cand], orders, dist_mat, veh, cfg):
                    picked = cand
                    break
            if picked is None:
                break
            seq.append(picked)
            unvisited.remove(picked)
            curr = picked + 1

        if seq:
            routes.append({"veh_idx": v_idx, "order_indices": seq})
    return routes


def solve_ortools(orders: list[dict], dist_mat: np.ndarray, vehicles: list[dict], cfg: dict) -> list[dict]:
    """2. OR-Tools Guided Local Search với time_limit cố định."""
    num_ord, num_veh = len(orders), len(vehicles)
    if num_ord == 0 or num_veh == 0:
        return []

    total_nodes = 1 + num_ord
    manager = pywrapcp.RoutingIndexManager(total_nodes, num_veh, 0)
    routing = pywrapcp.RoutingModel(manager)

    def reg_transit(mat_int64):
        m = mat_int64.tolist()
        return routing.RegisterTransitCallback(lambda f, t: m[manager.IndexToNode(f)][manager.IndexToNode(t)])

    def add_cap(name, demands, caps):
        cb = routing.RegisterUnaryTransitCallback(lambda i: demands[manager.IndexToNode(i)])
        routing.AddDimensionWithVehicleCapacity(cb, 0, caps, True, name)

    cost_cbs = {}
    for v_idx, v in enumerate(vehicles):
        vc = max(1.0, v["VARIABLE_COST"])
        if vc not in cost_cbs:
            cost_cbs[vc] = reg_transit(np.rint(dist_mat * vc).astype(np.int64))
        routing.SetArcCostEvaluatorOfVehicle(cost_cbs[vc], v_idx)
        routing.SetFixedCostOfVehicle(int(round(v["EFF_FIXED_COST"] + cfg["fill_penalty"] * v["MAX_WEIGHT_KG"])), v_idx)

    add_cap("Weight", [0] + [int(round(o["TOTAL_WEIGHT_KG"] * 1000)) for o in orders],
            [max(1, int(round(v["MAX_WEIGHT_KG"] * 1000))) for v in vehicles])
    add_cap("Vol", [0] + [int(round(o["TOTAL_VOLUME_M3"] * 10000)) for o in orders],
            [max(1, int(round(v["MAX_VOLUME_M3"] * 10000))) for v in vehicles])
    add_cap("OrdCnt", [0] + [1] * num_ord, [int(v["MAX_ORDERS"]) for v in vehicles])

    routing.AddDimensionWithVehicleCapacity(
        reg_transit(np.rint(dist_mat * 1000).astype(np.int64)), 0,
        [max(1000, int(round(v["MAX_DISTANCE"] * 1000))) for v in vehicles], True, "Dist"
    )

    time_cbs, avail_secs = [], []
    srv_sec = math.ceil(cfg["service_mins"] * 60)
    for v in vehicles:
        sec_mat = np.ceil(dist_mat / max(8.0, v["EFF_SPEED_KMH"]) * 3600.0).astype(np.int64)
        sec_mat[1:, :] += srv_sec
        time_cbs.append(reg_transit(sec_mat))
        avail_secs.append(max(0, int(v["AVAIL_MINS"] * 60)))

    routing.AddDimensionWithVehicleTransitAndCapacity(time_cbs, 0, avail_secs, True, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    for i, o in enumerate(orders):
        idx = manager.NodeToIndex(1 + i)
        is_urg = bool(o.get("HOA_TOC", False))
        routing.AddDisjunction([idx], 100_000_000_000 if is_urg else 10_000_000_000)
        if is_urg:
            time_dim.SetCumulVarSoftUpperBound(idx, 0, 20)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(int(cfg["time_limit_sec"]))

    sol = routing.SolveWithParameters(params)
    if not sol:
        return []

    routes = []
    for v_idx in range(num_veh):
        idx = routing.Start(v_idx)
        seq = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node > 0:
                seq.append(node - 1)
            idx = sol.Value(routing.NextVar(idx))
        if seq:
            routes.append({"veh_idx": v_idx, "order_indices": seq})
    return routes
