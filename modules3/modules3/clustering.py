# -*- coding: utf-8 -*-
import math
import numpy as np
import pandas as pd

# Bộ từ khóa nhận diện nhóm địa điểm theo khung giờ đặc thù (POI Time-Window)
POI_ADMIN_KWS = (
    "trường", "đại học", "học viện", "tiểu học", "thcs", "thpt", "mầm non",
    "bệnh viện", "phòng khám", "trạm y tế", "ubnd", "sở ", "bộ ", "cục ",
    "công ty", "tòa nhà", "văn phòng", "kcn", "khu công nghiệp", "ngân hàng"
)
POI_HOME_KWS = (
    "ngõ", "ngách", "hẻm", "kiệt", "tập thể", "chung cư", "căn hộ",
    "ct1", "ct2", "ct3", "hh", "thôn", "xóm", "nhà riêng", "khu dân cư"
)

def classify_poi_time_group(location: str, note: str = "") -> str:
    """Phân loại hành vi nhận hàng theo giờ: HC_NE_TRUA | NHA_DAN | LINH_HOAT."""
    txt = f"{location or ''} {note or ''}".lower()
    if any(k in txt for k in POI_ADMIN_KWS):
        return "HC_NE_TRUA"   # 08:30-11:30 & 13:30-16:30 (né trưa)
    if any(k in txt for k in POI_HOME_KWS):
        return "NHA_DAN"      # Ưu tiên sát trưa 11:00-13:30 & chiều 16:30-18:30
    return "LINH_HOAT"        # Giao tự do cả ngày


def cluster_hard_admin(df_ord: pd.DataFrame, district_map: dict, centroids: dict | None = None) -> pd.Series:
    """
    1. Gán cứng theo Quận/Huyện. Địa chỉ không khớp sẽ gán về tâm cụm gần nhất.
    district_map: {'hoàn kiếm': 'Cụm Trung Tâm', 'cầu giấy': 'Cụm Tây', ...}
    """
    labels = []
    unmatched_idx = []
    for idx, loc in enumerate(df_ord["LOCATION"].fillna("").astype(str)):
        loc_low = loc.lower()
        matched = next((grp for kw, grp in district_map.items() if kw and kw in loc_low), None)
        labels.append(matched)
        if matched is None:
            unmatched_idx.append(idx)

    res = pd.Series(labels, index=df_ord.index, dtype="object")
    if unmatched_idx:
        # Tính tâm các cụm đã khớp nếu chưa truyền sẵn
        if not centroids:
            valid = df_ord[res.notna()]
            if not valid.empty:
                centroids = {
                    grp: (float(g["LAT"].mean()), float(g["LNG"].mean()))
                    for grp, g in valid.groupby(res[res.notna()])
                }
        if centroids:
            c_names = list(centroids.keys())
            c_xy = np.array([centroids[k] for k in c_names], dtype=np.float64)
            u_xy = df_ord.iloc[unmatched_idx][["LAT", "LNG"]].to_numpy(dtype=np.float64)
            nearest = np.argmin(np.sum((u_xy[:, None, :] - c_xy[None, :, :]) ** 2, axis=2), axis=1)
            for pos, c_i in zip(unmatched_idx, nearest):
                res.iloc[pos] = c_names[int(c_i)]
        else:
            res = res.fillna("Cụm Chung")
    return res


def cluster_time_poi(df_ord: pd.DataFrame) -> pd.Series:
    """2. Phân cụm theo khung giờ vàng của đặc thù địa điểm (POI)."""
    mapping = {
        "HC_NE_TRUA": "Nhóm 1: Cơ quan/Trường/Viện (Né trưa)",
        "NHA_DAN":    "Nhóm 2: Nhà dân/Chung cư (Ưu tiên trưa & chiều)",
        "LINH_HOAT":  "Nhóm 3: Cửa hàng/Linh hoạt",
    }
    groups = [
        classify_poi_time_group(loc, note)
        for loc, note in zip(df_ord["LOCATION"], df_ord.get("DELIVERY_NOTE", pd.Series("", index=df_ord.index)))
    ]
    return pd.Series([mapping[g] for g in groups], index=df_ord.index, dtype="object")


def cluster_kmedoids_piecake(
    df_ord: pd.DataFrame,
    road_mat: np.ndarray,
    wh_lat: float,
    wh_lng: float,
    avg_veh_order_cap: float,
    angle_weight: float = 0.65,
    seed: int = 42,
) -> pd.Series:
    """3. K-Medoids kết hợp góc phương vị từ tâm kho (Pie-Cake) với seed cố định."""
    n = len(df_ord)
    k = max(1, min(n, math.ceil(n / max(1.0, avg_veh_order_cap))))
    if k <= 1 or n <= 1:
        return pd.Series(["Cụm 1 (Pie-Cake)"] * n, index=df_ord.index, dtype="object")

    lat = df_ord["LAT"].to_numpy(dtype=np.float64)
    lng = df_ord["LNG"].to_numpy(dtype=np.float64)

    road = (road_mat + road_mat.T) * 0.5
    road /= max(float(road.max()), 1e-9)

    theta = np.arctan2((lng - wh_lng) * math.cos(math.radians(wh_lat)), lat - wh_lat)
    diff = np.abs(theta[:, None] - theta[None, :])
    angle = np.minimum(diff, 2.0 * np.pi - diff) / np.pi
    D = (1.0 - angle_weight) * road + angle_weight * angle
    del road, theta, diff, angle

    rng = np.random.default_rng(seed)
    medoids = [int(rng.integers(0, n))]
    for _ in range(1, k):
        min_d = D[:, medoids].min(axis=1)
        s = float(min_d.sum())
        medoids.append(int(rng.choice(n, p=(min_d / s) if s > 0 else np.full(n, 1.0 / n))))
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

    del D
    return pd.Series([f"Cụm {int(c) + 1} (Pie-Cake)" for c in labels], index=df_ord.index, dtype="object")
