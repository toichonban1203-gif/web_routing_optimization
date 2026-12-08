# -*- coding: utf-8 -*-
import io
import pandas as pd
import streamlit as st
from modules.utils_master import parse_num, free_memory

# ============================================================================
# 🛠️ 1. HÀM XỬ LÝ VẬN TỐC CƠ SỞ
# ============================================================================
def _suggest_zone_speeds(weight_kg: float) -> tuple:
    if weight_kg >= 2000:
        return (45.0, 35.0, 50.0, 55.0)
    if weight_kg >= 500:
        return (40.0, 30.0, 45.0, 50.0)
    return (30.0, 25.0, 35.0, 40.0)

@st.cache_data(max_entries=3, ttl=600, show_spinner=False)
def _build_multiheader_excel(df: pd.DataFrame, multi_tuples: list, sheet_name: str) -> bytes:
    """Xuất file Excel tiêu đề 2 tầng trực tiếp trên RAM.
    Có cache (tối đa 3 bản/10 phút) để không ghi lại file sau mỗi lần rerun."""
    export_df = df.copy(deep=False)  # shallow copy: chỉ đổi nhãn cột, không nhân đôi dữ liệu
    export_df.columns = pd.MultiIndex.from_tuples(multi_tuples)
    with io.BytesIO() as buf:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            export_df.to_excel(writer, sheet_name=sheet_name)
        return buf.getvalue()

# ============================================================================
# 🖥️ 2. GIAO DIỆN PRE-ROUTING (ĐÃ TINH GỌN)
# ============================================================================
def render_pre_routing_tab():
    st.header("⚙️ Quy Định Vận Tải & Tham Số Đầu Vào (Pre-Routing)")
    st.caption("🛠️ *Thiết lập ràng buộc lấp đầy xe và vận tốc cơ sở theo khu vực.*")
    st.divider()

    # 1. Đặc thù hàng hóa (Cube Out / Weight Out)
    st.markdown("### 📦 1. Đặc Thù Hàng Hóa (Ràng buộc lấp đầy xe)")
    constraint_mode = st.selectbox(
        "Phương thức ưu tiên lấp đầy phương tiện:",
        options=["Cube Out (Thể tích m³)", "Weight Out (Trọng tải kg)"],
        help="Cube Out: Ưu tiên lấp đầy thể tích trước. Weight Out: Ưu tiên lấp đầy trọng tải trước.",
        key="cfg_constraint_mode"
    )
    st.divider()

    # 2. Ma trận vận tốc cơ sở theo Loại xe × Khu vực
    st.markdown("### 🏎️ 2. Ma Trận Vận Tốc Cơ Sở Theo Loại Xe & Khu Vực")
    st.caption("🚚 *Đồng bộ danh sách xe từ Bước 1 (Fleet Master) — đơn vị: **km/h**.*")

    if "fleet_final_df" in st.session_state and not st.session_state["fleet_final_df"].empty:
        pool_df = st.session_state["fleet_final_df"].reindex(columns=["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3"])  # chỉ 4 cột cần
        st.success(f"✅ Đã đồng bộ **{len(pool_df)} xe** từ hạm đội xe Bước 1.")
    else:
        st.warning("⚠️ Chưa có dữ liệu hạm đội xe từ Bước 1. Đang dùng danh sách xe mẫu.")
        pool_df = pd.DataFrame({
            "ID_VEHICLE":    ["VH02", "VH03", "VH05", "VH09"],
            "TRUCK":         ["Xe 3 Tấn", "Xe 2.5 Tấn", "Xe 800 Kg", "Xe Van 100 Kg"],
            "MAX_WEIGHT_KG": [3000.0, 2500.0, 800.0, 100.0],
            "MAX_VOLUME_M3": [20.0, 15.0, 5.0, 1.0]
        })

    speed_rows = []
    for row in pool_df.to_dict("records"):
        vid = str(row.get("ID_VEHICLE") or "").strip()
        if not vid:
            continue
        w_kg, v_m3 = parse_num(row.get("MAX_WEIGHT_KG")), parse_num(row.get("MAX_VOLUME_M3"))
        s_core, s_art, s_sat, s_sub = _suggest_zone_speeds(w_kg)
        speed_rows.append({
            "ID_VEHICLE": vid, "TRUCK": str(row.get("TRUCK") or "Xe tải tiêu chuẩn").strip(),
            "MAX_WEIGHT_KG": w_kg, "MAX_VOLUME_M3": v_m3,
            "SPD_CORE": s_core, "SPD_ARTERIAL": s_art, "SPD_SATELLITE": s_sat, "SPD_SUBURBAN": s_sub
        })

    edited_speed_df = st.data_editor(
        pd.DataFrame(speed_rows),
        num_rows="fixed",
        use_container_width=True,
        disabled=["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3"],
        column_config={
            "ID_VEHICLE":    st.column_config.TextColumn("🆔 Mã Xe", pinned=True),
            "TRUCK":         st.column_config.TextColumn("🚚 Loại Xe", pinned=True),
            "MAX_WEIGHT_KG": st.column_config.NumberColumn("⚖️ Trọng Tải (kg)", format="%.0f"),
            "MAX_VOLUME_M3": st.column_config.NumberColumn("📦 Thể Tích (m³)", format="%.1f"),
            "SPD_CORE":      st.column_config.NumberColumn("🏙️ Đô thị lõi (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_ARTERIAL":  st.column_config.NumberColumn("🛣️ Gần trục đường lớn (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_SATELLITE": st.column_config.NumberColumn("🏘️ Đô thị vệ tinh (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_SUBURBAN":  st.column_config.NumberColumn("🌾 Ngoại thành (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
        },
        key="fleet_zone_speed_matrix_editor"
    )

    # Xuất Excel DIM_VEHICLE_SPEED.xlsx trực tiếp trên RAM
    spd_tuples = [
        ("", "ID_VEHICLE"), ("", "TRUCK"), ("", "MAX_WEIGHT_KG"), ("", "MAX_VOLUME_M3"),
        ("Vận tốc cơ sở", "Đô thị lõi"), ("Vận tốc cơ sở", "Gần trục đường lớn"),
        ("Vận tốc cơ sở", "Đô thị vệ tinh"), ("Vận tốc cơ sở", "Ngoại thành"),
    ]
    st.download_button(
        label="⬇️ Tải Ma Trận Vận Tốc Cơ Sở Excel (DIM_VEHICLE_SPEED.xlsx)",
        data=_build_multiheader_excel(edited_speed_df, spd_tuples, "DIM_VEHICLE_SPEED"),
        file_name="DIM_VEHICLE_SPEED.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="dl_dim_vehicle_speed_matrix"
    )

    # Lưu cấu hình vào Session State
    st.session_state["pre_routing_config"] = {
        "constraint_mode": constraint_mode,
        "fleet_speed_matrix": edited_speed_df.to_dict(orient="records") if not edited_speed_df.empty else []
    }
    st.success("✅ Toàn bộ cấu hình Pre-Routing & Ma trận vận tốc theo khu vực đã được lưu!")

    del pool_df, speed_rows, edited_speed_df
    free_memory()
