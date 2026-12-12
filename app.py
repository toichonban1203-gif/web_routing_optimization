# -*- coding: utf-8 -*-
import streamlit as st
from modules.utils_master import free_memory, get_rss_mb, clear_session_and_caches
from modules.fleet_master import render_fleet_input_section
from modules.warehouse_master import render_warehouse_input_section
from modules.product_master import render_product_input_section
from modules.orders_master import render_orders_input_section
from modules2.orders_solving import render_orders_solving_tab
from modules2.pre_routing import render_pre_routing_tab
from modules3.routing_engine import render_routing_engine_tab

# ============================================================================
# ⚙️ 1. CẤU HÌNH TRANG & CSS TOÀN CỤC
# ============================================================================
st.set_page_config(
    page_title="Smart Logistics - Hệ Thống Quản Trị & Tối Ưu Vận Tải",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 3.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 10px 14px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# 📌 2. SIDEBAR THEO DÕI TRẠNG THÁI DỮ LIỆU & QUẢN LÝ RAM
# ============================================================================
def _render_sidebar():
    with st.sidebar:
        st.markdown("## 🚚 Smart Logistics")
        st.caption("Hệ thống chuẩn hóa dữ liệu & Tối ưu vận tải")
        st.divider()

        st.markdown("### 📊 1. Dữ liệu đầu vào")

        df_fleet = st.session_state.get("fleet_final_df")
        if df_fleet is not None and not df_fleet.empty:
            ok_v = int(df_fleet["KIỂM_TRA"].str.startswith("✅").sum()) if "KIỂM_TRA" in df_fleet.columns else len(df_fleet)
            st.success(f"🚛 **1. Hạm đội xe:** {ok_v}/{len(df_fleet)} hợp lệ")
        else:
            st.warning("🚛 **1. Hạm đội xe:** Chưa có dữ liệu")

        df_wh = st.session_state.get("wh_final_df")
        if df_wh is not None and not df_wh.empty:
            ok_w = int(df_wh["KIỂM_TRA"].str.startswith("✅").sum()) if "KIỂM_TRA" in df_wh.columns else len(df_wh)
            st.success(f"🏭 **2. Kho bãi:** {ok_w}/{len(df_wh)} hợp lệ")
        else:
            st.warning("🏭 **2. Kho bãi:** Chưa có dữ liệu")

        df_prod = st.session_state.get("prod_final_df")
        use_prod = st.session_state.get("use_product_master", True)
        if not use_prod:
            st.info("📦 **3. Sản phẩm:** Bỏ qua (Nhập trực tiếp trên đơn)")
        elif df_prod is not None and not df_prod.empty:
            ok_p = int(df_prod["KIỂM_TRA"].str.startswith("✅").sum()) if "KIỂM_TRA" in df_prod.columns else len(df_prod)
            st.success(f"📦 **3. Sản phẩm:** {ok_p}/{len(df_prod)} hợp lệ")
        else:
            st.warning("📦 **3. Sản phẩm:** Chưa có dữ liệu")

        df_ord = st.session_state.get("ord_final_df")
        tot_up = st.session_state.get("ord_total_uploaded", 0)
        if df_ord is not None and not df_ord.empty:
            st.success(f"🧾 **4. Đơn hàng:** {len(df_ord)}/{max(tot_up, len(df_ord))} hợp lệ")
        else:
            st.warning("🧾 **4. Đơn hàng:** Chưa có dữ liệu")

        st.divider()

        st.markdown("### ⚙️ 2. Tham số Pre-Routing")
        pr_cfg = st.session_state.get("pre_routing_config")
        if pr_cfg:
            n_spd = len(pr_cfg.get("fleet_speed_matrix", []))
            st.info(f"Cấu hình vận tải: **Đã lưu ({n_spd} xe)**")
        else:
            st.caption("Chưa lưu cấu hình vận tốc cơ sở tại Tab 2.")

        matrix_res = st.session_state.get("matrix_9_results")
        if matrix_res:
            st.divider()
            st.markdown("### 🏆 3. Kết quả Định tuyến")
            st.success(f"Đã chạy **{len(matrix_res)} / 9** phương án")

        st.divider()
        rss_mb = get_rss_mb()
        if rss_mb is not None:
            st.caption(f"🧠 Bộ nhớ RAM đang dùng: **{rss_mb:.1f} MB**")
        if st.button("🧹 Xóa Cache & Dọn RAM", use_container_width=True, key="btn_clear_ram"):
            clear_session_and_caches()
            st.rerun()

        st.caption("👤 Tác giả: **Phạm Minh Thái**")


# ============================================================================
# 🖥️ 3. GIAO DIỆN CHÍNH & ĐIỀU HƯỚNG 3 TAB
# ============================================================================
def main():
    _render_sidebar()

    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-top: 4px; margin-bottom: 6px;">
            <h1 style="margin: 0; padding: 0; font-size: 1.85rem; line-height: 1.3;">🌐 Hệ Thống Quản Trị & Tối Ưu Vận Tải Thông Minh</h1>
            <div style="font-size: 14px; font-weight: 600; color: #1E3A8A; background: #EFF6FF; padding: 6px 14px; border-radius: 999px; border: 1px solid #BFDBFE; white-space: nowrap;">
                👤 Tác giả: Phạm Minh Thái
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Khai báo dữ liệu nền (Tab 1) ➔ Phân tích nhu cầu & vận tốc (Tab 2) ➔ Phân cụm & Tối ưu định tuyến 9 phương án (Tab 3)."
    )

    tab1, tab2, tab3 = st.tabs([
        "📥 Tab 1: Khai báo dữ liệu đầu vào",
        "🧩 Tab 2: Phân tích đơn hàng & Pre-Routing",
        "🚛 Tab 3: Tối ưu định tuyến",
    ])

    # --- TAB 1: KHAI BÁO & LÀM SẠCH 4 NGUỒN DỮ LIỆU ---
    with tab1:
        sub1, sub2, sub3, sub4 = st.tabs([
            "1️⃣ Hạm đội xe (Fleet)",
            "2️⃣ Kho bãi (Warehouse)",
            "3️⃣ Danh mục sản phẩm (Product)",
            "4️⃣ Đơn hàng & Tọa độ (Orders)",
        ])
        with sub1:
            render_fleet_input_section()
        with sub2:
            render_warehouse_input_section()
        with sub3:
            render_product_input_section()
        with sub4:
            render_orders_input_section()

    # --- TAB 2: PHÂN TÍCH ĐƠN HÀNG & CẤU HÌNH VẬN TỐC ---
    with tab2:
        render_orders_solving_tab()
        st.divider()
        render_pre_routing_tab()

    # --- TAB 3: TỐI ƯU ĐỊNH TUYẾN (9 PHƯƠNG ÁN) ---
    with tab3:
        render_routing_engine_tab()

    free_memory()


if __name__ == "__main__":
    main()
