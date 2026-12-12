# -*- coding: utf-8 -*-
import streamlit as st
from modules.utils_master import inject_global_css, free_memory
from modules.fleet_master import render_fleet_tab
from modules.warehouse_master import render_warehouse_tab
from modules.product_master import render_product_tab
from modules.orders_master import render_orders_tab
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
inject_global_css()


# ============================================================================
# 📌 2. SIDEBAR THEO DÕI TRẠNG THÁI DỮ LIỆU & THAM SỐ
# ============================================================================
def _render_sidebar():
    with st.sidebar:
        st.markdown("## 🚚 Smart Logistics")
        st.caption("Hệ thống chuẩn hóa dữ liệu & Tối ưu vận tải")
        st.divider()

        # --- Nhóm 1: Trạng thái dữ liệu đầu vào ---
        st.markdown("### 📊 1. Dữ liệu đầu vào")

        df_fleet = st.session_state.get("fleet_final_df")
        if df_fleet is not None and not df_fleet.empty:
            st.success(f"🚛 **1. Hạm đội xe:** {len(df_fleet)} xe hợp lệ")
        else:
            st.warning("🚛 **1. Hạm đội xe:** Chưa có dữ liệu")

        df_wh = st.session_state.get("wh_final_df")
        if df_wh is not None and not df_wh.empty:
            st.success(f"🏭 **2. Kho bãi:** {len(df_wh)} kho hợp lệ")
        else:
            st.warning("🏭 **2. Kho bãi:** Chưa có dữ liệu")

        df_prod = st.session_state.get("prod_final_df")
        if df_prod is not None and not df_prod.empty:
            st.success(f"📦 **3. Sản phẩm:** {len(df_prod)} mã hợp lệ")
        elif st.session_state.get("skip_product_master"):
            st.info("📦 **3. Sản phẩm:** Bỏ qua (Nhập trực tiếp trên đơn)")
        else:
            st.warning("📦 **3. Sản phẩm:** Chưa có dữ liệu")

        df_ord = st.session_state.get("ord_final_df")
        if df_ord is not None and not df_ord.empty:
            st.success(f"🧾 **4. Đơn hàng:** {len(df_ord)} đơn hợp lệ")
        else:
            st.warning("🧾 **4. Đơn hàng:** Chưa có dữ liệu")

        st.divider()

        # --- Nhóm 2: Trạng thái tham số Pre-Routing ---
        st.markdown("### ⚙️ 2. Tham số Pre-Routing")
        pr_cfg = st.session_state.get("pre_routing_config")
        if pr_cfg:
            n_spd = len(pr_cfg.get("fleet_speed_matrix", []))
            st.info(f"Cấu hình vận tải: **Đã lưu ({n_spd} xe)**")
        else:
            st.caption("Chưa lưu cấu hình vận tốc cơ sở tại Tab 2.")

        # --- Nhóm 3: Trạng thái kết quả Routing ---
        matrix_res = st.session_state.get("matrix_9_results")
        if matrix_res:
            st.divider()
            st.markdown("### 🏆 3. Kết quả Định tuyến")
            st.success(f"Đã chạy **{len(matrix_res)} / 9** phương án")

        st.divider()
        st.caption("👤 Tác giả: **Phạm Minh Thái**")


# ============================================================================
# 🖥️ 3. GIAO DIỆN CHÍNH & ĐIỀU HƯỚNG 3 TAB
# ============================================================================
def main():
    _render_sidebar()

    # Header chính + Thẻ tên tác giả Phạm Minh Thái nổi bật
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 4px;">
            <h1 style="margin: 0; padding: 0; font-size: 2.15rem;">🌐 Hệ Thống Quản Trị & Tối Ưu Vận Tải Thông Minh</h1>
            <div style="font-size: 15px; font-weight: 600; color: #1E3A8A; background: #EFF6FF; padding: 6px 16px; border-radius: 999px; border: 1px solid #BFDBFE; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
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
            render_fleet_tab()
        with sub2:
            render_warehouse_tab()
        with sub3:
            render_product_tab()
        with sub4:
            render_orders_tab()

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
