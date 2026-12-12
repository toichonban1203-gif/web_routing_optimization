# -*- coding: utf-8 -*-
import streamlit as st
from modules.utils_master import free_memory
from modules.fleet_master import render_fleet_tab
from modules.warehouse_master import render_warehouse_tab
from modules.product_master import render_product_tab
from modules.orders_master import render_orders_tab
from modules2.orders_solving import render_orders_solving_tab
from modules2.pre_routing import render_pre_routing_tab
from modules3.routing_engine import render_routing_engine_tab

# ============================================================================
# ⚙️ 1. CẤU HÌNH TRANG & CSS TOÀN CỤC (TỰ ĐỊNH NGHĨA AN TOÀN)
# ============================================================================
st.set_page_config(
    page_title="Smart Logistics - Hệ Thống Quản Trị & Tối Ưu Vận Tải",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

def inject_global_css():
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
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

inject_global_css()
