# Hiển thị tiêu đề chính & tên tác giả Phạm Minh Thái
st.markdown(
    """
    <div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;">
        <h1 style="margin-bottom: 0;">🌐 Hệ Thống Quản Trị & Tối Ưu Vận Tải Thông Minh</h1>
        <span style="font-size: 15px; font-weight: 600; color: #1E40AF; background: #EFF6FF; padding: 4px 12px; border-radius: 999px; border: 1px solid #BFDBFE;">
            👤 Tác giả: Phạm Minh Thái
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Khai báo dữ liệu nền (Tab 1) ➔ Phân tích nhu cầu & vận tốc (Tab 2) ➔ Phân cụm & Tối ưu định tuyến 9 phương án (Tab 3).")

# Tên 3 Tab (đã bỏ "(OR-Tools)" ở Tab 3)
tab1, tab2, tab3 = st.tabs([
    "📥 Tab 1: Khai báo dữ liệu đầu vào",
    "🧩 Tab 2: Phân tích đơn hàng & Pre-Routing",
    "🚛 Tab 3: Tối ưu định tuyến",
])
