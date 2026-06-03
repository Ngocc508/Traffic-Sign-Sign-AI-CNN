import streamlit as st
from PIL import Image
import sys
import os
import pandas as pd 
import matplotlib.pyplot as plt

# Cấu hình đường dẫn để app.py nhận diện được thư mục src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessor import preprocess_image
from src.inference import TrafficSignDetector

# --- 1. CẤU HÌNH WEB ---
st.set_page_config(
    page_title="Traffic Sign AI", 
    page_icon="🚘", 
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_detector():
    return TrafficSignDetector()

detector = load_detector()

# --- 2. SIDEBAR (THANH ĐIỀU HƯỚNG) ---
with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'logo.png')
    st.image(logo_path, width=100)

    st.title("Traffic Sign AI")
    st.caption("Phiên bản 2.0 - CNN Model (64x64)")
    
    st.divider()
    st.markdown("### 📋 Hướng dẫn")
    st.markdown("- **Bước 1:** Kéo thả ảnh biển báo.")
    st.markdown("- **Bước 2:** Nhấn nút Phân tích.")
    st.markdown("- **Bước 3:** Xem biểu đồ xác suất.")
    
    st.divider()
    st.markdown("© 2026 Bản quyền thuộc về Nhóm Phát triển")

st.title("🚘 Hệ Thống AI Nhận Diện Biển Báo")
st.markdown("Ứng dụng học sâu tự động phân loại **43 loại biển báo giao thông**.")

st.info("📌 **Lưu ý:** Hệ thống chỉ được huấn luyện để nhận diện 43 loại biển báo trong tập dữ liệu GTSRB. Nếu bạn tải lên hình ảnh ngoài danh sách này (Out-of-Distribution), AI có thể đưa ra kết quả sai lệch.", icon="ℹ️")

tab_nhandien, tab_thongtin = st.tabs(["🎯 Nhận Diện Biển Báo", "📊 Thông Tin Mô Hình"])

with tab_nhandien:
    with st.container(border=True):
        uploaded_file = st.file_uploader("Kéo thả ảnh vào đây...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        col_img, col_res = st.columns([1, 1], gap="large")
        
        with col_img:
            st.subheader("Ảnh Đầu Vào")
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, use_container_width=True)
        
        with col_res:
            st.subheader("Kết Quả Phân Tích")
            if st.button("🚀 Kích Hoạt AI Nhận Diện", type="primary", use_container_width=True):
                with st.spinner("Mô hình đang phân tích các đặc trưng..."):
                    # Xử lý và gọi hàm dự đoán Top 3
                    processed_img = preprocess_image(image)
                    top_predictions = detector.predict(processed_img, top_k=3)
                    
                # Lấy ra dự đoán cao nhất (đứng đầu danh sách)
                best_match = top_predictions[0]
                
                st.success("Hoàn tất phân tích!")
                st.metric(label="Dự đoán của Hệ thống:", value=best_match["Biển báo"])
                
                st.divider()
                st.write("**Biểu đồ phân bổ xác suất (Top 3):**")
                
                # --- PHẦN VẼ BIỂU ĐỒ CHUẨN UX BẰNG MATPLOTLIB ---
                # Biến danh sách kết quả thành Bảng dữ liệu Pandas
                df = pd.DataFrame(top_predictions)
                
                df["Xác suất (%)"] = df["Xác suất (%)"].round(1)
                
                fig, ax = plt.subplots(figsize=(7, 4.5))
                
                # 4. Vẽ biểu đồ cột đứng
                bars = ax.bar(df["Biển báo"], df["Xác suất (%)"], color="#ff4b4b", width=0.45)
                
                plt.xticks(rotation=0, fontsize=9.5)
                plt.yticks(fontsize=9.5)
                
                ax.set_ylabel("Xác suất (%)", fontsize=10, fontweight='bold')
                ax.set_ylim(0, 115)  # Tạo khoảng trống phía trên đầu cột để hiện số
                
                bar_labels = [f"{val}%" for val in df["Xác suất (%)"]]
                
                ax.bar_label(bars, labels=bar_labels, padding=3, fontsize=10, fontweight='bold')
                
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                # Hiển thị biểu đồ lên giao diện Streamlit
                st.pyplot(fig)
                
                if best_match["Xác suất (%)"] < 60.0:
                    st.warning("⚠️ Cảnh báo: AI đang phân vân! Bức ảnh có thể bị nhiễu hoặc không rõ ràng.")
                elif best_match["Xác suất (%)"] >= 95.0:
                    st.balloons()  # Thả bóng bay ăn mừng nếu chắc chắn > 95%

with tab_thongtin:
    st.header("Kiến Trúc Mạng Nơ-ron Tích Chập (CNN)")
    st.markdown("""
    Hệ thống sử dụng mô hình **V2** với các cải tiến quan trọng:
    * Kích thước đầu vào nâng cấp lên **64x64 pixel** giúp đọc rõ con số và chi tiết nhỏ.
    * Tích hợp lớp **Rescaling (1./255)** đồng bộ hóa quá trình tiền xử lý.
    * Bổ sung **Batch Normalization** và **Dropout (0.5)** để tăng khả năng tổng quát hóa, chống Overfitting.
    """)
    with st.expander("Xem danh sách 43 loại biển báo được hỗ trợ"):
        st.write(detector.classes_dict)