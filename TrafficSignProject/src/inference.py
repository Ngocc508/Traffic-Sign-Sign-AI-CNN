import tensorflow as tf
import numpy as np

class TrafficSignDetector:
    def __init__(self, model_path='models/final/traffic_sign_model.h5'):
        self.model = tf.keras.models.load_model(model_path)
        
        self.classes_dict = {
            0: 'Giới hạn tốc độ (20km/h)', 1: 'Giới hạn tốc độ (30km/h)', 
            2: 'Giới hạn tốc độ (50km/h)', 3: 'Giới hạn tốc độ (60km/h)', 
            4: 'Giới hạn tốc độ (70km/h)', 5: 'Giới hạn tốc độ (80km/h)',
            6: 'Hết giới hạn tốc độ (80km/h)', 7: 'Giới hạn tốc độ (100km/h)', 
            8: 'Giới hạn tốc độ (120km/h)', 9: 'Cấm vượt', 
            10: 'Cấm xe tải vượt', 11: 'Quyền ưu tiên tại giao lộ',
            12: 'Đường ưu tiên', 13: 'Nhường đường', 14: 'Dừng lại (STOP)',
            15: 'Cấm mọi phương tiện', 16: 'Cấm xe tải', 17: 'Cấm đi ngược chiều',
            18: 'Nguy hiểm khác', 19: 'Đường cong nguy hiểm bên trái', 
            20: 'Đường cong nguy hiểm bên phải', 21: 'Đường ngoằn ngoèo', 
            22: 'Đường nhấp nhô', 23: 'Đường trơn trượt',
            24: 'Đường hẹp bên phải', 25: 'Công trường', 26: 'Đèn tín hiệu giao thông',
            27: 'Người đi bộ', 28: 'Trẻ em', 29: 'Xe đạp',
            30: 'Chú ý băng tuyết', 31: 'Thú rừng vượt qua đường', 
            32: 'Hết mọi lệnh cấm/giới hạn', 33: 'Bắt buộc rẽ phải', 
            34: 'Bắt buộc rẽ trái', 35: 'Bắt buộc đi thẳng',
            36: 'Đi thẳng hoặc rẽ phải', 37: 'Đi thẳng hoặc rẽ trái', 
            38: 'Bắt buộc đi vòng sang phải', 39: 'Bắt buộc đi vòng sang trái', 
            40: 'Vòng xuyến', 41: 'Hết cấm vượt', 42: 'Hết cấm xe tải vượt'
        }

    def predict(self, processed_image, top_k=3):
        """Hàm trả về Top K biển báo có xác suất cao nhất"""
        predictions = self.model.predict(processed_image)[0]
        
        # Sắp xếp từ lớn đến bé để lấy ra các vị trí có điểm cao nhất
        top_k_indices = np.argsort(predictions)[::-1][:top_k]
        
        # Lấy ra mức độ tự tin cao nhất của lớp đứng đầu
        max_confidence = float(predictions[top_k_indices[0]] * 100)
        
        if max_confidence < 50.0:
            return [{"Biển báo": "⚠️ Biển báo chưa học (Không xác định)", "Xác suất (%)": max_confidence}]
            
        results = []
        for i in top_k_indices:
            class_name = self.classes_dict.get(i, f"Lớp không xác định (ID: {i})")
            confidence = float(predictions[i] * 100)
            results.append({"Biển báo": class_name, "Xác suất (%)": confidence})
            
        return results