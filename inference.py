import cv2
import numpy as np
import tensorflow as tf

from preprocessing import Preprocessor
from calibration import DimensionCalibrator

class ODOLDetector:
    def __init__(self, model_path='best_odol_model.h5'):
        """
        Inisialisasi sistem deteksi ODOL lengkap (Klasifikasi + Kalibrasi Dimensi).
        """
        # Load Model Klasifikasi (MobileNetV2 custom head)
        print("Loading Model...")
        try:
            self.model = tf.keras.models.load_model(model_path)
        except Exception as e:
            print(f"Peringatan: Model {model_path} tidak ditemukan. Menggunakan mode simulasi klasifikasi.")
            self.model = None
            
        self.preprocessor = Preprocessor(target_size=(300, 300))
        self.calibrator = DimensionCalibrator(pixels_per_meter_x=50.0, pixels_per_meter_y=50.0)
        
    def process_frame(self, frame):
        """
        Memproses satu frame (dari video CCTV / image) untuk mendeteksi ODOL.
        """
        # 1. Deteksi Objek Truk (Simulasi Bounding Box)
        # Karena model yang dilatih di atas adalah klasifikasi biner,
        # kita mengasumsikan ada sistem detektor lain (seperti HaarCascade atau base SSD) 
        # yang memberikan crop gambar truk. Di sini kita membuat dummy bounding box
        # di tengah gambar untuk mewakili deteksi truk.
        h, w, _ = frame.shape
        xmin, ymin = int(w*0.2), int(h*0.3)
        xmax, ymax = int(w*0.8), int(h*0.7)
        bbox = (xmin, ymin, xmax, ymax)
        
        # Crop gambar truk berdasarkan bbox
        truck_crop = frame[ymin:ymax, xmin:xmax]
        
        # 2. Klasifikasi Visual dengan MobileNetV2 Custom (Normal vs ODOL)
        is_odol_visual = False
        prob = 0.0
        if self.model and truck_crop.size > 0:
            processed_input, _ = self.preprocessor.preprocess_image(image_array=truck_crop)
            pred = self.model.predict(processed_input, verbose=0)
            prob = pred[0][0]
            is_odol_visual = bool(prob > 0.5)
            
        # 3. Kalibrasi Dimensi (Pixel to Metric)
        # Menghitung panjang dan tinggi fisik truk
        dimensions = self.calibrator.estimate_dimensions(bbox)
        
        # 4. Penggabungan Hasil (Hybrid Decision)
        # Jika visual mengatakan ODOL ATAU dimensi melebihi batas regulasi
        final_is_odol = is_odol_visual or dimensions['is_odol']
        
        # Menyiapkan Text Overlay
        label = "ODOL" if final_is_odol else "NORMAL"
        color = (0, 0, 255) if final_is_odol else (0, 255, 0) # Merah = ODOL, Hijau = Normal
        
        # Draw Bounding Box
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        
        # Draw Label Text
        text1 = f"{label} (Visual Prob: {prob:.2f})"
        text2 = f"Dim: P={dimensions['length_m']:.1f}m T={dimensions['height_m']:.1f}m"
        
        cv2.putText(frame, text1, (xmin, ymin - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, text2, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        if final_is_odol and dimensions['reasons']:
            for i, reason in enumerate(dimensions['reasons']):
                cv2.putText(frame, reason, (xmin, ymax + 20 + (i*20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
        return frame

def test_inference_on_dummy():
    """
    Test pipeline pada gambar dummy/kosong
    """
    print("Memulai Test Inference...")
    detector = ODOLDetector()
    
    # Buat dummy image
    dummy_img = np.zeros((600, 800, 3), dtype=np.uint8)
    dummy_img[:] = (100, 100, 100) # Warna abu-abu background
    
    result_frame = detector.process_frame(dummy_img)
    
    # Simpan hasil untuk dicek
    cv2.imwrite("inference_result.jpg", result_frame)
    print("Hasil inference disimpan sebagai 'inference_result.jpg'")

if __name__ == "__main__":
    test_inference_on_dummy()
