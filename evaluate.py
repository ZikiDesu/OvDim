import time
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf

from dataset import get_data_generators

def evaluate_model(model_path='best_odol_model.h5', dataset_dir='dummy_data'):
    """
    Mengevaluasi model yang sudah dilatih terhadap dataset validasi.
    Menghitung Confusion Matrix, Accuracy, Precision, Recall, F1-Score, dan FPS.
    """
    print(f"Loading model dari {model_path}...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Gagal memuat model: {e}")
        return
        
    _, val_gen = get_data_generators(dataset_dir, batch_size=1)
    
    # Ambil ground truth labels
    y_true = val_gen.classes
    
    print("Memulai evaluasi dan pengukuran FPS...")
    
    # Mulai menghitung waktu untuk FPS
    start_time = time.time()
    
    # Melakukan prediksi
    y_pred_prob = model.predict(val_gen)
    
    # Selesai menghitung waktu untuk FPS
    end_time = time.time()
    
    # Threshold probabilitas 0.5 untuk sigmoid (0=Normal, 1=ODOL)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Hitung FPS (Total sample / Total waktu inferensi)
    total_samples = len(y_true)
    total_time = end_time - start_time
    fps = total_samples / total_time if total_time > 0 else 0
    
    # Hitung Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)
    
    # Tampilkan Laporan
    print("\n--- HASIL EVALUASI MODEL ---")
    print("Confusion Matrix:")
    print(f"True Negative (Normal diprediksi Normal) : {tn}")
    print(f"False Positive (Normal diprediksi ODOL)  : {fp}")
    print(f"False Negative (ODOL diprediksi Normal)  : {fn}")
    print(f"True Positive (ODOL diprediksi ODOL)     : {tp}\n")
    
    print("Classification Report:")
    target_names = ['Normal (0)', 'ODOL (1)']
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    print(f"Kecepatan Pemrosesan (FPS): {fps:.2f} Frames Per Second")
    print("----------------------------\n")
    
    # Karena target RAM adalah ~0.14 GB untuk Edge Computing, 
    # sangat disarankan nantinya model ini dikonversi ke TFLite.
    print("Catatan Edge Computing:")
    print("Untuk mencapai penggunaan RAM 0.14 GB saat deployment di Edge (seperti Raspberry Pi),")
    print("anda wajib mengonversi model '.h5' ini menjadi '.tflite' (TensorFlow Lite).")

if __name__ == "__main__":
    # Test script: Perlu model .h5 untuk menjalankan
    # evaluate_model(model_path='best_odol_model.h5', dataset_dir='dummy_data')
    print("Evaluate module siap digunakan.")
