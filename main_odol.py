import os
import time
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten, Dense, BatchNormalization, Dropout, LeakyReLU, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. PREPROCESSING MODULE
# ==========================================
class Preprocessor:
    def __init__(self, target_size=(300, 300)):
        self.target_size = target_size

    def preprocess_image(self, image_path=None, image_array=None):
        if image_path is not None:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Tidak dapat membaca gambar dari {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image_array is not None:
            image = image_array
        else:
            raise ValueError("Harus memberikan image_path atau image_array")

        resized_image = cv2.resize(image, self.target_size)
        image_batch = np.expand_dims(resized_image, axis=0).astype(np.float32)
        processed_image = preprocess_input(image_batch)
        return processed_image, image

# ==========================================
# 2. MODEL ARCHITECTURE MODULE
# ==========================================
def build_odol_classifier(input_shape=(300, 300, 3), learning_rate=0.001):
    # Load Pre-trained MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))
    
    # Freeze base model
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    
    # Custom Head: Flatten -> BN -> Dense(LeakyReLU) -> Dropout -> Sigmoid
    x = Flatten()(x)
    x = BatchNormalization()(x)
    x = Dense(256)(x)
    x = LeakyReLU(alpha=0.1)(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x) # 0=Normal, 1=ODOL
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    return model, base_model

# ==========================================
# 3. DATASET & AUGMENTATION MODULE
# ==========================================
def get_data_generators(dataset_dir, target_size=(300, 300), batch_size=32):
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=target_size, batch_size=batch_size, class_mode='binary')
    
    val_generator = val_datagen.flow_from_directory(
        val_dir, target_size=target_size, batch_size=batch_size, class_mode='binary', shuffle=False)
    
    return train_generator, val_generator

def create_dummy_dataset(base_dir="dummy_data"):
    folders = [
        os.path.join(base_dir, 'train', 'normal'), os.path.join(base_dir, 'train', 'odol'),
        os.path.join(base_dir, 'val', 'normal'), os.path.join(base_dir, 'val', 'odol')
    ]
    for f in folders:
        os.makedirs(f, exist_ok=True)
        for i in range(10):
            dummy_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(f, f"dummy_{i}.jpg"), dummy_img)
    print(f"Dummy dataset created at {base_dir}")

# ==========================================
# 4. TRAINING MODULE
# ==========================================
def train_model(dataset_dir="dummy_data", epochs=20, batch_size=32):
    if not os.path.exists(dataset_dir):
        create_dummy_dataset(dataset_dir)
        
    train_gen, val_gen = get_data_generators(dataset_dir, target_size=(300, 300), batch_size=batch_size)
    model, base_model = build_odol_classifier(input_shape=(300, 300, 3), learning_rate=1e-4)
    
    checkpoint = ModelCheckpoint(filepath='best_odol_model.h5', monitor='val_loss', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    
    print("Mulai Training Tahap 1 (Transfer Learning)...")
    model.fit(train_gen, validation_data=val_gen, epochs=epochs // 2, callbacks=[checkpoint, early_stop])
    
    print("Mulai Training Tahap 2 (Fine Tuning)...")
    for layer in base_model.layers[100:]:
        layer.trainable = True
        
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', 
                  metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')])
    
    model.fit(train_gen, validation_data=val_gen, epochs=epochs // 2, callbacks=[checkpoint, early_stop])
    print("Training selesai! Model disimpan: 'best_odol_model.h5'")
    return model

# ==========================================
# 5. CALIBRATION MODULE (PIXEL TO METRIC)
# ==========================================
class DimensionCalibrator:
    def __init__(self, pixels_per_meter_x=100.0, pixels_per_meter_y=100.0):
        # Berdasarkan PM 72 Tahun 2019
        self.ppm_x = pixels_per_meter_x
        self.ppm_y = pixels_per_meter_y
        self.max_width_m = 2.5
        self.max_height_m = 4.2
        self.max_length_m = 12.0

    def estimate_dimensions(self, bbox):
        xmin, ymin, xmax, ymax = bbox
        pixel_width = xmax - xmin
        pixel_height = ymax - ymin
        
        estimated_length_m = pixel_width / self.ppm_x
        estimated_height_m = pixel_height / self.ppm_y
        estimated_width_m = 2.5 
        
        is_odol = False
        reasons = []
        if estimated_length_m > self.max_length_m:
            is_odol = True
            reasons.append(f"Panjang Over ({estimated_length_m:.2f}m > {self.max_length_m}m)")
        if estimated_height_m > self.max_height_m:
            is_odol = True
            reasons.append(f"Tinggi Over ({estimated_height_m:.2f}m > {self.max_height_m}m)")
            
        return {
            'length_m': estimated_length_m, 'height_m': estimated_height_m, 'width_m': estimated_width_m,
            'is_odol': is_odol, 'reasons': reasons
        }

# ==========================================
# 6. EVALUATION MODULE (Metrics & FPS)
# ==========================================
def evaluate_model(model_path='best_odol_model.h5', dataset_dir='dummy_data'):
    model = tf.keras.models.load_model(model_path)
    _, val_gen = get_data_generators(dataset_dir, batch_size=1)
    y_true = val_gen.classes
    
    start_time = time.time()
    y_pred_prob = model.predict(val_gen)
    end_time = time.time()
    
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    fps = len(y_true) / (end_time - start_time) if (end_time - start_time) > 0 else 0
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)
    
    print("\n--- HASIL EVALUASI MODEL ---")
    print(f"True Negative : {tn} | False Positive: {fp}")
    print(f"False Negative: {fn} | True Positive : {tp}\n")
    print(classification_report(y_true, y_pred, target_names=['Normal (0)', 'ODOL (1)']))
    print(f"Kecepatan Pemrosesan (FPS): {fps:.2f} FPS")

# ==========================================
# 7. INFERENCE MODULE (Hybrid Detection)
# ==========================================
class ODOLDetector:
    def __init__(self, model_path='best_odol_model.h5'):
        try:
            self.model = tf.keras.models.load_model(model_path)
        except:
            print("Peringatan: Model tidak ditemukan. Menggunakan mode simulasi.")
            self.model = None
            
        self.preprocessor = Preprocessor(target_size=(300, 300))
        self.calibrator = DimensionCalibrator(pixels_per_meter_x=50.0, pixels_per_meter_y=50.0)
        
    def process_frame(self, frame):
        h, w, _ = frame.shape
        xmin, ymin = int(w*0.2), int(h*0.3)
        xmax, ymax = int(w*0.8), int(h*0.7)
        bbox = (xmin, ymin, xmax, ymax)
        
        truck_crop = frame[ymin:ymax, xmin:xmax]
        is_odol_visual, prob = False, 0.0
        
        if self.model and truck_crop.size > 0:
            processed_input, _ = self.preprocessor.preprocess_image(image_array=truck_crop)
            pred = self.model.predict(processed_input, verbose=0)
            prob = pred[0][0]
            is_odol_visual = bool(prob > 0.5)
            
        dimensions = self.calibrator.estimate_dimensions(bbox)
        final_is_odol = is_odol_visual or dimensions['is_odol']
        
        label = "ODOL" if final_is_odol else "NORMAL"
        color = (0, 0, 255) if final_is_odol else (0, 255, 0)
        
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(frame, f"{label} (Visual Prob: {prob:.2f})", (xmin, ymin - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Dim: P={dimensions['length_m']:.1f}m T={dimensions['height_m']:.1f}m", (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return frame

# ==========================================
# MAIN EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    print("1. Menyiapkan Dataset & Training Model (Simulasi 2 Epoch)...")
    # train_model(dataset_dir="dummy_data", epochs=2)
    
    print("\n2. Melakukan Evaluasi Model...")
    # evaluate_model(model_path="best_odol_model.h5", dataset_dir="dummy_data")
    
    print("\n3. Menjalankan Simulasi Deteksi (Inference)...")
    detector = ODOLDetector()
    dummy_img = np.zeros((600, 800, 3), dtype=np.uint8)
    dummy_img[:] = (100, 100, 100)
    result_frame = detector.process_frame(dummy_img)
    cv2.imwrite("inference_result.jpg", result_frame)
    print("Hasil simulasi deteksi disimpan di 'inference_result.jpg'. Selesai!")
