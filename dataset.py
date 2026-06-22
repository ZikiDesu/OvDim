import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from preprocessing import Preprocessor

def get_data_generators(dataset_dir, target_size=(300, 300), batch_size=32):
    """
    Menyiapkan ImageDataGenerator untuk augmentasi data dan loading citra dari direktori.
    Sangat cocok untuk dataset dari Kaggle yang disusun dalam subfolder class.
    
    Asumsi Struktur Direktori:
    dataset_dir/
    ├── train/
    │   ├── normal/
    │   └── odol/
    └── val/
        ├── normal/
        └── odol/
        
    :param dataset_dir: Path utama ke dataset.
    :param target_size: Resolusi gambar target.
    :param batch_size: Ukuran batch untuk training.
    :return: (train_generator, val_generator)
    """
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    
    # Inisialisasi Preprocessor (untuk fungsi preprocess_input dari MobileNetV2)
    # Kita menggunakan preprocess_input bawaan tf.keras.applications.mobilenet_v2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    
    # Augmentasi Data untuk Training Data (Mencegah Overfitting)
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
    
    # Validasi Data hanya perlu preprocessing, tanpa augmentasi geometri
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    # Load Image dari Direktori Training
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary' # 0 untuk Normal, 1 untuk ODOL
    )
    
    # Load Image dari Direktori Validasi
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False # Jangan di-shuffle untuk kebutuhan evaluasi (Confusion Matrix)
    )
    
    print("Class Indices:", train_generator.class_indices)
    
    return train_generator, val_generator

def create_dummy_dataset(base_dir="dummy_data"):
    """
    Fungsi utilitas untuk membuat struktur folder dataset dummy dan gambar kosong 
    agar kode dapat dijalankan untuk verifikasi.
    """
    import cv2
    import numpy as np
    
    folders = [
        os.path.join(base_dir, 'train', 'normal'),
        os.path.join(base_dir, 'train', 'odol'),
        os.path.join(base_dir, 'val', 'normal'),
        os.path.join(base_dir, 'val', 'odol')
    ]
    
    for f in folders:
        os.makedirs(f, exist_ok=True)
        # Buat 10 gambar dummy di setiap folder
        for i in range(10):
            dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)
            # Beri warna random
            dummy_img[:] = np.random.randint(0, 255, (3))
            cv2.imwrite(os.path.join(f, f"dummy_{i}.jpg"), dummy_img)
            
    print(f"Dummy dataset created at {base_dir}")

if __name__ == "__main__":
    # Test script: Buat dummy dataset dan inisiasi generator
    create_dummy_dataset()
    train_gen, val_gen = get_data_generators("dummy_data")
    print("Dataset module ready.")
