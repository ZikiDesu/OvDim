import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard

from model_architecture import build_odol_classifier
from dataset import get_data_generators, create_dummy_dataset

def train_model(dataset_dir="dummy_data", epochs=20, batch_size=32):
    """
    Fungsi utama untuk melatih model klasifikasi ODOL.
    Sangat cocok untuk dijalankan di Google Colab dengan GPU.
    """
    
    # 1. Persiapan Dataset
    print(f"Loading data from {dataset_dir}...")
    if not os.path.exists(dataset_dir):
        print("Dataset directory not found! Creating dummy dataset for testing...")
        create_dummy_dataset(dataset_dir)
        
    train_gen, val_gen = get_data_generators(dataset_dir, target_size=(300, 300), batch_size=batch_size)
    
    # 2. Build Model
    print("Building SSD-MobileNet classification architecture...")
    model, base_model = build_odol_classifier(input_shape=(300, 300, 3), learning_rate=1e-4)
    
    # 3. Callbacks Setup
    # Simpan bobot terbaik berdasarkan validation loss
    checkpoint = ModelCheckpoint(
        filepath='best_odol_model.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Hentikan training jika tidak ada peningkatan untuk mencegah overfitting
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    tensorboard = TensorBoard(log_dir='./logs')
    
    # 4. Training Loop (Tahap 1: Transfer Learning dengan Base Model Frozen)
    print("Mulai Training Tahap 1 (Transfer Learning)...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2,  # Setengah epoch untuk tahap 1
        callbacks=[checkpoint, early_stop, tensorboard]
    )
    
    # 5. Fine Tuning (Tahap 2: Unfreeze beberapa layer terakhir dari MobileNetV2)
    print("Mulai Training Tahap 2 (Fine Tuning)...")
    # Unfreeze layer dari layer ke-100 sampai akhir untuk fine-tuning
    for layer in base_model.layers[100:]:
        layer.trainable = True
        
    # Recompile dengan learning rate yang sangat kecil agar tidak merusak bobot pre-trained
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    history_fine = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2,
        callbacks=[checkpoint, early_stop, tensorboard]
    )
    
    print("Training selesai! Model terbaik disimpan sebagai 'best_odol_model.h5'")
    return model

if __name__ == "__main__":
    # Menjalankan script training
    # Di Google Colab, Anda bisa mengubah dataset_dir ke path dataset Kaggle Anda
    # misal: train_model(dataset_dir="/content/kaggle_dataset", epochs=20)
    train_model(dataset_dir="dummy_data", epochs=2) # epoch 2 saja untuk testing
