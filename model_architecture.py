import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten, Dense, BatchNormalization, Dropout, LeakyReLU, Input

def build_odol_classifier(input_shape=(300, 300, 3), learning_rate=0.001):
    """
    Membangun model klasifikasi ODOL menggunakan pre-trained MobileNetV2 sebagai feature extractor
    dan head custom untuk klasifikasi biner (Normal vs ODOL).
    
    :param input_shape: Resolusi input citra (default: 300x300x3 untuk SSD konvensi).
    :param learning_rate: Learning rate untuk Adam Optimizer.
    :return: Compiled Keras model.
    """
    
    # 1. Load Pre-trained MobileNetV2 (tanpa fully connected layers di akhir / include_top=False)
    # Weights imagenet digunakan untuk transfer learning
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_tensor=Input(shape=input_shape)
    )
    
    # Freeze bobot awal dari base_model agar tidak berubah saat iterasi awal training
    for layer in base_model.layers:
        layer.trainable = False

    # 2. Modifikasi Arsitektur: Menambahkan Custom Head
    x = base_model.output
    
    # Sesuai spesifikasi:
    # a. Flatten Layer
    x = Flatten()(x)
    
    # b. Batch Normalization
    x = BatchNormalization()(x)
    
    # c. Dense dengan Leaky ReLu
    x = Dense(256)(x)
    x = LeakyReLU(alpha=0.1)(x)
    
    # d. Dropout untuk regularisasi
    x = Dropout(0.5)(x)
    
    # Output Layer: Klasifikasi Biner (1 Neuron, Sigmoid Activation)
    # Output: 0 -> Normal, 1 -> ODOL
    predictions = Dense(1, activation='sigmoid')(x)
    
    # 3. Merangkai Model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # 4. Compile Model: Adam Optimizer & Binary Crossentropy Loss
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    return model, base_model

if __name__ == "__main__":
    print("Membangun model arsitektur...")
    model, base_model = build_odol_classifier()
    model.summary()
    print("Model berhasil dibangun dan siap digunakan!")
