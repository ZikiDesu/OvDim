import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

class Preprocessor:
    def __init__(self, target_size=(300, 300)):
        """
        Inisialisasi preprocessor untuk SSD-MobileNet.
        :param target_size: Ukuran resolusi target (width, height). Default 300x300 untuk SSD.
        """
        self.target_size = target_size

    def preprocess_image(self, image_path=None, image_array=None):
        """
        Membaca (jika path) dan memproses citra untuk input model.
        """
        if image_path is not None:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Tidak dapat membaca gambar dari {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image_array is not None:
            image = image_array
            # Asumsi image_array sudah dalam format RGB jika dari frame kamera OpenCV
            # Jika BGR, perlu convert: image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("Harus memberikan image_path atau image_array")

        # Resize gambar
        resized_image = cv2.resize(image, self.target_size)
        
        # Konversi ke float32 dan expand dimensi menjadi (1, target_size[0], target_size[1], 3)
        image_batch = np.expand_dims(resized_image, axis=0).astype(np.float32)
        
        # Normalisasi input khusus untuk MobileNetV2 (pixel range menjadi [-1, 1])
        processed_image = preprocess_input(image_batch)
        
        return processed_image, image

if __name__ == "__main__":
    # Test script sederhana
    print("Preprocessing module ready.")
