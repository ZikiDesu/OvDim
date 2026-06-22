import cv2
import numpy as np

class DimensionCalibrator:
    def __init__(self, pixels_per_meter_x=100.0, pixels_per_meter_y=100.0):
        """
        Modul untuk menghitung dimensi truk (Pixel-to-Metric).
        Karena kamera belum dipasang, kita menggunakan asumsi rasio sederhana (pixels per meter).
        Di lapangan, nilai ini harus didapatkan melalui kalibrasi atau Perspective Transform matriks.
        
        Berdasarkan regulasi (PM 72 Tahun 2019):
        - Lebar Max: 2.5 meter
        - Tinggi Max: 4.2 meter
        - Panjang Max (Truk Rigid): 12.0 meter
        """
        self.ppm_x = pixels_per_meter_x
        self.ppm_y = pixels_per_meter_y
        
        # Threshold ODOL dalam meter
        self.max_width_m = 2.5
        self.max_height_m = 4.2
        self.max_length_m = 12.0

    def calibrate_from_reference(self, reference_pixel_width, reference_real_width_m):
        """
        Fungsi untuk mengupdate kalibrasi berdasarkan objek referensi di jalan yang sudah diketahui ukurannya.
        """
        self.ppm_x = reference_pixel_width / reference_real_width_m
        self.ppm_y = self.ppm_x # Asumsi aspect ratio kamera 1:1 untuk kalibrasi dasar

    def estimate_dimensions(self, bbox):
        """
        Mengestimasi dimensi dari bounding box piksel
        :param bbox: tuple (xmin, ymin, xmax, ymax) dalam piksel
        :return: dictionary dimensi estimasi dalam meter
        """
        xmin, ymin, xmax, ymax = bbox
        
        pixel_width = xmax - xmin
        pixel_height = ymax - ymin
        
        # Asumsi kamera menyorot dari samping (side view):
        # Lebar di gambar = Panjang truk (Length) di dunia nyata
        # Tinggi di gambar = Tinggi truk (Height) di dunia nyata
        
        estimated_length_m = pixel_width / self.ppm_x
        estimated_height_m = pixel_height / self.ppm_y
        
        # Asumsi untuk lebar (width) tidak terlihat dari samping, 
        # biasanya sistem 2 kamera dibutuhkan untuk mengukur lebar akurat.
        # Untuk demo, kita abaikan width atau beri estimasi statis.
        estimated_width_m = 2.5 # default asumsi normal
        
        is_odol = False
        reasons = []
        
        if estimated_length_m > self.max_length_m:
            is_odol = True
            reasons.append(f"Panjang Over ({estimated_length_m:.2f}m > {self.max_length_m}m)")
            
        if estimated_height_m > self.max_height_m:
            is_odol = True
            reasons.append(f"Tinggi Over ({estimated_height_m:.2f}m > {self.max_height_m}m)")
            
        return {
            'length_m': estimated_length_m,
            'height_m': estimated_height_m,
            'width_m': estimated_width_m,
            'is_odol': is_odol,
            'reasons': reasons
        }

if __name__ == "__main__":
    # Test Kalibrasi Dummy
    calibrator = DimensionCalibrator(pixels_per_meter_x=50.0, pixels_per_meter_y=50.0)
    
    # Bounding box truk normal: xmin, ymin, xmax, ymax
    # Lebar pixel 500 = 500/50 = 10m (Normal)
    # Tinggi pixel 200 = 200/50 = 4.0m (Normal)
    dummy_bbox_normal = (100, 100, 600, 300)
    result = calibrator.estimate_dimensions(dummy_bbox_normal)
    print("Test Truk Normal:", result)
    
    # Bounding box truk ODOL (terlalu panjang):
    # Lebar pixel 700 = 700/50 = 14m (ODOL)
    dummy_bbox_odol = (100, 100, 800, 300)
    result = calibrator.estimate_dimensions(dummy_bbox_odol)
    print("Test Truk ODOL:", result)
