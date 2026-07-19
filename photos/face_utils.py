import cv2
import mediapipe as mp
import numpy as np

# Inisialisasi MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection

def deteksi_wajah_blazeface(image_file):
    # 1. Ubah file foto dari Django ke format OpenCV
    image_bytes = image_file.read()
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    # 2. Konversi warna ke RGB (karena BlazeFace butuh RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 3. Proses Deteksi
    with mp_face_detection.FaceDetection(
        model_selection=1, # 1 untuk objek jarak jauh (cocok buat pelari)
        min_detection_confidence=0.5
    ) as face_detection:
        
        results = face_detection.process(image_rgb)

        # 4. Kembalikan hasil (True/False dan jumlah wajah)
        if results.detections:
            return True, len(results.detections)
        return False, 0