import os
import numpy as np
from django.core.management.base import BaseCommand
from photos.models import PhotoEvent, FaceEmbedding
from deepface import DeepFace

class Command(BaseCommand):
    help = 'Bulk upload foto dan proses AI DeepFace secara dinamis berdasarkan folder event'

    def add_arguments(self, parser):
        # Menggunakan 1 argumen utama: lokasi folder absolut/relatif
        parser.add_argument('folder_path', type=str, help='Lokasi folder foto')

    def handle(self, *args, **options):
        folder_path = options['folder_path']
        
        if not os.path.exists(folder_path):
            self.stdout.write(self.style.ERROR(f"Folder tidak ditemukan: {folder_path}"))
            return

        # 🔍 DETEKSI NAMA EVENT OTOMATIS: 
        # Mengambil nama folder paling ujung (misal: 'TientoRun' atau 'UI_ECORun')
        event_folder_name = os.path.basename(os.path.normpath(folder_path))

        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        self.stdout.write(self.style.SUCCESS(f"=== Memulai proses {len(files)} foto untuk Event: {event_folder_name} ==="))

        for file_name in files:
            full_path = os.path.join(folder_path, file_name)
            
            # 1. Cek apakah sudah pernah diproses biar gak duplikat
            if PhotoEvent.objects.filter(image__contains=file_name).exists():
                self.stdout.write(f"Skip: {file_name} sudah ada.")
                continue

            try:
                # 2. Jalankan AI (MediaPipe BlazeFace + FaceNet)
                results = DeepFace.represent(
                    img_path=full_path, 
                    model_name='Facenet', 
                    detector_backend='mediapipe', 
                    enforce_detection=False
                )
                
                # 🌟 PATH DINAMIS: Sekarang jalurnya otomatis mengikuti folder event aslinya!
                # Menyimpan dengan format: media/NamaFolder/nama_file.jpg
                db_image_path = f"lomba_lari/{event_folder_name}/{file_name}"
                
                # 3. Simpan ke Database
                foto = PhotoEvent.objects.create(
                    image=db_image_path,
                    event_name=event_folder_name # Jika model kamu punya field event_name terpisah
                )
                
                # Mengandalkan log debug agar kita tahu status real-time di terminal
                self.stdout.write(f"DEBUG: AI mulai memproses foto ID {foto.id} di event {event_folder_name}")

                for res in results:
                    embedding_vec = np.array(res["embedding"], dtype=np.float32)
                    FaceEmbedding.objects.create(
                        photo=foto, 
                        embedding_data=embedding_vec.tobytes()
                    )
                
                self.stdout.write(self.style.SUCCESS(f"Sukses: {file_name}"))
                
            except Exception as e:
                self.stdout.write(self.style.WARNING(f"Gagal memproses {file_name}: {e}"))

        self.stdout.write(self.style.SUCCESS("=== PROSES SELESAI ==="))