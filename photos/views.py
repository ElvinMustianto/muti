import os
import re
import cv2
import time
import numpy as np
from django.shortcuts import render 
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.core.cache import cache
from django.core.paginator import Paginator
from deepface import DeepFace
from .models import PhotoEvent, FaceEmbedding
from django.conf import settings

# Fungsi Helper untuk Normalisasi Vektor AI
def l2_normalize(x):
    return x / np.sqrt(np.maximum(np.sum(np.square(x), axis=-1, keepdims=True), 1e-6))

# ============================================
# KONSTANTA GLOBAL
# ============================================
THRESHOLD = 0.86
ITEMS_PER_PAGE = 12
CACHE_TIMEOUT = 3600

# ==========================================
# FUNGSI HELPER: RANKING PENCARIAN WAJAH (dipakai upload baru & cari-serupa)
# ==========================================
def cari_foto_mirip(query_vec, threshold_real, exclude_photo_id=None):
    photos_map = {p.id: p for p in PhotoEvent.objects.all()}
    semua_wajah_db = FaceEmbedding.objects.all()
    all_matches = []

    for wajah in semua_wajah_db:
        photo_obj = photos_map.get(wajah.photo_id)
        if photo_obj is None or photo_obj.id == exclude_photo_id:
            continue
        db_vec = np.frombuffer(wajah.embedding_data, dtype=np.float32).copy()
        if db_vec.shape[0] != 128:
            continue
        db_vec = l2_normalize(db_vec)
        cosine_similarity = np.dot(query_vec, db_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(db_vec))
        dist_cosine = 1 - cosine_similarity

        # Hitung similarity dalam persen, nempel ke object foto biar kebawa ke template
        similarity_percent = round(cosine_similarity * 100, 1)
        photo_obj.similarity = similarity_percent

        all_matches.append({'dist': dist_cosine, 'photo': photo_obj})

    all_matches.sort(key=lambda x: x['dist'])
    return [m['photo'] for m in all_matches if m['dist'] <= threshold_real]


def set_event_metadata(photo):
    """Isi nama, lokasi, tanggal tampilan berdasarkan nama folder fisik foto."""
    folder_nama = photo.image.name.lower() if photo.image and photo.image.name else ""

    if 'tiento' in folder_nama:
        photo.event_name = "Tiento Run 2026"
        photo.event_location = "Balai Kota, Bandung"
        photo.event_date = "28 Juni 2026"
    elif 'milo' in folder_nama:
        photo.event_name = "MILO ACTIV Indonesia Race 2025"
        photo.event_location = "Kota Baru Parahyangan, Padalarang"
        photo.event_date = "1 Juni 2025"
    elif 'color' in folder_nama:
        photo.event_name = "Bandung Color Run Festival 2026"
        photo.event_location = "Laswi Heritage, Bandung"
        photo.event_date = "17 Mei 2026"
    elif 'carfreeday' in folder_nama:
        photo.event_name = "Car Free Day Fun"
        photo.event_location = "Jalan H.R. Rasuna Said, Kuningan, Jakarta Selatan"
        photo.event_date = "10 Mei 2026"
    elif 'kemerdekaan' in folder_nama:
        photo.event_name = "Independence Day Fun Run 2026"
        photo.event_location = "Gedung Sate, Bandung"
        photo.event_date = "2026"
    else:
        photo.event_name = "Vokasi UI ECO Run"
        photo.event_location = "Vokasi Universitas Indonesia, Depok"
        photo.event_date = "5 April 2026"
def get_page_range(page_obj, window=1):
    """Menghasilkan daftar nomor halaman di sekitar halaman aktif, misal [2,3,4]."""
    current = page_obj.number
    total = page_obj.paginator.num_pages
    start = max(current - window, 1)
    end = min(current + window, total)
    return range(start, end + 1)


# ==========================================
# 1. FUNGSI PROSES AI BACKGROUND (UNTUK ADMIN.PY)
# ==========================================
def proses_ai_dan_simpan(photo_obj):
    try:
        img_path = photo_obj.image.path
        results = DeepFace.represent(
            img_path=img_path,
            model_name='Facenet',
            detector_backend='mediapipe',
            enforce_detection=False
        )

        print(f"DEBUG: Jumlah wajah terdeteksi = {len(results)}")

        count = 0
        for res in results:
            vec = np.array(res["embedding"], dtype=np.float32)
            vec = l2_normalize(vec)

            FaceEmbedding.objects.create(
                photo=photo_obj,
                bbox_json=res["facial_area"],
                embedding_data=vec.tobytes()
            )
            count += 1
        return True, count
    except Exception as e:
        print(f"Error AI pada {photo_obj.id}: {e}")
        return False, 0


# ==========================================
# 2. VIEW UTAMA PENCARIAN WAJAH (MURNI AI)
# ==========================================
def test_ai(request):

    if request.method == 'POST' and request.FILES.get('foto'):
        file_foto = request.FILES['foto']

        # ====================================================================
        # [POIN 1]: BACA FILE SEKALI & BUAT KEY REDIS (MD5 HASH)
        # ====================================================================
        file_info_string = file_foto.name + str(file_foto.size)
        import hashlib
        file_hash = hashlib.md5(file_info_string.encode('utf-8')).hexdigest()

        threshold_real = THRESHOLD

        cache_key = f"ai_search_{file_hash}_{threshold_real}"

        # Simpan key ke session untuk tracking halaman/pagination nanti
        request.session['last_search_cache_key'] = cache_key
        # ====================================================================

        # Simpan file menggunakan variabel file_foto asli agar gambarnya utuh tidak corrupt
        temp_name = f"temp_{file_foto.name}"
        temp_path = default_storage.save(temp_name, file_foto)
        full_path = os.path.join(default_storage.location, temp_path)

        hasil_foto = []
        pesan = ""
        berhasil = False
        waktu_total = 0
        t1 = 0
        t2 = 0

        try:
            # ====================================================================
            # [POIN 2]: CEK MEMORI REDIS SEBELUM DEEPFACE BERJALAN (T1)
            # ====================================================================
            t1_mulai = time.time()
            cached_data = cache.get(cache_key)
            t1 = round(time.time() - t1_mulai, 4)

            if cached_data:
                print("\n" + "="*60)
                print(f"[REDIS HIT] Key: {cache_key} | T1: {t1} detik")
                print(f"Status : Data ditemukan dari Cache Redis (Threshold: {threshold_real})")
                print(f"Output : {len(cached_data)} ID foto")

                # Redis cuma nyimpen id+similarity, detail foto tetap perlu diambil dari MongoDB
                similarity_map = {item['id']: item['similarity'] for item in cached_data}
                photos_map = {p.id: p for p in PhotoEvent.objects.filter(id__in=similarity_map.keys())}

                hasil_foto = []
                for item in cached_data:
                    photo_obj = photos_map.get(item['id'])
                    if photo_obj:
                        photo_obj.similarity = item['similarity']
                        set_event_metadata(photo_obj)
                        hasil_foto.append(photo_obj)

                paginator = Paginator(hasil_foto, 12)
                page_obj = paginator.get_page(1)

                pesan = f"Berhasil! Ditemukan {len(hasil_foto)} wajah yang paling mirip."
                berhasil = True
                return render(request, 'photos/test_ai.html', {
                    'pesan': pesan,
                    'berhasil': berhasil,
                    'page_obj': page_obj,
                    'page_range': get_page_range(page_obj),
                    'hasil_foto': page_obj.object_list,
                    'waktu_proses': t1,
                    't1': t1,
                    't2': None,
                })

            else:
                t2_mulai = time.time()
                print("\n" + "-"*60)
                print(f"[REDIS MISS] Key: {cache_key} | T1: {t1} detik")
                print(f"Tindakan: Menjalankan ekstraksi fitur wajah DeepFace...")
                print("-"*60 + "\n")
            # ====================================================================

            # 1. Ekstrak fitur wajah dari foto selfie
            results = DeepFace.represent(
                img_path=full_path,
                model_name='Facenet',
                detector_backend='mediapipe',
                enforce_detection=False
            )

            if results and len(results) > 0:
                selfie_vec = np.array(results[0]["embedding"], dtype=np.float32)
                selfie_vec = l2_normalize(selfie_vec)
                photos_map = {p.id: p for p in PhotoEvent.objects.all()}

                semua_wajah_db = FaceEmbedding.objects.all()
                all_matches = []

                print("\n=== DEBUG REAL PENCARIAN WAJAH (RANKING) ===")
                for wajah in semua_wajah_db:
                    photo_obj = photos_map.get(wajah.photo_id)
                    if photo_obj is None:
            
                        continue

                    db_vec = np.frombuffer(wajah.embedding_data, dtype=np.float32).copy()
                    if db_vec.shape[0] != 128:
                        continue
                    db_vec = l2_normalize(db_vec)

                    cosine_similarity = np.dot(selfie_vec, db_vec) / (np.linalg.norm(selfie_vec) * np.linalg.norm(db_vec))
                    dist_cosine = 1 - cosine_similarity

                    print(f"-> Foto ID: {photo_obj.id} | Threshold: {threshold_real} | Jarak Cosine: {dist_cosine:.4f}")

                    similarity_percent = round(cosine_similarity * 100, 1)
                    all_matches.append({'dist': dist_cosine, 'photo': photo_obj, 'similarity': similarity_percent})
                print("=== END DEBUG RANKING ===\n")

                # 2. URUTKAN (Kecil ke Besar)
                all_matches.sort(key=lambda x: x['dist'])

                # Ambil yang masuk threshold ketat
                best_matches = [m for m in all_matches if m['dist'] <= threshold_real]

                # ====================================================================
                # LOG DATA YANG BERHASIL LOLOS
                # ====================================================================
                print("=== RINGKASAN HASIL FOTO YANG BERHASIL DIDAPATKAN ===")
                print(f"Total Ditemukan: {len(best_matches)} Hasil.")
                for item in best_matches:
                    nama_file = os.path.basename(item['photo'].image.name)
                    print(f"[LOLOS] -> ID: {item['photo'].id} | File: {nama_file} | Jarak Cosine: {item['dist']:.4f}")
                print("=====================================================")
                # ====================================================================

                # 3. Masukkan ke hasil_foto & isi metadata event
                for item in best_matches:
                    photo = item['photo']
                    photo.similarity = item['similarity']
                    set_event_metadata(photo)
                    hasil_foto.append(photo)

                # ====================================================================
                # HITUNG T2 & WAKTU TOTAL (SELALU DIHITUNG, BAIK ADA HASIL MAUPUN TIDAK)
                # ====================================================================
                t2 = round(time.time() - t2_mulai, 4)
                waktu_total = round(t1 + t2, 4)

                # ====================================================================
                # [POIN 3]: SIMPAN HASIL (ID + SIMILARITY) KE REDIS (DURASI 140 HARI)
                # ====================================================================
                if hasil_foto:
                    match_data = [{'id': photo.id, 'similarity': photo.similarity} for photo in hasil_foto]
                    cache.set(cache_key, match_data, 12)
                # ====================================================================

                if hasil_foto:
                    paginator = Paginator(hasil_foto, 12)
                    page_obj = paginator.get_page(1)

                    pesan = f"Berhasil! Ditemukan {len(hasil_foto)} wajah yang paling mirip."
                    berhasil = True
                    return render(request, 'photos/test_ai.html', {
                        'pesan': pesan,
                        'berhasil': berhasil,
                        'page_obj': page_obj,
                        'page_range': get_page_range(page_obj),
                        'hasil_foto': page_obj.object_list,
                        'waktu_proses': t1,
                        't1': t1,
                        't2': None,
                    })
                else:
                    pesan = "Wajah Anda terdeteksi, namun tidak ditemukan di galeri event manapun."

        except Exception as e:
            print(f"Error AI: {e}")
            pesan = "Terjadi kesalahan sistem."
            waktu_total = 0

        finally:
            if os.path.exists(full_path):
                os.remove(full_path)

        return render(request, 'photos/test_ai.html', {
            'pesan': pesan,
            'berhasil': berhasil,
            'hasil_foto': hasil_foto,
            'waktu_proses': waktu_total,
            't1': t1,
            't2': t2,
        })

    return render(request, 'photos/test_ai.html')


# ==========================================
# 2B. VIEW: CARI FOTO SEJENIS (KF-U05, TANPA UPLOAD ULANG)
# ==========================================
def cari_serupa(request, photo_id):
    threshold_real = THRESHOLD
    cache_key = f"cari_serupa_{photo_id}_{threshold_real}"

    t1_mulai = time.time()
    cached_data = cache.get(cache_key)
    t1 = round(time.time() - t1_mulai, 4)
    t2 = None

    if cached_data:
        similarity_map = {item['id']: item['similarity'] for item in cached_data}
        photos_map = {p.id: p for p in PhotoEvent.objects.filter(id__in=similarity_map.keys())}
        hasil_foto = []
        for item in cached_data:
            photo_obj = photos_map.get(item['id'])
            if photo_obj:
                photo_obj.similarity = item['similarity']
                hasil_foto.append(photo_obj)
        waktu_proses = t1
    else:
        t2_mulai = time.time()
        wajah_referensi = FaceEmbedding.objects.filter(photo_id=photo_id).first()
        if not wajah_referensi:
            return render(request, 'photos/test_ai.html', {
                'pesan': 'Data wajah referensi tidak ditemukan.',
                'berhasil': False
            })

        query_vec = np.frombuffer(wajah_referensi.embedding_data, dtype=np.float32).copy()
        query_vec = l2_normalize(query_vec)
        hasil_foto = cari_foto_mirip(query_vec, threshold_real=threshold_real, exclude_photo_id=photo_id)

        t2 = round(time.time() - t2_mulai, 4)
        waktu_proses = round(t1 + t2, 4)

        if hasil_foto:
            match_data = [{'id': photo.id, 'similarity': photo.similarity} for photo in hasil_foto]
            cache.set(cache_key, match_data, 12096000)

    for photo in hasil_foto:
        set_event_metadata(photo)

    request.session['last_search_cache_key'] = cache_key

    if not hasil_foto:
        return render(request, 'photos/test_ai.html', {
            'pesan': "Tidak ditemukan foto lain yang sejenis.",
            'berhasil': False
        })

    paginator = Paginator(hasil_foto, 12)
    page_obj = paginator.get_page(1)

    return render(request, 'photos/test_ai.html', {
        'pesan': f"Berhasil! Ditemukan {len(hasil_foto)} foto sejenis.",
        'berhasil': True,
        'page_obj': page_obj,
        'page_range': get_page_range(page_obj),
        'hasil_foto': page_obj.object_list,
        'waktu_proses': waktu_proses,
        't1': t1,
        't2': t2,
    })


# ==========================================
# 2C. VIEW: GANTI HALAMAN HASIL PENCARIAN (PAGINATION)
# ==========================================
def ganti_halaman(request):
    cache_key = request.session.get('last_search_cache_key')
    cached_data = cache.get(cache_key) if cache_key else None

    if not cached_data:
        return render(request, 'photos/test_ai.html', {
            'pesan': 'Sesi pencarian sudah habis, silakan upload ulang foto.',
            'berhasil': False,
            'waktu_proses': 0,
        })

    similarity_map = {item['id']: item['similarity'] for item in cached_data}
    photos_map = {p.id: p for p in PhotoEvent.objects.filter(id__in=similarity_map.keys())}

    hasil_foto_urut = []
    for item in cached_data:
        photo_obj = photos_map.get(item['id'])
        if photo_obj:
            photo_obj.similarity = item['similarity']
            set_event_metadata(photo_obj)
            hasil_foto_urut.append(photo_obj)

    paginator = Paginator(hasil_foto_urut, 12)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    return render(request, 'photos/test_ai.html', {
        'pesan': f"Ditemukan {len(hasil_foto_urut)} wajah yang paling mirip.",
        'berhasil': True,
        'page_obj': page_obj,
        'page_range': get_page_range(page_obj),
        'hasil_foto': page_obj.object_list,
        'waktu_proses': 0,
    })


# ==========================================
# 3. FUNGSI PENGALIHAN URL
# ==========================================
def index(request): return test_ai(request)
def landing_page(request): return test_ai(request)
def home(request): return test_ai(request)


# ==========================================
# DEMO: PEMBUKTIAN KONSEP CROPPING MANUAL
# ==========================================
def demo_crop_manual(request):
    subjek_terpilih = request.GET.get('subjek')

    data_config = {
        'alya': {
            'selfie': 'manual_Selfie.jpg',
            'foto': ['manual_1074.jpg', 'manual_1075.jpg', 'manual_1077.jpg', 'manual_1079.jpg', 'manual_1156.jpg', 'manual_554.JPG'],
        },
        'ira': {
            'selfie': 'manual_selfie.jpeg',
            'foto': ['manual_740.jpeg', 'manual_741.jpeg', 'manual_894.jpeg', 'manual_558.jpg'],
        },
        'fian': {
            'selfie': 'manual_selfie.jpeg',
            'foto': ['manual_741.jpeg', 'manual_894.jpeg', 'manual_556.JPG'],
        },
        'dida': {
            'selfie': 'manual_selfie.jpeg',
            'foto': ['manual_448.jpeg', 'manual_739.jpeg', 'manual_738.jpeg', 'manual_554.jpg'],
        },
    }

    hasil = None
    error = None

    if subjek_terpilih and subjek_terpilih in data_config:
        try:
            cfg = data_config[subjek_terpilih]
            folder = os.path.join(settings.MEDIA_ROOT, 'demo_crop_manual', subjek_terpilih)
            selfie_path = os.path.join(folder, cfg['selfie'])

            if not os.path.exists(selfie_path):
                error = f"File selfie tidak ditemukan: {cfg['selfie']}"
            else:
                # Ekstrak selfie
                selfie_hasil = DeepFace.represent(
                    img_path=selfie_path,
                    model_name='Facenet',
                    detector_backend='skip',
                    enforce_detection=False
                )
                selfie_vec = l2_normalize(np.array(selfie_hasil[0]['embedding'], dtype=np.float32))

                hasil = []
                for f in cfg['foto']:
                    foto_path = os.path.join(folder, f)
                    if not os.path.exists(foto_path):
                        continue

                    # Ekstrak embedding dari foto CROP
                    r = DeepFace.represent(
                        img_path=foto_path,
                        model_name='Facenet',
                        detector_backend='skip',
                        enforce_detection=False
                    )
                    vec = l2_normalize(np.array(r[0]['embedding'], dtype=np.float32))
                    cos_sim = np.dot(selfie_vec, vec) / (np.linalg.norm(selfie_vec) * np.linalg.norm(vec))

                    # Ambil ID dari nama file crop (manual_1074.jpg -> 1074)
                    match = re.search(r'manual_(\d+)', f)
                    url_foto_asli = None
                    if match:
                        photo_id_asli = int(match.group(1))
                        photo_asli = PhotoEvent.objects.filter(id=photo_id_asli).first()
                        if photo_asli and photo_asli.image:
                            url_foto_asli = photo_asli.image.url  # ← FOTO ASLI (utuh)

                    hasil.append({
                        'nama_file': f,
                        'similarity': round(cos_sim * 100, 1),
                        'jarak': round(1 - cos_sim, 4),
                        # ✅ TAMPILKAN FOTO CROP
                        'url_foto_crop': f'/media/demo_crop_manual/{subjek_terpilih}/{f}',
                        # ✅ LINK KE FOTO ASLI (utuh)
                        'url_foto_asli': url_foto_asli,
                    })
                hasil.sort(key=lambda x: -x['similarity'])

        except Exception as e:
            error = f"Terjadi kesalahan: {str(e)}"

    return render(request, 'photos/demo_crop_manual.html', {
        'subjek_terpilih': subjek_terpilih,
        'hasil': hasil,
        'error': error,
    })