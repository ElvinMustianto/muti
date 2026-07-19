from pymongo import MongoClient

# Gunakan connection string yang dari gambar, ditambahkan password-nya
connection_string = "mongodb+srv://tiaranurazm_db_user:hometownchachacha@clustermuti.mlnz2g4.mongodb.net/?appName=ClusterMuti"

try:
    # tlsAllowInvalidCertificates=True ini adalah kunci untuk bypass SSL handshake di Windows
    client = MongoClient(connection_string, tlsAllowInvalidCertificates=True)
    
    # Tes koneksi
    client.admin.command('ping')
    print("✅ BERHASIL! Koneksi Atlas sudah stabil.")
except Exception as e:
    print(f"❌ Masih gagal: {e}")

db = client['db_tugasakhir'] 
koleksi_foto = db['data_foto_pelari']

def simpan_vektor_wajah(nama_file, vektor):
    print("Fungsi simpan dipanggil!")
    data = {"nama_file": nama_file, "vektor": vektor}
    return koleksi_foto.insert_one(data)