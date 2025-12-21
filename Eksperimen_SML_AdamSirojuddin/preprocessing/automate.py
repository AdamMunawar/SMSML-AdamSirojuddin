import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split # Tambahan import

# --- KONFIGURASI PATH ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)

# Pastikan nama folder dan file ini SAMA PERSIS dengan struktur Windows Anda
RAW_DATA_PATH = os.path.join(PARENT_DIR, 'AirQualityJakarta_raw', 'AirQualityJakartaData.csv') 
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'AirQualityJakarta_preprocessing')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'clean_datasets.csv')

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File raw data tidak ditemukan di: {path}")
    print(f"[INFO] Loading data from {path}...")
    return pd.read_csv(path)

def preprocess_data(df):
    print("[INFO] Starting preprocessing...")
    
    # --- FIX UTAMA: Standarisasi Nama Kolom ---
    # Paksa semua header jadi huruf kecil agar cocok dengan script
    # PM10 -> pm10, Category -> category
    df.columns = df.columns.str.lower()
    
    # Definisi Kolom Polutan (Sekarang sudah pasti lowercase)
    # Saya tambahkan 'pm25' karena di notebook anda ada
    pollutants = ['pm10', 'pm25', 'so2', 'co', 'o3', 'no2'] 
    
    # Buat copy agar data asli aman
    df_clean = df.copy()

    # A. Handling Dirty Values & Type Conversion
    available_pollutants = [col for col in pollutants if col in df_clean.columns]
    
    if not available_pollutants:
        print("[WARNING] Tidak ada kolom polutan yang cocok! Cek nama kolom CSV.")
    
    for col in available_pollutants:
        # Ubah ke string dulu untuk replace karakter aneh
        df_clean[col] = df_clean[col].astype(str).replace(["-", "---", ""], np.nan)
        # Paksa ubah ke tipe numerik (Float)
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # B. Handling Missing Values (Imputation)
    for col in available_pollutants:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)

    # C. Handling Target (Category)
    # Gunakan 'category' (lowercase) karena sudah di-lower di atas
    if 'category' in df_clean.columns:
        df_clean = df_clean[df_clean['category'] != 'TIDAK ADA DATA']
        df_clean = df_clean.dropna(subset=['category'])

        # 2. Standarisasi Teks
        df_clean['category'] = df_clean['category'].str.upper().str.strip().str.replace(' ', '_')

        # 3. Label Encoding
        label_map = {
            'GOOD': 0, 
            'MEDIUM': 1, 
            'UNHEALTHY': 2, 
            'VERY_UNHEALTHY': 3,
            'HAZARDOUS': 4
        }
        # Filter hanya data yang ada di map
        df_clean = df_clean[df_clean['category'].isin(label_map.keys())]
        df_clean['target'] = df_clean['category'].map(label_map)
    else:
        print("[WARNING] Kolom 'category' tidak ditemukan!")

    # D. Feature Selection & Splitting (Simulasi untuk Validasi)
    if 'target' in df_clean.columns:
        features = available_pollutants
        X = df_clean[features]
        y = df_clean['target']
        
        # Split Data 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print(f"Split Validation - Shape Train: {X_train.shape}, Shape Test: {X_test.shape}")
        
        # VALIDASI FINAL: Cek apakah features (X) punya kolom?
        if X_train.shape[1] == 0:
             raise ValueError("Fitur kosong! Preprocessing gagal mengonversi angka.")

    print("--- Preprocessing Selesai ---")
    print(df_clean.info())
    
    return df_clean

def save_data(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Data bersih disimpan di: {output_path}")

if __name__ == "__main__":
    try:
        df = load_data(RAW_DATA_PATH)
        df_clean = preprocess_data(df)
        save_data(df_clean, OUTPUT_FILE)
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")
        # Print error lengkap biar ketahuan baris berapa
        import traceback
        traceback.print_exc()
        exit(1)