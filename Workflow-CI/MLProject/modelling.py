import argparse
import pandas as pd
import os
import json
import shutil
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from mlflow.models.signature import infer_signature

def train_model(data_dir, n_estimators, max_depth):
    print(f"[INFO] Memulai Training. Folder Data: {data_dir}")
    
    local_output_dir = "local_artifacts"
    os.makedirs(local_output_dir, exist_ok=True)

    # --- LOGIKA OTOMATIS (HYBRID) ---
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"[INFO] Terdeteksi Cloud URI. Tracking ke: DagsHub")
    else:
        mlflow.set_tracking_uri("") 
        print(f"[INFO] Tidak ada Cloud URI. Tracking ke: LOCALHOST")
    
    # --- LOAD DATA (Robust Path Check) ---
    path_root = os.path.join(data_dir, "clean_datasets.csv")
    path_subfolder = os.path.join(data_dir, "AirQualityJakarta_preprocessing", "clean_datasets.csv")
    
    if os.path.exists(path_root):
        data_path = path_root
    elif os.path.exists(path_subfolder):
        data_path = path_subfolder
    else:
        print(f"[ERROR] File clean_datasets.csv tidak ditemukan di {path_root} atau {path_subfolder}")
        return

    try:
        df = pd.read_csv(data_path)
        X = df.drop(columns=['target', 'category', 'date', 'station', 'critical_pollutant_parameter', 'max', '_id', 'data_period'], errors='ignore')
        y = df['target']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    except Exception as e:
        print(f"[ERROR] Gagal membaca data: {e}")
        return

    print("[INFO] Memulai MLflow Run...")

    # WAJIB AUTOLOG (Syarat Basic Reviewer)
    mlflow.autolog() 

    with mlflow.start_run() as run:
        
        # Train Model
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        clf.fit(X_train, y_train)
        
        # --- MANUAL LOGGING (Syarat Advance) ---
        predictions = clf.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        
        # Artefak 1: JSON
        metrics_data = {"accuracy": acc, "params": {"n_estimators": n_estimators}}
        json_path = os.path.join(local_output_dir, "metric_info.json")
        with open(json_path, "w") as f:
            json.dump(metrics_data, f, indent=4)
        mlflow.log_artifact(json_path)
        
        # Artefak 2: Gambar
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt='d', cmap='Blues')
        plot_path = os.path.join(local_output_dir, "confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # --- LOG MODEL (METODE "PAKSA" UPLOAD) ---
        # Kita gunakan metode yang sama dengan tuning agar folder 'model' muncul sempurna
        
        local_model_path = "model_docker_staging"
        if os.path.exists(local_model_path):
            shutil.rmtree(local_model_path)
        
        signature = infer_signature(X_train, predictions)
        
        # 1. Simpan ke harddisk lokal dulu (Penting buat Docker juga)
        mlflow.sklearn.save_model(clf, local_model_path, signature=signature)
        print(f"[INFO] Model disimpan lokal di: {local_model_path}")

        # 2. Upload FOLDER tersebut ke DagsHub sebagai artifacts biasa
        # Ini bypass bug S3 log_model
        mlflow.log_artifacts(local_model_path, artifact_path="model")
        
        print(f"[INFO] Run Selesai.")
        
        run_id = run.info.run_id
        with open("last_run_id.txt", "w") as f:
            f.write(run_id)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".") 
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()
    
    train_model(args.data_dir, args.n_estimators, args.max_depth)