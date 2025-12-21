# Workflow-CI/MLProject/modelling.py
import argparse
import pandas as pd
import os
import json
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
import dagshub

def train_model(data_dir, n_estimators, max_depth):
    print(f"[INFO] Memulai Training. Folder Data: {data_dir}")
    
    # --- SETUP OUTPUT LOKAL ---
    local_output_dir = "local_artifacts"
    os.makedirs(local_output_dir, exist_ok=True)

    # --- SETUP DAGSHUB ---
    # Kita inisialisasi, tapi tidak memaksa set_experiment di sini
    # Biarkan CLI yang menentukan nama eksperimennya
    dagshub.init(repo_owner='AdamMunawar', 
                 repo_name='SMSML_Muhammad-Adam-Sirojuddin-Munawar', 
                 mlflow=True)
    
    # --- LOAD DATA ---
    try:
        data_path = os.path.join(data_dir, "clean_datasets.csv")
        df = pd.read_csv(data_path)
        X = df.drop(columns=['target', 'category', 'date', 'station', 'critical_pollutant_parameter', 'max', '_id', 'data_period'], errors='ignore')
        y = df['target']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    except FileNotFoundError:
        print(f"[ERROR] File clean_datasets.csv tidak ditemukan di {data_dir}")
        return

    # --- TRAINING & TRACKING ---
    # PERBAIKAN: Gunakan nested=True atau biarkan kosong agar mendeteksi run dari CLI
    # Jika dijalankan via 'mlflow run', dia akan pakai Run ID yang sudah ada.
    # Jika dijalankan manual 'python ...', dia akan bikin run baru.
    
    print("[INFO] Memulai MLflow Run...")
    
    # Hapus argumen 'run_name' agar tidak konflik dengan ID dari CLI
    with mlflow.start_run():
        
        # A. Log Parameter
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        # B. Train Model
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        clf.fit(X_train, y_train)
        
        # Simpan Model Lokal
        joblib.dump(clf, os.path.join(local_output_dir, "model_rf.joblib"))
        
        # C. Evaluasi
        predictions = clf.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        
        print(f"[RESULT] Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        
        # D. Artifacts (JSON & Image)
        metrics_data = {"accuracy": acc, "params": {"n_estimators": n_estimators}}
        json_path = os.path.join(local_output_dir, "metric_info.json")
        with open(json_path, "w") as f:
            json.dump(metrics_data, f, indent=4)
        mlflow.log_artifact(json_path)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt='d', cmap='Blues')
        plot_path = os.path.join(local_output_dir, "confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # F. Log Model & SIMPAN RUN ID (WAJIB BUAT DOCKER)
        signature = infer_signature(X_train, predictions)
        mlflow.sklearn.log_model(clf, "model", signature=signature)
        
        # --- PENTING: ID UNTUK CI/CD ---
        run_id = mlflow.active_run().info.run_id
        with open("last_run_id.txt", "w") as f:
            f.write(run_id)
        print(f"[CI-CD] Run ID disimpan ke last_run_id.txt: {run_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".") 
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()
    
    train_model(args.data_dir, args.n_estimators, args.max_depth)