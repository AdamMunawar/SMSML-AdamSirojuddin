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
import dagshub # Library wajib

def train_model(data_dir, n_estimators, max_depth):
    print(f"[INFO] Memulai Training. Folder Data: {data_dir}")
    
    # --- 0. SETUP OUTPUT LOKAL (BACKUP) ---
    local_output_dir = "local_artifacts"
    os.makedirs(local_output_dir, exist_ok=True)

    # --- 1. SETUP DAGSHUB (Cara Elegan) ---
    # Ini otomatis setup MLflow tracking URI & Auth
    dagshub.init(repo_owner='AdamMunawar', 
                 repo_name='SMSML_Muhammad-Adam-Sirojuddin-Munawar', 
                 mlflow=True)
    
    mlflow.set_experiment("Jakarta_Air_Quality_Advanced")
    
    # --- 2. LOAD DATA ---
    try:
        # Load single file output dari Kriteria 1
        data_path = os.path.join(data_dir, "clean_datasets.csv")
        print(f"[INFO] Membaca data: {data_path}")
        df = pd.read_csv(data_path)
        
        # Split Data (Wajib dilakukan di sini karena input cuma 1 file)
        X = df.drop(columns=['target', 'category', 'date', 'station', 'critical_pollutant_parameter', 'max', '_id', 'data_period'], errors='ignore')
        y = df['target']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
    except FileNotFoundError:
        print(f"[ERROR] File clean_datasets.csv tidak ditemukan di {data_dir}")
        return

    # --- 3. TRAINING & TRACKING ---
    # Kita TIDAK pakai autolog() agar memenuhi syarat Advanced (Manual Logging)
    with mlflow.start_run(run_name="RandomForest_Manual_Log"):
        
        # A. Log Parameter (Manual)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        # B. Train Model
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        clf.fit(X_train, y_train)
        
        # Simpan Model Lokal (.joblib)
        joblib.dump(clf, os.path.join(local_output_dir, "model_rf.joblib"))
        
        # C. Evaluasi & Log Metrics (Manual)
        predictions = clf.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        
        print(f"[RESULT] Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        
        # D. Artifact 1: JSON Info (Manual)
        metrics_data = {
            "model_type": "RandomForest",
            "accuracy": acc,
            "params": {"n_estimators": n_estimators, "max_depth": max_depth}
        }
        json_path = os.path.join(local_output_dir, "metric_info.json")
        with open(json_path, "w") as f:
            json.dump(metrics_data, f, indent=4)
        mlflow.log_artifact(json_path) # Upload ke DagsHub
        
        # E. Artifact 2: Confusion Matrix Image (Manual - Syarat WAJIB Advanced)
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"Confusion Matrix (Acc: {acc:.2f})")
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        plot_path = os.path.join(local_output_dir, "confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path) # Upload ke DagsHub

        # F. Log Model (MLflow format)
        signature = infer_signature(X_train, predictions)
        mlflow.sklearn.log_model(clf, "model", signature=signature)
        
        print("[SUCCESS] Training selesai. Cek DagsHub!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".") 
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()
    
    train_model(args.data_dir, args.n_estimators, args.max_depth)