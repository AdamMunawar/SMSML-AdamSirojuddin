import argparse
import pandas as pd
import os
import json
import shutil
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from mlflow.models.signature import infer_signature
from sklearn.utils import estimator_html_repr 

def train_and_tune_model(data_dir):
    print(f"[INFO] Memulai Hyperparameter Tuning. Folder Data: {data_dir}")
    
    local_output_dir = "local_artifacts_tuning"
    os.makedirs(local_output_dir, exist_ok=True)

    # --- LOGIKA OTOMATIS (HYBRID) ---
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"[INFO] Terdeteksi Cloud URI. Tracking ke: DagsHub")
    else:
        mlflow.set_tracking_uri("") 
        print(f"[INFO] Tidak ada Cloud URI. Tracking ke: LOCALHOST")

    # --- LOAD DATA ---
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

    print("[INFO] Memulai Tuning dengan GridSearchCV...")

    with mlflow.start_run(run_name="RF_Hyperparameter_Tuning"):
        
        # 1. Grid Search
        rf = RandomForestClassifier(random_state=42)
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [10, 20]
        }
        
        grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='accuracy', verbose=1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        print(f"[RESULT] Parameter Terbaik: {best_params}")
        
        # 2. Log Metrics & Params (Manual)
        for param_name, param_value in best_params.items():
            mlflow.log_param(f"best_{param_name}", param_value)
            
        predictions = best_model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        
        # --- ARTEFAK MANUAL LENGKAP ---

        # A. Artefak JSON
        metrics_data = {
            "best_params": best_params,
            "metrics": {"accuracy": acc, "f1_score": f1}
        }
        json_path = os.path.join(local_output_dir, "metric_info.json") 
        with open(json_path, "w") as f:
            json.dump(metrics_data, f, indent=4)
        mlflow.log_artifact(json_path)
        
        # B. Artefak Gambar Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt='d', cmap='Blues')
        plt.title(f"Confusion Matrix (Tuned Acc: {acc:.2f})")
        plot_path = os.path.join(local_output_dir, "training_confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # C. Artefak HTML Estimator
        try:
            html_content = estimator_html_repr(best_model)
            html_path = os.path.join(local_output_dir, "estimator.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            mlflow.log_artifact(html_path)
        except Exception as e:
            print(f"[WARN] Gagal membuat estimator.html: {e}")

        # D. Log Model (METODE "PAKSA" UPLOAD)
        # Langkah 1: Simpan model secara lokal dulu (Generate MLmodel, conda.yaml, dll)
        temp_model_dir = "temp_model_tuned"
        if os.path.exists(temp_model_dir):
            shutil.rmtree(temp_model_dir)
            
        signature = infer_signature(X_train, predictions)
        mlflow.sklearn.save_model(best_model, temp_model_dir, signature=signature)
        
        # Langkah 2: Upload FOLDER tersebut menggunakan log_artifacts (jamak)
        # Ini memaksa MLflow menganggapnya sebagai kumpulan file biasa, yang lebih sukses terkirim.
        mlflow.log_artifacts(temp_model_dir, artifact_path="model")
        
        print("[SUCCESS] Tuning selesai. Folder 'model' dipaksa upload via log_artifacts.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".") 
    args = parser.parse_args()
    
    train_and_tune_model(args.data_dir)