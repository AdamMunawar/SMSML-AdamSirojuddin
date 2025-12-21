# Membangun_model/modelling_tuning.py
import argparse
import pandas as pd
import os
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from mlflow.models.signature import infer_signature
import dagshub

def train_tuning(data_dir):
    print(f"[INFO] Memulai Hyperparameter Tuning. Folder Data: {data_dir}")
    
    # --- 0. SETUP OUTPUT LOKAL ---
    local_output_dir = "local_artifacts_tuning"
    os.makedirs(local_output_dir, exist_ok=True)

    # --- 1. SETUP DAGSHUB ---
    dagshub.init(repo_owner='AdamMunawar', 
                 repo_name='SMSML_Muhammad-Adam-Sirojuddin-Munawar', 
                 mlflow=True)
    
    # Set Experiment terpisah agar rapi
    mlflow.set_experiment("Jakarta_Air_Quality_Tuning")
    
    # --- 2. LOAD DATA ---
    try:
        data_path = os.path.join(data_dir, "clean_datasets.csv")
        print(f"[INFO] Membaca data: {data_path}")
        df = pd.read_csv(data_path)
        
        X = df.drop(columns=['target', 'category', 'date', 'station', 'critical_pollutant_parameter', 'max', '_id', 'data_period'], errors='ignore')
        y = df['target']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
    except FileNotFoundError:
        print(f"[ERROR] File clean_datasets.csv tidak ditemukan di {data_dir}")
        return

    # --- 3. MULAI TUNING & TRACKING ---
    with mlflow.start_run(run_name="RandomForest_GridSearch"):
        
        print("[INFO] Sedang melakukan Grid Search (ini mungkin memakan waktu)...")
        
        # A. Definisi Grid Parameter
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
        
        rf = RandomForestClassifier(random_state=42)
        
        # Jalankan Grid Search (CV=3 biar agak cepat)
        grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        # Ambil Model Terbaik
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"[INFO] Tuning Selesai. Params Terbaik: {best_params}")

        # B. Log Parameter Terbaik (Manual - Syarat Advanced)
        mlflow.log_params(best_params)
        
        # C. Evaluasi Model Terbaik
        predictions = best_model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        
        print(f"[RESULT] Best Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        
        # D. Log Metrics (Manual)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        
        # Simpan Model Lokal
        joblib.dump(best_model, os.path.join(local_output_dir, "best_model_rf.joblib"))

        # E. Artifact 1: Tuning Results (JSON)
        tuning_info = {
            "best_params": best_params,
            "best_accuracy": acc,
            "best_f1": f1,
            "grid_searched": param_grid
        }
        json_path = os.path.join(local_output_dir, "tuning_results.json")
        with open(json_path, "w") as f:
            json.dump(tuning_info, f, indent=4)
        mlflow.log_artifact(json_path)
        
        # F. Artifact 2: Confusion Matrix (Image)
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens') # Pakai warna beda biar kelihatan bedanya
        plt.title(f"Tuned Model CM (Acc: {acc:.2f})")
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        plot_path = os.path.join(local_output_dir, "confusion_matrix_tuned.png")
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # G. Artifact 3: Feature Importance (Bonus Artifact biar makin Advanced)
        importances = best_model.feature_importances_
        feature_names = X.columns
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances, y=feature_names)
        plt.title("Feature Importance (Tuned Model)")
        plt.tight_layout()
        
        fi_path = os.path.join(local_output_dir, "feature_importance.png")
        plt.savefig(fi_path)
        plt.close()
        mlflow.log_artifact(fi_path)

        # H. Log Model Akhir
        signature = infer_signature(X_train, predictions)
        mlflow.sklearn.log_model(best_model, "model_tuned", signature=signature)
        
        print("[SUCCESS] Tuning selesai. Cek DagsHub untuk Artefak Lengkap!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".") 
    args = parser.parse_args()
    
    train_tuning(args.data_dir)