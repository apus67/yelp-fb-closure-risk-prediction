"""
Script kiểm tra tính tái lập (Reproducibility Check) cho mô hình Random Forest & SMOTE.
Đồ án môn học: Data Analyst in Business
Biến mục tiêu: Event (1: Đóng cửa, 0: Còn hoạt động)
"""

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "splits"
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

def main():
    print("===============================================================")
    print("      KIỂM TRA KHẢ NĂNG CHẠY LẠI CODE (REPRODUCIBILITY CHECK)  ")
    print("===============================================================")
    
    # 1. Nạp dữ liệu
    print("1. Đang nạp dữ liệu Train/Test...")
    X_train_smote = pd.read_csv(DATA_DIR / "X_train_smote.csv")
    y_train_smote = pd.read_csv(DATA_DIR / "y_train_smote.csv")["Event"].values.ravel()
    X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["Event"].values.ravel()

    # Siêu tham số tối ưu sau SMOTE
    best_params = {
        'n_estimators': 100,
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'max_features': 'sqrt'
    }

    # 2. Lần chạy thứ nhất (Run 1)
    print("\n2. Huấn luyện Mô hình Lần 1 (Run 1)...")
    rf_run1 = RandomForestClassifier(**best_params, random_state=SEED, n_jobs=-1)
    rf_run1.fit(X_train_smote, y_train_smote)
    pred_run1 = rf_run1.predict(X_test)
    prob_run1 = rf_run1.predict_proba(X_test)[:, 1]

    metrics_run1 = {
        'Accuracy': accuracy_score(y_test, pred_run1),
        'Precision': precision_score(y_test, pred_run1, zero_division=0),
        'Recall': recall_score(y_test, pred_run1, zero_division=0),
        'F1-Score': f1_score(y_test, pred_run1, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, prob_run1)
    }

    # 3. Lần chạy thứ hai (Run 2)
    print("3. Huấn luyện Mô hình Lần 2 (Run 2 - Huấn luyện độc lập từ đầu)...")
    rf_run2 = RandomForestClassifier(**best_params, random_state=SEED, n_jobs=-1)
    rf_run2.fit(X_train_smote, y_train_smote)
    pred_run2 = rf_run2.predict(X_test)
    prob_run2 = rf_run2.predict_proba(X_test)[:, 1]

    # 4. Đo lường mức độ đồng nhất
    match_rate = np.mean(pred_run1 == pred_run2)
    max_prob_diff = np.max(np.abs(prob_run1 - prob_run2))

    print("\n---------------- KẾT QUẢ KIỂM TRA ĐỘ ĐỒNG NHẤT ----------------")
    print(f"-> Tỷ lệ khớp nhãn dự đoán giữa 2 lần chạy : {match_rate * 100:.2f}%")
    print(f"-> Sai số xác suất tuyệt đối lớn nhất      : {max_prob_diff:.2e}")
    print("\nChỉ số hiệu năng mô hình (Tập Test):")
    for k, v in metrics_run1.items():
        print(f"   * {k:<12}: {v:.4f}")

    # 5. Khẳng định điều kiện (Assertion)
    assert match_rate == 1.0, "LỖI: Tỷ lệ nhãn dự đoán không khớp 100%!"
    assert np.allclose(prob_run1, prob_run2, atol=1e-5), "LỖI: Sai số xác suất vượt quá 1e-5!"

    print("\n XÁC NHẬN: MÃ NGUỒN CHẠY LẠI ĐƯỢC 100% ĐỒNG NHẤT (REPRODUCIBILITY PASSED)!")
    print("===============================================================\n")

if __name__ == "__main__":
    main()
