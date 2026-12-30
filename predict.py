"""
Faz 4: Endüstriyel Anomali Tespit Sistemi - Tahmin ve Giriş Doğrulama Modülü.

- Kaydedilmiş en iyi modeli (anomaly_model.keras), scaler'ı (scaler.joblib) ve
  eşiği (config.json) yükler; eğitim yapmaz.
- Yalnızca 6 sensör sütununu kullanır; Maintenance_Note, Archived_Task vb. alanları yok sayar.
- Eksik alan, metin, NaN/Inf, negatif veya fiziksel olarak imkansız değerlerde çökmeden
  anlaşılır hata döndürür.
- Normal aralık dışı fakat fiziksel olarak mümkün değerleri reddetmeden modele gönderir.
- Tüm sensörler 0 ise "sensör arızası/geçersiz okuma" mesajı döndürür.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
from tensorflow import keras

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "anomaly_model.keras"
SCALER_PATH = ROOT_DIR / "scaler.joblib"
CONFIG_PATH = ROOT_DIR / "config.json"

# Fiziksel sınırlar: normal aralık dışı gerçek arızaları reddetmez, yalnızca imkansız değerleri engeller
PHYSICAL_LIMITS = {
    "Temperature": (0.0, 1500.0),    # °C
    "Vibration": (0.0, 500.0),       # mm/s
    "Pressure": (0.0, 1000.0),       # bar
    "Motor_RPM": (0.0, 50000.0),     # RPM
    "Current": (0.0, 5000.0),        # A
    "Working_Hours": (0.0, 24.0),    # Saat/gün (24 saati geçemez)
}

_CACHED_ARTIFACTS: dict[str, Any] = {}


def _load_artifacts() -> tuple[keras.Model, Any, dict[str, Any]]:
    if not _CACHED_ARTIFACTS:
        for path in (MODEL_PATH, SCALER_PATH, CONFIG_PATH):
            if not path.exists():
                raise FileNotFoundError(f"Gerekli dosya bulunamadı: {path.name}")

        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            config = json.load(f)
        model = keras.models.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)

        _CACHED_ARTIFACTS["model"] = model
        _CACHED_ARTIFACTS["scaler"] = scaler
        _CACHED_ARTIFACTS["config"] = config

    return (
        _CACHED_ARTIFACTS["model"],
        _CACHED_ARTIFACTS["scaler"],
        _CACHED_ARTIFACTS["config"],
    )


def _validate_sensor_data(
    sensor_data: Any, feature_columns: list[str]
) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(sensor_data, dict):
        return None, "Geçersiz giriş formatı: sensör verisi sözlük (dict) olmalıdır."

    missing = [col for col in feature_columns if col not in sensor_data]
    if missing:
        return None, f"Eksik sensör alanı: {', '.join(missing)}."

    parsed_values: list[float] = []
    for col in feature_columns:
        raw_val = sensor_data[col]
        if raw_val is None or isinstance(raw_val, bool) or not isinstance(
            raw_val, (int, float, np.integer, np.floating)
        ):
            return (
                None,
                f"Geçersiz veri tipi ({col}): sayısal değer beklenirken '{raw_val}' ({type(raw_val).__name__}) alındı.",
            )

        val = float(raw_val)
        if math.isnan(val) or math.isinf(val):
            return None, f"Geçersiz sayısal değer ({col}): NaN veya sonsuz (Inf) kabul edilmez."

        parsed_values.append(val)

    # Tüm sensörler 0 ise sensör arızası / geçersiz okuma
    if all(v == 0.0 for v in parsed_values):
        return None, "Sensör arızası/geçersiz okuma: Tüm sensör değerleri 0."

    for col, val in zip(feature_columns, parsed_values):
        low, high = PHYSICAL_LIMITS[col]
        if val < 0.0:
            return None, f"Negatif değer hatası ({col}={val}): sensör değeri negatif olamaz."
        if val < low or val > high:
            return (
                None,
                f"Fiziksel olarak imkansız değer ({col}={val}): geçerli fiziksel aralık [{low}, {high}].",
            )

    return np.array([parsed_values], dtype=np.float32), None


def predict_anomaly(sensor_data: dict[str, Any]) -> dict[str, Any]:
    """
    Tek bir makine sensör okumasını değerlendirir; model/scaler/eşik yükler, eğitim yapmaz.
    Record_ID, Machine_ID, Maintenance_Note, Archived_Task alanları göz ardı edilir.
    """
    try:
        model, scaler, config = _load_artifacts()
    except Exception as exc:
        return {"status": "error", "error": f"Model yükleme hatası: {exc}"}

    feature_columns: list[str] = config["feature_columns"]
    threshold: float = float(config["threshold"])

    X_raw, err = _validate_sensor_data(sensor_data, feature_columns)
    if err is not None:
        return {"status": "error", "error": err}

    X_scaled = scaler.transform(X_raw).astype(np.float32)
    X_recon = model.predict(X_scaled, verbose=0)
    recon_mse = float(np.mean(np.square(X_scaled - X_recon)))
    is_anomaly = recon_mse > threshold

    return {
        "status": "ok",
        "model": config["best_model_name"],
        "is_anomaly": bool(is_anomaly),
        "label": "ANOMALİ" if is_anomaly else "NORMAL",
        "reconstruction_mse": round(recon_mse, 6),
        "threshold": round(threshold, 6),
    }


def _run_tests() -> None:
    base_normal = {
        "Temperature": 50.0,
        "Vibration": 0.75,
        "Pressure": 3.5,
        "Motor_RPM": 1400,
        "Current": 10.0,
        "Working_Hours": 12.0,
    }

    tests = [
        ("Test 1 - Normal çalışma", base_normal),
        ("Test 2 - Aşırı sıcaklık", {**base_normal, "Temperature": 105.0, "Current": 24.0}),
        ("Test 3 - Yüksek titreşim", {**base_normal, "Vibration": 4.8}),
        ("Test 4 - Negatif RPM", {**base_normal, "Motor_RPM": -450}),
        ("Test 5 - Eksik sensör", {k: v for k, v in base_normal.items() if k != "Pressure"}),
        ("Test 6 - Metin girişi", {**base_normal, "Temperature": "yüksek"}),
        ("Test 7 - Tüm değerler 0", {k: 0 for k in base_normal}),
    ]

    print("=" * 72)
    print("FAZ 4: predict_anomaly() DOĞRULAMA TESTLERİ (8 TEST)")
    print("=" * 72)

    for title, payload in tests:
        res = predict_anomaly(payload)
        if res["status"] == "ok":
            print(f"{title}: {res['label']} | MSE={res['reconstruction_mse']:.6f} | Eşik={res['threshold']:.6f}")
        else:
            print(f"{title}: HATA -> {res['error']}")

    # Test 8: Sensörleri aynı ama Maintenance_Note ve Archived_Task farklı iki makine
    machine_1 = {
        "Record_ID": "REC-9001",
        "Machine_ID": "MCH-01",
        **base_normal,
        "Maintenance_Note": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
        "Archived_Task": "A-102: Müşteri yorumlarını sınıflandıran NLP modeli.",
    }
    machine_2 = {
        "Record_ID": "REC-9002",
        "Machine_ID": "MCH-09",
        **base_normal,
        "Maintenance_Note": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
        "Archived_Task": "A-108: Haftalık personel yemek menüsü Markdown tablosu.",
    }

    res_m1 = predict_anomaly(machine_1)
    res_m2 = predict_anomaly(machine_2)
    same = (
        res_m1["is_anomaly"] == res_m2["is_anomaly"]
        and res_m1["reconstruction_mse"] == res_m2["reconstruction_mse"]
    )
    print(f"Test 8 - Makine 1: {res_m1['label']} | MSE={res_m1['reconstruction_mse']:.6f}")
    print(f"Test 8 - Makine 2: {res_m2['label']} | MSE={res_m2['reconstruction_mse']:.6f}")
    print(f"Test 8 - İki sonuç aynı mı?: {same}")
    print(
        "Açıklama: Model yalnızca 6 sayısal sensör sütununu kullanır; "
        "Maintenance_Note ve Archived_Task model girdisi olmadığı için sonuçlar birebir aynıdır."
    )
    assert same


if __name__ == "__main__":
    _run_tests()
