"""
Faz 2 & Faz 3: Ön İşleme, Autoencoder Eğitimi, Değerlendirme ve En İyi Model Kaydı.

- Yalnızca 6 sensör sütunu kullanılır (KURALLAR.md).
- Normal kayıtlar %70 eğitim (1050), %10 doğrulama (150), %20 test (300) olarak bölünür.
- 150 anomali kaydı yalnızca test setine eklenir (toplam test: 450).
- Aynı başlangıç ağırlıklarıyla 3 model eğitilir: A=MSE, B=MAE, C=Huber(delta=1.0).
- Faz 3: artifacts/ altındaki eğitilmiş modeller yeniden eğitilmeden değerlendirilir,
  results.csv, plots/, anomaly_model.keras, scaler.joblib ve config.json üretilir.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0

SENSOR_COLS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

LAYER_DIMS = [6, 64, 32, 16, 3, 16, 32, 64, 6]

ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "factory_dataset.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ROOT_DIR / "plots"
RESULTS_CSV = ROOT_DIR / "results.csv"
BEST_MODEL_PATH = ROOT_DIR / "anomaly_model.keras"
BEST_SCALER_PATH = ROOT_DIR / "scaler.joblib"
CONFIG_PATH = ROOT_DIR / "config.json"


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_autoencoder(name: str = "autoencoder") -> keras.Model:
    inputs = keras.Input(shape=(len(SENSOR_COLS),), name="sensor_input")
    x = layers.Dense(64, activation="relu", name="enc_dense_1")(inputs)
    x = layers.Dense(32, activation="relu", name="enc_dense_2")(x)
    x = layers.Dense(16, activation="relu", name="enc_dense_3")(x)
    bottleneck = layers.Dense(3, activation="relu", name="bottleneck")(x)
    x = layers.Dense(16, activation="relu", name="dec_dense_1")(bottleneck)
    x = layers.Dense(32, activation="relu", name="dec_dense_2")(x)
    x = layers.Dense(64, activation="relu", name="dec_dense_3")(x)
    outputs = layers.Dense(len(SENSOR_COLS), activation="linear", name="reconstruction_output")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def print_parameter_calculation(model: keras.Model) -> int:
    print("\n--- Katman Katman Parametre Hesabı ---")
    total_manual = 0
    for idx in range(len(LAYER_DIMS) - 1):
        in_dim = LAYER_DIMS[idx]
        out_dim = LAYER_DIMS[idx + 1]
        layer_params = in_dim * out_dim + out_dim
        total_manual += layer_params
        activation = "linear" if idx == len(LAYER_DIMS) - 2 else "relu"
        print(
            f"  Katman {idx + 1} ({in_dim:>2} -> {out_dim:>2}, {activation:<6}): "
            f"{in_dim}x{out_dim} + {out_dim} = {layer_params}"
        )
    print(f"  Manuel Toplam Parametre: {total_manual}")
    print(f"  Keras count_params()   : {model.count_params()}")
    assert total_manual == model.count_params() == 6217
    print("\n--- model.summary() ---")
    model.summary()
    return total_manual


def prepare_data():
    df = pd.read_csv(DATASET_PATH)

    normal_df = df[df["Is_Anomaly"] == 0].copy()
    anomaly_df = df[df["Is_Anomaly"] == 1].copy()

    X_normal = normal_df[SENSOR_COLS].to_numpy(dtype=np.float32)
    X_anomaly = anomaly_df[SENSOR_COLS].to_numpy(dtype=np.float32)

    # Normal kayıtları: %70 eğitim (1050), %10 doğrulama (150), %20 test (300)
    X_train, X_temp = train_test_split(
        X_normal, test_size=0.30, random_state=SEED, shuffle=True
    )
    X_val, X_test_normal = train_test_split(
        X_temp, test_size=(2.0 / 3.0), random_state=SEED, shuffle=True
    )

    # 150 anomali yalnızca teste eklenir -> toplam test: 450
    X_test = np.vstack([X_test_normal, X_anomaly]).astype(np.float32)
    y_test = np.concatenate(
        [
            np.zeros(len(X_test_normal), dtype=np.int32),
            np.ones(len(X_anomaly), dtype=np.int32),
        ]
    )

    # Scaler yalnızca eğitim verisine fit edilir
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    print("--- Veri Bölünmesi ve Girdi/Hedef Şekilleri ---")
    print(f"  X_train (girdi): {X_train_scaled.shape} | y_train (hedef = X_train): {X_train_scaled.shape}")
    print(f"  X_val   (girdi): {X_val_scaled.shape}  | y_val   (hedef = X_val)  : {X_val_scaled.shape}")
    print(
        f"  X_test         : {X_test_scaled.shape}  "
        f"(Normal: {int(np.sum(y_test == 0))}, Anomali: {int(np.sum(y_test == 1))})"
    )

    return X_train_scaled, X_val_scaled, X_test_scaled, y_test, scaler


def run_training() -> None:
    set_seeds(SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train_scaled, X_val_scaled, X_test_scaled, y_test, scaler = prepare_data()

    base_model = build_autoencoder(name="base_autoencoder")
    total_params = print_parameter_calculation(base_model)
    initial_weights = base_model.get_weights()

    model_specs = [
        {
            "key": "model_a_mse",
            "name": "Model A (MSE)",
            "loss_name": "MSE",
            "loss_fn": keras.losses.MeanSquaredError(),
            "huber_delta": None,
        },
        {
            "key": "model_b_mae",
            "name": "Model B (MAE)",
            "loss_name": "MAE",
            "loss_fn": keras.losses.MeanAbsoluteError(),
            "huber_delta": None,
        },
        {
            "key": "model_c_huber",
            "name": "Model C (Huber)",
            "loss_name": "Huber",
            "loss_fn": keras.losses.Huber(delta=HUBER_DELTA),
            "huber_delta": HUBER_DELTA,
        },
    ]

    steps_per_epoch = math.ceil(len(X_train_scaled) / BATCH_SIZE)
    iterations_per_model = steps_per_epoch * EPOCHS
    total_iterations = iterations_per_model * len(model_specs)

    metadata: dict = {
        "seed": SEED,
        "sensor_cols": SENSOR_COLS,
        "layer_dims": LAYER_DIMS,
        "total_params": total_params,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "steps_per_epoch": steps_per_epoch,
        "iterations_per_model": iterations_per_model,
        "total_iterations": total_iterations,
        "models": {},
    }

    print("\n--- Eğitim (Adam lr=0.001, epochs=20, batch_size=32) ---")
    for spec in model_specs:
        set_seeds(SEED)
        model = build_autoencoder(name=spec["key"])
        model.set_weights(initial_weights)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=spec["loss_fn"],
        )

        t0 = time.perf_counter()
        history = model.fit(
            X_train_scaled,
            X_train_scaled,
            validation_data=(X_val_scaled, X_val_scaled),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=0,
        )
        train_time = time.perf_counter() - t0

        model_path = ARTIFACTS_DIR / f"{spec['key']}.keras"
        model.save(model_path)

        train_loss_hist = [float(v) for v in history.history["loss"]]
        val_loss_hist = [float(v) for v in history.history["val_loss"]]

        metadata["models"][spec["key"]] = {
            "name": spec["name"],
            "loss_name": spec["loss_name"],
            "huber_delta": spec["huber_delta"],
            "model_file": model_path.name,
            "train_time_sec": round(train_time, 4),
            "final_train_loss": train_loss_hist[-1],
            "final_val_loss": val_loss_hist[-1],
            "iterations": iterations_per_model,
            "history": {
                "loss": train_loss_hist,
                "val_loss": val_loss_hist,
            },
        }

        print(
            f"  {spec['name']:<16} | Süre: {train_time:6.2f}s | "
            f"Train Loss: {train_loss_hist[-1]:.6f} | "
            f"Val Loss: {val_loss_hist[-1]:.6f} | "
            f"İterasyon: {iterations_per_model}"
        )

    print(f"\nToplam İterasyon: {total_iterations} ({steps_per_epoch} adım/epoch x {EPOCHS} epoch x 3 model)")

    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    np.savez(
        ARTIFACTS_DIR / "splits.npz",
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
    )
    with (ARTIFACTS_DIR / "training_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Faz 2 çıktıları kaydedildi: {ARTIFACTS_DIR.name}/")


def plot_loss_curves(metadata: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    epochs = range(1, metadata["epochs"] + 1)

    for ax, (_, info) in zip(axes, metadata["models"].items()):
        ax.plot(epochs, info["history"]["loss"], label="Train Loss", marker="o", markersize=3)
        ax.plot(epochs, info["history"]["val_loss"], label="Val Loss", marker="s", markersize=3)
        ax.set_title(info["name"])
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"Kayıp ({info['loss_name']})")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Autoencoder Eğitim ve Doğrulama Kayıp Grafikleri", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, model_name: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Normal (0)", "Anomali (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    ax.set_title(f"Confusion Matrix - {model_name}")

    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_color else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_distributions(eval_artifacts: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    for ax, item in zip(axes, eval_artifacts):
        normal_err = item["test_mse"][item["y_test"] == 0]
        anomaly_err = item["test_mse"][item["y_test"] == 1]
        threshold = item["threshold"]

        eps = 1e-6
        min_val = max(min(normal_err.min(), anomaly_err.min()), eps)
        max_val = max(normal_err.max(), anomaly_err.max())
        bins = np.logspace(np.log10(min_val), np.log10(max_val), 40)

        ax.hist(normal_err, bins=bins, alpha=0.65, label="Normal (Test)", color="#2b7bba")
        ax.hist(anomaly_err, bins=bins, alpha=0.65, label="Anomali (Test)", color="#d95f02")
        ax.axvline(
            threshold,
            color="red",
            linestyle="--",
            linewidth=2.0,
            label=f"Eşik (P95={threshold:.4f})",
        )
        ax.set_xscale("log")
        ax.set_title(item["name"])
        ax.set_xlabel("Örnek Bazlı MSE Hatası (log ölçek)")
        ax.set_ylabel("Örnek Sayısı")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Test Yeniden Oluşturma Hata Dağılımları ve Eşik Değerleri", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_evaluation() -> None:
    meta_path = ARTIFACTS_DIR / "training_metadata.json"
    splits_path = ARTIFACTS_DIR / "splits.npz"
    scaler_path = ARTIFACTS_DIR / "scaler.joblib"

    if not (meta_path.exists() and splits_path.exists() and scaler_path.exists()):
        raise FileNotFoundError(
            "artifacts/ dosyaları eksik. Önce `--mode train` ile Faz 2 eğitimini çalıştırın."
        )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    splits = np.load(splits_path)
    X_val_scaled = splits["X_val_scaled"]
    X_test_scaled = splits["X_test_scaled"]
    y_test = splits["y_test"]
    scaler = joblib.load(scaler_path)

    rows: list[dict] = []
    eval_artifacts: list[dict] = []

    for key, info in metadata["models"].items():
        model = keras.models.load_model(ARTIFACTS_DIR / info["model_file"])

        # Üç modelde de örnek bazlı hata: MSE
        val_pred = model.predict(X_val_scaled, verbose=0)
        val_sample_mse = np.mean(np.square(X_val_scaled - val_pred), axis=1)
        val_mean_mse = float(np.mean(val_sample_mse))

        # Eşik: her modelin kendi doğrulama hatalarının 95. yüzdeliği (test verisi kullanılmaz)
        threshold = float(np.percentile(val_sample_mse, 95))

        test_pred = model.predict(X_test_scaled, verbose=0)
        test_sample_mse = np.mean(np.square(X_test_scaled - test_pred), axis=1)
        y_pred = (test_sample_mse > threshold).astype(np.int32)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        plot_confusion_matrix(cm, info["name"], PLOTS_DIR / f"confusion_matrix_{key}.png")

        rows.append(
            {
                "Model": info["name"],
                "Loss_Function": info["loss_name"],
                "Huber_Delta": info["huber_delta"] if info["huber_delta"] is not None else "-",
                "Iterations": info["iterations"],
                "Training_Time_Sec": round(info["train_time_sec"], 4),
                "Final_Train_Loss": round(info["final_train_loss"], 6),
                "Final_Val_Loss": round(info["final_val_loss"], 6),
                "Val_Mean_MSE": round(val_mean_mse, 6),
                "Threshold": round(threshold, 6),
                "Test_MSE": round(float(mean_squared_error(X_test_scaled, test_pred)), 6),
                "Test_MAE": round(float(mean_absolute_error(X_test_scaled, test_pred)), 6),
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )

        eval_artifacts.append(
            {
                "key": key,
                "name": info["name"],
                "loss_name": info["loss_name"],
                "huber_delta": info["huber_delta"],
                "model": model,
                "val_mean_mse": val_mean_mse,
                "threshold": threshold,
                "test_pred": test_pred,
                "test_mse": test_sample_mse,
                "y_test": y_test,
            }
        )

    plot_loss_curves(metadata, PLOTS_DIR / "loss_curves.png")
    plot_error_distributions(eval_artifacts, PLOTS_DIR / "error_distributions.png")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    # En iyi model: ortalama doğrulama yeniden oluşturma MSE'si en düşük olan
    best_item = min(eval_artifacts, key=lambda item: item["val_mean_mse"])
    best_item["model"].save(BEST_MODEL_PATH)
    joblib.dump(scaler, BEST_SCALER_PATH)

    config = {
        "best_model_key": best_item["key"],
        "best_model_name": best_item["name"],
        "loss_function": best_item["loss_name"],
        "huber_delta": best_item["huber_delta"],
        "threshold": best_item["threshold"],
        "threshold_percentile": 95,
        "val_mean_mse": best_item["val_mean_mse"],
        "feature_columns": SENSOR_COLS,
        "seed": SEED,
    }
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # Modeli ve scaler'ı yeniden yükleyip np.allclose ile doğrula
    reloaded_model = keras.models.load_model(BEST_MODEL_PATH)
    reloaded_scaler = joblib.load(BEST_SCALER_PATH)

    X_test_raw = scaler.inverse_transform(X_test_scaled)
    X_test_rescaled = reloaded_scaler.transform(X_test_raw).astype(np.float32)
    reloaded_pred = reloaded_model.predict(X_test_rescaled, verbose=0)

    scaler_match = bool(np.allclose(X_test_scaled, X_test_rescaled, rtol=1e-5, atol=1e-6))
    pred_match = bool(np.allclose(best_item["test_pred"], reloaded_pred, rtol=1e-5, atol=1e-6))

    print("\n--- Karşılaştırma Tablosu (results.csv) ---")
    print(results_df.to_string(index=False))
    print(f"\nEn İyi Model: {best_item['name']} (Val_Mean_MSE={best_item['val_mean_mse']:.6f}, Eşik={best_item['threshold']:.6f})")
    print(f"Yeniden Yükleme Eşleşmesi (np.allclose) -> Scaler: {scaler_match}, Tahmin: {pred_match}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoencoder eğitim ve değerlendirme betiği")
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "all"],
        default="evaluate",
        help="Çalıştırma modu: train (Faz 2), evaluate (Faz 3), all (Faz 2+3)",
    )
    args = parser.parse_args()
    if args.mode in ("train", "all"):
        run_training()
    if args.mode in ("evaluate", "all"):
        run_evaluation()


if __name__ == "__main__":
    main()
