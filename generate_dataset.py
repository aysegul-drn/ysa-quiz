"""
Faz 1: Endüstriyel Anomali Tespit Sistemi - Sentetik Veri Seti Üretici.

1.500 normal + 150 anomalili = 1.650 kayıt üretir ve factory_dataset.csv olarak kaydeder.
Rastgelelik tohumu: seed=42.
"""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
TOTAL_NORMAL = 1500
ANOMALIES_PER_SCENARIO = 50  # 3 senaryo x 50 = 150 anomali

OUTPUT_CSV = Path(__file__).resolve().parent / "factory_dataset.csv"
MACHINE_IDS = [f"MCH-{i:02d}" for i in range(1, 11)]

ARCHIVE_RECORDS = {
    "A-101": "A-101: Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "A-102: Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
}

ARCHIVED_TASK_KEYS = ["A-102", "A-104", "A-105", "A-106", "A-108"]

FIELDNAMES = [
    "Record_ID",
    "Machine_ID",
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
    "Is_Anomaly",
    "Maintenance_Note",
    "Archived_Task",
]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def clipped_gauss(mean: float, std: float, low: float, high: float) -> float:
    return clamp(random.gauss(mean, std), low, high)


def generate_normal_record() -> dict:
    """Normal çalışma aralıklarında fiziksel olarak tutarlı tek bir kayıt üretir."""
    working_hours = round(random.uniform(1.0, 24.0), 1)
    motor_rpm = int(round(clipped_gauss(1400.0, 160.0, 1000.0, 1800.0)))

    load_factor = (motor_rpm - 1400.0) / 400.0
    hours_factor = (working_hours - 12.5) / 11.5

    temperature = round(
        clipped_gauss(50.0 + 4.5 * load_factor + 3.0 * hours_factor, 4.5, 35.0, 65.0),
        2,
    )
    vibration = round(
        clipped_gauss(0.75 + 0.18 * load_factor, 0.22, 0.10, 1.50),
        2,
    )
    pressure = round(
        clipped_gauss(3.50 + 0.30 * load_factor, 0.55, 2.00, 5.00),
        2,
    )
    current = round(
        clipped_gauss(10.0 + 1.8 * load_factor + 0.6 * hours_factor, 1.5, 5.00, 15.00),
        2,
    )

    return {
        "Machine_ID": random.choice(MACHINE_IDS),
        "Temperature": temperature,
        "Vibration": vibration,
        "Pressure": pressure,
        "Motor_RPM": motor_rpm,
        "Current": current,
        "Working_Hours": working_hours,
        "Is_Anomaly": 0,
        "Maintenance_Note": ARCHIVE_RECORDS["A-103"],
        "Archived_Task": ARCHIVE_RECORDS[random.choice(ARCHIVED_TASK_KEYS)],
    }


def generate_thermal_current_anomaly() -> dict:
    """Senaryo (a): Yüksek sıcaklık + yüksek motor akımı arızası."""
    return {
        "Machine_ID": random.choice(MACHINE_IDS),
        "Temperature": round(clipped_gauss(88.0, 8.5, 75.0, 110.0), 2),
        "Vibration": round(clipped_gauss(1.25, 0.35, 0.60, 2.10), 2),
        "Pressure": round(clipped_gauss(3.80, 0.60, 2.20, 5.20), 2),
        "Motor_RPM": int(round(clipped_gauss(1620.0, 140.0, 1250.0, 1900.0))),
        "Current": round(clipped_gauss(23.5, 3.2, 18.0, 30.0), 2),
        "Working_Hours": round(random.uniform(14.0, 24.0), 1),
        "Is_Anomaly": 1,
        "Maintenance_Note": ARCHIVE_RECORDS["A-107"],
        "Archived_Task": ARCHIVE_RECORDS[random.choice(ARCHIVED_TASK_KEYS)],
    }


def generate_vibration_anomaly() -> dict:
    """Senaryo (b): Yüksek titreşim arızası."""
    return {
        "Machine_ID": random.choice(MACHINE_IDS),
        "Temperature": round(clipped_gauss(58.0, 6.5, 45.0, 72.0), 2),
        "Vibration": round(clipped_gauss(4.10, 0.90, 2.50, 6.00), 2),
        "Pressure": round(clipped_gauss(3.50, 0.55, 2.00, 5.00), 2),
        "Motor_RPM": int(round(clipped_gauss(1480.0, 170.0, 1100.0, 1850.0))),
        "Current": round(clipped_gauss(12.5, 2.2, 8.00, 17.50), 2),
        "Working_Hours": round(random.uniform(6.0, 24.0), 1),
        "Is_Anomaly": 1,
        "Maintenance_Note": ARCHIVE_RECORDS["A-101"],
        "Archived_Task": ARCHIVE_RECORDS[random.choice(ARCHIVED_TASK_KEYS)],
    }


def generate_pressure_rpm_anomaly(high_surge: bool) -> dict:
    """Senaryo (c): Anormal basınç veya düşük/aşırı RPM arızası."""
    if high_surge:
        pressure = round(clipped_gauss(7.60, 0.90, 6.00, 9.50), 2)
        motor_rpm = int(round(clipped_gauss(2280.0, 160.0, 2000.0, 2600.0)))
        temperature = round(clipped_gauss(66.0, 5.5, 55.0, 78.0), 2)
        vibration = round(clipped_gauss(2.05, 0.35, 1.30, 2.80), 2)
        current = round(clipped_gauss(16.2, 1.8, 12.0, 20.0), 2)
        working_hours = round(random.uniform(10.0, 24.0), 1)
    else:
        pressure = round(clipped_gauss(0.90, 0.30, 0.30, 1.50), 2)
        motor_rpm = int(round(clipped_gauss(620.0, 120.0, 400.0, 850.0)))
        temperature = round(clipped_gauss(47.0, 6.0, 35.0, 62.0), 2)
        vibration = round(clipped_gauss(1.75, 0.35, 1.10, 2.50), 2)
        current = round(clipped_gauss(6.5, 2.5, 2.0, 14.0), 2)
        working_hours = round(random.uniform(1.0, 24.0), 1)

    return {
        "Machine_ID": random.choice(MACHINE_IDS),
        "Temperature": temperature,
        "Vibration": vibration,
        "Pressure": pressure,
        "Motor_RPM": motor_rpm,
        "Current": current,
        "Working_Hours": working_hours,
        "Is_Anomaly": 1,
        "Maintenance_Note": (
            "Basınç ve motor RPM değerlerinde anormal sapma tespit edildi. "
            "Hidrolik hat ve sürücü kontrolü gerekiyor."
        ),
        "Archived_Task": ARCHIVE_RECORDS[random.choice(ARCHIVED_TASK_KEYS)],
    }


def generate_dataset() -> list[dict]:
    random.seed(SEED)
    records: list[dict] = []

    for _ in range(TOTAL_NORMAL):
        records.append(generate_normal_record())

    for _ in range(ANOMALIES_PER_SCENARIO):
        records.append(generate_thermal_current_anomaly())
    for _ in range(ANOMALIES_PER_SCENARIO):
        records.append(generate_vibration_anomaly())
    for idx in range(ANOMALIES_PER_SCENARIO):
        records.append(generate_pressure_rpm_anomaly(high_surge=(idx % 2 == 0)))

    random.shuffle(records)
    for idx, rec in enumerate(records, start=1):
        rec["Record_ID"] = f"REC-{idx:04d}"

    return records


def save_dataset(records: list[dict], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)


def verify_dataset(csv_path: Path) -> None:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    class_counts = Counter(int(r["Is_Anomaly"]) for r in rows)

    print("İlk 5 satır:")
    for row in rows[:5]:
        print(
            f"{row['Record_ID']} | {row['Machine_ID']} | "
            f"Temp={row['Temperature']} | Vib={row['Vibration']} | "
            f"Pres={row['Pressure']} | RPM={row['Motor_RPM']} | "
            f"Curr={row['Current']} | Hrs={row['Working_Hours']} | "
            f"Is_Anomaly={row['Is_Anomaly']} | "
            f"Maintenance_Note={row['Maintenance_Note']} | "
            f"Archived_Task={row['Archived_Task']}"
        )

    print("\nSınıf Dağılımı (Is_Anomaly):")
    print(f"  0: {class_counts[0]}")
    print(f"  1: {class_counts[1]}")


def main() -> None:
    records = generate_dataset()
    save_dataset(records, OUTPUT_CSV)
    verify_dataset(OUTPUT_CSV)


if __name__ == "__main__":
    main()
