# AI Geliştirme ve Doğrulama Günlüğü (`AI_LOG.md`)

Bu dosya, projede gerçekleştirilen adımları, karşılaşılan gerçek sorunları ve uygulanan doğrulama yöntemlerini kaydeder.

## 1. Yapılan Düzenlemeler

- **Faz 0:** `faz0.md` doğrultusunda `KURALLAR.md` ve `.gitignore` (`venv/`, `__pycache__/`) oluşturuldu.
- **Faz 1:** `generate_dataset.py` yazılarak `seed=42` ile `factory_dataset.csv` üretildi (1.500 normal + 3 farklı arıza senaryosundan 150 anomali = 1.650 kayıt).
- **Faz 2:** `train_and_evaluate.py` yazıldı; Python 3.12 sanal ortamı (`venv/`) oluşturularak `pandas`, `scikit-learn`, `matplotlib`, `joblib` kuruldu. Normal veriler %70 eğitim (`1.050`), %10 doğrulama (`150`), %20 test (`300`) olarak ayrılıp 150 anomali yalnızca teste eklendi (`450`). Aynı başlangıç ağırlıklarıyla 3 Autoencoder modeli (MSE, MAE, Huber `delta=1.0`) 20 epoch eğitilip `artifacts/` altına kaydedildi.
- **Faz 3:** `train_and_evaluate.py` dosyasına değerlendirme ve grafik bölümü eklendi; `--mode evaluate` ile `artifacts/` içindeki modeller yeniden eğitilmeden değerlendirildi. `results.csv`, `plots/` (5 PNG grafik, 300 DPI), `anomaly_model.keras`, `scaler.joblib` ve `config.json` kaydedildi.
- **Faz 4:** `predict.py` yazılarak `predict_anomaly(sensor_data)` fonksiyonu ve 8 doğrulama testi çalıştırıldı.
- **Faz 5:** `README.md`, `AI_LOG.md` ve `requirements.txt` oluşturuldu.

## 2. Karşılaşılan Sorunlar ve Çözümleri

1. **Eksik Paketler ve Python Sürümü:** Varsayılan `python` komutu `pandas` ve `tensorflow` kurulu olmayan Python `3.15.3`'ü gösteriyordu. Sistemdeki Python `3.12` sürümü kullanılarak `venv/` oluşturuldu ve eksik paketler kuruldu.
2. **Önceki Çalışma Dosyalarının Temizlenmesi:** İlk turda `faz0.md`–`faz6.md` dosyaları ve `artifacts/scaler.joblib` kopyası fazlalık olarak belirlenip temizlendi; ardından kullanıcının isteği üzerine her faz (`faz0.md`–`faz5.md`) yeniden sırayla ve bağımsız olarak çalıştırılarak doğrulandı.

## 3. Doğrulama Yöntemleri

- **Faz 1:** `factory_dataset.csv` sınıf dağılımı doğrulandı (`0`: 1500, `1`: 150).
- **Faz 2:** `X_train (1050, 6)`, doğrulama `150`, test `450`, katman katman manuel ve `model.summary()` parametre sayısı `6.217`, model başına `660` (toplam `1.980`) iterasyon doğrulandı.
- **Faz 3:** `results.csv` içinde 3 satır olduğu, 5 adet grafiğin `plots/` altında üretildiği ve `anomaly_model.keras` + `scaler.joblib` yeniden yüklendiğinde `np.allclose` eşleşmesinin `True` olduğu doğrulandı.
- **Faz 4:** `predict.py` içindeki 8 test çalıştırıldı; geçersiz girişlerde çökmeden hata döndüğü, aşırı sıcaklık (`MSE=18.375193`) ve yüksek titreşim (`MSE=42.379807`) anomalilerinin yakalandığı ve Test 8'de iki makine sonucunun birebir aynı (`NORMAL`, `MSE=0.010480`) olduğu doğrulandı.
- **Faz 5:** `README.md` içindeki tüm sayılar `results.csv` ve `config.json` ile birebir karşılaştırıldı.
