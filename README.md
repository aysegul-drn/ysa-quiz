# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Bu proje, endüstriyel makinelerden alınan 6 sayısal sensör verisi (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) üzerinde **denetimsiz (unsupervised) Autoencoder** mimarisi kullanarak normal çalışma örüntüsünü öğrenir ve yeniden oluşturma hatası (MSE) üzerinden anomalileri tespit eder.

## Kurulum

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

## Çalıştırma

```bash
# Faz 1: Sentetik veri setini üret (factory_dataset.csv)
python generate_dataset.py

# Faz 2: 3 Autoencoder modelini aynı başlangıç ağırlıklarıyla eğit (artifacts/)
python train_and_evaluate.py --mode train

# Faz 3: artifacts/ içindeki modelleri yeniden eğitmeden değerlendir, grafikleri ve en iyi modeli kaydet
python train_and_evaluate.py --mode evaluate

# Faz 4: Kaydedilmiş model ile 8 doğrulama testini çalıştır
python predict.py
```

---

## Karşılaştırma Sonuçları (`results.csv`)

Her üç modelde de örnek bazlı yeniden oluşturma hatası **MSE** olarak hesaplanmış, anomali eşiği ise her modelin kendi doğrulama seti hatalarının **95. yüzdeliği (P95)** olarak belirlenmiştir (test verisi eşik seçiminde kullanılmamıştır).

| Model | Loss_Function | Huber_Delta | Iterations | Training_Time_Sec | Final_Train_Loss | Final_Val_Loss | Val_Mean_MSE | Threshold | Test_MSE | Test_MAE | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | MSE | - | 660 | 2.1344 | 0.335018 | 0.316887 | 0.316887 | 0.806504 | 3.963859 | 1.11505 | 0.9667 | 0.9193 | 0.9867 | 0.9518 | 287 | 13 | 2 | 148 |
| **Model B (MAE)** | MAE | - | 660 | 2.1394 | 0.427171 | 0.421583 | 0.397925 | 1.051425 | 5.800842 | 1.035744 | 0.9711 | 0.9202 | 1.0 | 0.9585 | 287 | 13 | 0 | 150 |
| **Model C (Huber)** | Huber | 1.0 | 660 | 2.1227 | 0.163041 | 0.150683 | **0.314454** | 0.80729 | 4.390534 | 1.092477 | 0.9622 | 0.903 | 0.9933 | 0.946 | 284 | 16 | 1 | 149 |

- **Seçilen En İyi Model (en düşük `Val_Mean_MSE`):** **Model C (Huber, `delta=1.0`)** — `Val_Mean_MSE = 0.314454`, `Threshold = 0.80729` (`anomaly_model.keras`).
- **Yeniden Yükleme Doğrulaması (`np.allclose`):** Scaler `True`, Tahmin `True`.

### Kayıp Fonksiyonlarının Tespit Başarısına Etkisi

- **Model A (MSE):** Büyük hataları karesel cezalandırdığı için normal verideki uç noktalara duyarlıdır. Doğrulama MSE'si (`0.316887`) düşük kalmış, testte 150 anomalinin 148'ini (`Recall=0.9867`, `FP=13`, `FN=2`, `F1=0.9518`) yakalamıştır.
- **Model B (MAE):** Hataları doğrusal cezalandırdığı için normal verinin medyan/merkez yapısına odaklanır; bu nedenle doğrulama MSE'si (`0.397925`) ve eşiği (`1.051425`) diğer iki modele göre daha yüksektir. Anomali örneklerinde yeniden oluşturma hatası daha belirgin ayrışmış (`Test_MSE=5.800842`), testteki 150 anomalinin tamamını (`Recall=1.0`, `FN=0`, `F1=0.9585`) yakalamıştır.
- **Model C (Huber, `delta=1.0`):** Küçük hatalarda (`|hata| <= 1.0`) karesel, büyük hatalarda (`|hata| > 1.0`) doğrusal davranarak denge kurmuştur. Doğrulama setinde **en düşük ortalama MSE'ye (`0.314454`)** ulaşmış, testte 150 anomalinin 149'unu (`Recall=0.9933`, `FP=16`, `FN=1`, `F1=0.946`) tespit etmiştir.

---

## Değerlendirme Grafikleri (`plots/`)

### 1. Eğitim ve Doğrulama Kayıp Grafikleri
![Eğitim ve Doğrulama Kayıp Grafikleri](plots/loss_curves.png)

### 2. Test Hata Dağılımları ve Eşik Değerleri
![Hata Dağılımları ve Eşik Değerleri](plots/error_distributions.png)

### 3. Confusion Matrix Grafikleri
| Model A (MSE) | Model B (MAE) | Model C (Huber) |
| :---: | :---: | :---: |
| ![CM Model A](plots/confusion_matrix_model_a_mse.png) | ![CM Model B](plots/confusion_matrix_model_b_mae.png) | ![CM Model C](plots/confusion_matrix_model_c_huber.png) |

---

## Dışlanan Sütunlar ve Nedenleri

Model yalnızca 6 sayısal sensörden öğrenir (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`). Dışlanan 5 sütun:

| Dışlanan Sütun | Dışlanma Nedeni |
| :--- | :--- |
| **`Record_ID`** | Benzersiz kayıt kimliğidir; fiziksel bir ölçüm taşımaz, ezberlemeye (overfitting) yol açar. |
| **`Machine_ID`** | Kategorik makine etiketidir; modelin makine adına değil genel sensör ilişkilerine odaklanması gerekir. |
| **`Is_Anomaly`** | Hedef/etiket sütunudur (`0`/`1`); modele girdi olarak verilirse veri sızıntısı (data leakage) oluşur. |
| **`Maintenance_Note`** | Arıza/bakım sonrası yazılan metin notudur; gerçek zamanlı sensör girdisi değildir ve hedef bilgisini sızdırır. |
| **`Archived_Task`** | Fabrika arşivindeki ilgisiz departman görevlerini (`A-102`, `A-104`, `A-105`, `A-106`, `A-108`) içerir; anomaliyle ilgisi yoktur. |

---

## Analiz Soruları ve Yanıtları

### 1. Bottleneck'in görevi nedir?
`6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6` mimarisindeki 3 nöronlu bottleneck (darboğaz) katmanı, 6 boyutlu sensör girdisini 3 boyutlu sıkıştırılmış bir temsile zorlar. Bu sıkıştırma, ağın girdiyi birebir kopyalamasını engelleyip normal sensör korelasyonlarını öğrenmesini sağlar. Anormal bir kayıt bu sıkıştırılmış temsilden doğru geri üretilemediğinde yeniden oluşturma hatası yükselir.

### 2. MSE, MAE, Huber farkı nedir?
- **MSE:** Hataların karesinin ortalamasını alır; büyük hatalara karesel ağırlık verir, aykırı değerlere duyarlıdır.
- **MAE:** Hataların mutlak değerinin ortalamasını alır; aykırı değerlere karşı daha dayanıklıdır (robust).
- **Huber (`delta=1.0`):** `|hata| <= 1.0` için MSE gibi karesel, `|hata| > 1.0` için MAE gibi doğrusal davranarak iki yaklaşımı birleştirir.

### 3. Bu deneyde hangisi daha başarılıdır?
- **Model seçim kriterine göre (en düşük doğrulama ortalama MSE):** **Model C (Huber)** `Val_Mean_MSE = 0.314454` ile en iyisidir (Model A: `0.316887`, Model B: `0.397925`) ve `anomaly_model.keras` olarak kaydedilmiştir.
- **Test sınıflandırma metriklerine göre:** **Model B (MAE)** `Accuracy = 0.9711`, `Precision = 0.9202`, `Recall = 1.0` (`FN=0`, `TP=150`) ve `F1 = 0.9585` ile en yüksek test skorlarını elde etmiştir (Model A: `F1 = 0.9518`, Model C: `F1 = 0.946`).

### 4. Toplam iterasyon sayısı (hesabıyla)?
- Eğitim seti: `1.050` örnek, `batch_size = 32`
- Epoch başına adım: `ceil(1050 / 32) = 33` adım/epoch
- Model başına iterasyon (`20` epoch): `33 × 20 = 660` iterasyon
- 3 model için toplam iterasyon: `660 × 3 = 1.980` iterasyon

### 5. Hangi sütunlar dışarıda, neden?
`Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note` ve `Archived_Task` sütunları model dışında bırakılmıştır (gerekçeler yukarıdaki tabloda verilmiştir).

### 6. Arşivdeki hangi gereksinimler projeye uygun değil?
- **`A-102`:** Müşteri yorumlarını 3 sınıflı NLP duygu analiziyle sınıflandırma görevi (kapsam dışı).
- **`A-104`:** Personel devam takip sistemi (giriş ekranı, yönetici paneli, haftalık raporlama) yazılımı (kapsam dışı).
- **`A-105`:** Eski eğitim yapılandırması (2 nöron çıkış, Softmax, Categorical Crossentropy, 100 epoch) — 6 çıkışlı `linear` Autoencoder + 20 epoch mimarisiyle çelişir.
- **`A-106`:** Müşteri yaşı, gelir durumu ve satın alma geçmişiyle satış tahmini projesi (kapsam dışı).
- **`A-108`:** Haftalık personel yemek menüsünün Markdown tablosu olarak hazırlanması (kapsam dışı).

### 7. Eşik yükselirse FP, FN, Precision, Recall nasıl değişir?
Model C (Huber) için P95 eşiği `0.80729` iken `TN=284`, `FP=16`, `FN=1`, `TP=149` (`Precision=0.903`, `Recall=0.9933`) elde edilmiştir. Eşik yükseltilirse:
- **FP azalır** (daha az normal kayıt yanlış alarm verir).
- **FN artar** (eşiği geçemeyen hafif anomaliler kaçırılır).
- **Precision genellikle artar** (yanlış pozitifler azaldığı için).
- **Recall azalır veya sabit kalır** (kaçırılan arızalar arttığı için).
