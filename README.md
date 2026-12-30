# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-StandardScaler-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Institution](https://img.shields.io/badge/Bart%C4%B1n%20%C3%9Cniversitesi-Bart%C4%B1n%20MYO-1B365D?style=flat-square)

**Kurum:** Bartın Üniversitesi – Bartın Meslek Yüksekokulu  
**Program:** Yapay Zeka Operatörlüğü  
**Öğrenci:** Ayşegül Duran  
**GitHub:** [@aysegul-drn](https://github.com/aysegul-drn)  

---

## 1. Proje Özeti

Bu proje, endüstriyel makinelerin sensör verilerini analiz ederek **normal çalışma davranışını öğrenen** ve olağan dışı durumları (arızaları) **yeniden oluşturma hatası (reconstruction error)** üzerinden tespit eden **Autoencoder tabanlı bir derin öğrenme sistemi**dir.

Sistem kapsamında:
- 1.500 normal ve 150 anomalili (en az 3 farklı arıza senaryosu içeren) toplam **1.650 kayıtlık** sentetik veri seti (`factory_dataset.csv`) üretilmiştir.
- Fabrika arşiv kayıtlarındaki kapsam dışı görevler ayıklanarak modelin yalnızca **6 sayısal sensör özelliğinden** öğrenmesi sağlanmıştır.
- Aynı mimari ve başlangıç ağırlıkları kullanılarak **MSE**, **MAE** ve **Huber Loss** kayıp fonksiyonları kontrollü şekilde karşılaştırılmıştır.
- Veri sızıntısını önlemek amacıyla ölçeklendirme ve anomali eşik değeri (`95. yüzdelik`) yalnızca eğitim/doğrulama kümelerinden elde edilmiştir.

---

## 2. Proje Yapısı

```text
├── generate_dataset.py      # Sentetik veri seti üretim scripti
├── train_and_evaluate.py    # Ön işleme, model eğitimi, deneyler ve grafik üretimi
├── predict.py               # Yeniden yükleme, giriş doğrulama ve 8 sistem testi
├── factory_dataset.csv      # 1.650 kayıtlık endüstriyel sensör veri seti
├── anomaly_model.keras      # En başarılı seçilen Autoencoder modeli
├── scaler.joblib            # Eğitim verisine göre fit edilmiş ölçekleyici
├── config.json              # Seçilen model bilgisi ve anomali eşik değeri
├── results.csv              # Model karşılaştırma metrikleri
├── plots/                   # Kayıp grafikleri, Confusion Matrix ve hata dağılımları
├── AI_LOG.md                # Yapay zekâ kullanım ve doğrulama günlüğü
└── README.md                # Proje dokümantasyonu ve teknik değerlendirme
```

---

## 3. Veri Seti ve Ön İşleme

Veri seti 6 temel sensör değişkeninden oluşmaktadır:

| Değişken | Normal Değer Aralığı | Açıklama |
| :--- | :--- | :--- |
| `Temperature` | 35 – 65 | Makine çalışma sıcaklığı |
| `Vibration` | 0.1 – 1.5 | Mekanik titreşim seviyesi |
| `Pressure` | 2 – 5 | Sistem basıncı |
| `Motor_RPM` | 1000 – 1800 | Motor devir hızı |
| `Current` | 5 – 15 | Motor akımı |
| `Working_Hours` | 1 – 24 | Günlük çalışma süresi |

**Veri Bölme Stratejisi:**
- **Eğitim Kümesi:** 1.050 normal kayıt (`%70`)
- **Doğrulama Kümesi:** 150 normal kayıt (`%10`)
- **Test Kümesi:** 300 normal kayıt (`%20`) + 150 anomalili kayıt = **450 kayıt**

---

## 4. Model Mimarisi

Simetrik olarak tasarlanan Autoencoder mimarisi, sensör verilerini düşük boyutlu bir temsile sıkıştırıp yeniden inşa edecek şekilde yapılandırılmıştır:

- **Encoder:** `Input(6)` → `Dense(64, ReLU)` → `Dense(32, ReLU)` → `Dense(16, ReLU)` → `Bottleneck(3, ReLU)`
- **Decoder:** `Dense(16, ReLU)` → `Dense(32, ReLU)` → `Dense(64, ReLU)` → `Output(6, Linear)`
- **Toplam Parametre Sayısı:** **6.217** (Encoder: 3.123 | Decoder: 3.094)
- **Eğitim Ayarları:** Optimizer `Adam (lr=0.001)` | `Epoch: 20` | `Batch Size: 32`

---

## 5. Deney Sonuçları

Aynı başlangıç ağırlıklarına sahip üç bağımsız model, doğrulama kümesi üzerindeki **örnek bazlı MSE** yeniden oluşturma hatalarının **95. yüzdelik** değeri eşik kabul edilerek değerlendirilmiştir.

| Model | Kayıp Fonksiyonu | Accuracy | Precision | Recall | F1-Score | Test MSE | Test MAE | Eşik (Threshold) | Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | MSE | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XX` |
| **Model B** | MAE | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XX` |
| **Model C** | Huber (`delta=1.0`) | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XXXX` | `X.XX` |

*(Not: Tablodaki `X.XXXX` alanlarını `results.csv` dosyasındaki gerçek çıktılarınla güncelle.)*

---

## 6. Teknik Değerlendirme Soruları ve Yanıtları

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
Bottleneck (darboğaz) katmanı, 6 boyutlu girdi verisini 3 nöronlu daha düşük boyutlu bir uzaya sıkıştırarak modelin veriyi birebir ezberlemesini (identity mapping) engeller. Bu kısıt sayesinde ağ, yalnızca sensörler arasındaki temel korelasyonları ve normal çalışma örüntüsünü öğrenmek zorunda kalır.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (Mean Squared Error):** Hataların karesini alır; büyük sapmaları ağır şekilde cezalandırır, bu nedenle aykırı değerlere karşı oldukça hassastır.
- **MAE (Mean Absolute Error):** Hataların mutlak değerini alır; tüm sapmalara doğrusal ağırlık vererek aykırı değerlere karşı daha dayanıklı (robust) bir öğrenme sağlar.
- **Huber Loss (`delta=1.0`):** Eşik (`delta`) değerinden küçük hatalarda MSE gibi ikinci dereceden, büyük hatalarda ise MAE gibi doğrusal davranarak iki yaklaşımın dengesini kurar.

### 3. Hangi kayıp fonksiyonu deneyimizde daha başarılı olmuştur?
Doğrulama kümesindeki ortak yeniden oluşturma hatası ve test performans metriklerine (`results.csv`) göre en dengeli ve başarılı sonuç **[Model A / B / C - Kayıp Fonksiyonu Adı]** ile elde edilmiştir. Bu model, normal çalışma dağılımını daha düşük hata ile temsil ederek anomali ayrımında daha yüksek **[F1-Score / Recall]** başarısı göstermiştir.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
- Eğitim kümesi: `1.050` kayıt
- Batch size: `32`
- Epoch başına iterasyon sayısı: `⌈1050 / 32⌉ = 33` iterasyon
- Bir model için toplam iterasyon (20 epoch): `33 × 20 = 660` iterasyon
- **Üç modelin toplam iterasyon sayısı:** `660 × 3 = 1.980` iterasyon.

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
- **`Record_ID` ve `Machine_ID`:** Yalnızca kayıt/makine kimliği belirten tanımlayıcılardır; fiziksel davranışla ilişkisi olmadığından modelin ezber yapmasına (overfitting) yol açar.
- **`Is_Anomaly`:** Hedef etikettir; Autoencoder denetimsiz (unsupervised) olarak yalnızca normal verilerden öğrenir.
- **`Maintenance_Note` ve `Archived_Task`:** Metinsel açıklama ve arşiv alanlarıdır; proje kapsamı gereği model yalnızca sayısal sensör verilerinden öğrenmelidir.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
- **A-102:** Müşteri yorumları için 3 sınıflı NLP duygu analizi görevi (sensör tabanlı anomali tespitiyle ilgisiz).
- **A-104:** Personel devam takip sistemi arayüzü ve raporlama modülü (kapsam dışı).
- **A-105:** İki nöronlu, Softmax ve Categorical Crossentropy kullanan eski sınıflandırma yapılandırması (Autoencoder regresyon/yeniden oluşturma mantığına uygun değil).
- **A-106:** Satış tahmini projesi (farklı iş problemi ve veri seti).
- **A-108:** Haftalık personel yemek menüsü hazırlama görevi (tamamen ilgisiz).

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Eşik değeri yükseltildiğinde modelin bir veriyi anomali olarak işaretlemesi zorlaşır:
- **False Positive (yanlış alarm)** sayısı azalır ve buna bağlı olarak **Precision** artma eğilimi gösterir.
- Ancak gerçek arızaların gözden kaçma riski (**False Negative**) artar ve **Recall** düşer. Endüstriyel bakımda yüksek maliyetli arızaları kaçırmamak adına bu denge kritik öneme sahiptir.

---

## 7. Kurulum ve Çalıştırma

```bash
# 1. Gerekli kütüphaneleri yükleyin
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn joblib

# 2. Veri setini oluşturun
python generate_dataset.py

# 3. Modelleri eğitin, değerlendirin ve en iyi modeli kaydedin
python train_and_evaluate.py

# 4. Kaydedilen modeli yeniden yükleyip 8 doğrulama testini çalıştırın
python predict.py
```

---

## 8. Görsel Çıktılar

Eğitim ve değerlendirme sürecinde üretilen grafiklere aşağıdaki dizinden ulaşılabilir:

- `plots/` — Eğitim/doğrulama kayıp eğrileri, üç modele ait Confusion Matrix görselleri ve yeniden oluşturma hatası dağılım grafikleri.

---

## 9. Yapay Zekâ Kullanımı

Bu projede kod iskeleti oluşturma, doğrulama testleri ve dokümantasyon aşamalarında yapay zekâ araçlarından destek alınmış; tüm deneysel çıktılar, mimari parametre hesapları ve doğrulama sonuçları yerel ortamda çalıştırılarak teyit edilmiştir. Detaylar [`AI_LOG.md`](AI_LOG.md) dosyasında yer almaktadır.
