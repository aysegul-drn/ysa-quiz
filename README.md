# ysa-quiz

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
* 1.500 normal ve 150 anomalili (en az 3 farklı arıza senaryosu içeren) toplam **1.650 kayıtlık** sentetik veri seti (`factory_dataset.csv`) üretilmiştir.
* Fabrika arşiv kayıtlarındaki kapsam dışı görevler ayıklanarak modelin yalnızca **6 sayısal sensör özelliğinden** öğrenmesi sağlanmıştır.
* Aynı mimari ve başlangıç ağırlıkları kullanılarak **MSE**, **MAE** ve **Huber Loss** kayıp fonksiyonları kontrollü şekilde karşılaştırılmıştır.
* Veri sızıntısını önlemek amacıyla ölçeklendirme ve anomali eşik değeri (`95. yüzdelik`) yalnızca eğitim/doğrulama kümelerinden elde edilmiştir.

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
