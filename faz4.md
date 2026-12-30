# Faz 4: predict.py ve testler

```text
KURALLAR.md ve config.json'u oku. predict.py yaz ve çalıştır.
- predict_anomaly(sensor_data): model, scaler, eşiği yükler; eğitim yapmaz.
- Eksik alan, metin, NaN, negatif veya fiziksel olarak imkansız değerlerde çökmeden anlaşılır hata döndür.
- Normal aralık dışı ama mümkün değerleri (ör. aşırı sıcaklık) reddetme; modele gönder.
- Tüm sensörler 0 ise "sensör arızası/geçersiz okuma" mesajı döndür.
- __main__ içinde 8 test: normal, aşırı sıcaklık, yüksek titreşim, negatif RPM, eksik sensör, metin girişi, tüm değerler 0, sensörleri aynı ama Maintenance_Note/Archived_Task farklı iki makine (sonuçları karşılaştır ve açıkla).
```
**Kontrol:** 8 test de çökmeden sonuç veya hata mesajı veriyor; son testte iki sonuç aynı.

