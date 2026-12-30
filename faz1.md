# Faz 1: Veri seti

```text
KURALLAR.md'yi oku. generate_dataset.py yaz ve çalıştır.
- 1500 normal + 150 anomali = factory_dataset.csv
- Normal aralıklar: Temperature 35-65, Vibration 0.1-1.5, Pressure 2-5, Motor_RPM 1000-1800, Current 5-15, Working_Hours 1-24
- Sütunlar: Record_ID, Machine_ID, 6 sensör, Is_Anomaly, Maintenance_Note, Archived_Task
- En az 3 arıza senaryosu: (a) yüksek sıcaklık+akım, (b) yüksek titreşim, (c) anormal basınç veya RPM
- Metin sütunlarını şu arşiv kayıtlarıyla doldur:
A-101: Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.
A-102: Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.
A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.
A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.
A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.
A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.
A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.
A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.
Sonunda yalnızca ilk 5 satırı ve sınıf dağılımını göster.
```
**Kontrol:** 1500 adet 0, 150 adet 1.

