# Faz 3: Değerlendirme ve model kaydetme

```text
KURALLAR.md ve train_and_evaluate.py'yi oku. Aynı dosyaya değerlendirme bölümünü ekle ve çalıştır. artifacts/ içindeki modelleri kullan, yeniden eğitme.
- Üç modelde de hata: örnek bazlı MSE.
- Eşik: her modelin kendi val hatalarının 95. yüzdeliği. Test verisi eşikte kullanılmaz.
- Test: Accuracy, Precision, Recall, F1, MSE, MAE, eğitim süresi, threshold -> results.csv (+ train/val kaybı, iterasyon, Huber delta)
- plots/: kayıp grafikleri, 3 confusion matrix, hata dağılımı+eşik (PNG, dpi=300)
- En iyi model: ortalama val yeniden oluşturma MSE'si en düşük olan.
- anomaly_model.keras, scaler.joblib, config.json (threshold, model adı) kaydet.
- Modeli ve scaler'ı yeniden yükle; test tahminlerinin eşleştiğini np.allclose ile doğrula.
Sonunda yalnızca karşılaştırma tablosunu ve eşleşme sonucunu göster.
```
**Kontrol:** results.csv'de 3 satır var, eşleşme True.

