# Faz 2: Ön işleme, mimari, eğitim

```text
KURALLAR.md'yi oku. train_and_evaluate.py yaz ve çalıştır.
- Normal kayıtları %70 eğitim, %10 doğrulama, %20 test böl. 150 anomali yalnızca teste.
- Scaler'ı sadece eğitim verisine fit et.
- Girdi = hedef = X_train; shape'lerini yazdır.
- Autoencoder: 6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6 (gizli katmanlar relu, çıkış linear)
- Parametre sayısını katman katman hesaplayıp yazdır, model.summary() ile doğrula.
- Aynı başlangıç ağırlıklarıyla (get_weights/set_weights) 3 model: A=MSE, B=MAE, C=Huber(delta=1.0)
- Adam lr=0.001, epoch=20, batch=32, aynı train/val.
- Her model için eğitim süresi, train/val kaybı, iterasyon sayısını kaydet; modelleri ve geçmişleri Faz 3'te kullanılacak şekilde artifacts/ klasörüne yaz.
```
**Kontrol:** X_train (1050, 6), doğrulama 150, test 450, parametre 6217, model başına 660 iterasyon (toplam 1980).

