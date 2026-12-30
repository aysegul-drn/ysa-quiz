# Proje: Autoencoder ile Endüstriyel Anomali Tespiti
- Model yalnızca 6 sensörden öğrenir: Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours.
- Record_ID, Machine_ID, Maintenance_Note, Archived_Task, Is_Anomaly model girdisi değildir.
- Arşivdeki A-102, A-104, A-105, A-106, A-108 kapsam dışıdır; uygulanmaz.
- Rastgelelik seed=42.
- Sonuç uydurma; yalnızca gerçek çalışma çıktısını kullan.
- Kısa yanıt ver: dosya içeriğini sohbete yazma, uzun log basma.
- Sadece istenen fazı yap.
