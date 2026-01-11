# Bulanık Görüntüden Hayvan Sınıflandırma AI
Bu proje, CIFAR-10 veri setini kullanarak bulanık hayvan resimlerini tanıyan bir CNN modelidir.
Bu projede **TensorFlow** ve **Keras** kullanarak düşük çözünürlüklü (32x32) hayvan görsellerini sınıflandırılmasını sağlayan bir derin öğrenme modeli geliştirmeye çalıştım ve doğru tahminlerde bulunduğunu yapmış olduğum iyileştirmeler ve testler sonucunda ulaştım.

## Özellikler
- **Veri Seti:** CIFAR-10
- **Model:** CNN 
- **Kategoriler:** Kedi, Köpek, At, Kuş, Geyik, Kurbağa ve daha fazlası.

## Nasıl Çalıştırılır?
1. Gerekli kütüphaneleri yükleyin:
    `pip install -r requirements.txt`
2. Modeli eğitin:
    `python train.py` 
3. Kendi resminizle testi gerçekleştirin:
    `python predict.py` (Resminizin `.jpg` uzantılı olmasına dikkat edin.)

