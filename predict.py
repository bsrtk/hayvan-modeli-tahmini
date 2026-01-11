import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# HATALI SATIRI ŞUNUNLA DEĞİŞTİR:
model = tf.keras.models.load_model('hayvan_modeli.keras')

# Kategoriler (CIFAR-10 standart sıralaması)
categories = ['Uçak', 'Otomobil', 'Kuş', 'Kedi',
              'Geyik', 'Köpek', 'Kurbağa', 'At', 'Gemi', 'Kamyon']


def tahmin_et(resim_yolu):
    try:
        # Resmi yükle ve modele uygun boyuta getir
        img = image.load_img(resim_yolu, target_size=(32, 32))
        img_array = image.img_to_array(img) / 255.0  # Normalize et
        # (1, 32, 32, 3) boyutuna getir
        img_array = np.expand_dims(img_array, axis=0)

        # Tahmin yap
        predictions = model.predict(img_array)
        # ham sonuçları olasılığa çevirebilmek için Softmax uygulamalıyım
        probabilities = tf.nn.softmax(predictions).numpy()
        sonuc_index = np.argmax(probabilities)

        print("-" * 30)
        print(f"Yapay Zekanın Tahmini: {categories[sonuc_index]}")
        print(f"Güven Oranı: %{np.max(probabilities)*100:.2f}")
        print("-" * 30)
    except Exception as e:
        print(f"Bir hata oluştu: {e}")


# Kendi resminin adını buraya yaz (Klasörde olduğundan emin ol)
tahmin_et('dog.jpg')
