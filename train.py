import tensorflow as tf
from tensorflow import keras
from keras import layers, models, datasets
import matplotlib.pyplot as plt

print("TensorFlow yüklü, sürüm:", tf.__version__)

# 1- veri setini yükle
print("Veri seti indiriliyor...")
(train_images, train_labels), (test_images,
                               test_labels) = datasets.cifar10.load_data()
print("Başarılı! Eğitim seti boyutu:", train_images.shape)

# 2- veriyi normalize et
train_images, test_images = train_images / 255.0, test_images / 255.0
# Başarılı! Eğitim seti boyutu: (50000, 32, 32, 3)

# 3- model mimarisini oluştur
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.2),  # ezberlemeyi önle
    layers.Conv2D(64, (3, 3), activation='relu'),  # Bir katman daha ekledik
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    # 10 farklı hayvan türü için ve SONUÇLARI %0-100 ARASINA SABİTLER
    layers.Dense(10, activation='softmax')
])

# 4- modeli derle
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(
                  from_logits=True),
              metrics=['accuracy'])

# 5- eğitimi başlat
model.fit(train_images, train_labels, epochs=20,
          validation_data=(test_images, test_labels))

# 6- modeli kaydet
model.save('hayvan_modeli.keras')
print("Model başarıyla eğitildi ve kaydedildi")
