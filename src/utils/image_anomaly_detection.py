import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D


def load_and_preprocess_image(image_path, image_id, target_size=(128, 128)):
    img_path = f"{image_path}/{image_id}.jpg"
    img = load_img(img_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    return img_array


def load_images(
    ids, image_path, target_size=(128, 128), batch_size=32, validation_split=0.2
):
    def _load_image(id):
        img_array = tf.numpy_function(
            load_and_preprocess_image, [image_path, id, target_size], tf.float32
        )
        return img_array, img_array

    train_ids, val_ids = train_test_split(
        ids, test_size=validation_split, random_state=42
    )

    train_dataset = tf.data.Dataset.from_tensor_slices(train_ids)
    val_dataset = tf.data.Dataset.from_tensor_slices(val_ids)

    train_dataset = train_dataset.map(
        lambda id: _load_image(id), num_parallel_calls=tf.data.AUTOTUNE
    )
    val_dataset = val_dataset.map(
        lambda id: _load_image(id), num_parallel_calls=tf.data.AUTOTUNE
    )

    train_dataset = train_dataset.batch(batch_size).prefetch(
        buffer_size=tf.data.AUTOTUNE
    )
    val_dataset = val_dataset.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_dataset, val_dataset


def create_encoder():
    input_img = Input(shape=(128, 128, 3))

    # Encoder
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(input_img)
    x = MaxPooling2D((2, 2), padding="same")(x)
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    encoded = MaxPooling2D((2, 2), padding="same")(x)

    # Decoder
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(encoded)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = UpSampling2D((2, 2))(x)
    decoded = Conv2D(3, (3, 3), activation="sigmoid", padding="same")(x)

    autoencoder = Model(input_img, decoded)
    return autoencoder
