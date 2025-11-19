import tensorflow as tf
import numpy as np


def augment_image(image, code=0):
    """
    fonction qui permet d'augmenter les images
    :param image: image a augmenter
    :param code: code qui indique le type d'augmentation
    code = 0: augmentation aléatoire
    code = 1: on inverse l'image de gauche à droite
    code = 2: on inverse l'image de haut en bas
    code = 3: on effectue une rotation aléatoire
    code = 4: on elargit l'image aléatoirement en largeur
    code = 5: on elargit l'image aléatoirement en hauteur
    code = 6: on effectue un zoom aléatoire
    code = 7: on modifie aléatoirement la luminosité
    code = 8: on modifie aléatoirement le contraste
    code = 9: on modifie aléatoirement la saturation
    code = 10: on modifie aléatoirement la teinte

    :return: image augmentee
    """

    def augment_0():
        img = tf.image.random_flip_left_right(image)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
        img = tf.image.random_saturation(img, lower=0.9, upper=1.1)
        img = tf.image.random_hue(img, max_delta=0.1)
        return img

    def augment_1():
        return tf.image.flip_left_right(image)

    def augment_2():
        return tf.image.flip_up_down(image)

    def augment_3():
        return tf.image.rot90(
            image, k=tf.random.uniform(shape=[], minval=1, maxval=4, dtype=tf.int32)
        )

    def augment_4():
        return tf.image.random_crop(
            image,
            size=[
                tf.shape(image)[0],
                tf.shape(image)[1]
                - tf.random.uniform(
                    shape=[], minval=1, maxval=tf.shape(image)[1] // 2, dtype=tf.int32
                ),
                tf.shape(image)[2],
            ],
        )

    def augment_5():
        return tf.image.random_crop(
            image,
            size=[
                tf.shape(image)[0]
                - tf.random.uniform(
                    shape=[], minval=1, maxval=tf.shape(image)[0] // 2, dtype=tf.int32
                ),
                tf.shape(image)[1],
                tf.shape(image)[2],
            ],
        )

    def augment_6():
        scales = list(np.arange(0.8, 1.0, 0.01))
        boxes = np.zeros((len(scales), 4))
        for i, scale in enumerate(scales):
            x1 = y1 = 0.5 - (0.5 * scale)
            x2 = y2 = 0.5 + (0.5 * scale)
            boxes[i] = [x1, y1, x2, y2]

        def random_crop(img):
            crops = tf.image.crop_and_resize(
                [img],
                boxes=boxes,
                box_indices=np.zeros(len(scales)),
                crop_size=(tf.shape(img)[0], tf.shape(img)[1]),
            )
            return crops[
                tf.random.uniform(
                    shape=[], minval=0, maxval=len(scales), dtype=tf.int32
                )
            ]

        return random_crop(image)

    def augment_7():
        return tf.image.random_brightness(image, max_delta=0.2)

    def augment_8():
        return tf.image.random_contrast(image, lower=0.8, upper=1.2)

    def augment_9():
        return tf.image.random_saturation(image, lower=0.8, upper=1.2)

    def augment_10():
        return tf.image.random_hue(image, max_delta=0.2)

    def no_augment():
        return image

    augmentations = {
        0: augment_0,
        1: augment_1,
        2: augment_2,
        3: augment_3,
        4: augment_4,
        5: augment_5,
        6: augment_6,
        7: augment_7,
        8: augment_8,
        9: augment_9,
        10: augment_10,
    }

    augmented_image = tf.case(
        [(tf.equal(code, k), v) for k, v in augmentations.items()],
        default=no_augment,
        exclusive=True,
    )

    return augmented_image


def load_image(image_path, augmented=False, code=0):
    """
    fonction qui permet de charger une image
    :param image_path: chemin de l'image
    :param augmented: booleen qui indique si l'image doit etre augmentee
    :param code: code qui indique le type d'augmentation

    :return: image
    """
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    if augmented:
        image = augment_image(image, code)
        image = tf.image.resize(image, [224, 224])
    image = image / 255.0
    return image


def load_image_and_outputs(row):
    """
    fonction qui permet de charger une image et ses labels
    :param row: ligne du dataframe

    :return: image et labels
    """
    if "code" in row:
        image = load_image(
            row["path"], augmented=not tf.math.is_nan(row["code"]), code=row["code"]
        )
    else:
        image = load_image(row["path"], row["augmented"])
    labels = (row["division"], row["classe"], row["ordre"], row["label"])
    return image, labels


def dataframe_to_dataset(df):
    """
    fonction qui permet de transformer un dataframe en dataset
    :param df: dataframe

    :return: dataset
    """
    df = df.copy()
    ds = tf.data.Dataset.from_tensor_slices(dict(df))
    ds = ds.map(lambda x: load_image_and_outputs(x))
    return ds


def load_image_and_label(row):
    """
    fonction qui permet de charger une image et son label
    :param row: ligne du dataframe

    :return: image et label
    """
    if "code" in row:
        image = load_image(
            row["path"], augmented=not tf.math.is_nan(row["code"]), code=row["code"]
        )
    elif "augmented" in row:
        image = load_image(row["path"], row["augmented"])
    else:
        image = load_image(row["path"])
    label = row["label"]
    return image, label


def dataframe_to_dataset_label(df):
    """
    fonction qui permet de transformer un dataframe en dataset
    :param df: dataframe

    :return: dataset
    """
    df = df.copy()
    ds = tf.data.Dataset.from_tensor_slices(dict(df))
    ds = ds.map(lambda x: load_image_and_label(x))
    return ds
