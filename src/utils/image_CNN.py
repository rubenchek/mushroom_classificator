import gc
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import backend as K
from tensorflow.keras.metrics import Metric
from .pdf_tools import create_path_with_filename


class F1Score(Metric):
    """
    Métrique de F1-score pour les réseaux de neurones convolutifs

    :param Metric: la classe de base pour les métriques de Keras
    """

    def __init__(self, name="f1_score", **kwargs):
        """
        Crée une métrique de F1-score

        :param name: str, le nom de la métrique
        :param kwargs: dict, les arguments supplémentaires

        :return: None
        """
        super(F1Score, self).__init__(name=name, **kwargs)
        self.true_positives = self.add_weight(name="tp", initializer="zeros")
        self.false_positives = self.add_weight(name="fp", initializer="zeros")
        self.false_negatives = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        Met à jour les états de la métrique

        :param y_true: tf.Tensor, les vraies valeurs
        :param y_pred: tf.Tensor, les valeurs prédites
        :param sample_weight: tf.Tensor, les poids des échantillons

        :return: None
        """
        y_true = K.cast(y_true, "int32")
        y_pred = K.cast(K.round(y_pred), "int32")

        tp = K.sum(K.cast(y_true * y_pred, "float32"))
        fp = K.sum(K.cast((1 - y_true) * y_pred, "float32"))
        fn = K.sum(K.cast(y_true * (1 - y_pred), "float32"))

        self.true_positives.assign_add(tp)
        self.false_positives.assign_add(fp)
        self.false_negatives.assign_add(fn)

    def result(self):
        """
        Calcule le F1-score

        :return: float, le F1-score
        """
        precision = self.true_positives / (
            self.true_positives + self.false_positives + K.epsilon()
        )
        recall = self.true_positives / (
            self.true_positives + self.false_negatives + K.epsilon()
        )
        return 2 * ((precision * recall) / (precision + recall + K.epsilon()))

    def reset_state(self):
        """
        Réinitialise les états de la métrique

        :return: None
        """
        self.true_positives.assign(0)
        self.false_positives.assign(0)
        self.false_negatives.assign(0)


def create_cnn_model(input_shape, nb_label, num_layers=0, dropout_rate=0.5):
    """
    Crée un modèle de réseau de neurones convolutif

    :param input_shape: tuple, la taille de l'image d'entrée
    :param nb_label: int, le nombre de classes
    :param num_layers: int, le nombre de couches de convolution à ajouter
    :param dropout_rate: float, le taux de dropout

    :return: un modèle de réseau de neurones convolutif
    """
    inputs = layers.Input(shape=input_shape)
    x = inputs
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    # on ajoute des couches de convolution
    for _ in range(num_layers):
        x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
        if (
            x.shape[1] > 1 and x.shape[2] > 1
        ):  # on ajoute une couche de pooling si possible
            x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    final_output = layers.Dense(nb_label, activation="softmax", name="final_output")(x)
    model = models.Model(inputs=inputs, outputs=final_output)
    return model


def compile_model(model, learning_rate=0.001, F1_Score=False):
    """
    Compile le modèle avec les paramètres spécifiés

    :param model: le modèle à compiler
    :param learning_rate: float, le taux d'apprentissage
    :param F1_Score: bool, si True utilise la métrique F1 Score

    :return: le modèle compilé
    """
    optimizer = Adam(learning_rate=learning_rate)
    if F1_Score:
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=[F1Score()],
        )
    else:
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
    return model


def train_and_evaluate(
    train_generator,
    val_generator,
    input_shape,
    nb_label,
    model_path,
    num_layers=0,
    epochs=20,
    learning_rate=0.001,
    dropout_rate=0.5,
    alpha=0.1,
    beta=0.2,
    F1_Score=False,
    model_name=None,
):
    """
    Entraîne un modèle de réseau de neurones convolutif

    :param train_generator: un générateur d'images pour l'entraînement
    :param val_generator: un générateur d'images pour la validation
    :param input_shape: tuple, la taille de l'image d'entrée
    :param nb_label: int, le nombre de classes
    :param model_path: str, le chemin où sauvegarder le modèle
    :param num_layers: int, le nombre de couches de convolution à ajouter
    :param epochs: int, le nombre d'époques
    :param learning_rate: float, le taux d'apprentissage
    :param dropout_rate: float, le taux de dropout
    :param F1_Score: bool, si True utilise la métrique F1 Score
    :param model_name: str, le nom du modèle à sauvegarder

    :return: float, la précision du modèle
    """
    patience = int(alpha * num_layers + beta * epochs)
    if F1_Score:
        early_stopping = EarlyStopping(
            monitor="val_f1_score",
            patience=patience,
            restore_best_weights=True,
            mode="max",
        )
    else:
        early_stopping = EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
    model = create_cnn_model(input_shape, nb_label, num_layers, dropout_rate)
    compile_model(model, learning_rate, F1_Score)

    train_generator.reset()
    val_generator.reset()

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[early_stopping],
    )
    if model_name:
        model.save(create_path_with_filename(model_path, f"{model_name}.h5"))
    del model

    K.clear_session()
    gc.collect()

    if F1_Score:
        f1_score = history.history["val_f1_score"][-1]
        del history
        return f1_score
    else:
        accuracy = history.history["val_accuracy"][-1]
        del history
        return accuracy


def create_cnn_model_taxonomy(
    input_shape,
    nb_division,
    nb_classe,
    nb_ordre,
    nb_label,
    num_layers=0,
    dropout_rate=0.5,
):
    """
    Crée un modèle de réseau de neurones convolutif avec la taxonomie

    :param input_shape: tuple, la taille de l'image d'entrée
    :param nb_division: int, le nombre de divisions
    :param nb_classe: int, le nombre de classes
    :param nb_ordre: int, le nombre d'ordres
    :param nb_label: int, le nombre de labels
    :param num_layers: int, le nombre de couches de convolution à ajouter
    :param dropout_rate: float, le taux de dropout

    :return: un modèle de réseau de neurones convolutif
    """
    inputs = layers.Input(shape=input_shape)
    x = inputs
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    # on ajoute des couches de convolution
    for _ in range(num_layers):
        x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
        if (
            x.shape[1] > 1 and x.shape[2] > 1
        ):  # on ajoute une couche de pooling si possible
            x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    division_output = layers.Dense(
        nb_division, activation="softmax", name="division_output"
    )(x)
    classe_output = layers.Dense(nb_classe, activation="softmax", name="classe_output")(
        x
    )
    ordre_output = layers.Dense(nb_ordre, activation="softmax", name="ordre_output")(x)
    final_output = layers.Dense(nb_label, activation="softmax", name="final_output")(x)
    model = models.Model(
        inputs=inputs,
        outputs=[division_output, classe_output, ordre_output, final_output],
    )
    return model


def compile_model_taxonomy(model, learning_rate=0.001):
    """
    Compile un modèle de réseau de neurones convolutif avec la taxonomie

    :param model: un modèle de réseau de neurones convolutif
    :param learning_rate: float, le taux d'apprentissage

    :return: None
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            "division_output": "sparse_categorical_crossentropy",
            "classe_output": "sparse_categorical_crossentropy",
            "ordre_output": "sparse_categorical_crossentropy",
            "final_output": "sparse_categorical_crossentropy",
        },
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate_taxonomy(
    train_generator,
    val_generator,
    input_shape,
    nb_division,
    nb_classe,
    nb_ordre,
    nb_label,
    train_steps_per_epoch,
    val_steps_per_epoch,
    model_path,
    num_layers=0,
    epochs=20,
    learning_rate=0.001,
    dropout_rate=0.5,
    model_name=None,
):
    """
    Entraîne un modèle de réseau de neurones convolutif avec la taxonomie

    :param train_generator: un générateur d'images pour l'entraînement
    :param val_generator: un générateur d'images pour la validation
    :param input_shape: tuple, la taille de l'image d'entrée
    :param nb_division: int, le nombre de divisions
    :param nb_classe: int, le nombre de classes
    :param nb_ordre: int, le nombre d'ordres
    :param nb_label: int, le nombre de labels
    :param train_steps_per_epoch: int, le nombre de pas par époque pour l'entraînement
    :param val_steps_per_epoch: int, le nombre de pas par époque pour la validation
    :param model_path: str, le chemin où sauvegarder le modèle
    :param num_layers: int, le nombre de couches de convolution à ajouter
    :param epochs: int, le nombre d'époques
    :param learning_rate: float, le taux d'apprentissage
    :param dropout_rate: float, le taux de dropout
    :param model_name: str, le nom du modèle à sauvegarder

    :return: float, la précision du modèle
    """
    early_stopping = EarlyStopping(
        monitor="val_final_output_loss", patience=epochs // 4, restore_best_weights=True
    )
    model = create_cnn_model_taxonomy(
        input_shape,
        nb_division,
        nb_classe,
        nb_ordre,
        nb_label,
        num_layers,
        dropout_rate,
    )
    compile_model_taxonomy(model, learning_rate)
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[early_stopping],
        steps_per_epoch=train_steps_per_epoch,
        validation_steps=val_steps_per_epoch,
    )
    accuracy = history.history["val_final_output_accuracy"][-1]
    if model_name:
        model.save(create_path_with_filename(model_path, f"{model_name}.h5"))
    del model, history
    gc.collect()
    K.clear_session()
    return accuracy
