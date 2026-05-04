import tensorflow as tf

IMG_SIZE = 224
BATCH = 16

def load_data(data_dir):

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir + "/train",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        label_mode="binary",
        shuffle=True
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir + "/val",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        label_mode="binary",
        shuffle=False
    )

    return train_ds, val_ds


def build_model():

    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224,224,3)
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224,224,3))

    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    train_ds, val_ds = load_data("dataset_clean")

    model = build_model()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15
    )

    model.save("efficient_model.keras")


if __name__ == "__main__":
    main()