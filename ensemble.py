import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE = 224
BATCH = 16


def load_test_data():
    test_ds = tf.keras.utils.image_dataset_from_directory(
        "dataset_clean/test",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        shuffle=False
    )
    return test_ds


def main():

    print("🚀 Loading models...")
    model1 = tf.keras.models.load_model("efficient_model.keras")
    model2 = tf.keras.models.load_model("resnet_model.keras")

    print("📂 Loading test data...")
    test_ds = load_test_data()

    y_true = []
    y_pred = []

    print("🧠 Running predictions...\n")

    for images, labels in test_ds:

        p1 = model1.predict(images, verbose=0)
        p2 = model2.predict(images, verbose=0)

        # 🔥 Ensemble
        final = (0.6 * p1 + 0.4 * p2)

        preds = (final > 0.6).astype(int)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.flatten())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # ===============================
    # ACCURACY
    # ===============================
    acc = np.mean(y_true == y_pred)
    print(f"\n🔥 Ensemble Accuracy = {acc:.4f}")

    # ===============================
    # CONFUSION MATRIX
    # ===============================
    cm = confusion_matrix(y_true, y_pred)

    print("\n📊 Confusion Matrix:")
    print(cm)

    tn, fp, fn, tp = cm.ravel()

    print(f"\nTN (Normal correct) : {tn}")
    print(f"FP (False cancer)   : {fp}")
    print(f"FN (Missed cancer)  : {fn} ❗")
    print(f"TP (Cancer correct) : {tp}")

    # ===============================
    # REPORT
    # ===============================
    print("\n📄 Classification Report:")
    print(classification_report(y_true, y_pred))


if __name__ == "__main__":
    main()