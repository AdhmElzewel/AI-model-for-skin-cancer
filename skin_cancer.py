"""Skin lesion image classifier (benign vs malignant) with a small Keras CNN.

The dataset is not included in this repository. Expected layout:
    data/
      train/benign/  train/malignant/
      test/benign/   test/malignant/
"""
import argparse
import os

import cv2
import numpy as np


def load_images(data_dir, categories, image_size):
    data = []
    for category in categories:
        path = os.path.join(data_dir, category)
        class_num = categories.index(category)
        for img in os.listdir(path):
            try:
                img_array = cv2.imread(os.path.join(path, img))
                new_array = cv2.resize(img_array, (image_size, image_size))
                data.append([new_array, class_num])
            except Exception:
                pass
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=os.path.join("data", "train"))
    parser.add_argument("--test-dir", default=os.path.join("data", "test"))
    args = parser.parse_args()

    categories = ["benign", "malignant"]
    image_size = 60

    training_data = load_images(args.train_dir, categories, image_size)
    print("training images:", len(training_data))
    a = np.array([features for features, _ in training_data])
    b = np.array([label for _, label in training_data])

    testing_data = load_images(args.test_dir, categories, image_size)
    print("test images:", len(testing_data))
    a_test = np.array([features for features, _ in testing_data])
    b_test = np.array([label for _, label in testing_data])

    from keras.models import Sequential
    from keras.layers import Conv2D, Dense, Flatten, MaxPooling2D

    batch = 10
    epochs = 10
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), strides=(1, 1), activation="relu",
                     input_shape=(image_size, image_size, 3), padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, (3, 3), activation="relu"))
    model.add(MaxPooling2D())
    model.add(Flatten())
    model.add(Dense(1000, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(a, b, batch_size=batch, epochs=epochs)

    b_p = (model.predict(a_test) > 0.5).astype(int)
    from sklearn import metrics
    print("Accuracy:", metrics.accuracy_score(b_test, b_p))
    print("Precision:", metrics.precision_score(b_test, b_p))
    print("Recall:", metrics.recall_score(b_test, b_p))
    print("confusion mat:", metrics.confusion_matrix(b_test, b_p))


if __name__ == "__main__":
    main()
