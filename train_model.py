import os, json, random
import numpy as np
from glob import glob
from math import ceil

from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical

from utils.feature_utils import extract_features_from_flat

SAMPLES_DIR = "data/samples"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "gesture_landmark.h5")
CLASS_PATH = os.path.join(MODELS_DIR, "gesture_classes.txt")

EPOCHS = 45
BATCH = 64


def build_index():
    classes = sorted(os.listdir(SAMPLES_DIR))
    index = []

    for cls in classes:
        p = os.path.join(SAMPLES_DIR, cls)
        if not os.path.isdir(p):
            continue

        for jf in glob(os.path.join(p, "*.json")):
            try:
                data = json.load(open(jf))
                for k, v in data.items():
                    labs = [x.lower() for x in v.get("labels", [])]
                    if cls not in labs:
                        continue

                    for h in v.get("landmarks", []):
                        if isinstance(h, list) and len(h) == 21:
                            index.append((jf, k, classes.index(cls)))
                            break
            except:
                pass

    return classes, index


def batch_gen(index, classes, batch_size):

    class_map = {i: [] for i in range(len(classes))}
    for x in index:
        class_map[x[2]].append(x)

    while True:
        X, Y = [], []

        for cls_idx in range(len(classes)):

            pick = random.choices(class_map[cls_idx], k=max(1, batch_size//len(classes)))

            for jf, k, l in pick:
                try:
                    s = json.load(open(jf))[k]

                    for h in s["landmarks"]:
                        if len(h) == 21:
                            flat = np.array(h).flatten()

                            feats = extract_features_from_flat(flat)

                            feats = feats + np.random.normal(0, 0.003, feats.shape)

                            X.append(feats)
                            Y.append(l)
                            break
                except:
                    pass

        yield np.array(X), to_categorical(Y, num_classes=len(classes))


def train():

    classes, index = build_index()
    print("classes =", classes)
    print("samples =", len(index))

    os.makedirs(MODELS_DIR, exist_ok=True)
    open(CLASS_PATH, "w").write("\n".join(classes))

    random.shuffle(index)
    v = index[:int(0.2 * len(index))]
    t = index[int(0.2 * len(index)):]

    jf, k, l = t[0]
    demo = json.load(open(jf))[k]
    h = [x for x in demo["landmarks"] if len(x) == 21][0]
    f = extract_features_from_flat(np.array(h).flatten())
    in_dim = f.shape[0]

    model = Sequential([
        Dense(512, activation="relu", input_shape=(in_dim,)),
        Dropout(0.4),
        Dense(384, activation="relu"),
        Dropout(0.35),
        Dense(256, activation="relu"),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(len(classes), activation="softmax")
    ])

    model.compile(
        optimizer=Adam(0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    tg = batch_gen(t, classes, BATCH)

    Xv, Yv = [], []
    for jf, k, l in v:
        try:
            s = json.load(open(jf))[k]
            h = [x for x in s["landmarks"] if len(x)==21][0]
            f = extract_features_from_flat(np.array(h).flatten())
            Xv.append(f)
            Yv.append(l)
        except:
            pass

    Xv = np.array(Xv)
    Yv = to_categorical(Yv, num_classes=len(classes))

    es = EarlyStopping(
        patience=8,
        restore_best_weights=True
    )

    model.fit(
        tg,
        epochs=EPOCHS,
        steps_per_epoch=max(1, ceil(len(t) / BATCH)),
        validation_data=(Xv, Yv),
        callbacks=[es],
        verbose=1
    )

    model.save(MODEL_PATH)

    print("\nSAVED:", MODEL_PATH)


if __name__ == "__main__":
    train()
