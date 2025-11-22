import os, json, numpy as np
from glob import glob
from sklearn.metrics import confusion_matrix, classification_report
from keras.models import load_model
from utils.feature_utils import extract_features_from_flat

SAMPLES_DIR="data/samples"
MODEL="models/gesture_landmark.h5"
CLASSES_FILE="models/gesture_classes.txt"


def build_index():
    classes=sorted(os.listdir(SAMPLES_DIR))
    index=[]
    for cls in classes:
        path=os.path.join(SAMPLES_DIR,cls)
        if not os.path.isdir(path): continue
        for jf in glob(os.path.join(path,"*.json")):
            try:
                data=json.load(open(jf))
                for k,v in data.items():
                    labs=[x.lower() for x in v.get("labels",[])]
                    if cls not in labs: continue
                    for h in v["landmarks"]:
                        if len(h)==21:
                            index.append((jf,k,classes.index(cls)))
                            break
            except:
                pass
    return classes,index


def evaluate():

    model=load_model(MODEL)

    classes,index=build_index()

    print("SAMPLES =",len(index))

    y_true=[]
    y_pred=[]

    for jf,k,l in index:

        try:
            s=json.load(open(jf))[k]
            h=[x for x in s["landmarks"] if len(x)==21][0]
            flat=np.array(h).flatten()

            feats=extract_features_from_flat(flat)

            probs=model.predict(feats.reshape(1,-1),verbose=0)
            pred=int(np.argmax(probs))

            y_true.append(l)
            y_pred.append(pred)

        except:
            pass

    y_true=np.array(y_true)
    y_pred=np.array(y_pred)

    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_true,y_pred))

    print("\nREPORT:")
    print(classification_report(y_true,y_pred,target_names=classes,zero_division=0))


if __name__=="__main__":
    evaluate()
