from keras.models import load_model
import numpy as np
import os

model_path = 'models/gesture_model.h5'
classes_path = 'models/gesture_classes.txt'

print('Model exists:', os.path.exists(model_path))
print('Classes exists:', os.path.exists(classes_path))

model = None
if os.path.exists(model_path):
    model = load_model(model_path)
    print('Model loaded')
    try:
        inp_shape = model.input_shape
        print('Model input shape:', inp_shape)
        dummy = np.zeros((1, ) + tuple(inp_shape[1:]), dtype=np.float32)
        preds = model.predict(dummy)
        print('Predictions shape:', preds.shape)
    except Exception as e:
        print('Error during dummy predict:', e)

if os.path.exists(classes_path):
    with open(classes_path,'r') as f:
        classes = [line.strip() for line in f]
    print('First classes:', classes[:5])
else:
    print('No classes file')
