import pandas as pd
import numpy as np

def load_data():
    data = pd.read_csv('data/train.csv')

    data = np.array(data)

    m, n = data.shape

    np.random.shuffle(data)

    data_dev = data[0:1000].T

    y_dev = data_dev[0]

    X_dev = data_dev[1:n]

    X_dev = X_dev / 255.

    data_train = data[1000:m].T

    y_train = data_train[0]
    X_train = data_train[1:n]
    X_train = X_train / 255.

    return X_train, y_train, X_dev, y_dev