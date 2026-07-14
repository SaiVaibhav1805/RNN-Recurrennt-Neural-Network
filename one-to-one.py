import os
import pickle

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input, SimpleRNN
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.utils import to_categorical


MODEL = "iris_rnn_one_to_one.keras"
SCALER = "iris_scaler.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.2
RNN_UNITS = 16
EPOCHS = 100
BATCH_SIZE = 8

FEATURE_NAMES = [
    "Sepal length (cm)",
    "Sepal width (cm)",
    "Petal length (cm)",
    "Petal width (cm)",
]

# Realistic min/max/default values based on the Iris dataset
FEATURE_RANGES = {
    "Sepal length (cm)": (4.3, 7.9, 5.8),
    "Sepal width (cm)": (2.0, 4.4, 3.0),
    "Petal length (cm)": (1.0, 6.9, 4.3),
    "Petal width (cm)": (0.1, 2.5, 1.3),
}


def load_data():
    iris = load_iris()
    X = iris.data.astype("float32")
    y = iris.target.astype("int32")
    return X, y, list(iris.target_names)


def build_model(timesteps, num_features, num_classes):
    model = Sequential(
        [
            Input(shape=(timesteps, num_features)),
            SimpleRNN(RNN_UNITS, return_sequences=False),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model():
    print("Training one-to-one Iris RNN...")

    X, y, class_names = load_data()
    num_classes = len(class_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
    y_encoded = to_categorical(y, num_classes=num_classes)

    X_train, X_test, y_train, y_test = train_test_split(
        X_reshaped,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model(
        timesteps=X_reshaped.shape[1],
        num_features=X_reshaped.shape[2],
        num_classes=num_classes,
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=0,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    model.save(MODEL)
    with open(SCALER, "wb") as file:
        pickle.dump({"scaler": scaler, "class_names": class_names}, file)

    load_saved_model.clear()
    load_saved_scaler.clear()

    return {
        "history": history.history,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "class_names": class_names,
    }


@st.cache_resource
def load_saved_model():
    return load_model(MODEL)


@st.cache_resource
def load_saved_scaler():
    with open(SCALER, "rb") as file:
        return pickle.load(file)


def predict_species(feature_values):
    model = load_saved_model()
    bundle = load_saved_scaler()
    scaler = bundle["scaler"]
    class_names = bundle["class_names"]

    X = np.array(feature_values, dtype="float32").reshape(1, -1)
    X_scaled = scaler.transform(X)
    X_reshaped = X_scaled.reshape((1, 1, X_scaled.shape[1]))

    probabilities = model.predict(X_reshaped, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    return class_names[predicted_index], probabilities, class_names


st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🔴",
    layout="centered",
)

# ----------------------------------------------------------------------------
# VIBRANT RED & WHITE THEME
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --crimson: #E10600;
        --deep-red: #B00000;
        --dark-red: #7A0000;
        --pure-white: #FFFFFF;
        --off-white: #FFF5F5;
    }

    .stApp {
        background: linear-gradient(180deg, var(--pure-white) 0%, var(--off-white) 100%);
    }

    html, body, [class*="css"] {
        color: var(--dark-red);
    }

    h1 {
        color: var(--crimson) !important;
        font-weight: 800 !important;
        text-align: center;
        padding-bottom: 0px;
        text-shadow: 1px 1px 0px rgba(225, 6, 0, 0.15);
    }

    h2, h3, h4 {
        color: var(--deep-red) !important;
        font-weight: 700 !important;
        border-bottom: 3px solid var(--crimson);
        padding-bottom: 6px;
    }

    .stCaption, p, label, .stMarkdown {
        color: var(--dark-red) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, var(--crimson) 0%, var(--deep-red) 100%);
        color: var(--pure-white) !important;
        border: none;
        border-radius: 10px;
        padding: 0.6em 1.4em;
        font-weight: 700;
        font-size: 16px;
        width: 100%;
        box-shadow: 0 4px 10px rgba(225, 6, 0, 0.35);
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, var(--deep-red) 0%, var(--dark-red) 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(122, 0, 0, 0.45);
        color: var(--pure-white) !important;
    }

    .stSlider > div[data-baseweb="slider"] > div {
        background: var(--off-white) !important;
    }
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: var(--crimson) !important;
        border: 3px solid var(--pure-white) !important;
        box-shadow: 0 0 6px rgba(225, 6, 0, 0.6);
    }
    div[data-baseweb="slider"] > div > div {
        background: linear-gradient(90deg, var(--crimson), var(--deep-red)) !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px !important;
        border: 2px solid var(--crimson) !important;
        background-color: var(--off-white) !important;
        color: var(--dark-red) !important;
    }

    div[data-testid="stMetric"] {
        background-color: var(--off-white);
        border: 2px solid var(--crimson);
        border-radius: 10px;
        padding: 10px;
    }
    div[data-testid="stMetricValue"] {
        color: var(--crimson) !important;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, var(--crimson), var(--deep-red)) !important;
    }

    hr {
        border-top: 3px solid var(--crimson);
    }

    ::-webkit-scrollbar {
        width: 10px;
    }
    ::-webkit-scrollbar-track {
        background: var(--off-white);
    }
    ::-webkit-scrollbar-thumb {
        background: var(--crimson);
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔴 Iris Species Classifier")
st.write("**One-to-One RNN**")
st.caption("Each flower sample is a single timestep — one input maps to one predicted class.")
st.markdown("<hr>", unsafe_allow_html=True)

training_stats = None

if not os.path.exists(MODEL) or not os.path.exists(SCALER):
    st.warning("Saved model not found. Training a new one-to-one RNN on the Iris dataset...")

    with st.spinner("Training model. Please wait..."):
        training_stats = train_model()

    st.success("Training completed!")

st.subheader("Enter Flower Measurements")

col1, col2 = st.columns(2)

feature_values = []
for i, name in enumerate(FEATURE_NAMES):
    min_val, max_val, default_val = FEATURE_RANGES[name]
    target_col = col1 if i % 2 == 0 else col2
    with target_col:
        value = st.slider(
            name,
            min_value=float(min_val),
            max_value=float(max_val),
            value=float(default_val),
            step=0.1,
        )
    feature_values.append(value)

col_a, col_b = st.columns(2)

with col_a:
    predict_clicked = st.button("🌸 Predict Species")

with col_b:
    retrain_clicked = st.button("🔄 Retrain Model")

if predict_clicked:
    species, probabilities, class_names = predict_species(feature_values)

    st.subheader("Prediction")
    st.metric("Predicted Species", species.capitalize())

    st.write("**Class probabilities:**")
    for name, prob in zip(class_names, probabilities):
        st.write(f"{name.capitalize()}")
        st.progress(float(prob))
        st.caption(f"{prob:.2%}")

if retrain_clicked:
    with st.spinner("Retraining model. Please wait..."):
        training_stats = train_model()

    st.success("Model retrained successfully!")

if training_stats is not None:
    st.info(
        "Classes: "
        f"{', '.join(training_stats['class_names'])} | "
        "Test accuracy: "
        f"{training_stats['test_accuracy']:.2%} | "
        "Test loss: "
        f"{training_stats['test_loss']:.4f}"
    )