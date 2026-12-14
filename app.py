from flask import Flask, render_template, request, jsonify

import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    ReLU,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    Layer
)


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# FILE PATHS
# ============================================================

MODEL_PATH = os.path.join(
    "models",
    "robot_predictive_maintenance_model.keras"
)

SCALER_PATH = os.path.join(
    "models",
    "scaler.pkl"
)

THRESHOLD_PATH = os.path.join(
    "models",
    "threshold.pkl"
)


# ============================================================
# CUSTOM ATTENTION LAYER
# ============================================================

class AttentionLayer(Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.W = Dense(
            128,
            activation="tanh"
        )

        self.V = Dense(
            1
        )

    def call(self, inputs):

        score = self.V(
            self.W(inputs)
        )

        attention_weights = tf.nn.softmax(
            score,
            axis=1
        )

        context = (
            attention_weights * inputs
        )

        context = tf.reduce_sum(
            context,
            axis=1
        )

        return context


# ============================================================
# REBUILD THE MODEL ARCHITECTURE
# ============================================================

def build_model():

    input_layer = Input(
        shape=(100, 18)
    )

    # -------------------------
    # CNN BLOCK
    # -------------------------

    x = Conv1D(
        filters=64,
        kernel_size=5,
        padding="same"
    )(input_layer)

    x = BatchNormalization()(x)

    x = ReLU()(x)


    x = Conv1D(
        filters=128,
        kernel_size=5,
        padding="same"
    )(x)

    x = BatchNormalization()(x)

    x = ReLU()(x)


    x = MaxPooling1D(
        pool_size=2
    )(x)


    # -------------------------
    # BiLSTM BLOCK
    # -------------------------

    x = Bidirectional(
        LSTM(
            64,
            return_sequences=True,
            dropout=0.2
        )
    )(x)


    # -------------------------
    # ATTENTION
    # -------------------------

    x = AttentionLayer()(x)


    # -------------------------
    # DENSE BLOCK
    # -------------------------

    x = Dense(
        128,
        activation="relu"
    )(x)

    x = Dropout(
        0.3
    )(x)


    x = Dense(
        64,
        activation="relu"
    )(x)

    x = Dropout(
        0.2
    )(x)


    # -------------------------
    # SIX MOTOR OUTPUTS
    # -------------------------

    output = Dense(
        6,
        activation="sigmoid"
    )(x)


    model = Model(
        inputs=input_layer,
        outputs=output
    )

    return model


# ============================================================
# LOAD MODEL + SCALER
# ============================================================

model = None
scaler = None
threshold = 0.5
model_error = None


try:

    print()
    print("==========================================")
    print("       ROBOGUARD AI INITIALIZATION")
    print("==========================================")

    print()
    print("Building model architecture...")

    model = build_model()

    print("Model architecture created.")

    print()
    print("Loading trained weights...")

    model.load_weights(
        MODEL_PATH
    )

    print("Trained weights loaded successfully.")

    print()
    print("Loading scaler...")

    scaler = joblib.load(
        SCALER_PATH
    )

    print("Scaler loaded.")

    print()
    print("Loading decision threshold...")

    threshold = float(
        joblib.load(
            THRESHOLD_PATH
        )
    )

    print("Threshold:", threshold)

    print()
    print("==========================================")
    print("       MODEL LOADED SUCCESSFULLY")
    print("==========================================")
    print()


except Exception as e:

    model_error = str(e)

    print()
    print("==========================================")
    print("          MODEL LOADING ERROR")
    print("==========================================")
    print()
    print(e)
    print()
    print("==========================================")
    print()


# ============================================================
# RISK LEVEL
# ============================================================

def risk_level(probability):

    if probability < 0.30:

        return "LOW"

    elif probability < 0.60:

        return "MEDIUM"

    elif probability < 0.80:

        return "HIGH"

    else:

        return "CRITICAL"


# ============================================================
# PREVENTIVE RECOMMENDATION
# ============================================================

def recommendation(probability):

    if probability >= 0.80:

        return (
            "Immediate inspection recommended. "
            "Check for motor blockage, abnormal heating, "
            "excessive load and cooling problems."
        )

    elif probability >= 0.60:

        return (
            "Schedule preventive maintenance soon. "
            "Inspect motor temperature, mechanical load "
            "and operating conditions."
        )

    elif probability >= 0.30:

        return (
            "Increase monitoring. Check for unusual "
            "temperature trends and operating conditions."
        )

    else:

        return (
            "Motor operating normally. "
            "Continue routine monitoring."
        )


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_motors(X):

    """
    X shape:

    100 rows × 18 features

    Features:

    Motor 1:
        Position
        Temperature
        Voltage

    Motor 2:
        Position
        Temperature
        Voltage

    ...

    Motor 6:
        Position
        Temperature
        Voltage
    """


    # -------------------------
    # SCALE DATA
    # -------------------------

    X_scaled = scaler.transform(
        X
    )


    # -------------------------
    # ADD BATCH DIMENSION
    # -------------------------

    X_scaled = X_scaled.reshape(
        1,
        100,
        18
    )


    # -------------------------
    # MODEL PREDICTION
    # -------------------------

    probabilities = model.predict(
        X_scaled,
        verbose=0
    )[0]


    results = []


    # -------------------------
    # PROCESS EACH MOTOR
    # -------------------------

    for i in range(6):

        probability = float(
            probabilities[i]
        )


        health_score = (
            1 - probability
        ) * 100


        risk = risk_level(
            probability
        )


        status = (

            "FAULT DETECTED"

            if probability >= threshold

            else

            "NORMAL"
        )


        results.append({

            "motor":
                i + 1,

            "probability":
                round(
                    probability,
                    4
                ),

            "probability_percent":
                round(
                    probability * 100,
                    1
                ),

            "health":
                round(
                    health_score,
                    1
                ),

            "risk":
                risk,

            "status":
                status,

            "recommendation":
                recommendation(
                    probability
                )
        })


    return results


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(

        "index.html",

        model_ready=(

            model is not None

            and

            scaler is not None
        ),

        threshold=threshold,

        model_error=model_error
    )


# ============================================================
# PREDICTION API
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict_route():

    # -------------------------
    # CHECK MODEL
    # -------------------------

    if (

        model is None

        or

        scaler is None

    ):

        return jsonify({

            "success":
                False,

            "error":
                "Model is not loaded. "
                "Check the Flask terminal."
        }), 500


    # -------------------------
    # CHECK FILE
    # -------------------------

    if "file" not in request.files:

        return jsonify({

            "success":
                False,

            "error":
                "Please upload a CSV file."
        }), 400


    file = request.files["file"]


    # -------------------------
    # CHECK EXTENSION
    # -------------------------

    if not file.filename.lower().endswith(
        ".csv"
    ):

        return jsonify({

            "success":
                False,

            "error":
                "Only CSV files are supported."
        }), 400


    try:

        # -------------------------
        # READ CSV
        # -------------------------

        df = pd.read_csv(
            file
        )


        print()
        print("Received CSV:")
        print("Rows:", len(df))
        print("Columns:", len(df.columns))


        # -------------------------
        # NUMERIC FEATURES
        # -------------------------

        numeric = df.select_dtypes(
            include=[np.number]
        )


        print(
            "Numeric columns:",
            numeric.shape[1]
        )


        # -------------------------
        # CHECK FEATURES
        # -------------------------

        if numeric.shape[1] < 18:

            return jsonify({

                "success":
                    False,

                "error":
                    (
                        "CSV must contain "
                        "at least 18 numeric "
                        "feature columns. "
                        f"Found {numeric.shape[1]}."
                    )

            }), 400


        # -------------------------
        # CHECK ROWS
        # -------------------------

        if len(numeric) < 100:

            return jsonify({

                "success":
                    False,

                "error":
                    (
                        "CSV must contain "
                        "at least 100 rows. "
                        f"Found {len(numeric)}."
                    )

            }), 400


        # -------------------------
        # TAKE FIRST 18 FEATURES
        # -------------------------

        X = numeric.iloc[
            :,
            :18
        ].copy()


        # -------------------------
        # USE LAST 100 ROWS
        # -------------------------

        X = X.tail(
            100
        )


        # -------------------------
        # CONVERT TO NUMPY
        # -------------------------

        X = X.values.astype(
            np.float32
        )


        # -------------------------
        # PREDICT
        # -------------------------

        results = predict_motors(
            X
        )


        # -------------------------
        # OVERALL RISK
        # -------------------------

        probabilities = [

            result["probability"]

            for result in results
        ]


        average_probability = float(
            np.mean(
                probabilities
            )
        )


        maximum_probability = float(
            np.max(
                probabilities
            )
        )


        overall_risk = risk_level(
            maximum_probability
        )


        # -------------------------
        # RESPONSE
        # -------------------------

        return jsonify({

            "success":
                True,

            "threshold":
                threshold,

            "average_probability":
                round(
                    average_probability,
                    4
                ),

            "overall_risk":
                overall_risk,

            "results":
                results
        })


    except Exception as e:

        print()
        print("PREDICTION ERROR:")
        print(e)
        print()


        return jsonify({

            "success":
                False,

            "error":
                str(e)

        }), 500


# ============================================================
# SERVER HEALTH CHECK
# ============================================================

@app.route(
    "/health"
)
def health():

    return jsonify({

        "status":
            "online",

        "model_loaded":
            model is not None,

        "scaler_loaded":
            scaler is not None,

        "threshold":
            threshold
    })


# ============================================================
# RUN FLASK
# ============================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="0.0.0.0",

        port=5001
    )