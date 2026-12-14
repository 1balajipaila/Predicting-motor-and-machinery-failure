# RoboGuard AI

RoboGuard AI is a Flask-based predictive maintenance dashboard for six-motor robotic systems. It combines a CNN, bidirectional LSTM, and attention mechanism to analyze 100 consecutive sensor readings and estimate the failure probability and health of each motor.

The uploaded CSV is processed by the Flask API, scaled with the saved preprocessing object, and passed to the TensorFlow model. The interface shows a health score, risk level, fault status, and preventive maintenance recommendation for every motor.

## Features

- Upload a CSV of robotic sensor readings
- Analyze the latest 100 readings
- Predict failure risk for six motors
- Display failure probability and health score
- Classify each motor as LOW, MEDIUM, HIGH, or CRITICAL risk
- Provide preventive maintenance recommendations
- Include a `/health` endpoint for service and model status
- Generate a demo CSV from six motor training datasets

## Model Architecture

The model accepts input shaped as `(100, 18)`:

```text
100 time steps x 18 sensor features
```

The 18 features are ordered by motor:

| Feature group | Columns | Sensors |
|---|---|---|
| Motor 1 | 1-3 | Position, temperature, voltage |
| Motor 2 | 4-6 | Position, temperature, voltage |
| Motor 3 | 7-9 | Position, temperature, voltage |
| Motor 4 | 10-12 | Position, temperature, voltage |
| Motor 5 | 13-15 | Position, temperature, voltage |
| Motor 6 | 16-18 | Position, temperature, voltage |

The neural network uses:

1. Two 1D convolution and batch-normalization blocks
1. Max pooling
1. A bidirectional LSTM
1. An attention layer
1. Dense and dropout layers
1. A six-unit sigmoid output layer

## Project Structure

```text
RoboGuard_AI_Flask_Project/
├── app.py                                  # Flask application and prediction API
├── demo_robot_input.csv                    # Example 100-row sensor input
├── make_demo.py                            # Generates demo data from training files
├── requirements.txt                        # Python dependencies
├── models/
│   ├── robot_predictive_maintenance_model.keras
│   ├── scaler.pkl
│   └── threshold.pkl
├── static/
│   └── style.css                           # Dashboard styles
└── templates/
    └── index.html                          # Web interface
```

## Requirements

- Python 3.9 or a compatible TensorFlow-supported Python version
- pip
- The model artifacts in `models/`

Python dependencies are listed in `requirements.txt`:

- Flask
- TensorFlow
- NumPy
- pandas
- scikit-learn
- joblib
- Gunicorn

## Installation

Clone or download the project, then enter the project directory:

```bash
cd RoboGuard_AI_Flask_Project
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Confirm that these files exist:

```text
models/robot_predictive_maintenance_model.keras
models/scaler.pkl
models/threshold.pkl
```

## Running the Application

Start the development server:

```bash
python app.py
```

Open:

```text
http://localhost:5001
```

The app runs on host `0.0.0.0`, port `5001`, with Flask debug mode enabled.

For a production-style local deployment, run:

```bash
gunicorn --bind 0.0.0.0:5001 app:app
```

## Using the Demo Dataset

A demo CSV is included as `demo_robot_input.csv`. It has 18 numeric feature columns and at least 100 rows.

From the dashboard:

1. Open `http://localhost:5001`
2. Select `demo_robot_input.csv`
3. Click **Analyze Robot Health**
4. Review the six motor cards

To regenerate the demo file from source motor datasets, place the training data under `~/Downloads/training_data`, update `BASE` in `make_demo.py` if needed, and run:

```bash
python make_demo.py
```

The script searches recursively for `data_motor_1.csv` through `data_motor_6.csv`, identifies position, temperature, and voltage columns, combines the latest 100 readings, and writes `demo_robot_input.csv`.

## CSV Input Format

The uploaded file must contain:

- A `.csv` extension
- At least 100 rows
- At least 18 numeric feature columns

The application uses the first 18 numeric columns and the final 100 rows. Column order must match the model's motor/feature layout:

```text
motor_1_position, motor_1_temperature, motor_1_voltage,
motor_2_position, motor_2_temperature, motor_2_voltage,
...
motor_6_position, motor_6_temperature, motor_6_voltage
```

Non-numeric columns are ignored.

## API Endpoints

### `GET /`

Returns the interactive web dashboard.

### `GET /health`

Returns server and model status:

```json
{
  "status": "online",
  "model_loaded": true,
  "scaler_loaded": true,
  "threshold": 0.8000000000000002
}
```

### `POST /predict`

Accepts a CSV file as multipart form data under the `file` field.

```bash
curl -X POST \
  -F "file=@demo_robot_input.csv" \
  http://localhost:5001/predict
```

Example response:

```json
{
  "success": true,
  "threshold": 0.8000000000000002,
  "average_probability": 0.1234,
  "overall_risk": "MEDIUM",
  "results": [
    {
      "motor": 1,
      "probability": 0.1234,
      "probability_percent": 12.3,
      "health": 87.7,
      "risk": "LOW",
      "status": "NORMAL",
      "recommendation": "Motor operating normally. Continue routine monitoring."
    }
  ]
}
```

## Risk and Health Interpretation

| Maximum failure probability | Risk level |
|---|---|
| Less than 30% | LOW |
| 30% to less than 60% | MEDIUM |
| 60% to less than 80% | HIGH |
| 80% or greater | CRITICAL |

The health score is calculated as:

```text
health = (1 - failure_probability) * 100
```

The overall risk is derived from the highest failure probability among the six motors. The saved threshold is also used to label each motor as `FAULT DETECTED` or `NORMAL`.

## Troubleshooting

### Model not loaded

Confirm all three files exist in `models/` and restart the Flask process.

### TensorFlow or NumPy installation errors

Use an isolated virtual environment and a Python version supported by TensorFlow.

### CSV validation errors

Make sure the CSV has at least 100 rows and at least 18 numeric columns. The app uses the latest 100 rows and first 18 numeric columns.

### Address already in use

Stop the existing server or change the port in `app.py`:

```python
app.run(debug=True, host="0.0.0.0", port=5001)
```

## Disclaimer

RoboGuard AI is a demonstration and academic predictive maintenance project. Predictions can support monitoring workflows but should not replace mechanical inspection, manufacturer guidance, or a qualified maintenance engineering process.
