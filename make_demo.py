import os
import glob
import pandas as pd
import numpy as np

# CHANGE THIS ONLY if your training_data is somewhere else
BASE = os.path.expanduser("~/Downloads/training_data")

# Find the first run containing all 6 motor files
motor1_files = glob.glob(
    BASE + "/**/data_motor_1.csv",
    recursive=True
)

if not motor1_files:
    print("❌ Couldn't find training_data.")
    print("Change BASE at the top of this script to your training_data location.")
    exit()

run_folder = os.path.dirname(motor1_files[0])

print("Using run:")
print(run_folder)

features = []

for motor in range(1, 7):

    path = os.path.join(
        run_folder,
        f"data_motor_{motor}.csv"
    )

    df = pd.read_csv(path)

    print(f"\nMotor {motor} columns:")
    print(df.columns.tolist())

    # Automatically find the 3 sensor columns
    position = next(
        (c for c in df.columns if "position" in c.lower() or "pos" in c.lower()),
        None
    )

    temperature = next(
        (c for c in df.columns if "temperature" in c.lower() or "temp" in c.lower()),
        None
    )

    voltage = next(
        (c for c in df.columns if "voltage" in c.lower() or "volt" in c.lower()),
        None
    )

    if not all([position, temperature, voltage]):
        print("\n❌ Couldn't identify Position/Temperature/Voltage.")
        print("Send me the columns shown above.")
        exit()

    features.extend([
        df[position],
        df[temperature],
        df[voltage]
    ])

# Make sure all motors have the same length
min_length = min(len(x) for x in features)

data = np.column_stack([
    x.iloc[:min_length].values
    for x in features
])

# Take last 100 readings
data = data[-100:]

# Create clean CSV
output = os.path.join(
    os.path.dirname(__file__),
    "demo_robot_input.csv"
)

demo = pd.DataFrame(data)

demo.to_csv(
    output,
    index=False
)

print("\n================================")
print("✅ DEMO CSV CREATED")
print("================================")
print("File:", output)
print("Shape:", demo.shape)
print("================================")