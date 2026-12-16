# Taxi fare prediction

Estimates the fare of a taxi trip with regression.

## Run
    pip install -r requirements.txt
    python src/train.py

Then open `notebooks/taxi_project.ipynb`.

## Limitation
The model uses actual trip distance and duration, which are unknown before a trip starts.
