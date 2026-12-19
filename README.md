# FlightSense – U.S. Flight Delay Prediction & Intelligence Platform

## 1. Project Overview

FlightSense is a machine learning application that predicts the likelihood of a U.S. domestic flight arriving at least 15 minutes late.

The application uses historical flight data from the Bureau of Transportation Statistics (BTS) and a Random Forest classification model to generate predictions based on flight information.

Users can enter an airline, origin, destination, scheduled departure and arrival times, and flight distance to receive a prediction.

The platform also provides model performance metrics, evaluation visualizations, and information about the model's methodology and limitations.

## 2. Where the Application Runs

FlightSense uses a client-server architecture:

- **Frontend:** Streamlit application.
- **Backend:** FastAPI prediction API.
- **Machine Learning:** Scikit-learn Random Forest classifier.
- **Data Processing:** Pandas and PyArrow.
- **Model Storage:** Joblib.

The Streamlit client communicates with the FastAPI server through HTTP requests.

## 3. Repository Structure

```text
FlightSense/
├── client/
│   ├── app.py
│   └── requirements.txt
├── server/
│   ├── __init__.py
│   ├── main.py
│   └── requirements.txt
├── model/
│   ├── train.py
│   └── artifacts/
│       └── evaluation.json
├── data/
│   └── airports/
│       └── airports.csv
├── download_bts.py
├── process_flights.py
├── prepare_data.py
├── README.md
└── .gitignore
```

Generated datasets and trained model files are excluded from the repository because of their size and the project submission requirements.

## 4. Running the Application Locally

### Prerequisites

- Python 3.10 or newer
- Git
- Internet access to download the BTS dataset

### Step 1: Clone the Repository

```bash
git clone https://github.com/rjingwi/DataViz_Final/
cd FlightSense
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Prepare the Flight Dataset

Install the dependencies needed for data processing:

```bash
pip install pandas pyarrow requests urllib3
```

Download the BTS data:

```bash
python download_bts.py
```

Convert the downloaded files into monthly Parquet datasets:

```bash
python process_flights.py
```

Prepare the domestic flight dataset:

```bash
python prepare_data.py
```

**Note:** `prepare_data.py` requires `data/airports/airports.csv`. Ensure this source airport file is included in the repository or obtained separately before running the preprocessing workflow.

### Step 4: Train the Machine Learning Model

Install the server and model dependencies:

```bash
pip install -r server/requirements.txt
```

Train the model:

```bash
python model/train.py
```

This generates the trained model artifact and evaluation results required by the API.

### Step 5: Start the FastAPI Server

From the project root:

```bash
uvicorn server.main:app --reload --port 8000
```

The API will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

### Step 6: Start the Streamlit Client

Open a second terminal, activate the virtual environment, and install the client dependencies:

```bash
pip install -r client/requirements.txt
```

Start Streamlit:

```bash
streamlit run client/app.py
```

The application will open in your browser. Keep the FastAPI server running while using the Streamlit client.

## 5. Model Limitations

FlightSense is an exploratory flight delay prediction tool, not a guarantee of actual flight performance.

Important limitations include:

- The model uses historical flight patterns and cannot account for every real-time operational disruption.
- Weather conditions, air traffic control restrictions, and unexpected airline operations can affect actual flight outcomes.
- The model predicts whether arrival delay reaches the 15-minute threshold; it does not predict the exact number of minutes a flight will be delayed.
- Model performance is moderate, and predictions should be interpreted with caution.
- Probability scores are uncalibrated model scores and should not be interpreted as guaranteed probabilities.

## 6. Use of AI

AI tools were used to assist with development, troubleshooting, code refinement, and documentation. The dataset preparation, model development, application architecture, testing, and evaluation were carried out as part of the project.

The final implementation and project decisions were reviewed and tested by the developer.
