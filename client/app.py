import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="FlightSense | Flight Intelligence",
    page_icon="✈️",
    layout="wide"
)


st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        color: #8b949e;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .result-card {
        padding: 25px;
        border-radius: 12px;
        background-color: #17212f;
        border: 1px solid #34445a;
        margin: 15px 0;
    }

    .result-label {
        color: #aab7c5;
        font-size: 0.9rem;
    }

    .result-value {
        font-size: 2rem;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: #17212f;
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)



@st.cache_data(ttl=30)
def get_metrics():
    response = requests.get(
        f"{API_URL}/metrics",
        timeout=5
    )
    response.raise_for_status()
    return response.json()


def predict_flight(payload):
    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=15
    )
    response.raise_for_status()
    return response.json()



st.markdown(
    '<div class="main-title">✈️ FlightSense</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'U.S. Flight Delay Prediction & Intelligence Platform'
    '</div>',
    unsafe_allow_html=True
)

try:
    health = requests.get(
        f"{API_URL}/health",
        timeout=3
    )

    if health.ok and health.json().get("model_loaded"):
        st.success("Prediction service connected")
    else:
        st.warning("Prediction service is unavailable.")

except requests.RequestException:
    st.error(
        "Cannot connect to the prediction server. "
        "Please start FastAPI using: "
        "`uvicorn server.main:app --reload --port 8000`"
    )
    st.stop()



tab1, tab2, tab3 = st.tabs([
    "✈️ Flight Predictor",
    "📊 Model Performance",
    "ℹ️ About the Model"
])



with tab1:

    st.header("Check a Flight for Potential Delays")

    st.write(
        "Enter the scheduled flight details to see the model’s delay assessment. "
        "A delay means arriving 15 minutes or more after the scheduled time."
    )

    airlines = [
        "AA", "AS", "B6", "DL", "F9",
        "G4", "HA", "NK", "UA", "WN",
        "9E", "9X", "OO", "YX"
    ]

    days = {
        "Monday": 1,
        "Tuesday": 2,
        "Wednesday": 3,
        "Thursday": 4,
        "Friday": 5,
        "Saturday": 6,
        "Sunday": 7
    }

    with st.form("flight_form"):

        st.subheader("Flight Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            airline = st.selectbox(
                "Airline",
                airlines
            )

            origin = st.text_input(
                "Departure Airport Code",
                value="JFK",
                max_chars=3
            )

            destination = st.text_input(
                "Arrival Airport Code",
                value="LAX",
                max_chars=3
            )

        with col2:
            month = st.selectbox(
                "Month of Travel",
                list(range(1, 13)),
                index=11
            )

            day = st.selectbox(
                "Day of Travel",
                list(days.keys()),
                index=4
            )

            distance = st.number_input(
                "Flight Distance (miles)",
                min_value=1.0,
                max_value=10000.0,
                value=2475.0,
                step=25.0
            )

        with col3:
            departure_time = st.number_input(
                "Scheduled Departure Time (HHMM)",
                min_value=0,
                max_value=2359,
                value=900,
                step=5
            )

            arrival_time = st.number_input(
                "Scheduled Arrival Time (HHMM)",
                min_value=0,
                max_value=2359,
                value=1230,
                step=5
            )

            st.caption("Example: 900 = 9:00 AM")

        submitted = st.form_submit_button(
            "Check for Delay",
            use_container_width=True
        )

    if submitted:

        if not origin.strip() or not destination.strip():
            st.error("Please enter both airports.")

        elif (
            not origin.isalpha()
            or not destination.isalpha()
            or len(origin.strip()) != 3
            or len(destination.strip()) != 3
        ):
            st.error("Airport codes must contain three letters.")

        else:

            payload = {
                "airline": airline,
                "origin": origin.strip().upper(),
                "destination": destination.strip().upper(),
                "month": month,
                "day_of_week": days[day],
                "departure_time": int(departure_time),
                "arrival_time": int(arrival_time),
                "distance": distance
            }

            try:
                result = predict_flight(payload)

                st.divider()
                st.subheader("Prediction Results")

                is_delayed = result["prediction"] == 1

                if is_delayed:
                    st.warning("⚠️ Elevated Delay Risk")
                else:
                    st.success("✓ On-Time Classification")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Prediction",
                    result["result"]
                )

                col2.metric(
                    "Model Delay Score",
                    f'{result["probability_percent"]:.2f}%'
                )

                col3.metric(
                    "Delay Classification Cutoff",
                    f'{result["threshold"] * 100:.2f}%'
                )

                st.progress(
                    result["delay_probability"]
                )

                st.info(
                    f"The model returned a delay score of "
                    f'{result["probability_percent"]:.2f}%. '
                    f'The classification threshold is '
                    f'{result["threshold"] * 100:.2f}%.'
                )

                st.caption(result["warning"])

                with st.expander("View submitted flight information"):
                    st.json(payload)

            except requests.HTTPError as e:
                try:
                    message = e.response.json().get("detail", str(e))
                except Exception:
                    message = str(e)

                st.error(f"Prediction error: {message}")

            except requests.RequestException:
                st.error("Unable to reach the prediction server.")



with tab2:

    st.header("How the Model Performed")

    st.write(
        "Evaluation uses 80,000 flights from 2025. "
        "The model was trained using 2024 flight records."
    )

    try:
        metrics = get_metrics()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Overall Accuracy",
            f'{metrics["accuracy"]:.1%}'
        )

        col2.metric(
            "Precision (Delayed Flights)",
            f'{metrics["precision"]:.1%}'
        )

        col3.metric(
            "Recall (Delayed Flights)",
            f'{metrics["recall"]:.1%}'
        )

        col4.metric(
            "F1 Score",
            f'{metrics["f1_score"]:.3f}'
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "ROC-AUC (Ranking Ability)",
            f'{metrics["roc_auc"]:.3f}'
        )

        col2.metric(
            "PR-AUC (Precision-Recall)",
            f'{metrics["pr_auc"]:.3f}'
        )

        col3.metric(
            "Balanced Accuracy",
            f'{metrics["balanced_accuracy"]:.1%}'
        )

        col4.metric(
            "Brier Score (Probability Error)",
            f'{metrics["brier_score"]:.3f}'
        )

        st.caption("Accuracy is the share of all predictions that were correct. Precision measures how often a predicted delay was a real delay; recall measures how many actual delays the model found.")

        st.divider()

        st.subheader("ROC Curve")

        roc = metrics["roc_curve"]

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name="Random Forest",
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash")
        ))

        fig.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            title=f'ROC-AUC: {metrics["roc_auc"]:.3f}',
            height=450,
            legend=dict(orientation="h")
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Confusion Matrix")

        cm = metrics["confusion_matrix"]

        fig = px.imshow(
            cm,
            text_auto=True,
            labels={
                "x": "Predicted Class",
                "y": "Actual Class",
                "color": "Number of Flights"
            },
            x=["On Time", "Delayed"],
            y=["On Time", "Delayed"],
            title="Actual vs Predicted Flight Outcomes"
        )

        fig.update_layout(height=450)

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "The matrix shows true negatives, false positives, "
            "false negatives, and true positives."
        )

        st.divider()

        st.subheader("Features Used Most by the Model")

        importance = pd.DataFrame(
            metrics["feature_importance"]
        )

        def readable_feature(name):
            name = name.replace("num__", "").replace("cat__", "")
            replacements = {
                "Reporting_Airline": "Airline",
                "Origin": "Departure airport",
                "Dest": "Arrival airport",
                "Month": "Travel month",
                "DayOfWeek": "Day of week",
                "DepHour": "Departure hour",
                "DepMinute": "Departure minute",
                "ArrHour": "Scheduled arrival hour",
                "Distance": "Flight distance",
            }
            for raw_name, label in replacements.items():
                name = name.replace(raw_name, label)
            return name.replace("_", " — ")

        importance["feature"] = importance["feature"].apply(readable_feature)
        importance = importance.sort_values(
            "importance",
            ascending=True
        )

        fig = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Relative Feature Importance",
            labels={
                "importance": "Importance",
                "feature": "Input Feature"
            }
        )

        fig.update_layout(height=650)

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Feature importance measures the model's relative "
            "use of each feature. It does not establish causation."
        )

        st.divider()

        st.subheader("Evaluation Details")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Training Flights",
            f'{metrics["training_records"]:,}'
        )

        col2.metric(
            "Test Flights",
            f'{metrics["test_records"]:,}'
        )

        col3.metric(
            "Delay Classification Cutoff",
            f'{metrics["threshold"]:.4f}'
        )

    except requests.RequestException:
        st.error("Unable to retrieve model evaluation results.")



with tab3:

    st.header("About FlightSense")

    st.markdown("""

    FlightSense is a machine learning application designed
    to estimate the likelihood of domestic U.S. flights
    arriving at least 15 minutes late.


    - Airline passengers researching potential flight delays.
    - Airline operations and planning teams.
    - Aviation analysts and researchers.


    **Source:** Bureau of Transportation Statistics (BTS).

    - 2024 flight records used for training.
    - 2025 flight records used for testing.
    - More than 13.7 million original flight records.
    - Individual domestic flight observations.


    Random Forest Classifier.

    Input variables include:

    - Reporting airline.
    - Origin and destination airports.
    - Scheduled departure and arrival times.
    - Flight distance.
    - Month and day of the week.


    A flight is classified as delayed when its actual arrival
    is at least 15 minutes later than its scheduled arrival.


    1. The model uses historical flight patterns.
    2. Weather conditions and real-time operational disruptions
       are not included.
    3. The model does not account for current airport conditions.
    4. Its performance is moderate, not suitable for guaranteed
       travel decisions.
    5. Unknown airline and airport categories are handled by
       the encoder, but their predictions may be less reliable.
    6. Model probabilities are not calibrated and should not
       be interpreted as verified probabilities of delay.
    7. The test set represents sampled 2025 flights, not every
       flight in the dataset.


    - Python
    - Scikit-learn
    - FastAPI
    - Streamlit
    - Plotly
    - Pandas


    The performance tab shows how well the model performed on
    a separate 2025 test sample. Feature importance shows which
    inputs the model relied on most; it does not show cause and effect.
    """)



st.divider()

st.caption(
    "FlightSense | U.S. Flight Delay Prediction System | "
    "Academic Project | GWU DATS6401"
)
