"""
Gradio application to interact with the SageMaker fraud detection endpoint.
Replicates the functionality from streamlit_app.py with manual input,
CSV upload, and batch testing helpers.
"""
import os
import json
import tempfile
from functools import lru_cache

import boto3
import gradio as gr
import pandas as pd
import sagemaker
import matplotlib.pyplot as plt
import seaborn as sns
from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

# Global constants
FEATURE_NAMES = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount", "Log_Amount", "Hour"
]

REGIONS = ["eu-west-2", "us-east-1", "us-west-2"]


@lru_cache(maxsize=8)
def _get_predictor(endpoint_name: str, region: str):
    """Create or fetch a cached SageMaker predictor."""
    boto_session = boto3.Session(region_name=region)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    predictor = Predictor(
        endpoint_name=endpoint_name,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer(),
        sagemaker_session=sagemaker_session,
    )
    return predictor


def _parse_prediction(result):
    """Normalize prediction output into a float probability."""
    if isinstance(result, dict):
        values = result.get("probabilities", result.get("predictions", []))
        if isinstance(values, list):
            return float(values[0])
        return float(values)
    if isinstance(result, list):
        return float(result[0])
    if isinstance(result, bytes):
        result = result.decode("utf-8")
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
            values = parsed.get("probabilities", parsed.get("predictions", []))
            if isinstance(values, list):
                return float(values[0])
            return float(values)
        except json.JSONDecodeError:
            stripped = result.strip().strip("[]")
            return float(stripped)
    return float(result)


def _predict_row(endpoint_name, region, row_values):
    predictor = _get_predictor(endpoint_name, region)
    csv_input = ",".join(map(str, row_values))
    result = predictor.predict(csv_input, initial_args={"ContentType": "text/csv"})
    return _parse_prediction(result)


def manual_predict(endpoint, region, threshold, actual_label, *features):
    """Handle manual prediction workflow."""
    if not endpoint:
        raise gr.Error("Endpoint name is required.")
    try:
        prob = _predict_row(endpoint, region, features)
    except Exception as exc:
        raise gr.Error(f"Prediction failed: {exc}") from exc

    predicted_class = 1 if prob > threshold else 0
    fraud_percentage = prob * 100

    summary = (
        f"### 🔮 Prediction Result\n"
        f"- **Fraud Probability:** `{prob:.6f}`\n"
        f"- **Threshold:** `{threshold:.6f}`\n"
        f"- **Fraud Risk:** `{fraud_percentage:.4f}%`\n"
        f"- **Predicted Class:** `{'Fraud (1)' if predicted_class else 'Normal (0)'}`\n"
    )

    comparison = ""
    if actual_label != "Unknown":
        actual_value = 1 if "Fraud" in actual_label else 0
        match = actual_value == predicted_class
        comparison = (
            f"\n### 📊 Comparison with Ground Truth\n"
            f"- **Actual:** {'Fraud (1)' if actual_value else 'Normal (0)'}\n"
            f"- **Prediction:** {'Fraud (1)' if predicted_class else 'Normal (0)'}\n"
            f"- **Status:** {'✅ Correct' if match else '❌ Incorrect'}\n"
        )

    result_table = pd.DataFrame(
        [{
            "Fraud Probability": prob,
            "Threshold": threshold,
            "Fraud Risk %": fraud_percentage,
            "Predicted_Class": predicted_class,
        }]
    )

    return summary + comparison, result_table


def _validate_and_prepare_dataframe(df: pd.DataFrame):
    """Validate incoming dataframe columns and reorder them."""
    expected_cols = set(FEATURE_NAMES)
    actual_cols = set(df.columns)
    if expected_cols != actual_cols:
        missing = expected_cols - actual_cols
        extra = actual_cols - expected_cols
        raise gr.Error(
            "Column mismatch.\n"
            f"- Missing columns: {sorted(missing)}\n"
            f"- Extra columns: {sorted(extra)}"
        )
    return df[FEATURE_NAMES]


def _predict_dataframe(endpoint, region, df_features):
    predictions = []
    for _, row in df_features.iterrows():
        try:
            prob = _predict_row(endpoint, region, row.values)
        except Exception as exc:
            raise gr.Error(f"Prediction failed on row {_}: {exc}") from exc
        predictions.append(prob)
    return predictions


def predict_csv(endpoint, region, threshold, uploaded_file):
    if uploaded_file is None:
        raise gr.Error("Please upload a CSV file.")
    try:
        df = pd.read_csv(uploaded_file.name)
    except Exception as exc:
        raise gr.Error(f"Failed to read CSV: {exc}") from exc

    has_class = "Class" in df.columns
    y_true = df["Class"] if has_class else None
    df_features = df.drop(columns=["Class"]) if has_class else df.copy()

    df_features = _validate_and_prepare_dataframe(df_features)
    predictions = _predict_dataframe(endpoint, region, df_features)

    results = df_features.copy()
    results["Predicted_Probability"] = predictions
    results["Predicted_Class"] = [1 if p > threshold else 0 for p in predictions]

    metrics_md = "### 📊 Probability Stats\n"
    metrics_md += (
        f"- Min: `{min(predictions):.6f}`\n"
        f"- Max: `{max(predictions):.6f}`\n"
        f"- Avg: `{sum(predictions)/len(predictions):.6f}`\n"
    )

    if has_class:
        results["Actual_Class"] = y_true.values
        results["Correct"] = results["Predicted_Class"] == results["Actual_Class"]
        accuracy = results["Correct"].mean()
        metrics_md += f"\n### ✅ Accuracy: `{accuracy:.2%}` ({results['Correct'].sum()}/{len(results)})"

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    results.to_csv(temp_file.name, index=False)

    return results, metrics_md, temp_file.name


def batch_test(endpoint, region, threshold):
    """Run batch test against local test.csv."""
    if not os.path.exists("test.csv"):
        raise gr.Error("test.csv not found in the current directory.")
    test_df = pd.read_csv("test.csv")
    if "Class" not in test_df.columns:
        raise gr.Error("test.csv must contain a 'Class' column.")

    y_true = test_df["Class"].values
    df_features = test_df[FEATURE_NAMES]

    predictions = _predict_dataframe(endpoint, region, df_features)
    predicted_classes = [1 if p > threshold else 0 for p in predictions]
    accuracy = accuracy_score(y_true, predicted_classes)
    cm = confusion_matrix(y_true, predicted_classes)
    report = classification_report(y_true, predicted_classes, output_dict=True)

    summary_md = (
        f"### ✅ Batch Test Completed\n"
        f"- Samples: `{len(test_df)}`\n"
        f"- Accuracy: `{accuracy:.2%}`\n"
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Normal (0)", "Actual Fraud (1)"],
        columns=["Predicted Normal (0)", "Predicted Fraud (1)"],
    )
    report_df = pd.DataFrame(report).transpose()

    results = test_df.copy()
    results["Predicted_Probability"] = predictions
    results["Predicted_Class"] = predicted_classes
    results["Correct"] = results["Predicted_Class"] == results["Class"]

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    results.to_csv(temp_file.name, index=False)

    return summary_md, cm_df, report_df, results.head(20), temp_file.name


def _load_dataset(choice: str):
    file_map = {
        "Cleaned Dataset (creditcard_clean.csv)": "creditcard_clean.csv",
        "Original Dataset (creditcard.csv)": "creditcard.csv",
        "Training CSV (train.csv)": "train.csv",
        "Test CSV (test.csv)": "test.csv",
    }
    file_path = file_map.get(choice)
    if not file_path or not os.path.exists(file_path):
        raise gr.Error(f"{file_path} not found in the current directory.")
    df = pd.read_csv(file_path)
    return df, file_path


def advanced_data_analysis(dataset_choice):
    df, file_path = _load_dataset(dataset_choice)
    numeric_cols = df.select_dtypes(include=["number"]).columns

    summary_md = (
        f"### 🧠 Comprehensive Analysis ({dataset_choice})\n"
        f"- File: `{file_path}`\n"
        f"- Rows: `{len(df):,}` | Columns: `{len(df.columns)}`\n"
        f"- Numeric columns analyzed: `{len(numeric_cols)}`\n"
    )

    insights = []
    if "Class" in df.columns:
        fraud_ratio = df["Class"].mean()
        summary_md += f"- Fraud ratio: `{fraud_ratio:.4%}`\n"
        if fraud_ratio < 0.01:
            insights.append("Dataset is highly imbalanced; anomaly detection thresholds must be tuned carefully.")
        else:
            insights.append("Fraud ratio is relatively higher than typical credit-card datasets.")

    if "Amount" in df.columns:
        summary_md += f"- Median Amount: `{df['Amount'].median():.2f}` | 99th percentile: `{df['Amount'].quantile(0.99):.2f}`\n"
        insights.append("Transaction amounts are heavy-tailed; log-scaling helps stabilize training.")

    head_df = df.head(10)

    # Visualization block
    class_fig = amount_fig = hour_fig = corr_fig = None

    if "Class" in df.columns:
        fig, ax = plt.subplots(figsize=(4, 3))
        df["Class"].value_counts().sort_index().plot.bar(ax=ax, color=["#4CAF50", "#F44336"])
        ax.set_title("Class Distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        class_fig = fig

    if "Amount" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.histplot(df["Amount"], bins=60, ax=ax, color="#1E88E5")
        ax.set_title("Amount Distribution (log scale on Y)")
        ax.set_xlabel("Amount")
        ax.set_ylabel("Frequency")
        ax.set_yscale("log")
        amount_fig = fig

    if "Hour" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.boxplot(x="Hour", y="Amount", data=df.sample(min(len(df), 5000), random_state=42), ax=ax)
        ax.set_title("Transaction Amount by Hour")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Amount")
        hour_fig = fig

    if len(numeric_cols) >= 6:
        corr_cols = list(numeric_cols[:6])
        corr = df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, fmt=".2f")
        ax.set_title("Correlation Snapshot")
        corr_fig = fig
        insights.append("Correlations reveal hidden relationships; highly correlated dimensions may signal engineered latent features.")

    insight_md = "### 📝 Analyst Notes\n"
    if insights:
        for item in insights:
            insight_md += f"- {item}\n"
    else:
        insight_md += "- Dataset characteristics are within expected ranges."

    return summary_md, head_df, class_fig, amount_fig, hour_fig, corr_fig, insight_md


def feature_importance_analysis(sample_size):
    file_path = "train.csv"
    if not os.path.exists(file_path):
        raise gr.Error("train.csv not found in the current directory.")
    train_df = pd.read_csv(file_path)
    if "Class" not in train_df.columns:
        raise gr.Error("train.csv must contain 'Class' column.")

    usable_df = train_df[FEATURE_NAMES + ["Class"]]
    if sample_size and sample_size < len(usable_df):
        usable_df = usable_df.sample(sample_size, random_state=42)

    X = usable_df[FEATURE_NAMES]
    y = usable_df["Class"]
    model = XGBClassifier(
        n_estimators=120,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        random_state=42,
    )
    model.fit(X, y)

    importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    top_features = importances.sort_values(ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(5, 3))
    top_features.sort_values().plot.barh(ax=ax, color="#FF9800")
    ax.set_title("Top Feature Importances (XGBoost)")
    ax.set_xlabel("Importance")
    fig.tight_layout()

    notes = "### 🔍 Feature Importance Insights\n"
    for feat, value in top_features.items():
        notes += f"- `{feat}` importance: `{value:.4f}`\n"
    notes += "\nHigher scores indicate stronger influence on the fraud probability."

    return fig, notes

def build_interface():
    with gr.Blocks(title="Fraud Intelligence Workspace") as demo:
        gr.Markdown("# ♟️ Fraud Intelligence Workspace")
        gr.Markdown(
            "A combined data-analytics and model-testing surface for the SageMaker endpoint."
        )

        with gr.Tabs():
            # ------------------ DATA ANALYTICS HUB ------------------ #
            with gr.Tab("📈 Data Analytics"):
                gr.Markdown("### Dataset Explorer & Insights")
                dataset_choice = gr.Dropdown(
                    choices=[
                        "Cleaned Dataset (creditcard_clean.csv)",
                        "Original Dataset (creditcard.csv)",
                        "Training CSV (train.csv)",
                        "Test CSV (test.csv)",
                    ],
                    value="Cleaned Dataset (creditcard_clean.csv)",
                    label="Dataset",
                )
                analyze_button = gr.Button("🧠 Run Exploratory Analysis", variant="primary")
                analysis_summary = gr.Markdown()
                analysis_head = gr.Dataframe(interactive=False)
                analysis_class_plot = gr.Plot(label="Class Distribution")
                analysis_amount_plot = gr.Plot(label="Amount Distribution")
                analysis_hour_plot = gr.Plot(label="Amount by Hour")
                analysis_corr_plot = gr.Plot(label="Correlation Snapshot")
                analysis_notes = gr.Markdown()

                analyze_button.click(
                    fn=advanced_data_analysis,
                    inputs=[dataset_choice],
                    outputs=[
                        analysis_summary,
                        analysis_head,
                        analysis_class_plot,
                        analysis_amount_plot,
                        analysis_hour_plot,
                        analysis_corr_plot,
                        analysis_notes,
                    ],
                )

                gr.Markdown("### Feature Importance Laboratory")
                sample_slider = gr.Slider(
                    minimum=2000,
                    maximum=50000,
                    step=1000,
                    value=10000,
                    label="Sample Size for Training Importance Model",
                    info="Random sample from train.csv to keep computation manageable.",
                )
                importance_button = gr.Button("🔥 Compute Feature Importance", variant="secondary")
                importance_plot = gr.Plot()
                importance_notes = gr.Markdown()

                importance_button.click(
                    fn=feature_importance_analysis,
                    inputs=[sample_slider],
                    outputs=[importance_plot, importance_notes],
                )

            # ------------------ MODEL TESTER ------------------ #
            with gr.Tab("🧪 Model Tester"):
                gr.Markdown("### Endpoint Configuration")
                with gr.Row():
                    endpoint_input = gr.Textbox(
                        label="SageMaker Endpoint Name",
                        value="sagemaker-xgboost-2025-11-26-23-00-30-000",
                        placeholder="Enter your endpoint name",
                    )
                    region_input = gr.Dropdown(
                        choices=REGIONS,
                        value=REGIONS[0],
                        label="AWS Region",
                    )
                    threshold_input = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.0001,
                        label="Prediction Threshold",
                        info="Adjust to tune fraud sensitivity",
                    )

                with gr.Tabs():
                    with gr.Tab("📝 Manual Input"):
                        gr.Markdown("Enter feature values manually and compare with actual label.")
                        manual_inputs = []
                        with gr.Row():
                            with gr.Column():
                                manual_inputs.append(gr.Number(label="Time", value=0.0))
                                for i in range(1, 15):
                                    manual_inputs.append(gr.Number(label=f"V{i}", value=0.0))
                                manual_inputs.append(gr.Number(label="Amount", value=0.0))
                            with gr.Column():
                                for i in range(15, 29):
                                    manual_inputs.append(gr.Number(label=f"V{i}", value=0.0))
                                manual_inputs.append(gr.Number(label="Log_Amount", value=0.0))
                                manual_inputs.append(gr.Number(label="Hour", value=0.0))

                        actual_label = gr.Radio(
                            choices=["Unknown", "Normal (0)", "Fraud (1)"],
                            label="Actual Class (optional)",
                            value="Unknown",
                        )
                        manual_button = gr.Button("🔮 Predict", variant="primary")
                        manual_summary = gr.Markdown()
                        manual_table = gr.Dataframe(headers=["Metric", "Value"], interactive=False)

                        manual_button.click(
                            fn=manual_predict,
                            inputs=[endpoint_input, region_input, threshold_input, actual_label, *manual_inputs],
                            outputs=[manual_summary, manual_table],
                        )

                    with gr.Tab("📁 Upload CSV"):
                        gr.Markdown("Upload a CSV file containing the 32 features. Optional `Class` column for evaluation.")
                        csv_file = gr.File(label="CSV File", file_types=[".csv"])
                        csv_button = gr.Button("🔮 Predict All", variant="primary")
                        csv_results = gr.Dataframe(interactive=False)
                        csv_metrics = gr.Markdown()
                        csv_download = gr.File(label="Download Results CSV")

                        csv_button.click(
                            fn=predict_csv,
                            inputs=[endpoint_input, region_input, threshold_input, csv_file],
                            outputs=[csv_results, csv_metrics, csv_download],
                        )

                    with gr.Tab("📊 Batch Test (test.csv)"):
                        gr.Markdown("Run batch evaluation using the local `test.csv` file.")
                        batch_button = gr.Button("🔮 Run Batch Test", variant="primary")
                        batch_summary = gr.Markdown()
                        batch_cm = gr.Dataframe(label="Confusion Matrix", interactive=False)
                        batch_report = gr.Dataframe(label="Classification Report", interactive=False)
                        batch_preview = gr.Dataframe(label="Sample Results", interactive=False)
                        batch_download = gr.File(label="Download Full Results CSV")

                        batch_button.click(
                            fn=batch_test,
                            inputs=[endpoint_input, region_input, threshold_input],
                            outputs=[batch_summary, batch_cm, batch_report, batch_preview, batch_download],
                        )

        gr.Markdown("---")
        gr.Markdown("💡 Ensure the endpoint is active and reachable from this environment.")
    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(share=True)

