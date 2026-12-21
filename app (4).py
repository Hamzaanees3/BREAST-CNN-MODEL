import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Breast Cancer Classification", page_icon="🩺", layout="wide")
st.title("Breast Cancer Classification and Data Analysis")
st.caption("Educational machine-learning demonstration using the Wisconsin breast cancer dataset. Not for medical diagnosis.")

@st.cache_data
def load_dataset():
    # Accept either an extracted CSV or the uploaded ZIP used in the Colab notebook.
    candidates = [Path("breast-cancer.csv"), Path("data/breast-cancer.csv"), Path("archive (4).zip")]
    for path in candidates:
        if path.exists() and path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.exists() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if csvs:
                    with zf.open(csvs[0]) as f:
                        return pd.read_csv(f)
    raise FileNotFoundError("Dataset not found. Add breast-cancer.csv or archive (4).zip to the repository.")

try:
    df = load_dataset()
except Exception as exc:
    st.error(str(exc))
    st.info("Upload breast-cancer.csv or archive (4).zip to the same GitHub repository folder as app.py.")
    st.stop()

required = {"diagnosis"}
if not required.issubset(df.columns):
    st.error("The CSV must contain a 'diagnosis' column.")
    st.stop()

# The source dataset includes an ID column that is not a model feature.
feature_df = df.drop(columns=[c for c in ["id", "diagnosis", "Unnamed: 32"] if c in df.columns])
feature_df = feature_df.apply(pd.to_numeric, errors="coerce")
valid = feature_df.notna().all(axis=1) & df["diagnosis"].isin(["M", "B"])
X = feature_df.loc[valid]
y = df.loc[valid, "diagnosis"].map({"B": 0, "M": 1})
if X.empty or X.shape[1] == 0:
    st.error("No usable numeric feature columns were found in the dataset.")
    st.stop()

st.subheader("Dataset overview")
a, b, c = st.columns(3)
a.metric("Total records", f"{len(df):,}")
b.metric("Usable records", f"{len(X):,}")
c.metric("Features", X.shape[1])
st.dataframe(df.head(10), use_container_width=True)

left, right = st.columns(2)
with left:
    st.markdown("**Diagnosis distribution**")
    counts = df["diagnosis"].value_counts().reindex(["B", "M"]).fillna(0)
    fig, ax = plt.subplots()
    ax.bar(["Benign (B)", "Malignant (M)"], counts.values)
    ax.set_ylabel("Number of records")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.markdown("**Missing values by column**")
    missing = df.isna().sum().sort_values(ascending=False)
    st.dataframe(missing[missing > 0].rename("Missing values").to_frame(), use_container_width=True)

st.subheader("Train a classification model")
test_size = st.slider("Test data percentage", min_value=10, max_value=40, value=20, step=5)
if st.button("Train model", type="primary"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = accuracy_score(y_test, predictions)
    st.metric("Test accuracy", f"{score:.2%}")
    st.text("Classification report")
    st.code(classification_report(y_test, predictions, target_names=["Benign", "Malignant"], zero_division=0))
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion matrix")
    for (i, j), value in __import__("numpy").ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    st.pyplot(fig)
    plt.close(fig)
    st.success("Model training and evaluation completed.")
    st.warning("This is an educational model, not a clinically validated diagnostic tool.")

st.caption("Note: This deployable app provides dataset analysis and a Random Forest classification baseline. The DCGAN/CNN experiments in the original Colab notebook are not run by this lightweight web app.")
