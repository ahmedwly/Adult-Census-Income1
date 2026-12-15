import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, classification_report)
from sklearn.decomposition import PCA
from scipy.stats import randint, uniform, loguniform
from mlxtend.frequent_patterns import fpgrowth, association_rules

st.set_page_config(page_title="Adult Census Income | Data Mining", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

NUM_COLS = ["age", "fnlwgt", "capital-gain-log", "capital-loss-log", "hours-per-week"]
CAT_COLS = ["workclass", "education", "marital-status", "occupation",
            "relationship", "race", "sex", "native-country"]
RAW_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
            "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
            "hours-per-week", "native-country", "income"]
AN_COLS = ["age", "fnlwgt", "capital-gain", "capital-loss", "hours-per-week"]

st.title("📊 Adult Census Income — Data Mining Project")
st.caption("Preprocessing • Exploratory Data Analysis • Classification • Association Rules • Anomaly Detection")
st.markdown("**Project goal:** predict whether a person's income is `>50K` or `<=50K` using the Adult Census Income dataset.")

@st.cache_data(show_spinner="Loading and preprocessing dataset...")
def load_data():
    local_zip = Path(__file__).parent / "adult.zip"
    if not local_zip.exists():
        raise FileNotFoundError("adult.zip is missing from the project repository.")
    zf = zipfile.ZipFile(local_zip)
    with zf:
        train = pd.read_csv(zf.open("adult.data"), names=RAW_COLS, sep=r",\s*", engine="python", na_values="?")
        test = pd.read_csv(zf.open("adult.test"), names=RAW_COLS, sep=r",\s*", engine="python",
                           na_values="?", skiprows=1)
    df = pd.concat([train, test], ignore_index=True).dropna(how="all")
    df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()
    missing_before = int(df.isna().sum().sum())
    duplicates_before = int(df.duplicated().sum())
    for col in df.columns:
        if df[col].isna().any():
            mode = df[col].mode()
            if len(mode):
                df[col] = df[col].fillna(mode.iloc[0])
    df = df.drop_duplicates().reset_index(drop=True)
    df["target"] = (df["income"] == ">50K").astype(int)
    df = df.drop(columns=["education-num"])
    df["capital-gain-log"] = np.log1p(df["capital-gain"])
    df["capital-loss-log"] = np.log1p(df["capital-loss"])
    df["native-country"] = np.where(df["native-country"] == "United-States", "United-States", "Other")
    return df, missing_before, duplicates_before

with st.sidebar:
    st.header("📊 Project Menu")
    st.markdown("**Project sections**")
    st.markdown("1. Overview & preprocessing\\n2. EDA\\n3. Classification\\n4. Association rules\\n5. Anomaly detection")

try:
    df, missing_before, duplicates_before = load_data()
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.info("Make sure adult.zip is included in the GitHub repository beside app.py.")
    st.stop()

tab_overview, tab_eda, tab_class, tab_rules, tab_anomaly = st.tabs(
    ["🏠 Overview", "📈 EDA", "🤖 Classification", "🔗 Association Rules", "🚨 Anomaly Detection"])

with tab_overview:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows after cleaning", f"{len(df):,}")
    c2.metric("Features", len(df.columns)-2)
    c3.metric("Missing values filled", f"{missing_before:,}")
    c4.metric("Duplicates removed", f"{duplicates_before:,}")
    st.markdown("### Preprocessing steps")
    st.markdown("""
    - Missing values: fill categorical missing values using the mode.
    - Duplicates: remove duplicated rows.
    - Target: `1` for income above 50K, otherwise `0`.
    - Remove `education-num` because it duplicates the education information.
    - Apply `log1p` to capital-gain and capital-loss.
    - Group native-country into `United-States` and `Other`.
    """)
    st.markdown("### Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown("### Descriptive statistics")
    st.dataframe(df[["age", "fnlwgt", "capital-gain", "capital-loss", "hours-per-week"]].describe().T,
                 use_container_width=True)
    st.markdown("### Target distribution")
    dist = df["income"].value_counts().rename_axis("Income").reset_index(name="Count")
    st.dataframe(dist, use_container_width=True)

with tab_eda:
    st.subheader("Exploratory Data Analysis")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="income", ax=ax)
        ax.set_title("Target distribution")
        st.pyplot(fig); plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["age"], bins=30, ax=ax)
        ax.set_title("Age distribution")
        st.pyplot(fig); plt.close(fig)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["hours-per-week"], bins=30, ax=ax)
        ax.set_title("Hours per week")
        st.pyplot(fig); plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="income", y="age", ax=ax)
        ax.set_title("Age by income")
        st.pyplot(fig); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col in zip(axes, ["education", "occupation", "marital-status"]):
        df.groupby(col)["target"].mean().sort_values().plot(kind="barh", ax=ax)
        ax.set_title(f">50K rate by {col}")
        ax.set_xlabel("Rate")
    st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df[NUM_COLS + ["target"]].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation heatmap")
    st.pyplot(fig); plt.close(fig)
    st.caption("The income classes are imbalanced; the >50K class is the smaller group.")

with tab_class:
    st.subheader("Classification")
    st.write("Train/test split: 80/20 with stratification. Scaling and One-Hot Encoding are applied inside the pipeline.")
    with st.expander("Training settings", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
            cv_splits = st.selectbox("Cross-validation folds", [3, 5], index=0)
        with col_b:
            n_iter = st.slider("Randomized search iterations per model", 3, 20, 6)
            seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    st.warning("Training all four models with cross-validation can take several minutes, depending on your computer.")
    if st.button("🚀 Train and compare models", type="primary"):
        X = df[NUM_COLS + CAT_COLS]
        y = df["target"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=int(seed))
        prep = ColumnTransformer([
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)
        ], sparse_threshold=0)
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=int(seed))
        models = {
            "Logistic Regression": (LogisticRegression(solver="liblinear", max_iter=1000), {
                "clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"],
                "clf__class_weight": [None, "balanced"]}),
            "Decision Tree": (DecisionTreeClassifier(random_state=int(seed)), {
                "clf__criterion": ["gini", "entropy"], "clf__max_depth": [5, 8, 12, None],
                "clf__min_samples_split": [2, 10, 50], "clf__min_samples_leaf": [1, 5, 20],
                "clf__class_weight": [None, "balanced"]}),
            "Random Forest": (RandomForestClassifier(random_state=int(seed), n_jobs=-1), {
                "clf__n_estimators": randint(100, 300), "clf__max_depth": [8, 12, 16, 20, None],
                "clf__min_samples_split": randint(2, 30), "clf__min_samples_leaf": randint(1, 15),
                "clf__max_features": ["sqrt", "log2", 0.3],
                "clf__class_weight": [None, "balanced", "balanced_subsample"]}),
            "Gradient Boosting": (HistGradientBoostingClassifier(random_state=int(seed)), {
                "clf__learning_rate": loguniform(0.01, 0.3), "clf__max_iter": randint(100, 300),
                "clf__max_depth": [None, 3, 5, 8], "clf__max_leaf_nodes": randint(15, 63),
                "clf__min_samples_leaf": randint(10, 60), "clf__l2_regularization": uniform(0, 2)})
        }
        results, fitted = [], {}
        progress = st.progress(0)
        status = st.empty()
        for i, (name, (model, params)) in enumerate(models.items()):
            status.write(f"Training {name} ({i+1}/4)...")
            pipe = Pipeline([("prep", prep), ("clf", model)])
            search = RandomizedSearchCV(pipe, params, n_iter=n_iter, cv=cv, scoring="accuracy",
                                        n_jobs=-1, random_state=int(seed), refit=True)
            search.fit(X_train, y_train)
            best = search.best_estimator_
            pred = best.predict(X_test)
            prob = best.predict_proba(X_test)[:, 1]
            fitted[name] = best
            results.append({"Model": name, "CV Accuracy": search.best_score_,
                            "Accuracy": accuracy_score(y_test, pred),
                            "Precision": precision_score(y_test, pred, zero_division=0),
                            "Recall": recall_score(y_test, pred, zero_division=0),
                            "F1": f1_score(y_test, pred, zero_division=0),
                            "ROC-AUC": roc_auc_score(y_test, prob)})
            progress.progress((i+1)/4)
        results_df = pd.DataFrame(results).set_index("Model").round(4)
        best_name = results_df["CV Accuracy"].idxmax()
        st.session_state["classification_results"] = results_df
        st.session_state["classification_models"] = fitted
        st.session_state["classification_data"] = (X_train, X_test, y_train, y_test, best_name, cv, int(seed))
        status.success(f"Finished. Best model by CV Accuracy: {best_name}")
    if "classification_results" in st.session_state:
        results_df = st.session_state["classification_results"]
        st.markdown("### Model metrics")
        st.dataframe(results_df, use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        results_df[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig); plt.close(fig)
        X_train, X_test, y_train, y_test, best_name, cv, seed_used = st.session_state["classification_data"]
        best_models = st.session_state["classification_models"]
        st.success(f"Best model by CV Accuracy: **{best_name}**")
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_estimator(best_models[best_name], X_test, y_test, ax=ax, colorbar=False)
        st.pyplot(fig); plt.close(fig)
        st.text("Classification report")
        st.code(classification_report(y_test, best_models[best_name].predict(X_test), zero_division=0))
        if st.button("Tune decision threshold"):
            from sklearn.model_selection import cross_val_predict
            oof = cross_val_predict(best_models[best_name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
            thresholds = np.arange(0.30, 0.71, 0.01)
            best_th = thresholds[np.argmax([accuracy_score(y_train, oof > t) for t in thresholds])]
            probs = best_models[best_name].predict_proba(X_test)[:, 1]
            compare = pd.DataFrame({
                "Threshold": [0.5, round(float(best_th), 2)],
                "Accuracy": [accuracy_score(y_test, probs > 0.5), accuracy_score(y_test, probs > best_th)],
                "F1": [f1_score(y_test, probs > 0.5), f1_score(y_test, probs > best_th)]
            }, index=["Default", "Tuned"]).round(4)
            st.write(f"Best threshold from training cross-validation: **{best_th:.2f}**")
            st.dataframe(compare, use_container_width=True)

with tab_rules:
    st.subheader("Association Rules — FP-Growth")
    c1, c2 = st.columns(2)
    with c1: min_support = st.slider("Minimum support", 0.01, 0.20, 0.05, 0.01)
    with c2: min_conf = st.slider("Minimum confidence", 0.30, 0.95, 0.60, 0.05)
    if st.button("Generate association rules", type="primary"):
        with st.spinner("Finding frequent itemsets and rules..."):
            ar = df.copy()
            ar["age"] = pd.cut(ar["age"], [0, 25, 35, 50, 65, 100],
                               labels=["age<=25", "age26-35", "age36-50", "age51-65", "age65+"])
            ar["hours"] = pd.cut(ar["hours-per-week"], [0, 34, 45, 100],
                                 labels=["hours-part", "hours-full", "hours-over"])
            ar["capital"] = np.where(ar["capital-gain"] > 0, "has-capital-gain", "no-capital-gain")
            ar["income"] = "income" + ar["income"]
            cols = ["age", "hours", "capital", "workclass", "education", "marital-status",
                    "occupation", "relationship", "sex", "income"]
            basket = pd.get_dummies(ar[cols].astype(str), prefix="", prefix_sep="").astype(bool)
            freq = fpgrowth(basket, min_support=min_support, use_colnames=True)
            try:
                rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
            except TypeError:
                rules = association_rules(freq, num_itemsets=len(basket), metric="confidence", min_threshold=min_conf)
            rules = rules[rules["lift"] > 1.2].sort_values("lift", ascending=False)
            st.session_state["rules"] = rules
            st.session_state["freq_count"] = len(freq)
    if "rules" in st.session_state:
        rules = st.session_state["rules"]
        show_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
        st.metric("Frequent itemsets", st.session_state["freq_count"])
        st.metric("Rules with lift > 1.2", len(rules))
        if len(rules):
            display_rules = rules[show_cols].copy()
            display_rules["antecedents"] = display_rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
            display_rules["consequents"] = display_rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
            st.dataframe(display_rules.head(30), use_container_width=True)
            high = rules[rules["consequents"].apply(lambda s: "income>50K" in s)]
            st.markdown("### Rules leading to income >50K")
            high_display = high[show_cols].copy()
            if len(high_display):
                high_display["antecedents"] = high_display["antecedents"].apply(lambda x: ", ".join(sorted(x)))
                high_display["consequents"] = high_display["consequents"].apply(lambda x: ", ".join(sorted(x)))
                st.dataframe(high_display.head(20), use_container_width=True)
            else:
                st.info("No rules leading to income >50K were found with the current thresholds.")
            fig, ax = plt.subplots(figsize=(7, 4))
            sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", alpha=.7)
            fig.colorbar(sc, ax=ax, label="Lift")
            ax.set_xlabel("Support"); ax.set_ylabel("Confidence"); ax.set_title("Association rules")
            st.pyplot(fig); plt.close(fig)
        else:
            st.info("No rules found. Try lowering support or confidence.")
    st.caption("Support = frequency of a rule; Confidence = likelihood of the consequent given the antecedent; Lift > 1 indicates a positive association.")

with tab_anomaly:
    st.subheader("Anomaly Detection — Isolation Forest")
    contamination = st.slider("Expected anomaly proportion (contamination)", 0.005, 0.10, 0.02, 0.005)
    if st.button("Run anomaly detection", type="primary"):
        with st.spinner("Detecting unusual records..."):
            Xa = StandardScaler().fit_transform(df[AN_COLS])
            iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
            mask = iso.fit_predict(Xa) == -1
            st.session_state["anomaly_mask"] = mask
            st.session_state["anomaly_scaled"] = Xa
    if "anomaly_mask" in st.session_state:
        mask = st.session_state["anomaly_mask"]
        Xa = st.session_state["anomaly_scaled"]
        st.metric("Detected anomalies", f"{int(mask.sum()):,}", f"{mask.mean():.2%} of rows")
        comparison = df.groupby(pd.Series(mask, index=df.index, name="Anomaly"))[AN_COLS + ["target"]].mean().T.round(2)
        st.dataframe(comparison, use_container_width=True)
        Z = PCA(n_components=2, random_state=42).fit_transform(Xa)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(Z[~mask, 0], Z[~mask, 1], s=4, alpha=.25, label="Normal")
        ax.scatter(Z[mask, 0], Z[mask, 1], s=12, alpha=.7, label="Anomaly")
        ax.legend(); ax.set_title("Isolation Forest anomalies (PCA 2D)")
        st.pyplot(fig); plt.close(fig)
        st.caption("Anomalies are unusual records, not necessarily errors.")

st.divider()
st.caption("Adult Census Income dataset • Data Mining coursework project")
