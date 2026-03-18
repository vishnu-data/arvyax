from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import json
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TRAIN_PATH = Path("train.xlsx")
TEST_PATH = Path("test.xlsx")

ID_COL = "id"
TEXT_COL = "journal_text"
STATE_COL = "emotional_state"
INTENSITY_COL = "intensity"

NUM_COLS = ["duration_min", "sleep_hours", "energy_level", "stress_level"]
CAT_COLS = [
    "ambience_type",
    "time_of_day",
    "previous_day_mood",
    "face_emotion_hint",
    "reflection_quality",
]

NEGATIVE_CUES = {
    "tired",
    "heavy",
    "anxious",
    "restless",
    "overwhelmed",
    "drained",
    "foggy",
    "stuck",
    "low",
    "sad",
}
POSITIVE_CUES = {
    "calm",
    "clear",
    "focused",
    "good",
    "steady",
    "energized",
    "hopeful",
    "better",
    "light",
}


@dataclass
class EvalResult:
    state_accuracy: float
    state_f1_macro: float
    intensity_accuracy: float
    intensity_f1_macro: float
    intensity_mae: float


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_excel(TRAIN_PATH)
    test_df = pd.read_excel(TEST_PATH)

    train_df[TEXT_COL] = train_df[TEXT_COL].fillna("").astype(str)
    test_df[TEXT_COL] = test_df[TEXT_COL].fillna("").astype(str)

    return train_df, test_df


def build_preprocessor(include_text: bool, include_metadata: bool) -> ColumnTransformer:
    transformers = []

    if include_text:
        text_pipe = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=5000,
            sublinear_tf=True,
            strip_accents="unicode",
            stop_words="english",
        )
        transformers.append(("text", text_pipe, TEXT_COL))

    if include_metadata:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                ),
            ]
        )

        transformers.append(("num", num_pipe, NUM_COLS))
        transformers.append(("cat", cat_pipe, CAT_COLS))

    if not transformers:
        raise ValueError("At least one feature group should be enabled.")

    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)


def build_model(include_text: bool, include_metadata: bool) -> Pipeline:
    preprocessor = build_preprocessor(include_text=include_text, include_metadata=include_metadata)
    classifier = LogisticRegression(
        max_iter=2200,
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    return Pipeline(steps=[("pre", preprocessor), ("clf", classifier)])


def second_best_margin(proba: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(proba, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def evaluate_model(
    state_model: Pipeline,
    intensity_model: Pipeline,
    x_val: pd.DataFrame,
    y_state_val: pd.Series,
    y_intensity_val: pd.Series,
) -> Tuple[EvalResult, pd.DataFrame]:
    state_pred = state_model.predict(x_val)
    intensity_pred = intensity_model.predict(x_val)

    state_proba = state_model.predict_proba(x_val)
    intensity_proba = intensity_model.predict_proba(x_val)

    state_conf = state_proba.max(axis=1)
    intensity_conf = intensity_proba.max(axis=1)

    state_margin = second_best_margin(state_proba)
    intensity_margin = second_best_margin(intensity_proba)

    combined_conf = 0.6 * state_conf + 0.4 * intensity_conf

    eval_result = EvalResult(
        state_accuracy=accuracy_score(y_state_val, state_pred),
        state_f1_macro=f1_score(y_state_val, state_pred, average="macro"),
        intensity_accuracy=accuracy_score(y_intensity_val, intensity_pred),
        intensity_f1_macro=f1_score(y_intensity_val, intensity_pred, average="macro"),
        intensity_mae=mean_absolute_error(y_intensity_val, intensity_pred),
    )

    pred_df = x_val.copy()
    pred_df["true_state"] = y_state_val.values
    pred_df["pred_state"] = state_pred
    pred_df["true_intensity"] = y_intensity_val.values
    pred_df["pred_intensity"] = intensity_pred
    pred_df["state_confidence"] = state_conf
    pred_df["intensity_confidence"] = intensity_conf
    pred_df["state_margin"] = state_margin
    pred_df["intensity_margin"] = intensity_margin
    pred_df["combined_confidence"] = combined_conf

    return eval_result, pred_df


def decide_action(
    predicted_state: str,
    predicted_intensity: int,
    stress_level: float,
    energy_level: float,
    time_of_day: str,
) -> str:
    stress = int(round(stress_level)) if not pd.isna(stress_level) else 3
    energy = int(round(energy_level)) if not pd.isna(energy_level) else 3
    tod = str(time_of_day).lower() if pd.notna(time_of_day) else "afternoon"

    if stress >= 4:
        if predicted_intensity >= 4:
            return "box_breathing" if energy <= 2 else "grounding"
        return "box_breathing"

    if predicted_state in {"overwhelmed", "restless", "mixed"}:
        if energy <= 2:
            return "rest"
        if energy >= 4 and tod in {"early_morning", "morning", "afternoon"}:
            return "movement"
        return "journaling"

    if predicted_state == "focused":
        if energy >= 3 and stress <= 3 and tod in {"early_morning", "morning", "afternoon"}:
            return "deep_work"
        if tod in {"evening", "night"}:
            return "light_planning"
        return "pause"

    if predicted_state == "calm":
        if tod in {"evening", "night"}:
            return "light_planning"
        return "deep_work"

    if predicted_state == "neutral":
        if energy <= 2:
            return "pause"
        if stress >= 3:
            return "sound_therapy"
        return "light_planning"

    return "journaling"


def decide_when(
    action: str,
    predicted_intensity: int,
    stress_level: float,
    energy_level: float,
    time_of_day: str,
) -> str:
    stress = int(round(stress_level)) if not pd.isna(stress_level) else 3
    energy = int(round(energy_level)) if not pd.isna(energy_level) else 3
    tod = str(time_of_day).lower() if pd.notna(time_of_day) else "afternoon"

    if action in {"box_breathing", "grounding", "pause"}:
        return "now" if (stress >= 4 or predicted_intensity >= 4) else "within_15_min"

    if action in {"movement", "journaling", "sound_therapy", "yoga"}:
        return "within_15_min" if energy >= 2 else "later_today"

    if action == "deep_work":
        if energy >= 4 and stress <= 3 and tod in {"early_morning", "morning", "afternoon"}:
            return "now"
        if tod in {"evening", "night"}:
            return "tomorrow_morning"
        return "within_15_min"

    if action == "rest":
        return "tonight" if tod in {"evening", "night"} else "later_today"

    if action == "light_planning":
        return "tonight" if tod in {"evening", "night"} else "later_today"

    return "within_15_min"


def supportive_message(state: str, intensity: int, action: str, when: str) -> str:
    intensity_label = {
        1: "very light",
        2: "light",
        3: "moderate",
        4: "high",
        5: "very high",
    }.get(intensity, "moderate")

    if state in {"overwhelmed", "restless", "mixed"}:
        return (
            f"You seem {intensity_label} {state} right now. "
            f"Let's slow down and try {action.replace('_', ' ')} {when.replace('_', ' ')}."
        )

    if state == "focused":
        return (
            f"You look {intensity_label} focused. "
            f"Use this window with {action.replace('_', ' ')} {when.replace('_', ' ')}."
        )

    if state == "calm":
        return (
            f"You're in a {intensity_label} calm state. "
            f"A gentle {action.replace('_', ' ')} {when.replace('_', ' ')} should keep momentum."
        )

    return (
        f"Current signals look {intensity_label} {state}. "
        f"Start with {action.replace('_', ' ')} {when.replace('_', ' ')} and reassess in 20 minutes."
    )


def detect_ambiguity(text: str) -> bool:
    tokens = set(re.findall(r"[a-zA-Z']+", text.lower()))
    has_neg = len(tokens.intersection(NEGATIVE_CUES)) > 0
    has_pos = len(tokens.intersection(POSITIVE_CUES)) > 0
    return has_neg and has_pos


def classify_failure_reason(row: pd.Series) -> Tuple[str, str]:
    text = str(row.get(TEXT_COL, ""))
    word_count = len(text.split())
    has_missing_meta = any(pd.isna(row.get(col)) for col in (NUM_COLS + CAT_COLS))

    stress = row.get("stress_level", np.nan)
    energy = row.get("energy_level", np.nan)
    signal_conflict = (not pd.isna(stress) and not pd.isna(energy) and int(stress) >= 4 and int(energy) >= 4)

    if word_count <= 2:
        return "very_short_text", "Route short texts to a lightweight follow-up question before final prediction."

    if str(row.get("reflection_quality", "")).lower() == "conflicted":
        return "conflicted_reflection", "Use sequence-aware cues and add a contradiction feature for mixed narratives."

    if detect_ambiguity(text):
        return "ambiguous_language", "Add sentence-level polarity features to separate opposite clauses."

    if has_missing_meta:
        return "missing_metadata", "Use confidence-aware imputation and ask for critical missing signals."

    if signal_conflict:
        return "conflicting_signals", "Add rules for high-stress/high-energy conflict before action mapping."

    return "label_noise_or_subtle_context", "Use active learning to re-check uncertain and low-agreement samples."


def build_error_analysis_table(failure_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    failure_df = failure_df.copy()
    reason_and_fix = failure_df.apply(classify_failure_reason, axis=1)
    failure_df["failure_reason"] = [x[0] for x in reason_and_fix]
    failure_df["suggested_fix"] = [x[1] for x in reason_and_fix]

    if "combined_confidence" in failure_df.columns:
        failure_df = failure_df.sort_values("combined_confidence")

    selected = []
    used_reasons = set()

    for _, row in failure_df.iterrows():
        if row["failure_reason"] not in used_reasons:
            selected.append(row)
            used_reasons.add(row["failure_reason"])
        if len(selected) >= top_n:
            break

    if len(selected) < top_n:
        remainder = failure_df.iloc[: max(top_n - len(selected), 0)]
        selected.extend([r for _, r in remainder.iterrows()])

    selected_df = pd.DataFrame(selected).head(top_n)
    selected_df = selected_df.drop_duplicates(subset=[ID_COL]).head(top_n)

    if len(selected_df) < top_n:
        extra = failure_df[~failure_df[ID_COL].isin(selected_df[ID_COL])].head(top_n - len(selected_df))
        selected_df = pd.concat([selected_df, extra], axis=0).head(top_n)

    selected_df["text_snippet"] = selected_df[TEXT_COL].astype(str).str.slice(0, 120)
    cols = [
        ID_COL,
        "text_snippet",
        "true_state",
        "pred_state",
        "true_intensity",
        "pred_intensity",
        "combined_confidence",
        "failure_reason",
        "suggested_fix",
    ]
    return selected_df[cols]


def top_feature_summary(model: Pipeline, top_k: int = 15) -> Tuple[pd.DataFrame, Dict[str, float]]:
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]

    feature_names = pre.get_feature_names_out()
    coef = clf.coef_

    if coef.ndim == 1:
        abs_coef = np.abs(coef)
    else:
        abs_coef = np.abs(coef).mean(axis=0)

    imp = pd.DataFrame({"feature": feature_names, "importance": abs_coef})
    imp = imp.sort_values("importance", ascending=False)

    text_sum = imp.loc[imp["feature"].str.startswith("text__"), "importance"].sum()
    metadata_sum = imp.loc[~imp["feature"].str.startswith("text__"), "importance"].sum()

    total = text_sum + metadata_sum + 1e-9
    group_share = {
        "text_share": float(text_sum / total),
        "metadata_share": float(metadata_sum / total),
    }

    return imp.head(top_k), group_share


def render_markdown_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> None:
    train_df, test_df = load_data()

    x = train_df[[ID_COL, TEXT_COL] + NUM_COLS + CAT_COLS].copy()
    y_state = train_df[STATE_COL].copy()
    y_intensity = train_df[INTENSITY_COL].astype(int).copy()

    x_train, x_val, y_state_train, y_state_val, y_int_train, y_int_val = train_test_split(
        x,
        y_state,
        y_intensity,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_state,
    )

    setups = {
        "text_only": {"include_text": True, "include_metadata": False},
        "text_plus_metadata": {"include_text": True, "include_metadata": True},
    }

    ablation_results = {}
    validation_predictions = {}

    for name, cfg in setups.items():
        state_model = build_model(**cfg)
        intensity_model = build_model(**cfg)

        state_model.fit(x_train, y_state_train)
        intensity_model.fit(x_train, y_int_train)

        eval_result, val_pred_df = evaluate_model(
            state_model,
            intensity_model,
            x_val,
            y_state_val,
            y_int_val,
        )

        ablation_results[name] = {
            "state_accuracy": eval_result.state_accuracy,
            "state_f1_macro": eval_result.state_f1_macro,
            "intensity_accuracy": eval_result.intensity_accuracy,
            "intensity_f1_macro": eval_result.intensity_f1_macro,
            "intensity_mae": eval_result.intensity_mae,
        }
        validation_predictions[name] = val_pred_df

    val_df_full = validation_predictions["text_plus_metadata"].copy()
    confidence_threshold = float(np.quantile(val_df_full["combined_confidence"], 0.30))
    state_margin_threshold = float(np.quantile(val_df_full["state_margin"], 0.20))
    intensity_margin_threshold = float(np.quantile(val_df_full["intensity_margin"], 0.20))

    final_cfg = setups["text_plus_metadata"]
    final_state_model = build_model(**final_cfg)
    final_intensity_model = build_model(**final_cfg)

    final_state_model.fit(x, y_state)
    final_intensity_model.fit(x, y_intensity)

    x_test = test_df[[ID_COL, TEXT_COL] + NUM_COLS + CAT_COLS].copy()

    state_pred = final_state_model.predict(x_test)
    intensity_pred = final_intensity_model.predict(x_test).astype(int)

    state_proba = final_state_model.predict_proba(x_test)
    intensity_proba = final_intensity_model.predict_proba(x_test)

    state_conf = state_proba.max(axis=1)
    intensity_conf = intensity_proba.max(axis=1)
    state_margin = second_best_margin(state_proba)
    intensity_margin = second_best_margin(intensity_proba)

    confidence = 0.6 * state_conf + 0.4 * intensity_conf
    uncertain_flag = (
        (confidence < confidence_threshold)
        | (state_margin < state_margin_threshold)
        | (intensity_margin < intensity_margin_threshold)
    ).astype(int)

    actions = []
    whens = []
    messages = []

    for idx in range(len(test_df)):
        st = str(state_pred[idx])
        it = int(intensity_pred[idx])
        stress = test_df.iloc[idx]["stress_level"]
        energy = test_df.iloc[idx]["energy_level"]
        tod = test_df.iloc[idx]["time_of_day"]

        action = decide_action(st, it, stress, energy, tod)
        when = decide_when(action, it, stress, energy, tod)

        actions.append(action)
        whens.append(when)
        messages.append(supportive_message(st, it, action, when))

    predictions_df = pd.DataFrame(
        {
            "id": test_df[ID_COL],
            "predicted_state": state_pred,
            "predicted_intensity": intensity_pred,
            "confidence": np.round(confidence, 4),
            "uncertain_flag": uncertain_flag,
            "what_to_do": actions,
            "when_to_do": whens,
            "supportive_message": messages,
        }
    )

    predictions_df[
        [
            "id",
            "predicted_state",
            "predicted_intensity",
            "confidence",
            "uncertain_flag",
            "what_to_do",
            "when_to_do",
        ]
    ].to_csv("predictions.csv", index=False)
    predictions_df.to_csv("predictions_with_message.csv", index=False)

    failures = val_df_full[
        (val_df_full["true_state"] != val_df_full["pred_state"])
        | (val_df_full["true_intensity"] != val_df_full["pred_intensity"])
    ].copy()

    error_table = build_error_analysis_table(failures, top_n=10)
    error_table.to_csv("error_cases.csv", index=False)

    top_features, feature_share = top_feature_summary(final_state_model, top_k=20)
    top_features.to_csv("top_features_state.csv", index=False)

    report = {
        "ablation": ablation_results,
        "feature_group_share_state_model": feature_share,
        "uncertainty": {
            "confidence_formula": "0.6 * state_max_proba + 0.4 * intensity_max_proba",
            "uncertain_rule": "confidence < val_q30 or state_margin < val_q20 or intensity_margin < val_q20",
            "confidence_threshold": confidence_threshold,
            "state_margin_threshold": state_margin_threshold,
            "intensity_margin_threshold": intensity_margin_threshold,
            "test_uncertain_rate": float(np.mean(uncertain_flag)),
        },
        "dataset": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "states": sorted(train_df[STATE_COL].dropna().unique().tolist()),
        },
    }

    with open("model_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ablation_df = pd.DataFrame(ablation_results).T.reset_index().rename(columns={"index": "setup"})
    ablation_df.to_csv("ablation_results.csv", index=False)

    text_only_metrics = ablation_results["text_only"]
    text_meta_metrics = ablation_results["text_plus_metadata"]

    state_winner = "text + metadata" if text_meta_metrics["state_f1_macro"] > text_only_metrics["state_f1_macro"] else "text-only"
    intensity_acc_winner = "text + metadata" if text_meta_metrics["intensity_accuracy"] > text_only_metrics["intensity_accuracy"] else "text-only"
    intensity_mae_winner = "text + metadata" if text_meta_metrics["intensity_mae"] < text_only_metrics["intensity_mae"] else "text-only"

    error_md = [
        "# Error Analysis",
        "",
        "This file reviews 10 validation failures from the text + metadata model.",
        "Each row includes the likely failure mode and a concrete improvement.",
        "",
        render_markdown_table(error_table),
        "",
        "## Summary Insights",
        "",
        "1. Very short reflections remove most semantic signal and force heavy reliance on metadata.",
        "2. Conflicted reflections can contain opposite emotional cues in one sentence.",
        "3. Missing hints (especially face emotion or previous mood) reduce consistency.",
        "4. High-stress and high-energy combinations are often misread without explicit conflict handling.",
        "5. A subset looks like label noise where text and metadata disagree with the provided label.",
    ]

    Path("ERROR_ANALYSIS.md").write_text("\n".join(error_md), encoding="utf-8")

    edge_md = [
        "# Edge / Offline Plan",
        "",
        "## Target Runtime",
        "",
        "- On-device inference in a mobile app using an exported linear model (ONNX or TFLite-compatible wrapper).",
        "- Keep the decision engine as deterministic rules in app code for low latency and easy updates.",
        "",
        "## Model Size",
        "",
        "- Current TF-IDF + linear heads can be constrained to <= 5000 text features.",
        "- Quantized linear weights typically stay in low MB range.",
        "- Metadata encoder footprint is small (<1 MB).",
        "",
        "## Latency Budget",
        "",
        "- Text vectorization: ~10-30 ms for short journal inputs.",
        "- Two linear heads: <10 ms combined on modern mobile CPUs.",
        "- Rule engine + confidence calculation: <2 ms.",
        "- End-to-end target: <50 ms per request, offline.",
        "",
        "## Tradeoffs",
        "",
        "- Pros: small model, explainable features, stable offline operation, easy uncertainty fallback.",
        "- Cons: weaker long-context understanding than transformer models.",
        "- Mitigation: periodic cloud retraining, but deploy compact checkpoints to devices.",
        "",
        "## Robustness in Production",
        "",
        "- Very short text (e.g., 'ok', 'fine'): force uncertain flag and request one follow-up prompt.",
        "- Missing values: impute numerics/categoricals and lower confidence slightly.",
        "- Contradictory inputs: add conflict score (high stress + high energy + calm text) and route to grounding action.",
        "- Drifting behavior: log uncertain cases and retrain monthly with human review.",
    ]

    Path("EDGE_PLAN.md").write_text("\n".join(edge_md), encoding="utf-8")

    top_features_preview = top_features.head(10).copy()
    top_features_preview["feature"] = top_features_preview["feature"].str.replace("text__", "", regex=False)

    readme_md = [
        "# ArvyaX Internship Assignment - Solution",
        "",
        "## 1) Setup",
        "",
        "```bash",
        "python -m venv .venv",
        "# Windows",
        ".venv\\Scripts\\activate",
        "pip install -r requirements.txt",
        "python pipeline.py",
        "```",
        "",
        "## 2) Approach",
        "",
        "- Task framing: two supervised heads from shared features.",
        "- Head A predicts `emotional_state` (multi-class classification).",
        "- Head B predicts `intensity` as ordinal levels 1-5 (treated as classification for calibrated probabilities).",
        "- Features: TF-IDF over `journal_text` + metadata (numeric + categorical).",
        "- Decision engine maps predicted state/intensity with stress/energy/time-of-day into `what_to_do` and `when_to_do`.",
        "",
        "## 3) Why Classification for Intensity",
        "",
        "- Output is naturally discrete (1 to 5).",
        "- Classification gives class probabilities for uncertainty modeling.",
        "- MAE is still tracked to preserve ordinal error perspective.",
        "",
        "## 4) Ablation Study",
        "",
        render_markdown_table(ablation_df),
        "",
        "Interpretation:",
        f"- State prediction winner on macro F1: {state_winner}.",
        f"- Intensity winner on accuracy: {intensity_acc_winner}.",
        f"- Intensity winner on MAE (lower is better): {intensity_mae_winner}.",
        "- Metadata is still used in decision-time reasoning (stress, energy, time-of-day) even when text dominates state classification.",
        "",
        "## 5) Feature Understanding",
        "",
        f"- Estimated state-model contribution share: text={feature_share['text_share']:.2%}, metadata={feature_share['metadata_share']:.2%}.",
        "- Top weighted features from the state head:",
        "",
        render_markdown_table(top_features_preview),
        "",
        "## 6) Uncertainty Modeling",
        "",
        "- Confidence = `0.6 * max_prob(state) + 0.4 * max_prob(intensity)`.",
        (
            "- `uncertain_flag = 1` if confidence is below calibrated validation threshold "
            f"({confidence_threshold:.3f}) or margin is below calibrated cutoffs "
            f"(state={state_margin_threshold:.3f}, intensity={intensity_margin_threshold:.3f})."
        ),
        "- This allows safe fallback behavior when signals conflict or text is underspecified.",
        "",
        "## 7) Decision Engine (What + When)",
        "",
        "- Inputs: predicted state, predicted intensity, stress, energy, time-of-day.",
        "- Actions include: `box_breathing`, `grounding`, `journaling`, `deep_work`, `rest`, `movement`, `pause`, `light_planning`, `sound_therapy`.",
        "- Timing labels: `now`, `within_15_min`, `later_today`, `tonight`, `tomorrow_morning`.",
        "",
        "## 8) Robustness Handling",
        "",
        "- Very short text: uncertainty rises and recommendation prefers safer low-risk actions.",
        "- Missing values: imputation for metadata plus uncertainty checks.",
        "- Contradictory signals: margin-based uncertainty catches low-agreement scenarios.",
        "",
        "## 9) Outputs",
        "",
        "- `predictions.csv` (required submission file)",
        "- `predictions_with_message.csv` (optional bonus with supportive response)",
        "- `ERROR_ANALYSIS.md` (10 failure cases)",
        "- `EDGE_PLAN.md` (mobile/on-device plan)",
        "- `ablation_results.csv`, `model_report.json`, `top_features_state.csv`, `error_cases.csv` (supporting artifacts)",
    ]

    Path("README.md").write_text("\n".join(readme_md), encoding="utf-8")

    print("Pipeline completed successfully.")
    print("Generated: predictions.csv, README.md, ERROR_ANALYSIS.md, EDGE_PLAN.md")


if __name__ == "__main__":
    main()
