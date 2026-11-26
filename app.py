import pandas as pd
import streamlit as st
from PIL import Image

from chestxray.gradcam import grad_cam, overlay
from chestxray.labels import NO_FINDING_ID, class_name
from chestxray.model import (
    METRICS_PATH,
    load_json,
    load_model,
    predict_probs,
    preprocess,
)

st.set_page_config(page_title="Chest X-ray classifier", page_icon="🩻", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model("cpu")


@st.cache_data
def get_metrics():
    return load_json(METRICS_PATH)


def render_prediction(model, config, metrics):
    upload = st.file_uploader("Upload a frontal chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
    if upload is None:
        st.info(
            "Pick a chest X-ray to see the predicted probability for each finding. "
            "The model was trained on 224x224 frontal views, so PA or AP images work best."
        )
        return

    try:
        image = Image.open(upload)
        image.load()
    except Exception:
        st.error("That file could not be read as an image.")
        return

    classes = config["classes"]
    x = preprocess(image, config["IMG_SIZE"])
    probs = predict_probs(model, x)

    table = pd.DataFrame(
        {
            "id": classes,
            "Finding": [class_name(c) for c in classes],
            "Probability": probs * 100,
            "Threshold": [metrics["classes"][c]["threshold"] * 100 for c in classes],
        }
    )
    table["Above threshold"] = table["Probability"] >= table["Threshold"]
    no_finding = table[table["id"] == NO_FINDING_ID].iloc[0]
    findings = (
        table[table["id"] != NO_FINDING_ID].sort_values("Probability", ascending=False).reset_index(drop=True)
    )

    left, right = st.columns([1, 1.4])
    with left:
        st.image(image, caption="Uploaded image")
    with right:
        m1, m2 = st.columns(2)
        m1.metric("No Finding", f"{no_finding['Probability']:.1f}%")
        m2.metric("Findings above threshold", int(findings["Above threshold"].sum()))
        st.dataframe(
            findings[["Finding", "Probability", "Threshold", "Above threshold"]],
            hide_index=True,
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    "Probability", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.1f%%"),
                "Above threshold": st.column_config.CheckboxColumn("Above threshold"),
            },
        )
        st.caption(
            "Each threshold was picked on the validation set (Youden's J). It favors recall, "
            "so several findings will often sit above it. Treat the flags as a weak signal."
        )

    st.subheader("Where the model looks")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True)
    if show_cam:
        choice = st.selectbox("Finding", findings["Finding"].tolist(), index=0)
        class_id = findings.loc[findings["Finding"] == choice, "id"].iloc[0]
        with st.spinner("Computing heatmap..."):
            cam = grad_cam(model, x, classes.index(class_id))
        c1, c2 = st.columns(2)
        c1.image(image.convert("RGB").resize(cam.shape[::-1]), caption="Input (224x224)")
        c2.image(overlay(image, cam), caption=f"Grad-CAM: {choice}")
        st.caption("Warmer areas pushed the score for the selected finding up. It shows model attention, not a diagnosis.")


def render_performance(metrics):
    s = metrics["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro AUC", f"{s['macro_auc']:.3f}")
    c2.metric("Macro AP", f"{s['macro_ap']:.3f}")
    c3.metric("Test images", f"{s['test_size']:,}")
    c4.metric("Epochs", s["epochs"])

    rows = []
    for class_id, m in metrics["classes"].items():
        rows.append(
            {
                "Finding": class_name(class_id),
                "Test positives": m["count"],
                "AUC": m["auc"],
                "AP": m["ap"],
                "Recall": m["recall"],
                "Specificity": m["specificity"],
                "Precision": m["precision"],
                "F1": m["f1"],
            }
        )
    df = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    st.dataframe(
        df,
        hide_index=True,
        column_config={
            col: st.column_config.NumberColumn(col, format="%.3f")
            for col in ["AUC", "AP", "Recall", "Specificity", "Precision", "F1"]
        },
    )
    st.caption(
        "Test split of 4,500 images, thresholds chosen on the validation split. "
        "Rare findings have very few positives (Hernia has 9), so their numbers move a lot between runs."
    )


def render_about():
    st.markdown(
        """
**Data.** A random 30,000-image sample of NIH ChestX-ray14 (112,120 frontal chest X-rays,
14 thoracic findings plus "No Finding"), loaded from the Hugging Face copy `chehablab/NIHChestXR`.
Split 70/15/15 into train, validation and test.

**Model.** ImageNet-pretrained ResNet18 with a small head (512 → 256 → 128 → 15) and one sigmoid per
output, trained with `BCEWithLogitsLoss` and Adam (lr 3e-3, batch size 64, 15 epochs).
The checkpoint with the best validation AUC was kept.

**Limits worth knowing.**
- The split is random by image, not by patient, and the dataset has several images per patient.
  Real performance on new patients is probably lower than the table shows.
- Labels were mined from radiology reports with NLP, so they carry some noise.
- Macro AUC is about 0.73. That is a learning project, not a clinical tool.
- Images are resized to 224x224, which hides small findings.

**Not medical advice.** Nothing here should be used to diagnose, treat or rule out any condition.
"""
    )


st.title("🩻 Chest X-ray classifier")
st.caption("Multi-label ResNet18 trained on a 30k sample of NIH ChestX-ray14. 14 findings plus No Finding.")
st.warning("Research demo only. This is not a medical device and must not be used for diagnosis.")

model, config = get_model()
metrics = get_metrics()

tab_predict, tab_perf, tab_about = st.tabs(["Prediction", "Model performance", "About"])
with tab_predict:
    render_prediction(model, config, metrics)
with tab_perf:
    render_performance(metrics)
with tab_about:
    render_about()
