import streamlit as st
from PIL import Image, ImageFilter, ImageChops
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


# =========================================================
# PAGE SETUP
# =========================================================

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide"
)


# =========================================================
# HEADER
# =========================================================

st.title("🛡️ DeepGuard AI")
st.subheader("AI-Powered Image Authenticity Detection")

st.write(
    "Detect whether an image is likely **human-created or AI-generated** "
    "using deep-learning classification and visual anomaly analysis."
)

st.divider()


# =========================================================
# FEATURES
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("🧠 AI Detection")
        st.write(
            "Analyzes visual patterns using a pretrained "
            "deep-learning image classification model."
        )

with col2:
    with st.container(border=True):
        st.subheader("🔬 Visual Analysis")
        st.write(
            "Compares the original image with a simplified "
            "reconstruction to highlight visual differences."
        )

with col3:
    with st.container(border=True):
        st.subheader("🛡️ Authenticity")
        st.write(
            "Generates confidence probabilities and an "
            "easy-to-understand authenticity score."
        )


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    model_name = "umm-maybe/AI-image-detector"

    processor = AutoImageProcessor.from_pretrained(
        model_name
    )

    model = AutoModelForImageClassification.from_pretrained(
        model_name
    )

    model.eval()

    return processor, model


with st.spinner("Loading DeepGuard AI model..."):
    processor, model = load_model()


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.divider()

st.header("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)


# =========================================================
# IMAGE PREVIEW
# =========================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.success("Image uploaded successfully.")

    preview_col, info_col = st.columns(
        [1.2, 1],
        gap="large"
    )

    with preview_col:

        st.subheader("🖼️ Image Preview")

        st.image(
            image,
            use_container_width=True
        )

    with info_col:

        st.subheader("🔍 Ready for Analysis")

        with st.container(border=True):

            st.write(
                "DeepGuard will perform:"
            )

            st.write("✓ AI vs Human classification")
            st.write("✓ Confidence analysis")
            st.write("✓ Authenticity scoring")
            st.write("✓ Reconstruction analysis")
            st.write("✓ Visual difference mapping")

            st.write("")

            analyze_button = st.button(
                "🔍 Analyze Image",
                type="primary",
                use_container_width=True
            )


    # =====================================================
    # RUN ANALYSIS
    # =====================================================

    if analyze_button:

        with st.spinner(
            "DeepGuard is analyzing the image..."
        ):

            # ---------------------------------------------
            # CLASSIFICATION
            # ---------------------------------------------

            inputs = processor(
                images=image,
                return_tensors="pt"
            )

            with torch.no_grad():
                outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

            predicted_index = torch.argmax(
                probabilities
            ).item()

            predicted_label = model.config.id2label[
                predicted_index
            ]

            confidence = (
                probabilities[predicted_index].item()
                * 100
            )


            # ---------------------------------------------
            # CHECK LABEL
            # ---------------------------------------------

            label_lower = predicted_label.lower()

            is_artificial = (
                "artificial" in label_lower
                or "fake" in label_lower
                or label_lower == "ai"
            )

            if is_artificial:
                authenticity_score = 100 - confidence
            else:
                authenticity_score = confidence


            # ---------------------------------------------
            # RECONSTRUCTION
            # ---------------------------------------------

            reconstructed = image.filter(
                ImageFilter.GaussianBlur(radius=2)
            )

            difference = ImageChops.difference(
                image,
                reconstructed
            )


            # Enhance difference map
            difference_map = difference.point(
                lambda value: min(
                    255,
                    value * 5
                )
            )


            # ---------------------------------------------
            # DIFFERENCE SCORE
            # ---------------------------------------------

            gray_difference = difference.convert("L")

            pixels = list(
                gray_difference.getdata()
            )

            reconstruction_error = (
                sum(pixels)
                /
                (len(pixels) * 255)
            )

            difference_score = (
                reconstruction_error * 100
            )


        # =================================================
        # REPORT
        # =================================================

        st.divider()

        st.header("🛡️ DeepGuard Analysis Report")


        # =================================================
        # FINAL PREDICTION
        # =================================================

        if is_artificial:

            st.error(
                "### ⚠️ AI-Generated Image Detected\n"
                "The model detected visual characteristics "
                "associated with artificially generated imagery."
            )

        else:

            st.success(
                "### ✅ Likely Authentic Image\n"
                "The model found stronger characteristics "
                "associated with human-created imagery."
            )


        # =================================================
        # METRICS
        # =================================================

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "🎯 Confidence",
                f"{confidence:.1f}%"
            )

        with metric2:

            st.metric(
                "🛡️ Authenticity Score",
                f"{authenticity_score:.1f}/100"
            )

        with metric3:

            st.metric(
                "🔬 Visual Difference",
                f"{difference_score:.2f}%"
            )


        # =================================================
        # CLASSIFICATION PROBABILITY
        # =================================================

        st.subheader("📊 Classification Probability")

        for index, probability in enumerate(
            probabilities
        ):

            class_name = model.config.id2label[index]

            probability_value = float(
                probability.item()
            )

            st.write(
                f"**{class_name.capitalize()} — "
                f"{probability_value * 100:.1f}%**"
            )

            st.progress(
                probability_value
            )


        # =================================================
        # VISUAL ANALYSIS
        # =================================================

        st.divider()

        st.header("🔬 Visual Anomaly Analysis")

        st.write(
            "DeepGuard creates a simplified reconstruction and "
            "compares it with the original image. The difference "
            "map highlights areas containing stronger visual changes."
        )


        original_col, reconstruction_col, map_col = (
            st.columns(3)
        )


        # ORIGINAL IMAGE

        with original_col:

            with st.container(border=True):

                st.subheader("Original")

                st.image(
                    image,
                    use_container_width=True
                )


        # RECONSTRUCTION

        with reconstruction_col:

            with st.container(border=True):

                st.subheader("Reconstructed")

                st.image(
                    reconstructed,
                    use_container_width=True
                )


        # DIFFERENCE MAP

        with map_col:

            with st.container(border=True):

                st.subheader("Difference Map")

                st.image(
                    difference_map,
                    use_container_width=True
                )


        # =================================================
        # RECONSTRUCTION SCORE
        # =================================================

        st.subheader("🔎 Reconstruction Difference")

        st.metric(
            "Difference Score",
            f"{difference_score:.2f}%"
        )


        if reconstruction_error < 0.04:

            st.info(
                "Low visual reconstruction difference detected."
            )

        elif reconstruction_error < 0.08:

            st.warning(
                "Moderate visual reconstruction difference detected."
            )

        else:

            st.warning(
                "High visual reconstruction difference detected."
            )


        # =================================================
        # FINAL ASSESSMENT
        # =================================================

        st.divider()

        st.header("📋 Final Assessment")


        with st.container(border=True):

            if is_artificial:

                st.subheader(
                    "⚠️ Result: AI-Generated / Artificial"
                )

            else:

                st.subheader(
                    "✅ Result: Likely Authentic"
                )


            result1, result2 = st.columns(2)

            with result1:

                st.write(
                    f"**Model Label:** "
                    f"{predicted_label}"
                )

                st.write(
                    f"**Confidence:** "
                    f"{confidence:.1f}%"
                )

            with result2:

                st.write(
                    f"**Authenticity:** "
                    f"{authenticity_score:.1f}/100"
                )

                st.write(
                    f"**Visual Difference:** "
                    f"{difference_score:.2f}%"
                )


        st.caption(
            "DeepGuard AI provides a probabilistic AI-assisted "
            "assessment and should not be considered definitive "
            "for forensic or legal verification."
        )


# =========================================================
# HOW IT WORKS
# =========================================================

st.divider()

st.header("⚙️ How DeepGuard Works")

step1, step2, step3, step4 = st.columns(4)


with step1:

    with st.container(border=True):

        st.subheader("1️⃣ Upload")

        st.write(
            "Upload an image for authenticity analysis."
        )


with step2:

    with st.container(border=True):

        st.subheader("2️⃣ Preprocess")

        st.write(
            "The image is transformed into model inputs."
        )


with step3:

    with st.container(border=True):

        st.subheader("3️⃣ Detect")

        st.write(
            "The AI model predicts Human vs Artificial."
        )


with step4:

    with st.container(border=True):

        st.subheader("4️⃣ Analyze")

        st.write(
            "DeepGuard generates scores and visual analysis."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🛡️ DeepGuard AI | Generative AI Image Authenticity System"
)