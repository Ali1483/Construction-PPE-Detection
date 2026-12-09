import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw
from collections import Counter
import io
import pandas as pd

st.set_page_config(
    page_title="AI Safety Inspector",
    page_icon="🦺",
    layout="wide"
)

@st.cache_resource
def load_models():
    return YOLO("best.pt"), YOLO("yolo11n.pt")

ppe_model, general_model = load_models()

st.title("AI Construction Safety & Object Detection")
st.caption("Powered by YOLO11n | Deep Learning Lab Project")

st.sidebar.header("Detection settings")

mode = st.sidebar.radio(
    "Detection mode",
    ["Automatic", "Construction PPE", "General Objects"]
)

confidence = st.sidebar.slider(
    "Confidence threshold",
    0.25, 0.90, 0.50, 0.05
)

uploaded = st.file_uploader(
    "Upload any image",
    type=["jpg", "jpeg", "png", "webp"]
)

violations = {
    "no_helmet": "Missing safety helmet",
    "no_goggle": "Missing protective goggles",
    "no_gloves": "Missing protective gloves",
    "no_boots": "Missing safety boots",
    "no_vest": "Missing safety vest"
}

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            ppe = ppe_model.predict(
                image, conf=confidence,
                device="cpu", verbose=False
            )[0]

            general = general_model.predict(
                image, conf=confidence,
                device="cpu", verbose=False
            )[0]

            ppe_names = [
                ppe.names[int(c)]
                for c in ppe.boxes.cls.tolist()
            ]

            general_names = [
                general.names[int(c)]
                for c in general.boxes.cls.tolist()
            ]

            evidence = set(ppe_names) & {
                "helmet", "vest", "goggles",
                "gloves", "boots"
            }

            person_found = "Person" in ppe_names

            if (
                person_found and
                {"helmet", "vest"}.issubset(evidence)
            ) or "forklift" in ppe_names:

                scene = "Likely construction or industrial workplace"
                construction = True

            elif not person_found and not evidence:
                scene = "Likely non-construction image"
                construction = False

            else:
                scene = "Construction context uncertain"
                construction = False

            use_ppe = (
                mode == "Construction PPE" or
                (mode == "Automatic" and construction)
            )

            result = ppe if use_ppe else general

            st.subheader("Scene Assessment")
            st.info(scene)

            st.caption(
                "Experimental assessment based on "
                "detected objects, not a trained scene classifier."
            )

            st.write(
                "Active model:",
                "Fine-tuned PPE YOLO11n"
                if use_ppe else "General YOLO11n"
            )

            output = image.copy()
            draw = ImageDraw.Draw(output)

            rows = []
            alerts = []

            for box in result.boxes:

                cls = int(box.cls.item())
                name = result.names[cls]
                score = float(box.conf.item())

                x1, y1, x2, y2 = [
                    int(v) for v in box.xyxy[0].tolist()
                ]

                is_violation = (
                    use_ppe and name in violations
                )

                color = "red" if is_violation else "lime"

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline=color,
                    width=max(3, image.width // 350)
                )

                label = f"{name} {score:.1%}"

                draw.text(
                    (x1, max(0, y1 - 15)),
                    label,
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black"
                )

                rows.append({
                    "Object": name,
                    "Confidence": f"{score:.2%}"
                })

                if is_violation:
                    alerts.append(violations[name])

            a, b, c = st.columns(3)

            a.metric("Detected objects", len(rows))
            b.metric(
                "Object categories",
                len(set(r["Object"] for r in rows))
            )
            c.metric(
                "Potential PPE violations",
                len(alerts) if use_ppe else "N/A"
            )

            left, right = st.columns(2)

            with left:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)

            with right:
                st.subheader("Detection Results")
                st.image(output, use_container_width=True)

            st.subheader("Safety Assessment")

            if not use_ppe:
                st.info(
                    "PPE safety assessment is not applicable "
                    "in the current detection mode."
                )

            elif alerts:
                for alert, count in Counter(alerts).items():
                    st.error(f"⚠ {alert}: {count} detection(s)")

            else:
                st.info(
                    "No PPE violations detected. "
                    "This does not confirm workplace safety."
                )

            st.subheader("Detected Objects")

            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True
                )
            else:
                st.warning(
                    "No supported objects detected "
                    "at the selected confidence threshold."
                )

            buffer = io.BytesIO()
            output.save(buffer, format="PNG")

            st.download_button(
                "Download Detection Result",
                data=buffer.getvalue(),
                file_name="detection_result.png",
                mime="image/png"
            )

st.divider()
st.caption(
    "Educational AI project. Predictions may contain errors. "
    "Not a substitute for professional safety inspections."
)
