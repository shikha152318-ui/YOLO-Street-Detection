import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter

st.markdown("""
<style>
.stApp {background-color: #f0f9ff;}

h1 {color: darkblue;text-align: center;}
</style>
""", unsafe_allow_html=True)

st.title("YOLO Street Object Detection")

model = YOLO("yolo11n.pt")

uploaded_file = st.file_uploader(
    "Upload Street Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    results = model(image)

    annotated_image = results[0].plot()

    st.image(
        annotated_image,
        caption="Detection Result",
        use_container_width=True
    )

    st.success("Detection Completed")
    st.subheader("📊 Detection Summary")

    counts = Counter()

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        counts[class_name] += 1

    for name, count in counts.items():
        st.write(f"✅ {name}: {count}")


    st.success(f"🎯 Total Objects Detected: {sum(counts.values())}")

  


    