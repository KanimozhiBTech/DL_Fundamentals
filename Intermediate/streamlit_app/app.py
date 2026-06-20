import streamlit as st
from model_helper import predict

st.title("Vehicle damage detector")

uploaded_file=st.file_uploader("Upload the file",type=['png','jpg'])

if uploaded_file:
    image_path="temp_img.jpg"
    with open(image_path,"wb") as f:
        f.write(uploaded_file.getbuffer())
        st.image(uploaded_file,caption="Uploaded file",use_container_width=True)
    predicted_label =predict(image_path)
    st.info(f"Predicted Class : {predicted_label}")