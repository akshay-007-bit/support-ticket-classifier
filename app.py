import streamlit as st
import joblib

model = joblib.load("model.pkl")

st.title("Support Ticket Classifier")
st.write("Type a customer message and see what it is about.")

message = st.text_input("Customer message")

if st.button("Classify"):
    topic = model.predict([message])[0]
    st.subheader("Topic")
    st.write(topic)