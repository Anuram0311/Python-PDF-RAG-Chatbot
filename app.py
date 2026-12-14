import streamlit as st
from rag_backend import ask_question

# Page configuration
st.set_page_config(page_title="PDF Chatbot", page_icon="📚")

# App title
st.title("📚 PDF Question Answering Chatbot")
st.write("Ask questions based on your uploaded PDF knowledge.")

# Get user question
question = st.chat_input("Ask something about the PDF...")

if question:
    # Display user question
    with st.chat_message("user"):
        st.write(question)

    # Generate and display answer
    with st.chat_message("assistant"):
        with st.spinner("Finding the answer..."):
            answer = ask_question(question)

        st.write(answer)