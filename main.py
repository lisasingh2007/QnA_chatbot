import streamlit as st
from langchain_helper import get_qa_chain, create_vector_db

st.title("FAQ Chatbot!")

btn = st.button("Create Knowledgebase")

if btn:
    create_vector_db()
    st.write("Knowledgebase created!")

question = st.text_input("Question: ")

if question:

    vectordb = create_vector_db()

    chain = get_qa_chain(vectordb)

    response = chain.invoke({"query": question})

    st.header("Answer")
    st.write(response["result"])