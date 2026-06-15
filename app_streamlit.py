import os
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

# Load API Key
load_dotenv()

# Page Title
st.title("📄 PDF Chatbot")

# Load PDF
loader = PyPDFLoader("ml.pdf",
                    type=["pdf"])
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# Embeddings
embedding_model = OpenAIEmbeddings()

# Vector Store
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model
)

# Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# User Question
question = st.chat_input("Ask about the PDF")

# Process Question
if question:

    with st.spinner("Searching PDF..."):

        retrieved_docs = retriever.invoke(question)

        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        prompt = f"""
Answer only from the PDF.

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)



        