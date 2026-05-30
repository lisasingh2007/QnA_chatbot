import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA


# Load environment variables
load_dotenv()


# Create LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0.7
)


# Create vector database
def create_vector_db():

    loader = CSVLoader(
        file_path="codebasics_faqs.csv",
        source_column="prompt"
    )

    data = loader.load()

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    vectordb = Chroma.from_documents(
        documents=data,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    return vectordb


# Create QA chain
def get_qa_chain(vectordb):

    retriever = vectordb.as_retriever(
        search_kwargs={"k": 3}
    )

    prompt_template = """
    Given the following context and question, generate an answer based on this context only.

    In the answer, try to provide as much information as possible from the source document context without making things up.

    If the answer is not found in the context, say "I don't know".

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    return chain


# Main
if __name__ == "__main__":

    # Create DB
    vectordb = create_vector_db()

    # Create chain
    chain = get_qa_chain(vectordb)

    # Ask question
    query = "Do you have javascript course?"

    result = chain.invoke({"query": query})

    print("\nANSWER:\n")
    print(result["result"])