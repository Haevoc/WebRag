from langchain_community.document_loaders import WebBaseLoader
import os
from dotenv import load_dotenv, find_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
import csv
import time
import json

# Configure logging
logging.basicConfig(
    filename='rag_chain.log', 
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)

load_dotenv(find_dotenv())

os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_PROJECT'] = 'websiteRAG'
os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
# GOOGLE_API_KEY is read from the environment automatically by langchain_google_genai

def read_urls_from_csv(file_path):
    urls = []
    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            urls.append(row[0])
    return urls

urls = read_urls_from_csv('./Data/urls.csv')
print("URLs loaded:", urls)
logging.info(f"URLs loaded: {urls}")

loader = WebBaseLoader(urls)
docs = loader.load()
logging.info(f"Number of documents loaded: {len(docs)}")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
logging.info(f"Number of splits created: {len(splits)}")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def embed_in_batches(splits, embeddings_model, batch_size=15, sleep_secs=10):
    """Embed documents in batches to respect free-tier rate limits (100 req/min).
    Saves progress after every batch to support resuming.
    """
    db_path = "./Vector_DB/faiss_index"
    checkpoint_path = "./Vector_DB/checkpoint.json"
    
    # Ensure directory exists
    os.makedirs("./Vector_DB", exist_ok=True)
    
    start_index = 0
    vectorstore = None
    
    # Try to load existing checkpoint and FAISS database
    if os.path.exists(checkpoint_path) and os.path.exists(db_path):
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint = json.load(f)
                start_index = checkpoint.get("last_processed", 0)
            
            # Load existing FAISS index
            # allow_dangerous_deserialization is required for local loading in langchain
            vectorstore = FAISS.load_local(db_path, embeddings_model, allow_dangerous_deserialization=True)
            print(f"Resuming from checkpoint. Last processed index: {start_index}")
            logging.info(f"Resuming from checkpoint. Last processed index: {start_index}")
        except Exception as e:
            print(f"Could not load checkpoint or DB, starting fresh: {e}")
            logging.warning(f"Could not load checkpoint or DB, starting fresh: {e}")
            start_index = 0
            vectorstore = None

    total = len(splits)
    
    if start_index >= total:
        print("All chunks already embedded!")
        return vectorstore

    for i in range(start_index, total, batch_size):
        batch = splits[i:i + batch_size]
        
        # Retry logic for rate limits/transient errors
        max_retries = 3
        for retry in range(max_retries):
            try:
                if vectorstore is None:
                    vectorstore = FAISS.from_documents(batch, embedding=embeddings_model)
                else:
                    vectorstore.add_documents(batch)
                break
            except Exception as e:
                if retry < max_retries - 1:
                    wait_time = (retry + 1) * 30
                    print(f"API call failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise e
        
        done = min(i + batch_size, total)
        print(f"Embedded {done}/{total} chunks")
        logging.info(f"Embedded {done}/{total} chunks")
        
        # Save local FAISS index
        vectorstore.save_local(db_path)
        
        # Save checkpoint
        with open(checkpoint_path, 'w') as f:
            json.dump({"last_processed": done}, f)
            
        if done < total:
            print(f"Sleeping {sleep_secs}s to stay within rate limit...")
            time.sleep(sleep_secs)
            
    return vectorstore

vectorstore = embed_in_batches(splits, embeddings)
logging.info("Vector store created and saved")

retriever = vectorstore.as_retriever()

# # Replaced HubClient with local ChatPromptTemplate matching rlm/rag-prompt format
# prompt = ChatPromptTemplate.from_template(
#     """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
# Question: {question} 
# Context: {context} 
# Answer:"""
# )

# llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# rag_chain = (
#     {"context": retriever | format_docs, "question": RunnablePassthrough()}
#     | prompt
#     | llm
#     | StrOutputParser()
# )

# # Question
# question = "Give me All Topics of Create a question answering solution by using Azure AI Language"
# print("Question:", question)
# logging.info(f"Question: {question}")

# answer = rag_chain.invoke(question)
# print("Answer:", answer)
# logging.info(f"Answer: {answer}")