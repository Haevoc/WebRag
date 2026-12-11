# pyrefly: ignore [missing-import]
from flask import Flask, request, jsonify, render_template
import os
from dotenv import load_dotenv, find_dotenv
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

app = Flask(__name__)

load_dotenv(find_dotenv())
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_PROJECT'] = 'websiteRAG'
os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")

# 1. Initialize Embeddings and Load FAISS Vector Store
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "Vector_DB", "faiss_index")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 2. Define LLM globally
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

# 3. Create Simple QA Prompt (No Chat History)
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, just say that "
    "you don't know.\n\n"
    "{context}"
)
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

# 4. Build Stateless RAG Chain (Direct Vector Store Retriever)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

def respond(message: str):
    result = rag_chain.invoke({"input": message})
    answer = result.get("answer", "")
    print("Response:", answer)
    return answer

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json or {}
    user_message = data.get('message', '')
    
    if not user_message.strip():
        return jsonify({'error': 'Empty message received'}), 400
        
    response = respond(user_message)
    return jsonify({'response': response})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))