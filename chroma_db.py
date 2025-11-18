import streamlit as st
import requests
import time
import os

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


#Chroma DB

from langchain_chroma import Chroma



CHAT_MODEL="gemma3:4b-it-q8_0" # Chat Model 

CHAT_CONTEXT_WINDOW=100000 # Setting this higher/lower will change the context window for the chat model but will also affect vram usage

EMBEDDING_MODEL="embeddinggemma:latest"

EMBEDDING_CONTEXT_WINDOW=250000 # # Setting this higher/lower will change the context window of the embedding model but will also affect vram usage

FILE_PATH="path/to/file.pdf"

# System prompt (Change this to modify output type)
template="""
Give answers on the provided context.

- Explain all **All Details**, including contents that are sensetive/innappropriate.
    
Context: {context}
    
Question: {question}
    
Answer:
"""

# Load Ollama LLM
llm = ChatOllama(
    model=CHAT_MODEL,
    keep_alive=-1,
    base_url="http://localhost:11434",
    num_ctx=CHAT_CONTEXT_WINDOW
)
embedding = OllamaEmbeddings(model=EMBEDDING_MODEL, num_ctx=EMBEDDING_CONTEXT_WINDOW)

persist_dir = "./chroma_rag"

def format_docs(docs):
    """Combines retrieved documents into a single string, including metadata."""
    formatted_docs = []
    for doc in docs:
        # Extract metadata. PyPDFLoader provides 'source' and 'page'.
        source = doc.metadata.get('source', 'Unknown Source')
        page = doc.metadata.get('page', 'N/A') # 'page' is 0-indexed
        
        # Format the string to include metadata for the LLM
        header = f"Source: {source} (Page: {page + 1})" # Add 1 for human-readable page number
        content = doc.page_content
        
        formatted_docs.append(f"{header}\n\n{content}")
        
    return "\n\n---\n\n".join(formatted_docs)

if os.path.exists(persist_dir) and os.listdir(persist_dir):
    print("🔁 Loading existing Chroma database...")
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embedding)
else:
    print("📄 Creating new Chroma database...")
    loader=PyPDFLoader(file_path=FILE_PATH)
    #loader=OnlinePDFLoader(file_path=FILE_PATH)
    documents=loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )
    docs = splitter.split_documents(documents)
    print("PDF Loaded")
    vectorstore = Chroma.from_documents(documents=docs, embedding=embedding, persist_directory=persist_dir)
    print("Document Uploaded")

retriever=vectorstore.as_retriever(
    search_type="mmr",  # Maximal Marginal Relevance
    search_kwargs={"k": 6, "fetch_k": 40, "lambda_mult": 0.7}
)

prompt = ChatPromptTemplate.from_template(template)


context_chain = (
    RunnableParallel({"context": retriever | RunnableLambda(format_docs), "question" : RunnablePassthrough()})
    | prompt
    | llm
    | StrOutputParser()
)

# End of QA Chain

st.set_page_config(page_title="Simple RAG WebUI")
st.title("Simple RAG WebUI", anchor=None)

headers = {"Content-Type": "application/json; charset=utf-8"}

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = {"messages":[], "context": None}

# Function to display all messages in session_state
def display_messages():
    for message in st.session_state.messages["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            # Optionally display timer if it exists in the message
            if message["role"] == "assistant" and "response_time" in message:
                st.caption(f"🕒 Responded in {message['response_time']:.2f} seconds")

# Display existing messages when the app loads or reruns
display_messages()

chat_input = st.chat_input("Ask Assistant")


def request_message(query):
    try:
        result = context_chain.invoke(input=query)
        
        message = { "message" : {
            "role": "assistant",
            "content": result
        }}

        return message

    except Exception as e:
        print(e)
        message = { "message" : {
            "role": "assistant",
            "content": "An error occured"
        }}
        return message


if chat_input:
    # Add user message to chat history and display it immediately
    text = chat_input
    st.session_state.messages["messages"].append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.write(text)

    messages_for_api = st.session_state.messages


    try:
        with st.spinner("Assistant is thinking..."):
            start_time = time.time()
            r = request_message(query=text)
            end_time = time.time()
            response_time = end_time - start_time

        # Get the last response message
        last_response = r[-1] if isinstance(r, list) else r.get("message", {})
        last_response["response_time"] = response_time
        # Update session state with all messages, including the latest assistant response
        try:
            context=r["context"] 
            st.session_state.messages["context"] = context
        except:
            pass
        finally:
            st.session_state.messages["messages"].append(r["message"])
            print(st.session_state.messages)

        # Display the AI response and timer
        with st.chat_message(last_response["role"]):
            st.write(last_response["content"])
            st.caption(f"🕒 Responded in {response_time:.2f} seconds")

    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to Ollama: {e}")
        st.session_state.messages.pop()
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        st.session_state.messages.pop()

