# pip install gradio langchain langchain-community faiss-cpu pypdf dill

import gradio as gr
import dill
import os
import hashlib
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory

SESSION_FILE = "chat_history.pkl"
VECTORSTORE_DIR = "faiss_index"
HASH_FILE = "pdf_hashes.pkl"

os.makedirs(VECTORSTORE_DIR, exist_ok=True)

# ---------- 会话与哈希处理 ----------
def save_session(history):
    with open(SESSION_FILE, "wb") as f:
        dill.dump(history, f)

def load_session():
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "rb") as f:
            return dill.load(f)
    return []

def load_hashes():
    if os.path.exists(HASH_FILE):
        with open(HASH_FILE, "rb") as f:
            return dill.load(f)
    return set()

def save_hashes(hashes):
    with open(HASH_FILE, "wb") as f:
        dill.dump(hashes, f)

def file_hash(file_bytes):
    """计算文件 MD5"""
    return hashlib.md5(file_bytes).hexdigest()

# ---------- PDF 处理与增量向量库 ----------
def process_pdfs_incremental_dedup(uploaded_files, model_name="llama3:latest"):
    """增量更新向量库，跳过已处理 PDF"""
    existing_hashes = load_hashes()
    new_docs = []
    updated_hashes = set(existing_hashes)

    for file in uploaded_files:
        # 处理 Gradio 上传的文件对象
        file_path = file.name  # 获取文件路径
        
        # 读取文件内容计算哈希
        with open(file_path, "rb") as f:
            bytes_data = f.read()
            h = file_hash(bytes_data)
        
        if h in existing_hashes:
            continue  # 跳过重复 PDF
        updated_hashes.add(h)

        # 使用文件路径直接加载 PDF
        loader = PyPDFLoader(file_path)
        pdf_docs = loader.load()
        for d in pdf_docs:
            d.metadata["source"] = os.path.basename(file_path)
        new_docs.extend(pdf_docs)

    # 文本切分
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    new_docs = text_splitter.split_documents(new_docs)

    # Embeddings
    embeddings = OllamaEmbeddings(model=model_name)

    # 加载已有向量库
    if os.path.exists(os.path.join(VECTORSTORE_DIR, "index.faiss")):
        vectorstore = FAISS.load_local(VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True)
        if new_docs:
            vectorstore.add_documents(new_docs)
    else:
        vectorstore = FAISS.from_documents(new_docs, embeddings)

    # 保存向量库和哈希
    vectorstore.save_local(VECTORSTORE_DIR)
    save_hashes(updated_hashes)

    # LLM
    llm = ChatOllama(model=model_name, temperature=0)

    # 检索器
    retriever = vectorstore.as_retriever()
    
    # 使用新的方式构建问答链，不再直接使用内存组件
    qa = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        # 移除 memory 参数，使用自定义的历史会话管理
        return_source_documents=True
    )
    return qa

# ---------- Gradio 前端 ----------
with gr.Blocks() as demo:
    gr.Markdown("## 📚 Ollama PDF 问答机器人 (增量 + 去重 + 多模型 + 历史会话)")

    model_name_input = gr.Textbox(label="选择 Ollama 模型 (默认: llama3:latest)", value="llama3:latest")
    pdf_upload = gr.File(label="上传 PDF 文件", file_types=[".pdf"], file_count="multiple")
    chatbox = gr.Chatbot()
    user_input = gr.Textbox(label="输入你的问题", placeholder="输入问题后回车发送")

    state = gr.State()  # QA Chain
    chat_history = gr.State(load_session())

    for q, a in chat_history.value:
        chatbox.value = chatbox.value + [(q, a)]

    def setup_qa(files, model_name):
        if files:
            qa = process_pdfs_incremental_dedup(files, model_name)
            return qa, chat_history.value
        return None, chat_history.value

    # 修改 respond 函数以自定义管理对话历史
        def respond(user_message, qa_chain, history):
            if qa_chain is None:
                return history, qa_chain
            
            # 构建包含历史对话的上下文
            chat_history = []
            for h in history:
                chat_history.append((h[0], h[1].split('\n\n📖 来源：')[0]))  # 去掉来源信息
            
            # 使用带有历史对话的参数调用 QA 链
            result = qa_chain.invoke({"question": user_message, "chat_history": chat_history})
            answer = result["answer"]
    
            # 来源标注
            sources = ""
            if "source_documents" in result:
                sources = "\n\n📖 来源：\n" + "\n".join(
                    f"- {doc.metadata.get('source', '未知文件')} (第 {doc.metadata.get('page', '未知页码')} 页)"
                    for doc in result["source_documents"]
                )
            answer += sources
    
            history.append((user_message, answer))
            save_session(history)
            return history, qa_chain

    pdf_upload.change(setup_qa, [pdf_upload, model_name_input], [state, chat_history])
    # 修正缩进问题，确保 respond 函数在正确的作用域内
    def respond(user_message, qa_chain, history):
        if qa_chain is None:
            return history, qa_chain
        
        # 构建包含历史对话的上下文
        chat_history = []
        for h in history:
            chat_history.append((h[0], h[1].split('\n\n📖 来源：')[0]))  # 去掉来源信息
        
        # 使用带有历史对话的参数调用 QA 链
        result = qa_chain.invoke({"question": user_message, "chat_history": chat_history})
        answer = result["answer"]

        # 来源标注
        sources = ""
        if "source_documents" in result:
            sources = "\n\n📖 来源：\n" + "\n".join(
                f"- {doc.metadata.get('source', '未知文件')} (第 {doc.metadata.get('page', '未知页码')} 页)"
                for doc in result["source_documents"]
            )
        answer += sources

        history.append((user_message, answer))
        save_session(history)
        return history, qa_chain

    user_input.submit(respond, [user_input, state, chat_history], [chatbox, state])


demo.launch()
