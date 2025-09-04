# Ollama PDF 问答机器人

功能：
- 上传多个 PDF 文件，像 ChatGPT 一样聊天问答
- 支持 Ollama 本地大模型 (llama3:latest/qwen2/mistral 等)
- 历史会话保存
- 多模型切换
- 增量更新向量库，避免重复计算
- PDF 去重
- 来源标注（文件名 + 页码）

## 使用方法

1. 安装依赖：
```bash
pip install -r requirements.txt

2. 确保 Ollama 本地安装并有模型：
ollama pull llama3:latest
ollama run llama3:latest

3. 运行项目：
python pdf_qa_gradio_ollama_dedup.py

4.打开浏览器，上传 PDF 并提问。
