import ollama

# 显式指定Ollama URL
try:
    response = ollama.generate(
        model="llama3:latest", 
        prompt="你好",
        options={"base_url": "http://localhost:11434"}
    )
    print(f"模型响应: {response['response']}")
except Exception as e:
    print(f"连接失败: {e}")