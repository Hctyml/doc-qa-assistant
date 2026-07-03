"""快速验证百炼嵌入 API 连通性"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("DASHSCOPE_API_KEY", "")
base = os.getenv("DASHSCOPE_BASE_URL", "")

print(f"Base URL: {base}")
print(f"API Key:  {key[:20]}...{key[-10:]}" if len(key) > 30 else f"API Key:  {key}")

client = OpenAI(api_key=key, base_url=base)

try:
    resp = client.embeddings.create(
        model="text-embedding-v4",
        input="Hello, LangChain!",
        dimensions=1024,
    )
    vec = resp.data[0].embedding
    print("\n[OK] Connected!")
    print(f"   Model: {resp.model}")
    print(f"   Dimensions: {len(vec)}")
    print(f"   First 5 values: {vec[:5]}")
    print(f"   Usage: {resp.usage}")
except Exception as e:
    print(f"\n[FAIL] {e}")
