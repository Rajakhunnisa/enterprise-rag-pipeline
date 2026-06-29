"""utils/config.py"""
import os
from dotenv import load_dotenv

class Config:
    def __init__(self):
        load_dotenv()
        self.openai_api_key   = os.getenv("OPENAI_API_KEY", "")
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY", "")
        self.pinecone_env     = os.getenv("PINECONE_ENV", "us-east-1-aws")
        self.pinecone_index   = os.getenv("PINECONE_INDEX", "rag-index")
        self.gpt_model        = os.getenv("GPT_MODEL", "gpt-4o")
        self.embed_model      = os.getenv("EMBED_MODEL", "text-embedding-3-small")
        self.retrieval_top_k  = int(os.getenv("RETRIEVAL_TOP_K", "10"))
        self.rerank_top_n     = int(os.getenv("RERANK_TOP_N", "5"))
        self.max_tokens       = int(os.getenv("MAX_TOKENS", "1000"))

def get_config():
    return Config()
