"""
配置文件 - 包含所有可配置的参数
请将您的阿里云 DashScope API Key 填入 .env 文件中
"""

# ============================
# 阿里云 DashScope API 配置
# ============================
# 您的阿里云 DashScope API Key（从 https://dashscope.console.aliyun.com/ 获取）
API_KEY = "sk-a8115e580e1449ae9ed138cd87e23aec"

# API 基础 URL（使用阿里云兼容模式）
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ============================
# 模型配置
# ============================
# Embedding 模型 - 文本嵌入
EMBEDDING_MODEL = "text-embedding-v4"

# LLM 模型 - 用于生成答案
LLM_MODEL = "qwen-plus"

# LLM 温度参数（0-1，越低越确定性，越高越有创造性）
LLM_TEMPERATURE = 0.3

# LLM 最大生成 Token 数
LLM_MAX_TOKENS = 2048

# ============================
# 向量数据库配置
# ============================
# Chroma 持久化目录
CHROMA_PERSIST_DIR = "chroma_db"

# 检索时返回的最相关文档块数量
TOP_K = 5

# 检索时相似度阈值（0-1，低于此分数的文档将被过滤）
SIMILARITY_THRESHOLD = 0.3

# ============================
# 父子块分割策略配置（语义感知版本）
# ============================
# 父块 token 上限，用于 LLM 生成，严格按语义边界切
# 1000 token 是硬上限，不是目标：宁小不凑、宁超不硬断
MAX_PARENT_TOKENS = 1000

# 父块字符数上限（兼容旧参数，内部用 MAX_PARENT_TOKENS）
MAX_PARENT_CHARS = 1500

# 子块 token 上限，用于向量检索，由完整句子组合
MAX_CHILD_TOKENS = 200

# 子块字符数上限（兼容旧参数）
CHUNK_SIZE = 300

# 子块重叠（已废弃，语义切分自带句子级重叠）
CHUNK_OVERLAP = 0

# Chroma 子块专用 collection 名称
CHROMA_CHILDREN_COLLECTION = "knowledge_base_children"

# LocalFileStore docstore 持久化目录
DOCSTORE_DIR = "data/docstore"

# ============================
# Query Transform 配置
# ============================
# Multi Query 生成数量
MULTI_QUERY_COUNT = 4

# ============================
# BM25 检索配置
# ============================
# 是否启用 BM25 关键词检索（设为 False 可回退到纯向量）
BM25_ENABLED = True

# BM25 索引路径
BM25_INDEX_PATH = "data/bm25_index.json"

# BM25 检索返回数量（每路）
BM25_TOP_K = 5

# ============================
# RRF 重排配置
# ============================
# RRF 超参数（经验值：60）
RRF_K = 60

# 双路召回时，向量检索每路返回数量（放大系数，用于去重后仍有足够候选）
VECTOR_SEARCH_K_MULTIPLIER = 2

# ============================
# 重排（Rerank）配置
# ============================
# 是否启用重排（DashScope qwen3-rerank）
RERANK_ENABLED = True

# 重排模型
RERANK_MODEL = "qwen3-rerank"

# 重排 API endpoint（OpenAI 兼容模式）
RERANK_API_BASE = "https://dashscope.aliyuncs.com/compatible-api/v1"

# 重排后取 top-N 个子块用于映射父块（留足冗余，因为多个子块可能映射到同一父块）
RERANK_TOP_N_CHILDREN = 30

# 父块聚合时，hit_count 的权重系数
# parent_score = max_score + PARENT_COVERAGE_WEIGHT * log(1 + hit_count)
PARENT_COVERAGE_WEIGHT = 0.05

# ============================
# 应用配置
# ============================
# 日志级别：DEBUG / INFO / WARNING / ERROR
LOG_LEVEL = "INFO"
