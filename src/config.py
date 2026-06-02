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
# 应用配置
# ============================
# 日志级别：DEBUG / INFO / WARNING / ERROR
LOG_LEVEL = "INFO"
