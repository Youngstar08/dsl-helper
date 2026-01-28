"""配置管理模块"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """应用配置"""
    
    # 应用基础配置
    app_name: str = "DAG Strategy Helper"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False, description="调试模式")
    
    # LLM配置
    llm_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        description="LLM API Base URL"
    )
    llm_api_key: str = Field(
        default="sk-fa7d2e0c96ba46bab6ad3044badb2dfb",
        description="LLM API Key"
    )
    llm_model: str = Field(
        default="qwen3-max-2026-01-23",
        description="LLM模型名称"
    )
    embedding_model: str = Field(
        default="text-embedding-v3",
        description="Embedding模型名称"
    )
    
    # 数据库配置
    db_host: str = Field(
        default="mysql_node_recommend_api_10992.momo.com",
        description="数据库主机"
    )
    db_port: int = Field(default=10992, description="数据库端口")
    db_name: str = Field(default="recommend_api", description="数据库名称")
    db_user: str = Field(default="recommend_api_u", description="数据库用户名")
    db_password: str = Field(default="Fhzwun_xxldibNS", description="数据库密码")
    
    # 向量索引配置
    faiss_index_path: str = Field(
        default="data/faiss_index",
        description="FAISS索引存储路径"
    )
    vector_dimension: int = Field(default=1024, description="向量维度")
    
    # 检索配置
    retrieval_top_k: int = Field(default=5, description="检索返回数量")
    
    # 数据文件路径
    strategy_csv_path: str = Field(
        default="dag_strategy.csv",
        description="策略数据CSV文件路径"
    )
    strategy_link_csv_path: str = Field(
        default="dag_strategy_link.csv",
        description="策略链接数据CSV文件路径"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# 全局配置实例
settings = Settings()


# 策略类型映射
STRATEGY_TYPE_MAP = {
    8: {"name": "recall", "label": "召回策略", "fake_id_prefix": "RecallOp"},
    14: {"name": "filter", "label": "过滤策略", "fake_id_prefix": "CollectionFilterOp"},
    16: {"name": "limit", "label": "截断策略", "fake_id_prefix": "CollectionLimitOp"},
    17: {"name": "sort", "label": "排序策略", "fake_id_prefix": "CollectionSortOp"},
    19: {"name": "merge", "label": "合并策略", "fake_id_prefix": "CollectionMergeOp"},
    24: {"name": "rank", "label": "排序模型", "fake_id_prefix": "RankOp"},
    25: {"name": "mergeScore", "label": "融合分策略", "fake_id_prefix": "MergeScoreOp"},
    27: {"name": "boost", "label": "权重调整", "fake_id_prefix": "BoostOp"},
}

# 策略名称到cate_id的反向映射
STRATEGY_NAME_TO_CATE = {v["name"]: k for k, v in STRATEGY_TYPE_MAP.items()}
