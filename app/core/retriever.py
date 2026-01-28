"""向量检索服务模块"""

import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from app.config import settings, STRATEGY_NAME_TO_CATE
from app.core.embedder import get_embedding_service


class StrategyRetriever:
    """策略向量检索器"""
    
    def __init__(self, index_path: Optional[str] = None):
        """
        初始化检索器
        
        Args:
            index_path: 向量索引存储路径
        """
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []
        self._is_loaded = False
        
        # 尝试加载已存在的索引
        if self.index_path.exists():
            try:
                self.load_index()
            except Exception as e:
                logger.warning(f"加载已有索引失败: {e}")
    
    @property
    def is_loaded(self) -> bool:
        """检查索引是否已加载"""
        return self._is_loaded and self.index is not None
    
    @property
    def strategy_count(self) -> int:
        """获取索引中的策略数量"""
        return len(self.metadata) if self.metadata else 0
    
    def build_index(self, strategies: List[Dict[str, Any]], save: bool = True) -> None:
        """
        构建向量索引
        
        Args:
            strategies: 策略数据列表，每个策略需包含 'embedding_text' 字段
            save: 是否保存索引到磁盘
        """
        if not strategies:
            raise ValueError("策略列表不能为空")
        
        logger.info(f"开始构建向量索引，共 {len(strategies)} 条策略")
        
        # 提取用于embedding的文本
        embedding_texts = [s['embedding_text'] for s in strategies]
        
        # 获取embedding服务
        embedding_service = get_embedding_service()
        
        # 批量生成向量
        logger.info("正在生成向量...")
        embeddings = embedding_service.embed_texts(embedding_texts)
        
        # 获取向量维度
        vector_dim = embeddings.shape[1]
        logger.info(f"向量维度: {vector_dim}")
        
        # 创建FAISS索引
        # 使用 IndexFlatIP 进行内积相似度搜索（归一化后等价于余弦相似度）
        self.index = faiss.IndexFlatIP(vector_dim)
        
        # 归一化向量
        faiss.normalize_L2(embeddings)
        
        # 添加向量到索引
        self.index.add(embeddings)
        
        # 保存元数据（不包含embedding_text以节省空间）
        self.metadata = []
        for s in strategies:
            meta = {k: v for k, v in s.items() if k != 'embedding_text'}
            self.metadata.append(meta)
        
        self._is_loaded = True
        logger.info(f"向量索引构建完成，共 {self.index.ntotal} 条向量")
        
        if save:
            self.save_index()
    
    def save_index(self) -> None:
        """保存索引到磁盘"""
        if self.index is None:
            raise ValueError("索引未初始化，无法保存")
        
        # 确保目录存在
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # 保存FAISS索引
        index_file = self.index_path / "faiss.index"
        faiss.write_index(self.index, str(index_file))
        
        # 保存元数据
        metadata_file = self.index_path / "metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        logger.info(f"索引已保存到: {self.index_path}")
    
    def load_index(self) -> None:
        """从磁盘加载索引"""
        index_file = self.index_path / "faiss.index"
        metadata_file = self.index_path / "metadata.pkl"
        
        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(f"索引文件不存在: {self.index_path}")
        
        # 加载FAISS索引
        self.index = faiss.read_index(str(index_file))
        
        # 加载元数据
        with open(metadata_file, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self._is_loaded = True
        logger.info(f"索引已加载，共 {self.index.ntotal} 条向量")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        strategy_type: Optional[str] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        搜索相似策略
        
        Args:
            query: 查询文本
            top_k: 返回数量
            strategy_type: 策略类型过滤
            
        Returns:
            相似策略列表，每个元素为 (策略信息, 相似度分数)
        """
        if not self.is_loaded:
            raise RuntimeError("索引未加载，请先调用 load_index() 或 build_index()")
        
        # 获取查询向量
        embedding_service = get_embedding_service()
        query_vector = embedding_service.embed_text(query)
        query_vector = query_vector.reshape(1, -1)
        
        # 归一化
        faiss.normalize_L2(query_vector)
        
        # 如果需要类型过滤，增加搜索数量后再过滤
        search_k = top_k * 5 if strategy_type else top_k
        
        # 搜索
        scores, indices = self.index.search(query_vector, min(search_k, len(self.metadata)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            
            strategy = self.metadata[idx]
            
            # 类型过滤
            if strategy_type:
                cate_id = STRATEGY_NAME_TO_CATE.get(strategy_type)
                if cate_id and strategy.get('cate_id') != cate_id:
                    continue
            
            results.append((strategy, float(score)))
            
            if len(results) >= top_k:
                break
        
        return results
    
    def search_by_context(
        self,
        scene_id: str,
        business: str,
        strategy_type: str,
        description: str,
        top_k: int = 5
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        根据上下文信息搜索相似策略
        
        Args:
            scene_id: 场景ID
            business: 业务类型
            strategy_type: 策略类型
            description: 需求描述
            top_k: 返回数量
            
        Returns:
            相似策略列表
        """
        # 构建查询文本
        query_parts = [
            f"场景: {scene_id}",
            f"业务: {business}",
            f"类型: {strategy_type}",
            f"需求: {description}"
        ]
        query = "\n".join(query_parts)
        
        return self.search(query, top_k, strategy_type)


# 全局检索器实例
strategy_retriever: Optional[StrategyRetriever] = None


def get_strategy_retriever() -> StrategyRetriever:
    """获取策略检索器单例"""
    global strategy_retriever
    if strategy_retriever is None:
        strategy_retriever = StrategyRetriever()
    return strategy_retriever
