"""文本向量化服务模块"""

import numpy as np
from typing import List, Optional
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger

from app.config import settings


class EmbeddingService:
    """文本向量化服务"""
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None
    ):
        """
        初始化Embedding服务
        
        Args:
            base_url: API Base URL
            api_key: API Key
            model: Embedding模型名称
        """
        self.base_url = base_url or settings.llm_base_url
        self.api_key = api_key or settings.llm_api_key
        self.model = model or settings.embedding_model
        
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )
        
        logger.info(f"初始化Embedding服务: model={self.model}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def embed_text(self, text: str) -> np.ndarray:
        """
        将单个文本转换为向量
        
        Args:
            text: 输入文本
            
        Returns:
            向量数组
        """
        if not text or not text.strip():
            raise ValueError("输入文本不能为空")
        
        # 截断过长的文本
        text = text[:8000]
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            embedding = response.data[0].embedding
            return np.array(embedding, dtype=np.float32)
        except Exception as e:
            logger.error(f"Embedding请求失败: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def embed_texts(self, texts: List[str], batch_size: int = 10) -> np.ndarray:
        """
        批量将文本转换为向量
        
        Args:
            texts: 输入文本列表
            batch_size: 批处理大小
            
        Returns:
            向量数组 (n_texts, vector_dim)
        """
        if not texts:
            raise ValueError("输入文本列表不能为空")
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # 截断过长的文本
            batch = [t[:8000] if t else "" for t in batch]
            
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch
                )
                
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
                if (i // batch_size + 1) % 50 == 0 or i + batch_size >= len(texts):
                    logger.info(f"Embedding进度: {min(i + batch_size, len(texts))}/{len(texts)}")
                    
            except Exception as e:
                logger.error(f"批量Embedding请求失败 (batch {i}): {e}")
                raise
        
        return np.array(all_embeddings, dtype=np.float32)
    
    def get_embedding_dimension(self) -> int:
        """
        获取向量维度
        
        Returns:
            向量维度
        """
        # 通过一个简单的请求获取维度
        try:
            test_embedding = self.embed_text("test")
            return len(test_embedding)
        except Exception as e:
            logger.warning(f"获取向量维度失败，使用默认值: {e}")
            return settings.vector_dimension


# 全局Embedding服务实例
embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """获取Embedding服务单例"""
    global embedding_service
    if embedding_service is None:
        embedding_service = EmbeddingService()
    return embedding_service
