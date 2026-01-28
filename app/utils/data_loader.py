"""数据加载工具模块"""

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

from app.config import settings, STRATEGY_TYPE_MAP


class StrategyDataLoader:
    """策略数据加载器"""
    
    def __init__(
        self,
        strategy_csv_path: Optional[str] = None,
        strategy_link_csv_path: Optional[str] = None
    ):
        """
        初始化数据加载器
        
        Args:
            strategy_csv_path: 策略CSV文件路径
            strategy_link_csv_path: 策略链接CSV文件路径
        """
        self.strategy_csv_path = strategy_csv_path or settings.strategy_csv_path
        self.strategy_link_csv_path = strategy_link_csv_path or settings.strategy_link_csv_path
        self._strategies_df: Optional[pd.DataFrame] = None
        self._strategy_links_df: Optional[pd.DataFrame] = None
    
    def load_strategies(self) -> pd.DataFrame:
        """
        加载策略数据
        
        Returns:
            策略DataFrame
        """
        if self._strategies_df is not None:
            return self._strategies_df
        
        logger.info(f"加载策略数据: {self.strategy_csv_path}")
        
        try:
            self._strategies_df = pd.read_csv(
                self.strategy_csv_path,
                encoding='utf-8',
                on_bad_lines='skip'
            )
            logger.info(f"成功加载 {len(self._strategies_df)} 条策略数据")
            return self._strategies_df
        except Exception as e:
            logger.error(f"加载策略数据失败: {e}")
            raise
    
    def load_strategy_links(self) -> pd.DataFrame:
        """
        加载策略链接数据
        
        Returns:
            策略链接DataFrame
        """
        if self._strategy_links_df is not None:
            return self._strategy_links_df
        
        logger.info(f"加载策略链接数据: {self.strategy_link_csv_path}")
        
        try:
            self._strategy_links_df = pd.read_csv(
                self.strategy_link_csv_path,
                encoding='utf-8',
                on_bad_lines='skip'
            )
            logger.info(f"成功加载 {len(self._strategy_links_df)} 条策略链接数据")
            return self._strategy_links_df
        except Exception as e:
            logger.error(f"加载策略链接数据失败: {e}")
            raise
    
    def get_strategies_for_embedding(self) -> List[Dict[str, Any]]:
        """
        获取用于向量化的策略数据
        
        Returns:
            策略数据列表，包含用于embedding的文本和元数据
        """
        df = self.load_strategies()
        strategies = []
        
        for _, row in df.iterrows():
            try:
                strategy_id = row.get('id')
                cate_id = row.get('cate_id')
                content = row.get('content', '')
                
                # 跳过空内容
                if pd.isna(content) or not str(content).strip():
                    continue
                
                # 获取策略类型信息
                type_info = STRATEGY_TYPE_MAP.get(int(cate_id) if pd.notna(cate_id) else -1, {})
                
                # 构建用于embedding的文本
                embedding_text = self._build_embedding_text(row)
                
                strategies.append({
                    'id': int(strategy_id) if pd.notna(strategy_id) else 0,
                    'name': str(row.get('name', '')),
                    'label': str(row.get('label', '')),
                    'scene_id': str(row.get('scene_id', '')),
                    'business': str(row.get('business', '')),
                    'cate_id': int(cate_id) if pd.notna(cate_id) else 0,
                    'strategy_type': type_info.get('name', 'unknown'),
                    'content': str(content),
                    'embedding_text': embedding_text,
                    'language': str(row.get('language', '0')),
                })
            except Exception as e:
                logger.warning(f"处理策略数据异常: {e}, row_id={row.get('id')}")
                continue
        
        logger.info(f"准备了 {len(strategies)} 条策略用于向量化")
        return strategies
    
    def _build_embedding_text(self, row: pd.Series) -> str:
        """
        构建用于embedding的文本
        
        Args:
            row: 数据行
            
        Returns:
            embedding文本
        """
        parts = []
        
        # 策略名称和标签
        name = row.get('name', '')
        label = row.get('label', '')
        if pd.notna(name):
            parts.append(f"策略名称: {name}")
        if pd.notna(label):
            parts.append(f"策略描述: {label}")
        
        # 业务场景
        scene_id = row.get('scene_id', '')
        business = row.get('business', '')
        if pd.notna(scene_id):
            parts.append(f"场景: {scene_id}")
        if pd.notna(business):
            parts.append(f"业务: {business}")
        
        # 策略类型
        cate_id = row.get('cate_id')
        if pd.notna(cate_id):
            type_info = STRATEGY_TYPE_MAP.get(int(cate_id), {})
            if type_info:
                parts.append(f"类型: {type_info.get('label', '')}")
        
        # 策略内容
        content = row.get('content', '')
        if pd.notna(content):
            # 截取内容的前500个字符用于embedding
            content_str = str(content)[:500]
            parts.append(f"内容: {content_str}")
        
        return "\n".join(parts)
    
    def get_strategy_by_id(self, strategy_id: int) -> Optional[Dict[str, Any]]:
        """
        根据ID获取策略
        
        Args:
            strategy_id: 策略ID
            
        Returns:
            策略信息
        """
        df = self.load_strategies()
        result = df[df['id'] == strategy_id]
        
        if result.empty:
            return None
        
        row = result.iloc[0]
        return {
            'id': int(row['id']),
            'name': str(row.get('name', '')),
            'label': str(row.get('label', '')),
            'scene_id': str(row.get('scene_id', '')),
            'business': str(row.get('business', '')),
            'cate_id': int(row.get('cate_id', 0)),
            'content': str(row.get('content', '')),
        }
    
    def get_strategies_by_type(self, strategy_type: str) -> List[Dict[str, Any]]:
        """
        根据策略类型获取策略列表
        
        Args:
            strategy_type: 策略类型名称
            
        Returns:
            策略列表
        """
        from app.config import STRATEGY_NAME_TO_CATE
        
        cate_id = STRATEGY_NAME_TO_CATE.get(strategy_type)
        if cate_id is None:
            return []
        
        df = self.load_strategies()
        result = df[df['cate_id'] == cate_id]
        
        strategies = []
        for _, row in result.iterrows():
            strategies.append({
                'id': int(row['id']),
                'name': str(row.get('name', '')),
                'label': str(row.get('label', '')),
                'content': str(row.get('content', '')),
            })
        
        return strategies


# 全局数据加载器实例
data_loader = StrategyDataLoader()
