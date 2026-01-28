#!/usr/bin/env python
"""构建向量索引脚本"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from app.config import settings
from app.utils.data_loader import StrategyDataLoader
from app.core.retriever import StrategyRetriever


def main():
    """主函数"""
    logger.info("开始构建向量索引")
    
    # 初始化数据加载器
    data_loader = StrategyDataLoader(
        strategy_csv_path=settings.strategy_csv_path,
        strategy_link_csv_path=settings.strategy_link_csv_path
    )
    
    # 获取策略数据
    logger.info("加载策略数据...")
    strategies = data_loader.get_strategies_for_embedding()
    
    if not strategies:
        logger.error("没有找到可用的策略数据")
        sys.exit(1)
    
    logger.info(f"共加载 {len(strategies)} 条策略")
    
    # 构建索引
    retriever = StrategyRetriever(index_path=settings.faiss_index_path)
    retriever.build_index(strategies, save=True)
    
    logger.info("向量索引构建完成!")
    
    # 测试检索
    logger.info("测试检索功能...")
    test_query = "过滤低质量视频"
    results = retriever.search(test_query, top_k=3)
    
    logger.info(f"测试查询: '{test_query}'")
    for i, (strategy, score) in enumerate(results):
        logger.info(f"  {i+1}. [{score:.4f}] {strategy['name']} - {strategy.get('label', '')}")
    
    logger.info("索引构建和测试完成!")


if __name__ == "__main__":
    main()
