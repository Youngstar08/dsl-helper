"""API路由模块"""

from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from app.config import settings
from app.models.schemas import (
    StrategyGenerateRequest,
    StrategyGenerateResponse,
    APIResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    StrategyReference
)
from app.core.generator import get_strategy_generator
from app.core.retriever import get_strategy_retriever


# 创建路由器
router = APIRouter(prefix="/api/v1", tags=["策略生成"])


@router.get("/health", response_model=HealthResponse, summary="健康检查")
async def health_check():
    """
    服务健康检查接口
    """
    retriever = get_strategy_retriever()
    
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        index_loaded=retriever.is_loaded,
        strategy_count=retriever.strategy_count
    )


@router.post(
    "/strategy/generate",
    response_model=APIResponse,
    summary="生成策略",
    description="根据输入参数生成DAG策略内容"
)
async def generate_strategy(request: StrategyGenerateRequest):
    """
    生成DAG策略
    
    根据提供的策略类型、场景、业务和需求描述，生成符合规范的策略DSL代码。
    
    - **strategy_type**: 策略类型 (recall/filter/limit/sort/merge/rank/mergeScore/boost)
    - **strategy_name**: 策略名称（英文标识）
    - **scene_id**: 业务场景ID
    - **business**: 业务类型
    - **description**: 策略需求描述
    - **user_requirement**: 用户具体需求（可选）
    """
    try:
        generator = get_strategy_generator()
        result = generator.generate(request)
        
        return APIResponse(
            code=0,
            message="success",
            data=result.model_dump()
        )
    except ValueError as e:
        logger.warning(f"参数验证失败: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"策略生成失败: {e}")
        raise HTTPException(status_code=500, detail=f"策略生成失败: {str(e)}")


@router.post(
    "/strategy/search",
    response_model=APIResponse,
    summary="搜索策略",
    description="根据查询文本搜索相似策略"
)
async def search_strategies(request: SearchRequest):
    """
    搜索相似策略
    
    - **query**: 搜索查询文本
    - **strategy_type**: 策略类型过滤（可选）
    - **top_k**: 返回数量（默认5）
    """
    try:
        retriever = get_strategy_retriever()
        
        if not retriever.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="向量索引未加载，请先运行 build_index.py"
            )
        
        results = retriever.search(
            query=request.query,
            top_k=request.top_k,
            strategy_type=request.strategy_type.value if request.strategy_type else None
        )
        
        references = [
            StrategyReference(
                id=strategy['id'],
                name=strategy['name'],
                label=strategy.get('label'),
                similarity=score,
                content=strategy.get('content', '')[:500]
            )
            for strategy, score in results
        ]
        
        response = SearchResponse(
            results=references,
            total=len(references)
        )
        
        return APIResponse(
            code=0,
            message="success",
            data=response.model_dump()
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"策略搜索失败: {e}")
        raise HTTPException(status_code=500, detail=f"策略搜索失败: {str(e)}")


@router.get(
    "/strategy/types",
    response_model=APIResponse,
    summary="获取策略类型列表"
)
async def get_strategy_types():
    """
    获取所有支持的策略类型
    """
    from app.config import STRATEGY_TYPE_MAP
    
    types = [
        {
            "cate_id": cate_id,
            "name": info["name"],
            "label": info["label"],
            "fake_id_prefix": info["fake_id_prefix"]
        }
        for cate_id, info in STRATEGY_TYPE_MAP.items()
    ]
    
    return APIResponse(
        code=0,
        message="success",
        data=types
    )
