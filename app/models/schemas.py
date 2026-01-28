"""Pydantic数据模型定义"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class StrategyType(str, Enum):
    """策略类型枚举"""
    RECALL = "recall"
    FILTER = "filter"
    LIMIT = "limit"
    SORT = "sort"
    MERGE = "merge"
    RANK = "rank"
    MERGE_SCORE = "mergeScore"
    BOOST = "boost"


class StrategyGenerateRequest(BaseModel):
    """策略生成请求模型"""
    
    strategy_id: Optional[int] = Field(
        default=None,
        description="策略ID（可选，用于基于现有策略修改）"
    )
    strategy_type: StrategyType = Field(
        ...,
        description="策略类型"
    )
    strategy_name: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="策略名称（英文标识）"
    )
    scene_id: str = Field(
        ...,
        min_length=1,
        description="业务场景ID"
    )
    business: str = Field(
        ...,
        min_length=1,
        description="业务类型"
    )
    language: str = Field(
        default="0",
        description="语言类型"
    )
    label: Optional[str] = Field(
        default=None,
        description="策略标签（中文描述）"
    )
    description: str = Field(
        ...,
        min_length=1,
        description="策略需求描述"
    )
    user_requirement: Optional[str] = Field(
        default=None,
        description="用户具体需求"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "strategy_type": "filter",
                "strategy_name": "filter_low_quality_video",
                "scene_id": "nearby_list_recommend",
                "business": "micro_video",
                "language": "0",
                "label": "低质量视频过滤",
                "description": "过滤掉播放完成率低于30%且播放UV小于10的视频",
                "user_requirement": "需要在when条件中判断用户性别为M"
            }
        }


class StrategyReference(BaseModel):
    """策略参考信息"""
    
    id: int = Field(..., description="策略ID")
    name: str = Field(..., description="策略名称")
    label: Optional[str] = Field(default=None, description="策略标签")
    similarity: float = Field(..., description="相似度分数")
    content: Optional[str] = Field(default=None, description="策略内容")


class StrategyGenerateResponse(BaseModel):
    """策略生成响应模型"""
    
    generated_content: str = Field(..., description="生成的策略DSL内容")
    references: List[StrategyReference] = Field(
        default_factory=list,
        description="参考策略列表"
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="置信度评分"
    )


class APIResponse(BaseModel):
    """统一API响应模型"""
    
    code: int = Field(default=0, description="状态码，0表示成功")
    message: str = Field(default="success", description="响应消息")
    data: Optional[Any] = Field(default=None, description="响应数据")


class HealthResponse(BaseModel):
    """健康检查响应"""
    
    status: str = Field(default="healthy", description="服务状态")
    version: str = Field(..., description="服务版本")
    index_loaded: bool = Field(default=False, description="向量索引是否已加载")
    strategy_count: int = Field(default=0, description="策略数量")


class StrategyInfo(BaseModel):
    """策略信息模型"""
    
    id: int = Field(..., description="策略ID")
    name: str = Field(..., description="策略名称")
    label: Optional[str] = Field(default=None, description="策略标签")
    scene_id: str = Field(..., description="场景ID")
    business: str = Field(..., description="业务类型")
    cate_id: int = Field(..., description="策略类别ID")
    strategy_type: str = Field(..., description="策略类型名称")
    content: str = Field(..., description="策略内容")


class SearchRequest(BaseModel):
    """策略搜索请求"""
    
    query: str = Field(..., min_length=1, description="搜索查询")
    strategy_type: Optional[StrategyType] = Field(
        default=None,
        description="策略类型过滤"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="返回数量")


class SearchResponse(BaseModel):
    """策略搜索响应"""
    
    results: List[StrategyReference] = Field(
        default_factory=list,
        description="搜索结果"
    )
    total: int = Field(default=0, description="结果总数")
