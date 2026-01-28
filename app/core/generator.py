"""策略生成器模块"""

from typing import Optional, List, Dict, Any, Tuple
from loguru import logger

from app.config import STRATEGY_TYPE_MAP, STRATEGY_NAME_TO_CATE
from app.services.llm_service import get_llm_service
from app.core.retriever import get_strategy_retriever
from app.models.schemas import (
    StrategyGenerateRequest,
    StrategyGenerateResponse,
    StrategyReference,
    StrategyType
)


# 策略类型的DSL模板
STRATEGY_DSL_TEMPLATES = {
    "filter": '''name '{strategy_name}'
when doWhen(context,requestData,userProfile)
where doFilter(context,requestData,userProfile,itemProfile,recTypes,runtimeProfile)

function doWhen(context,requestData,userProfile) {{
    // 判断是否执行此过滤策略
    return true;
}}

function doFilter(context,requestData,userProfile,itemProfile,recTypes,runtimeProfile) {{
    // 过滤逻辑：返回true表示保留，返回false表示过滤掉
    if(itemProfile==null){{
      return false;
    }}
    // TODO: 实现具体过滤逻辑
    return true;
}}''',

    "recall": '''type:annRecall
rectype : 'EXTEND_XXX'
desc : '{label}'
when before(context,requestData,userProfile,triggerIdList)
requestParam buildRequest(context,requestData,userProfile,triggerIdList)

function before(context,requestData,userProfile,triggerIdList){{
    // 判断是否执行此召回策略
    return true;
}}

function buildRequest(context,requestData,userProfile,triggerList){{
    var userId = requestData.userId;
    var gender = userProfile.gender == null ? "M" : requestData.extParams.get('gender');
    
    // TODO: 构建请求参数
    var req = {{
        "search_item_ids": [userId],
        "top_k": 400
    }};
    
    return JSON.stringify(req);
}}''',

    "limit": '''name :"{label}"
when whenFunc(context,requestData,userProfile)
limit limitFunc(context,requestData,userProfile)

function limitFunc(context,requestData,userProfile){{
    // 返回截断数量
    return 100;
}}

function whenFunc(context,requestData,userProfile){{
    // 判断是否执行截断
    return true;
}}''',

    "sort": '''name:"{label}"
when doWhen(context,requestData,userProfile)
field:"runtimeProfile.boostScore"
order:DESC

function doWhen(context,requestData,userProfile){{
    // 判断是否执行排序
    return true;
}}''',

    "merge": '''collectionMerge
mergeType
selectMergeType(context, requestData, userProfile,itemsLists)
desc
'{label}'

function selectMergeType(context, requestData, userProfile, itemsLists) {{
    var req = {{
        "mergeType": "DEFAULT",
        "recTypes": ["extend111", "extend222"],
        "quantities": [100, 200],
        "percentages": [0.5, 0.5]
    }}
    return JSON.stringify(req);
}}''',

    "mergeScore": '''desc '{label}'
function mergeScore(context,requestData, userProfile, itemProfile,runtimeProfile){{
    var rankScores = runtimeProfile.get("rankScores");
    if(rankScores==null){{
        return 0;
    }}
    
    // TODO: 实现融合分计算逻辑
    var score = rankScores[0];
    return score;
}}''',

    "boost": '''boost calBoost(context, requestData, userProfile, itemProfile, recTypes,runtimeProfile)
where checkCandidate(context, requestData, userProfile, itemProfile, recTypes,runtimeProfile)
name "{label}"

function checkCandidate(context, requestData, userProfile, itemProfile, recTypes,runtimeProfile) {{
    return itemProfile != null;
}}

function calBoost(context, requestData, userProfile, itemProfile, recTypes,runtimeProfile) {{
    // TODO: 实现boost计算逻辑
    return 1.0;
}}''',

    "rank": '''// Rank模型配置
// modelNode配置示例: model_name_pctr_dag,model_name_pcvr_dag
// 需要在配置中指定model_id和model_node字段'''
}


# 系统提示词
SYSTEM_PROMPT = '''你是一个专业的DAG策略DSL代码生成专家。你的任务是根据用户的需求描述，生成符合规范的DAG策略代码。

## 你需要遵循的规则：

1. 生成的代码必须符合DAG策略DSL语法规范
2. 代码必须处理空值检查，避免NullPointerException
3. 函数参数必须与标准签名一致
4. 逻辑要清晰，代码要简洁
5. 必须考虑边界情况

## 可用的上下文对象：

- context: 上下文信息
- requestData: 请求数据，可通过 requestData.extParams.get('key') 获取扩展参数
- userProfile: 用户画像数据
- itemProfile: 物品画像数据
- recTypes: 召回类型列表
- runtimeProfile: 运行时数据

## 常用的请求参数：

- requestData.userId: 用户ID
- requestData.extParams.get('gender'): 用户性别 ("M"或"F")
- requestData.extParams.get('city'): 城市
- requestData.extParams.get('age'): 年龄
- requestData.extParams.get('lat'): 纬度
- requestData.extParams.get('lng'): 经度

## 输出格式：

只输出DSL代码，不要包含任何解释或markdown标记。'''


class StrategyGenerator:
    """策略生成器"""
    
    def __init__(self):
        """初始化生成器"""
        self.llm_service = get_llm_service()
        self.retriever = get_strategy_retriever()
    
    def generate(self, request: StrategyGenerateRequest) -> StrategyGenerateResponse:
        """
        生成策略内容
        
        Args:
            request: 策略生成请求
            
        Returns:
            策略生成响应
        """
        logger.info(f"开始生成策略: type={request.strategy_type}, name={request.strategy_name}")
        
        # 1. 检索相似策略
        references = self._retrieve_similar_strategies(request)
        
        # 2. 构建prompt
        prompt = self._build_prompt(request, references)
        
        # 3. 调用LLM生成
        generated_content = self._generate_with_llm(prompt, request.strategy_type.value)
        
        # 4. 后处理
        generated_content = self._post_process(generated_content, request)
        
        # 5. 计算置信度
        confidence = self._calculate_confidence(references, generated_content)
        
        # 6. 构建响应
        reference_models = [
            StrategyReference(
                id=ref['id'],
                name=ref['name'],
                label=ref.get('label'),
                similarity=score,
                content=ref.get('content', '')[:500]  # 截断内容
            )
            for ref, score in references
        ]
        
        return StrategyGenerateResponse(
            generated_content=generated_content,
            references=reference_models,
            confidence=confidence
        )
    
    def _retrieve_similar_strategies(
        self,
        request: StrategyGenerateRequest
    ) -> List[Tuple[Dict[str, Any], float]]:
        """检索相似策略"""
        if not self.retriever.is_loaded:
            logger.warning("向量索引未加载，跳过检索")
            return []
        
        try:
            results = self.retriever.search_by_context(
                scene_id=request.scene_id,
                business=request.business,
                strategy_type=request.strategy_type.value,
                description=request.description,
                top_k=5
            )
            logger.info(f"检索到 {len(results)} 条相似策略")
            return results
        except Exception as e:
            logger.error(f"检索相似策略失败: {e}")
            return []
    
    def _build_prompt(
        self,
        request: StrategyGenerateRequest,
        references: List[Tuple[Dict[str, Any], float]]
    ) -> str:
        """构建生成prompt"""
        
        # 获取策略类型信息
        cate_id = STRATEGY_NAME_TO_CATE.get(request.strategy_type.value)
        type_info = STRATEGY_TYPE_MAP.get(cate_id, {})
        
        prompt_parts = [
            f"## 任务：生成{type_info.get('label', request.strategy_type.value)}",
            "",
            "## 策略信息：",
            f"- 策略名称: {request.strategy_name}",
            f"- 策略标签: {request.label or '无'}",
            f"- 策略类型: {request.strategy_type.value}",
            f"- 业务场景: {request.scene_id}",
            f"- 业务类型: {request.business}",
            "",
            "## 需求描述：",
            request.description,
        ]
        
        if request.user_requirement:
            prompt_parts.extend([
                "",
                "## 具体要求：",
                request.user_requirement
            ])
        
        # 添加参考策略
        if references:
            prompt_parts.extend([
                "",
                "## 参考策略（请学习这些策略的写法和风格）：",
            ])
            for i, (ref, score) in enumerate(references[:3]):
                content = ref.get('content', '')[:1000]  # 截断过长内容
                prompt_parts.extend([
                    "",
                    f"### 参考{i+1}: {ref['name']} (相似度: {score:.2f})",
                    f"描述: {ref.get('label', '无')}",
                    "```",
                    content,
                    "```"
                ])
        
        # 添加DSL模板
        template = STRATEGY_DSL_TEMPLATES.get(request.strategy_type.value, '')
        if template:
            prompt_parts.extend([
                "",
                "## DSL模板参考（请基于此模板生成）：",
                "```",
                template.format(
                    strategy_name=request.strategy_name,
                    label=request.label or request.strategy_name
                ),
                "```"
            ])
        
        prompt_parts.extend([
            "",
            "## 请生成符合上述需求的策略DSL代码：",
        ])
        
        return "\n".join(prompt_parts)
    
    def _generate_with_llm(self, prompt: str, strategy_type: str) -> str:
        """调用LLM生成策略"""
        try:
            response = self.llm_service.generate(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.7,
                max_tokens=4096
            )
            return response
        except Exception as e:
            logger.error(f"LLM生成失败: {e}")
            # 返回模板作为fallback
            return STRATEGY_DSL_TEMPLATES.get(strategy_type, "// 生成失败，请重试")
    
    def _post_process(self, content: str, request: StrategyGenerateRequest) -> str:
        """后处理生成的内容"""
        # 去除可能的markdown代码块标记
        content = content.strip()
        
        if content.startswith("```"):
            lines = content.split("\n")
            # 找到第一个和最后一个```
            start_idx = 0
            end_idx = len(lines)
            
            for i, line in enumerate(lines):
                if line.startswith("```") and i == 0:
                    start_idx = 1
                elif line.startswith("```"):
                    end_idx = i
                    break
            
            content = "\n".join(lines[start_idx:end_idx])
        
        # 确保策略名称正确
        if request.strategy_type.value == "filter":
            # 检查是否包含正确的name声明
            if f"name '{request.strategy_name}'" not in content:
                if "name '" in content:
                    # 替换现有的name
                    import re
                    content = re.sub(
                        r"name\s+'[^']*'",
                        f"name '{request.strategy_name}'",
                        content
                    )
        
        return content.strip()
    
    def _calculate_confidence(
        self,
        references: List[Tuple[Dict[str, Any], float]],
        generated_content: str
    ) -> float:
        """计算置信度"""
        confidence = 0.5  # 基础置信度
        
        # 根据参考策略相似度调整
        if references:
            avg_similarity = sum(score for _, score in references) / len(references)
            confidence += avg_similarity * 0.3
        
        # 根据生成内容长度调整
        if len(generated_content) > 100:
            confidence += 0.1
        
        # 根据是否包含关键结构调整
        key_patterns = ['function', 'return', 'if', 'var']
        for pattern in key_patterns:
            if pattern in generated_content:
                confidence += 0.025
        
        return min(confidence, 1.0)


# 全局策略生成器实例
strategy_generator: Optional[StrategyGenerator] = None


def get_strategy_generator() -> StrategyGenerator:
    """获取策略生成器单例"""
    global strategy_generator
    if strategy_generator is None:
        strategy_generator = StrategyGenerator()
    return strategy_generator
