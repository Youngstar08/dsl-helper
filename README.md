# DAG Strategy Helper

智能DAG策略生成服务 - 基于RAG架构的策略代码生成助手

## 功能特性

- **智能策略生成**: 根据需求描述自动生成符合规范的DAG策略DSL代码
- **相似策略检索**: 基于向量相似度检索历史策略作为参考
- **多类型支持**: 支持召回、过滤、截断、排序、合并、Rank、融合分、Boost等8种策略类型
- **RAG架构**: 结合向量检索和大语言模型，提高生成质量

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Service                        │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │   Router    │──│  Generator  │──│  Prompt Builder    │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
│         │                │                    │             │
│         ▼                ▼                    ▼             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │  Retriever  │──│   FAISS    │  │   Qwen3-Max LLM    │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 快速开始

### 环境要求

- Python 3.11+
- pip

### 安装依赖

```bash
pip install -U -r requirements.txt
```

### 配置

复制环境变量配置文件：

```bash
cp .env.example .env
```

编辑 `.env` 文件配置必要参数：

```env
LLM_API_KEY=your-api-key
```

### 构建向量索引

首次运行前需要构建向量索引：

```bash
python scripts/build_index.py
```

### 启动服务

```bash
# 开发模式
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 生产模式
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker部署

```bash
# 构建镜像
docker-compose build

# 首次需要构建索引
docker-compose --profile build run build-index

# 启动服务
docker-compose up -d
```

## API文档

启动服务后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 主要接口

#### 生成策略

```bash
POST /api/v1/strategy/generate
```

请求示例：

```json
{
  "strategy_type": "filter",
  "strategy_name": "filter_low_quality_video",
  "scene_id": "nearby_list_recommend",
  "business": "micro_video",
  "language": "0",
  "label": "低质量视频过滤",
  "description": "过滤掉播放完成率低于30%且播放UV小于10的视频",
  "user_requirement": "需要在when条件中判断用户性别为M"
}
```

响应示例：

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "generated_content": "name 'filter_low_quality_video'\nwhen doWhen(context,requestData,userProfile)\n...",
    "references": [
      {"id": 15, "name": "filter_high_hormones", "similarity": 0.89}
    ],
    "confidence": 0.85
  }
}
```

#### 搜索策略

```bash
POST /api/v1/strategy/search
```

请求示例：

```json
{
  "query": "过滤低质量视频",
  "strategy_type": "filter",
  "top_k": 5
}
```

#### 健康检查

```bash
GET /api/v1/health
```

#### 获取策略类型

```bash
GET /api/v1/strategy/types
```

## 策略类型

| 类型 | cate_id | 说明 |
|------|---------|------|
| recall | 8 | 召回策略 |
| filter | 14 | 过滤策略 |
| limit | 16 | 截断策略 |
| sort | 17 | 排序策略 |
| merge | 19 | 合并策略 |
| rank | 24 | 排序模型 |
| mergeScore | 25 | 融合分策略 |
| boost | 27 | 权重调整 |

## 项目结构

```
dag-helper/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI入口
│   ├── config.py            # 配置管理
│   ├── api/
│   │   └── routes.py        # API路由
│   ├── core/
│   │   ├── generator.py     # 策略生成器
│   │   ├── retriever.py     # 向量检索
│   │   └── embedder.py      # 文本向量化
│   ├── models/
│   │   └── schemas.py       # Pydantic模型
│   ├── services/
│   │   └── llm_service.py   # LLM调用服务
│   └── utils/
│       └── data_loader.py   # 数据加载工具
├── data/
│   └── faiss_index/         # 向量索引存储
├── scripts/
│   └── build_index.py       # 构建向量索引脚本
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 测试

```bash
# 运行测试
pytest tests/ -v

# 运行测试并生成覆盖率报告
pytest tests/ -v --cov=app --cov-report=html
```

## 注意事项

1. **首次运行**: 需要先运行 `scripts/build_index.py` 构建向量索引
2. **数据文件**: 确保 `dag_strategy.csv` 和 `dag_strategy_link.csv` 文件存在
3. **API配额**: 构建索引时会调用Embedding API，请注意API调用配额
4. **内存占用**: 向量索引会占用一定内存，21万条数据约需2-4GB内存

## License

MIT
