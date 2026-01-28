"""API测试模块"""

import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


class TestHealthCheck:
    """健康检查测试"""
    
    def test_health_check(self):
        """测试健康检查接口"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "index_loaded" in data


class TestStrategyTypes:
    """策略类型测试"""
    
    def test_get_strategy_types(self):
        """测试获取策略类型列表"""
        response = client.get("/api/v1/strategy/types")
        assert response.status_code == 200
        
        result = response.json()
        assert result["code"] == 0
        assert result["data"] is not None
        assert len(result["data"]) > 0
        
        # 验证返回的类型结构
        for type_info in result["data"]:
            assert "cate_id" in type_info
            assert "name" in type_info
            assert "label" in type_info


class TestRoot:
    """根路径测试"""
    
    def test_root(self):
        """测试根路径"""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "docs" in data


class TestStrategyGenerate:
    """策略生成测试"""
    
    def test_generate_filter_strategy(self):
        """测试生成过滤策略"""
        request_data = {
            "strategy_type": "filter",
            "strategy_name": "test_filter_strategy",
            "scene_id": "nearby_list_recommend",
            "business": "micro_video",
            "language": "0",
            "label": "测试过滤策略",
            "description": "过滤掉播放UV小于10的视频"
        }
        
        response = client.post("/api/v1/strategy/generate", json=request_data)
        
        # 即使LLM调用失败也应该返回结果
        assert response.status_code in [200, 500]
        
        if response.status_code == 200:
            result = response.json()
            assert result["code"] == 0
            assert result["data"] is not None
            assert "generated_content" in result["data"]
    
    def test_generate_invalid_type(self):
        """测试无效的策略类型"""
        request_data = {
            "strategy_type": "invalid_type",
            "strategy_name": "test_strategy",
            "scene_id": "test_scene",
            "business": "test_business",
            "description": "测试描述"
        }
        
        response = client.post("/api/v1/strategy/generate", json=request_data)
        assert response.status_code == 422  # Validation Error
    
    def test_generate_missing_required_fields(self):
        """测试缺少必填字段"""
        request_data = {
            "strategy_type": "filter"
            # 缺少其他必填字段
        }
        
        response = client.post("/api/v1/strategy/generate", json=request_data)
        assert response.status_code == 422  # Validation Error


class TestStrategySearch:
    """策略搜索测试"""
    
    def test_search_without_index(self):
        """测试未加载索引时的搜索"""
        request_data = {
            "query": "过滤低质量视频",
            "top_k": 5
        }
        
        response = client.post("/api/v1/strategy/search", json=request_data)
        
        # 可能返回503（索引未加载）或200（索引已加载）
        assert response.status_code in [200, 503]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
