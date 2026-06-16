#!/bin/bash
# AI Workbench - 阿里云 ECS 一键部署脚本
# 用法: bash deploy.sh

set -e

echo "========================================"
echo "  AI Workbench - Cloud Deploy"
echo "========================================"

# ---- 检查依赖 ----
command -v docker >/dev/null 2>&1 || { echo "❌ 请先安装 Docker: curl -fsSL https://get.docker.com | bash"; exit 1; }
command -v docker compose >/dev/null 2>&1 && DOCKER_COMPOSE="docker compose" || DOCKER_COMPOSE="docker-compose"

# ---- 环境变量 ----
if [ ! -f .env ]; then
    echo ""
    echo "⚠️  未找到 .env 文件，从 .env.example 创建..."
    cp .env.example .env
    echo ""
    echo "🔑 请编辑 .env 文件，填入你的 DeepSeek API Key:"
    echo "   vi .env"
    echo ""
    echo "获取 Key: https://platform.deepseek.com/api_keys"
    echo ""
    read -p "按回车键继续（确保已填入 API Key）..."
fi

# 加载环境变量
set -a
source .env
set +a

# ---- 检查 API Key ----
if [ "${OPENAI_API_KEY}" = "sk-your-deepseek-key-here" ] || [ -z "${OPENAI_API_KEY}" ]; then
    echo "❌ 请先在 .env 文件中设置 OPENAI_API_KEY！"
    exit 1
fi

# ---- 构建 & 启动 ----
echo ""
echo "📦 构建 Docker 镜像..."
$DOCKER_COMPOSE build --pull

echo ""
echo "🚀 启动服务..."
$DOCKER_COMPOSE up -d

echo ""
echo "⏳ 等待服务就绪..."
sleep 5

# ---- 验证 ----
if curl -sf http://localhost:5000/api/check > /dev/null 2>&1; then
    echo ""
    echo "✅ 部署成功！"
    echo ""
    echo "    地址: http://$(curl -s ifconfig.me 2>/dev/null || echo 'YOUR_SERVER_IP')"
    echo "    状态: $(curl -s http://localhost:5000/api/check)"
    echo ""
    echo "查看日志: $DOCKER_COMPOSE logs -f app"
    echo "重启服务: $DOCKER_COMPOSE restart"
    echo "停止服务: $DOCKER_COMPOSE down"
else
    echo ""
    echo "❌ 部署失败，查看日志:"
    $DOCKER_COMPOSE logs app
    exit 1
fi
