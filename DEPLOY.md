# AI Workbench — 阿里云 ECS 部署指南

## 前置准备

| 项目 | 说明 |
|------|------|
| **ECS 配置** | 2 vCPU / 4GB 内存 / 40GB 云盘（约 ¥68/月） |
| **系统** | Ubuntu 22.04 / 24.04 LTS |
| **域名** | 可选，建议配置 HTTPS |
| **DeepSeek Key** | https://platform.deepseek.com/api_keys |

## 一、ECS 初始化

```bash
# SSH 登录
ssh root@<你的ECS公网IP>

# 安装 Docker
curl -fsSL https://get.docker.com | bash

# 放通安全组端口 (80/443)
# 阿里云控制台 → 安全组 → 入方向 → 添加规则
#   端口: 80/443  来源: 0.0.0.0/0
```

## 二、部署项目

```bash
# 上传项目到服务器（二选一）
# 方式 A: git clone
git clone <你的仓库> /opt/ai-workbench
# 方式 B: scp 上传
scp -r e:/AIWork/ai-workbench root@<IP>:/opt/

# 进入目录
cd /opt/ai-workbench

# 创建环境配置
cp .env.example .env

# 编辑 .env，填入 DeepSeek API Key
vi .env
# 修改: OPENAI_API_KEY=sk-xxxxxxxxxxxxx

# 一键部署
bash deploy.sh
```

## 三、验证

```bash
# 检查服务状态
docker compose ps

# 测试 API
curl http://localhost:5000/api/check

# 浏览器访问
# http://<你的ECS公网IP>:5000
```

## 四、配置 HTTPS（推荐）

```bash
# 安装 Certbot
apt install -y certbot

# 如果有域名，申请免费 SSL 证书
# 先确保域名 DNS 解析到 ECS IP
certbot certonly --standalone -d your-domain.com

# 然后修改 nginx.conf 添加 SSL 配置
```

## 五、常用运维命令

```bash
# 查看日志
docker compose logs -f app

# 重启
docker compose restart

# 更新
docker compose pull && docker compose up -d --build

# 停止
docker compose down

# 数据备份
tar -czf backup-$(date +%Y%m%d).tar.gz data/ uploads/
```

## 环境变量参考

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPENAI_API_KEY` | - | **必填** DeepSeek / OpenAI API Key |
| `OPENAI_BASE_URL` | `https://api.deepseek.com` | API 地址 |
| `DEFAULT_MODEL` | `deepseek-chat` | 默认模型 |
| `CHUNK_SIZE` | 500 | PDF 分块大小 |
| `TOP_K` | 5 | 检索返回条数 |
| `PORT` | 5000 | 服务端口 |
