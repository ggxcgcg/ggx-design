[TECH.md](https://github.com/user-attachments/files/29009331/TECH.md)
# ggx的设计 — 技术说明

## 项目定位

基于 RAG（检索增强生成）的个人 AI 工作台。上传 PDF 文档后，用自然语言提问，AI 从文档中检索相关内容并生成回答，同时附上来源引用。

---

## 技术架构

```
┌─────────────────────────────────────────────────┐
│                   浏览器 / 客户端                  │
└──────────────────────┬──────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────┐
│              Cloudflare Tunnel                    │
│          (免费公网 HTTPS 隧道，可选)               │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│              Nginx (可选，生产环境)                │
│          反向代理 / 限流 / 安全头                   │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│                 Flask 应用层                       │
│  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  │ PDF 解析  │  │ 文本分块  │  │ 向量嵌入 + 检索 │  │
│  └──────────┘  └──────────┘  └───────────────┘  │
│  ┌──────────────────────────────────────────┐   │
│  │              LLM 调用层                    │   │
│  │     DeepSeek API ←→ Ollama (本地)         │   │
│  └──────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│                    数据层                         │
│  ┌──────────────┐          ┌──────────────────┐ │
│  │  ChromaDB     │          │  Numpy 内存回退   │ │
│  │ (持久化向量库) │          │ (ChromaDB 不可用) │ │
│  └──────────────┘          └──────────────────┘ │
└─────────────────────────────────────────────────┘
```

---

## 技术栈

### 后端

| 技术 | 版本 | 用途 |
|------|------|------|
| **Python** | 3.8+ | 主语言 |
| **Flask** | 3.0.3 | Web 框架，提供 REST API |
| **Gunicorn** | 21.2 | 生产级 WSGI 服务器（云部署） |
| **OpenAI SDK** | ≥1.0 | 调用 DeepSeek / OpenAI API |
| **Requests** | ≥2.31 | Ollama 本地 API 调用 |

### RAG 管道

| 技术 | 版本 | 用途 |
|------|------|------|
| **pdfplumber** | 0.11.5 | PDF 文本提取（主力） |
| **PyPDF2** | 3.0 | PDF 文本提取（回退） |
| **pdfminer.six** | 20231228 | PDF 底层解析 |
| **sentence-transformers** | 2.2+ | 文本向量化 (`all-MiniLM-L6-v2`) |
| **ChromaDB** | 0.5.23 | 向量数据库，持久化存储 |
| **NumPy** | 1.24 | 余弦相似度计算（ChromaDB 回退） |

### LLM 后端

| 后端 | 协议 | 适用场景 |
|------|------|----------|
| **Ollama** (本地) | REST API (`/api/chat`) | 离线、免费、隐私 |
| **DeepSeek API** | OpenAI 兼容 (`/v1/chat/completions`) | 云端、快速、便宜 |
| **OpenAI API** | OpenAI 兼容 | 兼容性最好 |
| **任意兼容 API** | OpenAI 兼容 (`OPENAI_BASE_URL`) | Moonshot、智谱、Groq 等 |

### 前端

| 技术 | 说明 |
|------|------|
| **HTML5 + CSS3 + Vanilla JS** | 零框架依赖 |
| **Markdown 渲染** | 自实现轻量解析（粗体/斜体/代码块/引用） |
| **拖拽上传** | HTML5 Drag & Drop API |
| **设计风格** | ChatGPT 风格，白底 + Teal 强调色 |

### 部署

| 技术 | 用途 |
|------|------|
| **Cloudflare Tunnel** | 免费公网 HTTPS（零配置） |
| **Docker + Docker Compose** | 容器化部署 |
| **Nginx** | 反向代理、限流、安全头 |
| **阿里云 ECS** | 云服务器部署方案 |

---

## RAG 流程详解

```
用户上传 PDF
    │
    ▼
pdfplumber 逐页提取文本
    │
    ▼
滑动窗口分块 (chunk_size=500, overlap=100)
    │
    ▼
sentence-transformers 向量化 (all-MiniLM-L6-v2, 384维)
    │
    ▼
存入 ChromaDB / NumPy 内存
    │
用户提问
    │
    ▼
问题向量化 → ChromaDB 相似度检索 → Top-K 片段
    │
    ▼
构建 Prompt: [文档片段] + [用户问题] → LLM
    │
    ▼
返回: 回答 + 来源引用列表 (片段文本 + 页码 + 相似度)
```

### 关键配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 500 | 文本分块大小（token 数） |
| `CHUNK_OVERLAP` | 100 | 相邻块重叠量 |
| `TOP_K` | 5 | 检索返回片段数 |
| 嵌入模型 | `all-MiniLM-L6-v2` | 384 维，~80MB，CPU 友好 |
| 对话模型 | `qwen2.5:3b` | 1.9GB，CPU 可用 |

---

## API 接口

### `GET /api/check`
健康检查，返回 Ollama 和 OpenAI 连接状态。

### `GET /api/models`
列出可用模型。

### `POST /api/upload`
上传 PDF。
- 请求: `multipart/form-data`，字段 `file`
- 返回: `{"success": true, "doc_id": "...", "filename": "...", "chunks": 5}`

### `POST /api/chat`
基于文档的 RAG 问答。
- 请求: `{"query": "...", "doc_id": "...", "model": "..."}` 
- 返回: `{"answer": "...", "sources": [...], "chunks_found": 5}`

---

## 文件结构

```
ai-workbench/
├── app.py                   # Flask 主程序
├── requirements.txt         # Python 依赖
├── templates/
│   └── index.html           # 前端 SPA
├── Dockerfile               # Docker 镜像
├── docker-compose.yml       # 多容器编排
├── nginx.conf               # Nginx 反向代理配置
├── .env.example             # 环境变量模板
├── deploy.sh                # 一键部署脚本
├── DEPLOY.md                # 阿里云部署指南
├── uploads/                 # PDF 上传目录
└── data/                    # ChromaDB + 缓存
```

---

## 设计决策

1. **零前端框架** — 减少依赖，单个 HTML 文件即可运行，方便部署和修改
2. **ChromaDB + NumPy 双轨** — ChromaDB 持久化优先，NumPy 内存作为回退，确保在任何环境都能跑
3. **Ollama + API 双 LLM 后端** — 本地免费跑，云上走 API，同一个代码适配两种场景
4. **CPU-first** — 嵌入模型选 `all-MiniLM-L6-v2`，对话模型选 3B 参数量化版，16GB 内存即可运行
5. **Cloudflare Tunnel** — 零成本公网部署，无需买服务器、配域名、申请 SSL 证书
