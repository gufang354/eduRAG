# eduRAG · 教育领域智能问答系统

基于 **RAG（检索增强生成）** 与 **题库精确匹配** 双通道的 IT 教育智能问答系统。系统先用 BM25 在 MySQL 题库中寻找高置信度答案，命中即返回；未命中则转向「问题分类 → 检索策略选择 → 混合检索 + 重排 → 大模型流式生成」的 RAG 链路，前端通过 WebSocket 实时逐字输出。

支持 PDF / Word / PPT / 图片（OCR）等多格式课件入库，按学科（ai / java / test / ops / bigdata）过滤检索范围。

---

## 核心特性

- **双通道问答**：题库 BM25 + 词覆盖率校验保证答案可靠；无可靠答案时才走大模型，降低幻觉与调用成本。
- **Redis 答案缓存**：热门问题直接命中缓存，跳过重复检索。
- **问题分类**：本地 BERT 分类模型区分「通用知识 / 专业咨询」，路由不同提示词。
- **检索策略自选**：由大模型在「直接检索 / 子查询检索 / HyDE 假设问题检索」之间动态选择，适配短问、复杂问和多跳问。
- **混合检索 + 重排**：BGE-M3 同时产出稠密与稀疏向量，Milvus 双路加权召回（WeightedRanker），再用 CrossEncoder 重排取 Top-M。
- **父子分块**：子块（300 字）用于向量匹配，父块（1200 字）作为上下文，兼顾召回精度与语义完整。
- **多格式文档解析**：内置 PDF / DOCX / PPTX / 图片 OCR 加载器与中文递归切分器。
- **流式交互**：FastAPI + WebSocket 逐 token 推送；会话历史落 MySQL，可查询、可清除。

---

## 系统架构

```
                        ┌──────────────────────────────┐
   浏览器 (static/) ───▶ │  FastAPI (app.py)            │
                        │  REST + WebSocket /api/stream│
                        └───────────────┬──────────────┘
                                        │
                              IntegratedQASystem
                                        │
                     ┌──────────────────┴───────────────────┐
                     ▼                                      ▼
           ① BM25Search（题库）                        ② RAGSystem
           MySQL 问题库 + jieba 分词                 BERT 问题分类
           softmax 相似度 ≥ 阈值 & 词覆盖率 ≥ 0.5       │
                │           │                         ▼
                │           └─▶ Redis 缓存      StrategySelector
                ▼                                直接 / 子查询 / HyDE
             返回标准答案                              │
                                                      ▼
                                        VectorStore：BGE-M3 向量化
                                        Milvus 稠密 + 稀疏混合召回
                                        CrossEncoder 重排 → Top-M 父块
                                                      │
                                                      ▼
                                           Prompt 组装 → LLM 流式生成
                                                      │
                                                      ▼
                                        MySQL 写入会话历史
```

---

## 目录结构

```
eduRAG/
├── app.py                          # FastAPI 入口：REST / WebSocket 接口
├── config.ini                      # MySQL、Redis、Milvus、LLM、检索参数
├── requirements.txt                # 依赖清单
├── base/
│   ├── config.py                   # 配置加载（config.ini + 环境变量）
│   └── logger.py                   # 统一日志
├── rag_qa/
│   ├── main.py                     # IntegratedQASystem：问答主流程
│   ├── core/
│   │   ├── bm25_search.py          # 题库 BM25 检索 + Redis 缓存
│   │   ├── query_classifier.py     # BERT 通用/专业问题分类
│   │   ├── strategy_selector.py    # 检索策略选择（直接/子查询/HyDE）
│   │   ├── vector_store.py         # 向量化、Milvus 混合检索与重排
│   │   ├── rag_system.py           # 提示词组装 + 流式调用大模型
│   │   ├── prompts.py              # 各类提示词模板
│   │   └── document_processor.py   # 文档加载 + 父子分块
│   ├── db_util/
│   │   ├── mysql_client.py         # 题库查询、会话历史读写
│   │   └── redis_client.py         # 答案缓存
│   ├── edu_document_loaders/       # PDF / DOCX / PPTX / 图片 OCR 加载器
│   └── edu_text_spliter/           # 中文递归文本切分
├── static/                         # 前端页面（index.html + marked.js）
├── data/                           # 知识库原始文档（按学科分目录）
├── test/                           # 向量模型 / 重排 / BM25 测试与评测数据
└── logs/                           # 运行日志
```

---

## 环境要求

| 组件 | 说明 |
| --- | --- |
| Python | 3.10 及以上 |
| MySQL | 存放题库（问题-答案）与会话历史，库名默认 `subjects_kg` |
| Redis | 答案缓存，默认 `db 0` |
| Milvus | 2.4+，提供稠密/稀疏向量混合检索 |
| 本地模型 | `bge-m3`（向量化）、`bert` 分类模型、`bge-reranker`（重排） |
| 大模型 | 阿里云百炼 DashScope（OpenAI 兼容接口） |

> 模型路径目前硬编码在代码中，请按实际位置修改：
> - `rag_qa/core/vector_store.py` → `bge_m3_model_path`
> - `rag_qa/core/rag_system.py`、`query_classifier.py` → `model_dir`

---

## 快速开始

1. **安装依赖**

   ```bash
   pip install -r requirements.txt
   ```

2. **准备本地模型**

   下载 `bge-m3`、重排模型与训练好的 BERT 分类模型到本地，并修改上述三处路径。

3. **配置服务**

   编辑 `config.ini`，填写真实的 MySQL / Redis / Milvus 地址与检索参数；大模型密钥通过环境变量注入：

   ```bash
   # Windows PowerShell
   $env:OPENAI_API_KEY = "sk-你的DashScope密钥"
   # Linux / macOS
   export OPENAI_API_KEY="sk-你的DashScope密钥"
   ```

4. **初始化题库与知识库**

   - 在 MySQL 中准备题库表（问题、答案）与会话历史表；
   - 把课件放入 `data/<学科>_data/`，执行文档解析与入库：

     ```bash
     python -m rag_qa.core.document_processor   # 解析与切分
     ```

     首次运行 `VectorStore` 会自动在 Milvus 中创建集合与索引。

5. **启动服务**

   ```bash
   python app.py
   ```

   访问 `http://localhost:8000` 即可打开问答页面，接口文档见 `/docs`。

---

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 前端问答页面 |
| GET | `/health` | 健康检查 |
| GET | `/api/sources` | 可用学科列表 |
| POST | `/api/create_session` | 创建会话，返回 `session_id` |
| GET | `/api/sessions` | 会话列表 |
| GET | `/api/history/{session_id}` | 查询会话历史 |
| DELETE | `/api/history/{session_id}` | 清除会话历史 |
| POST | `/api/query` | 非流式问答（题库命中时直接返回） |
| WS | `/api/stream` | 流式问答，逐 token 推送 |

WebSocket 请求体示例：

```json
{ "query": "关联子查询的执行顺序是什么", "source_filter": "java", "session_id": "xxx" }
```

返回消息类型：`start` → 多条 `token` → `end`（异常时为 `error`）。

---

## 关键参数（config.ini）

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `retrieval.parent_chunk_size` | 1200 | 父块大小，作为生成上下文 |
| `retrieval.child_chunk_size` | 300 | 子块大小，用于向量匹配 |
| `retrieval.chunk_overlap` | 50 | 切分重叠长度 |
| `retrieval.retrieval_k` | 3 | 混合检索召回条数 |
| `retrieval.candidate_m` | 2 | 重排后送入大模型的文档数 |
| `llm.model` | qwen4-35b-a3b | 生成模型名称 |
| `app.valid_sources` | ai/java/test/ops/bigdata | 学科过滤白名单 |

题库命中阈值在调用处设置（`app.py` 为 0.85，`rag_qa/main.py` 为 0.9），并叠加 `MIN_TOKEN_COVERAGE = 0.5` 的词覆盖率约束，避免仅靠个别数字词误命中。

---

## 安全提示

`config.ini` 中目前包含明文数据库口令。推送到公开仓库前请务必：

- 把 `config.ini` 加入 `.gitignore`，改提交 `config.example.ini`；
- 或全部改为环境变量读取。

---

## 后续计划

- 检索阈值与重排分数做可配置化、按学科自适应
- 增加评测脚本自动化（现有 `test/rag_evaluate_data.json` 可复用）
- 前端会话列表与多轮历史可视化增强
- 引入流式 RAG 的引用溯源展示（返回命中片段与来源文档）

---

## License

本项目仅用于学习与研究，未附带开源许可证。
