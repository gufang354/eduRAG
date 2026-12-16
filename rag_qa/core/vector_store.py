# 本模块负责向量库的创建和文本向量化入库操作
import atexit
import gc
import hashlib

from langchain_core.documents import Document
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
from sentence_transformers import CrossEncoder

from base.config import Config
from base.logger import logger

conf = Config()


# 向量化存储
class VectorStore:

    def __init__(self):
        # 1) 初始化向量模型
        # 自动检测设备：优先使用 CUDA，否则使用 CPU
        import torch
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

        # 指定模型位置
        bge_m3_model_path = r"D:\models\bge-m3"

        # 创建本地模型 bge-m3（fp16 仅在 CUDA 下启用，CPU 上会导致 LayerNormKernelImpl 等错误）
        self.embedding = BGEM3EmbeddingFunction(model_name_or_path=bge_m3_model_path, use_fp16=(device == "cuda"), device=device)

        # 2) 初始化Milvus客户端
        self.client = MilvusClient(
            uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
            db_name=conf.MILVUS_DATABASE_NAME
        )

        # 3) 创建Milvus数据表
        if not self.client.has_collection(conf.MILVUS_COLLECTION_NAME):
            # 创建集合
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加字段 id，作为主键 VARCHAR类型，最大长度100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.embedding.dim['dense'])
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 创建索引参数对象
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加 SPARSE_INVERTED_INDEX 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            # 创建 Milvus 集合，应用定义的 Schema 和索引参数
            self.client.create_collection(
                collection_name=conf.MILVUS_COLLECTION_NAME,
                schema=schema,
                index_params=index_params
            )
            # 记录创建集合的日志
            logger.info(f"已创建集合 {conf.MILVUS_COLLECTION_NAME}")
        else:
            logger.info(f"集合 {conf.MILVUS_COLLECTION_NAME} 已存在")

        # 4) 初始化 BGE-Reranker 模型，用于重排序检索结果
        bge_reranker_large_model_path = r"D:\models\bge-reranker-large"
        self.reranker = CrossEncoder(bge_reranker_large_model_path)

        # 在解释器最终化之前显式释放模型，避免 FlagEmbedding 的 __del__ 在退出阶段调用已置 None 的 gc
        atexit.register(self._release_models)

    def _release_models(self):
        self.embedding = None
        self.reranker = None
        gc.collect()

    # 向向量存储中添加文档
    def add_documents(self, documents):
        # 获取文档的文本内容
        texts = [doc.page_content for doc in documents]
        # 使用bge-m3嵌入生成文档的嵌入
        embeddings = self.embedding(texts)

        # 初始化空列表，用于存储插入的数据
        data = []
        # 遍历每个文档，带上索引i
        for i, doc in enumerate(documents):
            # 生成文档内容的MD5 哈希值，作为唯一ID
            text_hash = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            # 初始化稀疏向量字典
            sparce_vector = {}
            row = embeddings['sparse'][[i]]  # 稀疏向量
            indices = row.indices  # 获取稀疏向量的非零索引值
            values = row.data  # 获取稀疏向量的非零值
            # 将索引和值配对，填充到稀疏向量字典中
            for index, value in zip(indices, values):
                sparce_vector[index] = value

            # 将文档保存到列表中
            data.append({
                "id": text_hash,
                "text": doc.page_content,
                "dense_vector": embeddings['dense'][i],  # 稠密向量
                "sparse_vector": sparce_vector,  # 稀疏向量
                "parent_id": doc.metadata["parent_id"],
                "parent_content": doc.metadata["parent_content"],
                "source": doc.metadata.get("source", "unknown"),
                "timestamp": doc.metadata.get("timestamp", "unknown"),
            })
        if data:
            # 使用 upsert 操作插入数据，覆盖重复 ID
            self.client.upsert(collection_name=conf.MILVUS_COLLECTION_NAME, data=data)
            logger.info(f"已插入或更新 {len(data)} 个文档")

    # 查询文档
    def hybrid_search_with_reranker(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        # 1) 获取查询问题的稠密和稀疏向量
        embddings = self.embedding([query])
        dense_query_vector = embddings['dense'][0]  # 获取查询问题的稠密向量
        sparse_query_vector = {}  # 获取查询问题的稀疏向量
        row = embddings["sparse"][[0]]
        index = row.indices
        value = row.data
        for idx, val in zip(index, value):
            sparse_query_vector[idx] = val

        # 2) 使用两种向量化后的问题分别去查询结果
        # 初始化过滤表达式
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # 创建稠密向量的搜索对象
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr
        )
        # 创建稀疏向量的搜索对象
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr
        )

        # 创建加权排序器  稀疏向量0.7   稠密向量 1.0
        ranker = WeightedRanker(0.7, 1.0)

        results = self.client.hybrid_search(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            reqs=[sparse_request, dense_request],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]

        # 将搜索结果转换为Document对象
        chunks = [self.__doc_from_hit(hit['entity']) for hit in results]

        # 从子块中去重父文档
        parent_docs = self.__get_unique_parent_docs(chunks)
        #字典去重
        #dict1 = {doc.page_content:doc for doc in chunks}
        #parent_docs  = list(dict1.values())

        # 如果只有一个文档，直接返回
        if len(parent_docs) < 2:
            return parent_docs
        else:
            # 创建查询与文档的内容配对列表
            pairs = [[query, doc.page_content] for doc in parent_docs]
            # 使用重排序器模型，重新排序
            scores = self.reranker.predict(pairs)
            # 根据得分从高到低排序文档
            ranked_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
            # 返回前 m 个重排序后的文档
            return ranked_parent_docs[:conf.CANDIDATE_M]

    # 定义私有方法，从 Milvus 查询结果创建 Document 对象
    def __doc_from_hit(self, hit):
        # 创建并返回 Document 对象，填充内容和元数据
        return Document(
            page_content=hit.get("parent_content"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )

    # 定义私有方法，从子块中提取去重的父文档
    def __get_unique_parent_docs(self, chunks):
        # 初始化集合，用于存储已处理的父块内容（去重）
        parent_contents = set()
        # 初始化列表，用于存储唯一父文档
        unique_docs = []
        # 遍历所有子块
        for chunk in chunks:
            # 获取子块的父块内容，默认为子块内容
            parent_content = chunk.page_content
            # 检查父块内容是否非空且未重复
            if parent_content and parent_content not in parent_contents:
                # 创建新的 Document 对象，包含父块内容和元数据
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # 将父块内容添加到去重集合
                parent_contents.add(parent_content)
        # 返回去重后的父文档列表
        return unique_docs


if __name__ == '__main__':
    vs = VectorStore()

    # 加载拆分文档
    from document_processor import load_documents_from_directory, process_documents

    documents = load_documents_from_directory("D:/Python/project/eduRAG/data/ai_data")
    chunks = process_documents(documents)

    # 向量化存储
    vs.add_documents(chunks)

    # 查询
    docs = vs.hybrid_search_with_reranker(query="⼤语⾔模型 (LLM) 背景")
    for doc in docs:
        print(doc)