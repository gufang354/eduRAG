from openai import OpenAI

from base.config import Config
from base.logger import logger
from rag_qa.core.bm25_search import BM25Search
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.vector_store import VectorStore
from rag_qa.db_util.mysql_client import MySQLClient

conf = Config()


class IntegratedQASystem:
    def __init__(self):
        self.bm25_search = BM25Search()
        self.rag_system = RAGSystem()
        self.mysql_client = MySQLClient()

    # 定义查询方法
    def query(self, query, source_filter=None, session_id=None):
        if session_id is None:
            raise Exception("session_id不能为空")

        # 2) 从数据库中查询内容
        answer = self.bm25_search.search(query, threshold=0.9)
        if answer:
            # 3) 如果数据库有答案, 直接更新历史对话,返回内容
            logger.info(f"MySQL答案: {answer}")
            self.mysql_client.update_session_history(session_id, query, answer)
            yield answer, True  # 此处的True表示此次对话可以结束
        else:
            # 1) 根据session_id查询会话历史
            history = self.mysql_client.fetch_recent_history(session_id)

            # 4) 如果没有答案,调用RAG系统流式数据答案
            logger.info("无可靠MySQL答案，转到RAG系统")
            collected_answer = ""
            # 从 RAG 系统获取流式输出
            for token in self.rag_system.generate_answer(query, source_filter=source_filter, history=history):
                collected_answer += token  # 累积答案
                yield token, False  # 逐 token 返回，标记为部分答案
            # 更新对话历史，存储完整答案
            self.mysql_client.update_session_history(session_id, query, collected_answer)
            # 流式输出完毕
            yield "", True


if __name__ == "__main__":
    query = "关联子查询的执行顺序是什么"
    answer = IntegratedQASystem().query(query)
    for token in answer:
        print(token)