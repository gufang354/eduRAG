import jieba
import numpy as np
import re
from rank_bm25 import BM25Okapi
from base.logger import logger
from rag_qa.db_util.mysql_client import MySQLClient
from rag_qa.db_util.redis_client import RedisClient

# 问题词在候选题目中的最低覆盖率，防止仅靠个别词（如数字）误命中
MIN_TOKEN_COVERAGE = 0.5


class BM25Search:
    def __init__(self):
        # 初始化客户端
        self.redis_client = RedisClient()
        self.mysql_client = MySQLClient()

        # 初始化BM25模型
        # 从 MySQL 获取问题
        self.original_questions = self.mysql_client.fetch_questions()
        if not self.original_questions:
            logger.warning("未加载到问题")
            return

        # 问题分词, 初始化BM25模型
        self.tokenized_questions = [jieba.lcut(q[0]) for q in self.original_questions]
        self.bm25 = BM25Okapi(self.tokenized_questions)
        logger.info("BM25 模型初始化完成")

    # 问题搜索
    def search(self, query, threshold=0.9):
        # 从redis缓存中查询答案
        cached_answer = self.redis_client.get_data(query)
        if cached_answer:
            return cached_answer

        # 如果redis中不存在, 开始从数据库中检索
        try:
            query_tokens = jieba.lcut(query)
            # 使用bm25计算MySQL中的问题与query的近似度
            scores = self.bm25.get_scores(query_tokens)
            # 分数归一化之后,获取最高得分的索引和分数
            softmax_scores = self._softmax(scores)
            best_idx = softmax_scores.argmax()
            best_score = softmax_scores[best_idx]

            # 检查是否超过阈值，且问题词覆盖率达标
            coverage = self._coverage(query_tokens, self.tokenized_questions[best_idx])
            if best_score >= threshold and coverage >= MIN_TOKEN_COVERAGE:
                # 获取原始问题, 然后从数据库查询答案
                original_question = self.original_questions[best_idx]
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    # 将答案缓存到redis缓存到redis,并返回
                    self.redis_client.set_data(query, answer)
                    return answer
            else:
                logger.info(f"未找到可靠答案，最高 Softmax 相似度: {best_score:.3f}, 词覆盖率: {coverage:.2f}")
                return None
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            return None

    # 计算问题有效词在候选题目中的覆盖率
    def _coverage(self, query_tokens, question_tokens):
        query_words = {t.strip().lower() for t in query_tokens if t.strip() and not re.fullmatch(r'\W+', t)}
        if not query_words:
            return 0.0
        question_words = {t.strip().lower() for t in question_tokens if t.strip()}
        matched = sum(1 for w in query_words if w in question_words)
        return matched / len(query_words)

    # 归一化函数
    def _softmax(self, scores):
        # 计算 Softmax 分数
        exp_scores = np.exp(scores - np.max(scores))
        # 返回归一化分数
        return exp_scores / exp_scores.sum()


if __name__ == '__main__':
    bm25 = BM25Search()
    print(bm25.search("关联子查询的执行顺序是什么", threshold=0.9))