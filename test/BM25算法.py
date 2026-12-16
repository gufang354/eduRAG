import jieba
import numpy as np
from rank_bm25 import BM25L

class BM25Search:
    def __init__(self, documents):
        # 初始化文档集合
        self.documents = documents
        # 分词后的文档
        self.tokenized_docs = [jieba.lcut(doc) for doc in documents]
        # 初始化BM25模型
        self.bm25 = BM25L(self.tokenized_docs)

    def search(self, query):
        # 分词
        tokenized_query = jieba.lcut(query)

        # 计算每个文档的BM25得分
        scores = self.bm25.get_scores(tokenized_query)
        # scores = self.__softmax(scores)
        print(f'scores--》{scores}')
        # 获取最高得分的文档索引
        best_idx = scores.argmax()
        best_score = scores[best_idx]
        best_doc = self.documents[best_idx]
        return best_doc, best_score

    # 分数归一化
    def __softmax(self, scores):
        # 计算 Softmax 分数
        exp_scores = np.exp(scores - np.max(scores))
        # 返回归一化分数
        return exp_scores / exp_scores.sum()


if __name__ == '__main__':
    bm25 = BM25Search(["我喜欢编程", "编程很有趣"])
    best_doc, best_score = search = bm25.search("他喜欢编程")  # [1.09433592 0.22790195]