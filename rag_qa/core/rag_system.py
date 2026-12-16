# 本模块用于实现提示词提问的主流程
from langchain_community.chat_models import ChatOpenAI
from openai import OpenAI

from rag_qa.core.query_classifier import QueryClassifier
from base.logger import logger
from base.config import Config
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.strategy_selector import StrategySelector

conf = Config()
class RAGSystem:

    def __init__(self):
        # 1)构建知识分类大模型对象
        model_dir = r"D:\解压\models\bert_results"  # 指定模型目录
        self.classifier = QueryClassifier(model_dir)  # 创建分类器实例

        # 2) 检索策略选择器，首次需要检索时再初始化（避免启动即加载向量模型）
        self.strategy_selector = None

        # 3) 创建大模型
        self.client = OpenAI(
            api_key=conf.DASHSCOPE_API_KEY,
            base_url=conf.DASHSCOPE_BASE_URL
        )
    def generate_answer(self, query, source_filter=None, history=None):
        # 获取历史记录, 拼接为字符串
        if history is None:
            history = []
        else:
            history = history[:5]
        history_context = "\n".join([f"Q:{i['question']}\nA:{i['answer']}" for i in history])
        # 1) 调用大模型将用户的问题分类
        query_category = self.classifier.predict_category(query)
        logger.info(f"问题:{query}的类别: {query_category}")

        # 2) 根据不同分类的问题构建提示词
        # if "通用知识" == query_category:
        if False:
            prompt = RAGPrompts.rag_prompt().format(
                context="通用知识",
                history=history_context,
                question=query,
                phone=conf.CUSTOMER_SERVICE_PHONE
            )
        else:
            # 先做混合检索，查询相关片段
            if self.strategy_selector is None:
                self.strategy_selector = StrategySelector()
            documents = self.strategy_selector.strategy_select(query=query, source_filter=source_filter)

            context = "\n\n".join([doc.page_content for doc in documents])
            prompt = RAGPrompts.rag_prompt().format(
                context=context,
                history=history_context,
                question=query,
                phone=conf.CUSTOMER_SERVICE_PHONE
            )
        logger.info(f"发送大模型的提示词:{prompt}")

        # 3) 调用大模型
        try:
            completion = self.client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {'role': 'system', 'content': '你是一个有用的助手'},
                    {'role': 'user', 'content': prompt}
                ],
                timeout=30,  # 设置 30 秒超时
                stream=True  # 启用流式输出
            )
            # 遍历流式输出的每个 chunk
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    # 逐 token 返回，供前端实时显示
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(e)
            yield f"抱歉，处理您的通用知识问题时出错。请联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}"


if __name__ == '__main__':
    rs = RAGSystem()
    answer = rs.generate_answer(query="Java和Python语言的区别是什么")
    print(answer)