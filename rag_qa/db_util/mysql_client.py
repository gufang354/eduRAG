# 本模块负责mysql数据表的操作
import pymysql
import pandas as pd
from base.config import Config
from base.logger import logger

conf = Config()


class MySQLClient:
    def __init__(self):
        try:
            # 连接 MySQL 数据库
            self.connection = pymysql.connect(
                host=conf.MYSQL_HOST,
                user=conf.MYSQL_USER,
                password=conf.MYSQL_PASSWORD,
                database=conf.MYSQL_DATABASE
            )
            # 创建游标
            self.cursor = self.connection.cursor()
            # 记录连接成功
            logger.info("MySQL 连接成功")
        except pymysql.MySQLError as e:
            # 记录连接失败
            logger.error(f"MySQL 连接失败: {e}")
            raise

    # 创建数据表
    def create_table(self):
        create_table_query1 = '''
            CREATE TABLE IF NOT EXISTS jpkb
            (
                id           INT AUTO_INCREMENT PRIMARY KEY comment '自增主键',
                subject_name VARCHAR(20) comment '学科名称',
                question     VARCHAR(1000) comment '问题',
                answer       VARCHAR(1000) comment '答案'
            ) comment '常见问题表';
        '''
        create_table_query2 = '''
            CREATE TABLE IF NOT EXISTS conversations
            (
                id         INT AUTO_INCREMENT PRIMARY KEY comment '自增主键',
                session_id VARCHAR(36) NOT NULL comment '会话id',
                question   TEXT        NOT NULL comment '问题',
                answer     TEXT        NOT NULL comment '回答',
                timestamp  DATETIME    NOT NULL comment '创建时间',
                INDEX idx_session_id (session_id)
            ) comment '会话历史表'
        '''
        try:
            self.cursor.execute(create_table_query1)
            self.cursor.execute(create_table_query2)
            self.connection.commit()
            logger.info("表创建成功")
        except pymysql.MySQLError as e:
            logger.error(f"表创建失败: {e}")
            raise

    # 插入数据
    def insert_data(self, csv_path):
        try:
            data = pd.read_csv(csv_path)
            for _, row in data.iterrows():
                insert_query = "INSERT INTO jpkb (subject_name, question, answer) VALUES (%s, %s, %s)"
                self.cursor.execute(insert_query, (row['学科名称'], row['问题'], row['答案']))
            self.connection.commit()
            logger.info("数据插入成功")
        except Exception as e:
            logger.error(f"数据插入失败: {e}")
            self.connection.rollback()
            raise

    # 查询所有问题
    def fetch_questions(self):
        # 获取所有问题
        try:
            # 执行查询
            self.cursor.execute("SELECT question FROM jpkb")
            # 获取结果
            results = self.cursor.fetchall()
            # 记录获取成功
            logger.info("成功获取问题")
            # 返回结果
            return results
        except pymysql.MySQLError as e:
            # 记录查询失败
            logger.error(f"查询失败: {e}")
            # 返回空列表
            return []

    # 查询指定问题的答案
    def fetch_answer(self, question):
        # 获取指定问题的答案
        try:
            # 执行查询
            self.cursor.execute("SELECT answer FROM jpkb WHERE question=%s", (question,))
            # 获取结果
            result = self.cursor.fetchone()
            # 返回答案或 None
            return result[0] if result else None
        except pymysql.MySQLError as e:
            # 记录答案获取失败
            logger.error(f"答案获取失败: {e}")
            # 返回 None
            return None

    # 获取会话历史--查询最近的5轮对话
    def fetch_recent_history(self, session_id: str) -> list:
        """获取最近5轮对话历史"""
        try:
            # 执行 SQL 查询，获取最近 5 轮对话
            self.cursor.execute("""
                    SELECT question, answer
                    FROM conversations
                    WHERE session_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                """, (session_id, 5))
            # 将查询结果转换为字典列表
            history = [{"question": row[0], "answer": row[1]} for row in self.cursor.fetchall()]
            # 反转结果，按时间正序返回
            return history[::-1]
        except pymysql.MySQLError as e:
            # 记录查询失败的错误日志
            logger.error(f"获取对话历史失败: {e}")
            # 返回空列表
            return []

    # 获取会话完整历史（用于前端展示，不限轮次）
    def fetch_session_history(self, session_id: str) -> list:
        try:
            self.cursor.execute("""
                SELECT question, answer
                FROM conversations
                WHERE session_id = %s
                ORDER BY id ASC
            """, (session_id,))
            return [{"question": row[0], "answer": row[1]} for row in self.cursor.fetchall()]
        except pymysql.MySQLError as e:
            logger.error(f"获取对话历史失败: {e}")
            return []

    # 获取所有会话列表
    def fetch_sessions(self) -> list:
        try:
            self.cursor.execute("""
                SELECT c.session_id,
                       COUNT(*) AS rounds,
                       MAX(c.timestamp) AS updated_at,
                       (SELECT question FROM conversations
                        WHERE session_id = c.session_id
                        ORDER BY id ASC LIMIT 1) AS first_question
                FROM conversations c
                GROUP BY c.session_id
                ORDER BY updated_at DESC
            """)
            return [
                {
                    "session_id": row[0],
                    "rounds": row[1],
                    "updated_at": row[2].strftime("%Y-%m-%d %H:%M:%S") if row[2] else "",
                    "first_question": row[3]
                }
                for row in self.cursor.fetchall()
            ]
        except pymysql.MySQLError as e:
            logger.error(f"获取会话列表失败: {e}")
            return []

    # 更新会话历史
    def update_session_history(self, session_id: str, question: str, answer: str) -> list:
        """更新会话历史到MySQL"""
        try:
            # 插入新的对话记录
            self.cursor.execute("""
                INSERT INTO conversations (session_id, question, answer, timestamp)
                VALUES (%s, %s, %s, NOW())
            """, (session_id, question, answer))
            # 获取更新后的对话历史
            history = self.fetch_recent_history(session_id)
            # 提交事务
            self.connection.commit()
            # 记录更新成功的日志
            logger.info(f"会话 {session_id} 历史更新成功")
            # 返回更新后的历史
            return history
        except pymysql.MySQLError as e:
            # 记录数据库操作失败的错误日志
            logger.error(f"更新会话历史失败: {e}")
            # 回滚事务
            self.connection.rollback()
            # 抛出异常
            raise
        except Exception as e:
            # 记录意外错误的日志
            logger.error(f"更新会话历史意外错误: {e}")
            # 回滚事务
            self.connection.rollback()
            # 抛出异常
            raise

    # 清除会话历史
    def clear_session_history(self, session_id: str) -> bool:
        """清除指定会话历史"""
        try:
            # 删除指定 session_id 的所有对话记录
            self.cursor.execute("""
                DELETE FROM conversations
                WHERE session_id = %s
            """, (session_id,))
            # 提交事务
            self.connection.commit()
            # 记录清除成功的日志
            logger.info(f"会话 {session_id} 历史已清除")
            # 返回 True 表示成功
            return True
        except pymysql.MySQLError as e:
            # 记录清除失败的错误日志
            logger.error(f"清除会话历史失败: {e}")
            # 回滚事务
            self.connection.rollback()
            # 返回 False 表示失败
            return False

    # 关闭数据库连接
    def close(self):
        try:
            # 关闭连接
            self.connection.close()
            # 记录关闭成功
            logger.info("MySQL 连接已关闭")
        except pymysql.MySQLError as e:
            # 记录关闭失败
            logger.error(f"关闭连接失败: {e}")


if __name__ == '__main__':
    mysql_client = MySQLClient()
    mysql_client.create_table()
    mysql_client.insert_data('../../data/JP学科知识问答.csv')
