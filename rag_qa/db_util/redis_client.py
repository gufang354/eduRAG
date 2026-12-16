# 本目录负责redis的操作
import json
import time

import redis

from base.config import Config
from base.logger import logger

conf = Config()

# Redis 不可用时熔断时长(秒)，期间直接跳过 Redis 避免每次查询超时等待
REDIS_COOLDOWN_SECONDS = 60


class RedisClient:

    # 连接 Redis
    def __init__(self):
        self._unavailable_until = 0.0
        self.client = redis.StrictRedis(
            host=conf.REDIS_HOST,
            port=conf.REDIS_PORT,
            password=conf.REDIS_PASSWORD,
            db=conf.REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1
        )
        try:
            self.client.ping()
            logger.info("Redis 连接成功")
        except redis.RedisError as e:
            self._mark_unavailable(f"Redis 连接失败，{REDIS_COOLDOWN_SECONDS} 秒内跳过 Redis 缓存: {e}")

    def _is_available(self):
        return time.time() >= self._unavailable_until

    def _mark_unavailable(self, message):
        self._unavailable_until = time.time() + REDIS_COOLDOWN_SECONDS
        logger.error(message)

    # 存储数据到 Redis
    def set_data(self, key, value):
        if not self._is_available():
            return
        try:
            # 存储 JSON 数据
            self.client.set(key, value)
            # 记录存储成功
            logger.info(f"存储数据到 Redis: {key}")
        except redis.RedisError as e:
            # 记录存储失败
            self._mark_unavailable(f"Redis 存储失败，{REDIS_COOLDOWN_SECONDS} 秒内跳过 Redis 缓存: {e}")

    # 从 Redis 获取数据
    def get_data(self, key):
        if not self._is_available():
            return None
        try:
            # 获取数据
            data = self.client.get(key)
            # 返回解析后的 JSON 数据或 None
            return data if data else None
        except redis.RedisError as e:
            # 记录获取失败
            self._mark_unavailable(f"Redis 获取失败，{REDIS_COOLDOWN_SECONDS} 秒内跳过 Redis 缓存: {e}")
            # 返回 None
            return None

    # 获取查询的缓存答案
    def get_answer(self, query):
        if not self._is_available():
            return None
        try:
            # 从 Redis 获取答案
            answer = self.client.get(f"answer:{query}")
            if answer:
                # 记录获取成功
                logger.info(f"从 Redis 获取答案: {query}")
                # 返回答案
                return answer
            # 返回 None
            return None
        except redis.RedisError as e:
            # 记录查询失败
            self._mark_unavailable(f"Redis 查询失败，{REDIS_COOLDOWN_SECONDS} 秒内跳过 Redis 缓存: {e}")
            # 返回 None
            return None


if __name__ == '__main__':
    redcli = RedisClient()
    print(redcli)
