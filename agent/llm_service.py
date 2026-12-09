
import os
import time
import random
import logging
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    timeout=30.0,
    max_retries=0
)

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

MAX_ATTEMPTS = 3


class LLMService:

    def __init__(self, client, model):
        self.client = client
        self.model = model

    # 判断是否是账户额度不足
    @staticmethod
    def is_quota_error(exc):
        body = getattr(exc, "body", None)

        if isinstance(body, dict):
            error_info = body.get("error", body)

            if isinstance(error_info, dict):
                code = error_info.get("code")

                return code in {
                    "insufficient_quota",
                    "billing_hard_limit_reached"
                }

        return False

    # 计算重试等待时间
    @staticmethod
    def get_retry_delay(exc, attempt):

        retry_after = None
        response = getattr(exc, "response", None)

        if response is not None:
            value = response.headers.get("retry-after")

            if value:
                try:
                    retry_after = float(value)
                except ValueError:
                    pass

        backoff = min(2 ** attempt, 8)

        if retry_after is not None:
            return max(retry_after, backoff)

        return backoff + random.uniform(0, 0.5)

    # 统一重试等待
    def wait_before_retry(self, exc, attempt):

        delay = self.get_retry_delay(exc, attempt)

        logging.warning(
            "模型调用失败，准备第 %s 次重试，等待 %.2f 秒，原因：%s",
            attempt + 2,
            delay,
            type(exc).__name__
        )

        time.sleep(delay)

    # 核心模型调用
    def chat(self, messages, temperature=0.2, max_tokens=1000):

        start_time = time.perf_counter()

        for attempt in range(MAX_ATTEMPTS):

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )

                answer = response.choices[0].message.content or ""

                # Token 使用统计
                usage = response.usage

                prompt_tokens = (
                    usage.prompt_tokens if usage else None
                )

                completion_tokens = (
                    usage.completion_tokens if usage else None
                )

                total_tokens = (
                    usage.total_tokens if usage else None
                )

                latency = time.perf_counter() - start_time

                logging.info(
                    "模型调用成功 | model=%s | input=%s | output=%s | total=%s | latency=%.2fs | request_id=%s",
                    self.model,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    latency,
                    getattr(response, "_request_id", None)
                )

                return {
                    "answer": answer,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    },
                    "latency": round(latency, 3)
                }

            # 429：限流或额度不足
            except openai.RateLimitError as exc:

                if self.is_quota_error(exc):
                    logging.error("账户额度不足，停止重试")
                    raise

                if attempt == MAX_ATTEMPTS - 1:
                    logging.exception("达到最大重试次数")
                    raise

                self.wait_before_retry(exc, attempt)

            # 超时
            except openai.APITimeoutError as exc:

                if attempt == MAX_ATTEMPTS - 1:
                    logging.exception("模型调用超时，达到最大重试次数")
                    raise

                self.wait_before_retry(exc, attempt)

            # 网络连接失败
            except openai.APIConnectionError as exc:

                if attempt == MAX_ATTEMPTS - 1:
                    logging.exception("网络连接失败，达到最大重试次数")
                    raise

                self.wait_before_retry(exc, attempt)

            # 模型服务端异常
            except openai.InternalServerError as exc:

                if attempt == MAX_ATTEMPTS - 1:
                    logging.exception("模型服务异常，达到最大重试次数")
                    raise

                self.wait_before_retry(exc, attempt)

            # 其他 HTTP 错误，不盲目重试
            except openai.APIStatusError as exc:

                logging.error(
                    "模型 API 错误 | status=%s | request_id=%s",
                    exc.status_code,
                    exc.request_id
                )
                raise


# 创建统一服务实例
llm_service = LLMService(
    client=client,
    model=os.environ["LLM_MODEL"]
)


if __name__ == "__main__":

    messages = [
        {
            "role": "system",
            "content": "你是一名 Kubernetes 技术专家。"
        },
        {
            "role": "user",
            "content": "解释一下 Pod Pending 的常见原因。"
        }
    ]

    result = llm_service.chat(messages)

    print("\n模型回答：")
    print(result["answer"])

    print("\nToken 使用情况：")
    print(result["usage"])

    print("\n响应耗时：")
    print(result["latency"], "秒")
