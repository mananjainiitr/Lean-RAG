import json
import re
import subprocess
import threading
import time
import asyncio
import jieba
import os
import numpy as np
from openai import OpenAI
import requests
import tiktoken
import yaml
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types


class _FallbackTokenizer:
    def encode(self, text: str):
        # Rough token approximation when tiktoken can't download encodings.
        return str(text).split()

    def decode(self, tokens):
        return " ".join([str(t) for t in tokens])


try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    tokenizer = _FallbackTokenizer()
TOTAL_TOKEN_COST = 0
TOTAL_API_CALL_COST = 0
def truncate_text(text, max_tokens=4096):
    tokens = tokenizer.encode(text)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    truncated_text = tokenizer.decode(tokens)
    return truncated_text
def create_if_not_exist(path):
    if not os.path.exists(path):  # 如果目录不存在，递归创建该目录
        os.makedirs(path, exist_ok=True)

def dicts_almost_equal(dict1, dict2, tolerance=1e-6):
    # 比较字典时允许浮动误差
    if dict1.keys() != dict2.keys():
        return False
    for key in dict1:
        value1 = dict1[key]
        value2 = dict2[key]

        # 如果值是列表，逐个元素比较
        if isinstance(value1, list) and isinstance(value2, list):
            if len(value1) != len(value2):
                return False
            for v1, v2 in zip(value1, value2):
                if isinstance(v1, float) and isinstance(v2, float):
                    if abs(v1 - v2) > tolerance:  # 浮动容差
                        return False
                elif v1 != v2:
                    return False
        # 如果值是浮点数，直接比较
        elif isinstance(value1, float) and isinstance(value2, float):
            if abs(value1 - value2) > tolerance:  # 浮动容差
                return False
        # 其他类型的值直接比较
        elif value1 != value2:
            return False
    return True


def custom_lower_fast(s):
    """中英文兼容的小写转换"""
    return s.lower() if s.isascii() else s  # 中文保持原样


def is_word_boundary(text, start, end):
    """自适应中英文词边界检测"""
    # 判断文本是否包含中文（包括扩展CJK字符）
    has_chinese = re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]", text)

    if has_chinese:
        # 中文模式：使用jieba分词检测词边界
        words = list(jieba.cut(text))
        current_pos = 0
        boundaries = set()

        # 构建词边界集合
        for word in words:
            boundaries.add(current_pos)  # 词开始位置
            boundaries.add(current_pos + len(word))  # 词结束位置
            current_pos += len(word)

        # 检查输入位置是否在分词边界上
        return start in boundaries or end in boundaries
    else:
        # 英文模式：使用正则表达式检测单词边界
        word_chars = r"\w"  # 仅字母、数字、下划线

        # 前字符检查
        prev_is_word = False
        if start > 0:
            prev_char = text[start - 1]
            prev_is_word = re.match(f"[{word_chars}]", prev_char, re.UNICODE)

        # 后字符检查
        next_is_word = False
        if end < len(text):
            next_char = text[end]
            next_is_word = re.match(f"[{word_chars}]", next_char, re.UNICODE)

        return not prev_is_word and not next_is_word


def read_jsonl(file_path):
    """
    读取jsonl文件，并返回包含每行JSON对象的列表。
    
    :param file_path: .jsonl文件的路径
    :return: 包含每行JSON对象的列表
    """
    data = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 去除空行
                if line.strip():
                    json_obj = json.loads(line.strip())  # 解析每一行的JSON对象
                    data.append(json_obj)
        return data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def write_jsonl(data, path, mode="a",encoding='utf-8'):
    with open(path, mode, encoding=encoding) as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
def write_jsonl_force(data, path, mode="w+",encoding='utf-8'):
    with open(path, mode, encoding=encoding) as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
def check_test(entities):## 初期用于检测是否有边界错误
    e_l=[]
    for layer in entities:
        temp_e=[]
        if type(layer) != list:
            temp_e.append(layer['entity_name'])
            e_l.append(temp_e)
            continue
        for item in layer:
            temp_e.append(item['entity_name'])
        e_l.append(temp_e)
        
    for index,layer in enumerate(entities):
        if type(layer) != list or len(layer) == 1:
            break
        for item in layer:
            if item['parent'] not in e_l[index+1]:
                print(item['entity_name'],item['parent'])
                
class InstanceManager:
    def __init__(self, url,ports, gpus, generate_model,startup_delay=30):
        self.ports = ports
        self.gpus = gpus
        self.base_url=url
        self.instances = []
        self.lock = threading.Lock()
        self.current_instance = 0  # 用于轮询策略
        self.generate_model=generate_model
        self.TOTAL_TOKEN_COST = 0
        self.TOTAL_API_CALL_COST = 0
        for port, gpu in zip(self.ports, self.gpus):
            self.instances.append({"port": port, "load": 0})
    def reset_token_cost(self):
        """重置总的token消耗和API调用次数"""
        self.TOTAL_TOKEN_COST = 0
        self.TOTAL_API_CALL_COST = 0
    def get_tokens_cosumption(self):
        
        return self.TOTAL_TOKEN_COST, self.TOTAL_API_CALL_COST
        
        # time.sleep(startup_delay)  # 等待所有实例启动
    

        

    def get_available_instance(self):
        """使用轮询策略获取一个可用的实例"""
        with self.lock:
            instance = self.instances[self.current_instance]
            self.current_instance = (self.current_instance + 1) % len(self.instances)
            return instance["port"]  # 返回端口

    def generate_text(self, prompt,system_prompt=None, history_messages=[], **kwargs):
        """发送请求到选择的实例"""
        port = self.get_available_instance()
        base_url = f"{self.base_url}:{port}/v1"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Get the cached response if having-------------------
       
        if len(history_messages)>1:
            history_messages[0]['content'] = truncate_text(history_messages[0]['content'], max_tokens=3000)
            history_messages[1]['content'] = truncate_text(history_messages[1]['content'], max_tokens=25000)
        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        try:
            cur_token_cost = len(tokenizer.encode(messages[0]['content']))
            if cur_token_cost>31000:
                cur_token_cost = 31000
                messages[0]['content'] = truncate_text(messages[0]['content'], max_tokens=31000)
            
            # logging api call cost
            self.TOTAL_API_CALL_COST += 1
            response = requests.post(
            f"{base_url}/chat/completions",
            json={
                "model": self.generate_model,
                "messages": messages,
                **kwargs,
                "chat_template_kwargs": {"enable_thinking": False}
            },
            timeout=240
        )
            response.raise_for_status()
            res=json.loads(response.content)
            self.TOTAL_TOKEN_COST += res["usage"]["prompt_tokens"]
            response_message = res["choices"][0]["message"]['content']#对结果进行后处理
        except Exception as e:
            print(f"Retry for Error: {e}")
            response = ""    
            response_message=""
        
        
        
        return response_message
    async def generate_text_asy(self, prompt,system_prompt=None, history_messages=[], **kwargs):
        """发送请求到选择的实例"""
        port = self.get_available_instance()
        base_url = f"{self.base_url}:{port}/v1"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Get the cached response if having-------------------
       
        if len(history_messages)>1:
            history_messages[0]['content'] = truncate_text(history_messages[0]['content'], max_tokens=3000)
            history_messages[1]['content'] = truncate_text(history_messages[1]['content'], max_tokens=25000)
        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        try:
            cur_token_cost = len(tokenizer.encode(messages[0]['content']))
            if cur_token_cost>31000:
                cur_token_cost = 31000
                messages[0]['content'] = truncate_text(messages[0]['content'], max_tokens=31000)
            
            # logging api call cost
            self.TOTAL_API_CALL_COST += 1
            response = requests.post(
            f"{base_url}/chat/completions",
            json={
                "model": self.generate_model,
                "messages": messages,
                **kwargs,
                "chat_template_kwargs": {"enable_thinking": False}
            },
            timeout=240
        )
            response.raise_for_status()
            res=json.loads(response.content)
            self.TOTAL_TOKEN_COST += res["usage"]["prompt_tokens"]
            response_message = res["choices"][0]["message"]['content']#对结果进行后处理
        except Exception as e:
            print(f"Retry for Error: {e}")
            response = ""    
            response_message=""
        
        
        
        return response_message

def _gemini_role_from_openai_role(role: str) -> str:
    # Gemini contents roles are typically 'user' and 'model'
    if role == "assistant":
        return "model"
    if role == "system":
        # system handled separately via system_instruction
        return "user"
    return "user"


def _gemini_contents_from_history(history_messages: list[dict[str, Any]]) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in history_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if content is None:
            content = ""
        # Skip system messages here; caller maps to system_instruction
        if role == "system":
            continue
        contents.append(
            types.Content(
                role=_gemini_role_from_openai_role(role),
                parts=[types.Part.from_text(text=str(content))],
            )
        )
    return contents


class GeminiManager:
    """
    Drop-in replacement for InstanceManager's generate_text / generate_text_asy.
    Uses Google Gen AI SDK (Gemini Developer API) and returns plain text.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash-lite",
        api_key_env: str = "GEMINI_API_KEY",
        max_retries: int = 5,
        initial_retry_delay_s: float = 1.0,
    ):
        load_dotenv()
        api_key = os.getenv(api_key_env) or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"Missing Gemini API key. Set {api_key_env} (or GEMINI_API_KEY/GOOGLE_API_KEY) in environment or .env"
            )
        self.model = model
        self.client = genai.Client(api_key=api_key)
        self.max_retries = max_retries
        self.initial_retry_delay_s = initial_retry_delay_s
        self.TOTAL_TOKEN_COST = 0
        self.TOTAL_API_CALL_COST = 0

    def reset_token_cost(self):
        self.TOTAL_TOKEN_COST = 0
        self.TOTAL_API_CALL_COST = 0

    def get_tokens_cosumption(self):
        return self.TOTAL_TOKEN_COST, self.TOTAL_API_CALL_COST

    def _update_usage(self, response: Any):
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return
        # usage_metadata fields vary by API surface; handle common ones
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        if prompt_tokens is None:
            prompt_tokens = getattr(usage, "promptTokenCount", None)
        if isinstance(prompt_tokens, int):
            self.TOTAL_TOKEN_COST += prompt_tokens

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[list[dict[str, Any]]] = None,
        **kwargs,
    ) -> str:
        history_messages = history_messages or []

        response_mime_type: Optional[str] = None
        response_format = kwargs.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            response_mime_type = "application/json"

        config = types.GenerateContentConfig(
            system_instruction=system_prompt if system_prompt else None,
            temperature=kwargs.get("temperature", 0.0),
            max_output_tokens=kwargs.get("max_tokens", kwargs.get("max_output_tokens", 4096)),
            response_mime_type=response_mime_type,
        )

        contents = _gemini_contents_from_history(history_messages)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(prompt))]))

        self.TOTAL_API_CALL_COST += 1
        delay = self.initial_retry_delay_s
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                self._update_usage(resp)
                return (resp.text or "").strip()
            except Exception as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise
        raise last_err  # pragma: no cover

    async def generate_text_asy(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[list[dict[str, Any]]] = None,
        **kwargs,
    ) -> str:
        history_messages = history_messages or []

        response_mime_type: Optional[str] = None
        response_format = kwargs.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            response_mime_type = "application/json"

        config = types.GenerateContentConfig(
            system_instruction=system_prompt if system_prompt else None,
            temperature=kwargs.get("temperature", 0.0),
            max_output_tokens=kwargs.get("max_tokens", kwargs.get("max_output_tokens", 4096)),
            response_mime_type=response_mime_type,
        )

        contents = _gemini_contents_from_history(history_messages)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(prompt))]))

        self.TOTAL_API_CALL_COST += 1
        delay = self.initial_retry_delay_s
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = await self.client.aio.models.generate_content(model=self.model, contents=contents, config=config)
                self._update_usage(resp)
                return (resp.text or "").strip()
            except Exception as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise
        raise last_err  # pragma: no cover

