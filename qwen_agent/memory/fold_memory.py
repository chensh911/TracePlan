import json
import re
from typing import Dict, List, Optional

from qwen_agent.llm.schema import Message, USER
from qwen_agent.utils.output_beautify import typewriter_print
from colorama import Fore, Style


class ListMemory:
    """
    通用、可折叠的长期 Memory（List[str]）

    不变量：
    - memory: List[str]
    - extract -> List[str]
    - fold -> List[Dict]
    - apply -> 消费 List[Dict]
    """

    def __init__(self, llm_agent, lang: str = "zh"):
        self.llm_agent = llm_agent
        self.lang = lang
        self.memory: List[str] = []

    # =========================
    # Public API
    # =========================

    def get(self) -> str:
        if not self.memory:
            return ""
        return "\n".join(f"- {m}" for m in self.memory)

    def update(self, query: str, text: str) -> None:
        if not text or not text.strip():
            return

        extracted = self._extract_relevant_info(query, text)
        if not extracted:
            return

        fold_results = self._fold_memory(extracted)
        if not fold_results:
            return

        self._apply_fold_result(fold_results)

    # =========================
    # Step 1: Extract
    # =========================

    def _extract_relevant_info(self, query: str, text: str) -> List[str]:
        prompt = self._build_extract_prompt(query, text)

        messages = [Message(role=USER, content=prompt)]
        out = self.llm_agent._call_llm(
            messages=messages,
            functions=None,
            stream=False,
        )

        print(f"\n{Fore.CYAN + Style.BRIGHT}智能体抽取记忆:{Style.RESET_ALL}")
        typewriter_print(out, "")

        if not out:
            return []

        try:
            content = re.sub(r"<think>.*?</think>", "", out[-1].content, flags=re.DOTALL)
            result = json.loads(content)
            return result if isinstance(result, list) else []
        except Exception:
            return []

    def _build_extract_prompt(self, query: str, text: str) -> str:
        if self.lang == "en":
            return f"""
You are a long-term memory construction module. Your task is to extract reusable, high-value information for future conversations.

User query:
{query}

Text:
{text}

Only extract information that is stable, reusable, and useful beyond the current turn. Do not store reasoning traces or speculative analysis.

Output only a JSON array. Each item must be a complete memory string. If nothing is worth storing, output [].

Example:
["Memory item 1", "Memory item 2"]
"""
        else:
            return f"""
你是一个长期记忆构建模块，负责提取未来可复用的高价值信息。

当前用户问题：
{query}

本轮输出文本：
{text}

只提取稳定、可复用、脱离当前对话仍有意义的信息，不要记录推理过程或思考草稿。

只输出 JSON 数组，每一项是完整的记忆字符串。如无内容，输出 []。

示例：
["记忆1", "记忆2"]
"""

    # =========================
    # Step 2: Fold
    # =========================

    def _fold_memory(self, new_items: List[str]) -> Optional[List[Dict]]:
        prompt = self._build_fold_prompt(new_items)

        messages = [Message(role=USER, content=prompt)]
        out = self.llm_agent._call_llm(
            messages=messages,
            functions=None,
            stream=False,
        )

        print(f"\n{Fore.CYAN + Style.BRIGHT}智能体折叠记忆:{Style.RESET_ALL}")
        typewriter_print(out, "")

        if not out:
            return None

        try:
            content = re.sub(r"<think>.*?</think>", "", out[-1].content, flags=re.DOTALL)
            result = json.loads(content)
            return result if isinstance(result, list) else None
        except Exception:
            return None

    def _build_fold_prompt(self, new_items: List[str]) -> str:
        if self.lang == "en":
            return f"""
You are a long-term memory folding module.

Existing memory with indices:
{self._indexed_memory()}

New memory items:
{new_items}

Process each new item independently. Each new item must produce exactly one result object. The output array length must equal the number of new items and preserve order.

If a new item is fully covered by one or more existing memory items together, list those indices in range and copy an equivalent existing memory verbatim as summary. Do not rewrite.

If partially overlapping, fold into an updated summary. If independent, use an empty range. Multiple empty ranges are allowed.

Output only a JSON array of objects in this format:
{{"range": [...], "summary": "..."}}

Example:
[
  {{"range": [2, 3], "summary": "Existing memory copied verbatim"}},
  {{"range": [], "summary": "New independent memory"}}
]
"""
        else:
            return f"""
你是一个长期记忆折叠模块。

已有记忆（带索引）：
{self._indexed_memory()}

新抽取的记忆：
{new_items}

逐条处理每一条新记忆，每条必须且只生成一个结果对象，输出顺序必须与 new_items 一致。

如果新记忆被一条或多条已有记忆组合后完整覆盖，则在 range 中列出对应索引，并直接照抄等价的已有记忆作为 summary，不得改写。

如果部分重叠，则折叠生成更新后的 summary。如果完全独立，则 range 为空数组。允许多个空 range。

只输出 JSON 数组，元素格式如下：
{{"range": [...], "summary": "..."}}

示例：
[
  {{"range": [2, 3], "summary": "已有记忆原文"}},
  {{"range": [], "summary": "新的独立长期记忆"}}
]
"""

    # =========================
    # Step 3: Apply
    # =========================

    def _apply_fold_result(self, fold_results: List[Dict]) -> None:
        if not fold_results:
            return

        indices_to_remove = set()
        for ft in fold_results:
            for idx in ft.get("range", []):
                if isinstance(idx, int):
                    indices_to_remove.add(idx)

        for idx in sorted(indices_to_remove, reverse=True):
            if 0 <= idx < len(self.memory):
                self.memory.pop(idx)

        for ft in fold_results:
            summary = ft.get("summary")
            if isinstance(summary, str):
                summary = summary.strip()
                if summary:
                    self.memory.append(summary)

    # =========================
    # Utils
    # =========================

    def _indexed_memory(self) -> str:
        if not self.memory:
            return "(empty)"
        return "\n".join(f"[{i}] {m}" for i, m in enumerate(self.memory))
