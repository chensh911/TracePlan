import re
from qwen_agent.llm.schema import Message, FUNCTION, FunctionCall
import json
import ast

CHUNK_SIZE = 10000

class MessageManager:

    def __init__(self, llm, system_message, lang: str = "zh"):
        self.llm_agent = llm
        self.lang = lang
        self.memory = []
        self.message_len = 0
        self.raw_message_len = 0
        self.system_message = system_message

    def _get_functions(self):
        return [func.function for func in self.llm_agent.function_map.values()]

    def _call(self, prompt, use_functions: bool = False, system_message: bool = False):
        functions = self._get_functions() if use_functions else None

        messages = []

        if system_message:
            messages.append(Message(role="system", content=self.system_message))

        messages.append(Message(role="user", content=prompt))

        out = self.llm_agent._call_llm(
            messages=messages,
            functions=functions,
            stream=False,
        )
        if len(out[-1].content)!= 0:
            text = re.sub(
                r"<think>.*?</think>",
                "",
                out[-1].content,
                flags=re.DOTALL,
            ).strip()
        else:
            fc = out[-1].function_call
            text = f"{fc.name}\n{fc.arguments}"

        return text

    def update_memory(self, messages):
        new_message_len = len(messages) - self.message_len
        new_message = messages[-new_message_len:]

        prompt = f"""
请根据以下工具调用过程，用一句话简洁记录操作和结果，保留工具名、参数，并简要描述运行结果，确保描述内容包含需要的全部内容。如果调用成功，简要说明结果；如果失败，把错误完整摘抄。

工具调用：
{new_message}

输出格式：
“调用了<工具名>，参数：<参数>，结果：<简要描述>。”
"""
        step = self._call(prompt, use_functions=False)
        print(step)
        self.memory.append(step)

    def update_messages(self, query, messages):
        memory_text = "\n".join(
            [f"步骤{i+1}:{m}" for i, m in enumerate(self.memory)]
        )
        print(memory_text)
        prompt = f"""
当前问题：{query}

步骤记录：
{memory_text}

请判断是否存在可以合并的连续步骤。仅当这些步骤调用的函数名完全相同时才允许合并（必须是同一个函数，不是相似操作），且这些步骤属于重复尝试、参数微调或未产生新的有效信息。若存在可合并区间，输出 merge:起始编号-结束编号；否则输出 none。
"""
        ops = self._call(prompt, use_functions=False, system_message=True)
        print(ops)
        self.apply_merge(messages, ops, query)
        return messages

    def merge_step(self, messages, start, end, query):
        start_idx = 2 + (start - 1)
        end_idx = 2 + (end - 1)

        if start_idx < 2 or end_idx >= len(messages) or start > end:
            return

        # ---------- messages 合并 ----------
        message_text = "\n\n".join(
            [messages[i].content for i in range(start_idx, end_idx + 1) if getattr(messages[i], "content", None)]
        )

        msg_prompt = f"""当前问题：{query}

下面是一些函数调用记录（含调用和结果）。

请对这些记录进行筛选与合并，只保留对当前问题仍然有用的信息，并压缩为一条记录。判断标准是：该信息是否对回答当前问题有直接帮助，或提供了关键数据、结论或有效线索；如果某些步骤只是中间尝试、重复调用、错误结果，或其信息已被后续步骤覆盖或替代，则可以删除。

对于同一类操作，如果后续步骤已经得到更有效或更完整的结果，应优先保留后者；如果所有尝试均未成功，则保留最能说明问题的错误信息（例如关键报错原因）。

保留内容时尽量摘取原文中的关键信息（如实体、结论、数据或错误信息），可以适度简化，但不要改变原意。

输出格式：
函数调用:<函数调用>
调用结果:<关键原文摘抄或关键信息总结>

原始记录：
{message_text}
    """

        merged_message = self._call(msg_prompt, use_functions=True, system_message=True).strip()

        # ---------- memory 合并 ----------
        memory_slice = self.memory[start - 1:end]
        memory_text = "\n".join(memory_slice) if memory_slice else ""

        mem_prompt = f"""当前问题：{query}

    下面是若干历史工具调用记录：
    {memory_text}

    请结合当前问题，将这些记录进行压缩合并，只保留仍然有价值的信息。

    输出必须合并为一条记录，格式为：

    调用了<工具名>，参数：<参数>，结果：<简要描述>。

    不要解释。

    {memory_text}
    """

        merged_memory = self._call(mem_prompt, use_functions=True).strip()

        # ---------- 更新 messages ----------
        print(merged_message)
        messages[start_idx].content = merged_message
        del messages[start_idx + 1:end_idx + 1]

        # ---------- 更新 memory ----------
        self.memory[start - 1:end] = [merged_memory]

    def apply_merge(self, messages, ops, query):
        if not ops or ops.strip() == "none":
            return

        if "merge" not in ops:
            return

        ranges = re.findall(r"(\d+)\s*-\s*(\d+)", ops)
        ranges = [(int(s), int(e)) for s, e in ranges]

        # 倒序处理，避免索引变化
        ranges.sort(reverse=True)

        for start, end in ranges:
            if start >= end:
                continue
            self.merge_step(messages, start, end, query)

        print(f"合并后长度：{len(messages)}")



    def generate_plan(self, query):
        if len(self.memory) != 0:
            memory_text = "\n".join(
            [f"{i+1}:{m}" for i, m in enumerate(self.memory)]
        )
        else:
            memory_text = "无历史步骤"

        prompt = f"""
任务：
{query}

历史步骤：
{memory_text}

要求：
请基于历史步骤进行分析，并生成下一步行动。你的输出必须是一整段连续文本（不要分点）。如果需要调用函数，请在文本中明确说明要调用的函数名称及其参数；如果判断下一步不需要调用函数，请输出：“基于已知内容，从（问题相关的核心角度）进行总结”。在做出决策前，需要判断新的调用是否能够带来新的信息，如果只是对同一数据或同一目标进行重复检索（即使参数有所变化），则视为重复调用，禁止继续调用，应直接进入总结阶段；同一函数仅允许在参数修正后重试一次，不得连续多次调用相同或本质相同的函数。
"""
        return self._call(prompt, use_functions=True, system_message=True)
    
    def generate_function_call(self, query, plan):
        if len(self.memory) != 0:
            memory_text = "\n".join(
                [f"{i+1}:{m}" for i, m in enumerate(self.memory)]
            )
        else:
            memory_text = "无历史步骤"

        prompt = f"""
    任务：
    {query}

    历史步骤：
    {memory_text}

    当前计划：
    {plan}

    要求：
    请结合任务、历史步骤和当前计划判断下一步是否需要调用函数。如果需要调用函数，请直接输出两行内容：第一行是函数名，第二行是参数 JSON；如果不需要调用函数，则直接输出 none。输出中不要包含任何解释、说明或其他多余内容。
    """
        return self._call(prompt, use_functions=True, system_message=True)


    def process(self, query, messages):
        print(f"输入长度：{str(len(messages))}")
        self.raw_message_len += 1
        if len(messages) > 2:
            self.update_memory(messages)
            messages = self.update_messages(query, messages)
        self.message_len = len(messages)
        max_retry = 3

        for i in range(max_retry):
            # plan = self.generate_plan(query)
            plan = ''
            print(f"更新后的plan:{plan}")
            function_call = self.generate_function_call(query, plan)
            print(f"更新后的function_call(第{i+1}次):{function_call}")

            if 'none' in function_call:
                msg = Message(role='assistant', content=plan)
                messages.append(msg)
                break

    
            try:
                
                lines = function_call.strip().split("\n")
                func_name = lines[-2].strip()
                args = lines[-1].strip()
                msg = Message(role="assistant", content="", function_call=FunctionCall(name=func_name, arguments=args))

                break  
            except Exception:
                if i == max_retry - 1:
                    raise ValueError(f"解析失败(重试{max_retry}次): {function_call}")
                continue

        
        return messages, [msg]


    
    def get_tool_result_summary(self, query, tool_name, tool_args, tool_result):
        content = str(tool_result)

        function_call = f"{tool_name}({tool_args})"

        template = """
    你正在整理一个 agent 的 memory。只保留 <section> 中对当前问题或函数调用有用的内容。只保留以下两类信息：一是具体内容的细节信息；二是中间函数调用的结果、返回值或存储位置。优先直接摘抄原文句子或片段，不要改写、总结或扩展。删除无关内容和中间过程。最终只输出整理后的 memory，每条信息保持一句一句话的形式，不要输出任何解释、分析或额外信息。
    <problem>
    {query}
    </problem>

    <function_call>
    {function_call}
    </function_call>

    <section>
    {chunk}
    </section>
    请直接输出整理结果：
        """

        prompt = template.format(
            query=query,
            function_call=function_call,
            chunk=content,
        )

        result = self._call(prompt, use_functions=True)
        print(result)

        return result