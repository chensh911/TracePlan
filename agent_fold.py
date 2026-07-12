import copy
from typing import Dict, Iterator, List, Literal, Optional, Union

from qwen_agent import Agent
from qwen_agent.llm.schema import Message, FUNCTION
from qwen_agent.tools import BaseTool
from qwen_agent.memory import Memory
from qwen_agent.utils.utils import extract_files_from_messages
from config import MAX_LLM_CALL_PER_RUN

from qwen_agent.memory.manage_fold import MessageManager


class SocialMediaAgent(Agent):

    def __init__(self,
                 llm: Optional[dict],
                 function_list: Optional[List[Union[str, Dict, BaseTool]]] = None,
                 system_message: Optional[str] = '',
                 task_system_message: Optional[str] = '',
                 name: Optional[str] = None,
                 description: Optional[str] = None,
                 files: Optional[List[str]] = None,
                 lang: Literal["zh", "en"] = "zh",
                 **kwargs):

        super().__init__(
            function_list=function_list,
            llm=llm,
            system_message=task_system_message,
            name=name,
            description=description
        )

        self.mem = Memory(llm=llm, files=files, **kwargs)
        self.manager = MessageManager(llm=self, system_message=system_message)

    def _run(self,
             messages: List[Message],
             lang: Literal['en', 'zh'] = 'zh',
             **kwargs) -> Iterator[List[Message]]:

        messages = copy.deepcopy(messages)
        num_llm_calls_available = MAX_LLM_CALL_PER_RUN
        response = []

        query = messages[-1].content

        while True and num_llm_calls_available > 0:
            num_llm_calls_available -= 1
            messages, output = self.manager.process(query, messages)

            if output:
                response.extend(output)
                # messages.extend(output)
                yield response
                used_any_tool = False
                for out in output:
                    for use_tool, tool_name, tool_args, _ in self._detect_tool(out):
                        if use_tool:
                            tool_result = self._call_tool(
                                tool_name,
                                tool_args,
                                messages=messages,
                                **kwargs
                            )
                            MAX_LEN = 20000  # 自己控制

                            if len(tool_result) > MAX_LEN:
                                tool_result = tool_result[:MAX_LEN]
                            
                            # messages.extend(output)
                            
                            # fn_msg = Message(
                            #     role=FUNCTION,
                            #     name=tool_name,
                            #     content=tool_result,
                            # )

                            fn_msg = Message(
                                role=FUNCTION,
                                name=tool_name,
                                content=f"函数调用:{tool_name}({tool_args})\n调用结果:" + tool_result,
                            )

                            messages.append(fn_msg)
                            response.append(fn_msg)
                            yield response

                            used_any_tool = True

            if not used_any_tool:
                output = self._call_llm(
                    messages=messages,
                    # functions=[func.function for func in self.function_map.values()],
                    stream=False
                )
                response.extend(output)
                messages.extend(output)
                break

        yield response

    def _call_tool(self,
                   tool_name: str,
                   tool_args: Union[str, dict] = '{}',
                   **kwargs) -> str:

        if tool_name not in self.function_map:
            return f'Tool {tool_name} does not exists.'

        if "data_folder" in self.function_map:
            kwargs["data_folder"] = self.function_map["data_folder"]

        if self.function_map[tool_name].file_access:
            assert 'messages' in kwargs

            files = extract_files_from_messages(
                kwargs['messages'],
                include_images=True
            ) + self.mem.system_files

            return super()._call_tool(
                tool_name,
                tool_args,
                files=files,
                **kwargs
            )
        else:
            return super()._call_tool(
                tool_name,
                tool_args,
                **kwargs
            )