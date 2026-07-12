import json
import re
from time import sleep
from datetime import datetime, time, timezone
import argparse
import os

from colorama import *
from tqdm import tqdm

from qwen_agent.utils.output_beautify import typewriter_print
from qwen_agent.llm.base import ModelServiceError
from tasks import social_media_question_answering as task
# from agent_memory import SocialMediaAgent
# from agent_social import SocialMediaAgent
# from agent_change import SocialMediaAgent
# from agent_manage import SocialMediaAgent
# from agent_fold import SocialMediaAgent
from agent_fold import SocialMediaAgent
# from agent_agentfold import SocialMediaAgent
# from agent import SocialMediaAgent
from tools import *


parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="DeepSeek-R1-0528-Qwen3-8B-fold", help="The base model for the agent")
parser.add_argument('--base_url', type=str, default="http://0.0.0.0:8007/v1", help="The base url for the model server")
parser.add_argument('--api_key', type=str, default="mysecrettoken123", help="The api key for the model server")
parser.add_argument('--output_path', type=str, default="results_agent/social_media_question_answering", help="The output path for the results")
args = parser.parse_args()

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")

DEEPSEEK_OFF_PEAK = 'deepseek' in args.model


def remove_think_tags(text):
    # Use regex to match content between <think> and </think> tags and replace with empty string
    cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return cleaned_text.strip()


output_file = os.path.join(args.output_path, f"{args.model.split('/')[-1]}.json")
turn_output_file = output_file.replace("results_agent", "results_agent_turn")

os.makedirs(os.path.dirname(output_file), exist_ok=True)
os.makedirs(os.path.dirname(turn_output_file), exist_ok=True)

if os.path.exists(output_file):
    results = json.load(open(output_file, encoding="utf-8"))
else:
    results = {}

if os.path.exists(turn_output_file):
    turn_results = json.load(open(turn_output_file, encoding="utf-8"))
else:
    turn_results = {}

vllm_config = {
    'model_server': args.base_url,  # 'https://api.deepseek.com', #'https://api.moonshot.cn/v1',
    'api_key': args.api_key,
    'model': args.model,
}

q_count = 2001
qas = json.load(open("./datasets/social_media_question_answering/ground_truth.json", encoding="utf-8"))

for query in tqdm(qas):
    q_count -= 1
    if q_count == 0:
        break

    if query in results:
        continue

    if query not in turn_results:
        turn_results[query] = []

    bot = SocialMediaAgent(
        system_message=task.zh_prompt,
        task_system_message=task.zh_prompt,
        # task_system_message=task.task_prompt,
        function_list=[SearchUser(), DataFolder(), SearchTopic(), RetrievePosts()],
        llm=vllm_config
    )

    for retry in range(1):
        if DEEPSEEK_OFF_PEAK:
            while True:
                # Check if UTC time in 16:30~00:30
                current_utc_time = datetime.now(timezone.utc).time()
                start_time = time(16, 30)
                end_time = time(0, 30)
                is_between = False
                if start_time <= end_time:
                    is_between = start_time <= current_utc_time <= end_time
                else:
                    is_between = current_utc_time >= start_time or current_utc_time <= end_time

                if not is_between:
                    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Waiting for Deepseek off-peak time")
                    sleep(10)
                else:
                    break

        try:
            bot.function_map["data_folder"].initialize()

            messages = []  # Store chat history here
            theoretical_count = 0

            print(f'{Fore.RED + Style.BRIGHT}用户请求:{Style.RESET_ALL} {query}')
            messages.append({'role': 'user', 'content': query})
            theoretical_count += 1

            turn_results[query].append({
                "retry": -1,
                "theoretical_count": theoretical_count,
                "actual_count": len(messages),
                "last_role": messages[-1]["role"],
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            with open(turn_output_file, "w", encoding="utf-8") as f:
                json.dump(turn_results, f, ensure_ascii=False, indent=4)

            response = []
            response_plain_text = ''

            print(f'{Fore.CYAN + Style.BRIGHT}智能体回应:{Style.RESET_ALL}')
            for response in bot.run(messages=messages):
                response_plain_text = typewriter_print(response, response_plain_text)

            # Add bot's response to chat history
            messages.extend(response)

            turn_results[query].append({
                "retry": retry,
                "theoretical_count": bot.manager.raw_message_len,
                "actual_count": bot.manager.message_len,
                "last_role": messages[-1]["role"] if messages else None,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            with open(turn_output_file, "w", encoding="utf-8") as f:
                json.dump(turn_results, f, ensure_ascii=False, indent=4)

            print('\n')

            result = remove_think_tags(messages[-1]['content'])
            results[query] = result

            with open(output_file, "w", encoding='utf8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)

            break

        except ModelServiceError as e:
            print(e)
            sleep(60)
            # continue

        except Exception as e:
            print(e)
            # continue

    if query not in results:
        results[query] = "运行错误"
        with open(output_file, "w", encoding='utf8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
