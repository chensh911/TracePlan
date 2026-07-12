# TracePlan: A Memory-Driven Framework for Long-Context Social Media Agents

TracePlan is the main method implemented in this repository. It extends the social media agent with a memory folding mechanism so the agent can keep long-running conversations compact while still retaining useful evidence from earlier turns.

## What is in this repo

- `agent_fold.py`: the main agent entry point for TracePlan.
- `qwen_agent/memory/manage_fold.py`: the message manager used by the folding workflow.
- `qwen_agent/memory/fold_memory.py`: long-term memory extraction and fold logic.
- `tasks/`: task prompts for the social media benchmark tasks.
- `tools/`: retrieval, search, clustering, and summarization tools.
- `eval_scripts/`: evaluation helpers for scoring outputs.
- `test_*.py`: runnable scripts for each benchmark task.

## What is intentionally not included

To keep the public repository clean, this repo does not track:

- `datasets/`
- `database/`
- `results/`
- `results_agent/`
- `results_agent_turn/`
- `scores/`
- `scores_agent/`
- `scores_agent_new/`
- `logs/`
- `error_analysis/`

If you want to run the benchmark locally, download or prepare the required data in those directories after cloning.

## Installation

```bash
pip install -r requirements.txt
pip install -e ./qwen_agent
```

The default configuration uses a Hugging Face embedding model name. If you prefer a local embedding checkpoint, update `config.py` accordingly.

## Quick start

Each task script can be launched directly. For example:

```bash
python test_realtime_event_detection.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_streaming_event_summary.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_misinformation_detection.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_user_behavior_prediction.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_user_emotion_analysis.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_user_comment_simulation.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_media_content_recommend.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
python test_social_media_question_answering.py --model MODEL_NAME --base_url MODEL_SERVER_URL --api_key API_KEY
```

The test scripts now default to `agent_fold.py`, so the folding-memory method is the public entry point.

## Notes

- Keep datasets and generated outputs out of Git.
- `requirements.txt` is set up for local editable installation of `qwen_agent`.
- If you add new evaluation outputs or local model checkpoints, put them under ignored directories so the repo stays public-safe.

## Citation

If you use this code in a paper or project, please cite the TracePlan work and the underlying SoMe benchmark as appropriate.
