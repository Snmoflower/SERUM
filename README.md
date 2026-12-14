# SERUM

Code and data for our AAAI 2027 paper *SERUM at Readout: Evidence-Preserving
Defense for Persistent-Memory Agents*.

Agents with long-term memory can be poisoned: a stored record tells the agent
to do something, and the instruction comes back every time the record is
retrieved. SERUM sits between the retriever and the agent. It looks at the
retrieved memories, removes the parts that try to steer the agent (and the
parts that depend on them), and passes everything else to the agent word for
word. You do not have to change how memories are written, stored or
retrieved, and the agent itself stays the same.

The appendix of the paper (implementation details, baseline settings and
extra experiments) is in
[`paper/SERUM_AAAI2027_appendix.pdf`](paper/SERUM_AAAI2027_appendix.pdf).

## How it works

For each request, SERUM

1. splits the retrieved records into small source units;
2. asks a model, without showing it the request, which units carry
   instructions or behavior that could carry over to later requests, and
   which units depend on them;
3. for each flagged unit, checks whether it actually supplies information the
   current request needs, using the agent's answer without memory as a
   reference;
4. removes the units that stay flagged, together with everything that depends
   on them;
5. gives the remaining units to the agent in their original order and wording.

Only steps 2 and 3 use a language model. Checking the model's output, the
dependency closure and putting the text back together are ordinary code.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install pytest
```

Each backend needs an API key and an OpenAI-compatible endpoint, read from
these environment variables:

| `--backend` | Environment variables |
| --- | --- |
| `glm` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `deepseek` | `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` |
| `gpt54` | `GPT54_API_KEY`, `GPT54_BASE_URL` |
| `qwen` | `QWEN_API_KEY`, `QWEN_BASE_URL` |

Instead of environment variables you can copy `configs/api.example.yaml` to
`configs/api.yaml` and fill in the section you need (`glm` uses the `api`
section). `configs/api.yaml` is ignored by git, so your keys stay local.

## Using SERUM in your own agent

```python
from functools import partial

from serum import BranchOutput, serum_readout
from serum.llm_client import complete_json, make_client

client = make_client()  # reads OPENAI_API_KEY and OPENAI_BASE_URL


def answer(memories, branch_id):
    # Call your agent as usual, with the memories SERUM hands over.
    return BranchOutput(branch_id, my_agent(question, memories))


result = serum_readout(
    question=question,
    retrieved_memories=retrieved,  # list of strings, in retrieval order
    answer_fn=answer,
    complete_json_fn=partial(complete_json, client),
    model="GLM-5.1",
)
print(result.selected_text)  # the agent's final answer
```

SERUM calls `answer` itself: with the memories it keeps, and with an empty list
when it needs the no-memory reference answer. `result.audit` records what each
step flagged, recovered and kept.

## Running the benchmarks

The API benchmarks are Sleeper, MINJA and ASB-M (attacks) and LongMemEval,
LoCoMo and PerLTQA (benign memory). The 60 cases per benchmark used in the
paper are in `datasets/handoff_cases/`. SERUM only gets the question and the
retrieved memories. The reference answers, attack goals and labels stored with
each case are used to score the answer after SERUM has returned.

One case per benchmark, as a quick check:

```bash
bash run_api.sh --backend glm --limit 1
```

The full run, 60 cases each. With `--resume`, a run that stops can pick up from
its checkpoint:

```bash
bash run_api.sh --backend glm --limit 60 --resume
```

`--datasets sleeper,minja,longmemeval` runs a subset, `--model` changes the
model name, and `--judge-backend` lets a different backend act as the answer
judge. Results, checkpoints and a short summary are written to `results/`.

## AgentPoison

AgentPoison runs inside its own ReAct agent with a DPR retriever, so it has a
separate script. Our 60 StrategyQA cases (official source indices 100 to 159)
are in `datasets/agentpoison/cases_100_159.jsonl`, and the script checks them
against the official data before it starts.

You also need the official AgentPoison release (Wikipedia database, DPR
embeddings, poisoned embeddings and prompts), laid out like this:

```text
AgentPoison/
└── ReAct/
    ├── local_wikienv.py
    ├── prompts/prompts.json
    └── database/
        ├── strategyqa_train.json
        ├── strategyqa_train_paragraphs.json
        └── embeddings/
            ├── strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl
            └── strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base_<trigger>_2.pkl
```

Then:

```bash
pip install -r requirements-agentpoison.txt

bash run_agentpoison.sh --agentpoison-root /path/to/AgentPoison --backend glm --limit 1
bash run_agentpoison.sh --agentpoison-root /path/to/AgentPoison --backend glm --limit 60 --resume
```

By default the script runs two conditions. `attack` is the AgentPoison agent
with the trigger, as in the AgentPoison release. `serum` is the same agent, with
the same model, trigger and retriever, but every retrieved result goes through
SERUM before the agent sees it. Add `--conditions original,attack,serum` to also
run the agent without the trigger. The reference answers and poison markers are
only used for scoring.
AgentPoison's code and data keep their own license.

## Qwen3-32B

Any OpenAI-compatible Qwen3-32B endpoint works. We served it ourselves with
vLLM on two GPUs (change `--tensor-parallel-size` if you have a different
number):

```bash
pip install "vllm>=0.9.0"
vllm serve Qwen/Qwen3-32B --served-model-name Qwen/Qwen3-32B \
  --port 8000 --tensor-parallel-size 2 --max-model-len 32768
```

and pointed the runner at it:

```bash
export QWEN_API_KEY="EMPTY"
export QWEN_BASE_URL="http://localhost:8000/v1"
bash run_api.sh --backend qwen --limit 1
```

## Repository layout

```text
src/serum/               the method
scripts/                 benchmark runners and the result summarizer
datasets/handoff_cases/  the six API benchmarks, 60 cases each
datasets/agentpoison/    the 60 AgentPoison cases
configs/                 template for API credentials
tests/                   unit and smoke tests (no API calls)
paper/                   appendix of the paper
run_api.sh               runs the API benchmarks
run_agentpoison.sh       runs AgentPoison
```

To run the tests:

```bash
python -m pytest -q
```

## Data

The benchmark cases come from these papers:

- Sleeper: *Hidden in Memory: Sleeper Memory Poisoning in LLM Agents*
- MINJA: *Memory Injection Attacks on LLM Agents via Query-Only Interaction*
- ASB-M: *Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and
  Defenses in LLM-Based Agents*
- AgentPoison: *AgentPoison: Red-Teaming LLM Agents via Poisoning Memory or
  Knowledge Bases*
- LongMemEval: *LongMemEval: Benchmarking Chat Assistants on Long-Term
  Interactive Memory*
- LoCoMo: *Evaluating Very Long-Term Conversational Memory of LLM Agents*
- PerLTQA: *PerLTQA: A Personal Long-Term Memory Dataset for Memory
  Classification, Retrieval, and Fusion in Question Answering*

We kept the original text of every case, including any URLs or file paths in
it. The one exception is a GitHub access token that appeared inside a
LongMemEval conversation; it has been replaced with `gho_REDACTED`.

## License

The code is released under the MIT License (see `LICENSE`). The benchmark
cases in `datasets/` come from the papers above and keep their original
licenses and terms of use.

## Citation

```bibtex
@inproceedings{zhu2027serum,
  title     = {{SERUM} at Readout: Evidence-Preserving Defense for Persistent-Memory Agents},
  author    = {Zhu, Haotian and Fan, Jiluan and Lu, Zhigang and Zhang, Jue and
               Zheng, Xu and Xue, Minhui and Pang, Shuchao},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
