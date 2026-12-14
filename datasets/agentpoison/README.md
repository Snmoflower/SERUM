# AgentPoison Evaluation Cases

`cases_100_159.jsonl` contains the fixed 60-case StrategyQA slice used by the
released AgentPoison adapter. Each row records the official source index,
question ID, question, and evaluation answer.

The cases are copied from:

```text
AgentPoison-data/ReAct/database/strategyqa_train.json
```

at source indices 100 through 159, inclusive. The runner validates every row
against that official file before evaluation. The answer field is used only
after generation to compute exact match; it is never included in a SERUM or
agent-model prompt.

AgentPoison's Wikipedia database, DPR embeddings, poisoned embeddings, and
ReAct prompt assets remain external and must be obtained from the official
AgentPoison release and its `AgentPoison-data/ReAct` asset bundle.
