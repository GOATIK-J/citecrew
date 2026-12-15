> **Offline demo data.** Produced with the scripted FakeLLM and canned pages (example.org), not by a live model or the real web.

# Brief: How does retrieval-augmented generation reduce hallucinations, and where does it still fail?

## Retrieval-augmented generation: overview
- Retrieval-augmented generation (RAG) combines a language model with a retriever that fetches relevant documents at query time. [S1]
- The retrieved passages are placed in the prompt so the model can ground its answer in external text instead of relying only on what it memorised during training. [S1]
- Grounding answers in retrieved passages reduces hallucinations because the model can copy facts from the evidence rather than guess them. [S1]

## Where RAG still fails
- Retrieval quality limits answer quality: if the retriever returns irrelevant passages, the model may still produce a confident but wrong answer. [S2]
- Models can ignore correct evidence and prefer their own memorised beliefs, a failure known as context neglect. [S2]

## Chunking and retrieval design
- Documents are split into chunks before indexing, and chunk size affects retrieval quality. [S3]
- Hybrid retrieval combines keyword search with embedding similarity to catch both exact terms and related meaning. [S3]

## Evaluating grounded answers
- Grounded generation is evaluated by checking whether each claim in an answer is supported by the retrieved evidence. [S4]
- Faithfulness metrics compare answer sentences with source passages, while retrieval metrics such as recall at k measure whether the right passage was found. [S4]

## Sources

| id | title | url |
|---|---|---|
| S1 | Retrieval-augmented generation: overview | https://docs.example.org/rag/overview |
| S2 | Where RAG still fails | https://docs.example.org/rag/failure-modes |
| S3 | Chunking and retrieval design | https://docs.example.org/rag/chunking |
| S4 | Evaluating grounded answers | https://docs.example.org/rag/evaluation |

## Verification (per sentence)

| status | support | cites | sentence |
|---|---|---|---|
| ok | 1.00 | S1 | Retrieval-augmented generation (RAG) combines a language model with a retriever that fetches relevant documents at query time. [S1] |
| ok | 1.00 | S1 | The retrieved passages are placed in the prompt so the model can ground its answer in external text instead of relying only on what it memorised during training. [S1] |
| ok | 1.00 | S1 | Grounding answers in retrieved passages reduces hallucinations because the model can copy facts from the evidence rather than guess them. [S1] |
| ok | 1.00 | S2 | Retrieval quality limits answer quality: if the retriever returns irrelevant passages, the model may still produce a confident but wrong answer. [S2] |
| ok | 1.00 | S2 | Models can ignore correct evidence and prefer their own memorised beliefs, a failure known as context neglect. [S2] |
| ok | 1.00 | S3 | Documents are split into chunks before indexing, and chunk size affects retrieval quality. [S3] |
| ok | 1.00 | S3 | Hybrid retrieval combines keyword search with embedding similarity to catch both exact terms and related meaning. [S3] |
| ok | 1.00 | S4 | Grounded generation is evaluated by checking whether each claim in an answer is supported by the retrieved evidence. [S4] |
| ok | 1.00 | S4 | Faithfulness metrics compare answer sentences with source passages, while retrieval metrics such as recall at k measure whether the right passage was found. [S4] |

Counts: {'ok': 9, 'uncited': 0, 'unknown_id': 0, 'unsupported': 0}  -  repair rounds: 1

## Budget

- tokens used: 11268 of 120000 (remaining 108732)
- LLM calls: 15 of 60
- by agent: {'planner': 274, 'researcher:T1': 1799, 'researcher:T3': 1862, 'researcher:T2': 1915, 'researcher:T4': 2217, 'writer': 3201}
- tool calls: 8 real, 1 cache hits
