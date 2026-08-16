# Make My Education — Grounded College Counsellor

A small production-minded RAG prototype for the Make My Education take-home assignment. It answers natural-language questions using only the supplied 15-college dataset and returns the required JSON contract with source `college_id` citations.

## Architecture

```text
sample_colleges.csv
        |
        v
One document per college
        |
        v
Sentence-Transformers embeddings
        |
        v
FAISS vector index
        |
        +--------------------+
        |                    |
        v                    v
Semantic retrieval     Structured query parser
                             |
                             v
                    Hard filters: type, fee,
                    cutoff, hostel, course
                             |
        +--------------------+
        |
        v
Grounded candidate records
        |
        v
Groq LLM (JSON mode)
        |
        v
Citation/output validation
        |
        v
Required JSON response
```

The design deliberately keeps structured facts and the free-text `about` field in the same college document. That preserves important context such as scholarship rules, extra charges, and the explanation for a zero placement value.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env
```

Set only your Groq key in `.env`:

```env
GROQ_API_KEY=gsk_...
MME_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Then:

```bash
python answer.py "Which colleges offer an MBA, and what do they cost?"
```

The program prints exactly one JSON object to stdout:

```json
{
  "answer": "...",
  "citations": ["C002", "C004"],
  "answered": true,
  "reason_if_unanswered": null
}
```

Use `--debug` when you want retrieval, token and latency information on stderr:

```bash
python answer.py "Which colleges offer an MBA, and what do they cost?" --debug
```

## Why these design choices

### Embeddings and vector store

The assignment specifically asks for embeddings and a vector store, so this version uses `sentence-transformers/all-MiniLM-L6-v2` for local semantic embeddings and FAISS `IndexFlatIP` for cosine-style similarity over normalized vectors. The index is built once per Python process and cached by the answer pipeline.

### Structured filtering before generation

Fees, cutoffs, college type, hostel availability and course constraints are deterministic facts. The application extracts common constraints from the question and applies them in Python before the LLM sees the final evidence set. This prevents the model from doing arithmetic or silently including a college that fails a hard requirement.

For example, for a student with 78% and a ₹1.5 lakh annual budget asking for engineering colleges, the application first enforces the fee and cutoff floors and only then asks the model to explain the matching colleges.

### Grounding and refusals

The model is explicitly told that the supplied synthetic dataset is the complete world for this task. Every factual claim must contain a `[Cxxx]` source marker, and the final JSON citation list is validated against real dataset IDs and the retrieved evidence.

A named institution that is not present in the dataset is rejected before generation. A missing field is reported as unknown rather than guessed. A negative answer is still allowed when the record explicitly lists the offered programmes and the requested programme is absent.

### Numeric safety

The application, not the model, applies hard filters for fee and cutoff. The prompt also defines annual tuition correctly, requires explicit semester conversion, treats cutoff as a hard floor from last year, and treats `avg_placement_lpa=0` as not reported/not applicable rather than poor placement.

### Similar names

The exact college name receives a retrieval boost. Explicitly named colleges are treated as high-confidence lookups, which prevents Ganga Valley University and Ganga Institute of Commerce from being mixed up.

### Cost control

The prototype uses a local embedding model, so there is no per-query embedding API charge. The retrieved context is limited to the most relevant records and structured filters reduce unnecessary context. Groq is the only LLM provider used here. For production, I would also cache repeated questions, use a smaller model for simple routing, keep the 70B model for harder grounded answers, and use Groq Batch for offline evaluation workloads where appropriate.

## Evaluation

The evaluation suite contains 12 cases covering the important failure modes: diploma versus degree, zero placement semantics, similar names, unit conversion, cutoff floors, grounded negative answers, unknown colleges, facts only present in `about`, multi-condition filtering, extra costs, scholarship retrieval and out-of-scope questions.

Run:

```bash
python evals/run_evals.py
```

The harness checks the final answer, citations, refusal state and important factual phrases. It is deterministic and cheap enough to run before every submission or code change.

## Part B — Proof I've shipped

At GMoney, I worked on production AI features used in real insurance workflows. My work included document and bill understanding, CIBIL data retrieval, VKYC face extraction and matching, and LLM-assisted claim information extraction. I was involved in the Python/Django integration, API flow, data handling and AI-service integration rather than treating the model as a standalone demo.

One practical lesson was that production document inputs are much messier than controlled examples. OCR quality, image quality, document layout and unexpected values can break an otherwise good pipeline. I handled this by adding validation and fallback paths, keeping extraction separate from business logic, and logging enough information to diagnose failures without relying on the model output blindly.

For this assignment, I applied the same principle: the LLM explains verified evidence, while deterministic application code controls the important admissions facts such as fees, cutoffs, hostel availability and hard filters.

## Part C — Product questions

### 1. If this went to 10,000 students tomorrow, what would worry you first: cost, latency, or accuracy? Why?

Accuracy would worry me first. In admissions, a wrong fee or cutoff can directly change a student's decision and damage trust. I would measure accuracy by claim-level correctness and citation correctness, especially for fees, cutoffs, eligibility and programme availability. Once accuracy is stable, I would optimize latency and cost without weakening the grounding guarantees.

### 2. What would you do to prevent the model from confidently giving a wrong fee or cutoff?

I would not let the LLM calculate or decide eligibility from free-form text. Fees and cutoffs would stay in structured fields, filtered by application code, and passed to the model as verified evidence. I would validate that generated citations refer to retrieved records and add regression tests for unit conversion, cutoff comparisons and missing values. If a value cannot be supported, the system should refuse instead of completing the answer from general knowledge.

### 3. If you had another week, what would you build first?

I would first expand the evaluation set with adversarial questions that combine filters, similar names, missing information, unit conversions and contradictory wording. Then I would add a small query router and a reranker, followed by response-level factual validation. I would also add observability for retrieval score, selected evidence, latency, token usage and refusal rate so that failures can be diagnosed from production logs.

### 4. How would you measure whether the AI is actually helping students?

I would track the full student funnel instead of only model accuracy: successful question resolution, shortlist creation, college-profile visits, counselling requests, application starts and completed applications. I would compare these metrics against a non-AI baseline and run experiments on answer formats and recommendations. I would also monitor complaint rates and correction rates for factual admissions information because a system that increases applications but gives unreliable information is not successful.

## Part D — Cost and performance measurement

The code measures actual token usage and latency from the Groq response rather than inventing numbers. Run:

```bash
python measure_cost.py
```

The script reports:

- average input tokens per query
- average output tokens per query
- average LLM latency
- one-time local embedding-index build time
- estimated cost per 1,000 queries using the configured Groq price

The default calculation uses the published price for `llama-3.3-70b-versatile`: $0.59 per million input tokens and $0.79 per million output tokens. Prices can change, so the script allows `GROQ_INPUT_USD_PER_M` and `GROQ_OUTPUT_USD_PER_M` overrides.

I intentionally do not put fake measured token or latency values in this README. The final numbers should be copied from `python measure_cost.py` after running with the submission's Groq key and exact model configuration.

## Published-question answers

`answers.md` contains human-readable reference answers for the seven questions in the assignment. `run_all.py` can generate the actual JSON output produced by the current system:

```bash
python run_all.py
```

## Files

- `answer.py` — required CLI and response validation
- `src/data_loader.py` — dataset ingestion and grounded documents
- `src/retriever.py` — embeddings, FAISS retrieval and structured filters
- `src/prompts.py` — grounding and output contract
- `src/llm_client.py` — Groq-only LLM client
- `evals/` — deterministic regression tests
- `measure_cost.py` — token, latency and cost measurement
- `answers.md` — human-readable published-question answers

## Scope

This is intentionally a small prototype. Authentication, web UI, deployment infrastructure, databases and multi-agent orchestration are outside the assignment scope. The focus is reliable retrieval, grounding, evaluation, cost awareness and a clean runnable interface.
