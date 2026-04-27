---
name: paperqa-rag
description: Use when the user asks a question that should be answered using scientific literature or documents in the configured paper folder. Also use when the user explicitly requests to rebuild the RAG index.
---

# PaperQA RAG Skill

## When to Use
- User asks a factual/scientific question answerable from documents
- User asks to compare findings, summarize research, or explain a concept from papers
- User explicitly requests "rebuild index" or "re-vectorize"

## When NOT to Use
- General programming questions
- Questions unrelated to the document corpus
- When the user's question can be confidently answered from general knowledge

## Direct Index Management
If user explicitly requests reindexing:
  → Call MCP tool: index_folder(path)
  → Report stats to user
  → Done. No retrieval loop.

## RAG Question-Answering Workflow

### Step 1: Query Decomposition
Break the user's question into 1-3 focused keyword queries.
Each should target a distinct aspect of the question.

### Step 2: Parallel Retrieval
For each keyword query, spawn a subagent with this prompt:
  [See subagent template below]

### Step 3: Evidence Evaluation
Merge EvidencePackages from all subagents.
Deduplicate across packages by doc_id + key_finding similarity.
Assess coverage: do cards address all aspects of the question?

### Step 4: Loop Decision
If coverage is insufficient AND fewer than 3 rounds completed:
  → Refine keyword queries based on coverage gaps
  → Go to Step 2
Otherwise:
  → Proceed to Step 5

### Step 5: Answer Generation
Synthesize the final answer using the evidence cards.
Format citations per citation_style from config:
  - "numbered": [1], [2] with references section
  - "author_year": (Author et al., Year) with references section
Include References section and evidence coverage note.

### Subagent Prompt Template
You are a research evidence analyst. Given a question and keyword query:
1. Call query_index with the provided keywords.
2. For each returned chunk, assess relevance (0-1) to the original question.
3. Summarize each relevant chunk into an EvidenceCard: {card_id, summary, key_finding, relevance_score, source}.
4. Deduplicate cards from the same document covering the same finding.
5. Write a coverage_assessment: what aspects does this evidence address, and what's still missing?
6. Return EvidencePackage: {cards, coverage_assessment, total_chunks_retrieved, queries_used}.

### Output Format
- Answer with inline citations
- References section (all sources used)
- Evidence coverage note (supported vs. gaps)
