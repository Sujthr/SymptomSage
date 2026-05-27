# Solution 2 — SymptomSage: Medical Symptoms Knowledge Base

## What This Is

A RAG application that helps users understand possible medical conditions by
answering symptom-based questions against a corpus of **52 public-domain medical
condition descriptions**. Users describe what they are experiencing in plain
conversational language; the agent retrieves relevant condition articles and
synthesises a structured response. No diagnosis is made — the application
provides information and recommends consulting a doctor.

## Why This Domain

Symptom-to-condition mapping is a canonical hard case for semantic retrieval.
A user says "I keep waking up at 3 AM and can't fall back asleep"; the indexed
condition articles use "sleep-onset insomnia", "circadian rhythm disruption",
"hyperarousal". The user's words match nothing by keyword; the embedding space
connects them correctly. This makes most queries in this domain inherently semantic.

---

## Corpus

**52 documents** stored as Markdown files under `sandbox/conditions/`.

| File pattern | Count | Content source |
|---|---|---|
| `condition_*.md` | 40 | Public-domain descriptions from MedlinePlus / NHS Inform (open licence). Each covers: what the condition is, common symptoms, what causes it, when to see a doctor, basic management. ~500–700 words each. |
| `symptom_cluster_*.md` | 7 | Symptom cluster guides: e.g. "chest pain and breathlessness", "fatigue with weight change", "recurring headaches". Synthesised from NHS public-health guidance. |
| `drug_class_*.md` | 5 | Drug class overviews (OTC pain relief, antihistamines, antacids, sleep aids, probiotics) — helps the agent explain what a pharmacist might suggest for common conditions. |

Example conditions: Type 2 Diabetes, Hypertension, Migraine, GERD, Anxiety
Disorder, Iron-Deficiency Anaemia, Hypothyroidism, Sleep Apnoea, Asthma,
IBS, Eczema, UTI, Tension Headache, Vitamin D Deficiency, PCOS, and 25 more.

Total indexed chunks (400-word windows, 80-word overlap): approximately **175–200 chunks**.

---

## Architecture

### Reuse from S7

All seven S7 modules (agent7.py, perception.py, decision.py, action.py,
memory.py, vector_index.py, schemas.py) are used unchanged. gateway.py
points at LLMGatewayV7 on port 8107.

### New MCP Tool: `index_pdf(path)`

Several source documents are available as PDFs (NHS condition leaflets).
A new MCP tool `index_pdf(path)` is added to `mcp_server.py`:

```
Tool name:   index_pdf
Description: Read the PDF file at <path> inside the sandbox, extract its
             text page by page, chunk the text with a 400-word sliding
             window and 80-word overlap, embed each chunk via the gateway's
             /v1/embed endpoint, and write the chunks as fact items in
             Memory. Returns the number of chunks written and the page count.
             Use this when the user wants to index a medical PDF document
             into the knowledge base.
Arguments:   { "path": "<string>" }
```

**Architectural constraint:** `index_pdf` does not appear in Perception's SYSTEM
prompt. Decision learns about it only through the MCP tool descriptor.

### Disclaimer Tool: `add_disclaimer(text)`

A lightweight tool that prepends a standard "not a diagnosis" disclaimer to
any answer the agent produces about health topics.

```
Tool name:   add_disclaimer
Description: Prepend the standard medical-information disclaimer to
             <text> and return the combined string. Always use this tool
             before returning any answer about symptoms, conditions, or
             treatments.
Arguments:   { "text": "<string>" }
```

This enforces responsible output at the tool level, not by convention.

---

## Five Custom Queries

### Query 1 — Semantic: Plain-language symptom description

```
I keep waking up around 3 AM and cannot fall back asleep. I feel
tired all day but get a second wind in the evening. What conditions
in your knowledge base could explain this?
```

**Why it requires the index:** The user's phrasing uses none of the clinical
terms in the condition articles ("sleep-onset insomnia", "circadian phase
delay", "hyperarousal"). The vector path connects the description to Sleep
Apnoea and Anxiety Disorder chunks. Keyword search returns zero matches.

**Without index:** Agent produces generic sleep hygiene advice from training
data, not from the indexed conditions.

### Query 2 — Semantic: Metaphorical description of pain

```
My stomach makes gurgling noises after eating and then I get a dull
ache that moves around — it is hard to say exactly where. This has
been happening for three weeks.
```

**Why it requires the index:** "Gurgling", "dull ache that moves around" do
not appear in the condition articles. Semantic retrieval surfaces IBS,
Dyspepsia, and GERD chunks that describe "borborygmi", "diffuse abdominal
discomfort", and "postprandial symptoms".

**Without index:** Agent cannot retrieve from the indexed medical corpus.

### Query 3 — Keyword-possible but richer with vector: Comorbidity synthesis

```
What do the indexed conditions say about fatigue? Which conditions
list fatigue as a symptom and are there any that also mention brain
fog or difficulty concentrating?
```

**Why it requires the index:** "Fatigue" does appear in many chunks (keyword
works), but "brain fog" and "difficulty concentrating" map semantically to
"cognitive impairment", "mental cloudiness", "reduced concentration" across
Hypothyroidism, Anaemia, and Long-COVID articles. The vector path adds
conditions that keyword-only search would miss.

**Without index:** Agent cannot synthesise across 52 indexed documents.

### Query 4 — Cross-document synthesis: OTC treatment options

```
For conditions that involve inflammation as a core mechanism,
what do the indexed drug class articles say about which OTC
options might help, and which conditions warn against them?
```

**Why it requires the index:** This requires cross-document synthesis between
the `condition_*.md` files (inflammation mentions) and the `drug_class_*.md`
files (OTC anti-inflammatory options, contraindications). No single chunk
answers this — the agent must retrieve from at least 3–4 documents and
synthesise.

**Without index:** Agent cannot retrieve from the specific indexed corpus.

### Query 5 — Durable memory + retrieval: Chronic condition follow-up

```
Run 1:  I have been diagnosed with Type 2 Diabetes and I am lactose
        intolerant. Remember both conditions.

Run 2:  Given my conditions, which other conditions in your knowledge
        base am I statistically at higher risk for, and are there any
        dietary warnings I should know about?
```

**Why it requires the index:** Run 2 requires (a) recalling stored facts about
the user's conditions via FAISS and (b) querying the corpus for comorbidity
and dietary information. Both retrieval paths are exercised. The answer
cannot come from training data alone — it must reference indexed articles.

**Without index:** Run 2 cannot match the user's stored conditions to
indexed knowledge.

---

## Architectural Constraints

1. **Perception SYSTEM grep gate:** zero MCP tool names inside Perception's
   SYSTEM prompt. `index_pdf`, `add_disclaimer`, `search_knowledge` never
   appear inside the SYSTEM string.

2. **Medical disclaimer enforcement:** `add_disclaimer` is always dispatched
   before the final answer on any health-topic response. Decision learns
   this is required from the tool description; Perception does not enforce it.

3. **No diagnostic claims:** Perception's SYSTEM explicitly instructs the
   agent to frame all answers as "conditions associated with these symptoms"
   rather than "you have X". This is a SYSTEM instruction about output format,
   not a tool name — the grep gate is not triggered.

4. **Embedding model fixed:** nomic-embed-text at 768 dim. Do not change
   after first index build.

---

## File Layout (to be created during development)

```
Solution2_SymptomSage/
├── CLAUDE.md               ← this file
├── agent7.py               ← S7, unchanged
├── perception.py           ← S7, unchanged (SYSTEM has no tool names)
├── decision.py             ← S7, unchanged
├── action.py               ← S7, unchanged
├── memory.py               ← S7, unchanged
├── vector_index.py         ← S7, unchanged
├── artifacts.py            ← S7, unchanged
├── schemas.py              ← S7, unchanged
├── gateway.py              ← S7, unchanged
├── mcp_server.py           ← S7 base + index_pdf + add_disclaimer tools
├── requirements.txt        ← adds pymupdf for PDF parsing
├── pyproject.toml
├── sandbox/
│   └── conditions/
│       ├── condition_type2_diabetes.md
│       ├── condition_hypertension.md
│       ├── ... (38 more condition_*.md)
│       ├── symptom_cluster_chest_pain.md
│       ├── ... (6 more symptom_cluster_*.md)
│       ├── drug_class_nsaids.md
│       └── ... (4 more drug_class_*.md)
└── state/
```

---

## How to Run (once developed)

```bash
# 1. Start LLMGatewayV7
cd /path/to/LLMGateway/llm_gatewayV7 && ./run.sh

# 2. Index the corpus
uv run agent7.py "Index every .md file under conditions/. Confirm total chunks indexed."

# 3. Run a custom query
uv run agent7.py "I keep waking up around 3 AM and cannot fall back asleep..."

# 4. Run base queries A-H
uv run agent7.py "Fetch https://en.wikipedia.org/wiki/Claude_Shannon..."
```

---

## Submission Checklist

- [ ] 52 corpus documents committed under `sandbox/conditions/`
- [ ] 8 base query traces (A–H) in `traces/base/`
- [ ] 5 custom query traces + no-corpus comparisons in `traces/custom/`
- [ ] README with corpus manifest and medical disclaimer
- [ ] Short demo video
