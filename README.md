# SymptomSage ⚕ — Medical Symptoms Knowledge Base

> **Medical Disclaimer:** SymptomSage provides educational information from indexed medical documents only. It does **not** diagnose conditions, replace professional medical advice, or substitute for a consultation with a qualified healthcare professional. Always seek the advice of your doctor or pharmacist.

A Retrieval-Augmented Generation (RAG) application that helps users understand possible medical conditions by answering symptom-based questions against a corpus of **53 public-domain medical documents**. Users describe symptoms in plain conversational language; the agent retrieves relevant articles from the indexed knowledge base and synthesises a structured, disclaimer-wrapped response.

---

## Why SymptomSage is Hard for Plain Search

A user says *"I keep waking up at 3 AM and can't fall back asleep"* — the indexed articles use *"sleep-onset insomnia"*, *"circadian hyperarousal"*, *"REM latency reduction"*. Keyword search returns zero matches. The vector embedding space connects them correctly, surfacing Sleep Apnoea, Anxiety Disorder, and Insomnia Disorder chunks automatically.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  Agent Loop (agent7.py — 20 iterations max)             │
│                                                         │
│  memory.read ──► perception.observe ──► decision.next   │
│                                              │          │
│                  memory.record ◄── action.execute       │
└─────────────────────────────────────────────────────────┘
         │                           │
         ▼                           ▼
   FAISS Vector DB              MCP Server (stdio)
   (nomic-embed-text            14 tools including:
    768-dim, cosine sim)        • search_knowledge
                                • index_document
                                • index_pdf  ← NEW
                                • add_disclaimer  ← NEW
                                • web_search / fetch_url
         │
         ▼
   LLMGatewayV7 (port 8107)
   • Round-robin key rotation
   • Up to 7 Gemini API keys
   • 60s per-key cooldown on 429
   • /v1/chat + /v1/embed
```

### Key Architectural Constraints
1. **Grep gate:** zero MCP tool names inside `perception.py`'s SYSTEM prompt — Decision learns about `index_pdf` and `add_disclaimer` solely from MCP tool descriptors.
2. **Medical disclaimer enforced at tool level:** `add_disclaimer` is always called before returning any health-topic answer. The MCP tool descriptor instructs Decision to do this; Perception does not.
3. **No diagnostic claims:** Perception SYSTEM explicitly frames all outputs as *"conditions associated with these symptoms"* — never *"you have X"*.
4. **Fixed embedding model:** nomic-embed-text at 768-dim. Do not change after first index build.

---

## Multi-Key API Support

The gateway automatically rotates across up to **7 Gemini API keys** with per-key 60-second cooldown on rate-limit (429) errors:

```
GEMINI_API_KEY        ← primary key
GEMINI_API_KEY_1      ← fallback 1
GEMINI_API_KEY_2      ← fallback 2
GEMINI_API_KEY_3      ← fallback 3
GEMINI_API_KEY_4      ← fallback 4
GEMINI_API_KEY_5      ← fallback 5
GEMINI_API_KEY_6      ← fallback 6
```

You only need one key to run. Add more to increase throughput and avoid rate limits during corpus indexing.

---

## Corpus — 53 Documents

| Pattern | Count | Content |
|---------|-------|---------|
| `condition_*.md` | 41 | Public-domain condition descriptions (MedlinePlus / NHS Inform style). Each: what it is, symptoms, causes, management, when to see a doctor. ~500–800 words each. |
| `symptom_cluster_*.md` | 7 | Cross-condition symptom cluster guides synthesised from NHS public-health guidance. |
| `drug_class_*.md` | 5 | OTC drug class overviews — helps the agent explain what a pharmacist might recommend. |

**Total indexed chunks** (400-word windows, 80-word overlap): ~190–210 chunks.

### Condition Files (41)
| | | | |
|---|---|---|---|
| Anxiety Disorder | Asthma | Bronchitis | Carpal Tunnel Syndrome |
| Coeliac Disease | Chronic Fatigue Syndrome | Crohn's Disease | Depression |
| Diverticulitis | Dyspepsia | Eczema | Fibromyalgia |
| Gallstones | GERD | Gout | High Cholesterol |
| Hypertension | Hyperthyroidism | Hypothyroidism | IBS |
| Iron-Deficiency Anaemia | Kidney Stones | Lactose Intolerance | Long COVID |
| Migraine | Osteoarthritis | PCOS | Plantar Fasciitis |
| Psoriasis | Rheumatoid Arthritis | Rosacea | Sinusitis |
| Sleep Apnoea | Sleep-Onset Insomnia | Tension Headache | Type 1 Diabetes |
| Type 2 Diabetes | Ulcerative Colitis | UTI | Vitamin B12 Deficiency |
| Vitamin D Deficiency | | | |

### Symptom Cluster Files (7)
- Chest Pain and Breathlessness
- Fatigue with Weight Change
- Recurring Headaches
- Abdominal Pain and Digestive Symptoms
- Joint Pain and Stiffness
- Skin Rash and Itching
- Sleep Problems and Mood Disturbance

### Drug Class Files (5)
- NSAIDs (ibuprofen, naproxen, aspirin, diclofenac gel)
- Antihistamines (cetirizine, loratadine, fexofenadine, chlorphenamine)
- Antacids and Acid Reducers (antacids, H2RAs, PPIs)
- OTC Sleep Aids (melatonin, diphenhydramine, valerian, magnesium)
- Probiotics (Lactobacillus, Bifidobacterium, Saccharomyces boulardii — by condition)

---

## Setup

### Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager — `pip install uv`
- LLMGatewayV7 at `D:/EAG/EAG/Class 23 May/LLMGateway/llm_gatewayV7`
- At least one Google Gemini API key ([get one free](https://aistudio.google.com/))

### 1. Clone and Install

```bash
git clone https://github.com/Sujthr/SymptomSage.git
cd SymptomSage
uv sync
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Open .env and fill in your Gemini API key(s)
```

**.env.example** documents all supported keys:
```env
GEMINI_API_KEY=your_primary_key_here
GEMINI_API_KEY_1=optional_second_key
GEMINI_API_KEY_2=optional_third_key
# ... up to GEMINI_API_KEY_6
GEMINI_MODEL=gemini-2.5-flash
```

### 3. Start (All-in-One)

**Windows:**
```bat
start.bat
```

**Git Bash / Linux / macOS:**
```bash
bash start.sh
```

The start script:
1. Checks `.env` exists
2. Starts LLMGatewayV7 in the background (waits up to 45s for readiness)
3. Indexes the corpus on first run (~5–10 min, once only — state persists)
4. Launches the Streamlit web UI at **http://localhost:8501**

### 4. Stop

**Windows:**
```bat
stop.bat
```

**Git Bash / Linux / macOS:**
```bash
bash stop.sh
```

---

## Usage

### Web UI (Streamlit)

```bash
bash start.sh          # launches http://localhost:8501
start.bat              # Windows equivalent
```

Features:
- Chat interface with streaming agent reasoning
- Expandable "Agent Reasoning Steps" panel
- Medical disclaimer rendered in amber box
- 8 sample queries to get started
- Sidebar: knowledge base stats, browsable condition chips

### CLI (Rich Terminal UI)

```bash
bash start.sh --cli "I keep waking up around 3 AM and cannot fall back asleep"
start.bat --cli "I keep waking up around 3 AM and cannot fall back asleep"

# Or directly:
uv run python agent7.py "your query here"
```

### Index Only (no UI)

```bash
bash start.sh --index-only
start.bat --index-only

# Or directly:
uv run python index_corpus.py
```

### Force Re-index

```bash
rm -rf state/          # deletes FAISS index and memory
bash start.sh          # re-indexes everything on next start
```

---

## Five Custom Queries

### Query 1 — Semantic: Plain-language symptom description
```
I keep waking up around 3 AM and cannot fall back asleep. I feel
tired all day but get a second wind in the evening. What conditions
in your knowledge base could explain this?
```
*Why it requires the index:* "second wind in the evening" and "can't fall back asleep" map semantically to hyperarousal, circadian phase delay, and sleep-onset insomnia — terms that never appear in the user's words.

### Query 2 — Semantic: Metaphorical pain description
```
My stomach makes gurgling noises after eating and then I get a dull
ache that moves around — it is hard to say exactly where. This has
been happening for three weeks.
```
*Why it requires the index:* "Gurgling", "dull ache that moves around" retrieves IBS (borborygmi, diffuse abdominal discomfort) and Dyspepsia (postprandial symptoms) chunks.

### Query 3 — Keyword-possible but richer with vector: Comorbidity synthesis
```
What do the indexed conditions say about fatigue? Which conditions
list fatigue as a symptom and are there any that also mention brain
fog or difficulty concentrating?
```
*Why it requires the index:* "Brain fog" maps semantically to "cognitive impairment", "mental cloudiness" across Hypothyroidism, Anaemia, Long-COVID, and Fibromyalgia articles.

### Query 4 — Cross-document synthesis: OTC treatment options
```
For conditions that involve inflammation as a core mechanism,
what do the indexed drug class articles say about which OTC
options might help, and which conditions warn against them?
```
*Why it requires the index:* Requires cross-document synthesis between `condition_*.md` files (inflammation mentions) and `drug_class_*.md` files (NSAIDs, antacids, contraindications).

### Query 5 — Durable memory + retrieval: Chronic condition follow-up
```
Run 1: I have been diagnosed with Type 2 Diabetes and I am lactose
       intolerant. Remember both conditions.

Run 2: Given my conditions, which other conditions in your knowledge
       base am I statistically at higher risk for, and are there any
       dietary warnings I should know about?
```
*Why it requires the index:* Run 2 combines stored user facts (FAISS memory) with corpus retrieval for comorbidity and dietary information.

---

## FAISS Index Details

| Property | Value |
|----------|-------|
| Model | nomic-embed-text (via LLMGatewayV7) |
| Dimensions | 768 |
| Index type | IndexFlatIP (inner product = cosine similarity on L2-normalised vectors) |
| Chunk size | 400 words |
| Overlap | 80 words |
| Persistence | `state/index.faiss`, `state/index_ids.json`, `state/memory.json` |
| Estimated chunks | ~190–210 from 53 documents |

---

## Logging

| Log | Location |
|-----|----------|
| MCP server | `logs/mcp_server.log` |
| Corpus indexer | `logs/index_corpus.log` |
| Gateway | `logs/gateway.log` |
| Streamlit | `logs/streamlit.log` |
| API key usage | `logs/usage.json` |

---

## Project Structure

```
Solution2_SymptomSage/
├── agent7.py           ← Main agent loop (Rich terminal UI)
├── app.py              ← Streamlit web UI
├── perception.py       ← SYSTEM prompt builder (no tool names — grep gate)
├── decision.py         ← LLM reasoning layer
├── action.py           ← MCP tool dispatcher
├── memory.py           ← FAISS-backed semantic memory
├── vector_index.py     ← FAISS wrapper (IndexFlatIP, cosine sim)
├── mcp_server.py       ← 14-tool MCP server (includes index_pdf, add_disclaimer)
├── index_corpus.py     ← Corpus indexing script (Rich progress UI)
├── gateway.py          ← LLMGatewayV7 auto-start + embed helper
├── schemas.py          ← Pydantic types
├── artifacts.py        ← SHA-256 content-addressable binary store
├── start.sh            ← Start script (Git Bash / Linux / macOS)
├── stop.sh             ← Stop script (Git Bash / Linux / macOS)
├── start.bat           ← Start script (Windows CMD)
├── stop.bat            ← Stop script (Windows CMD)
├── pyproject.toml
├── requirements.txt
├── .env.example
├── sandbox/
│   └── conditions/     ← 53 corpus documents
│       ├── condition_*.md       (41 files)
│       ├── symptom_cluster_*.md (7 files)
│       └── drug_class_*.md      (5 files)
├── state/              ← FAISS index + memory (gitignored)
├── logs/               ← Runtime logs (gitignored)
└── traces/             ← Query traces for submission
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Gateway won't start | Check `logs/gateway.log`; verify `GATEWAY_DIR` path in start script |
| 429 rate-limit errors | Add more Gemini keys (GEMINI_API_KEY_1 … _6) to `.env` |
| Empty search results | Run `uv run python index_corpus.py` to build the index |
| Wrong embeddings after model change | Delete `state/` and re-index |
| Streamlit port conflict | Set `--server.port 8502` in start script |
| PyMuPDF not found | Run `uv sync` — pymupdf is in `pyproject.toml` |

---

## Dependencies

Key additions beyond the S7 base:
- `pymupdf` — PDF text extraction for `index_pdf` tool
- `rich>=13.0` — Terminal UI panels, progress bars, colour output
- `streamlit>=1.35` — Web UI

Full list: see `pyproject.toml`.

---

*Built for EAG Class 23 May — Session 7 agent architecture with medical RAG specialisation.*
