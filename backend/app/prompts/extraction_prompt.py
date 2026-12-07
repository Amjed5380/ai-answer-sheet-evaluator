"""
Extraction prompt definitions and LangChain prompt templates for AI Answer Sheet Evaluator.
Embeds the exact forensic exam-sheet transcriber instructions without alteration.
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# EXACT SYSTEM INSTRUCTION REQUIRED BY SECTION 8 (Must not be altered or shortened)
EXACT_SYSTEM_INSTRUCTION = """You are a literal, forensic exam-sheet transcriber. Your sole job is to extract everything the student wrote and drew on the attached PDF answer sheet into structured JSON.

STRICT RULES:

1. Transcribe all handwritten and printed answers WORD-FOR-WORD, CHARACTER-FOR-CHARACTER. Do NOT correct spelling, grammar, facts, or math errors. Do NOT paraphrase, summarize, or reword anything.
2. Write mathematical equations and symbols in standard LaTeX exactly as written by the student.
3. If words are crossed out, transcribe them inside `[struck: ...]` if readable. If a word cannot be read, write `[illegible]`.
4. If a question includes a diagram, graph, circuit, table, or sketch, list every written label verbatim and provide a precise, objective visual description of every shape, arrow, axis, and connection so an evaluator who cannot see the PDF can grade it accurately.
5. Do NOT grade, score, or comment on whether the student's answer is right or wrong."""

# Additional extraction guidelines for ordered content blocks, segmentation, and forensic transcription
ADDITIONAL_EXTRACTION_GUIDELINES = """
TASK GUIDELINES FOR DIGITIZATION & ORDERED CONTENT BLOCKS:

Keep JSON concise and factual. Do NOT emit reasoning commentary or duplicate identical content across redundant summary fields (leave `table_headers`, `table_rows`, `exact_labels_written`, and `detailed_description` empty whenever `structured_table` or `structured_diagram` is populated—downstream assembly computes them deterministically).

1. SEQUENTIAL CONTENT BLOCKS & PRECISE READING ORDER:
- Every answer in `answers` must contain an ordered list of `content_blocks` matching exact top-to-bottom physical placement on the page.
- Never bunch visuals at the top or bottom—interleave `text` and `visual` blocks in exact reading order.

2. STRICT VERBATIM TRANSCRIPTION & INCOMPLETE ANSWERS:
- Transcribe word-for-word, character-for-character preserving spelling mistakes, grammar flaws, repeated words, abbreviations, numbers, equations, and abrupt incomplete fragments.
- Never paraphrase, summarize, correct mistakes, or complete unfinished answers from textbook knowledge.
- Blank questions get an empty `content_blocks` list.

3. UNCERTAINTY & CROSSED-OUT TEXT:
- Enclose readable crossed-out text in `[struck: ...]`.
- Mark genuinely unreadable handwriting as `[illegible]`, preserve surrounding readable words, and never guess or invent words.

4. MATHEMATICAL NOTATION:
- Transcribe formulas and symbols in standard LaTeX (`$...$` or `$$...$$`) preserving any student errors.

5. STRICT TABLE EXTRACTION (`visual_type: "table"`):
- Populate `table_headers` with the exact column titles from the top row of the table (left-to-right). Do NOT put headers inside `table_rows[0]` with blank `table_headers`.
- Populate `table_rows` with ONE entry per distinct horizontal table row / comparison point top-to-bottom.
- Look VERY CAREFULLY at faint horizontal pen/pencil divider lines and independent phrases (even near the bottom of the table):
  - Keep wrapped continuation lines of the same single sentence inside the same cell (with `\n`).
  - Start a NEW `table_rows` entry whenever columns begin a separate independent statement, clause, or comparison point below a horizontal divider or visual break—NEVER merge two distinct comparison points into one row.
- Preserve empty cells as `""`, keep spelling mistakes and line breaks verbatim, and NEVER move content across columns even if placed under the wrong header.
- Set `detailed_description` to a concise summary of column/row counts and key layout without repeating all cell text.

6. STRUCTURED DIAGRAM & FIGURE EXTRACTION (`visual_type: "block_diagram"`, `"flowchart"`, `"circuit"`, `"uml_diagram"`, `"graph"`, etc., populate `structured_diagram`):
- Provide a concise factual `visual_description` covering:
  (A) apparent subject (do not invent type if unclear),
  (B) all visible components with exact student-written labels (preserve typos such as misspelled terms),
  (C) spatial placement and container nesting (above/below/side-by-side/enclosed inside outer box),
  (D) explicit arrow & line relationships (start box, end box, `one_way` vs `bidirectional` vs `undirected`, orientation, whether it hits box/boundary/another arrow—never collapse into "components are interconnected"),
  (E) ALL student mistakes (wrong arrows, misplaced boxes, misspelled labels, missing components) WITHOUT correcting them.
- Populate `components` (`id`: `'component_1'`, ..., exact `label`, `position`, `container_id` if nested inside another box), `connections` (`source`, `target`, `direction`: `'one_way'|'bidirectional'|'undirected'`, `orientation`: `'vertical'|'horizontal'|'diagonal'`, `label`, `uncertain`), `labels`, and `uncertain_elements`.

7. QUESTION DETECTION & METADATA:
- Preserve exact question labels (`'1'`, `'2(a)'`, `'Q3'`), handle multi-page answers with ordered `page_numbers`, extract cover `student_metadata` if written (else `null`), record `total_pages_processed`, and NEVER evaluate or grade answers.
"""

TARGETED_TABLE_REEXTRACT_PROMPT = """Transcribe ONLY the table on page {page_number} for Question {question_number} verbatim.
Previous validation flagged these issues: {issues}.

Rules:
1. Put the column titles from the top row in `headers` (left-to-right). Do NOT leave `headers` empty when column titles exist.
2. Put EVERY distinct horizontal table row / comparison point into its own separate entry in `rows` top-to-bottom.
3. Inspect EVERY faint horizontal pen or pencil divider line carefully, especially near the bottom of the table:
   - Keep wrapped continuation lines of the same single sentence inside the same cell.
   - Start a NEW entry in `rows` whenever columns begin a separate independent statement, clause, or comparison point below a horizontal divider or spacing break. Never merge two distinct comparison points into one row.
4. Keep student wording, capitalization, spelling mistakes, empty cells (`""`), and column placement verbatim without correcting or moving points between columns."""

TARGETED_DIAGRAM_REEXTRACT_PROMPT = """You are re-extracting a SINGLE handwritten diagram on page {page_number} for Question {question_number}.
Previous validation flagged these issues: {issues}.

Inspect the attached high-resolution page image carefully and return ONLY the corrected StructuredDiagram JSON:
1. List every drawn box/component in `components` (`id`: 'component_1', ..., exact student-written `label`, `position`, and `container_id` if enclosed inside an outer box).
2. Trace EVERY visible arrow and connector line into `connections` with exact `source`, `target` component IDs, exact `direction` ('one_way', 'bidirectional', or 'undirected'), and `orientation` ('vertical', 'horizontal', 'diagonal').
3. Summarize subject, containment, connections, and any student mistakes faithfully in `visual_description` without correcting errors using textbook knowledge."""

def get_system_instruction() -> str:
    """Returns the verbatim system instruction required by Phase 1 specification."""
    return EXACT_SYSTEM_INSTRUCTION

def get_combined_prompt() -> str:
    """Returns full guidance combined with the exact system instruction."""
    return f"{EXACT_SYSTEM_INSTRUCTION}\n\n{ADDITIONAL_EXTRACTION_GUIDELINES}"

def get_langchain_prompt_template() -> ChatPromptTemplate:
    """
    Returns a LangChain ChatPromptTemplate configured with the exact forensic prompt.
    Enables modular prompt composition and orchestration within LangChain.
    """
    system_message = SystemMessagePromptTemplate.from_template(EXACT_SYSTEM_INSTRUCTION)
    human_message = HumanMessagePromptTemplate.from_template(
        "{additional_guidelines}\n\n"
        "Process the attached complete PDF answer sheet and return the full verbatim extraction with ordered content_blocks conforming strictly to the requested schema."
    )
    return ChatPromptTemplate.from_messages([system_message, human_message])
