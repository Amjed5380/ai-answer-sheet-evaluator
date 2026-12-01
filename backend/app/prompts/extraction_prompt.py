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

1. SEQUENTIAL CONTENT BLOCKS & PRECISE READING ORDER:
- Every answer in `answers` must contain an ordered list of `content_blocks`.
- Maintain the EXACT chronological, top-to-bottom reading sequence in which text and visuals appear on the page.
- IF A STUDENT WRITES TEXT, DRAWS A FIGURE, AND WRITES MORE TEXT BELOW IT:
  - Block 1 (`type: "text"`): The text written before/above the figure.
  - Block 2 (`type: "visual"`): The figure with `visual_type`, `exact_labels_written`, and `detailed_description`.
  - Block 3 (`type: "text"`): The text written after/below the figure.
- NEVER append or bunch all visual figures at the bottom or top of the answer. Visuals must be positioned exactly where they occur in the flow of the student's writing.
- If an answer has multiple figures interspersed with text, produce alternating text and visual blocks matching their physical placement.

2. STRICT VERBATIM TRANSCRIPTION & INCOMPLETE ANSWERS:
- Copy the student's writing word-for-word, character-for-character.
- PRESERVE ALL ERRORS: spelling mistakes, grammatical flaws, repeated words (e.g., "in the the array"), unfinished words, and incorrect factual statements.
- INCOMPLETE ANSWERS & FRAGMENTS: If an answer stops abruptly mid-sentence, mid-equation, or ends with an incomplete expression (e.g. running out of time or space), transcribe exactly where it stops. NEVER complete sentences, never fill in missing words, and never infer the student's intent.
- If a question response is blank or empty, provide an empty list of content blocks or a single empty text block.

3. UNCERTAINTY & CROSSED-OUT TEXT:
- Readable crossed-out text must be enclosed inside `[struck: ...]` (e.g., `[struck: invalid assumption]`).
- Genuinely unreadable handwriting must be marked as `[illegible]`. Do NOT guess or hallucinate unreadable words. Always preserve any readable words immediately surrounding the illegible portion.

4. MATHEMATICAL NOTATION:
- Transcribe mathematical formulas, symbols, and expressions in standard LaTeX (inline `$x^2 + y^2 = r^2$` or block `$$\\int f(x) dx$$`).
- Preserve any algebraic or arithmetic errors made by the student without correcting them.

5. OBJECTIVE VISUAL EXTRACTION:
- For any visual element (diagram, circuit, flowchart, graph, table, sketch, block diagram):
  - `type`: "visual"
  - `visual_type`: specific visual classification (e.g. "flowchart", "circuit", "graph", "table", "block diagram", "binary tree", "sketch").
  - `exact_labels_written`: list of EVERY exact label, variable, text, number, pin name, or unit written by the student in or adjacent to the visual.
  - `detailed_description`: an objective, highly detailed description of visible shapes, arrows, arrow directions, lines, curves, axes, axis labels, intersection points, components, connections, table rows, and columns so an evaluator who cannot see the PDF can understand it completely. Do not grade the drawing.

6. QUESTION DETECTION & MULTI-PAGE CONTINUITY:
- Detect question identifiers as written (e.g., '1', '2(a)', '2 (b)', 'Q3', '3.', 'a)', 'i)', 'ii)').
- Associate all content blocks with the correct question number.
- Handle answers continuing across multiple pages: keep the chronological order of blocks intact and list all relevant page numbers in `page_numbers`.

7. METADATA & ZERO EVALUATION:
- Extract student name and roll/registration number if written on the cover/top of the answer sheet; otherwise null.
- Record `total_pages_processed`.
- ABSOLUTELY NO EVALUATION: Do NOT grade, assign marks, judge correctness, or comment on whether answers are correct or incorrect.
"""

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
