from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.services.question_paper_service import canonicalize_question_key

DEFAULT_SIMILARITY_CONFIG: Dict[str, Any] = {
    "weights": {
        "ngram": 0.40,
        "jaccard": 0.15,
        "rare_phrase": 0.30,
        "shared_mistake": 0.15,
    },
    "thresholds": {
        "moderate": 0.35,
        "high": 0.65,
    },
    "min_phrase_words": 4,
    "min_question_flag_score": 0.35,
}

# Light grammatical glue words omitted ONLY for content-token Jaccard / IDF weighting;
# preserved intact inside word N-grams (2, 3, 5) to capture exact consecutive phrasing.
_GLUE_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "do", "does", "did", "each", "for", "from", "had", "has", "have",
    "he", "her", "here", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "may", "might", "more", "most", "must", "no", "not", "of", "on",
    "or", "other", "our", "out", "over", "same", "shall", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "up", "used", "using", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "you",
    "your", "ie", "eg", "etc",
}

_GENERIC_FEEDBACK_NOISE: Set[str] = {
    "missing", "incomplete", "not attempted", "no answer", "did not", "partially",
    "marks reduced", "marks deducted", "omitted", "points missing", "not addressed",
}


@dataclass
class TokenSpan:
    text: str
    start: int
    end: int


@dataclass
class ExtractedQuestionAnswer:
    q_no: str
    sub_q: str
    label: str
    text: str
    pages: List[int] = field(default_factory=list)
    mistakes: List[str] = field(default_factory=list)


def _format_q_label(q_no: str, sub_q: str) -> str:
    return f"{q_no}({sub_q})" if sub_q else q_no


def flatten_answer_block_text(ans: Dict[str, Any]) -> str:
    """Extract clean deterministic plain text from one Gemini extracted answer dict."""
    parts: List[str] = []
    blocks = ans.get("content_blocks") or []
    for blk in blocks:
        btype = blk.get("type") or "text"
        if btype == "table":
            st = blk.get("structured_table") or {}
            headers = [str(h.get("text") or "").strip() for h in (st.get("headers") or []) if h.get("text")]
            if headers:
                parts.append(" | ".join(headers))
            logical_pts = st.get("logical_points") or []
            if logical_pts:
                for lp in logical_pts:
                    row_cells = [str(c.get("text") or "").strip() for c in (lp.get("cells") or []) if c.get("text")]
                    if row_cells:
                        parts.append(" | ".join(row_cells))
            else:
                for row in (blk.get("table_rows") or []):
                    row_str = " | ".join(str(x).strip() for x in row if str(x).strip())
                    if row_str:
                        parts.append(row_str)
        elif btype == "visual":
            sd = blk.get("structured_diagram") or {}
            desc = (sd.get("visual_description") or blk.get("detailed_description") or "").strip()
            if desc:
                parts.append(desc)
            labels = [str(c.get("label") or "").strip() for c in (sd.get("components") or []) if c.get("label")]
            if not labels:
                labels = [str(l).strip() for l in (blk.get("exact_labels_written") or []) if str(l).strip()]
            if labels:
                parts.append(", ".join(labels))
        else:
            txt = (blk.get("text") or "").strip()
            if txt:
                parts.append(txt)

    if not parts and ans.get("verbatim_text"):
        parts.append(str(ans["verbatim_text"]).strip())

    return "\n".join(parts).strip()


def extract_question_answer_map(
    extracted_data: Optional[Dict[str, Any]],
    evaluations: Optional[Sequence[Any]] = None,
) -> Dict[Tuple[str, str], ExtractedQuestionAnswer]:
    """
    Build a canonical question-keyed dict `(q_no, sub_q) -> ExtractedQuestionAnswer`
    reusing persisted Gemini `extracted_data` and persisted `Evaluation` mistake notes.
    """
    if not extracted_data or not isinstance(extracted_data, dict):
        return {}

    eval_mistakes_map: Dict[Tuple[str, str], List[str]] = {}
    for ev in evaluations or []:
        eq_no = str(getattr(ev, "question_number", "") or "").strip()
        esub = str(getattr(ev, "sub_question", "") or "").strip().lower()
        cq, cs = canonicalize_question_key(f"{eq_no}({esub})" if esub else eq_no)
        ev_data = getattr(ev, "evidence", None) or {}
        collected: List[str] = []
        for item in (ev_data.get("incorrect_points") or []):
            s = str(item).strip()
            if s and not any(noise in s.lower() for noise in _GENERIC_FEEDBACK_NOISE):
                collected.append(s)
        for cat in (ev_data.get("categories") or []):
            for u in (cat.get("scoring_units") or []):
                awd = float(u.get("marks_awarded") or 0.0)
                avail = float(u.get("marks_available") or 0.0)
                note = str(u.get("missing_or_incorrect") or "").strip()
                if 0.0 < awd < avail and note and not any(noise in note.lower() for noise in _GENERIC_FEEDBACK_NOISE):
                    collected.append(note)
        if collected:
            eval_mistakes_map[(cq, cs)] = list(dict.fromkeys(collected))

    out: Dict[Tuple[str, str], ExtractedQuestionAnswer] = {}
    for ans in extracted_data.get("answers") or []:
        raw_q = str(ans.get("question_number") or "").strip()
        q_no, sub_q = canonicalize_question_key(raw_q)
        if not q_no or q_no == "unknown":
            continue
        text = flatten_answer_block_text(ans)
        if not text:
            continue

        pages: List[int] = []
        for blk in (ans.get("content_blocks") or []):
            p = blk.get("page_number")
            if isinstance(p, int) and p >= 1 and p not in pages:
                pages.append(p)
        if not pages:
            pages = [1]

        key = (q_no, sub_q)
        if key not in out:
            out[key] = ExtractedQuestionAnswer(
                q_no=q_no,
                sub_q=sub_q,
                label=_format_q_label(q_no, sub_q),
                text=text,
                pages=sorted(pages),
                mistakes=eval_mistakes_map.get(key, []),
            )
        else:
            out[key].text = f"{out[key].text}\n{text}".strip()
            out[key].pages = sorted(set(out[key].pages + pages))
            for m in eval_mistakes_map.get(key, []):
                if m not in out[key].mistakes:
                    out[key].mistakes.append(m)

    return out


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#]{1,}")


def tokenize_with_spans(text: str) -> List[TokenSpan]:
    """Tokenize into lowercase alphanumeric/code tokens while preserving raw character offsets."""
    spans: List[TokenSpan] = []
    for match in _TOKEN_RE.finditer(text or ""):
        tok = match.group(0).lower()
        if tok:
            spans.append(TokenSpan(text=tok, start=match.start(), end=match.end()))
    return spans


def _build_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def build_reference_ngram_blacklist(reference_texts: Sequence[str]) -> Set[Tuple[str, ...]]:
    """
    Collect 3-grams and 5-grams present verbatim in official Question Paper / Marking Scheme / Answer Key
    so standard boilerplate definitions or copied question stems aren't over-penalized as copying.
    """
    blacklist: Set[Tuple[str, ...]] = set()
    for ref in reference_texts or []:
        toks = [t.text for t in tokenize_with_spans(ref)]
        blacklist.update(_build_ngrams(toks, 3))
        blacklist.update(_build_ngrams(toks, 5))
    return blacklist


def _overlap_coefficient_multiset(grams_a: List[Tuple[str, ...]], grams_b: List[Tuple[str, ...]], exclude: Optional[Set[Tuple[str, ...]]] = None) -> float:
    """Dice-Sorensen similarity between N-gram multisets, ignoring blacklisted reference N-grams when possible."""
    if not grams_a or not grams_b:
        return 0.0
    fa = Counter(g for g in grams_a if not exclude or g not in exclude)
    fb = Counter(g for g in grams_b if not exclude or g not in exclude)
    if not fa or not fb:
        return 0.0
    shared = sum(min(fa[g], fb[g]) for g in fa.keys() & fb.keys())
    total = sum(fa.values()) + sum(fb.values())
    return round((2.0 * shared) / total, 4) if total > 0 else 0.0


def find_exact_matching_phrases(
    text_a: str,
    text_b: str,
    spans_a: List[TokenSpan],
    spans_b: List[TokenSpan],
    min_words: int = 4,
    blacklist: Optional[Set[Tuple[str, ...]]] = None,
    idf_map: Optional[Dict[Tuple[str, ...], float]] = None,
) -> List[Dict[str, Any]]:
    """
    Identify maximal exact consecutive matching word sequences (`>= min_words`) between Answer A and Answer B,
    returning original text snippets and exact character spans for side-by-side UI highlighting.
    """
    toks_a = [s.text for s in spans_a]
    toks_b = [s.text for s in spans_b]
    if len(toks_a) < min_words or len(toks_b) < min_words:
        return []

    # Index positions of min_words-gram anchors in B
    b_index: Dict[Tuple[str, ...], List[int]] = {}
    for j in range(len(toks_b) - min_words + 1):
        gram = tuple(toks_b[j : j + min_words])
        b_index.setdefault(gram, []).append(j)

    candidates: List[Tuple[int, int, int, int]] = []  # (len_words, i_start, j_start, j_end)
    used_a: Set[int] = set()

    i = 0
    while i <= len(toks_a) - min_words:
        if i in used_a:
            i += 1
            continue
        seed = tuple(toks_a[i : i + min_words])
        b_starts = b_index.get(seed)
        if not b_starts:
            i += 1
            continue

        best_len = 0
        best_j = -1
        for j in b_starts:
            k = min_words
            while (i + k) < len(toks_a) and (j + k) < len(toks_b) and toks_a[i + k] == toks_b[j + k]:
                k += 1
            if k > best_len:
                best_len = k
                best_j = j

        if best_len >= min_words and best_j >= 0:
            content_words = [t for t in toks_a[i : i + best_len] if t not in _GLUE_STOPWORDS]
            # Require at least 2 meaningful content words in a matching phrase
            if len(content_words) >= 2:
                candidates.append((best_len, i, best_j, best_j + best_len))
                for pos in range(i, i + best_len):
                    used_a.add(pos)
                i += best_len
                continue
        i += 1

    phrases: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()
    for word_len, ia, jb, jb_end in sorted(candidates, key=lambda x: x[0], reverse=True):
        c_start_a = spans_a[ia].start
        c_end_a = spans_a[ia + word_len - 1].end
        c_start_b = spans_b[jb].start
        c_end_b = spans_b[jb_end - 1].end
        snippet = text_a[c_start_a:c_end_a].strip()
        norm_key = " ".join(toks_a[ia : ia + word_len])
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        # Check if entire phrase sits inside official reference 5-grams
        phrase_5 = _build_ngrams(toks_a[ia : ia + word_len], 5)
        is_ref_boilerplate = bool(
            blacklist and phrase_5 and all(g in blacklist for g in phrase_5)
        )
        # Estimate rarity across cohort 3-grams
        phrase_3 = _build_ngrams(toks_a[ia : ia + word_len], 3)
        avg_idf = 1.0
        if idf_map and phrase_3:
            avg_idf = sum(idf_map.get(g, 1.0) for g in phrase_3) / len(phrase_3)

        phrases.append(
            {
                "text": snippet,
                "word_count": word_len,
                "is_distinctive": (not is_ref_boilerplate) and (word_len >= 5 or avg_idf >= 1.25),
                "is_reference_boilerplate": is_ref_boilerplate,
                "rarity_weight": round(avg_idf, 3),
                "a_start": c_start_a,
                "a_end": c_end_a,
                "b_start": c_start_b,
                "b_end": c_end_b,
            }
        )

    return phrases


def _detect_shared_mistakes(
    ans_a: ExtractedQuestionAnswer,
    ans_b: ExtractedQuestionAnswer,
    spans_a: List[TokenSpan],
    spans_b: List[TokenSpan],
    cohort_content_freq: Optional[Counter] = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Detect shared unusual mistakes using:
    1) Persisted `Evaluation.evidence` incorrect statements / partial-deduction concepts.
    2) Unusual non-standard/misspelled token overlaps shared by both answers but rare across cohort
       (e.g., identical typo 'polymorphsim' or identical wrong numeric/identifier token).
    """
    evidence_items: List[Dict[str, Any]] = []
    seen_desc: Set[str] = set()

    # 1. Evaluation-persisted incorrect points overlap
    for m_a in ans_a.mistakes:
        t_a = {t.text for t in tokenize_with_spans(m_a) if t.text not in _GLUE_STOPWORDS and len(t.text) >= 3}
        if len(t_a) < 2:
            continue
        for m_b in ans_b.mistakes:
            t_b = {t.text for t in tokenize_with_spans(m_b) if t.text not in _GLUE_STOPWORDS and len(t.text) >= 3}
            if len(t_b) < 2:
                continue
            inter = t_a & t_b
            union = t_a | t_b
            jacc = len(inter) / len(union) if union else 0.0
            if jacc >= 0.45 and len(inter) >= 2:
                desc = m_a if len(m_a) <= len(m_b) else m_b
                norm = desc.lower().strip()
                if norm not in seen_desc:
                    seen_desc.add(norm)
                    evidence_items.append(
                        {
                            "type": "shared_incorrect_statement",
                            "description": desc,
                            "student_a_note": m_a,
                            "student_b_note": m_b,
                            "confidence": round(min(1.0, 0.55 + jacc * 0.45), 3),
                        }
                    )

    # 2. Cohort-rare unusual non-numeric tokens shared identically by A and B (catches identical typos / invented terms)
    toks_a_set = {s.text for s in spans_a if s.text not in _GLUE_STOPWORDS and len(s.text) >= 6 and s.text.isalpha()}
    toks_b_set = {s.text for s in spans_b if s.text not in _GLUE_STOPWORDS and len(s.text) >= 6 and s.text.isalpha()}
    shared_long = toks_a_set & toks_b_set
    if cohort_content_freq:
        rare_shared = [
            tok for tok in sorted(shared_long)
            if cohort_content_freq.get(tok, 0) <= 2 and (
                tok in " ".join(ans_a.mistakes).lower() or tok in " ".join(ans_b.mistakes).lower()
            )
        ]
        for tok in rare_shared[:4]:
            desc = f"Identical unusual/erroneous term '{tok}' present in wrong-statement context"
            if desc.lower() not in seen_desc:
                seen_desc.add(desc.lower())
                evidence_items.append(
                    {
                        "type": "shared_unusual_term",
                        "description": desc,
                        "token": tok,
                        "confidence": 0.75,
                    }
                )

    if not evidence_items:
        return 0.0, []
    score = min(1.0, 0.45 * len(evidence_items))
    return round(score, 4), evidence_items


def build_cohort_question_stats(
    sheet_maps: Sequence[Dict[Tuple[str, str], ExtractedQuestionAnswer]],
    blacklist: Set[Tuple[str, ...]],
) -> Tuple[
    Dict[Tuple[str, str], Dict[Tuple[str, ...], float]],
    Dict[Tuple[str, str], Counter],
    Dict[Tuple[str, str], int],
]:
    """
    Compute per-question document frequency & IDF over 3-grams and content tokens across the exam cohort.
    """
    q_3gram_df: Dict[Tuple[str, str], Counter] = {}
    q_token_df: Dict[Tuple[str, str], Counter] = {}
    q_doc_counts: Dict[Tuple[str, str], int] = {}

    for smap in sheet_maps:
        for q_key, ans in smap.items():
            q_doc_counts[q_key] = q_doc_counts.get(q_key, 0) + 1
            spans = tokenize_with_spans(ans.text)
            toks = [s.text for s in spans]
            grams3 = {g for g in _build_ngrams(toks, 3) if g not in blacklist}
            content_toks = {t for t in toks if t not in _GLUE_STOPWORDS and len(t) >= 3}

            df3 = q_3gram_df.setdefault(q_key, Counter())
            for g in grams3:
                df3[g] += 1

            dft = q_token_df.setdefault(q_key, Counter())
            for t in content_toks:
                dft[t] += 1

    idf_by_q: Dict[Tuple[str, str], Dict[Tuple[str, ...], float]] = {}
    for q_key, df3 in q_3gram_df.items():
        n_docs = max(1, q_doc_counts.get(q_key, 1))
        idf_map: Dict[Tuple[str, ...], float] = {}
        for g, df in df3.items():
            # Smooth IDF so common cohort phrases drop toward ~0.4 while rare shared phrases score higher
            idf_map[g] = math.log((n_docs + 1.0) / (df + 0.5)) + 0.5
        idf_by_q[q_key] = idf_map

    return idf_by_q, q_token_df, q_doc_counts


def score_question_pair(
    q_key: Tuple[str, str],
    ans_a: ExtractedQuestionAnswer,
    ans_b: ExtractedQuestionAnswer,
    blacklist: Set[Tuple[str, ...]],
    idf_map: Optional[Dict[Tuple[str, ...], float]] = None,
    cohort_token_df: Optional[Counter] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pure algorithmic similarity comparison for ONE matching question between Student A and Student B.
    """
    cfg = config or DEFAULT_SIMILARITY_CONFIG
    weights = cfg.get("weights") or DEFAULT_SIMILARITY_CONFIG["weights"]
    min_words = int(cfg.get("min_phrase_words") or 4)

    spans_a = tokenize_with_spans(ans_a.text)
    spans_b = tokenize_with_spans(ans_b.text)
    toks_a = [s.text for s in spans_a]
    toks_b = [s.text for s in spans_b]

    # 1. Word N-grams (2, 3, 5)
    g2_a, g2_b = _build_ngrams(toks_a, 2), _build_ngrams(toks_b, 2)
    g3_a, g3_b = _build_ngrams(toks_a, 3), _build_ngrams(toks_b, 3)
    g5_a, g5_b = _build_ngrams(toks_a, 5), _build_ngrams(toks_b, 5)

    s2 = _overlap_coefficient_multiset(g2_a, g2_b)
    s3 = _overlap_coefficient_multiset(g3_a, g3_b, exclude=blacklist)
    s5 = _overlap_coefficient_multiset(g5_a, g5_b, exclude=blacklist)
    ngram_score = round(min(1.0, 0.20 * s2 + 0.35 * s3 + 0.45 * s5), 4)

    # 2. Domain-safe Content-token Jaccard
    c_a = {t for t in toks_a if t not in _GLUE_STOPWORDS and len(t) >= 2}
    c_b = {t for t in toks_b if t not in _GLUE_STOPWORDS and len(t) >= 2}
    jaccard_raw = (len(c_a & c_b) / len(c_a | c_b)) if (c_a | c_b) else 0.0

    # Dampen short textbook overlap when no extended distinctive sequence exists
    distinctive_phrases = find_exact_matching_phrases(
        text_a=ans_a.text,
        text_b=ans_b.text,
        spans_a=spans_a,
        spans_b=spans_b,
        min_words=min_words,
        blacklist=blacklist,
        idf_map=idf_map,
    )
    max_phrase_words = max((p["word_count"] for p in distinctive_phrases if not p["is_reference_boilerplate"]), default=0)
    min_tokens = min(len(c_a), len(c_b))
    length_dampener = min(1.0, min_tokens / 12.0) if max_phrase_words < 6 else 1.0
    jaccard_score = round(jaccard_raw * length_dampener, 4)

    # 3. IDF-weighted Rare Phrase overlap
    set_g3_a = {g for g in g3_a if g not in blacklist}
    set_g3_b = {g for g in g3_b if g not in blacklist}
    shared_g3 = set_g3_a & set_g3_b
    union_g3 = set_g3_a | set_g3_b
    if union_g3 and shared_g3:
        weighted_shared = sum((idf_map or {}).get(g, 1.0) for g in shared_g3)
        weighted_union = sum((idf_map or {}).get(g, 1.0) for g in union_g3)
        rare_phrase_score = round(min(1.0, (weighted_shared / weighted_union) if weighted_union > 0 else 0.0), 4)
        # Boost slightly if distinctive multi-word phrases exist outside official reference text
        dist_count = sum(1 for p in distinctive_phrases if p["is_distinctive"])
        if dist_count >= 2:
            rare_phrase_score = round(min(1.0, max(rare_phrase_score, 0.35 + 0.12 * dist_count)), 4)
    else:
        rare_phrase_score = 0.0

    # 4. Shared Unusual Mistakes
    shared_mistake_score, shared_mistakes = _detect_shared_mistakes(
        ans_a, ans_b, spans_a, spans_b, cohort_content_freq=cohort_token_df
    )

    # Combine deterministically
    q_score_raw = (
        float(weights.get("ngram", 0.40)) * ngram_score
        + float(weights.get("jaccard", 0.15)) * jaccard_score
        + float(weights.get("rare_phrase", 0.30)) * rare_phrase_score
        + float(weights.get("shared_mistake", 0.15)) * shared_mistake_score
    )

    # Additional anti-false-positive guard for short un-copied standard textbook definitions:
    # if zero shared mistakes AND max non-boilerplate contiguous overlap < 5 words, cap question score cleanly below moderate flag threshold
    if shared_mistake_score == 0.0 and max_phrase_words < 5 and len(distinctive_phrases) == 0:
        q_score_raw = min(q_score_raw, 0.28)

    question_score = round(max(0.0, min(1.0, q_score_raw)), 4)

    return {
        "question_number": q_key[0],
        "sub_question": q_key[1] or None,
        "question_label": _format_q_label(q_key[0], q_key[1]),
        "question_score": question_score,
        "ngram_score": ngram_score,
        "jaccard_score": jaccard_score,
        "rare_phrase_score": rare_phrase_score,
        "shared_mistake_score": shared_mistake_score,
        "matching_phrases": distinctive_phrases,
        "shared_mistakes": shared_mistakes,
        "a_page_numbers": ans_a.pages,
        "b_page_numbers": ans_b.pages,
        "token_weight": max(1.0, math.sqrt(max(1, min(len(toks_a), len(toks_b))))),
    }


def classify_similarity_risk(
    overall_score: float,
    matching_question_count: int = 0,
    shared_mistake_count: int = 0,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """Classify pairwise similarity conservatively into 'low' | 'moderate' | 'high'."""
    cfg = config or DEFAULT_SIMILARITY_CONFIG
    thresholds = cfg.get("thresholds") or DEFAULT_SIMILARITY_CONFIG["thresholds"]
    high_t = float(thresholds.get("high", 0.65))
    mod_t = float(thresholds.get("moderate", 0.35))

    if overall_score >= high_t or (overall_score >= 0.52 and shared_mistake_count >= 1 and matching_question_count >= 1):
        return "high"
    if overall_score >= mod_t or matching_question_count >= 1:
        return "moderate"
    return "low"
