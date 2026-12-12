"""Local lexical similarity screening; scores are not plagiarism probabilities."""
import math
import re
import unicodedata
from difflib import SequenceMatcher
from nltk.tokenize import RegexpTokenizer
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKENIZER = RegexpTokenizer(r'[^\W_]+', flags=re.UNICODE)
MAX_CHARS = 8000
MIN_WORDS = 3
MAX_SOURCES = 15


def normalize(text):
    if not isinstance(text, str) or len(text) > MAX_CHARS:
        raise ValueError('Text must be a string of at most 8000 characters.')
    words = TOKENIZER.tokenize(unicodedata.normalize('NFKC', text).casefold())
    if len(words) < MIN_WORDS:
        raise ValueError('Each document must contain at least three words.')
    return ' '.join(words)


def windows(text):
    """Use sentence spans and overlapping word windows of length 8–32."""
    result = set()
    for sentence in re.split(r'[.!?\n]+', text):
        words = TOKENIZER.tokenize(unicodedata.normalize('NFKC', sentence).casefold())
        if 8 <= len(words) <= 32:
            result.add(' '.join(words))
    words = normalize(text).split()
    for size in (8, 16, 24, 32):
        if len(words) >= size:
            starts = list(range(0, len(words)-size+1, max(4, size//2)))
            starts.append(len(words)-size)
            result.update(' '.join(words[i:i+size]) for i in starts)
    return sorted(result)


def cosine(a, b, **kwargs):
    vectors = TfidfVectorizer(**kwargs).fit_transform([a, b])
    return float(cosine_similarity(vectors[0], vectors[1])[0, 0]) * 100


def compare(query, source, threshold=75):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError('Threshold must be a finite number between 0 and 100.')
    a, b = normalize(query), normalize(source)
    aw, bw = a.split(), b.split()
    word = cosine(a, b, token_pattern=r'(?u)\b\w+\b', ngram_range=(1, 2))
    char = cosine(a, b, analyzer='char', ngram_range=(3, 5))
    fuzzy = float(fuzz.ratio(a, b))
    document = .55*word + .30*char + .15*fuzzy
    match = SequenceMatcher(None, aw, bw, autojunk=False).find_longest_match()
    exact = ' '.join(aw[match.a:match.a+match.size])
    passage, qa, sb = 0., '', ''
    qw, sw = windows(query), windows(source)
    for q in qw:
        for s in sw:
            # Comparable-length passages only.
            if min(len(q), len(s))/max(len(q),len(s)) < .70:
                continue
            score = fuzz.ratio(q, s)
            if score > passage:
                passage, qa, sb = float(score), q, s
    # Eight consecutive normalized words qualify as an exact passage.
    if match.size >= 8:
        passage, qa, sb = 100., exact, exact
    combined = 100. if a == b else min(100., max(document, passage))
    return {'word_cosine':round(word, 4), 'char_cosine':round(char,4),
            'fuzzy_ratio':round(fuzzy,4), 'document_score':round(document,4),
            'passage_score':round(passage,4), 'score':round(combined,4),
            'longest_exact_words':match.size, 'query_passage':qa, 'source_passage':sb,
            'flagged':round(combined,4)>=threshold}


def scan(query, sources, threshold=75):
    normalize(query)
    if not isinstance(sources, dict) or not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError('Provide one to fifteen named reference documents.')
    results = []
    for name, source in sources.items():
        if not isinstance(name,str) or not name.strip() or len(name)>120:
            raise ValueError('Reference names must contain 1–120 characters.')
        results.append({'source':name, **compare(query, source, threshold)})
    return {'threshold':threshold, 'notice':'Lexical similarity is a review signal, not proof of plagiarism.',
            'results':sorted(results,key=lambda r:(-r['score'],r['source']))}
