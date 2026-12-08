from bodhan_mcp.formats.markdown import chunk_for_translation, parse_markdown, parse_table, structure_counts
from bodhan_mcp.formats.subtitles import Cue, parse_srt, to_srt, window_to_cues
from bodhan_mcp.lang.numbers import extract_numbers, missing_numbers
from bodhan_mcp.lang.script import guess_language, has_indic_script
from bodhan_mcp.speech_text import cer, chunk_for_tts, repeated_phrases
from bodhan_mcp.text import halve, split_sentences


def test_split_sentences_handles_danda_and_urdu() -> None:
    s = "यह पहला वाक्य है। यह दूसरा है॥ This is third. Is it fourth? اردو جملہ۔ آخری"
    assert split_sentences(s) == [
        "यह पहला वाक्य है।", "यह दूसरा है॥", "This is third.", "Is it fourth?", "اردو جملہ۔", "آخری",
    ]


def test_decimals_are_not_sentence_breaks() -> None:
    assert split_sentences("Pi is 3.14 roughly. Next.") == ["Pi is 3.14 roughly.", "Next."]


def test_tts_chunks_respect_limit_and_never_split_words() -> None:
    sentence = "Photosynthesis turns light, water and carbon dioxide into glucose and oxygen. "
    text = sentence * 30 + "\n\n" + "A" * 10 + " " + "word " * 120
    chunks = chunk_for_tts(text, max_chars=120)
    assert all(len(c) <= 120 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_tts_chunks_do_not_merge_paragraphs() -> None:
    chunks = chunk_for_tts("Short one.\n\nShort two.", max_chars=200)
    assert chunks == ["Short one.", "Short two."]


def test_markdown_table_is_one_chunk_and_code_is_kept() -> None:
    md = ("# Title\n\nIntro paragraph.\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n\n"
          "```python\nprint(1)\n```\n\n$$E = mc^2$$\n\nOutro.")
    blocks = parse_markdown(md)
    assert [b.kind for b in blocks] == ["heading", "paragraph", "table", "code", "math", "paragraph"]
    chunks = chunk_for_translation(blocks, max_chars=500)
    assert [c.kind for c in chunks] == ["text", "table", "keep", "keep", "text"]
    assert parse_table(chunks[1].text) == [["A", "B"], ["---"], ["1", "2"], ["3", "4"]]


def test_long_paragraph_is_split_at_sentences() -> None:
    para = "One two three four five. " * 200
    chunks = chunk_for_translation(parse_markdown(para), max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_structure_counts() -> None:
    md = "# H\n\n## H2\n\n| a | b |\n| - | - |\n\nArea $A = \\pi r^2$.\n\n$$x$$"
    counts = structure_counts(md)
    assert counts["headings"] == 2 and counts["tables"] == 1 and counts["inline_math"] == 1
    assert counts["math_blocks"] == 1


def test_numbers_normalise_across_scripts() -> None:
    found = extract_numbers("१२३ and ௧௨ and ৩.৫ and 1,00,000 and 2,500")
    assert found == ["123", "12", "3.5", "100000", "2500"]
    assert missing_numbers("Pay 450 on 12/03", "४५० भुगतान") == ["12/03"]


def test_guess_language_unique_and_shared_scripts() -> None:
    samples = {
        "வணக்கம் உலகம்": "ta", "నమస్కారం ప్రపంచం": "te", "ನಮಸ್ಕಾರ ಜಗತ್ತು": "kn",
        "നമസ്കാരം ലോകം": "ml", "નમસ્તે દુનિયા": "gu", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ": "pa", "ନମସ୍କାର ଦୁନିଆ": "or",
        "নমস্কার পৃথিবী": "bn", "नमस्ते दुनिया": "hi", "السلام علیکم": "ur", "hello world": "en",
    }
    for text, code in samples.items():
        assert guess_language(text).best == code, text
    assert guess_language("नमस्ते दुनिया").ambiguous is True
    assert guess_language("வணக்கம்").ambiguous is False
    assert guess_language("আমি অসমীয়া ভাষাৰ ছাত্ৰ").best == "as"


def test_has_indic_script() -> None:
    assert not has_indic_script("Price is ₹100 for the café")
    assert has_indic_script("Hello नमस्ते")
    assert has_indic_script("آخری")


def test_cer_ignores_punctuation_case_and_digit_script() -> None:
    assert cer("Hello, World! 42", "hello world ४२") == 0.0
    assert 0.0 < cer("abcdef", "abcxef") < 0.2


def test_repetition_is_detected() -> None:
    ref = "the school library opens at nine every day"
    hyp = "the school library opens at nine every day at nine every day"
    assert repeated_phrases(ref, hyp)
    assert repeated_phrases(ref, ref) == []


def test_halve_prefers_sentence_boundary() -> None:
    a, b = halve("First sentence here. Second sentence here. Third one. Fourth one.")
    assert a.endswith(".") and b and (a + " " + b).count(".") == 4


def test_srt_round_trip_and_cue_timing() -> None:
    cues = window_to_cues(10.0, 20.0, "First sentence. A much longer second sentence follows here.")
    assert cues[0].start == 10.0 and cues[-1].end == 20.0
    assert all(c.start < c.end for c in cues)
    srt = to_srt(cues + [Cue(20.0, 25.5, "Last")])
    parsed = parse_srt(srt)
    assert [c.text for c in parsed] == [c.text for c in cues] + ["Last"]
    assert parsed[-1].end == 25.5
