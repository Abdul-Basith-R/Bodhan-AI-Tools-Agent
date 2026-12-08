"""Regression tests for what the first live run of the regional suite exposed (8 Dec)."""
from __future__ import annotations

import json

import httpx
import pytest

from bodhan_mcp.client import BodhanClient
from bodhan_mcp.langnames import correct_language_names, languages_named
from bodhan_mcp.text import speech_match
from bodhan_mcp.tools.translate import name_review, sounds_present
from bodhan_mcp.translit import romanise, skeleton
from test_agent_e2e import Step, last_results, run  # noqa: F401  (run is a fixture)

# (task as typed, Indic-Translate's English as seen live, what it must become)
LIVE_TASKS = [
    ("இந்த ஆடியோவில் என்ன சொல்லப்படுகிறது என்று தமிழில் எழுதிக் கொடுங்கள்",
     "write what is said in this audio in hindi", "write what is said in this audio in Tamil"),
    ("இந்தக் கூட்டக் குறிப்பைத் தமிழில் மொழிபெயர்த்துக் கொடுங்கள்",
     "translate this meeting note to english", "translate this meeting note to Tamil"),
    ("इस पाठ का सारांश हिंदी में बोलकर सुनाओ, एक मिनट से कम में",
     "summarize this lesson in english by speaking it out loud less than a minute",
     "summarize this lesson in Hindi by speaking it out loud less than a minute"),
    ("इसे भोजपुरी में बोलकर सुनाओ", "play this in english", "play this in Bhojpuri"),
    ("ఈ పత్రాన్ని తెలుగులోకి అనువదించండి", "translate this document to english", "translate this document to Telugu"),
    ("ಈ ಚಿತ್ರದಲ್ಲಿರುವ ಪಠ್ಯವನ್ನು ಕನ್ನಡಕ್ಕೆ ಅನುವಾದಿಸಿ", "translate this image text to english",
     "translate this image text to Kannada"),
    ("ഈ കുറിപ്പ് മലയാളത്തിൽ വായിച്ചു കേൾപ്പിക്കൂ", "read this note in english", "read this note in Malayalam"),
    ("या फोटोत काय लिहिले आहे ते मराठीत सांगा", "tell me what is written in this photo in english",
     "tell me what is written in this photo in Marathi"),
    ("આ લખાણનું ગુજરાતીમાં ભાષાંતર કરો", "translate this text to english", "translate this text to Gujarati"),
    ("اس تحریر کا اردو میں ترجمہ کریں", "translate this article to english", "translate this article to Urdu"),
    ("ଏହାକୁ ଓଡ଼ିଆରେ ପଢ଼ି ଶୁଣାନ୍ତୁ", "read this in english and play it", "read this in Odia and play it"),
    # correct translations stay as they are
    ("இந்த அறிவிப்பை ஆங்கிலத்தில் மொழிபெயர்த்துக் கொடுங்கள்", "translate this announcement to english",
     "translate this announcement to english"),
    ("इस ऑडियो में क्या कहा गया है? मुझे अंग्रेज़ी में बताओ", "what is said in this audio. tell me in english",
     "what is said in this audio. tell me in english"),
    ("ये क्या है?", "What is this?", "What is this?"),
]


@pytest.mark.parametrize("original,translated,expected", LIVE_TASKS)
def test_language_names_in_task_translations_are_corrected(original, translated, expected) -> None:
    assert correct_language_names(translated, languages_named(original))[0] == expected


def test_language_name_edge_cases() -> None:
    assert languages_named("இந்தியாவில் உள்ள இந்திய அரசு") == []      # India, Indian: not Hindi
    assert languages_named("தமிழ்நாடு அரசு") == []                   # Tamil Nadu: not the language
    assert languages_named("இந்த தமிழ் ஆடியோவை இந்தியில் மொழிபெயர்") == ["ta", "hi"]
    fixed, changes = correct_language_names("translate this english audio into hindi", ["ta", "hi"])
    assert fixed == "translate this Tamil audio into hindi" and changes == ["'english' -> 'Tamil'"]


def test_romanisation_and_sound_skeletons() -> None:
    assert romanise("தமிழில்") == "tamizhil" and romanise("हिंदी") == "himdii"
    for script_form in ("హైదరాబాద్‌లో", "ஹைதராபாத்", "हैदराबाद", "حیدرآباد"):
        assert skeleton("Hyderabad") in skeleton(script_form)
    assert skeleton("New York") != skeleton("Hyderabad")
    assert skeleton("Lakshmi") == skeleton("லட்சுமி") == skeleton("लक्ष्मी")


def test_names_check_catches_the_live_hyderabad_swap() -> None:
    telugu = "హైదరాబాద్ వెళ్లే రైలు నాలుగో నంబర్ ప్లాట్‌ఫారం నుండి ఆరున్నరకు బయలుదేరుతుంది"
    review, checked = name_review(telugu, "The train going to New York will leave from platform four.", "en", "te")
    assert checked == 1 and "New York" in review[0]
    assert name_review(telugu, "The train to Hyderabad leaves from platform four.", "en", "te")[0] == []
    review, _ = name_review("Dr. Ravi Kumar from Hyderabad will visit.", "டாக்டர் ரவி குமார் நியூயார்க்கிலிருந்து வருவார்.",
                            "ta", "en")
    assert "Hyderabad" in review[0] and "Ravi" not in review[0]
    assert sounds_present("Government Hospital", "அரசு மருத்துவமனை") is None  # translated words: not judged


def test_speech_check_ignores_spelling_variants_but_catches_loops_and_allows_spoken_numbers() -> None:
    ref = "किसानों को मिट्टी की जांच करानी चाहिए। मिट्टी की जांच से पता चलता है कि कौन से पोषक तत्व कम हैं।"
    heard = ref.replace("जांच", "जाँच")  # Indic-Transcribe's spelling, seen live
    assert speech_match(ref, heard, "Devanagari")["passed"]
    looped = heard + " पोषक तत्व कम हैं पोषक तत्व कम हैं पोषक तत्व कम हैं"
    assert not speech_match(ref, looped, "Devanagari")["passed"]
    phone = "சந்தேகங்களுக்கு 98765 43210 என்ற எண்ணை அழைக்கவும்."
    spoken = ("சந்தேகங்களுக்கு ஒன்பது எட்டு ஏழு ஆறு ஐந்து நான்கு மூன்று இரண்டு ஒன்று பூஜ்ஜியம் "
              "என்ற எண்ணை அழைக்கவும்.")
    assert speech_match(phone, spoken, "Tamil")["passed"]


def test_rate_limit_waits_longer_and_succeeds(settings, fake_api, monkeypatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr("bodhan_mcp.client.time.sleep", waits.append)
    client = BodhanClient(settings, transport=httpx.MockTransport(fake_api.handler))
    fake_api.fail_queue = [(429, {"error": {"message": "Maximum rate limit reached"}})] * 4
    assert client.translate("The bus leaves at seven.", "hi").data["content"]
    assert len(waits) == 4 and waits[-1] >= 24  # 3, 6, 12, 24 s (+ jitter)


def test_empty_translation_is_not_cached(settings, fake_api, monkeypatch) -> None:
    monkeypatch.setattr("bodhan_mcp.client.time.sleep", lambda _s: None)
    client = BodhanClient(settings, transport=httpx.MockTransport(fake_api.handler))
    fake_api.translation_overrides = {"Hello there.": ""}
    assert client.translate("Hello there.", "hi").data["content"] == ""
    fake_api.translation_overrides = {}
    assert client.translate("Hello there.", "hi").data["content"]  # asked again, not replayed


def test_tamil_task_gets_corrected_names_and_romanised_copy(run, fake_api) -> None:
    task = "இந்தக் கூட்டக் குறிப்பைத் தமிழில் மொழிபெயர்த்துக் கொடுங்கள்"
    fake_api.translation_overrides = {task: "translate this meeting note to english"}
    steps: list[Step] = [lambda m: [("finish", {"status": "impossible", "answer": "Stopping the test here."})]]
    code, report, out, llm = run(task, [], steps)
    msg = llm.seen[0][1]["content"]
    assert "translate this meeting note to Tamil" in msg
    assert "LANGUAGES NAMED IN THE ORIGINAL (found by code, reliable): Tamil" in msg
    assert "ROMANISED BY CODE" in msg and "tamizhil" in msg
    event = next(json.loads(x) for x in (out / "trace.jsonl").read_text(encoding="utf-8").splitlines()
                 if '"task_translation"' in x)
    assert event["corrections"] == ["'english' -> 'Tamil'"]


def test_files_made_but_not_listed_are_bounced_then_attached(run, tmp_path) -> None:
    note = tmp_path / "n.txt"
    note.write_text("The ration shop opens at nine.", encoding="utf-8")
    steps: list[Step] = [
        lambda m: [("submit_plan", {"goal": "Hindi text", "steps": ["translate_text"],
                                    "deliverables": ["Hindi text"]})],
        lambda m: [("translate_text", {"text_path": str(note), "target_language": "hi"})],
        lambda m: [("finish", {"status": "completed", "answer": "It says the shop opens at nine."})],
        lambda m: [("finish", {"status": "completed", "answer": "It says the shop opens at nine.", "artifacts": []})],
    ]
    code, report, out, llm = run("Translate this into Hindi", [note], steps)
    bounce = json.loads(llm.seen[3][-1]["content"])
    assert "n_hi.txt" in bounce["error"]["message"]
    assert code == 0 and [d["language"] for d in report["deliverables"]] == ["hi"]
    assert any("attached" in n for n in report["notes"])


def test_answer_without_reading_the_inputs_is_only_partial(run, tmp_path) -> None:
    note = tmp_path / "n.txt"
    note.write_text("The ration shop opens at nine.", encoding="utf-8")
    steps: list[Step] = [
        lambda m: [("inspect_media", {"path": str(note)})],
        lambda m: [("finish", {"status": "completed", "answer": "It is already English.", "artifacts": []})],
        lambda m: [("finish", {"status": "completed", "answer": "It is already English.", "artifacts": []})],
    ]
    code, report, out, llm = run("Translate this into Gujarati", [note], steps)
    assert report["status"] == "partial" and any("without any model" in n for n in report["notes"])


def test_medical_note_uses_the_input_label(run, tmp_path) -> None:
    label = tmp_path / "label.txt"
    label.write_text("Paracetamol tablets, 500 mg. Do not take more than 8 tablets in 24 hours. Ask a doctor.",
                     encoding="utf-8")
    steps: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(label), "target_language": "hi"})],
        lambda m: [("finish", {"status": "completed", "answer": "Translated.",
                               "artifacts": [last_results(m)[0]["data"]["translation_path"]]})],
    ]
    code, report, out, llm = run("Translate this into Hindi", [label], steps)
    assert any("medical" in n for n in report["notes"])
