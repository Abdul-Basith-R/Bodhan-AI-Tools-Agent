"""Language names, found by code, in a task the user typed in an Indian script.

Live finding (8 Dec): Indic-Translate rewrites the name of a task's own language when translating
the task to English. "தமிழில் எழுதிக் கொடுங்கள்" (write it in Tamil) came back as "write it in
Hindi"; "తెలుగులోకి", "اردو میں", "മലയാളത്തിൽ" (into Telugu / Urdu / Malayalam) all came back as
"to English". The planner then did exactly the wrong thing. Language names are a small closed set,
so code finds them in the original and corrects the translation.
"""
from __future__ import annotations

import re
import unicodedata

from bodhan_mcp.lang.languages import NAMES

# Stems as written in each script (case endings follow: தமிழில், मराठीत, తెలుగులోకి, ಕನ್ನಡಕ್ಕೆ).
NATIVE: dict[str, list[str]] = {
    "en": ["ஆங்கில", "இங்கிலீஷ", "अंग्रेजी", "अंग्रेज़ी", "इंग्लिश", "इंग्रजी", "ఇంగ్లీష", "ఇంగ్లిష", "ఆంగ్ల",
           "ಇಂಗ್ಲಿಷ", "ಇಂಗ್ಲೀಷ", "ಆಂಗ್ಲ", "ഇംഗ്ലീഷ", "ആംഗലേയ", "ইংরেজি", "ইংলিশ", "ইংৰাজী", "અંગ્રેજી", "ઇંગ્લિશ",
           "ਅੰਗਰੇਜ਼ੀ", "ਅੰਗਰੇਜੀ", "ଇଂରାଜୀ", "انگریزی", "انگلش"],
    "ta": ["தமிழ(?!் ?நாட)", "तमिल", "తమిళ", "ತಮಿಳ", "തമിഴ", "তামিল", "તમિલ", "ਤਮਿਲ", "ତାମିଲ", "تامل"],
    # Tamil இந்தி is Hindi, but not in இந்தியா / இந்திய (India, Indian); இந்தியில் (in Hindi) is.
    "hi": ["இந்தி(?!யா|ய(?![ிைுீ]))", "ஹிந்தி", "हिंदी", "हिन्दी", "హిందీ", "ಹಿಂದಿ", "ഹിന്ദി", "হিন্দি",
           "હિન્દી", "હિંદી", "ਹਿੰਦੀ", "ହିନ୍ଦୀ", "ہندی"],
    "te": ["தெலுங்கு", "तेलुगु", "తెలుగు", "ತೆಲುಗು", "തെലുങ്ക", "তেলুগু", "તેલુગુ", "ਤੇਲਗੂ", "ତେଲୁଗୁ", "تیلگو"],
    "kn": ["கன்னட", "कन्नड", "కన్నడ", "ಕನ್ನಡ", "കന്നഡ", "কন্নড", "કન્નડ", "ਕੰਨੜ", "କନ୍ନଡ", "کنڑ"],
    "ml": ["மலையாள", "मलयालम", "మలయాళ", "ಮಲಯಾಳ", "മലയാള", "মালয়ালম", "મલયાલમ", "ਮਲਿਆਲਮ", "ମାଲାୟାଲମ", "ملیالم"],
    "bn": ["வங்காள", "बंगाली", "बांग्ला", "బెంగాలీ", "ಬಂಗಾಳಿ", "ബംഗാളി", "বাংলা(?!দেশ)", "বাঙালি", "બંગાળી", "ਬੰਗਾਲੀ",
           "ବଙ୍ଗଳା", "ବଙ୍ଗାଳୀ", "بنگالی"],
    "gu": ["குஜராத்தி", "गुजराती", "గుజరాతీ", "ಗುಜರಾತಿ", "ഗുജറാത്തി", "গুজরাটি", "ગુજરાતી", "ਗੁਜਰਾਤੀ", "ଗୁଜରାଟୀ", "گجراتی"],
    "pa": ["பஞ்சாபி", "पंजाबी", "పంజాబీ", "ಪಂಜಾಬಿ", "പഞ്ചാബി", "পাঞ্জাবি", "પંજાબી", "ਪੰਜਾਬੀ", "ପଞ୍ଜାବୀ", "پنجابی"],
    "or": ["ஒடியா", "ஒரியா", "ओडिया", "उडिया", "ఒడియా", "ఒరియా", "ಒಡಿಯಾ", "ഒഡിയ", "ওডিয়া", "ওড়িয়া", "ଓଡିଆ", "ઓડિયા",
           "ਉੜੀਆ", "اوڑیہ"],
    "ur": ["உருது", "उर्दू", "ఉర్దూ", "ಉರ್ದು", "ഉറുദു", "উর্দু", "ઉર્દૂ", "ਉਰਦੂ", "ଉର୍ଦ୍ଦୁ", "اردو"],
    "mr": ["மராத்தி", "मराठी", "మరాఠీ", "ಮರಾಠಿ", "മറാഠി", "মারাঠি", "મરાઠી", "ਮਰਾਠੀ", "ମରାଠୀ", "مراٹھی"],
    "bho": ["भोजपुरी", "போஜ்புரி", "భోజ్‌పురి", "ಭೋಜಪುರಿ", "ভোজপুরী", "بھوجپوری"],
    "as": ["অসমীয়া", "असमिया", "அசாமிய"],
    "ne": ["नेपाली", "நேபாளி", "নেপালি"],
    "kok": ["कोंकणी", "ಕೊಂಕಣಿ"],
    "sa": ["संस्कृत", "சமஸ்கிருத", "సంస్కృత", "ಸಂಸ್ಕೃತ", "സംസ്കൃത", "সংস্কৃত"],
    "mai": ["मैथिली"],
    "fr": ["फ्रेंच", "फ़्रेंच", "பிரெஞ்சு", "ఫ్రెంచ్", "ಫ್ರೆಂಚ್", "ഫ്രഞ്ച്", "ফরাসি", "ફ્રેન્ચ", "فرانسیسی"],
}

ENGLISH = {"english": "en", "hindi": "hi", "tamil": "ta", "telugu": "te", "kannada": "kn", "malayalam": "ml",
           "bengali": "bn", "bangla": "bn", "gujarati": "gu", "punjabi": "pa", "odia": "or", "oriya": "or",
           "urdu": "ur", "marathi": "mr", "bhojpuri": "bho", "assamese": "as", "nepali": "ne", "konkani": "kok",
           "sanskrit": "sa", "maithili": "mai", "french": "fr"}
_ENGLISH_RE = re.compile(r"\b(" + "|".join(ENGLISH) + r")\b", re.I)
_EXTRA_NAMES = {"bho": "Bhojpuri", "fr": "French"}
_NUKTAS = dict.fromkeys(map(ord, "़়਼઼଼಼"))


def _fold(text: str) -> str:
    """Decompose and drop nukta marks, so ज़ and ज, ଡ଼ and ଡ compare equal."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).translate(_NUKTAS))


_PATTERNS = {code: re.compile("|".join(_fold(s) for s in stems)) for code, stems in NATIVE.items()}


def english_name(code: str) -> str:
    return _EXTRA_NAMES.get(code) or NAMES.get(code, code)


def languages_named(text: str) -> list[str]:
    """Codes of the languages named in Indian-script text, in order of first mention."""
    folded = _fold(text)
    found = [(m.start(), code) for code, pat in _PATTERNS.items() for m in [pat.search(folded)] if m]
    return [code for _, code in sorted(found)]


def correct_language_names(translation: str, named: list[str]) -> tuple[str, list[str]]:
    """Fix language names in Indic-Translate's English version of a task, using the names code found
    in the original. Changes are made only when they are unambiguous; each is reported."""
    mentions = [(m, ENGLISH[m.group(1).lower()]) for m in _ENGLISH_RE.finditer(translation)]
    wrong = [(m, code) for m, code in mentions if code not in named]
    if not named or not wrong:
        return translation, []
    missing = [c for c in named if c not in {code for _, code in mentions}]
    if len(named) == 1:
        target = named[0]
    elif len(missing) == 1 and len({code for _, code in wrong}) == 1:
        target = missing[0]
    else:
        return translation, []
    out, changes = translation, []
    for m, _code in sorted(wrong, key=lambda x: -x[0].start()):
        replacement = english_name(target)
        out = out[: m.start()] + replacement + out[m.end():]
        changes.append(f"'{m.group(1)}' -> '{replacement}'")
    return out, list(reversed(changes))
