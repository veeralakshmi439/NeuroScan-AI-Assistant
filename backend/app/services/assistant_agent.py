from __future__ import annotations

import re
import threading
from datetime import datetime
from typing import Any, Optional

from app.services import assistant_tools as tools
from app.services.assistant import detect_language, generate_support_reply
from app.services.db import list_patients_for_doctor

# Per-user isolated conversation memory (stores ONLY active entity IDs & last intent — never cross-user!)
_conv_memory: dict[tuple[str, str], dict[str, Any]] = {}
_mem_lock = threading.Lock()

_PATIENT_ID_RE = re.compile(r"\b(PAT-\d{4}-\d{3,6})\b", re.IGNORECASE)
_SCAN_ID_RE = re.compile(r"\b((?:HIS-AI|MRI)-[A-Z0-9-]{4,20})\b", re.IGNORECASE)
_POSSESSIVE_RE = re.compile(r"\b([A-Za-z]{2,30})['’]s\b")

# Natural-language name extraction patterns (EN / TE / HI)
_NAME_PATTERNS = [
    re.compile(r"(?:condition|result|report|scan|status|mri|details|history|analysis)\s+(?:of|for)\s+([A-Za-z\u0900-\u097F\u0C00-\u0C7F]+(?:\s+[A-Za-z\u0900-\u097F\u0C00-\u0C7F]+)?)", re.IGNORECASE),
    re.compile(r"(?:tell me|show|explain|check|get|what is|how is)\s+([A-Za-z\u0900-\u097F\u0C00-\u0C7F]{3,30})(?:['’]s|\s+(?:latest|condition|mri|scan|report|result|status|confidence))", re.IGNORECASE),
    re.compile(r"(?:does|did|has)\s+([A-Za-z\u0900-\u097F\u0C00-\u0C7F]{3,30})\s+(?:have|had|any|upload)", re.IGNORECASE),
    re.compile(r"([A-Za-z\u0900-\u097F\u0C00-\u0C7F]{3,30})\s+(?:ఆరోగ్య|పరిస్థితి|రిపోర్ట్|స్కాన్|నివేదిక|MRI)", re.IGNORECASE),
    re.compile(r"([A-Za-z\u0900-\u097F\u0C00-\u0C7F]{3,30})\s+(?:की|का|के)\s+(?:MRI|रिपोर्ट|स्कैन|स्थिति|हालत)", re.IGNORECASE),
]

_STOP_NAMES = {
    "my", "me", "the", "this", "that", "her", "him", "his", "she", "he", "they", "them",
    "their", "it", "our", "your", "someone", "anyone", "person",
    "latest", "previous", "current", "patient", "doctor", "scan", "mri", "report",
    "ai", "what", "how", "when", "where", "who", "why", "is", "are", "does", "did",
    "tell", "show", "explain", "check", "any", "all", "new", "old", "app", "neuroscan",
    "model", "confidence", "grad", "cam", "pdf", "data", "system", "result", "analysis",
    "condition", "status", "history", "నా", "मेरा", "मेरी", "मेरे",
}

CLASS_LABELS = {
    "en": {"glioma": "glioma", "meningioma": "meningioma", "pituitary": "pituitary", "notumor": "no tumor"},
    "te": {"glioma": "గ్లియోమా (glioma)", "meningioma": "మెనింజియోమా (meningioma)", "pituitary": "పిట్యూటరీ (pituitary)", "notumor": "ట్యూమర్ లేదు (notumor)"},
    "hi": {"glioma": "ग्लियोमा (glioma)", "meningioma": "मेनिंगियोमा (meningioma)", "pituitary": "पिट्यूटरी (pituitary)", "notumor": "कोई ट्यूमर नहीं (notumor)"},
}


def _fmt_date(iso: str | None) -> str:
    if not iso:
        return "Not available"
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return str(iso)


def _get_mem(user_id: str, conv_id: str) -> dict[str, Any]:
    with _mem_lock:
        return dict(_conv_memory.get((user_id, conv_id), {}))


def _set_mem(user_id: str, conv_id: str, patch: dict[str, Any]) -> None:
    with _mem_lock:
        key = (user_id, conv_id)
        cur = _conv_memory.get(key, {})
        cur.update(patch)
        _conv_memory[key] = cur


def clear_conversation_memory(user_id: str) -> None:
    with _mem_lock:
        keys = [k for k in _conv_memory if k[0] == user_id]
        for k in keys:
            del _conv_memory[k]


def _extract_lang_switch_request(low: str) -> Optional[str]:
    if any(p in low for p in ("in telugu", "into telugu", "explain in telugu", "తెలుగులో", "తెలుగు లో")):
        return "te"
    if any(p in low for p in ("in hindi", "into hindi", "explain in hindi", "हिंदी में", "हिन्दी में")):
        return "hi"
    if any(p in low for p in ("in english", "into english", "explain in english", "ఇంగ్లీష్ లో", "अंग्रेजी में")):
        return "en"
    return None


def _match_doctor_patient_from_text(user: dict[str, Any], text: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Return (matched_authorized_patients, suspected_name_token)."""
    low = text.lower()
    pid_m = _PATIENT_ID_RE.search(text)
    if pid_m:
        pid = pid_m.group(1).upper()
        matches = tools.search_authorized_patients(user, pid)
        return matches, pid

    # Prefer exact full-name matches over partial first-name token matches!
    all_doc_pats = list_patients_for_doctor(user["id"])
    full_matches = []
    partial_matches = []
    for p in all_doc_pats:
        fn = (p.get("full_name") or "").strip().lower()
        if not fn:
            continue
        if fn in low:
            full_matches.append(p)
        else:
            parts = [w for w in fn.split() if len(w) >= 3]
            if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) if w.isascii() else (w in low) for w in parts):
                partial_matches.append(p)
    if full_matches:
        return full_matches, full_matches[0]["full_name"]
    if partial_matches:
        return partial_matches, partial_matches[0]["full_name"]

    # Try possessive or natural-language name extraction (to detect unauthorized/unknown names!)
    for m in _POSSESSIVE_RE.finditer(text):
        cand = m.group(1)
        if cand.lower() not in _STOP_NAMES:
            return [], cand
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            cand = m.group(1).strip()
            if cand.lower() not in _STOP_NAMES and len(cand) >= 3:
                return [], cand
    return [], None


def _is_pronoun_followup(low: str) -> bool:
    return any(
        w in low
        for w in (
            " her ", " him ", " his ", " she ", " he ", " this patient", " that patient",
            " that scan", " this scan", " this report", " that report", " her ", "her ",
            "his ", " ఆమె", " అతని", " उसकी", " उसका", " उसके", "इस रोगी", "ఈ రోగి",
        )
    ) or low.startswith(("her ", "his ", "she ", "he "))


def _wants_confidence(low: str) -> bool:
    return any(w in low for w in ("confidence", "score", "sure", "percent", "విశ్వాస", "స్కోర్", "विश्वास", "स्कोर"))


def _wants_probabilities(low: str) -> bool:
    return any(w in low for w in ("probabilit", "breakdown", "all classes", "సంభావ్యత", "संभावना"))


def _wants_gradcam(low: str) -> bool:
    return any(w in low for w in ("grad-cam", "gradcam", "heatmap", "highlight", "attention", "హైలైట్", "హీట్‌మ్యాప్", "हाइलाइट", "हीटमैप"))


def _wants_previous(low: str) -> bool:
    return any(w in low for w in ("previous", "historical", "old scan", "hospital scan", "past scan", "మునుపటి", "పాత", "పిछला", "पिछले", "पुराना"))


def _wants_count_or_date(low: str) -> bool:
    return any(w in low for w in ("how many scan", "when did", "last uploaded", "upload date", "uploaded", "ఎప్పుడు", "ఎన్ని", "कब", "कितने"))


def _wants_review_status(low: str) -> bool:
    return any(w in low for w in ("report ready", "review status", "reviewed", "pending review", "ready?", "సిద్ధ", "సమీక్ష", "समीक्षा", "तैयार"))


def _fmt_patient_analysis_reply(
    pat_name: str,
    pat_id: str,
    analysis: dict[str, Any],
    role: str,
    lang: str,
    mode: str = "summary",
) -> str:
    pred_raw = str(analysis.get("overall_prediction") or analysis.get("prediction") or "Not available")
    pred_disp = CLASS_LABELS.get(lang, CLASS_LABELS["en"]).get(pred_raw.lower(), pred_raw)
    conf = analysis.get("overall_confidence", analysis.get("confidence"))
    conf_pct = f"{float(conf) * 100:.1f}%" if conf is not None else "Not available"
    scan_id = analysis.get("scan_id") or analysis.get("id")
    analyzed_at = _fmt_date(analysis.get("analyzed_at"))
    review_st = analysis.get("clinical_review_status") or "Pending radiologist review"
    flagged = analysis.get("flagged_slices_count", 0)
    total_sl = analysis.get("slices_analyzed", 1)

    if mode == "confidence":
        if lang == "te":
            return (
                f"{pat_name} తాజా స్కాన్ ({scan_id}) అంచనా '{pred_disp}' కు మోడల్ విశ్వాస స్కోర్ {conf_pct}. "
                f"ఇది AI మోడల్ తన అంచనాకు ఎంత బలంగా మద్దతు ఇస్తుందో చూపిస్తుంది — వ్యాధి వచ్చే శాతం కాదు."
            )
        if lang == "hi":
            return (
                f"{pat_name} के नवीनतम स्कैन ({scan_id}) के अनुमान '{pred_disp}' का मॉडल विश्वास स्कोर {conf_pct} है। "
                f"यह केवल बताता है कि मॉडल अपने अनुमान का कितना समर्थन करता है — यह बीमारी होने की संभावना नहीं है।"
            )
        return (
            f"The latest MRI analysis ({scan_id}) for {pat_name} has a confidence score of {conf_pct} "
            f"for the predicted class '{pred_disp}'. This reflects how strongly the model supports its "
            f"prediction — it is NOT the percentage chance of having a disease."
        )

    if mode == "probabilities":
        probs = analysis.get("overall_probabilities") or {}
        if not probs:
            return {"en": f"Class probabilities are not available for scan {scan_id}.", "te": f"స్కాన్ {scan_id} కు సంభావ్యతలు అందుబాటులో లేవు.", "hi": f"स्कैन {scan_id} के लिए वर्ग संभावनाएं उपलब्ध नहीं हैं।"}[lang]
        lines = [f"• {k}: {float(v) * 100:.2f}%" for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)]
        hdr = {"en": f"Class probabilities for {scan_id} ({pat_name}):", "te": f"{scan_id} ({pat_name}) తరగతి సంభావ్యతలు:", "hi": f"{scan_id} ({pat_name}) की वर्ग संभावनाएं:"}[lang]
        return hdr + "\n" + "\n".join(lines)

    if mode == "gradcam":
        vis_ok = bool(analysis.get("visualization_available"))
        attn = analysis.get("model_explanation") or ""
        if not vis_ok:
            return {"en": f"Grad-CAM visualization is not available for scan {scan_id}.", "te": f"స్కాన్ {scan_id} కు Grad-CAM చిత్రం అందుబాటులో లేదు.", "hi": f"स्कैन {scan_id} के लिए Grad-CAM उपलब्ध नहीं है।"}[lang]
        if lang == "te":
            return f"స్కాన్ {scan_id} కోసం Grad-CAM దృశ్యీకరణ అందుబాటులో ఉంది. ఎరుపు = ఎక్కువ దృష్టి, పసుపు = మధ్యస్థం, నీలం = తక్కువ. ఇది ట్యూమర్ ఉందని నిర్ధారించదు. {attn}"
        if lang == "hi":
            return f"स्कैन {scan_id} के लिए Grad-CAM उपलब्ध है। लाल = अधिक ध्यान, पीला = मध्यम, नीला = कम। यह पुष्ट ट्यूमर सीमा नहीं है। {attn}"
        return (
            f"Grad-CAM attention visualization is available for scan {scan_id} (Red = higher model attention, "
            f"Yellow = medium, Blue = lower). {attn} Note: Grad-CAM highlights model attention and is NOT a confirmed lesion boundary."
        )

    if mode == "review":
        if lang == "te":
            return f"స్కాన్ {scan_id} సమీక్ష స్థితి: {review_st}. విశ్లేషణ తేదీ: {analyzed_at}."
        if lang == "hi":
            return f"स्कैन {scan_id} की समीक्षा स्थिति: {review_st}। विश्लेषण तिथि: {analyzed_at}।"
        return f"Scan {scan_id} ({pat_name}) review status: {review_st}. Analyzed at: {analyzed_at}."

    # Default full summary (role-appropriate!)
    if role == "doctor":
        if lang == "te":
            return (
                f"{pat_name} ({pat_id}) యొక్క తాజా MRI విశ్లేషణ అందుబాటులో ఉంది (స్కాన్ ID: {scan_id}).\n"
                f"AI వర్గీకరణ: {pred_disp} | విశ్వాస స్కోర్: {conf_pct} | గుర్తించిన స్లైస్‌లు: {flagged}/{total_sl}\n"
                f"సమీక్ష స్థితి: {review_st} | తేదీ: {analyzed_at}\n"
                "ఇది AI-ఆధారిత వర్గీకరణ మాత్రమే, నిర్ధారించబడిన వైద్య నిర్ధారణ కాదు. దయచేసి అసలు MRI మరియు Grad-CAM చిత్రాన్ని సమీక్షించండి."
            )
        if lang == "hi":
            return (
                f"{pat_name} ({pat_id}) का नवीनतम MRI विश्लेषण उपलब्ध है (स्कैन ID: {scan_id})।\n"
                f"AI वर्गीकरण: {pred_disp} | विश्वास स्कोर: {conf_pct} | चिह्नित स्लाइस: {flagged}/{total_sl}\n"
                f"समीक्षा स्थिति: {review_st} | तिथि: {analyzed_at}\n"
                "यह AI-जनित वर्गीकरण है, पुष्ट चिकित्सा निदान नहीं। कृपया मूल MRI और Grad-CAM दृश्य की समीक्षा करें।"
            )
        return (
            f"{pat_name}'s ({pat_id}) latest MRI analysis is available (Scan ID: {scan_id}).\n\n"
            f"The AI model classified the scan as {pred_disp} with a confidence score of {conf_pct} "
            f"({flagged}/{total_sl} slice(s) flagged).\n"
            f"Review status: {review_st} | Analyzed: {analyzed_at}.\n\n"
            "This is an AI-generated classification, not a confirmed diagnosis. Please review the original MRI "
            "and Grad-CAM visualization and obtain appropriate radiological interpretation."
        )

    # Patient-friendly summary
    if lang == "te":
        return (
            f"మీ తాజా MRI విశ్లేషణ ({scan_id}) అందుబాటులో ఉంది.\n"
            f"కంప్యూటర్ గుర్తించిన నమూనా: {pred_disp} (విశ్వాస స్కోర్: {conf_pct}).\n"
            f"స్థితి: {review_st}.\n"
            "ఇది నిర్ధారించబడిన వైద్య నిర్ధారణ కాదు — దయచేసి మీ వైద్యుడితో ఈ నివేదికను చూసి చర్చించండి."
        )
    if lang == "hi":
        return (
            f"आपका नवीनतम MRI विश्लेषण ({scan_id}) उपलब्ध है।\n"
            f"कंप्यूटर द्वारा पहचाना गया पैटर्न: {pred_disp} (विश्वास स्कोर: {conf_pct})।\n"
            f"स्थिति: {review_st}।\n"
            "यह पुष्ट चिकित्सा निदान नहीं है — कृपया अपने डॉक्टर से चर्चा करें।"
        )
    return (
        f"Your latest MRI scan analysis ({scan_id}) is ready.\n\n"
        f"The AI system identified a pattern resembling '{pred_disp}' with a confidence score of {conf_pct}. "
        "This score does NOT mean you have that percentage chance of a disease.\n"
        f"Status: {review_st}.\n\n"
        "This is an AI-assisted summary, not a confirmed medical diagnosis. Please share your scan and report with your doctor."
    )


def run_support_agent(
    user: dict[str, Any],
    message: str,
    preferred_language: str = "en",
    current_page: str | None = None,
    conversation_id: str = "default",
) -> dict[str, Any]:
    """Tool-based, context-aware, strictly authorized multilingual application agent."""
    uid = user["id"]
    role = user.get("role") or "patient"
    text = (message or "").strip()
    low = text.lower()
    lang = detect_language(text, preferred_language)
    mem = _get_mem(uid, conversation_id)

    # 1. Explicit "Explain that in Telugu / Hindi / English" follow-up using isolated conversation memory!
    requested_lang = _extract_lang_switch_request(low)
    if requested_lang and len(low.split()) <= 8 and mem.get("last_query_message"):
        return run_support_agent(
            user=user,
            message=mem["last_query_message"],
            preferred_language=requested_lang,
            current_page=current_page,
            conversation_id=conversation_id,
        )

    # 2. Check medical safety guardrails (diagnosis / meds / treatment) BEFORE anything else
    from app.services.assistant import _MEDICAL_SAFETY_KW, KB as STATIC_KB
    if any(k in low for k in _MEDICAL_SAFETY_KW):
        return {
            "reply": STATIC_KB["medical_safety"][lang],
            "language": lang,
            "intent": "medical_safety",
            "category": "medical_safety",
            "actions": [],
            "follow_ups": [],
        }

    # 3. Real Notifications Query (both roles)
    if any(p in low for p in ("my notification", "unread notification", "any notification", "new notification", "how many notification", "నోటిఫికేషన్లు ఉన్నాయా", "सूचनाएं हैं")):
        ns = tools.get_user_notifications_summary(user)
        cnt = ns["unread_count"]
        recent_titles = ", ".join(n["title"] for n in ns["recent"][:3])
        if lang == "te":
            reply = f"మీకు {cnt} చదవని నోటిఫికేషన్లు ఉన్నాయి." + (f" తాజావి: {recent_titles}." if recent_titles else "")
        elif lang == "hi":
            reply = f"आपके पास {cnt} अपठित सूचनाएं हैं।" + (f" हाल की: {recent_titles}।" if recent_titles else "")
        else:
            reply = f"You have {cnt} unread notification(s)." + (f" Recent: {recent_titles}." if recent_titles else "")
        return {
            "reply": reply,
            "language": lang,
            "intent": "user_notifications_live",
            "category": "notifications",
            "actions": [{"type": "navigate", "page": "notifications", "label": "View Notifications"}],
            "follow_ups": [],
        }

    # ==================== DOCTOR ASSISTANT MODE ====================
    if role == "doctor":
        # 3a. Doctor portfolio stats ("How many patients do I have?", "Which patients have pending reviews?")
        if any(p in low for p in ("how many patients", "patient count", "registered under me", "total patients", "my patients count", "ఎంత మంది రోగులు", "कितने रोगी")):
            info = tools.get_pending_analysis_info(user)
            tp = info["total_patients"]
            if lang == "te":
                reply = f"మీ ఖాతా కింద ప్రస్తుతం {tp} మంది రోగులు నమోదై ఉన్నారు ({info['total_scans']} స్కాన్‌లు, {info['pending_reviews']} పెండింగ్ సమీక్షలు)."
            elif lang == "hi":
                reply = f"आपके खाते में वर्तमान में {tp} रोगी पंजीकृत हैं ({info['total_scans']} स्कैन, {info['pending_reviews']} लंबित समीक्षाएं)।"
            else:
                reply = f"You currently have {tp} registered patient(s) under your account, with {info['total_scans']} MRI scan(s) and {info['pending_reviews']} pending radiologist review(s)."
            return {
                "reply": reply,
                "language": lang,
                "intent": "doctor_patient_count",
                "category": "doctor_data",
                "actions": [{"type": "navigate", "page": "patients", "label": "Open Patient Records"}],
                "follow_ups": ["Which patients have pending review?", "How do I register a new patient?"],
            }

        if any(p in low for p in ("pending analysis", "pending review", "patients without scan", "no scan yet", "awaiting review", "పెండింగ్", "लंबित")):
            info = tools.get_pending_analysis_info(user)
            pend_names = ", ".join(f"{p['full_name']} ({p['patient_id']})" for p in info["pending_review_patients"])
            no_scan_names = ", ".join(f"{p['full_name']} ({p['patient_id']})" for p in info["patients_without_scans"])
            if lang == "te":
                reply = f"పెండింగ్ సమీక్షలు: {info['pending_reviews']}" + (f" ({pend_names})" if pend_names else "") + (f". స్కాన్ లేని రోగులు: {no_scan_names}." if no_scan_names else ".")
            elif lang == "hi":
                reply = f"लंबित समीक्षाएं: {info['pending_reviews']}" + (f" ({pend_names})" if pend_names else "") + (f"। बिना स्कैन वाले रोगी: {no_scan_names}।" if no_scan_names else "।")
            else:
                parts = [f"Pending reviews: {info['pending_reviews']}" + (f" — {pend_names}." if pend_names else ".")]
                if no_scan_names:
                    parts.append(f"Patients without any analyzed scan yet: {no_scan_names}.")
                reply = " ".join(parts)
            return {
                "reply": reply,
                "language": lang,
                "intent": "doctor_pending_list",
                "category": "doctor_data",
                "actions": [{"type": "navigate", "page": "patients", "label": "View Patient Records"}],
                "follow_ups": [],
            }

        # 3b. Direct Scan ID query (e.g. "Show scan MRI-2026-0001")
        sid_m = _SCAN_ID_RE.search(text)
        if sid_m:
            sid = sid_m.group(1).upper()
            analysis = tools.get_ai_analysis(user, sid)
            if not analysis:
                return {
                    "reply": {"en": "You don't have permission to access that scan or it does not exist under your account.", "te": "ఆ స్కాన్‌ను చూసే అనుమతి మీకు లేదు లేదా అది మీ ఖాతాలో లేదు.", "hi": "आपको उस स्कैन तक पहुंचने की अनुमति नहीं है या वह आपके खाते में उपलब्ध नहीं है।"}[lang],
                    "language": lang,
                    "intent": "unauthorized_scan",
                    "category": "unauthorized",
                    "actions": [],
                    "follow_ups": [],
                }
            _set_mem(uid, conversation_id, {"last_scan_id": sid, "last_patient_id": analysis.get("patient_id"), "last_patient_name": analysis.get("patient_name"), "last_query_message": text})
            mode = "confidence" if _wants_confidence(low) else ("probabilities" if _wants_probabilities(low) else ("gradcam" if _wants_gradcam(low) else ("review" if _wants_review_status(low) else "summary")))
            return {
                "reply": _fmt_patient_analysis_reply(analysis.get("patient_name") or sid, analysis.get("patient_id") or "", analysis, "doctor", lang, mode=mode),
                "language": lang,
                "intent": "doctor_scan_analysis",
                "category": "doctor_data",
                "actions": [{"type": "open_scan", "scan_id": sid, "label": f"Open {sid}"}],
                "follow_ups": ["Explain Grad-CAM for this scan", "What are the class probabilities?"],
            }

        # 3c. Patient-specific query by name/ID OR pronoun follow-up ("her", "him", "that patient")
        matched_pats, suspected_name = _match_doctor_patient_from_text(user, text)
        target_pat: Optional[dict[str, Any]] = None

        if len(matched_pats) > 1:
            opts = "\n".join(f"• {p['full_name']} ({p['patient_id']}, DOB: {p['date_of_birth']})" for p in matched_pats)
            reply = {
                "en": f"I found multiple patients with this name. Please specify the Patient ID:\n{opts}",
                "te": f"ఈ పేరుతో ఒకరి కంటే ఎక్కువ రోగులు ఉన్నారు. దయచేసి రోగి ID ని పేర్కొనండి:\n{opts}",
                "hi": f"इस नाम के कई रोगी मिले। कृपया सही रोगी ID चुनें:\n{opts}",
            }[lang]
            return {
                "reply": reply,
                "language": lang,
                "intent": "ambiguous_patient",
                "category": "ambiguous",
                "actions": [{"type": "open_patient", "patient_id": p["patient_id"], "label": f"{p['full_name']} ({p['patient_id']})"} for p in matched_pats[:4]],
                "follow_ups": [f"Show {p['patient_id']} latest MRI" for p in matched_pats[:2]],
            }

        if len(matched_pats) == 1:
            target_pat = matched_pats[0]
        elif suspected_name and any(w in low for w in ("condition", "result", "report", "scan", "mri", "status", "latest", "previous", "abnormal", "detect", "confidence", "ఆరోగ్య", "పరిస్థితి", "రిపోర్ట్", "रिपोर्ट", "स्थिति", "हालत", "स्कैन")):
            # Explicit unauthorized / not-found privacy-safe response (never leaks other doctors' records!)
            reply = {
                "en": f"You don't have permission to access records for '{suspected_name}', or no matching patient is registered under your account.",
                "te": f"'{suspected_name}' వివరాలను చూసే అనుమతి మీకు లేదు లేదా మీ ఖాతాలో ఆ రోగి నమోదు కాలేదు.",
                "hi": f"आपको '{suspected_name}' के रिकॉर्ड देखने की अनुमति नहीं है, या यह रोगी आपके खाते में पंजीकृत नहीं है।",
            }[lang]
            return {
                "reply": reply,
                "language": lang,
                "intent": "unauthorized_patient",
                "category": "unauthorized",
                "actions": [],
                "follow_ups": ["How many patients are registered under me?"],
            }
        elif _is_pronoun_followup(low) and mem.get("last_patient_id"):
            target_pat = tools.get_patient_details(user, mem["last_patient_id"])

        if target_pat:
            pid = target_pat["patient_id"]
            pname = target_pat["full_name"]
            _set_mem(uid, conversation_id, {"last_patient_id": pid, "last_patient_name": pname, "last_query_message": text})

            if _wants_previous(low):
                hscans = tools.get_historical_scans(user, patient_id=pid)
                if not hscans:
                    msg = {
                        "en": f"{pname} ({pid}) has no previous hospital MRI scans uploaded yet.",
                        "te": f"{pname} ({pid}) కు ఇంకా మునుపటి ఆసుపత్రి MRI స్కాన్‌లు అప్‌లోడ్ కాలేదు.",
                        "hi": f"{pname} ({pid}) का अभी कोई पिछला अस्पताल MRI स्कैन अपलोड नहीं है।",
                    }[lang]
                else:
                    items = [f"• {h['historical_id']} ({h.get('original_scan_date') or 'date N/A'}, {h.get('previous_hospital_name') or 'hospital N/A'})" for h in hscans[:5]]
                    hdr = {"en": f"{pname} ({pid}) has {len(hscans)} previous hospital MRI scan(s):", "te": f"{pname} ({pid}) కు {len(hscans)} మునుపటి ఆసుపత్రి స్కాన్‌లు ఉన్నాయి:", "hi": f"{pname} ({pid}) के {len(hscans)} पिछले अस्पताल स्कैन हैं:"}[lang]
                    msg = hdr + "\n" + "\n".join(items)
                return {
                    "reply": msg,
                    "language": lang,
                    "intent": "doctor_patient_historical",
                    "category": "doctor_data",
                    "actions": [{"type": "open_patient", "patient_id": pid, "label": f"Open {pname}'s Profile"}],
                    "follow_ups": [f"What is {pname}'s latest MRI result?"],
                }

            all_scans = tools.get_patient_scan_history(user, patient_id=pid)
            if not all_scans:
                return {
                    "reply": {
                        "en": f"I couldn't find a completed MRI analysis for {pname} ({pid}) yet.",
                        "te": f"{pname} ({pid}) కు ఇంకా పూర్తయిన MRI విశ్లేషణ దొరకలేదు.",
                        "hi": f"{pname} ({pid}) के लिए अभी कोई पूर्ण MRI विश्लेषण उपलब्ध नहीं है।",
                    }[lang],
                    "language": lang,
                    "intent": "missing_analysis",
                    "category": "missing_data",
                    "actions": [{"type": "open_patient", "patient_id": pid, "label": f"Open {pname}'s Profile"}],
                    "follow_ups": ["How do I upload an MRI scan?"],
                }

            latest = all_scans[0]
            sid = latest["scan_id"]
            if _wants_count_or_date(low) and not any(w in low for w in ("condition", "result", "abnormal", "detect")):
                up_dt = _fmt_date(latest.get("upload_date"))
                return {
                    "reply": {
                        "en": f"{pname} ({pid}) has {len(all_scans)} MRI scan(s). The latest scan ({sid}) was uploaded on {up_dt}.",
                        "te": f"{pname} ({pid}) కు {len(all_scans)} MRI స్కాన్‌లు ఉన్నాయి. తాజా స్కాన్ ({sid}) {up_dt} న అప్‌లోడ్ చేయబడింది.",
                        "hi": f"{pname} ({pid}) के {len(all_scans)} MRI स्कैन हैं। नवीनतम स्कैन ({sid}) {up_dt} को अपलोड हुआ।",
                    }[lang],
                    "language": lang,
                    "intent": "doctor_patient_scan_count",
                    "category": "doctor_data",
                    "actions": [{"type": "open_scan", "scan_id": sid, "label": f"Open {sid}"}],
                    "follow_ups": ["What is her confidence score?", "Does she have previous scans?"],
                }

            analysis = tools.get_ai_analysis(user, sid)
            if not analysis:
                return {
                    "reply": {"en": f"I couldn't find a completed MRI analysis for {pname} ({pid}) yet.", "te": f"{pname} ({pid}) కు పూర్తయిన MRI విశ్లేషణ దొరకలేదు.", "hi": f"{pname} ({pid}) का पूर्ण MRI विश्लेषण नहीं मिला।"}[lang],
                    "language": lang,
                    "intent": "missing_analysis",
                    "category": "missing_data",
                    "actions": [],
                    "follow_ups": [],
                }
            _set_mem(uid, conversation_id, {"last_scan_id": sid})
            mode = "confidence" if _wants_confidence(low) else ("probabilities" if _wants_probabilities(low) else ("gradcam" if _wants_gradcam(low) else ("review" if _wants_review_status(low) else "summary")))
            return {
                "reply": _fmt_patient_analysis_reply(pname, pid, analysis, "doctor", lang, mode=mode),
                "language": lang,
                "intent": "doctor_patient_condition",
                "category": "doctor_data",
                "actions": [
                    {"type": "open_scan", "scan_id": sid, "label": f"Open {sid}"},
                    {"type": "open_patient", "patient_id": pid, "label": f"Open {pname}'s Profile"},
                ],
                "follow_ups": ["What is her confidence score?", "Does she have previous scans?", "Explain in Telugu"],
            }

    # ==================== PATIENT ASSISTANT MODE ====================
    else:
        # Block patient attempting to query ANOTHER person's named record!
        my_prof = tools.get_current_user_profile(user)
        my_name = (my_prof.get("linked_patient_name") or my_prof.get("name") or "").lower()
        for m in _POSSESSIVE_RE.finditer(text):
            cand = m.group(1)
            if cand.lower() not in _STOP_NAMES and cand.lower() not in my_name:
                return {
                    "reply": {
                        "en": "You don't have permission to access another patient's records.",
                        "te": "వేరొక రోగి వివరాలను చూసే అనుమతి మీకు లేదు.",
                        "hi": "आपको किसी अन्य रोगी के रिकॉर्ड देखने की अनुमति नहीं है।",
                    }[lang],
                    "language": lang,
                    "intent": "unauthorized_patient",
                    "category": "unauthorized",
                    "actions": [],
                    "follow_ups": ["What is my latest MRI result?"],
                }

        is_personal = any(
            p in low
            for p in (
                "my latest", "my mri", "my result", "my report", "my scan", "my confidence",
                "my previous", "my highlighted", "explain my", "is my report", "when did i upload",
                "how many mri", "how many scan", "did i upload", "have i uploaded",
                "నా తాజా", "నా mri", "నా నివేదిక", "నా ఫలితం", "నా విశ్వాస", "నా మునుపటి",
                "मेरा नवीनतम", "मेरी रिपोर्ट", "मेरा परिणाम", "मेरा विश्वास", "मेरे पिछले", "मैंने कितने",
            )
        )
        if is_personal and not any(
            p in low
            for p in (
                "how to download", "how can i download", "how to upload", "how do i add",
                "ఎలా డౌన్‌లోడ్", "ఎలా అప్‌లోడ్", "कैसे डाउनलोड", "कैसे अपलोड",
            )
        ):
            _set_mem(uid, conversation_id, {"last_query_message": text})

            if _wants_previous(low):
                hscans = tools.get_historical_scans(user)
                if not hscans:
                    reply = {
                        "en": "You have not added any previous hospital MRI scans yet. Open 'Previous MRI Scans' and click '+ Add Previous Scan'.",
                        "te": "మీరు ఇంకా మునుపటి ఆసుపత్రి MRI స్కాన్‌లను జోడించలేదు.",
                        "hi": "आपने अभी कोई पिछला अस्पताल MRI स्कैन नहीं जोड़ा है।",
                    }[lang]
                else:
                    lines = [f"• {h['historical_id']} ({h.get('original_scan_date') or 'date N/A'}, {h.get('previous_hospital_name') or 'hospital N/A'})" for h in hscans[:5]]
                    hdr = {"en": f"You have {len(hscans)} previous hospital MRI scan(s):", "te": f"మీ వద్ద {len(hscans)} మునుపటి ఆసుపత్రి స్కాన్‌లు ఉన్నాయి:", "hi": f"आपके पास {len(hscans)} पिछले अस्पताल स्कैन हैं:"}[lang]
                    reply = hdr + "\n" + "\n".join(lines)
                return {
                    "reply": reply,
                    "language": lang,
                    "intent": "patient_historical_list",
                    "category": "patient_data",
                    "actions": [{"type": "navigate", "page": "previous-scans", "label": "Open Previous MRI Scans"}],
                    "follow_ups": ["What is my latest MRI result?"],
                }

            scans = tools.get_patient_scan_history(user)
            if not scans:
                return {
                    "reply": {
                        "en": "I couldn't find a completed MRI analysis for your account yet. Upload an MRI scan or link your doctor-registered record on My Dashboard.",
                        "te": "మీ ఖాతాలో ఇంకా పూర్తయిన MRI విశ్లేషణ దొరకలేదు.",
                        "hi": "आपके खाते के लिए अभी कोई पूर्ण MRI विश्लेषण नहीं मिला।",
                    }[lang],
                    "language": lang,
                    "intent": "missing_analysis",
                    "category": "missing_data",
                    "actions": [{"type": "navigate", "page": "upload", "label": "Upload MRI Scan"}],
                    "follow_ups": ["How to upload previous MRI?"],
                }

            latest = scans[0]
            sid = latest["scan_id"]
            if _wants_count_or_date(low) and not any(w in low for w in ("result", "report", "explain", "confidence")):
                dt = _fmt_date(latest.get("upload_date"))
                return {
                    "reply": {
                        "en": f"You have {len(scans)} MRI scan(s). Your latest scan ({sid}) was uploaded on {dt}.",
                        "te": f"మీ ఖాతాలో {len(scans)} MRI స్కాన్‌లు ఉన్నాయి. మీ తాజా స్కాన్ ({sid}) {dt} న అప్‌లోడ్ అయింది.",
                        "hi": f"आपके पास {len(scans)} MRI स्कैन हैं। आपका नवीनतम स्कैन ({sid}) {dt} को अपलोड हुआ।",
                    }[lang],
                    "language": lang,
                    "intent": "patient_scan_count",
                    "category": "patient_data",
                    "actions": [{"type": "open_scan", "scan_id": sid, "label": f"View {sid}"}],
                    "follow_ups": ["What is my latest MRI result?", "How do I download my report?"],
                }

            analysis = tools.get_ai_analysis(user, sid)
            if not analysis:
                return {
                    "reply": {"en": "I couldn't find a completed MRI analysis for your account yet.", "te": "మీ ఖాతాలో పూర్తయిన MRI విశ్లేషణ దొరకలేదు.", "hi": "आपके खाते का पूर्ण MRI विश्लेषण नहीं मिला।"}[lang],
                    "language": lang,
                    "intent": "missing_analysis",
                    "category": "missing_data",
                    "actions": [],
                    "follow_ups": [],
                }
            _set_mem(uid, conversation_id, {"last_scan_id": sid})
            mode = "confidence" if _wants_confidence(low) else ("gradcam" if _wants_gradcam(low) else ("review" if _wants_review_status(low) else "summary"))
            return {
                "reply": _fmt_patient_analysis_reply(my_prof["name"], my_prof.get("linked_patient_id") or "", analysis, "patient", lang, mode=mode),
                "language": lang,
                "intent": "patient_latest_result",
                "category": "patient_data",
                "actions": [{"type": "open_scan", "scan_id": sid, "label": f"Open Report ({sid})"}],
                "follow_ups": ["What does my confidence score mean?", "Explain my highlighted image", "Explain in Telugu"],
            }

    # 4. Application knowledge base (features, FAQs, troubleshooting, general definitions)
    kb_res = generate_support_reply(
        message=text,
        user_role=role,
        preferred_language=lang,
        current_page=current_page,
    )
    if kb_res["intent"] != "unknown":
        _set_mem(uid, conversation_id, {"last_query_message": text})
        return {
            **kb_res,
            "category": "application_help",
            "actions": [],
            "follow_ups": [],
        }

    # 5. Category-specific honest unknown response (never blindly repeat generic fallback for unsupported features)
    if any(w in low for w in ("feature", "mobile app", "ios", "android", "video call", "telemedicine", "billing", "payment", "insurance", "whatsapp", "email alert", "sms")):
        return {
            "reply": {
                "en": "That feature is not currently available in this application.",
                "te": "ఆ ఫీచర్ ప్రస్తుతం ఈ అప్లికేషన్‌లో అందుబాటులో లేదు.",
                "hi": "यह सुविधा वर्तमान में इस एप्लिकेशन में उपलब्ध नहीं है।",
            }[lang],
            "language": lang,
            "intent": "unsupported_feature",
            "category": "unsupported_feature",
            "actions": [],
            "follow_ups": ["What are all features of NeuroScan AI?"],
        }

    return {
        "reply": kb_res["reply"],
        "language": lang,
        "intent": "unknown",
        "category": "unknown",
        "actions": [],
        "follow_ups": ["What are all features of NeuroScan AI?", "Where is Help & Support?"],
    }
