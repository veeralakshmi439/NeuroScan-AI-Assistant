from __future__ import annotations

import re
from typing import Any

# Script detection for Telugu & Devanagari (Hindi)
_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_WORD_RE = re.compile(r"[a-z0-9\u0900-\u097F\u0C00-\u0C7F]+")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "to", "of", "in", "on", "for",
    "and", "or", "at", "by", "with", "from", "this", "that", "it", "i", "me", "my", "you",
    "your", "we", "our", "can", "could", "would", "should", "do", "does", "did", "how",
    "what", "where", "when", "why", "which", "who", "please", "tell", "about", "explain",
    "give", "show", "get", "make", "use", "app", "application", "page", "neuroscan",
}


def detect_language(message: str, preferred: str = "en") -> str:
    if _TELUGU_RE.search(message):
        return "te"
    if _DEVANAGARI_RE.search(message):
        return "hi"
    return preferred if preferred in ("en", "te", "hi") else "en"


# Medical safety guardrails ALWAYS execute FIRST (diagnosis, tumor confirmation, treatment, medication)
_MEDICAL_SAFETY_KW = (
    "diagnose", "diagnosis", "do i have tumor", "do i have a tumor", "do i have cancer",
    "do i have glioma", "do i have meningioma", "do i have pituitary", "confirmed tumor",
    "medicine", "medication", "treatment", "cure", "tablet", "prescription", "should i take",
    "surgery", "chemo", "radiation", "cancer stage", "will i die", "is it cancer",
    "is it dangerous", "am i sick", "prescribe", "dosage",
    "వ్యాధి నిర్ధారణ", "ట్యూమర్ ఉందా", "క్యాన్సర్ ఉందా", "మందులు", "చికిత్స", "ఆపరేషన్", "టాబ్లెట్",
    "निदान", "क्या मुझे ट्यूमर है", "कैंसर है क्या", "दवा", "दवाई", "इलाज", "ऑपरेशन", "गोली",
)

# Verified comprehensive application knowledge base (no external LLM, no fabricated facts)
# Each entry supports: phrases (strong multi-word match), keywords (token/substring), doctor/patient/both replies in en/te/hi
KB: dict[str, dict[str, Any]] = {
    "medical_safety": {
        "en": (
            "I am NeuroScan Assistant, an application support helper — not a medical diagnostic tool. "
            "I cannot diagnose conditions, confirm tumors, or recommend medication or treatment. "
            "Please discuss your MRI scan and AI-generated report with a qualified doctor or radiologist."
        ),
        "te": (
            "నేను NeuroScan Assistant — ఇది యాప్ ఉపయోగ సహాయం కోసం మాత్రమే, వైద్య నిర్ధారణ సాధనం కాదు. "
            "నేను వ్యాధులను నిర్ధారించలేను, ట్యూమర్ ఉందని చెప్పలేను లేదా మందులు/చికిత్స సూచించలేను. "
            "దయచేసి మీ MRI స్కాన్ మరియు నివేదికను అర్హత గల వైద్యుడు లేదా రేడియాలజిస్ట్‌తో చర్చించండి."
        ),
        "hi": (
            "मैं NeuroScan Assistant हूं — यह केवल एप्लिकेशन सहायता के लिए है, चिकित्सा निदान प्रणाली नहीं है। "
            "मैं बीमारी का निदान नहीं कर सकता, ट्यूमर की पुष्टि नहीं कर सकता और दवा या इलाज की सलाह नहीं दे सकता। "
            "कृपया अपने MRI स्कैन और रिपोर्ट पर योग्य डॉक्टर या रेडियोलॉजिस्ट से चर्चा करें।"
        ),
    },
    "unknown": {
        "en": "I couldn't find a reliable answer to that question. Please contact application support.",
        "te": "ఆ ప్రశ్నకు నమ్మకమైన సమాధానం దొరకలేదు. దయచేసి అప్లికేషన్ మద్దతును సంప్రదించండి.",
        "hi": "मुझे उस प्रश्न का विश्वसनीय उत्तर नहीं मिला। कृपया एप्लिकेशन समर्थन से संपर्क करें।",
    },
    "about_app": {
        "phrases": ("what is neuroscan", "what is this app", "what can you do", "all features", "list features", "how does this app work", "about neuroscan", "mars shot"),
        "keywords": ("neuroscan", "features", "overview", "capabilities", "purpose", "ఫీచర్లు", "యాప్ గురించి", "सुविधाएं", "विशेषताएं"),
        "doctor": {
            "en": "Neuro Scan AI (Mars Shot X) is an AI-assisted Brain MRI review workspace for doctors and patients.\nKey features:\n• Patient registration, records, search & checkup dates\n• Validated Brain MRI upload (blocks blank/invalid/drawing images)\n• AI classification (HOG+PCA+SVM) & Grad-CAM attention overlay\n• Role-based 2-page PDF reports (English, Telugu, Hindi)\n• Previous hospital MRI scan history & side-by-side comparison\n• Strict doctor/patient data isolation, notifications, Dark/Light mode & Help & Support.",
            "te": "Neuro Scan AI (Mars Shot X) అనేది వైద్యులు మరియు రోగుల కోసం AI-సహాయక బ్రెయిన్ MRI సమీక్ష పోర్టల్.\nప్రధాన ఫీచర్లు:\n• రోగి నమోదు, రికార్డులు, శోధన మరియు పరీక్ష తేదీలు\n• సురక్షిత MRI అప్‌లోడ్ మరియు ధృవీకరణ\n• AI వర్గీకరణ మరియు Grad-CAM దృశ్యీకరణ\n• 2-పేజీల PDF నివేదికలు (English, తెలుగు, हिन्दी)\n• మునుపటి ఆసుపత్రి MRI చరిత్ర & పోలిక\n• గోప్యత, నోటిఫికేషన్లు, డార్క్/లైట్ మోడ్ మరియు సహాయం & మద్దతు.",
            "hi": "Neuro Scan AI (Mars Shot X) डॉक्टरों और रोगियों के लिए AI-सहायक ब्रेन MRI समीक्षा पोर्टल है।\nमुख्य सुविधाएं:\n• रोगी पंजीकरण, रिकॉर्ड, खोज और जांच तिथि\n• मान्य MRI अपलोड और सुरक्षा सत्यापन\n• AI वर्गीकरण और Grad-CAM ओवरले दृश्य\n• 2-पृष्ठ PDF रिपोर्ट (English, తెలుగు, हिन्दी)\n• पिछले अस्पताल MRI इतिहास और साथ-साथ तुलना\n• सख्त डेटा गोपनीयता, सूचनाएं, डार्क/लाइट मोड और सहायता एवं समर्थन।",
        },
        "patient": {
            "en": "Neuro Scan AI helps you safely organize your Brain MRI scans, view easy-to-understand AI summaries, store previous hospital scans, compare old and current scans side by side, download PDF reports, switch languages (English, Telugu, Hindi), and use Dark/Light mode.",
            "te": "Neuro Scan AI మీ బ్రెయిన్ MRI స్కాన్‌లను భద్రపరచడానికి, సులభమైన AI సారాంశాలను చూడటానికి, పాత ఆసుపత్రి స్కాన్‌లను జోడించి పోల్చడానికి, PDF నివేదికలను డౌన్‌లోడ్ చేయడానికి మరియు భాషను మార్చడానికి సహాయపడుతుంది.",
            "hi": "Neuro Scan AI आपके ब्रेन MRI स्कैन सहेजने, सरल AI सारांश देखने, पिछले अस्पताल स्कैन जोड़ने और तुलना करने, PDF रिपोर्ट डाउनलोड करने और भाषा बदलने में मदद करता है।",
        },
    },
    "greeting": {
        "phrases": ("good morning", "good afternoon", "good evening"),
        "keywords": ("hello", "hi", "hey", "namaste", "హలో", "నమస్కారం", "नमस्ते", "हैलो"),
        "doctor": {
            "en": "Hello Doctor! I can help with any Neuro Scan AI question — patient registration, MRI uploads, validation, model accuracy, Grad-CAM, PDF reports, historical scans, comparison, privacy, notifications, language, or theme settings.",
            "te": "నమస్కారం డాక్టర్! రోగి నమోదు, MRI అప్‌లోడ్, మోడల్ వివరాలు, Grad-CAM, PDF నివేదికలు, మునుపటి స్కాన్‌లు, పోలిక, గోప్యత, నోటిఫికేషన్లు, భాష లేదా థీమ్ గురించి ఏదైనా అడగండి.",
            "hi": "नमस्ते डॉक्टर! रोगी पंजीकरण, MRI अपलोड, मॉडल विवरण, Grad-CAM, PDF रिपोर्ट, पिछले स्कैन, तुलना, गोपनीयता, सूचनाएं, भाषा या थीम के बारे में कुछ भी पूछें।",
        },
        "patient": {
            "en": "Hello! I can help with any question about Neuro Scan AI — uploading previous MRI scans, linking your account, understanding reports and confidence scores, downloading PDFs, language, Dark/Light mode, or support.",
            "te": "నమస్కారం! మునుపటి MRI అప్‌లోడ్, ఖాతా లింక్ చేయడం, నివేదికలు & విశ్వాస స్కోర్ అర్థం చేసుకోవడం, PDF డౌన్‌లోడ్, భాష లేదా మద్దతు గురించి నన్ను అడగండి.",
            "hi": "नमस्ते! पिछले MRI अपलोड, खाता जोड़ने, रिपोर्ट और विश्वास स्कोर समझने, PDF डाउनलोड, भाषा या सहायता के बारे में मुझसे पूछें।",
        },
    },
    "auth_account": {
        "phrases": ("how to login", "sign in", "create account", "forgot password", "reset password", "log out", "doctor vs patient", "change role"),
        "keywords": ("login", "signin", "signup", "password", "logout", "account", "role", "authentication", "లాగిన్", "ఖాతా", "పాస్‌వర్డ్", "लॉगिन", "खाता", "पासवर्ड"),
        "both": {
            "en": "On the portal entry screen, choose Sign In or Create Account and pick your role (Doctor or Patient). Passwords are stored securely hashed (scrypt) and sessions use bearer tokens verified by the backend. For security, roles cannot be switched from the frontend — each account keeps its registered role. Use Logout in the header or sidebar to sign out.",
            "te": "పోర్టల్ ప్రారంభ స్క్రీన్‌లో సైన్ ఇన్ లేదా ఖాతా సృష్టించండి ఎంచుకుని మీ పాత్రను (వైద్యుడు/రోగి) ఎంచుకోండి. పాస్‌వర్డ్‌లు సురక్షితంగా హ్యాష్ చేయబడతాయి. భద్రత కోసం పాత్రను మార్చలేము. సైన్ అవుట్ చేయడానికి లాగ్ అవుట్ బటన్ క్లిక్ చేయండి.",
            "hi": "पोर्टल प्रवेश स्क्रीन पर साइन इन या खाता बनाएं चुनें और अपनी भूमिका (डॉक्टर या रोगी) चुनें। पासवर्ड सुरक्षित रूप से हैश (scrypt) करके सहेजे जाते हैं। सुरक्षा के लिए भूमिका फ्रंटएंड से बदली नहीं जा सकती। बाहर निकलने के लिए लॉग आउट दबाएं।",
        },
    },
    "privacy_isolation": {
        "phrases": ("who can see", "data privacy", "other doctor", "other patient", "is my data safe", "security", "access control", "audit log"),
        "keywords": ("privacy", "private", "secure", "security", "isolation", "unauthorized", "audit", "safe", "confidential", "గోప్యత", "భద్రత", "गोपनीयता", "सुरक्षा"),
        "both": {
            "en": "Neuro Scan AI enforces strict backend-level data isolation:\n• Doctors can ONLY view, edit, upload for, and download reports for patients registered under their own account.\n• Patients can ONLY access their own profile, scans, historical uploads, reports, notifications, and assistant history.\n• Every protected API and file download verifies authentication, role, and ownership, and logs access events to audit logs.",
            "te": "Neuro Scan AI లో కఠినమైన బ్యాకెండ్ డేటా గోప్యత ఉంటుంది:\n• వైద్యులు తమ ఖాతాలో నమోదైన రోగుల వివరాలను మాత్రమే చూడగలరు.\n• రోగులు తమ స్వంత ప్రొఫైల్, స్కాన్‌లు, నివేదికలు మరియు నోటిఫికేషన్లను మాత్రమే చూడగలరు.\n• ప్రతి API అభ్యర్థన అధికారాలను ధృవీకరించి ఆడిట్ లాగ్‌లో నమోదు చేస్తుంది.",
            "hi": "Neuro Scan AI में सख्त बैकएंड डेटा गोपनीयता लागू है:\n• डॉक्टर केवल अपने पंजीकृत रोगियों के रिकॉर्ड और रिपोर्ट देख सकते हैं।\n• रोगी केवल अपनी प्रोफ़ाइल, स्कैन, रिपोर्ट और सूचनाएं देख सकते हैं।\n• प्रत्येक सुरक्षित API और फ़ाइल डाउनलोड पर प्रमाणीकरण और स्वामित्व जांचा जाता है।",
        },
    },
    "model_info": {
        "phrases": ("which model", "what model", "model accuracy", "how accurate", "dataset", "how was it trained", "classes", "f1 score", "roc auc"),
        "keywords": ("model", "accuracy", "dataset", "hog", "pca", "svm", "resnet", "resnet18", "trained", "training", "metrics", "f1", "auc", "limitations", "మోడల్", "ఖచ్చితత్వం", "డేటాసెట్", "मॉडल", "सटीकता", "डेटासेट"),
        "doctor": {
            "en": "Model & Evaluation Summary:\n• Primary Classifier: HOG (8,100) + PCA (300) + RBF-SVM (sklearn)\n• Auxiliary Explainer (Grad-CAM): PyTorch ResNet18\n• Dataset: Mars-Shot-X-Dataset (5,712 2D brain MRI JPEGs; 4 classes: glioma, meningioma, notumor, pituitary; no patient IDs or segmentation masks)\n• Held-out Test Metrics (n=703, similarity-grouped): 92.89% accuracy, 92.73% Macro F1, 0.9901 ROC-AUC (OvR).\n• Outputs are research/review aids, not confirmed diagnoses.",
            "te": "మోడల్ వివరాలు:\n• ప్రధాన వర్గీకరణ మోడల్: HOG + PCA + RBF-SVM\n• Grad-CAM వివరణ మోడల్: ResNet18\n• డేటాసెట్: 5,712 బ్రెయిన్ MRI చిత్రాలు (4 తరగతులు: glioma, meningioma, notumor, pituitary)\n• పరీక్ష ఖచ్చితత్వం (n=703): 92.89%, Macro F1: 92.73%, ROC-AUC: 0.9901.\n• ఇవి సమీక్ష సహాయకాలు మాత్రమే, నిర్ధారణలు కావు.",
            "hi": "मॉडल एवं मूल्यांकन सारांश:\n• प्राथमिक मॉडल: HOG (8,100) + PCA (300) + RBF-SVM\n• Grad-CAM व्याख्या मॉडल: PyTorch ResNet18\n• डेटासेट: 5,712 2D ब्रेन MRI छवियां (4 वर्ग: glioma, meningioma, notumor, pituitary)\n• परीक्षण परिणाम (n=703): 92.89% सटीकता, 92.73% Macro F1, 0.9901 ROC-AUC.\n• ये समीक्षा सहायक हैं, पुष्ट निदान नहीं।",
        },
        "patient": {
            "en": "The system uses a trained computer vision model that learned from thousands of brain MRI examples across 4 pattern groups (glioma, meningioma, pituitary, and no tumor). It helps organize scans for your doctor — only a real doctor can confirm what a scan means.",
            "te": "ఈ సిస్టమ్ వేలాది బ్రెయిన్ MRI చిత్రాల నుండి నేర్చుకున్న కంప్యూటర్ మోడల్‌ను ఉపయోగిస్తుంది (4 వర్గాలు). ఇది మీ వైద్యుడికి సహాయపడటానికి మాత్రమే — నిజమైన నిర్ధారణ వైద్యుడే చేస్తారు.",
            "hi": "यह सिस्टम हजारों ब्रेन MRI उदाहरणों से सीखे गए कंप्यूटर मॉडल का उपयोग करता है (4 वर्ग)। यह केवल डॉक्टर की सहायता के लिए है — सही निष्कर्ष केवल डॉक्टर बताते हैं।",
        },
    },
    "class_definitions": {
        "phrases": ("what is glioma", "what is meningioma", "what is pituitary", "what is notumor", "what is no tumor", "4 classes", "meaning of classes", "types of tumor"),
        "keywords": ("glioma", "meningioma", "pituitary", "notumor", "గ్లియోమా", "మెనింజియోమా", "పిట్యూటరీ", "ग्लियोमा", "मेनिंगियोमा", "पिट्यूटरी"),
        "both": {
            "en": "General definitions of the model's 4 training categories (not a diagnosis):\n• Glioma: a growth arising in glial (supporting) cells of the brain.\n• Meningioma: a growth arising from the meninges, the protective membranes covering the brain (many are slow-growing).\n• Pituitary: refers to patterns near the pituitary gland, a small hormone-regulating gland at the base of the brain.\n• No Tumor (notumor): patterns resembling typical brain MRI training scans without a tumor.\nOnly a qualified radiologist/doctor can interpret your actual scan.",
            "te": "మోడల్‌లోని 4 వర్గాల సాధారణ అర్థాలు (ఇది నిర్ధారణ కాదు):\n• Glioma: మెదడుకు సహాయపడే కణాలలో ఏర్పడే పెరుగుదల.\n• Meningioma: మెదడు చుట్టూ ఉన్న రక్షణ పొరపై ఏర్పడే పెరుగుదల.\n• Pituitary: మెదడు అడుగు భాగంలో హార్మోన్లను నియంత్రించే చిన్న గ్రంధి వద్ద కనిపించే నమూనా.\n• No Tumor: సాధారణ బ్రెయిన్ MRI చిత్రాలను పోలిన నమూనా.\nదయచేసి మీ డాక్టర్‌తో నిర్ధారించుకోండి.",
            "hi": "मॉडल के 4 वर्गों का सामान्य अर्थ (यह निदान नहीं है):\n• Glioma: मस्तिष्क की सहायक कोशिकाओं में होने वाली वृद्धि।\n• Meningioma: मस्तिष्क की सुरक्षात्मक झिल्ली पर होने वाली वृद्धि।\n• Pituitary: मस्तिष्क के निचले हिस्से में हार्मोन नियंत्रित करने वाली छोटी ग्रंथि से जुड़ा पैटर्न।\n• No Tumor: सामान्य ब्रेन MRI उदाहरणों जैसा पैटर्न।\nवास्तविक जांच केवल डॉक्टर ही करते हैं।",
        },
    },
    "register_patient": {
        "phrases": ("register a patient", "register patient", "new patient", "add patient", "patient registration", "checkup date", "auto age", "patient id"),
        "keywords": ("register", "registration", "dob", "age", "checkup", "రోగి నమోదు", "కొత్త రోగి", "रोगी पंजीकरण", "नया रोगी", "पंजीकृत"),
        "doctor": {
            "en": "To register a new patient:\n1. Click 'Register New Patient' in the left sidebar.\n2. Enter Full Name and Date of Birth (Age auto-calculates).\n3. Optional: Gender, Contact Number, Email, Address, Referring Doctor, Checkup Date, Clinical History, Symptoms, and Previous MRI details.\n4. Click 'Save Patient' to auto-generate a unique Patient ID (e.g. PAT-2026-0001).",
            "te": "కొత్త రోగిని నమోదు చేయడానికి:\n1. ఎడమ సైడ్‌బార్‌లో 'కొత్త రోగి నమోదు' క్లిక్ చేయండి.\n2. రోగి పూర్తి పేరు మరియు పుట్టిన తేదీ నమోదు చేయండి (వయస్సు స్వయంచాలకంగా వస్తుంది).\n3. ఐచ్ఛిక వివరాలు మరియు పరీక్ష తేదీ జోడించి 'రోగిని సేవ్ చేయండి' క్లిక్ చేయండి.",
            "hi": "नया रोगी पंजीकृत करने के लिए:\n1. बाईं साइडबार से 'नया रोगी पंजीकरण' खोलें।\n2. पूरा नाम और जन्म तिथि दर्ज करें (आयु स्वतः गणना होगी)।\n3. वैकल्पिक जानकारी और जांच तिथि भरकर 'रोगी सहेजें' दबाएं।",
        },
        "patient": {
            "en": "Your doctor registers your patient record. If they give you a one-time link code (LINK-XXXXXXXX), enter it on 'My Dashboard' to connect your login to your record.",
            "te": "మీ రోగి రికార్డును మీ డాక్టర్ నమోదు చేస్తారు. వారు లింక్ కోడ్ (LINK-XXXXXXXX) ఇస్తే దానిని 'నా డాష్‌బోర్డ్' లో నమోదు చేయండి.",
            "hi": "आपका रोगी रिकॉर्ड डॉक्टर द्वारा बनाया जाता है। यदि डॉक्टर ने लिंक कोड (LINK-XXXXXXXX) दिया है, तो उसे 'मेरा डैशबोर्ड' पर दर्ज करें।",
        },
    },
    "patient_records": {
        "phrases": ("patient records", "view patient", "edit patient", "search patient", "filter patient", "link code", "invite code", "link account"),
        "keywords": ("records", "profile", "edit", "search", "filter", "invite", "link", "linked", "రికార్డులు", "ప్రొఫైల్", "लिंक", "प्रोफ़ाइल", "खोज"),
        "doctor": {
            "en": "Open 'Patient Records' in the sidebar to search by Patient ID, name, phone, or email, filter by status, edit patient details, upload MRI scans, or view profiles. Inside a patient's profile you can also generate a one-time code (LINK-XXXXXXXX) so the patient can link their portal login.",
            "te": "'రోగుల రికార్డులు' లో పేరు, ID, ఫోన్ లేదా ఇమెయిల్‌తో వెతకవచ్చు, వివరాలు సవరించవచ్చు, MRI అప్‌లోడ్ చేయవచ్చు మరియు లింక్ కోడ్ (LINK-XXXXXXXX) రూపొందించవచ్చు.",
            "hi": "'रोगी रिकॉर्ड' में आप ID, नाम, फ़ोन या ईमेल से खोज, फ़िल्टर, संपादन और MRI अपलोड कर सकते हैं। प्रोफ़ाइल में जाकर लिंक कोड (LINK-XXXXXXXX) भी बना सकते हैं।",
        },
        "patient": {
            "en": "To connect your login with your doctor-registered record, go to 'My Dashboard', enter the one-time code (LINK-XXXXXXXX) from your doctor, and click 'Link Account'.",
            "te": "మీ డాక్టర్ నమోదు చేసిన రికార్డును మీ ఖాతాతో కలపడానికి 'నా డాష్‌బోర్డ్' లో LINK-XXXXXXXX కోడ్ నమోదు చేసి 'ఖాతాను లింక్ చేయండి' క్లిక్ చేయండి.",
            "hi": "अपने डॉक्टर द्वारा बनाए गए रिकॉर्ड से जुड़ने के लिए 'मेरा डैशबोर्ड' पर LINK-XXXXXXXX कोड डालकर 'खाता जोड़ें' दबाएं।",
        },
    },
    "upload_mri": {
        "phrases": ("upload mri", "upload an mri", "upload scan", "how to upload", "supported format", "file size", "max size", "file format"),
        "keywords": ("upload", "format", "formats", "png", "jpg", "jpeg", "bmp", "tiff", "dicom", "nifti", "drag", "drop", "అప్‌లోడ్", "ఫార్మాట్", "अपलोड", "फ़ॉर्मैट"),
        "doctor": {
            "en": "To upload a Brain MRI scan:\n1. Open 'Upload MRI Scan' in the sidebar.\n2. Select an existing patient.\n3. Upload a valid 2D image (PNG, JPG/JPEG, BMP, TIFF; max 50 MB).\n4. Note: DICOM/NIfTI require optional server readers (pydicom/nibabel).\n5. Click 'Analyze MRI Scan' after validation passes.",
            "te": "MRI స్కాన్ అప్‌లోడ్ చేయడానికి:\n1. 'MRI స్కాన్‌ను అప్‌లోడ్ చేయండి' తెరవండి.\n2. రోగిని ఎంచుకుని PNG, JPG/JPEG, BMP లేదా TIFF చిత్రాన్ని (గరిష్టంగా 50 MB) అప్‌లోడ్ చేయండి.\n3. ధృవీకరణ తర్వాత 'MRI స్కాన్‌ను విశ్లేషించండి' క్లిక్ చేయండి.",
            "hi": "MRI स्कैन अपलोड करने के लिए:\n1. 'MRI स्कैन अपलोड करें' खोलें।\n2. रोगी चुनें और PNG, JPG/JPEG, BMP या TIFF छवि (अधिकतम 50 MB) अपलोड करें।\n3. सत्यापन के बाद 'MRI स्कैन का विश्लेषण करें' दबाएं।",
        },
        "patient": {
            "en": "Click 'Upload MRI Scan' and choose a clear PNG, JPG/JPEG, BMP, or TIFF brain MRI image (max 50 MB). To store older hospital scans separately without running AI automatically, use 'Previous MRI Scans'.",
            "te": "'MRI స్కాన్‌ను అప్‌లోడ్ చేయండి' క్లిక్ చేసి PNG, JPG/JPEG, BMP లేదా TIFF చిత్రాన్ని జోడించండి. పాత ఆసుపత్రి స్కాన్‌లను విడిగా భద్రపరచడానికి 'మునుపటి MRI స్కాన్‌లు' వాడండి.",
            "hi": "'MRI स्कैन अपलोड करें' खोलकर स्पष्ट PNG, JPG/JPEG, BMP या TIFF छवि चुनें। पुराने अस्पताल स्कैन अलग सहेजने के लिए 'पिछले MRI स्कैन' उपयोग करें।",
        },
    },
    "rejected_image": {
        "phrases": ("why rejected", "invalid image", "brain mri not detected", "single colour", "single color", "low confidence", "inconclusive", "nan error"),
        "keywords": ("reject", "rejected", "invalid", "blank", "empty", "circle", "drawing", "sketch", "gradient", "chart", "document", "corrupt", "inconclusive", "error", "తిరస్కరించ", "చెల్లని", "अस्वीकार", "अमान्य"),
        "both": {
            "en": "Before AI inference, a multi-stage validation pipeline checks file integrity, dimensions (64–4096 px), blank/single-color frames, pure noise, geometric drawings/shapes (circles, squares, triangles, sketches, gradients, cartoons), bright documents/charts, and vivid color photos. Invalid inputs never reach the model. If model confidence is below 55%, the result is marked inconclusive ('LOW_CONFIDENCE') instead of forcing a label.",
            "te": "AI విశ్లేషణకు ముందే ఖాళీ చిత్రాలు, ఒకే రంగు చిత్రాలు, డ్రాయింగ్‌లు/ఆకారాలు, గ్రాఫ్‌లు, డాక్యుమెంట్లు, రంగు ఫోటోలు మరియు పాడైన ఫైళ్లు తిరస్కరించబడతాయి. మోడల్ విశ్వాసం 55% కన్నా తక్కువ ఉంటే ఫలితాన్ని అస్పష్టంగా ('LOW_CONFIDENCE') చూపుతుంది.",
            "hi": "AI विश्लेषण से पहले खाली, एक रंग, चित्रकारी/आकार, ग्रेडिएंट, चार्ट, दस्तावेज़, रंगीन फ़ोटो और खराब फ़ाइलें अस्वीकार की जाती हैं। यदि मॉडल विश्वास 55% से कम हो, तो परिणाम 'अनिश्चित' (LOW_CONFIDENCE) दिखाया जाता है।",
        },
    },
    "previous_scans": {
        "phrases": ("previous scan", "previous mri", "historical scan", "add previous", "old scan", "earlier hospital", "other hospital", "hospital report", "analyze historical"),
        "keywords": ("previous", "historical", "history", "prior", "hospital", "మునుపటి", "పాత", "చారిత్రక", "पिछला", "पिछले", "पुराना", "ऐतिहासिक"),
        "doctor": {
            "en": "Open 'Patient Records' → click 'Profile' on an assigned patient → scroll to 'Previous Hospital MRI Scans (Historical Records)'. You can preview the uploaded image, download any attached previous hospital report, or explicitly click 'Analyze Historical Scan' to run validated AI analysis (stored separately as HIS-AI-*).",
            "te": "'రోగుల రికార్డులు' → మీ రోగి 'ప్రొఫైల్' → 'మునుపటి ఆసుపత్రి MRI స్కాన్‌లు'. ఇక్కడ పాత చిత్రం, పాత నివేదిక చూడవచ్చు మరియు అవసరమైతే 'చారిత్రక స్కాన్‌ను విశ్లేషించండి' క్లిక్ చేయవచ్చు.",
            "hi": "'रोगी रिकॉर्ड' → अपने रोगी की 'प्रोफ़ाइल' → 'पिछले अस्पताल MRI स्कैन'। यहां पुरानी छवि और रिपोर्ट देख सकते हैं और चाहें तो 'ऐतिहासिक स्कैन का विश्लेषण करें' दबा सकते हैं।",
        },
        "patient": {
            "en": "Click 'Previous MRI Scans' in the left sidebar → '+ Add Previous Scan'. Choose your MRI file and optionally enter scan date, hospital name, modality, sequence, notes, and previous hospital report. It is saved separately as a historical record — AI analysis does NOT run automatically. You can click 'Analyze Historical Scan' explicitly later.",
            "te": "ఎడమ సైడ్‌బార్‌లో 'మునుపటి MRI స్కాన్‌లు' → '+ మునుపటి స్కాన్‌ను జోడించండి'. ఫైల్ ఎంచుకుని తేదీ, ఆసుపత్రి పేరు, గమనికలు మరియు పాత నివేదిక (ఐచ్ఛికం) జోడించండి. AI విశ్లేషణ స్వయంచాలకంగా జరగదు.",
            "hi": "बाईं साइडबार में 'पिछले MRI स्कैन' → '+ पिछला स्कैन जोड़ें'। फ़ाइल चुनकर वैकल्पिक रूप से तिथि, अस्पताल का नाम, नोट्स और पुरानी रिपोर्ट जोड़ें। AI विश्लेषण स्वतः नहीं चलता।",
        },
    },
    "compare_scans": {
        "phrases": ("compare scan", "mri comparison", "side by side", "side-by-side", "compare previous", "tumor grow", "tumor shrink"),
        "keywords": ("compare", "comparison", "difference", "change", "పోల్చ", "పోలిక", "तुलना", "अंतर"),
        "both": {
            "en": "Open 'MRI Comparison' in the left sidebar to select a Previous Hospital Scan and a Current MRI Scan side by side. It is strictly visual side-by-side viewing — because different scanners, sequences, and slice angles alter appearance, the app does not automatically claim tumor growth, shrinkage, or disappearance. Consult a qualified radiologist.",
            "te": "మునుపటి మరియు ప్రస్తుత MRI స్కాన్‌లను పక్కపక్కన చూడటానికి 'MRI పోలిక' తెరవండి. వేర్వేరు స్కానర్లు మరియు సెట్టింగుల వల్ల తేడాలు ఉండవచ్చు కాబట్టి యాప్ స్వయంచాలకంగా వైద్య నిర్ధారణ చేయదు.",
            "hi": "पिछले और वर्तमान स्कैन को साथ-साथ देखने के लिए 'MRI तुलना' खोलें। अलग स्कैनर या सीक्वेंस के कारण अंतर हो सकता है, इसलिए ऐप स्वतः ट्यूमर बढ़ने या घटने का दावा नहीं करता।",
        },
    },
    "gradcam": {
        "phrases": ("grad-cam", "grad cam", "red area", "blue area", "yellow area", "heatmap overlay", "opacity slider", "zoom in", "zoom out"),
        "keywords": ("gradcam", "grad", "cam", "heatmap", "overlay", "highlight", "highlighted", "opacity", "zoom", "pan", "legend", "హైలైట్", "హీట్‌మ్యాప్", "हाइलाइट", "हीटमैप"),
        "doctor": {
            "en": "Grad-CAM shows where the ResNet18 CNN focused attention (Red = higher, Yellow = medium, Blue = lower). Use the viewer controls to toggle overlay, adjust opacity, switch between Side-by-Side / Original / Overlay, zoom (1×–4×), pan, reset view, or download the PNG. Grad-CAM is NOT a confirmed lesion segmentation mask.",
            "te": "Grad-CAM మోడల్ దృష్టి పెట్టిన ప్రాంతాన్ని చూపుతుంది (ఎరుపు = ఎక్కువ, పసుపు = మధ్యస్థం, నీలం = తక్కువ). జూమ్, ప్యాన్, ఒపాసిటీ స్లైడర్ మరియు ఓవర్‌లే టోగుల్ ఉపయోగించవచ్చు. ఇది నిర్ధారించిన ట్యూమర్ సరిహద్దు కాదు.",
            "hi": "Grad-CAM दिखाता है कि मॉडल ने किस क्षेत्र पर ध्यान दिया (लाल = अधिक, पीला = मध्यम, नीला = कम)। आप ज़ूम, पैन, ओपैसिटी स्लाइडर और ओवरले टॉगल उपयोग कर सकते हैं। यह पुष्ट ट्यूमर सीमा नहीं है।",
        },
        "patient": {
            "en": "The colored area on the second image shows where the computer looked most (Red = more attention, Yellow = medium, Blue = less). Think of it like a highlighter pen — it does NOT confirm a tumor or disease in that exact spot.",
            "te": "రెండవ చిత్రంలో రంగులు ఉన్న ప్రాంతం కంప్యూటర్ ఎక్కడ ఎక్కువ చూసిందో మాత్రమే తెలియజేస్తుంది (ఎరుపు = ఎక్కువ, పసుపు = మధ్యస్థం, నీలం = తక్కువ). అక్కడ సమస్య ఉందని ఇది నిర్ధారించదు.",
            "hi": "दूसरी छवि का रंगीन हिस्सा केवल दिखाता है कि कंप्यूटर ने कहां ज्यादा ध्यान दिया (लाल = अधिक, पीला = मध्यम, नीला = कम)। यह उस जगह ट्यूमर की पुष्टि नहीं करता।",
        },
    },
    "confidence": {
        "phrases": ("confidence score", "what does confidence mean", "probability chart", "ai result mean", "ai summary"),
        "keywords": ("confidence", "score", "percent", "probability", "probabilities", "chart", "graph", "flagged", "విశ్వాస", "స్కోర్", "సంభావ్యత", "विश्वास", "स्कोर", "संभावना"),
        "both": {
            "en": "A model confidence score shows how strongly the AI model supports its predicted label compared with its training examples. It is NOT the percentage chance that a patient has a disease. The probability bar chart shows relative scores across all 4 classes (glioma, meningioma, notumor, pituitary). Always discuss results with a doctor.",
            "te": "మోడల్ విశ్వాస స్కోర్ AI తన అంచనాకు ఎంత బలంగా మద్దతు ఇస్తుందో చూపిస్తుంది — ఇది వ్యాధి వచ్చే శాతం కాదు. బార్ గ్రాఫ్ 4 తరగతుల సాపేక్ష స్కోర్లను చూపిస్తుంది. ఎల్లప్పుడూ వైద్యుడిని సంప్రదించండి.",
            "hi": "मॉडल विश्वास स्कोर बताता है कि AI अपने अनुमान का कितना समर्थन करता है — यह बीमारी होने की प्रतिशत संभावना नहीं है। बार चार्ट सभी 4 वर्गों के सापेक्ष स्कोर दिखाता है।",
        },
    },
    "clinical_review": {
        "phrases": ("clinical review", "reviewed by", "review status", "pending review", "doctor comments", "mark reviewed"),
        "keywords": ("review", "reviewed", "radiologist", "pending", "comments", "notes", "సమీక్ష", "समीक्षा", "रेडियोलॉजिस्ट"),
        "doctor": {
            "en": "In 'MRI Analysis' → Section E ('Clinical Review Status'), you can update a scan's status between 'Pending radiologist review' and 'Reviewed', record the Checkup Date, and add Review Comments. Reports are never automatically marked Reviewed. Your name is recorded as Reviewed By.",
            "te": "'MRI విశ్లేషణ' → విభాగం E లో మీరు సమీక్ష స్థితిని మార్చవచ్చు, పరీక్ష తేదీ నమోదు చేయవచ్చు మరియు వ్యాఖ్యలు సేవ్ చేయవచ్చు. నివేదికలు స్వయంచాలకంగా 'Reviewed' అని మారవు.",
            "hi": "'MRI विश्लेषण' → अनुभाग E में आप स्थिति को 'Pending radiologist review' या 'Reviewed' में बदल सकते हैं, जांच तिथि दर्ज कर सकते हैं और टिप्पणियां जोड़ सकते हैं।",
        },
        "patient": {
            "en": "Your scan starts as 'Pending doctor review' until your doctor inspects it and saves their review notes. Once reviewed, your doctor's comments appear on your report page and PDF.",
            "te": "మీ డాక్టర్ పరిశీలించే వరకు మీ స్కాన్ 'వైద్యుల సమీక్ష పెండింగ్‌లో ఉంది' గా ఉంటుంది. వారు సమీక్షించిన తర్వాత గమనికలు మీ నివేదికలో కనిపిస్తాయి.",
            "hi": "डॉक्टर द्वारा जांच किए जाने तक आपका स्कैन 'डॉक्टर की समीक्षा लंबित' रहता है। समीक्षा के बाद डॉक्टर की टिप्पणियां आपकी रिपोर्ट और PDF में दिखाई देती हैं।",
        },
    },
    "download_pdf": {
        "phrases": ("download pdf", "download report", "print report", "professional report", "my report"),
        "keywords": ("pdf", "download", "report", "reports", "print", "save report", "నివేదిక", "డౌన్‌లోడ్", "रिपोर्ट", "डाउनलोड"),
        "doctor": {
            "en": "Open 'MRI Analysis' or 'AI Review Summary' and click 'Download Professional MRI Report (PDF)' — or click 'PDF' next to any scan in a patient's profile. Each PDF is a 2-page A4 document (white/navy print theme) containing patient info, examination details, probability chart, Original & Grad-CAM images, findings, clinical review, and safety notice in English, Telugu, or Hindi.",
            "te": "'MRI విశ్లేషణ', 'AI సమీక్ష సారాంశం' లేదా రోగి ప్రొఫైల్ నుండి 2-పేజీల ప్రొఫెషనల్ A4 PDF నివేదికను (English, తెలుగు లేదా हिन्दी లో) డౌన్‌లోడ్ చేయవచ్చు.",
            "hi": "'MRI विश्लेषण', 'AI समीक्षा सारांश' या रोगी प्रोफ़ाइल से 2-पृष्ठ प्रोफेशनल A4 PDF रिपोर्ट (English, తెలుగు या हिन्दी में) डाउनलोड की जा सकती है।",
        },
        "patient": {
            "en": "Open 'My Dashboard', 'My Scans', or 'MRI Analysis' and click 'Download My MRI Report (PDF)'. It produces a clean 2-page A4 patient-friendly PDF with simple explanations and your MRI images.",
            "te": "'నా డాష్‌బోర్డ్', 'నా స్కాన్‌లు' లేదా 'MRI విశ్లేషణ' లో 'నా MRI నివేదికను డౌన్‌లోడ్ చేయండి (PDF)' క్లిక్ చేయండి.",
            "hi": "'मेरा डैशबोर्ड', 'मेरे स्कैन' या 'MRI विश्लेषण' में 'मेरी MRI रिपोर्ट डाउनलोड करें (PDF)' पर क्लिक करें।",
        },
    },
    "scan_history": {
        "phrases": ("scan history", "analysis history", "my scans", "delete scan", "delete record", "remove scan"),
        "keywords": ("delete", "remove", "history", "scans", "past", "చరిత్ర", "తొలగించ", "इतिहास", "हटाएं"),
        "both": {
            "en": "Open 'MRI Analysis History' (Doctor) or 'My Scans' (Patient) to view all analyzed scans, open reports, or delete your own scan records. Historical hospital scans are stored separately under 'Previous MRI Scans' (Patient) or inside each patient's profile (Doctor).",
            "te": "విశ్లేషించిన అన్ని స్కాన్‌లను చూడటానికి లేదా తొలగించడానికి 'MRI విశ్లేషణ చరిత్ర' (వైద్యుడు) లేదా 'నా స్కాన్‌లు' (రోగి) తెరవండి.",
            "hi": "सभी विश्लेषित स्कैन देखने या हटाने के लिए 'MRI विश्लेषण इतिहास' (डॉक्टर) या 'मेरे स्कैन' (रोगी) खोलें।",
        },
    },
    "notifications": {
        "phrases": ("mark as read", "mark all read", "unread count", "bell icon"),
        "keywords": ("notification", "notifications", "bell", "alert", "unread", "నోటిఫికేషన్", "सूचना", "घंटी"),
        "both": {
            "en": "Click the bell icon right beside your name in the top-right header to open notifications. A red badge displays your unread count (polled every 30s). You can mark items read, mark all read, delete notifications, or click 'View all notifications'. Notifications are strictly isolated to your own account.",
            "te": "పైభాగంలో మీ పేరు పక్కన ఉన్న బెల్ ఐకాన్ క్లిక్ చేసి నోటిఫికేషన్లు చూడండి. చదివినట్లు గుర్తించడం, అన్నీ చదివినట్లు మార్చడం లేదా తొలగించడం చేయవచ్చు.",
            "hi": "ऊपर दाईं ओर अपने नाम के पास घंटी आइकन दबाकर सूचनाएं देखें। आप उन्हें पढ़ा हुआ चिह्नित कर सकते हैं, हटा सकते हैं या पूरी सूची खोल सकते हैं।",
        },
    },
    "language": {
        "phrases": ("change language", "switch language", "app language", "telugu mode", "hindi mode"),
        "keywords": ("language", "telugu", "hindi", "english", "translate", "multilingual", "భాష", "తెలుగు", "హిందీ", "भाषा", "हिन्दी", "तेलुगु"),
        "both": {
            "en": "Use the language dropdown in the top-right header to switch immediately between English, తెలుగు (Telugu), and हिन्दी (Hindi) without refreshing. Each user's language choice is saved independently and also passed to PDF downloads.",
            "te": "పైభాగంలో కుడివైపు ఉన్న భాష డ్రాప్‌డౌన్ నుండి English, తెలుగు లేదా हिन्दी ఎంచుకోండి. మీ ఎంపిక మీ ఖాతాకు సేవ్ అవుతుంది.",
            "hi": "ऊपर दाईं ओर भाषा ड्रॉपडाउन से English, తెలుగు या हिन्दी तुरंत चुनें। आपकी पसंद प्रत्येक खाते के लिए अलग से सहेजी जाती है।",
        },
    },
    "theme": {
        "phrases": ("dark mode", "light mode", "change theme", "switch theme", "sun icon", "moon icon"),
        "keywords": ("dark", "light", "theme", "mode", "sun", "moon", "color", "colors", "డార్క్", "లైట్", "థీమ్", "डार्क", "लाइट", "थीम"),
        "both": {
            "en": "Click the Sun/Moon icon in the top-right header to switch between Light Mode and Dark Mode. Your theme preference is saved separately for each user account across refreshes and logins. PDF reports always keep their white/navy print theme.",
            "te": "లైట్ మోడ్ / డార్క్ మోడ్ కోసం పైభాగంలోని సూర్యుడు/చంద్రుడు బటన్‌ను క్లిక్ చేయండి. PDF నివేదికలు ఎల్లప్పుడూ ప్రింట్ థీమ్‌లోనే ఉంటాయి.",
            "hi": "लाइट मोड और डार्क मोड बदलने के लिए ऊपर दाईं ओर सूर्य/चंद्रमा आइकन दबाएं। PDF रिपोर्ट हमेशा प्रिंट थीम में रहती हैं।",
        },
    },
    "contact_support": {
        "phrases": ("help and support", "contact support", "submit ticket", "support request", "report a bug", "faq", "user guide"),
        "keywords": ("support", "help", "ticket", "issue", "problem", "bug", "contact", "faq", "guide", "సహాయం", "మద్దతు", "సమస్య", "सहायता", "समर्थन", "समस्या", "गाइड"),
        "both": {
            "en": "Click 'Help & Support' at the bottom of the left sidebar (above Logout) to browse 10 expandable FAQs, read step-by-step Doctor & Patient guides, submit a support request (with optional PNG/JPG/PDF/TXT attachment up to 10 MB), and track its status ('Submitted', 'In Progress', or 'Resolved').",
            "te": "ఎడమ సైడ్‌బార్ క్రింద ఉన్న 'సహాయం & మద్దతు' తెరిచి FAQ లు, గైడ్‌లు చూడవచ్చు మరియు మీ సమస్యపై మద్దతు అభ్యర్థనను పంపవచ్చు.",
            "hi": "बाईं साइडबार में नीचे 'सहायता एवं समर्थन' खोलकर FAQ, चरण-दर-चरण गाइड देखें और अपना समर्थन अनुरोध सबमिट करके स्थिति ट्रैक करें।",
        },
    },
    "dashboard": {
        "phrases": ("doctor dashboard", "patient dashboard", "quick actions", "kpi cards", "stats"),
        "keywords": ("dashboard", "home", "stats", "summary", "డాష్‌బోర్డ్", "डैशबोर्ड"),
        "doctor": {
            "en": "The Doctor Dashboard shows your Registered Patients count, Total MRI Scans, Completed AI Analyses, Pending Reviews, Quick Actions ('Register New Patient' & 'Upload MRI Scan'), Recent Patient Registrations, and Recent MRI Analysis Records.",
            "te": "వైద్యుల డాష్‌బోర్డ్‌లో నమోదైన రోగులు, మొత్తం MRI స్కాన్‌లు, పూర్తయిన విశ్లేషణలు, పెండింగ్ సమీక్షలు, త్వరిత చర్యలు మరియు ఇటీవలి రికార్డులు కనిపిస్తాయి.",
            "hi": "डॉक्टर डैशबोर्ड पर पंजीकृत रोगी, कुल MRI स्कैन, पूर्ण विश्लेषण, लंबित समीक्षाएं, त्वरित कार्य और हालिया रिकॉर्ड दिखते हैं।",
        },
        "patient": {
            "en": "Your Dashboard shows a welcome header, patient record linking (if not yet linked), your linked Patient ID/details, your MRI Scan History, quick Upload button, and links to view or download PDF reports.",
            "te": "మీ డాష్‌బోర్డ్‌లో స్వాగత సందేశం, రోగి రికార్డు లింక్ చేసే ఎంపిక, మీ MRI స్కాన్ చరిత్ర మరియు PDF డౌన్‌లోడ్ బటన్లు ఉంటాయి.",
            "hi": "आपके डैशबोर्ड पर स्वागत संदेश, रोगी रिकॉर्ड लिंकिंग, आपका MRI स्कैन इतिहास और PDF डाउनलोड बटन दिखाई देते हैं।",
        },
    },
}

_PAGE_HINTS = {
    "upload": "upload_mri",
    "analysis": "gradcam",
    "summary": "download_pdf",
    "previous-scans": "previous_scans",
    "compare": "compare_scans",
    "patients": "patient_records",
    "register-patient": "register_patient",
    "patient-profile": "previous_scans",
    "notifications": "notifications",
    "help-support": "contact_support",
    "dashboard": "dashboard",
    "history": "scan_history",
}


def _tokenize(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _score_intent(entry: dict[str, Any], low: str, tokens: set[str]) -> float:
    score = 0.0
    for phrase in entry.get("phrases", ()):
        if phrase in low:
            score += 4.5 + min(2.0, len(phrase.split()) * 0.5)
    for kw in entry.get("keywords", ()):
        if " " in kw:
            if kw in low:
                score += 3.5
        elif not kw.isascii():
            if kw in low:
                score += 3.5
        elif kw in tokens:
            score += 2.5
        elif len(kw) >= 4 and kw in low:
            score += 1.8
    return score


def generate_support_reply(
    message: str,
    user_role: str,
    preferred_language: str = "en",
    current_page: str | None = None,
) -> dict[str, str]:
    """Generate a fast, deterministic, verified, safety-guarded multilingual reply
    covering every feature, page, workflow, and concept in Neuro Scan AI.
    """
    text = (message or "").strip()
    low = text.lower()
    tokens = _tokenize(low)
    lang = detect_language(text, preferred_language)
    role_key = "doctor" if user_role == "doctor" else "patient"

    # 1. Medical safety guardrails ALWAYS run first
    if any(k in low for k in _MEDICAL_SAFETY_KW):
        return {"reply": KB["medical_safety"][lang], "language": lang, "intent": "medical_safety"}

    # 2. Specific numeric confidence explanation (e.g. "What does 73.3% confidence mean?")
    pct_match = _PERCENT_RE.search(text)
    if pct_match and any(w in low for w in ("confid", "mean", "score", "chance", "విశ్వాస", "అర్థం", "विश्वास", "मतलब", "स्कोर")):
        pct = pct_match.group(1)
        replies = {
            "en": (
                f"The AI model gave its prediction a confidence score of {pct}%. "
                f"This describes how strongly the model supports that prediction. "
                f"It does not mean that you have a {pct}% chance of having a disease. "
                "Please discuss your scan and report with a qualified doctor or radiologist."
            ),
            "te": (
                f"AI మోడల్ తన అంచనాకు {pct}% విశ్వాస స్కోర్ ఇచ్చింది. "
                f"ఇది మోడల్ ఆ అంచనాకు ఎంత బలంగా మద్దతు ఇస్తుందో మాత్రమే చూపిస్తుంది. "
                f"దీని అర్థం మీకు {pct}% వ్యాధి వచ్చే అవకాశం ఉందని కాదు. "
                "దయచేసి మీ వైద్యుడు లేదా రేడియాలజిస్ట్‌తో చర్చించండి."
            ),
            "hi": (
                f"AI मॉडल ने अपने अनुमान को {pct}% विश्वास स्कोर दिया है। "
                f"यह बताता है कि मॉडल उस अनुमान का कितना समर्थन करता है। "
                f"इसका यह अर्थ नहीं है कि आपको बीमारी होने की {pct}% संभावना है। "
                "कृपया अपने डॉक्टर या रेडियोलॉजिस्ट से परामर्श लें।"
            ),
        }
        return {"reply": replies[lang], "language": lang, "intent": "confidence_numeric"}

    # 3. Weighted scoring across the entire application knowledge base
    best_intent: str | None = None
    best_score = 0.0
    for intent, entry in KB.items():
        if intent in ("medical_safety", "unknown", "greeting"):
            continue
        sc = _score_intent(entry, low, tokens)
        if sc > best_score:
            best_score = sc
            best_intent = intent

    if best_intent and best_score >= 1.8:
        entry = KB[best_intent]
        pool = entry.get(role_key) or entry.get("both")
        return {"reply": pool[lang], "language": lang, "intent": best_intent}

    # 4. Greeting check (after specific intents)
    if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", low) if k.isascii() else (k in low) for k in KB["greeting"]["keywords"]):
        pool = KB["greeting"][role_key]
        return {"reply": pool[lang], "language": lang, "intent": "greeting"}

    # 5. Page-context fallback for vague help questions ("what do I do here?", "explain this page")
    if any(w in low for w in ("this page", "here", "what do i do", "explain", "help me", "ఈ పేజీ", "इस पेज", "यहां")):
        hint_intent = _PAGE_HINTS.get(current_page or "")
        if hint_intent and hint_intent in KB:
            entry = KB[hint_intent]
            pool = entry.get(role_key) or entry.get("both")
            return {"reply": pool[lang], "language": lang, "intent": f"context_{hint_intent}"}

    # 6. Honest unknown fallback
    return {"reply": KB["unknown"][lang], "language": lang, "intent": "unknown"}
