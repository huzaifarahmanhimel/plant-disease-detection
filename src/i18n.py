"""Interface text in Bangla (bn) and English (en). Default language: config.LANGUAGE."""
from __future__ import annotations

_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

STRINGS = {
    "bn": {
        "title": "🌱 এআই বহু-ফসল রোগ শনাক্তকরণ সিস্টেম",
        "description": "গাছের পাতার ছবি আপলোড করুন বা ক্যামেরায় তুলুন। কৃত্রিম বুদ্ধিমত্তা (এআই) গাছটি চিনবে এবং সম্ভাব্য রোগ শনাক্ত করবে।",
        "tab_upload": "ছবি আপলোড",
        "tab_camera": "ক্যামেরা",
        "img_upload": "পাতার ছবি",
        "img_camera": "পাতার ছবি তুলুন",
        "btn_detect": "রোগ শনাক্ত করুন",
        "btn_clear": "মুছে ফেলুন",
        "tips": "**পরামর্শ:** একটি পাতা ফ্রেমের বেশিরভাগ জায়গা জুড়ে রাখুন, দিনের আলোয় পরিষ্কার (ঝাপসা নয়) ছবি তুলুন, এবং পাতার আক্রান্ত দিকটি দেখান।",
        "idle": "পাতার ছবির অপেক্ষায়...",
        "lbl_plant": "গাছের নাম",
        "lbl_condition": "রোগ / অবস্থা",
        "lbl_confidence": "নিশ্চয়তার হার",
        "lbl_health": "স্বাস্থ্য অবস্থা",
        "lbl_topk": "সম্ভাব্য ফলাফল",
        "tab_symptoms": "লক্ষণ",
        "tab_causes": "কারণ",
        "tab_treatment": "চিকিৎসা / দমন",
        "tab_prevention": "প্রতিরোধ",
        "gradcam_title": "### গ্রেড-ক্যাম (Grad-CAM): এআই পাতার কোন অংশ দেখে সিদ্ধান্ত নিয়েছে",
        "cam_original": "মূল পাতার ছবি",
        "cam_heatmap": "এআই মনোযোগ হিটম্যাপ",
        "cam_overlay": "হিটম্যাপ ওভারলে",
        "supported": "**সমর্থিত গাছ:**",
        "healthy": "সুস্থ",
        "diseased": "রোগাক্রান্ত",
        "not_identified": "শনাক্ত হয়নি",
        "no_image": "আগে একটি পাতার ছবি আপলোড করুন বা ক্যামেরায় তুলুন।",
        "model_missing": "মডেল লোড হয়নি:",
        "no_model_file": "{path} এ কোনো প্রশিক্ষিত মডেল নেই। আগে `python src/train.py` চালান।",
        "msg_uncertain": "গাছ বা রোগটি নিশ্চিতভাবে শনাক্ত করা যায়নি। অনুগ্রহ করে আক্রান্ত পাতার একটি পরিষ্কার ছবি দিন।",
        "msg_unknown": "এই ছবিটি সমর্থিত কোনো গাছ বা রোগের সাথে মিলছে না।",
        "low_conf_note": "নিচের অনুমানটির নিশ্চয়তা কম ({conf})।",
        "info_hidden": "ফলাফল অনিশ্চিত হওয়ায় এই তথ্য দেখানো হচ্ছে না।",
        "result_line": "{plant}: {condition} ({conf} নিশ্চয়তা)",
        "q_small": "ছবিটি খুব ছোট ({w}x{h} পিক্সেল)।",
        "q_dark": "ছবিটি খুব অন্ধকার।",
        "q_bright": "ছবিটি অতিরিক্ত উজ্জ্বল।",
        "q_blurry": "ছবিটি ঝাপসা।",
        "cli_likely": "সম্ভাব্য ফলাফল (নিশ্চয়তা কম):",
        "cli_plant": "গাছ",
        "cli_condition": "অবস্থা",
        "cli_status": "স্বাস্থ্য",
        "cli_confidence": "নিশ্চয়তা",
        "cli_symptoms": "লক্ষণ",
        "cli_causes": "সম্ভাব্য কারণ",
        "cli_treatment": "চিকিৎসা",
        "cli_prevention": "প্রতিরোধ",
        "cli_note": "দ্রষ্টব্য",
        "cam_saved": "গ্রেড-ক্যাম সংরক্ষিত হয়েছে:",
        "disclaimer": (
            "এটি এআই-ভিত্তিক প্রাথমিক শনাক্তকরণ, নিশ্চিত কৃষি রোগনির্ণয় নয়। কোনো বালাইনাশক বা "
            "চিকিৎসা প্রয়োগের আগে স্থানীয় উপসহকারী কৃষি কর্মকর্তা (কৃষি সম্প্রসারণ অধিদপ্তর) বা "
            "উদ্ভিদ রোগ বিশেষজ্ঞের পরামর্শ নিন।"
        ),
        "tab_chat": "💬 প্ল্যান্ট ডাক্তারকে জিজ্ঞেস করুন",
        "chat_intro": "### 💬 প্ল্যান্ট ডাক্তারকে জিজ্ঞেস করুন\nরোগ, লক্ষণ, চিকিৎসা বা প্রতিরোধ নিয়ে প্রশ্ন করুন। ছবি পরীক্ষা করে থাকলে সেই ফলাফল ধরে উত্তর দেবে।",
        "chat_placeholder": "যেমন: এই রোগের চিকিৎসা কী? / আলুর নাবি ধসা কীভাবে প্রতিরোধ করব?",
        "chat_send": "পাঠান",
        "chat_clear": "চ্যাট মুছুন",
        "chat_examples": "এই রোগের চিকিৎসা কী?|কীভাবে প্রতিরোধ করব?|টমেটোর আগাম ধসা রোগের লক্ষণ কী?|আলুর নাবি ধসা কেন হয়?",
        "chat_engine_claude": "উত্তর দিচ্ছে: Claude এআই",
        "chat_engine_grok": "উত্তর দিচ্ছে: Grok এআই",
        "chat_engine_offline": "অফলাইন মোড: উত্তর আসছে রোগ-তথ্য ভান্ডার থেকে",
        "chat_empty": "আপনার প্রশ্নটি লিখুন।",
        "chat_api_failed": "এআই সার্ভারে সংযোগ হয়নি, তাই তথ্য ভান্ডার থেকে উত্তর দেওয়া হলো।",
        "chat_healthy": "শেষ ছবিতে {plant} গাছটি সুস্থ দেখা গেছে। কোনো নির্দিষ্ট রোগ নিয়ে জানতে চাইলে রোগের নাম লিখুন।",
        "chat_no_match": "আপনার প্রশ্নে কোন গাছ বা রোগের কথা বলছেন বুঝতে পারিনি। গাছ ও রোগের নাম লিখুন (যেমন: \"টমেটোর আগাম ধসা\"), অথবা আগে পাতার ছবি পরীক্ষা করুন।",
        "chat_using_diagnosis": "আপনার শেষ ছবির ফলাফল ধরে উত্তর দিচ্ছি:",
        "chat_uncertain_note": "(সতর্কতা: ওই ফলাফলের নিশ্চয়তা কম ছিল, তাই রোগটি ভিন্নও হতে পারে। আরও পরিষ্কার ছবি দিন বা বিশেষজ্ঞকে দেখান।)",
        "chat_plant_list": "{plant} গাছের যে রোগগুলোর তথ্য আছে:\n{diseases}\n\nকোনটি নিয়ে জানতে চান? রোগের নাম লিখুন।",
        "missing_info": "এই রোগের তথ্য এখনো যোগ করা হয়নি। data/disease_information.json ফাইলে তথ্য যোগ করুন (পুনঃপ্রশিক্ষণ লাগবে না)।",
    },
    "en": {
        "title": "🌱 AI Multi-Plant Disease Detection System",
        "description": "Upload or capture a plant leaf image to identify the plant and detect possible diseases using artificial intelligence.",
        "tab_upload": "Upload Image",
        "tab_camera": "Camera",
        "img_upload": "Leaf image",
        "img_camera": "Capture leaf",
        "btn_detect": "Detect Disease",
        "btn_clear": "Clear",
        "tips": "**Tips:** one leaf, filling most of the frame, in daylight, in focus. Show the affected side of the leaf.",
        "idle": "Waiting for a leaf image...",
        "lbl_plant": "Plant Name",
        "lbl_condition": "Disease / Condition",
        "lbl_confidence": "Confidence Score",
        "lbl_health": "Health Status",
        "lbl_topk": "Top predictions",
        "tab_symptoms": "Symptoms",
        "tab_causes": "Causes",
        "tab_treatment": "Treatment",
        "tab_prevention": "Prevention",
        "gradcam_title": "### Grad-CAM: where the AI looked",
        "cam_original": "Original leaf image",
        "cam_heatmap": "AI attention heatmap",
        "cam_overlay": "Heatmap overlay",
        "supported": "**Supported plants:**",
        "healthy": "Healthy",
        "diseased": "Diseased",
        "not_identified": "Not identified",
        "no_image": "Please upload or capture a leaf image first.",
        "model_missing": "Model not loaded:",
        "no_model_file": "No trained model at {path}. Run `python src/train.py` first.",
        "msg_uncertain": "Unable to confidently identify the plant or disease. Please upload a clear image of the affected leaf.",
        "msg_unknown": "This image does not appear to match the supported plant/disease classes.",
        "low_conf_note": "Best guess shown below is low confidence ({conf}).",
        "info_hidden": "Not shown because the prediction is uncertain.",
        "result_line": "{plant}: {condition} ({conf} confidence)",
        "q_small": "Image is too small ({w}x{h} px).",
        "q_dark": "Image is too dark.",
        "q_bright": "Image is overexposed (too bright).",
        "q_blurry": "Image is too blurry.",
        "cli_likely": "Most likely (low confidence):",
        "cli_plant": "Plant",
        "cli_condition": "Condition",
        "cli_status": "Status",
        "cli_confidence": "Confidence",
        "cli_symptoms": "Symptoms",
        "cli_causes": "Possible Causes",
        "cli_treatment": "Treatment",
        "cli_prevention": "Prevention",
        "cli_note": "Note",
        "cam_saved": "Grad-CAM saved to",
        "disclaimer": (
            "This is an AI-based preliminary identification, not a guaranteed agricultural "
            "diagnosis. Confirm with a local agricultural extension officer or plant "
            "pathologist before applying treatments."
        ),
        "tab_chat": "💬 Ask the Plant Doctor",
        "chat_intro": "### 💬 Ask the Plant Doctor\nAsk about diseases, symptoms, treatment or prevention. If you checked a photo, answers use that result.",
        "chat_placeholder": "e.g. How do I treat this? / How can I prevent potato late blight?",
        "chat_send": "Send",
        "chat_clear": "Clear chat",
        "chat_examples": "How do I treat this disease?|How can I prevent it?|What are the symptoms of tomato early blight?|Why does potato late blight happen?",
        "chat_engine_claude": "Answers by: Claude AI",
        "chat_engine_grok": "Answers by: Grok AI",
        "chat_engine_offline": "Offline mode: answers come from the disease database",
        "chat_empty": "Please type your question.",
        "chat_api_failed": "Could not reach the AI server, so this answer comes from the disease database.",
        "chat_healthy": "Your last photo showed a healthy {plant} plant. Name a disease if you want to know about one.",
        "chat_no_match": "I couldn't tell which plant or disease you mean. Name the plant and disease (e.g. \"tomato early blight\"), or check a leaf photo first.",
        "chat_using_diagnosis": "Answering about your last photo's result:",
        "chat_uncertain_note": "(Note: that result had low confidence, so the disease may be different. Try a clearer photo or ask an expert.)",
        "chat_plant_list": "Diseases I have information on for {plant}:\n{diseases}\n\nWhich one do you want to know about? Type its name.",
        "missing_info": "No information has been added for this class yet. Add an entry to data/disease_information.json (no retraining needed).",
    },
}

LANGUAGES = tuple(STRINGS)


def t(key: str, lang: str = "bn", **kwargs) -> str:
    table = STRINGS.get(lang, STRINGS["en"])
    text = table.get(key, STRINGS["en"][key])
    return text.format(**kwargs) if kwargs else text


def localize_digits(text: str, lang: str) -> str:
    return text.translate(_BN_DIGITS) if lang == "bn" else text


def fmt_pct(value: float, lang: str) -> str:
    """0.964 -> '৯৬.৪%' (bn) or '96.4%' (en)."""
    return localize_digits(f"{value * 100:.1f}%", lang)
