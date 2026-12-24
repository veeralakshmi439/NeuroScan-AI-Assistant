from __future__ import annotations

from typing import Any

DISCLAIMER = ""

STANDARD_LIMITATIONS = [
    "Trained on 2D JPEG brain MRI images (4 classes: glioma, meningioma, notumor, pituitary) without segmentation masks.",
    "Cannot localize lesions, compute tumor volume, or generate clinical bounding boxes/heatmaps.",
    "Source dataset contains no patient identifiers; image-level splits cannot guarantee absence of patient-level leakage.",
    "Flagged slices reflect image-level classification probability against the configured threshold, not diagnostic certainty.",
    "Performance on external scanners, unseen MRI sequences, or pediatric/atypical cases is unvalidated.",
]


PLAIN_LANGUAGE_LABELS: dict[str, str] = {
    "notumor": (
        "Good news from the computer check: it did not spot any unusual lump or tumor-like pattern "
        "in this brain picture. Still, computers can miss small things, so always let your doctor confirm."
    ),
    "glioma": (
        "The computer saw a pattern that looks similar to 'glioma'. In simple words, a glioma is an "
        "extra growth in the helper cells that support the brain. This does NOT mean you definitely have "
        "one — it is only a heads-up for a doctor to look closely."
    ),
    "meningioma": (
        "The computer saw a pattern that looks similar to 'meningioma'. In simple words, a meningioma "
        "is an extra growth on the thin cover around the brain (many grow slowly). This does NOT mean "
        "you definitely have one — it is only a heads-up for a doctor to look closely."
    ),
    "pituitary": (
        "The computer saw a pattern near the pituitary gland — a tiny pea-sized gland at the base of "
        "the brain that controls body hormones. This does NOT mean you definitely have a problem — it "
        "is only a heads-up for a doctor to look closely."
    ),
}


def _plain_quadrant_from_attention(attention_summary: str | None) -> str | None:
    if not attention_summary or "peaked in the " not in attention_summary:
        return None
    part = attention_summary.split("peaked in the ", 1)[1].split(" image quadrant", 1)[0].strip()
    mapping = {
        "central": "the middle of the image",
        "upper-left": "the top-left area of the image",
        "upper-central": "the top-middle area of the image",
        "upper-right": "the top-right area of the image",
        "middle-left": "the left-middle area of the image",
        "middle-right": "the right-middle area of the image",
        "lower-left": "the bottom-left area of the image",
        "lower-central": "the bottom-middle area of the image",
        "lower-right": "the bottom-right area of the image",
    }
    return mapping.get(part, f"the {part} area of the image")


def build_patient_summary(
    slices_analyzed: int,
    flagged_indices: list[int],
    overall_prediction: str,
    overall_confidence: float,
    attention_summary: str | None = None,
) -> str:
    """Clear, calm, plain-language explanation grounded only in actual model outputs."""
    conf_pct = overall_confidence * 100
    if conf_pct >= 85:
        sure_note = "very sure"
    elif conf_pct >= 65:
        sure_note = "fairly sure"
    else:
        sure_note = "not very sure — the picture is unclear"

    flagged_count = len(flagged_indices)
    if flagged_count > 0:
        what_found = PLAIN_LANGUAGE_LABELS.get(
            overall_prediction,
            f"The computer marked {flagged_count} out of {slices_analyzed} picture(s) for a doctor to double-check.",
        )
        slice_line = f"Pictures marked for a doctor to check: {flagged_count} out of {slices_analyzed}."
    else:
        what_found = PLAIN_LANGUAGE_LABELS["notumor"]
        slice_line = f"Pictures marked for a doctor to check: 0 out of {slices_analyzed}."

    plain_area = _plain_quadrant_from_attention(attention_summary)
    focus_lines = (
        [
            f"Where the computer looked the most: {plain_area} (colored yellow/red on the picture). Like a highlighter pen, this only shows where it looked — it does NOT prove there is a problem there."
        ]
        if plain_area
        else []
    )

    return "\n".join(
        [
            f"What the computer saw:\n{what_found}",
            "",
            slice_line,
            f"How sure is the computer? {conf_pct:.1f}% ({sure_note}). Think of this like a matching score from pictures it studied before — it does NOT mean you have a {conf_pct:.1f}% chance of being sick.",
            *([""] + focus_lines if focus_lines else []),
            "",
            "What to do next:",
            "1. Show this scan and summary to your doctor.",
            "2. Your doctor will check the real scan along with how you feel.",
            "3. Do not start or stop any medicine just because of this computer report.",
        ]
    )


def build_doctor_summary(
    scan_id: str,
    slices_analyzed: int,
    flagged_indices: list[int],
    overall_prediction: str,
    overall_confidence: float,
    overall_probabilities: dict[str, float],
    model_architecture: str,
    abnormal_threshold: float,
    attention_summary: str | None = None,
    model_version: str | None = None,
) -> str:
    """Concise structured clinical/technical review grounded solely in model outputs."""
    flagged_count = len(flagged_indices)
    flagged_str = ", ".join(str(i) for i in flagged_indices) if flagged_indices else "None"
    normal_prob = overall_probabilities.get("notumor")
    non_normal_line = (
        f"Derived non-normal probability (1 - P(notumor)): {(1.0 - normal_prob) * 100:.1f}%"
        if normal_prob is not None
        else "Derived non-normal probability: N/A"
    )
    prob_lines = "\n".join(
        f"  - {cls}: {prob * 100:.1f}%"
        for cls, prob in sorted(overall_probabilities.items(), key=lambda kv: kv[1], reverse=True)
    )
    vis_line = (
        attention_summary
        if attention_summary
        else "Grad-CAM localization unavailable for this analysis."
    )
    status_label = "Flagged for specialist review" if flagged_count > 0 else "No screening flag triggered"

    return "\n".join(
        [
            f"Study / Scan ID: {scan_id}",
            f"Model / Version: {model_version or model_architecture}",
            f"Status: {status_label} (threshold: {abnormal_threshold * 100:.0f}% non-normal probability)",
            f"Slices analyzed: {slices_analyzed} | Flagged indices: {flagged_str} ({flagged_count})",
            f"Primary classification: {overall_prediction} (confidence: {overall_confidence * 100:.1f}%)",
            non_normal_line,
            "",
            "Class Probability Distribution:",
            prob_lines,
            "",
            "Explainability / Attention Note (Grad-CAM):",
            vis_line,
            "Note: Grad-CAM highlights CNN attention (layer4[-1]) and does not provide lesion segmentation or diagnostic confirmation.",
        ]
    )


def build_review_summary(
    scan_id: str,
    slices_analyzed: int,
    flagged_indices: list[int],
    overall_prediction: str,
    overall_confidence: float,
    overall_probabilities: dict[str, float],
    model_architecture: str,
    abnormal_threshold: float,
) -> str:
    """Deterministic, evidence-grounded AI-assisted review summary template."""
    flagged_count = len(flagged_indices)
    flagged_str = ", ".join(str(i) for i in flagged_indices) if flagged_indices else "None"
    prob_lines = ", ".join(
        f"{cls}: {prob * 100:.1f}%"
        for cls, prob in sorted(overall_probabilities.items(), key=lambda kv: kv[1], reverse=True)
    )

    if flagged_count > 0:
        observation = (
            f"{flagged_count} of {slices_analyzed} analyzed slice(s) met the classification screening "
            f"flag threshold ({abnormal_threshold * 100:.0f}% non-normal probability). "
            f"Highest-probability class across analyzed slice(s): {overall_prediction} "
            f"({overall_confidence * 100:.1f}%)."
        )
    else:
        observation = (
            f"None of the {slices_analyzed} analyzed slice(s) met the classification screening "
            f"flag threshold ({abnormal_threshold * 100:.0f}% non-normal probability). "
            f"Highest-probability class: {overall_prediction} ({overall_confidence * 100:.1f}%). "
            "Absence of a model flag does not exclude pathology."
        )

    patient_text = build_patient_summary(
        slices_analyzed=slices_analyzed,
        flagged_indices=flagged_indices,
        overall_prediction=overall_prediction,
        overall_confidence=overall_confidence,
    )

    return "\n".join(
        [
            "BRAIN MRI – AI-ASSISTED REVIEW",
            "",
            "PATIENT-FRIENDLY SUMMARY",
            patient_text,
            "",
            "TECHNICAL DETAILS (FOR REVIEWER)",
            f"Scan ID: {scan_id}",
            f"Model architecture: {model_architecture}",
            f"Slices analyzed: {slices_analyzed}",
            f"Flagged slices: {flagged_count} (indices: {flagged_str})",
            f"Model output: {overall_prediction}",
            f"Confidence: {overall_confidence * 100:.1f}%",
            f"Class probabilities: {prob_lines}",
            "",
            "Review observations:",
            observation,
        ]
    )


def aggregate_slice_predictions(slice_preds: list[dict[str, Any]]) -> tuple[str, float, dict[str, float], list[int]]:
    """Aggregate per-slice classification outputs conservatively without fabricating findings."""
    if not slice_preds:
        raise ValueError("Cannot aggregate empty slice predictions.")

    classes = list(slice_preds[0]["probabilities"].keys())
    mean_probs = {
        cls: round(sum(sp["probabilities"][cls] for sp in slice_preds) / len(slice_preds), 6)
        for cls in classes
    }

    flagged_indices = [sp["slice_index"] for sp in slice_preds if sp["flagged"]]
    if flagged_indices:
        # Select highest-confidence flagged slice as the primary screening signal
        top_flagged = max(
            (sp for sp in slice_preds if sp["flagged"]),
            key=lambda sp: sp["abnormal_probability"] or sp["confidence"],
        )
        overall_pred = top_flagged["predicted_class"]
        overall_conf = top_flagged["confidence"]
    else:
        overall_pred = max(mean_probs, key=mean_probs.get)
        overall_conf = mean_probs[overall_pred]

    return overall_pred, round(float(overall_conf), 6), mean_probs, flagged_indices
