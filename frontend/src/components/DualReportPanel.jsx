import React from 'react';
import { Check, Copy, Stethoscope, UserRound } from 'lucide-react';

export function buildFallbackReports(result, activeSlice) {
  const pred = activeSlice?.predicted_class || result.prediction || result.overall_prediction;
  const conf = activeSlice?.confidence ?? result.confidence ?? result.overall_confidence;
  const confPct = (conf * 100).toFixed(1);
  const probs = activeSlice?.probabilities || result.overall_probabilities || {};
  const scanId = result.scan_id || result.id;
  const flaggedCount = result.flagged_slices_count ?? 0;
  const totalSlices = result.slices_analyzed ?? 1;
  const flaggedIndices = result.flagged_slices?.length
    ? result.flagged_slices
    : result.flagged_slice_indices || [];
  const attention = activeSlice?.attention_summary || result.model_explanation || null;

  const doctorText =
    result.doctor_summary && !activeSlice
      ? result.doctor_summary
      : [
          `Study / Scan ID: ${scanId}${activeSlice ? ` (Slice #${activeSlice.slice_index})` : ''}`,
          `Model / Version: ${result.model_version || result.model_architecture}`,
          `Status: ${flaggedCount > 0 ? 'Flagged for specialist review' : 'No screening flag triggered'} (threshold: ${Math.round((result.abnormal_threshold ?? 0.5) * 100)}% non-normal prob.)`,
          `Slices analyzed: ${totalSlices} | Flagged indices: ${flaggedIndices.length ? flaggedIndices.join(', ') : 'None'} (${flaggedCount})`,
          `Primary classification: ${pred} (confidence: ${confPct}%)`,
          ...(typeof probs.notumor === 'number'
            ? [`Derived non-normal probability (1 - P(notumor)): ${((1 - probs.notumor) * 100).toFixed(1)}%`]
            : []),
          '',
          'Class Probability Distribution:',
          ...Object.entries(probs)
            .sort((a, b) => b[1] - a[1])
            .map(([cls, p]) => `  - ${cls}: ${(p * 100).toFixed(1)}%`),
          '',
          'Explainability / Attention Note (Grad-CAM):',
          attention || 'Grad-CAM localization unavailable for this analysis.',
          'Note: Grad-CAM reflects CNN model attention, not lesion segmentation or diagnostic confirmation.',
        ].join('\n');

  const labelExplain = {
    notumor:
      'Good news from the computer check: it did not spot any unusual lump or tumor-like pattern in this brain picture. Still, computers can miss small things, so always let your doctor confirm.',
    glioma:
      "The computer saw a pattern that looks similar to 'glioma'. In simple words, a glioma is an extra growth in the helper cells that support the brain. This does NOT mean you definitely have one — it is only a heads-up for a doctor to look closely.",
    meningioma:
      "The computer saw a pattern that looks similar to 'meningioma'. In simple words, a meningioma is an extra growth on the thin cover around the brain (many grow slowly). This does NOT mean you definitely have one — it is only a heads-up for a doctor to look closely.",
    pituitary:
      "The computer saw a pattern near the pituitary gland — a tiny pea-sized gland at the base of the brain that controls body hormones. This does NOT mean you definitely have a problem — it is only a heads-up for a doctor to look closely.",
  };

  const sureWord = conf >= 0.85 ? 'very sure' : conf >= 0.65 ? 'fairly sure' : 'not very sure — the picture is unclear';
  const focusMatch = attention && attention.includes('peaked in the ')
    ? attention.split('peaked in the ')[1].split(' image quadrant')[0].trim()
    : null;
  const plainFocus = focusMatch
    ? `Where the computer looked the most: the ${focusMatch.replace('-', ' ')} part of the picture (colored yellow/red). Like a highlighter pen, this only shows where it looked — it does NOT prove there is a problem there.`
    : null;

  const patientText =
    result.patient_summary && !activeSlice
      ? result.patient_summary
      : [
          `What the computer saw:\n${flaggedCount > 0 ? labelExplain[pred] || `The computer marked ${flaggedCount} out of ${totalSlices} picture(s) for a doctor to double-check.` : labelExplain.notumor}`,
          '',
          `Pictures marked for a doctor to check: ${flaggedCount} out of ${totalSlices}.`,
          `How sure is the computer? ${confPct}% (${sureWord}). Think of this like a matching score from pictures it studied before — it does NOT mean you have a ${confPct}% chance of being sick.`,
          ...(plainFocus ? ['', plainFocus] : []),
          '',
          'What to do next:',
          '1. Show this scan and summary to your doctor.',
          '2. Your doctor will check the real scan along with how you feel.',
          '3. Do not start or stop any medicine just because of this computer report.',
        ].join('\n');

  return { doctorText, patientText };
}

export function DualReportPanel({
  mode,
  onChangeMode,
  doctorText,
  patientText,
  copied,
  onCopy,
  title = 'AI Findings & Report',
  subtitle,
}) {
  const isDoctor = mode === 'doctor';
  const activeText = isDoctor ? doctorText : patientText;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="report-toggle-header">
        <div>
          <h2 className="card-title" style={{ marginBottom: 2 }}>{title}</h2>
          {subtitle && <p className="card-subtitle" style={{ margin: 0 }}>{subtitle}</p>}
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => onCopy(activeText)}>
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? 'Copied' : `Copy ${isDoctor ? 'Doctor' : 'Patient'} Report`}
        </button>
      </div>

      <div className="role-toggle" role="tablist" aria-label="Report audience view">
        <button
          type="button"
          role="tab"
          aria-selected={isDoctor}
          className={`role-option ${isDoctor ? 'active' : ''}`}
          onClick={() => onChangeMode('doctor')}
        >
          <Stethoscope size={16} />
          Doctor View
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={!isDoctor}
          className={`role-option ${!isDoctor ? 'active' : ''}`}
          onClick={() => onChangeMode('patient')}
        >
          <UserRound size={16} />
          Patient View
        </button>
      </div>

      <div className={isDoctor ? 'report-pre' : 'patient-report-box'}>
        {activeText}
      </div>
    </div>
  );
}
