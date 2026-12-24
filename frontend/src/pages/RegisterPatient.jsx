import React, { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, Save, UserPlus } from 'lucide-react';
import { api } from '../services/api';

function calculateAge(dobStr) {
  if (!dobStr) return '';
  const dob = new Date(`${dobStr}T00:00:00`);
  if (Number.isNaN(dob.getTime())) return '';
  const today = new Date();
  let age = today.getFullYear() - dob.getFullYear();
  const m = today.getMonth() - dob.getMonth();
  if (m < 0 || (m === 0 && today.getDate() < dob.getDate())) age -= 1;
  return age >= 0 ? String(age) : '';
}

export function RegisterPatientPage({ editingPatient, onSaved, onCancel }) {
  const { t } = useTranslation(['doctor', 'common']);
  const isEdit = Boolean(editingPatient);
  const [form, setForm] = useState({
    full_name: '',
    date_of_birth: '',
    gender: '',
    contact_number: '',
    email: '',
    address: '',
    clinical_history: '',
    symptoms: '',
    referring_doctor: '',
    previous_mri_details: '',
    visit_date: new Date().toISOString().split('T')[0],
  });
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (editingPatient) {
      setForm({
        full_name: editingPatient.full_name || '',
        date_of_birth: editingPatient.date_of_birth || '',
        gender: editingPatient.gender || '',
        contact_number: editingPatient.contact_number || '',
        email: editingPatient.email || '',
        address: editingPatient.address || '',
        clinical_history: editingPatient.clinical_history || '',
        symptoms: editingPatient.symptoms || '',
        referring_doctor: editingPatient.referring_doctor || '',
        previous_mri_details: editingPatient.previous_mri_details || '',
        visit_date: editingPatient.visit_date || '',
      });
    }
  }, [editingPatient]);

  const age = useMemo(() => calculateAge(form.date_of_birth), [form.date_of_birth]);

  const setField = (key, val) => setForm((prev) => ({ ...prev, [key]: val }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    if (form.full_name.trim().length < 2) {
      setError('Patient full name is required.');
      return;
    }
    if (!form.date_of_birth) {
      setError('Date of birth is required.');
      return;
    }
    if (Number(age) < 0 || age === '') {
      setError('Please enter a valid date of birth (not in the future).');
      return;
    }

    setSaving(true);
    try {
      const payload = {
        ...form,
        full_name: form.full_name.trim(),
        email: form.email.trim() || null,
        contact_number: form.contact_number.trim() || null,
        gender: form.gender || null,
        address: form.address.trim() || null,
        clinical_history: form.clinical_history.trim() || null,
        symptoms: form.symptoms.trim() || null,
        referring_doctor: form.referring_doctor.trim() || null,
        previous_mri_details: form.previous_mri_details.trim() || null,
        visit_date: form.visit_date || null,
      };
      const saved = isEdit
        ? await api.updatePatient(editingPatient.patient_id, payload)
        : await api.registerPatient(payload);
      onSaved(saved);
    } catch (err) {
      setError(err.message || 'Could not save patient record.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="card">
      <div className="card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <UserPlus size={20} color="var(--primary)" />
          <div>
            <h2 className="card-title">
              {isEdit
                ? t('doctor:editTitle', { id: editingPatient.patient_id })
                : t('doctor:registerTitle')}
            </h2>
            <p className="card-subtitle">
              {isEdit ? t('doctor:editSubtitle') : t('doctor:registerSubtitle')}
            </p>
          </div>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="stack" style={{ gap: 16 }} noValidate>
        <div className="grid-3">
          <div className="field">
            <label htmlFor="pat-name">{t('doctor:fullName')}</label>
            <input
              id="pat-name"
              type="text"
              placeholder="e.g. Arjun Verma"
              value={form.full_name}
              onChange={(e) => setField('full_name', e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="pat-dob">{t('doctor:dob')}</label>
            <input
              id="pat-dob"
              type="date"
              max={new Date().toISOString().split('T')[0]}
              value={form.date_of_birth}
              onChange={(e) => setField('date_of_birth', e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="pat-age">{t('doctor:ageAuto')}</label>
            <input
              id="pat-age"
              type="text"
              value={age ? t('doctor:years', { age }) : ''}
              readOnly
              placeholder="DOB"
              style={{ background: 'var(--surface-alt)' }}
            />
          </div>
        </div>

        <div className="grid-3">
          <div className="field">
            <label htmlFor="pat-gender">{t('doctor:gender')}</label>
            <select
              id="pat-gender"
              value={form.gender}
              onChange={(e) => setField('gender', e.target.value)}
              style={{ padding: '9px 11px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
            >
              <option value="">{t('common:status.notSpecified')}</option>
              <option value="Female">{t('doctor:female')}</option>
              <option value="Male">{t('doctor:male')}</option>
              <option value="Other">{t('doctor:other')}</option>
              <option value="Prefer not to say">{t('doctor:preferNotToSay')}</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pat-phone">{t('doctor:contactNumber')}</label>
            <input
              id="pat-phone"
              type="tel"
              placeholder="+1 555 0100"
              value={form.contact_number}
              onChange={(e) => setField('contact_number', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="pat-email">{t('doctor:email')}</label>
            <input
              id="pat-email"
              type="email"
              placeholder="patient@example.com"
              value={form.email}
              onChange={(e) => setField('email', e.target.value)}
            />
          </div>
        </div>

        <div className="grid-3">
          <div className="field">
            <label htmlFor="pat-address">{t('doctor:address')}</label>
            <input
              id="pat-address"
              type="text"
              placeholder="City / street address"
              value={form.address}
              onChange={(e) => setField('address', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="pat-ref">{t('doctor:referringDoctor')}</label>
            <input
              id="pat-ref"
              type="text"
              placeholder="e.g. Dr. K. Nair"
              value={form.referring_doctor}
              onChange={(e) => setField('referring_doctor', e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="pat-visit-date">{t('doctor:checkupDate')}</label>
            <input
              id="pat-visit-date"
              type="date"
              value={form.visit_date}
              onChange={(e) => setField('visit_date', e.target.value)}
            />
          </div>
        </div>

        <div className="grid-2">
          <div className="field">
            <label htmlFor="pat-history">{t('doctor:clinicalHistory')}</label>
            <textarea
              id="pat-history"
              rows={3}
              placeholder="Relevant medical background..."
              value={form.clinical_history}
              onChange={(e) => setField('clinical_history', e.target.value)}
              style={{ padding: '9px 11px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
            />
          </div>
          <div className="field">
            <label htmlFor="pat-symptoms">{t('doctor:symptoms')}</label>
            <textarea
              id="pat-symptoms"
              rows={3}
              placeholder="Headache, dizziness, vision changes..."
              value={form.symptoms}
              onChange={(e) => setField('symptoms', e.target.value)}
              style={{ padding: '9px 11px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="pat-prev-mri">{t('doctor:previousMri')}</label>
          <textarea
            id="pat-prev-mri"
            rows={2}
            placeholder="Date or summary of any prior MRI scan..."
            value={form.previous_mri_details}
            onChange={(e) => setField('previous_mri_details', e.target.value)}
            style={{ padding: '9px 11px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
          />
        </div>

        {error && (
          <div className="banner banner-danger">
            <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{error}</div>
          </div>
        )}

        <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end' }}>
          <button type="button" className="btn btn-secondary" onClick={onCancel} disabled={saving}>
            {t('common:actions.cancel')}
          </button>
          <button type="submit" className="btn btn-primary" disabled={saving}>
            <Save size={15} />
            {saving ? t('common:actions.saving') : t('doctor:savePatient')}
          </button>
        </div>
      </form>
    </div>
  );
}
