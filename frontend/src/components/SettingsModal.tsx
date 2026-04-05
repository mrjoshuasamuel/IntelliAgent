import { useEffect, useState } from 'react';
import { FiX, FiCheck, FiLoader } from 'react-icons/fi';
import { getSettings, updateSettings, type Settings } from '../api';

interface SettingsModalProps {
  readonly open: boolean;
  readonly onClose: () => void;
}

const PROVIDERS = [
  { id: 'gemini', label: 'Google Gemini', description: 'Cloud API — fast, good for code' },
  { id: 'claude', label: 'Anthropic Claude', description: 'Cloud API — deep reasoning' },
  { id: 'ollama', label: 'Ollama (Local)', description: 'Local models — no API key needed' },
] as const;

const GEMINI_MODELS = ['gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-2.0-flash'];
const CLAUDE_MODELS = ['claude-sonnet-4-20250514', 'claude-haiku-4-5-20251001', 'claude-opus-4-20250514'];
const OLLAMA_MODELS = ['minimax-m2:cloud', 'llama3.2', 'llama3.1', 'codellama', 'mistral:7b', 'deepseek-coder-v2'];

export function SettingsModal({ open, onClose }: SettingsModalProps) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setLoading(true);
      setError(null);
      setSaved(false);
      getSettings()
        .then(setSettings)
        .catch(() => setError('Failed to load settings. Is the backend running?'))
        .finally(() => setLoading(false));
    }
  }, [open]);

  if (!open) return null;

  function handleFieldChange(field: keyof Settings, value: string) {
    setSettings((prev) => (prev ? { ...prev, [field]: value } : prev));
    setSaved(false);
  }

  async function handleSave() {
    if (!settings) return;
    setSaving(true);
    setError(null);
    try {
      const updated = await updateSettings(settings);
      setSettings(updated);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch {
      setError('Failed to save settings');
    } finally {
      setSaving(false);
    }
  }

  const provider = settings?.llm_provider ?? 'gemini';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">
      {/* Backdrop */}
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} />

      {/* Modal */}
      <div className="relative w-[520px] max-h-[80vh] bg-surface-raised border border-border-subtle rounded-xl shadow-2xl overflow-hidden flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-border-subtle">
          <h2 className="text-base font-semibold text-text-primary">Settings</h2>
          <button
            onClick={onClose}
            className="p-1 rounded-md text-text-muted hover:text-text-secondary hover:bg-surface-overlay transition-colors cursor-pointer"
          >
            <FiX className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-6">
          {loading && (
            <div className="flex items-center justify-center py-8 text-text-muted gap-2">
              <FiLoader className="w-5 h-5 animate-spin" />
              Loading settings...
            </div>
          )}

          {error && (
            <div className="text-sm text-danger bg-danger/10 rounded-md px-3 py-2">{error}</div>
          )}

          {settings && !loading && (
            <>
              {/* Provider Selection */}
              <div className="space-y-2">
                <label className="text-sm font-medium text-text-primary">LLM Provider</label>
                <div className="grid grid-cols-3 gap-2">
                  {PROVIDERS.map((p) => (
                    <button
                      key={p.id}
                      onClick={() => handleFieldChange('llm_provider', p.id)}
                      className={`flex flex-col items-start p-3 rounded-lg border text-left transition-colors cursor-pointer ${
                        provider === p.id
                          ? 'border-accent bg-accent/10'
                          : 'border-border-subtle hover:border-text-muted bg-surface-overlay/50'
                      }`}
                    >
                      <span className={`text-sm font-medium ${provider === p.id ? 'text-accent' : 'text-text-primary'}`}>
                        {p.label}
                      </span>
                      <span className="text-xs text-text-muted mt-0.5">{p.description}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Provider-specific settings */}
              {provider === 'gemini' && (
                <div className="space-y-3">
                  <FieldInput
                    label="Gemini API Key"
                    value={settings.gemini_api_key}
                    onChange={(v) => handleFieldChange('gemini_api_key', v)}
                    type="password"
                    placeholder="AIza..."
                  />
                  <FieldSelect
                    label="Model"
                    value={settings.gemini_model}
                    options={GEMINI_MODELS}
                    onChange={(v) => handleFieldChange('gemini_model', v)}
                  />
                </div>
              )}

              {provider === 'claude' && (
                <div className="space-y-3">
                  <FieldInput
                    label="Claude API Key"
                    value={settings.claude_api_key}
                    onChange={(v) => handleFieldChange('claude_api_key', v)}
                    type="password"
                    placeholder="sk-ant-..."
                  />
                  <FieldSelect
                    label="Model"
                    value={settings.claude_model}
                    options={CLAUDE_MODELS}
                    onChange={(v) => handleFieldChange('claude_model', v)}
                  />
                </div>
              )}

              {provider === 'ollama' && (
                <div className="space-y-3">
                  <FieldInput
                    label="Ollama URL"
                    value={settings.ollama_url}
                    onChange={(v) => handleFieldChange('ollama_url', v)}
                    placeholder="http://localhost:11434"
                  />
                  <FieldSelect
                    label="Model"
                    value={settings.ollama_model}
                    options={OLLAMA_MODELS}
                    onChange={(v) => handleFieldChange('ollama_model', v)}
                  />
                </div>
              )}
            </>
          )}
        </div>

        {/* Footer */}
        {settings && !loading && (
          <div className="flex items-center justify-end gap-3 px-5 py-3 border-t border-border-subtle">
            {saved && (
              <span className="flex items-center gap-1 text-xs text-success">
                <FiCheck className="w-3.5 h-3.5" />
                Saved
              </span>
            )}
            <button
              onClick={onClose}
              className="px-4 py-2 rounded-md text-sm text-text-secondary hover:text-text-primary hover:bg-surface-overlay transition-colors cursor-pointer"
            >
              Cancel
            </button>
            <button
              onClick={handleSave}
              disabled={saving}
              className="px-4 py-2 rounded-md text-sm font-medium bg-accent/15 text-accent hover:bg-accent/25 transition-colors cursor-pointer disabled:opacity-50"
            >
              {saving ? <FiLoader className="w-4 h-4 animate-spin" /> : 'Save'}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function FieldInput({
  label,
  value,
  onChange,
  type = 'text',
  placeholder,
}: {
  readonly label: string;
  readonly value: string;
  readonly onChange: (v: string) => void;
  readonly type?: string;
  readonly placeholder?: string;
}) {
  return (
    <div className="space-y-1">
      <label className="text-xs font-medium text-text-secondary">{label}</label>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="w-full px-3 py-2 rounded-md bg-surface-overlay border border-border-subtle text-text-primary text-sm outline-none focus:border-accent placeholder:text-text-muted"
      />
    </div>
  );
}

function FieldSelect({
  label,
  value,
  options,
  onChange,
}: {
  readonly label: string;
  readonly value: string;
  readonly options: readonly string[];
  readonly onChange: (v: string) => void;
}) {
  return (
    <div className="space-y-1">
      <label className="text-xs font-medium text-text-secondary">{label}</label>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full px-3 py-2 rounded-md bg-surface-overlay border border-border-subtle text-text-primary text-sm outline-none focus:border-accent cursor-pointer"
      >
        {options.map((opt) => (
          <option key={opt} value={opt}>
            {opt}
          </option>
        ))}
      </select>
    </div>
  );
}
