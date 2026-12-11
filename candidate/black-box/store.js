/**
 * PROJECT ATLAS — Engineering Black Box store (Level 2)
 * Persists to disk: reads handover.json (curated truth) and appends runtime
 * entries to notes.jsonl. Survives process restarts. Python twin: lookup.py.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.join(DIR, 'handover.json');
const NOTES = path.join(DIR, 'notes.jsonl');
const SECTIONS = ['verified_facts', 'outdated_or_false_claims', 'unresolved', 'workcell_changes', 'key_files', 'next_actions'];

export const BLACK_BOX_STATUS = { implemented: true, message: 'Black Box backed by handover.json + notes.jsonl.' };

const load = () => JSON.parse(fs.readFileSync(DATA, 'utf8'));
const loadNotes = () =>
  fs.existsSync(NOTES) ? fs.readFileSync(NOTES, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];

export async function saveEntry(entry) {
  const rec = { t: new Date().toISOString(), ...entry };
  fs.appendFileSync(NOTES, JSON.stringify(rec) + '\n');
  return { ok: true, implemented: true, entry: rec };
}

export async function listEntries() {
  const d = load();
  const entries = SECTIONS.flatMap((s) => (d[s] || []).map((e) => ({ section: s, ...e }))).concat(
    loadNotes().map((e) => ({ section: 'notes', ...e })));
  return { ok: true, implemented: true, entries };
}

/** query: { text?, id?, status?, section? } */
export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const text = query.text ? String(query.text).toLowerCase() : null;
  const out = entries.filter((e) =>
    (!query.id || e.id === query.id) && (!query.status || e.status === query.status) &&
    (!query.section || e.section === query.section) && (!text || JSON.stringify(e).toLowerCase().includes(text)));
  return { ok: true, implemented: true, entries: out };
}

export async function exportHandover() {
  const d = load();
  const lines = [
    `# ${d.meta.workcell} handover (${d.meta.written})`, `Controller: ${d.meta.controller}`, '',
    'VERIFIED:', ...d.verified_facts.map((e) => `- ${e.id} [${e.status}] ${e.fact}`), '',
    'FALSE/OUTDATED (do not repeat):', ...d.outdated_or_false_claims.map((e) => `- ${e.id} [${e.status}] ${e.claim} -> ${e.truth}`), '',
    'UNRESOLVED:', ...d.unresolved.map((e) => `- ${e.id} ${e.issue}`), '',
    'NEXT:', ...d.next_actions.map((e) => `${e.n}. ${e.action}`)];
  return { ok: true, implemented: true, summary: lines.join('\n') };
}
