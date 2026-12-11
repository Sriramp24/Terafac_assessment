/**
 * PROJECT ATLAS — Engineering Black Box store (Level 2)
 * Works in Node (validator/CLI) AND in the browser dashboard.
 *  - Node: reads handover.json, appends runtime notes to notes.jsonl (persists on disk).
 *  - Browser: no Node modules are imported; reads data through the dashboard API (/api/black-box).
 * Node modules are loaded lazily so importing this file in a browser never throws.
 */
const SECTIONS = ['verified_facts', 'outdated_or_false_claims', 'unresolved', 'workcell_changes', 'key_files', 'next_actions'];
const IN_NODE = typeof process !== 'undefined' && !!(process.versions && process.versions.node) && typeof window === 'undefined';

export const BLACK_BOX_STATUS = { implemented: true, message: 'Black Box backed by handover.json + notes.jsonl.' };

let _paths = null;
async function nodePaths() {
  if (_paths) return _paths;
  const names = ['node:fs', 'node:path', 'node:url'];
  const [fs, path, url] = await Promise.all(names.map((n) => import(/* @vite-ignore */ n)));
  const dir = path.dirname(url.fileURLToPath(import.meta.url));
  _paths = { fs, data: path.join(dir, 'handover.json'), notes: path.join(dir, 'notes.jsonl') };
  return _paths;
}

async function loadData() {
  if (IN_NODE) {
    const p = await nodePaths();
    return JSON.parse(p.fs.readFileSync(p.data, 'utf8'));
  }
  try {
    const r = await fetch('/api/black-box');
    const j = await r.json();
    const d = j && (j.data || j.blackBox || j);
    return d && typeof d === 'object' ? d : {};
  } catch (_e) {
    return {};
  }
}

async function loadNotes() {
  if (!IN_NODE) return [];
  const p = await nodePaths();
  if (!p.fs.existsSync(p.notes)) return [];
  return p.fs.readFileSync(p.notes, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
}

export async function saveEntry(entry) {
  const rec = { t: new Date().toISOString(), ...entry };
  if (IN_NODE) {
    const p = await nodePaths();
    p.fs.appendFileSync(p.notes, JSON.stringify(rec) + '\n');
    return { ok: true, implemented: true, entry: rec };
  }
  return { ok: false, implemented: true, message: 'Saving notes is only supported from Node (use lookup.py note).' };
}

export async function listEntries() {
  const d = await loadData();
  const entries = SECTIONS.flatMap((s) => (Array.isArray(d[s]) ? d[s] : []).map((e) => ({ section: s, ...e })))
    .concat((await loadNotes()).map((e) => ({ section: 'notes', ...e })));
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
  const d = await loadData();
  const g = (k) => (Array.isArray(d[k]) ? d[k] : []);
  const lines = [
    `# ${d.meta ? d.meta.workcell : 'ATLAS-6R'} handover (${d.meta ? d.meta.written : ''})`, d.meta ? `Controller: ${d.meta.controller}` : '', '',
    'VERIFIED:', ...g('verified_facts').map((e) => `- ${e.id} [${e.status}] ${e.fact}`), '',
    'FALSE/OUTDATED (do not repeat):', ...g('outdated_or_false_claims').map((e) => `- ${e.id} [${e.status}] ${e.claim} -> ${e.truth}`), '',
    'UNRESOLVED:', ...g('unresolved').map((e) => `- ${e.id} ${e.issue}`), '',
    'NEXT:', ...g('next_actions').map((e) => `${e.n}. ${e.action}`)];
  return { ok: true, implemented: true, summary: lines.join('\n') };
}
