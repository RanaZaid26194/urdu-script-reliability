import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data = json.load(open(ROOT / "data" / "human_sample.json", encoding="utf-8"))
payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Roman Urdu annotation</title>
<style>
  :root { --bg:#0f1115; --card:#171a21; --ink:#e8eaf0; --muted:#9aa3b2; --line:#2a2f3a; --accent:#5b9dff; --ok:#3ecf8e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { position:sticky; top:0; background:rgba(15,17,21,.96); border-bottom:1px solid var(--line); padding:10px 14px; display:flex; gap:12px; align-items:center; z-index:5; }
  header .bar { flex:1; height:6px; background:var(--line); border-radius:99px; overflow:hidden; }
  header .bar > div { height:100%; width:0; background:var(--accent); transition:width .2s; }
  #count { font-variant-numeric:tabular-nums; color:var(--muted); font-size:14px; white-space:nowrap; }
  button { background:#222838; color:var(--ink); border:1px solid var(--line); border-radius:10px; padding:10px 14px; font:inherit; cursor:pointer; }
  button:active { transform:scale(.98); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#08111f; font-weight:600; }
  main { max-width:820px; margin:0 auto; padding:16px 14px 96px; }
  .badge { display:inline-block; font-size:12px; color:var(--muted); border:1px solid var(--line); border-radius:99px; padding:2px 9px; margin-bottom:10px; }
  .block { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px; margin-bottom:12px; }
  .block h4 { margin:0 0 8px; font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:600; }
  .en p, .ur p { margin:0 0 8px; }
  .ur { direction:rtl; text-align:right; font-family:"Noto Nastaliq Urdu","Jameel Noori Nastaleeq","Urdu Typesetting",serif; font-size:20px; line-height:2.2; }
  textarea { width:100%; background:#10141c; color:var(--ink); border:1px solid var(--line); border-radius:10px; padding:10px; font:inherit; resize:vertical; margin-top:6px; }
  textarea:focus { outline:2px solid rgba(91,157,255,.35); border-color:var(--accent); }
  footer { position:fixed; bottom:0; left:0; right:0; background:rgba(15,17,21,.97); border-top:1px solid var(--line); padding:10px 14px; display:flex; gap:10px; align-items:center; justify-content:space-between; }
  #saved { color:var(--muted); font-size:13px; }
  .hint { color:var(--muted); font-size:13px; margin:0 0 12px; }
</style>
</head>
<body>
<header>
  <div id="count">0 / 0</div>
  <div class="bar"><div id="fill"></div></div>
  <button id="import" title="Load an exported human_roman.json back in">Import</button>
  <input type="file" id="importfile" accept="application/json" hidden>
  <button id="export" title="Download JSON">Export</button>
</header>
<main>
  <p class="hint">Type natural Roman Urdu, the way you would in a WhatsApp message. Keep numbers and English technical terms as they are.</p>
  <div id="card"></div>
</main>
<footer>
  <button id="prev">← Prev</button>
  <span id="saved"></span>
  <button id="next" class="primary">Next →</button>
</footer>
<script>
const DATA = __DATA__;
const KEY = 'urdu_roman_v1';
const KEY_IDX = 'urdu_roman_v1_idx';
let store = JSON.parse(localStorage.getItem(KEY) || '{}');
let idx = Math.min(+(localStorage.getItem(KEY_IDX) || 0), DATA.length - 1);
const card = document.getElementById('card');
const savedEl = document.getElementById('saved');
let timer = null;

function fields(it) { return Object.keys(it.ur); }
function complete(it) {
  const s = store[it.id] || {};
  return fields(it).every(f => (s[f] || '').trim().length > 0);
}
function progress() {
  const n = DATA.filter(complete).length;
  document.getElementById('count').textContent = `${idx + 1} / ${DATA.length}`;
  document.getElementById('fill').style.width = `${(n / DATA.length) * 100}%`;
  return n;
}
function persist() {
  localStorage.setItem(KEY, JSON.stringify(store));
  localStorage.setItem(KEY_IDX, String(idx));
  savedEl.textContent = 'saved';
  clearTimeout(timer);
  timer = setTimeout(() => { savedEl.textContent = ''; }, 900);
  progress();
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function render() {
  const it = DATA[idx];
  const saved = store[it.id] || {};
  card.textContent = '';
  card.appendChild(el('span', 'badge', `${it.task.toUpperCase()} · ${it.id}`));

  const en = el('div', 'block en');
  en.appendChild(el('h4', null, 'English'));
  for (const f of fields(it)) { const p = el('p'); p.textContent = it.en[f]; en.appendChild(p); }
  card.appendChild(en);

  const ur = el('div', 'block ur');
  ur.appendChild(el('h4', null, 'Urdu script'));
  for (const f of fields(it)) { const p = el('p'); p.textContent = it.ur[f]; ur.appendChild(p); }
  card.appendChild(ur);

  const out = el('div', 'block');
  out.appendChild(el('h4', null, 'Roman Urdu (your input)'));
  for (const f of fields(it)) {
    const lab = el('h4', null, f[0].toUpperCase() + f.slice(1));
    out.appendChild(lab);
    const ta = el('textarea');
    ta.rows = it.task === 'nli' ? 3 : 4;
    ta.dataset.field = f;
    ta.value = saved[f] || '';
    ta.addEventListener('input', () => {
      store[it.id] = store[it.id] || {};
      store[it.id][f] = ta.value;
      persist();
    });
    out.appendChild(ta);
  }
  card.appendChild(out);
  progress();
}
function go(step) { idx = Math.max(0, Math.min(DATA.length - 1, idx + step)); localStorage.setItem(KEY_IDX, String(idx)); render(); window.scrollTo(0, 0); }
document.getElementById('next').onclick = () => go(1);
document.getElementById('prev').onclick = () => go(-1);
document.getElementById('export').onclick = () => {
  const out = DATA.map(it => ({ id: it.id, roman_human: store[it.id] || {} })).filter(x => Object.values(x.roman_human).some(v => (v || '').trim()));
  const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'human_roman.json';
  a.click();
};
document.getElementById('import').onclick = () => document.getElementById('importfile').click();
document.getElementById('importfile').onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const rows = JSON.parse(await file.text());
    let n = 0;
    for (const r of rows) {
      if (!DATA.find(x => x.id === r.id)) continue;
      store[r.id] = store[r.id] || {};
      for (const [f, v] of Object.entries(r.roman_human || {})) {
        // only fill boxes that are still empty here, never overwrite what you typed
        if ((v || '').trim() && !(store[r.id][f] || '').trim()) { store[r.id][f] = v; n++; }
      }
    }
    persist(); render();
    savedEl.textContent = `imported ${n} fields`;
  } catch (err) { alert('could not read that file'); }
  e.target.value = '';
};
document.addEventListener('keydown', e => { if (e.ctrlKey && e.key === 'Enter') go(1); });
render();
</script>
</body>
</html>
"""

out = ROOT / "tools"
out.mkdir(exist_ok=True)
(out / "annotate.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
print(f"wrote {out / 'annotate.html'} | items={len(data)} | bytes={(out / 'annotate.html').stat().st_size}")
