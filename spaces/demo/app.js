import { Wllama } from './wllama/esm/index.js';

const TASKS = {
  frames: {
    about: 'Intent and slots of a voice-assistant request, as in MASSIVE en-US (60 intents, 55 slot types).',
    placeholder: 'wake me up at nine am on friday',
    examples: ['wake me up at nine am on friday', 'play the latest episode of serial on my phone',
      "what's the weather like in tokyo this weekend", 'turn the living room lights to blue',
      'remind me to call mum tomorrow at six pm'],
  },
  banking77: {
    about: 'One of the 77 intents of an online-banking customer message (Banking77).',
    placeholder: 'I still have not received my new card',
    examples: ['I still have not received my new card', 'why was I charged a fee for withdrawing cash?',
      'my card payment was declined at the shop', 'how do I change my PIN?'],
  },
};

const $ = (id) => document.getElementById(id);
const config = await (await fetch('./config.json')).json();
const engines = {};  // task -> Promise<Wllama>
let current = 'frames';
let busy = false;

function engine(task) {
  if (!engines[task]) {
    engines[task] = (async () => {
      const w = new Wllama({ default: './wllama/esm/wasm/wllama.wasm' });
      await w.loadModelFromUrl(config[task].url, {
        n_ctx: 1024,
        n_gpu_layers: 0,  // CPU, as in the evaluation
        progressCallback: ({ loaded, total }) => {
          if (total) $('status').textContent = `Downloading the model: ${Math.round((loaded / total) * 100)}%`;
        },
      });
      return w;
    })();
    engines[task].catch(() => { delete engines[task]; });
  }
  return engines[task];
}

/** Greedy, grammar-constrained completion with the training prompt. Exposed for automated checks. */
async function predict(task, text) {
  const c = config[task];
  const w = await engine(task);
  const t0 = performance.now();
  const out = await w.createCompletion({
    prompt: c.prompt_before + text + c.prompt_after,
    max_tokens: c.max_tokens,
    temperature: 0,
    top_k: 1,
    grammar: c.grammar,
  });
  return { text: out.choices[0].text, seconds: (performance.now() - t0) / 1000 };
}
window.mikanPredict = predict;

function highlight(text, slots) {
  const lower = text.toLowerCase();
  const spans = [];
  let pos = 0;
  for (const s of slots) {
    const v = s.value.toLowerCase();
    let i = lower.indexOf(v, pos);
    if (i < 0) {
      i = lower.indexOf(v);
      if (i < 0 || spans.some(([a, b]) => a <= i && i < b)) continue;
    }
    spans.push([i, i + v.length, s.type]);
    pos = i + v.length;
  }
  spans.sort((x, y) => x[0] - y[0]);
  const frag = document.createDocumentFragment();
  let cur = 0;
  for (const [a, b, type] of spans) {
    if (a < cur) continue;
    if (a > cur) frag.append(text.slice(cur, a));
    const m = document.createElement('mark');
    m.append(text.slice(a, b));
    const tag = document.createElement('small');
    tag.textContent = type;
    m.append(tag);
    frag.append(m);
    cur = b;
  }
  if (cur < text.length) frag.append(text.slice(cur));
  return frag;
}

function show(task, text, out) {
  $('result').classList.add('on');
  $('spans').replaceChildren();
  $('json').textContent = '';
  const intent = $('intent');
  intent.replaceChildren('Intent: ');
  const code = document.createElement('code');
  if (task === 'banking77') {
    code.textContent = out.text.trim();
    intent.append(code);
    return;
  }
  let frame = null;
  try { frame = JSON.parse(out.text); } catch { /* shown raw below */ }
  if (!frame || typeof frame.intent !== 'string' || !Array.isArray(frame.slots)) {
    intent.textContent = 'Not a valid frame';
    $('json').textContent = out.text;
    return;
  }
  code.textContent = frame.intent;
  intent.append(code);
  $('spans').append(highlight(text, frame.slots));
  $('json').textContent = JSON.stringify(frame, null, 2);
}

async function run(text) {
  text = text.split(/\s+/).filter(Boolean).join(' ').slice(0, 300);
  if (!text || busy) return;
  busy = true;
  $('go').disabled = true;
  const task = current;
  try {
    $('status').textContent = engines[task] ? 'Running…' : 'Loading the model…';
    const out = await predict(task, text);
    if (task === current) {
      show(task, text, out);
      $('status').textContent = `${out.seconds.toFixed(1)} s in your browser`;
    }
  } catch (e) {
    $('status').textContent = `Something went wrong: ${e.message || e}`;
  } finally {
    busy = false;
    $('go').disabled = false;
  }
}

function select(task) {
  current = task;
  for (const b of document.querySelectorAll('nav button')) b.setAttribute('aria-selected', String(b.dataset.task === task));
  const t = TASKS[task];
  $('about').textContent = t.about + ' Model: ';
  const a = document.createElement('a');
  a.href = `https://huggingface.co/${config[task].repo}`;
  a.textContent = config[task].repo;
  $('about').append(a, '.');
  $('text').placeholder = t.placeholder;
  $('text').value = '';
  $('result').classList.remove('on');
  $('status').textContent = '';
  $('examples').replaceChildren(...t.examples.map((x) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = x;
    b.onclick = () => { $('text').value = x; run(x); };
    return b;
  }));
}

for (const b of document.querySelectorAll('nav button')) b.onclick = () => select(b.dataset.task);
$('form').onsubmit = (e) => { e.preventDefault(); run($('text').value); };
select('frames');
