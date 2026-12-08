import { createHash, randomUUID } from 'node:crypto';
import { appendFile, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';

const labels = ['Human', 'AI'];
const modes = ['zero-shot', 'few-shot'];
const groups = { Human: 'human-text', AI: 'gpt-text' };
const revision = 'ec822138fe3da08b71c00a8b9537ac8a2d7c6e2e';
const hub = `https://huggingface.co/datasets/ngocminhta/FAIDSet/resolve/${revision}/FAIDSet-original-format`;
const root = resolve(import.meta.dirname, '../..');
const dataCache = join(root, '.cache', 'faidset', revision);
const schema = {
  type: 'object',
  properties: { label: { type: 'string', enum: labels } },
  required: ['label'],
  additionalProperties: false,
};

const hash = text => createHash('sha256').update(text).digest('hex');
const normalized = text => text.normalize('NFC').trim().replace(/\s+/gu, ' ');

async function request(url, options = {}, timeout = 120_000) {
  let response;
  try {
    response = await fetch(url, { ...options, signal: AbortSignal.timeout(timeout) });
    if (response.ok) return await response.text();
    await response.body?.cancel();
  } catch (error) {
    const detail = error.cause?.code ?? error.message;
    throw new Error(`${url} → ${detail}`);
  }
  throw Object.assign(new Error(`${url} → HTTP ${response.status} ${response.statusText}`), {
    status: response.status, headers: response.headers,
  });
}

function rateLimitWait(headers) {
  const retryAfter = headers.get('retry-after')?.trim();
  if (retryAfter && /^\d+$/u.test(retryAfter)) return Number(retryAfter) + 1;
  const retryDate = Date.parse(retryAfter);
  if (Number.isFinite(retryDate)) return Math.max(1, Math.ceil((retryDate - Date.now()) / 1000) + 1);
  const reset = headers.get('ratelimit')?.match(/(?:^|;)\s*t=(\d+)/u);
  return reset ? Number(reset[1]) + 1 : 30;
}

async function downloadDatasetFile(url) {
  const token = process.env.HF_TOKEN?.trim();
  const options = token ? { headers: { Authorization: `Bearer ${token}` } } : {};
  for (let attempt = 0; ; attempt++) {
    try {
      return await request(url, options);
    } catch (error) {
      if (error.status !== 429) throw error;
      const seconds = rateLimitWait(error.headers);
      if (attempt > 0 || seconds > 301) {
        throw new Error(`${error.message}. Thử lại sau ${seconds} giây, đặt HF_TOKEN hoặc dùng --data-dir data/processed.`);
      }
      console.log(`Hugging Face giới hạn lượt tải. Sẽ thử lại sau ${seconds} giây.`);
      await delay(seconds * 1000);
    }
  }
}

function parseCsv(source) {
  const rows = [];
  let row = [];
  let field = '';
  let quoted = false;
  for (let i = source.charCodeAt(0) === 0xfeff ? 1 : 0; i < source.length; i++) {
    const char = source[i];
    if (quoted && char === '"' && source[i + 1] === '"') {
      field += '"';
      i++;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (!quoted && (char === ',' || char === '\r' || char === '\n')) {
      row.push(field);
      field = '';
      if (char !== ',') {
        if (char === '\r' && source[i + 1] === '\n') i++;
        rows.push(row);
        row = [];
      }
    } else {
      field += char;
    }
  }
  if (quoted) throw new Error('CSV có trường thiếu dấu nháy đóng.');
  if (row.length || field) rows.push([...row, field]);
  const header = rows.shift() ?? [];
  const text = header.indexOf('text');
  const label = header.indexOf('label');
  if (text < 0 || label < 0) throw new Error('CSV phải có hai cột text và label.');
  return rows.filter(fields => fields.some(Boolean)).map((fields, index) => {
    if (fields.length !== header.length) throw new Error(`CSV sai số cột ở bản ghi ${index + 2}.`);
    return { text: fields[text], label: fields[label] };
  });
}

async function loadSplit(split, dataDir) {
  if (dataDir) return parseCsv(await readFile(join(dataDir, `${split}.csv`), 'utf8'));
  const rows = [];
  for (const label of labels) {
    const filename = `${split === 'validation' ? 'valid' : split}.jsonl`;
    const folder = join(dataCache, groups[label]);
    const cachedFile = join(folder, filename);
    const cached = await readFile(cachedFile, 'utf8').catch(error => {
      if (error.code !== 'ENOENT') throw error;
    });
    const url = `${hub}/${groups[label]}/${filename}`;
    if (cached === undefined) console.log(`Đang tải FAIDSet: ${groups[label]}/${filename}`);
    const data = cached ?? await downloadDatasetFile(url);
    const parsed = data.trim().split(/\r?\n/u).filter(line => line.trim()).map(line => ({ text: JSON.parse(line).text, label }));
    if (!parsed.some(row => typeof row.text === 'string' && row.text.trim())) {
      throw new Error(`FAIDSet ${groups[label]}/${filename} không có văn bản hợp lệ.`);
    }
    if (cached === undefined) {
      await mkdir(folder, { recursive: true });
      const temporary = `${cachedFile}.${randomUUID()}.tmp`;
      try {
        await writeFile(temporary, data);
        await rename(temporary, cachedFile);
      } finally {
        await rm(temporary, { force: true });
      }
    }
    rows.push(...parsed);
  }
  return rows;
}

function uniqueRows(rows, excluded = new Set()) {
  const byId = new Map();
  const conflicts = new Set();
  for (const row of rows) {
    if (!labels.includes(row.label)) throw new Error(`Nhãn dữ liệu ngoài phạm vi: ${row.label}`);
    if (typeof row.text !== 'string' || !row.text.trim()) continue;
    const text = normalized(row.text);
    const id = hash(text);
    if (excluded.has(id)) continue;
    const previous = byId.get(id);
    if (previous && previous.label !== row.label) conflicts.add(id);
    byId.set(id, { id, label: row.label, text });
  }
  return [...byId.values()].filter(row => !conflicts.has(row.id));
}

function sample(rows, perLabel, seed) {
  const ranked = rows.map(row => ({ row, rank: hash(`${seed}:${row.id}`) }));
  ranked.sort((a, b) => a.rank < b.rank ? -1 : a.rank > b.rank ? 1 : 0);
  const byLabel = labels.map(label => ranked.filter(item => item.row.label === label));
  if (byLabel.some(group => group.length < perLabel)) {
    throw new Error(`Cần ${perLabel} mẫu mỗi nhãn. Có ${labels.map((label, i) => `${label}=${byLabel[i].length}`).join(', ')}.`);
  }
  return Array.from({ length: perLabel }, (_, i) => byLabel.map(group => group[i].row)).flat();
}

function clip(text, maxBytes) {
  const bytes = Buffer.from(text, 'utf8');
  if (bytes.length <= maxBytes) return text;
  const half = Math.floor((maxBytes - 9) / 2);
  const head = bytes.subarray(0, half).toString('utf8').replace(/\uFFFD$/u, '');
  const tail = bytes.subarray(-half).toString('utf8').replace(/^\uFFFD+/u, '');
  return `${head} […] ${tail}`;
}

function makeMessages(prompts, examples, mode, document) {
  const toDocument = text => JSON.stringify({ text });
  const messages = [{ role: 'system', content: prompts.system }];
  if (mode === 'few-shot') {
    for (const example of examples) {
      messages.push(
        { role: 'user', content: prompts['zero-shot'].replace('{{document}}', () => toDocument(example.text)) },
        { role: 'assistant', content: JSON.stringify({ label: example.label }) },
      );
    }
  }
  messages.push({
    role: 'user',
    content: prompts[mode].replace('{{document}}', () => toDocument(clip(document, 2_400))),
  });
  return messages;
}

async function predict(base, model, messages, options) {
  const start = performance.now();
  let raw = '';
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      const body = JSON.parse(await request(`${base}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, messages, options, format: schema, stream: false, keep_alive: '10m' }),
      }));
      raw = body.message?.content ?? '';
      const { label } = JSON.parse(raw);
      if (!body.done || body.done_reason === 'length' || !labels.includes(label)) {
        throw new Error('Phản hồi chưa hoàn tất hoặc không có nhãn hợp lệ.');
      }
      return { predicted: label, latency_ms: Math.round(performance.now() - start), attempts: attempt, raw };
    } catch (error) {
      if (attempt === 2) {
        return { predicted: null, latency_ms: Math.round(performance.now() - start), attempts: attempt, raw, error: error.message };
      }
      await delay(400);
    }
  }
}

function summarize(rows, mode, planned, blocked) {
  const valid = rows.filter(row => row.predicted !== null);
  const complete = rows.length === planned;
  const score = value => complete && valid.length ? value : '';
  const count = (actual, predicted) => rows.filter(row => row.actual === actual && row.predicted === predicted).length;
  const f1 = labels.map(label => {
    const tp = count(label, label);
    const positives = rows.filter(row => row.actual === label).length;
    const predictions = valid.filter(row => row.predicted === label).length;
    return (2 * tp) / (positives + predictions || 1);
  });
  return {
    mode,
    status: blocked ? 'blocked' : !complete ? 'partial' : !valid.length ? 'failed' : valid.length < planned ? 'completed_with_errors' : 'completed',
    planned,
    attempted: rows.length,
    valid: valid.length,
    invalid: rows.length - valid.length,
    accuracy: score(valid.filter(row => row.actual === row.predicted).length / planned),
    macro_f1: score((f1[0] + f1[1]) / 2),
    f1_human: score(f1[0]),
    f1_ai: score(f1[1]),
    human_as_human: count('Human', 'Human'),
    human_as_ai: count('Human', 'AI'),
    human_invalid: count('Human', null),
    ai_as_human: count('AI', 'Human'),
    ai_as_ai: count('AI', 'AI'),
    ai_invalid: count('AI', null),
    mean_latency_ms: rows.length ? Math.round(rows.reduce((sum, row) => sum + row.latency_ms, 0) / rows.length) : '',
  };
}

async function writeSummary(output, rows, planned, blocker) {
  const summary = modes.map(mode => summarize(rows.filter(row => row.mode === mode), mode, planned, blocker));
  const headers = Object.keys(summary[0]);
  const csv = [headers.join(','), ...summary.map(row => headers.map(key => row[key]).join(','))];
  await writeFile(join(output, 'summary.csv'), `${csv.join('\n')}\n`);
}

function positiveInt(value, flag) {
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < 1) throw new Error(`${flag} phải là số nguyên dương.`);
  return number;
}

async function main() {
  const { values } = parseArgs({ options: {
    model: { type: 'string', default: 'qwen2.5:1.5b' },
    'per-label': { type: 'string', default: '50' },
    seed: { type: 'string', default: '42' },
    'ollama-url': { type: 'string', default: process.env.OLLAMA_HOST || 'http://127.0.0.1:11434' },
    'data-dir': { type: 'string' },
    out: { type: 'string' },
    help: { type: 'boolean' },
  } });
  if (values.help) {
    console.log('node experiments/qwen/run.mjs [--model qwen2.5:1.5b] [--per-label 50] [--seed 42] [--data-dir data/processed] [--ollama-url http://127.0.0.1:11434] [--out <thư_mục_mới>]');
    return;
  }
  const perLabel = positiveInt(values['per-label'], '--per-label');
  const seed = positiveInt(values.seed, '--seed');
  const model = values.model;
  const host = values['ollama-url'].trim().replace(/\/$/u, '');
  const base = /^https?:\/\//iu.test(host) ? host : `http://${host}`;
  const dataDir = values['data-dir'] && resolve(values['data-dir']);
  const stamp = new Date().toISOString().replace(/[:.]/gu, '-');
  const output = resolve(values.out ?? join(root, 'experiments', 'qwen', 'results', stamp));
  const options = { seed, temperature: 0, num_ctx: 8192, num_predict: 48 };
  const metadata = {
    model, seed, options, per_label: perLabel, few_shot_per_label: 2,
    source: dataDir ? { csv_directory: dataDir } : { repo: 'ngocminhta/FAIDSet', revision, groups },
    model_digest: null, ollama_version: null, started_at: new Date().toISOString(),
  };
  const results = [];
  await mkdir(resolve(output, '..'), { recursive: true });
  await mkdir(output);
  let blocker;
  try {
    const status = JSON.parse(await request(`${base}/api/version`, {}, 5_000));
    metadata.ollama_version = status.version;
    const { models } = JSON.parse(await request(`${base}/api/tags`, {}, 5_000));
    const installed = models.find(item => item.name === model || item.name === `${model}:latest`);
    if (!installed) throw new Error(`Ollama chưa có ${model}. Chạy: ollama pull ${model}`);
    metadata.model_digest = installed.digest ?? null;

    const promptNames = ['system', ...modes];
    const sources = await Promise.all(promptNames.map(name => readFile(join(import.meta.dirname, 'prompts', `${name}.txt`), 'utf8')));
    const splitNames = ['train', 'validation', 'test'];
    const splits = [];
    for (const split of splitNames) splits.push(await loadSplit(split, dataDir));
    const prompts = Object.fromEntries(promptNames.map((name, index) => [name, sources[index].trim()]));
    metadata.prompt_sha256 = Object.fromEntries(promptNames.map(name => [name, hash(prompts[name])]));
    metadata.split_sha256 = Object.fromEntries(splitNames.map((split, i) => [split, hash(JSON.stringify(splits[i]))]));
    const [train, validation, test] = splits;
    const excluded = new Set([...train, ...validation]
      .filter(row => typeof row.text === 'string')
      .map(row => hash(normalized(row.text))));
    const pool = uniqueRows(test, excluded);
    const documents = sample(pool, perLabel, seed);
    const examples = sample(uniqueRows(train), 2, seed).map(row => ({ ...row, text: clip(row.text, 600) }));
    metadata.test_pool_by_label = Object.fromEntries(labels.map(label => [label, pool.filter(row => row.label === label).length]));
    metadata.test_samples = documents.map(({ id, label }) => ({ id, label }));
    await writeFile(join(output, 'few-shot-examples.json'), JSON.stringify(examples, null, 2));
    await writeFile(join(output, 'run.json'), JSON.stringify({ ...metadata, status: 'running' }, null, 2));
    for (const [index, document] of documents.entries()) {
      const order = index < perLabel ? modes : [...modes].reverse();
      for (const mode of order) {
        const prediction = await predict(base, model, makeMessages(prompts, examples, mode, document.text), options);
        const result = { id: document.id, mode, actual: document.label, clipped: Buffer.byteLength(document.text) > 2_400, ...prediction };
        await appendFile(join(output, 'predictions.jsonl'), `${JSON.stringify(result)}\n`);
        results.push(result);
        console.log(`[${results.length}/${documents.length * 2}] ${mode} → ${result.predicted ?? result.error}`);
      }
      if ((index + 1) % 10 === 0) await writeSummary(output, results, perLabel * 2);
    }
  } catch (error) {
    blocker = error.message;
  }
  await writeSummary(output, results, perLabel * 2, blocker && results.length === 0);
  const errors = results.filter(row => row.predicted === null).length;
  let status = 'completed';
  if (blocker) status = results.length ? 'partial' : 'blocked';
  else if (errors) status = errors === results.length ? 'failed' : 'completed_with_errors';
  await writeFile(join(output, 'run.json'), JSON.stringify({ ...metadata, status, blocker, finished_at: new Date().toISOString() }, null, 2));
  console.log(`Kết quả: ${output}`);
  if (blocker) console.error(blocker);
  if (blocker || errors) process.exitCode = 1;
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
