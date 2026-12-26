// Small wrapper around fetch() so our Vue components stay clean and readable.
// In dev, Vite proxies "/api" -> "http://127.0.0.1:8000".
// In production, set VITE_API_BASE_URL to your deployed FastAPI URL.
const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

async function parseError(response) {
  try {
    const data = await response.json()
    return data.detail || `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE}/documents`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)

  const res = await fetch(`${API_BASE}/upload`, {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function fetchDocumentChunks(filename) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}/chunks`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function deleteDocument(filename) {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function askQuestion(question, options = {}) {
  const res = await fetch(`${API_BASE}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: options.topK ?? 4,
      use_hybrid: options.useHybrid ?? true,
      use_rerank: options.useRerank ?? true,
      use_grader: options.useGrader ?? true,
      use_router: options.useRouter ?? true,
      use_web_fallback: options.useWebFallback ?? true,
      rerank_threshold: options.rerankThreshold ?? 4.0,
    }),
  })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function fetchRouterSqlEvalHistory() {
  const res = await fetch(`${API_BASE}/eval/router-sql/history`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function runRouterSqlEval() {
  const res = await fetch(`${API_BASE}/eval/router-sql/run`, { method: 'POST' })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function fetchEvalHistory() {
  const res = await fetch(`${API_BASE}/eval/history`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function runEvalSuite(topK = 3, includeGeneration = false) {
  const url = `${API_BASE}/eval/run?top_k=${encodeURIComponent(topK)}&include_generation=${includeGeneration}`
  const res = await fetch(url, { method: 'POST' })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function runEvalStream(topK = 3, includeGeneration = true, onEvent = () => {}) {
  const url = `${API_BASE}/eval/run-stream?top_k=${encodeURIComponent(topK)}&include_generation=${includeGeneration}`
  const res = await fetch(url, { method: 'POST' })
  if (!res.ok) throw new Error(await parseError(res))

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      const dataLine = block.split('\n').find((line) => line.startsWith('data: '))
      if (!dataLine) continue
      const payload = JSON.parse(dataLine.slice(6))
      if (payload.type === 'error') {
        throw new Error(payload.detail || 'Eval stream failed.')
      }
      onEvent(payload)
    }
  }
}

/**
 * Calls POST /ask-stream (Server-Sent Events) and invokes `onEvent(event)`
 * every time a LangGraph node finishes:
 *   { type: 'step', step: { node, title, status, summary, details, duration_ms } }
 *   { type: 'final', data: { answer, sources, model, trace } }
 *   { type: 'error', detail: '...' }
 */
export async function askQuestionStream(question, options = {}, onEvent = () => {}) {
  const res = await fetch(`${API_BASE}/ask-stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: options.topK ?? 4,
      use_hybrid: options.useHybrid ?? true,
      use_rerank: options.useRerank ?? true,
      use_grader: options.useGrader ?? true,
      use_router: options.useRouter ?? true,
      use_web_fallback: options.useWebFallback ?? true,
      rerank_threshold: options.rerankThreshold ?? 4.0,
    }),
  })

  if (!res.ok) {
    throw new Error(await parseError(res))
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      const dataLine = block
        .split('\n')
        .find((line) => line.startsWith('data: '))
      if (!dataLine) continue

      const payload = JSON.parse(dataLine.slice(6))
      if (payload.type === 'error') {
        throw new Error(payload.detail || 'Streaming pipeline failed.')
      }
      onEvent(payload)
    }
  }
}
