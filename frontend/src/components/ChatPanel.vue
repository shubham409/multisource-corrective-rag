<script setup>
import { nextTick, ref, watch } from 'vue'
import TraceTimeline from './TraceTimeline.vue'

const props = defineProps({
  messages: {
    type: Array,
    required: true,
  },
  liveTrace: {
    type: Array,
    default: () => [],
  },
  isAsking: {
    type: Boolean,
    default: false,
  },
  topK: {
    type: Number,
    default: 4,
  },
  useHybrid: {
    type: Boolean,
    default: true,
  },
  useRerank: {
    type: Boolean,
    default: true,
  },
  useGrader: {
    type: Boolean,
    default: true,
  },
  useRouter: {
    type: Boolean,
    default: true,
  },
  useWebFallback: {
    type: Boolean,
    default: true,
  },
  hasDocuments: {
    type: Boolean,
    default: false,
  },
})

const emit = defineEmits([
  'ask',
  'update:topK',
  'update:useHybrid',
  'update:useRerank',
  'update:useGrader',
  'update:useRouter',
  'update:useWebFallback',
  'clear',
])

const questionInput = ref('')
const expandedSources = ref({})
const scrollArea = ref(null)

const sampleQuestions = [
  'SQL → Which Enterprise customers had unresolved SLA incidents in 2026-Q4?',
  'BOTH → Total revenue from SKU MC-12OZ-WB orders and its wholesale case price?',
  'DOCS → How do I fix POS error ERR-NS-512?',
  'WEB → What is the latest global arabica coffee price news?',
]

function submitQuestion(customText = null) {
  const cleanedSample = customText ? customText.replace(/^(SQL|BOTH|DOCS|WEB)\s*→\s*/, '') : null
  const text = (cleanedSample ?? questionInput.value).trim()
  if (!text || props.isAsking) return
  emit('ask', text)
  if (!customText) {
    questionInput.value = ''
  }
}

function toggleSources(msgId) {
  expandedSources.value[msgId] = !expandedSources.value[msgId]
}

watch(
  () => [props.messages.length, props.liveTrace.length],
  async () => {
    await nextTick()
    if (scrollArea.value) {
      scrollArea.value.scrollTop = scrollArea.value.scrollHeight
    }
  },
)
</script>

<template>
  <main class="chat-panel">
    <header class="chat-header">
      <div>
        <h2>Ask Your Documents</h2>
        <p class="subtitle">LangGraph streams every BM25, Vector, Rerank & Grader decision live.</p>
      </div>
      <div class="header-controls">
        <label class="toggle-pill" title="Route questions between Docs, SQLite DB, Both, or Web">
          <input
            type="checkbox"
            :checked="useRouter"
            @change="emit('update:useRouter', $event.target.checked)"
          />
          <span>SQL Router</span>
        </label>
        <label class="toggle-pill" title="Allow live web search for external or missing questions">
          <input
            type="checkbox"
            :checked="useWebFallback"
            @change="emit('update:useWebFallback', $event.target.checked)"
          />
          <span>Web Fallback</span>
        </label>
        <label class="toggle-pill" title="Combine BM25 keyword search + Gemini vector search using RRF">
          <input
            type="checkbox"
            :checked="useHybrid"
            @change="emit('update:useHybrid', $event.target.checked)"
          />
          <span>Hybrid BM25</span>
        </label>
        <label class="toggle-pill" title="Score and reject weak chunks using Gemini reranker">
          <input
            type="checkbox"
            :checked="useRerank"
            @change="emit('update:useRerank', $event.target.checked)"
          />
          <span>Reranker</span>
        </label>
        <label class="toggle-pill" title="Grade retrieved context and rewrite query once if weak">
          <input
            type="checkbox"
            :checked="useGrader"
            @change="emit('update:useGrader', $event.target.checked)"
          />
          <span>Grader</span>
        </label>
        <label class="topk-control" title="Maximum chunks kept after reranking">
          <span>Top-K: <strong>{{ topK }}</strong></span>
          <input
            type="range"
            min="1"
            max="8"
            :value="topK"
            @input="emit('update:topK', Number($event.target.value))"
          />
        </label>
        <button
          v-if="messages.length > 0"
          class="secondary-btn"
          type="button"
          @click="emit('clear')"
        >
          Clear chat
        </button>
      </div>
    </header>

    <section ref="scrollArea" class="messages-area">
      <div v-if="messages.length === 0" class="welcome">
        <h3>Live LangGraph RAG Studio</h3>
        <p v-if="!hasDocuments">
          Upload a <code>.txt</code> or <code>.md</code> file on the left to build your index.
          Try <code>backend/sample_docs/sample_notes.txt</code>!
        </p>
        <p v-else>
          Try all 4 routes live — <strong>SQL</strong>, <strong>BOTH (SQL + Docs)</strong>,
          <strong>DOCS</strong>, or <strong>WEB</strong>:
        </p>

        <div class="sample-chips">
          <button
            v-for="sample in sampleQuestions"
            :key="sample"
            type="button"
            class="chip"
            @click="submitQuestion(sample)"
          >
            {{ sample }}
          </button>
        </div>
      </div>

      <article
        v-for="msg in messages"
        :key="msg.id"
        class="message-row"
        :class="msg.role"
      >
        <div class="bubble" :class="{ error: msg.isError }">
          <div class="bubble-label">{{ msg.role === 'user' ? 'You' : 'Assistant' }}</div>

          <TraceTimeline
            v-if="msg.role === 'assistant' && msg.trace && msg.trace.length > 0"
            :steps="msg.trace"
            :is-live="false"
            :default-open="false"
          />

          <p class="bubble-text">{{ msg.text }}</p>

          <div v-if="msg.sources && msg.sources.length > 0" class="sources-block">
            <button
              class="sources-toggle"
              type="button"
              @click="toggleSources(msg.id)"
            >
              {{ expandedSources[msg.id] ? 'Hide' : 'Show' }}
              {{ msg.sources.length }} accepted source{{ msg.sources.length === 1 ? '' : 's' }}
            </button>

            <div v-if="expandedSources[msg.id]" class="sources-list">
              <div
                v-for="(src, idx) in msg.sources"
                :key="`${src.filename}-${src.chunk_index}`"
                class="source-card"
              >
                <div class="source-card-header">
                  <span><strong>Source {{ idx + 1 }}:</strong> {{ src.filename }} (chunk #{{ src.chunk_index + 1 }})</span>
                  <span class="mini-badges">
                    <span
                      v-for="m in (src.matched_by || [])"
                      :key="m"
                      class="pill"
                      :class="m"
                    >{{ m }}</span>
                    <span v-if="src.rerank_score !== null && src.rerank_score !== undefined" class="pill ok">
                      rerank {{ src.rerank_score }}/10
                    </span>
                    <span v-if="src.vector_score !== null && src.vector_score !== undefined" class="pill neutral">
                      vec {{ src.vector_score }}
                    </span>
                    <span v-if="src.bm25_score !== null && src.bm25_score !== undefined" class="pill neutral">
                      bm25 {{ src.bm25_score }}
                    </span>
                  </span>
                </div>
                <p class="source-text">{{ src.text }}</p>
              </div>
            </div>
          </div>
        </div>
      </article>

      <!-- Live streaming trace card shown WHILE LangGraph is running -->
      <div v-if="isAsking" class="message-row assistant">
        <div class="bubble live-bubble">
          <div class="bubble-label">Assistant (running LangGraph…)</div>
          <TraceTimeline :steps="liveTrace" :is-live="true" :default-open="true" />
        </div>
      </div>
    </section>

    <form class="composer" @submit.prevent="submitQuestion()">
      <input
        v-model="questionInput"
        type="text"
        placeholder="Ask a question to watch LangGraph decisions live..."
        :disabled="isAsking"
      />
      <button class="primary-btn" type="submit" :disabled="isAsking || !questionInput.trim()">
        {{ isAsking ? 'Running…' : 'Ask' }}
      </button>
    </form>
  </main>
</template>
