<script setup>
import { ref } from 'vue'

defineProps({
  steps: {
    type: Array,
    required: true,
  },
  isLive: {
    type: Boolean,
    default: false,
  },
  defaultOpen: {
    type: Boolean,
    default: false,
  },
})

const expandedIndex = ref({})

function toggleStep(idx) {
  expandedIndex.value[idx] = !expandedIndex.value[idx]
}

function statusIcon(status) {
  if (status === 'ok') return '✓'
  if (status === 'rejected') return '✕'
  if (status === 'retry') return '↻'
  if (status === 'skipped') return '–'
  return 'i'
}

function hasDetails(step) {
  const d = step?.details || {}
  if (step.node === 'router') return Boolean(d.route || d.reason)
  if (step.node === 'sql_query') return Boolean(d.sql || d.error)
  if (step.node === 'web_search') return Boolean((d.results?.length || 0) > 0 || d.error)
  if (step.node === 'retrieve') return (d.candidates?.length || 0) > 0
  if (step.node === 'rerank') return (d.accepted?.length || 0) + (d.rejected?.length || 0) > 0
  if (step.node === 'grade') return Boolean(d.reason || d.rewritten_query)
  if (step.node === 'rewrite') return Boolean(d.to)
  return false
}
</script>

<template>
  <details class="trace-box" :open="defaultOpen || isLive">
    <summary class="trace-summary">
      <span class="trace-summary-left">
        <span v-if="isLive" class="pulse-dot"></span>
        <span>
          {{ isLive ? 'Live Agent Trace (running...)' : `LangGraph Trace (${steps.length} steps)` }}
        </span>
      </span>
      <span class="trace-hint">click to toggle</span>
    </summary>

    <ol class="trace-list">
      <li
        v-for="(step, idx) in steps"
        :key="`${step.node}-${idx}`"
        class="trace-item"
        :class="step.status"
      >
        <div class="trace-row">
          <span class="trace-icon" :class="step.status">{{ statusIcon(step.status) }}</span>
          <div class="trace-body">
            <div class="trace-head">
              <strong>{{ step.title }}</strong>
              <span v-if="step.duration_ms > 0" class="trace-ms">{{ step.duration_ms }} ms</span>
            </div>
            <p class="trace-text">{{ step.summary }}</p>

            <button
              v-if="hasDetails(step)"
              type="button"
              class="trace-detail-btn"
              @click="toggleStep(idx)"
            >
              {{ expandedIndex[idx] ? 'Hide decision details' : 'Inspect accepted / rejected' }}
            </button>

            <div v-if="expandedIndex[idx]" class="trace-details">
              <!-- ROUTER DETAILS -->
              <template v-if="step.node === 'router'">
                <div class="detail-meta">
                  Route selected:
                  <span class="pill accent">{{ (step.details.route || '').toUpperCase() }}</span>
                </div>
                <div v-if="step.details.reason" class="detail-meta">Reason: {{ step.details.reason }}</div>
              </template>

              <!-- SQL TOOL DETAILS -->
              <template v-else-if="step.node === 'sql_query'">
                <pre v-if="step.details.sql" class="sql-code">{{ step.details.sql }}</pre>
                <div v-if="step.details.retried_from_error" class="detail-meta">
                  Auto-fixed SQL after error: <code>{{ step.details.retried_from_error }}</code>
                </div>
                <div v-if="step.details.error" class="detail-meta">{{ step.details.error }}</div>
                <div v-else-if="step.details.rows?.length" class="sql-table-wrap">
                  <table class="sql-table">
                    <thead>
                      <tr>
                        <th v-for="col in step.details.columns" :key="col">{{ col }}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr v-for="(row, rIdx) in step.details.rows.slice(0, 10)" :key="rIdx">
                        <td v-for="col in step.details.columns" :key="col">{{ row[col] }}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <div v-else class="detail-meta">Query returned 0 rows.</div>
              </template>

              <!-- WEB SEARCH DETAILS -->
              <template v-else-if="step.node === 'web_search'">
                <div v-if="step.details.error" class="detail-meta">{{ step.details.error }}</div>
                <div
                  v-for="(hit, wIdx) in (step.details.results || [])"
                  :key="wIdx"
                  class="decision-card ok"
                >
                  <div class="decision-head">
                    <a :href="hit.url" target="_blank" rel="noopener noreferrer" class="web-link">
                      {{ hit.title || hit.url }}
                    </a>
                    <span class="pill accent">Web {{ wIdx + 1 }}</span>
                  </div>
                  <p class="decision-preview">{{ hit.snippet }}</p>
                </div>
              </template>

              <!-- RETRIEVE DETAILS -->
              <template v-else-if="step.node === 'retrieve'">
                <div class="detail-meta">Query used: <code>{{ step.details.query }}</code></div>
                <div
                  v-for="(c, cIdx) in step.details.candidates"
                  :key="`${c.filename}-${c.chunk_index}-${cIdx}`"
                  class="mini-row"
                >
                  <span class="mini-title">{{ c.filename }} #{{ c.chunk_index + 1 }}</span>
                  <span class="mini-badges">
                    <span
                      v-for="src in c.matched_by"
                      :key="src"
                      class="pill"
                      :class="src"
                    >{{ src }}</span>
                    <span v-if="c.bm25_score !== null && c.bm25_score !== undefined" class="pill neutral">
                      bm25 {{ c.bm25_score }}
                    </span>
                    <span v-if="c.vector_score !== null && c.vector_score !== undefined" class="pill neutral">
                      vec {{ c.vector_score }}
                    </span>
                    <span v-if="c.rrf_score !== null && c.rrf_score !== undefined" class="pill accent">
                      rrf {{ c.rrf_score }}
                    </span>
                  </span>
                </div>
              </template>

              <!-- RERANK DETAILS: ACCEPTED vs REJECTED -->
              <template v-else-if="step.node === 'rerank'">
                <div v-if="step.details.accepted?.length" class="detail-group">
                  <div class="detail-label ok">Accepted ({{ step.details.accepted.length }})</div>
                  <div
                    v-for="item in step.details.accepted"
                    :key="`acc-${item.filename}-${item.chunk_index}`"
                    class="decision-card ok"
                  >
                    <div class="decision-head">
                      <span>{{ item.filename }} #{{ item.chunk_index + 1 }}</span>
                      <span class="pill ok">score {{ item.score }}/10</span>
                    </div>
                    <p v-if="item.reason" class="decision-reason">{{ item.reason }}</p>
                    <p class="decision-preview">{{ item.preview }}</p>
                  </div>
                </div>

                <div v-if="step.details.rejected?.length" class="detail-group">
                  <div class="detail-label rejected">Rejected ({{ step.details.rejected.length }})</div>
                  <div
                    v-for="item in step.details.rejected"
                    :key="`rej-${item.filename}-${item.chunk_index}`"
                    class="decision-card rejected"
                  >
                    <div class="decision-head">
                      <span>{{ item.filename }} #{{ item.chunk_index + 1 }}</span>
                      <span class="pill rejected">{{ item.score }}/10 · {{ item.drop_reason }}</span>
                    </div>
                    <p v-if="item.reason" class="decision-reason">{{ item.reason }}</p>
                    <p class="decision-preview">{{ item.preview }}</p>
                  </div>
                </div>
              </template>

              <!-- GRADE DETAILS -->
              <template v-else-if="step.node === 'grade'">
                <div class="detail-meta">
                  Verdict: <strong>{{ step.details.relevant ? 'PASS' : 'REJECT' }}</strong>
                </div>
                <div class="detail-meta">Reason: {{ step.details.reason }}</div>
                <div v-if="step.details.rewritten_query" class="detail-meta">
                  Suggested rewrite: <code>{{ step.details.rewritten_query }}</code>
                </div>
              </template>

              <!-- REWRITE DETAILS -->
              <template v-else-if="step.node === 'rewrite'">
                <div class="detail-meta">From: <code>{{ step.details.from }}</code></div>
                <div class="detail-meta">To: <code>{{ step.details.to }}</code></div>
              </template>
            </div>
          </div>
        </div>
      </li>

      <li v-if="isLive" class="trace-item pending">
        <div class="trace-row">
          <span class="trace-icon pending">…</span>
          <div class="trace-body">
            <p class="trace-text">Executing next LangGraph node…</p>
          </div>
        </div>
      </li>
    </ol>
  </details>
</template>
