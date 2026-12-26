<script setup>
import { computed, onMounted, ref } from 'vue'
import {
  fetchEvalHistory,
  fetchRouterSqlEvalHistory,
  runEvalStream,
  runRouterSqlEval,
} from '../api.js'

const history = ref([])
const selectedRunId = ref('')
const selectedModeId = ref('hybrid')
const isRunning = ref(false)
const progressDone = ref(0)
const progressTotal = ref(0)
const progressMessage = ref('')
const error = ref('')

const routerSqlHistory = ref([])
const isRunningRouterSql = ref(false)
const routerSqlError = ref('')

const latestRouterSql = computed(() => routerSqlHistory.value[0] || null)

const progressPct = computed(() => {
  if (!progressTotal.value) return 0
  return Math.round((progressDone.value / progressTotal.value) * 100)
})

const activeRun = computed(() => {
  if (!history.value.length) return null
  return history.value.find((r) => r.run_id === selectedRunId.value) || history.value[0]
})

const modeList = computed(() => {
  if (!activeRun.value?.modes) return []
  return ['vector', 'hybrid', 'hybrid_rerank']
    .map((id) => activeRun.value.modes[id])
    .filter(Boolean)
})

const recallKey = computed(() => `recall_at_${activeRun.value?.top_k ?? 3}`)

const activeModeDetails = computed(() => {
  return activeRun.value?.modes?.[selectedModeId.value]?.details || []
})

function ensureValidMode() {
  if (!activeRun.value?.modes) return
  if (!activeRun.value.modes[selectedModeId.value]) {
    selectedModeId.value = Object.keys(activeRun.value.modes)[0] || 'vector'
  }
}

async function loadHistory() {
  error.value = ''
  routerSqlError.value = ''
  try {
    const [docsHist, rsHist] = await Promise.all([
      fetchEvalHistory(),
      fetchRouterSqlEvalHistory(),
    ])
    history.value = docsHist
    routerSqlHistory.value = rsHist
    if (history.value.length && !selectedRunId.value) {
      selectedRunId.value = history.value[0].run_id
    }
    ensureValidMode()
  } catch (err) {
    error.value = err.message
  }
}

async function handleRunRouterSqlEval() {
  routerSqlError.value = ''
  isRunningRouterSql.value = true
  try {
    const result = await runRouterSqlEval()
    routerSqlHistory.value = [result, ...routerSqlHistory.value.filter((r) => r.run_id !== result.run_id)]
  } catch (err) {
    routerSqlError.value = err.message
  } finally {
    isRunningRouterSql.value = false
  }
}

async function handleRunEval(includeGeneration) {
  error.value = ''
  isRunning.value = true
  progressDone.value = 0
  progressTotal.value = includeGeneration ? 36 : 24
  progressMessage.value = includeGeneration
    ? 'Starting full eval (auto-handles rate limits)…'
    : 'Starting quick retrieval eval (~2s)…'
  try {
    let finalRecord = null
    await runEvalStream(3, includeGeneration, (event) => {
      if (event.type === 'progress') {
        progressDone.value = event.done ?? 0
        progressTotal.value = event.total ?? progressTotal.value
        progressMessage.value = event.message || ''
      } else if (event.type === 'done' && event.data) {
        finalRecord = event.data
      }
    })
    if (finalRecord) {
      history.value = [finalRecord, ...history.value.filter((r) => r.run_id !== finalRecord.run_id)]
      selectedRunId.value = finalRecord.run_id
      selectedModeId.value = includeGeneration ? 'hybrid_rerank' : 'hybrid'
    }
  } catch (err) {
    error.value = err.message
  } finally {
    isRunning.value = false
    progressMessage.value = ''
  }
}

function selectRun(runId) {
  selectedRunId.value = runId
  ensureValidMode()
}

function formatRunTime(iso) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

onMounted(loadHistory)
</script>

<template>
  <main class="eval-panel">
    <header class="chat-header">
      <div>
        <h2>Offline Eval Dashboard</h2>
        <p class="subtitle">
          Compare Vector-only vs. Hybrid (BM25 + RRF) vs. Hybrid + Rerank — zero slowdown on live chat.
        </p>
      </div>
      <div class="header-controls">
        <button class="secondary-btn" type="button" :disabled="isRunning" @click="loadHistory">
          Refresh
        </button>
        <button class="secondary-btn" type="button" :disabled="isRunning" @click="handleRunEval(false)">
          Quick Retrieval Eval (~2s)
        </button>
        <button class="primary-btn eval-run-btn" type="button" :disabled="isRunning" @click="handleRunEval(true)">
          {{ isRunning ? `Running ${progressDone}/${progressTotal}…` : 'Full Eval w/ Judge' }}
        </button>
      </div>
    </header>

    <section class="eval-body">
      <div v-if="isRunning" class="eval-section">
        <div class="metric-row">
          <span>{{ progressMessage }}</span>
          <strong>{{ progressDone }}/{{ progressTotal }} ({{ progressPct }}%)</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill accent" :style="{ width: `${progressPct}%` }"></div>
        </div>
      </div>

      <p v-if="error" class="status-msg error">{{ error }}</p>

      <div v-if="!activeRun && !isRunning" class="welcome">
        <h3>No eval runs saved yet</h3>
        <p>
          Click <strong>Quick Retrieval Eval (~2s)</strong> to compare <strong>Vector-only vs. Hybrid (BM25 + RRF)</strong>
          instantly, or <strong>Full Eval w/ Judge</strong> to also measure Reranking, Faithfulness &amp; Refusals.
        </p>
      </div>

      <template v-if="activeRun">
        <div class="eval-cards">
          <div
            v-for="mode in modeList"
            :key="mode.id"
            class="eval-card"
            :class="{ selected: selectedModeId === mode.id }"
            @click="selectedModeId = mode.id"
          >
            <div class="eval-card-title">{{ mode.label }}</div>

            <div class="metric-row">
              <span>Recall@{{ activeRun.top_k }}</span>
              <strong>{{ mode.metrics[recallKey] }}%</strong>
            </div>
            <div class="bar-track">
              <div class="bar-fill accent" :style="{ width: `${mode.metrics[recallKey]}%` }"></div>
            </div>

            <div class="metric-row">
              <span>MRR</span>
              <strong>{{ mode.metrics.mrr }}</strong>
            </div>
            <div class="bar-track">
              <div class="bar-fill purple" :style="{ width: `${Math.round(mode.metrics.mrr * 100)}%` }"></div>
            </div>

            <template v-if="mode.metrics.faithfulness_pct !== null && mode.metrics.faithfulness_pct !== undefined">
              <div class="metric-row">
                <span>Faithfulness</span>
                <strong>{{ mode.metrics.faithfulness_pct }}%</strong>
              </div>
              <div class="bar-track">
                <div class="bar-fill ok" :style="{ width: `${mode.metrics.faithfulness_pct}%` }"></div>
              </div>
            </template>

            <div class="eval-card-footer">
              <span>
                Refusal:
                <strong>{{ mode.metrics.refusal_pct !== null && mode.metrics.refusal_pct !== undefined ? `${mode.metrics.refusal_pct}%` : 'n/a' }}</strong>
              </span>
              <span>Avg: <strong>{{ mode.metrics.avg_latency_ms }} ms</strong></span>
            </div>
          </div>
        </div>

        <section class="eval-section">
          <div class="eval-section-head">
            <h3>
              Per-Question Breakdown —
              {{ activeRun.modes[selectedModeId]?.label || selectedModeId }}
            </h3>
            <span class="subtitle">
              {{ activeRun.eval_type === 'retrieval_only' ? 'Quick Retrieval' : 'Full Eval' }}
              · {{ formatRunTime(activeRun.run_id) }} · {{ activeRun.question_count }} questions
            </span>
          </div>

          <div class="eval-table-wrap">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>Status</th>
                  <th>Type</th>
                  <th>Question</th>
                  <th>Found Rank</th>
                  <th>Faithful</th>
                  <th>Time</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in activeModeDetails" :key="row.id">
                  <td>
                    <span class="pill" :class="row.passed ? 'ok' : 'rejected'">
                      {{ row.passed ? 'PASS' : 'FAIL' }}
                    </span>
                  </td>
                  <td><span class="pill neutral">{{ row.category }}</span></td>
                  <td>
                    <div class="eval-q">{{ row.question }}</div>
                    <div class="eval-reason">{{ row.faithfulness_reason }}</div>
                  </td>
                  <td>
                    <span v-if="row.answerable">
                      {{ row.hit_rank ? `#${row.hit_rank}` : 'Missed' }}
                    </span>
                    <span v-else-if="row.refused !== null">{{ row.refused ? 'Refused ✓' : 'Answered ✕' }}</span>
                    <span v-else class="subtitle">—</span>
                  </td>
                  <td>{{ row.faithfulness !== null && row.faithfulness !== undefined ? `${row.faithfulness}/10` : '—' }}</td>
                  <td class="trace-ms">{{ row.latency_ms }} ms</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section v-if="history.length > 0" class="eval-section">
          <h3>Saved Run History ({{ history.length }})</h3>
          <div class="eval-table-wrap">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>When</th>
                  <th>Type</th>
                  <th>Vector R@{{ activeRun.top_k }}</th>
                  <th>Hybrid R@{{ activeRun.top_k }}</th>
                  <th>Hybrid+Rerank R@{{ activeRun.top_k }}</th>
                  <th>Best MRR</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="run in history"
                  :key="run.run_id"
                  class="history-row"
                  :class="{ active: run.run_id === activeRun.run_id }"
                  @click="selectRun(run.run_id)"
                >
                  <td>{{ formatRunTime(run.run_id) }}</td>
                  <td><span class="pill neutral">{{ run.eval_type || 'full' }}</span></td>
                  <td>{{ run.modes?.vector?.metrics?.[`recall_at_${run.top_k}`] ?? '—' }}%</td>
                  <td>{{ run.modes?.hybrid?.metrics?.[`recall_at_${run.top_k}`] ?? '—' }}%</td>
                  <td>
                    <strong>
                      {{ run.modes?.hybrid_rerank?.metrics?.[`recall_at_${run.top_k}`] !== undefined
                        ? `${run.modes.hybrid_rerank.metrics[`recall_at_${run.top_k}`]}%`
                        : '—' }}
                    </strong>
                  </td>
                  <td>{{ Math.max(
                    run.modes?.vector?.metrics?.mrr ?? 0,
                    run.modes?.hybrid?.metrics?.mrr ?? 0,
                    run.modes?.hybrid_rerank?.metrics?.mrr ?? 0,
                  ) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </template>

      <!-- Phase B: Router & SQL Accuracy Eval -->
      <section class="eval-section">
        <div class="eval-section-head">
          <div>
            <h3>Router &amp; SQL Eval (Phase B)</h3>
            <span class="subtitle">
              Tests if LangGraph picks the right route (DOCS / SQL / BOTH / WEB) and writes correct read-only SQL.
            </span>
          </div>
          <button
            class="primary-btn eval-run-btn"
            type="button"
            :disabled="isRunningRouterSql"
            @click="handleRunRouterSqlEval"
          >
            {{ isRunningRouterSql ? 'Running Router & SQL Eval…' : 'Run Router & SQL Eval (10 Qs)' }}
          </button>
        </div>

        <p v-if="routerSqlError" class="status-msg error">{{ routerSqlError }}</p>

        <template v-if="latestRouterSql">
          <div class="eval-cards">
            <div class="eval-card">
              <div class="eval-card-title">Router Accuracy</div>
              <div class="metric-row">
                <span>{{ latestRouterSql.question_count }} questions</span>
                <strong>{{ latestRouterSql.metrics.router_accuracy_pct }}%</strong>
              </div>
              <div class="bar-track">
                <div class="bar-fill accent" :style="{ width: `${latestRouterSql.metrics.router_accuracy_pct}%` }"></div>
              </div>
            </div>

            <div class="eval-card">
              <div class="eval-card-title">SQL Valid (Ran Safely)</div>
              <div class="metric-row">
                <span>{{ latestRouterSql.sql_question_count }} SQL queries</span>
                <strong>{{ latestRouterSql.metrics.sql_valid_pct }}%</strong>
              </div>
              <div class="bar-track">
                <div class="bar-fill purple" :style="{ width: `${latestRouterSql.metrics.sql_valid_pct}%` }"></div>
              </div>
            </div>

            <div class="eval-card">
              <div class="eval-card-title">SQL Correct Results</div>
              <div class="metric-row">
                <span>Expected values matched</span>
                <strong>{{ latestRouterSql.metrics.sql_correct_pct }}%</strong>
              </div>
              <div class="bar-track">
                <div class="bar-fill ok" :style="{ width: `${latestRouterSql.metrics.sql_correct_pct}%` }"></div>
              </div>
            </div>
          </div>

          <div class="eval-table-wrap">
            <table class="eval-table">
              <thead>
                <tr>
                  <th>Status</th>
                  <th>Expected → Actual</th>
                  <th>Question &amp; Generated SQL</th>
                  <th>SQL</th>
                  <th>Time</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in latestRouterSql.details" :key="row.id">
                  <td>
                    <span class="pill" :class="row.passed ? 'ok' : 'rejected'">
                      {{ row.passed ? 'PASS' : 'FAIL' }}
                    </span>
                  </td>
                  <td>
                    <span class="pill neutral">{{ row.expected_route.toUpperCase() }}</span>
                    →
                    <span class="pill" :class="row.route_ok ? 'ok' : 'rejected'">
                      {{ row.actual_route.toUpperCase() }}
                    </span>
                  </td>
                  <td>
                    <div class="eval-q">{{ row.question }}</div>
                    <pre v-if="row.sql_query" class="sql-code" style="margin-top: 0.35rem">{{ row.sql_query }}</pre>
                    <div v-if="row.sql_error" class="eval-reason">{{ row.sql_error }}</div>
                  </td>
                  <td>
                    <span v-if="row.sql_checked" class="pill" :class="row.sql_correct ? 'ok' : 'rejected'">
                      {{ row.sql_correct ? `OK (${row.sql_row_count})` : 'MISS' }}
                    </span>
                    <span v-else class="subtitle">—</span>
                  </td>
                  <td class="trace-ms">{{ row.latency_ms }} ms</td>
                </tr>
              </tbody>
            </table>
          </div>
        </template>
      </section>
    </section>
  </main>
</template>
