<script setup>
import { onMounted, ref } from 'vue'
import SidebarDocs from './components/SidebarDocs.vue'
import ChatPanel from './components/ChatPanel.vue'
import DocumentModal from './components/DocumentModal.vue'
import EvalPanel from './components/EvalPanel.vue'
import {
  askQuestionStream,
  checkHealth,
  deleteDocument,
  fetchDocumentChunks,
  fetchDocuments,
  uploadDocument,
} from './api.js'

const activeTab = ref('chat') // 'chat' | 'eval'
const health = ref(null)
const backendError = ref('')
const documents = ref([])
const messages = ref([])
const liveTrace = ref([])

const topK = ref(4)
const useHybrid = ref(true)
const useRerank = ref(true)
const useGrader = ref(true)
const useRouter = ref(true)
const useWebFallback = ref(true)

const isUploading = ref(false)
const uploadMessage = ref('')
const uploadError = ref('')
const isAsking = ref(false)

const previewOpen = ref(false)
const previewLoading = ref(false)
const previewError = ref('')
const previewData = ref(null)

let nextMsgId = 1

async function loadInitialData() {
  backendError.value = ''
  try {
    const [healthData, docsData] = await Promise.all([
      checkHealth(),
      fetchDocuments(),
    ])
    health.value = healthData
    documents.value = docsData
  } catch (err) {
    backendError.value = `Cannot reach FastAPI backend on port 8000 (${err.message}). Make sure uvicorn is running.`
  }
}

async function handleRefresh() {
  await loadInitialData()
}

async function handleUpload(file) {
  uploadMessage.value = ''
  uploadError.value = ''
  isUploading.value = true

  try {
    const result = await uploadDocument(file)
    uploadMessage.value = `Indexed "${result.filename}" into ${result.chunk_count} chunks.`
    documents.value = await fetchDocuments()
  } catch (err) {
    uploadError.value = err.message
  } finally {
    isUploading.value = false
  }
}

async function handlePreview(filename) {
  previewOpen.value = true
  previewLoading.value = true
  previewError.value = ''
  previewData.value = null

  try {
    previewData.value = await fetchDocumentChunks(filename)
  } catch (err) {
    previewError.value = err.message
  } finally {
    previewLoading.value = false
  }
}

function handleClosePreview() {
  previewOpen.value = false
}

async function handleDelete(filename) {
  uploadMessage.value = ''
  uploadError.value = ''
  try {
    await deleteDocument(filename)
    uploadMessage.value = `Removed "${filename}".`
    documents.value = await fetchDocuments()
  } catch (err) {
    uploadError.value = err.message
  }
}

async function handleAsk(question) {
  messages.value.push({
    id: nextMsgId++,
    role: 'user',
    text: question,
  })

  isAsking.value = true
  liveTrace.value = []

  try {
    let finalPayload = null

    await askQuestionStream(
      question,
      {
        topK: topK.value,
        useHybrid: useHybrid.value,
        useRerank: useRerank.value,
        useGrader: useGrader.value,
        useRouter: useRouter.value,
        useWebFallback: useWebFallback.value,
      },
      (event) => {
        if (event.type === 'step' && event.step) {
          liveTrace.value = [...liveTrace.value, event.step]
        } else if (event.type === 'final' && event.data) {
          finalPayload = event.data
        }
      },
    )

    if (finalPayload) {
      messages.value.push({
        id: nextMsgId++,
        role: 'assistant',
        text: finalPayload.answer,
        sources: finalPayload.sources || [],
        trace: finalPayload.trace || [...liveTrace.value],
      })
    }
  } catch (err) {
    messages.value.push({
      id: nextMsgId++,
      role: 'assistant',
      text: err.message,
      isError: true,
      sources: [],
      trace: [...liveTrace.value],
    })
  } finally {
    isAsking.value = false
    liveTrace.value = []
  }
}

function handleClearChat() {
  messages.value = []
}

onMounted(loadInitialData)
</script>

<template>
  <div class="app-shell">
    <SidebarDocs
      :documents="documents"
      :is-uploading="isUploading"
      :health="health"
      :upload-message="uploadMessage"
      :upload-error="uploadError"
      @upload="handleUpload"
      @delete="handleDelete"
      @preview="handlePreview"
      @refresh="handleRefresh"
    />

    <div class="main-column">
      <div v-if="backendError" class="banner error">
        {{ backendError }}
      </div>
      <div v-else-if="health && !health.api_key_configured" class="banner warn">
        Add your Gemini API key in <code>backend/.env</code> (copy from
        <code>backend/.env.example</code>) and restart the FastAPI server before uploading or asking.
      </div>

      <nav class="top-tabs">
        <button
          type="button"
          class="tab-btn"
          :class="{ active: activeTab === 'chat' }"
          @click="activeTab = 'chat'"
        >
          Chat &amp; Live Trace
        </button>
        <button
          type="button"
          class="tab-btn"
          :class="{ active: activeTab === 'eval' }"
          @click="activeTab = 'eval'"
        >
          Eval Dashboard
        </button>
      </nav>

      <ChatPanel
        v-show="activeTab === 'chat'"
        :messages="messages"
        :live-trace="liveTrace"
        :is-asking="isAsking"
        v-model:top-k="topK"
        v-model:use-hybrid="useHybrid"
        v-model:use-rerank="useRerank"
        v-model:use-grader="useGrader"
        v-model:use-router="useRouter"
        v-model:use-web-fallback="useWebFallback"
        :has-documents="documents.length > 0"
        @ask="handleAsk"
        @clear="handleClearChat"
      />

      <EvalPanel v-if="activeTab === 'eval'" />
    </div>

    <DocumentModal
      :open="previewOpen"
      :loading="previewLoading"
      :error="previewError"
      :document-data="previewData"
      @close="handleClosePreview"
    />
  </div>
</template>
