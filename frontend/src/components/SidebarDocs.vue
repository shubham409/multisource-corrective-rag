<script setup>
import { ref } from 'vue'

// Props come DOWN from the parent component (App.vue)
defineProps({
  documents: {
    type: Array,
    required: true,
  },
  isUploading: {
    type: Boolean,
    default: false,
  },
  health: {
    type: Object,
    default: null,
  },
  uploadMessage: {
    type: String,
    default: '',
  },
  uploadError: {
    type: String,
    default: '',
  },
})

// Events go UP to the parent component (App.vue)
const emit = defineEmits(['upload', 'delete', 'preview', 'refresh'])

const isDragging = ref(false)
const fileInput = ref(null)

function triggerFilePicker() {
  fileInput.value?.click()
}

function handleFileSelect(event) {
  const file = event.target.files?.[0]
  if (file) {
    emit('upload', file)
  }
  // Reset input so uploading the same file again still triggers @change
  event.target.value = ''
}

function handleDrop(event) {
  isDragging.value = false
  const file = event.dataTransfer?.files?.[0]
  if (file) {
    emit('upload', file)
  }
}

function formatDate(isoString) {
  if (!isoString) return ''
  try {
    return new Date(isoString).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return ''
  }
}
</script>

<template>
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-badge">R</div>
      <div>
        <h1>Gemini RAG</h1>
        <p class="subtitle">FastAPI + Vue 3 + Chroma</p>
      </div>
    </div>

    <div
      class="dropzone"
      :class="{ dragging: isDragging, disabled: isUploading }"
      @click="!isUploading && triggerFilePicker()"
      @dragover.prevent="isDragging = true"
      @dragleave.prevent="isDragging = false"
      @drop.prevent="handleDrop"
    >
      <input
        ref="fileInput"
        type="file"
        accept=".txt,.md,.png,.jpg,.jpeg,.webp"
        hidden
        @change="handleFileSelect"
      />
      <p class="dropzone-title">
        {{ isUploading ? 'Indexing file…' : 'Drop .txt, .md, or image' }}
      </p>
      <p class="dropzone-hint">
        {{ isUploading ? 'Extracting & creating Gemini embeddings' : 'Charts/tables supported (.png .jpg .webp, max 5 MB)' }}
      </p>
    </div>

    <p v-if="uploadMessage" class="status-msg success">{{ uploadMessage }}</p>
    <p v-if="uploadError" class="status-msg error">{{ uploadError }}</p>

    <div class="docs-header">
      <h2>Indexed Files ({{ documents.length }})</h2>
      <button class="text-btn" type="button" @click="emit('refresh')">Refresh</button>
    </div>

    <div v-if="documents.length === 0" class="empty-docs">
      No files indexed yet. Try uploading
      <code>backend/sample_docs/sample_notes.txt</code>!
    </div>

    <ul v-else class="doc-list">
      <li v-for="doc in documents" :key="doc.filename" class="doc-item">
        <button
          class="doc-meta doc-meta-btn"
          type="button"
          :title="`Preview text stored for ${doc.filename}`"
          @click="emit('preview', doc.filename)"
        >
          <span class="doc-name">
            {{ doc.filename }}
            <span class="pill" :class="doc.source_type === 'image' ? 'bm25' : 'neutral'">
              {{ doc.source_type === 'image' ? 'IMG' : 'TXT' }}
            </span>
          </span>
          <span class="doc-sub">
            {{ doc.chunk_count }} chunk{{ doc.chunk_count === 1 ? '' : 's' }}
            <template v-if="doc.uploaded_at"> · {{ formatDate(doc.uploaded_at) }}</template>
          </span>
        </button>
        <div class="doc-actions">
          <button
            class="icon-action-btn"
            type="button"
            title="Preview stored text"
            @click="emit('preview', doc.filename)"
          >
            View
          </button>
          <button
            class="delete-btn"
            type="button"
            title="Remove document"
            @click="emit('delete', doc.filename)"
          >
            ×
          </button>
        </div>
      </li>
    </ul>

    <div v-if="health" class="sidebar-footer">
      <div class="footer-row">
        <span class="dot" :class="health.api_key_configured ? 'online' : 'warn'"></span>
        <span>{{ health.api_key_configured ? 'Gemini key ready' : 'API key missing' }}</span>
      </div>
      <div class="footer-detail">LLM: <code>{{ health.model }}</code></div>
      <div class="footer-detail">Embed: <code>{{ health.embedding_model }}</code></div>
    </div>
  </aside>
</template>
