<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

const props = defineProps({
  open: {
    type: Boolean,
    default: false,
  },
  loading: {
    type: Boolean,
    default: false,
  },
  error: {
    type: String,
    default: '',
  },
  documentData: {
    type: Object,
    default: null,
  },
})

const emit = defineEmits(['close'])

// Toggle between inspecting individual chunks vs reading one combined view
const viewMode = ref('chunks')

const combinedText = computed(() => {
  const chunks = props.documentData?.chunks || []
  return chunks.map((c) => `--- Chunk #${c.chunk_index + 1} ---\n${c.text}`).join('\n\n')
})

function handleKeydown(event) {
  if (event.key === 'Escape' && props.open) {
    emit('close')
  }
}

onMounted(() => window.addEventListener('keydown', handleKeydown))
onBeforeUnmount(() => window.removeEventListener('keydown', handleKeydown))
</script>

<template>
  <div v-if="open" class="modal-backdrop" @click.self="emit('close')">
    <div class="modal-card" role="dialog" aria-modal="true">
      <header class="modal-header">
        <div>
          <h3>{{ documentData?.filename || 'Document Preview' }}</h3>
          <p v-if="documentData" class="subtitle">
            {{ documentData.chunk_count }} chunk{{ documentData.chunk_count === 1 ? '' : 's' }} stored in ChromaDB
          </p>
        </div>
        <div class="modal-actions">
          <div v-if="documentData && !loading" class="segmented">
            <button
              type="button"
              :class="{ active: viewMode === 'chunks' }"
              @click="viewMode = 'chunks'"
            >
              By Chunks
            </button>
            <button
              type="button"
              :class="{ active: viewMode === 'full' }"
              @click="viewMode = 'full'"
            >
              Combined Text
            </button>
          </div>
          <button class="secondary-btn" type="button" @click="emit('close')">Close</button>
        </div>
      </header>

      <div class="modal-body">
        <p v-if="loading" class="modal-state">Loading stored chunks from ChromaDB…</p>
        <p v-else-if="error" class="status-msg error">{{ error }}</p>

        <template v-else-if="documentData">
          <div v-if="documentData.image_url" class="image-preview-wrap">
            <img :src="documentData.image_url" :alt="documentData.filename" class="uploaded-image-preview" />
          </div>

          <div v-if="viewMode === 'chunks'" class="chunk-preview-list">
            <section
              v-for="chunk in documentData.chunks"
              :key="chunk.id"
              class="chunk-preview-card"
            >
              <div class="chunk-preview-header">
                <strong>Chunk #{{ chunk.chunk_index + 1 }}</strong>
                <span class="mini-badges">
                  <span class="pill neutral">{{ chunk.char_count }} chars</span>
                  <span v-if="chunk.embedding_model" class="pill accent">{{ chunk.embedding_model }}</span>
                </span>
              </div>
              <pre class="chunk-preview-text">{{ chunk.text }}</pre>
            </section>
          </div>

          <pre v-else class="combined-preview-text">{{ combinedText }}</pre>
        </template>
      </div>
    </div>
  </div>
</template>
