export type PlateScanDto = {
  scanId: number
  plate: string
  confidence: number
  imagePath?: string | null
  cropImagePath?: string | null
  scanTime: string
  note?: string | null
  createdAt?: string
}

export type PlateScanStats = {
  totalScans: number
  todayScans: number
  averageConfidence: number
}

export type SegmentedCharacter = {
  position: number
  order?: number
  row?: number
  col_in_row?: number
  char: string
  confidence: number
  raw_char?: string
  raw_confidence?: number
  constrained?: boolean
  bbox?: number[]
  det_confidence?: number
  crop_jpeg_b64?: string
}

export type CharAlgorithmMetrics = {
  accuracy?: number
  precision_macro?: number
  recall_macro?: number
  f1_macro?: number
  ms_per_char?: number
  train_seconds?: number
}

export type CharAlgorithmComparisonReport = {
  feature_extractor?: string
  evaluation_source?: string
  num_classes?: number
  classes?: string[]
  train_samples?: number
  test_samples?: number
  speed_benchmark?: { scope: string; samples: number; batch_size: number }
  winner?: string
  algorithms?: Record<string, CharAlgorithmMetrics>
}

export type ModelCharPrediction = {
  position: number
  order?: number
  row?: number
  char: string
  confidence: number
  raw_char?: string
  raw_confidence?: number
  constrained?: boolean
}

export type ParallelModelPrediction = {
  key: string
  label: string
  is_winner?: boolean
  plate: string
  valid?: boolean
  confidence: number
  live_ms_per_char?: number
  total_ms?: number
  accuracy?: number | null
  f1_macro?: number | null
  ms_per_char?: number | null
  characters: ModelCharPrediction[]
}

export type PlatePreview = {
  status?: string
  plate?: string
  valid?: boolean
  confidence?: number
  engine?: string
  message?: string
  line_count?: number
  characters?: SegmentedCharacter[]
  model_predictions?: ParallelModelPrediction[]
  char_algorithm_comparison?: CharAlgorithmComparisonReport | null
  char_annotated_jpeg_b64?: string
  crop_jpeg_b64?: string
  annotated_jpeg_b64?: string
  bbox?: number[]
  [key: string]: unknown
}

export type ScanResult = {
  status: string
  plate?: string
  valid?: boolean
  confidence?: number
  engine?: string
  message?: string
  line_count?: number
  characters?: SegmentedCharacter[]
  model_predictions?: ParallelModelPrediction[]
  char_annotated_jpeg_b64?: string
  bbox?: number[]
  crop_jpeg_b64?: string
  annotated_jpeg_b64?: string
  image_path?: string
  crop_path?: string
  database_saved?: boolean
  database_message?: string | null
  char_algorithm_comparison?: CharAlgorithmComparisonReport | null
  [key: string]: unknown
}

async function readResponse<T>(response: Response): Promise<T> {
  const text = await response.text()
  let body: unknown = {}
  if (text) {
    try { body = JSON.parse(text) } catch { body = { message: text } }
  }
  if (!response.ok) {
    const data = body as { message?: string; title?: string }
    throw new Error(data.message || data.title || ('Yêu cầu thất bại (HTTP ' + response.status + ').'))
  }
  return body as T
}

export async function fetchPlateScans(search?: string): Promise<PlateScanDto[]> {
  const url = search
    ? '/backend-api/PlateScans?search=' + encodeURIComponent(search)
    : '/backend-api/PlateScans'
  const response = await fetch(url, { headers: { Accept: 'application/json' } })
  const result = await readResponse<unknown>(response)
  if (!Array.isArray(result)) throw new Error('Dữ liệu từ backend không đúng định dạng.')
  return result as PlateScanDto[]
}

export async function fetchPlateScanStats(): Promise<PlateScanStats> {
  const response = await fetch('/backend-api/PlateScans/stats', { headers: { Accept: 'application/json' } })
  return readResponse<PlateScanStats>(response)
}

export async function deletePlateScan(id: number): Promise<void> {
  const response = await fetch('/backend-api/PlateScans/' + id, {
    method: 'DELETE',
    headers: { Accept: 'application/json' },
  })
  await readResponse<unknown>(response)
}

export async function scanPlate(image: Blob): Promise<ScanResult> {
  const form = new FormData()
  form.append('image', image, 'plate-upload.jpg')
  const response = await fetch('/python-api/scan-plate', { method: 'POST', body: form })
  return readResponse<ScanResult>(response)
}

export async function previewPlate(image: Blob): Promise<PlatePreview> {
  const form = new FormData()
  form.append('image', image, 'camera-frame.jpg')
  const response = await fetch('/python-api/preview-plate', { method: 'POST', body: form })
  return readResponse<PlatePreview>(response)
}
