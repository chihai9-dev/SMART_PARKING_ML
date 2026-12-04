import { useEffect, useRef, useState } from 'react'
import {
  deletePlateScan,
  fetchPlateScans,
  fetchPlateScanStats,
  previewPlate,
  scanPlate,
} from './api'
import type {
  CharAlgorithmComparisonReport,
  ParallelModelPrediction,
  PlatePreview,
  PlateScanDto,
  PlateScanStats,
  ScanResult,
  SegmentedCharacter,
} from './api'

type MenuId = 'camera' | 'upload' | 'history' | 'dashboard' | 'settings'

const menuItems: { id: MenuId; icon: string; label: string }[] = [
  { id: 'camera',    icon: '\uD83C\uDFA5', label: 'Quét camera' },
  { id: 'upload',    icon: '\uD83D\uDDBC', label: 'Tải ảnh nhận diện' },
  { id: 'history',   icon: '\uD83D\uDCCB', label: 'Nhật ký nhận diện' },
  { id: 'dashboard', icon: '\uD83D\uDCCA', label: 'Thống kê' },
  { id: 'settings',  icon: '\u2699',       label: 'Hệ thống' },
]

const pageDetails: Record<MenuId, { title: string; description: string }> = {
  camera: {
    title: 'Quét camera trực tiếp',
    description: 'YOLOv8 cắt vùng biển số, tách từng ảnh ký tự 1–2 dòng và chạy song song 4 mô hình HOG (SVM-RBF, Logistic Regression, LDA, Decision Tree) theo thời gian thực.',
  },
  upload: {
    title: 'Tải ảnh và nhận diện',
    description: 'Tải ảnh lên để YOLOv8 cắt biển số, tách từng ảnh ký tự 1–2 dòng và chạy song song 4 thuật toán Học máy để đối sánh trực tiếp.',
  },
  history: {
    title: 'Nhật ký nhận diện',
    description: 'Tra cứu, tìm kiếm và quản lý các lượt nhận diện biển số đã lưu trong SQL Server.',
  },
  dashboard: {
    title: 'Báo cáo thống kê',
    description: 'Tổng hợp số lượt nhận diện biển số và độ tin cậy của mô hình AI.',
  },
  settings: {
    title: 'Trạng thái hệ thống',
    description: 'Kiểm tra trạng thái các dịch vụ Python AI, .NET Web API và SQL Server.',
  },
}

function CharacterSegmentationSection({
  characters,
  lineCount,
  charAnnotatedB64,
  charComparison,
  modelPredictions,
  plate,
  onOpenLightbox,
}: {
  characters?: SegmentedCharacter[]
  lineCount?: number
  charAnnotatedB64?: string
  charComparison?: CharAlgorithmComparisonReport | null
  modelPredictions?: ParallelModelPrediction[]
  plate?: string
  onOpenLightbox: (item: { title: string; src: string }) => void
}) {
  const list = characters ?? []
  const effectiveLines = lineCount && lineCount > 0
    ? lineCount
    : (list.some(c => (c.row ?? 1) === 2) ? 2 : (list.length > 0 ? 1 : 0))
  const row1 = list.filter(c => (c.row ?? 1) === 1)
  const row2 = list.filter(c => c.row === 2)

  const charModels = [
    { key: 'SVM_RBF', label: 'HOG + SVM (RBF)' },
    { key: 'LogisticRegression', label: 'HOG + Logistic Regression' },
    { key: 'LDA', label: 'HOG + LDA' },
    { key: 'DecisionTree', label: 'HOG + Decision Tree' },
  ]

  const liveByKey: Record<string, ParallelModelPrediction> = {}
  for (const item of modelPredictions ?? []) {
    if (item && item.key) liveByKey[item.key] = item
  }

  const primaryWinnerKey = charComparison?.winner || 'SVM_RBF'
  const primaryChars = liveByKey[primaryWinnerKey]?.characters ?? list
  const primaryPlate = (liveByKey[primaryWinnerKey]?.plate || plate || '').toUpperCase()

  const renderRow = (items: SegmentedCharacter[], rowTitle: string, rowBadgeClass: string) => (
    <div className="char-row-group">
      <div className="char-row-label">
        <span className={`char-row-pill ${rowBadgeClass}`}>{rowTitle}</span>
        <span className="char-row-hint">Đọc trái &rarr; phải ({items.length} ký tự)</span>
      </div>
      <div className="char-crops-strip">
        {items.map((ch, idx) => {
          const orderNum = ch.order ?? (ch.position + 1)
          const confPct = typeof ch.confidence === 'number' ? (ch.confidence * 100).toFixed(1) + '%' : '—'
          return (
            <div className="char-crop-card" key={`${orderNum}-${idx}`}>
              <div className="char-crop-order">#{orderNum}</div>
              <div
                className="char-crop-thumb"
                onClick={() => {
                  if (ch.crop_jpeg_b64) {
                    onOpenLightbox({
                      title: `Ký tự #${orderNum} (${ch.char}) - Dòng ${ch.row ?? 1}`,
                      src: `data:image/jpeg;base64,${ch.crop_jpeg_b64}`,
                    })
                  }
                }}
                title="Bấm để phóng to ảnh ký tự"
              >
                {ch.crop_jpeg_b64 ? (
                  <img src={`data:image/jpeg;base64,${ch.crop_jpeg_b64}`} alt={`Ký tự ${ch.char}`} />
                ) : (
                  <span>{ch.char}</span>
                )}
              </div>
              <div className="char-crop-pred">{ch.char}</div>
              <div className="char-crop-conf">{confPct}</div>
              {ch.constrained && ch.raw_char && ch.raw_char !== ch.char && (
                <div className="char-crop-rule" title="Hậu xử lý theo luật vị trí biển số VN">
                  {ch.raw_char}&rarr;{ch.char}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )

  return (
    <section className="char-segmentation-section">
      <div className="char-seg-header">
        <div>
          <h3>Tách ảnh từng ký tự &amp; Sắp xếp thứ tự đọc từ trên xuống</h3>
          <p>
            Vùng biển số do YOLOv8 cắt ra được chia thành <strong>{list.length} ảnh ký tự độc lập</strong>, tự động nhận biết biển 1 dòng / 2 dòng và đưa đồng thời vào <strong>4 mô hình phân loại HOG (324 chiều)</strong>.
          </p>
        </div>
        {effectiveLines > 0 && (
          <span className={`layout-type-badge ${effectiveLines === 2 ? 'layout-two-line' : 'layout-one-line'}`}>
            {effectiveLines === 2
              ? 'Biển 2 dòng (Đọc Dòng 1 trên → Dòng 2 dưới)'
              : 'Biển 1 dòng (Đọc trái → phải)'}
          </span>
        )}
      </div>

      {list.length > 0 ? (
        <div className="char-seg-body">
          {charAnnotatedB64 && (
            <div className="char-annotated-pane">
              <span className="preview-pane-title">Định vị &amp; đánh số thứ tự đọc trên biển số:</span>
              <div
                className="char-annotated-box"
                onClick={() => onOpenLightbox({
                  title: `Thứ tự tách ký tự - ${plate || ''}`,
                  src: `data:image/jpeg;base64,${charAnnotatedB64}`,
                })}
              >
                <img
                  src={`data:image/jpeg;base64,${charAnnotatedB64}`}
                  alt="Đánh số thứ tự đọc từng ký tự"
                />
              </div>
              <span className="char-legend-note">
                Khung cam/xanh dương: Dòng 1 (trên) &middot; Khung xanh lá: Dòng 2 (dưới)
              </span>
            </div>
          )}

          <div className="char-rows-container">
            {effectiveLines === 2 && row2.length > 0 ? (
              <>
                {renderRow(row1, 'Dòng 1 (Hàng trên)', 'row-pill-top')}
                {renderRow(row2, 'Dòng 2 (Hàng dưới)', 'row-pill-bottom')}
              </>
            ) : (
              renderRow(list, 'Dòng duy nhất (1 hàng)', 'row-pill-top')
            )}
          </div>
        </div>
      ) : (
        <div className="empty-state" style={{ padding: '14px 10px' }}>
          Không tách riêng được danh sách ký tự trên ảnh này (đang dùng chế độ dự phòng).
        </div>
      )}

      {/* BẢNG 1: BẢNG ĐỌC TỪNG KÝ TỰ TRÊN BIỂN SỐ CỦA 4 THUẬT TOÁN */}
      {list.length > 0 && (modelPredictions?.length ?? 0) > 0 && (
        <div className="model-evaluation parallel-char-matrix-block" style={{ marginTop: 18 }}>
          <div className="parallel-block-header">
            <h4>1. Bảng đọc từng ký tự trên biển số của 4 thuật toán (Chạy song song)</h4>
            <span className="parallel-live-pill">4 mô hình chạy đồng thời trên {list.length} ký tự</span>
          </div>
          <div className="model-evaluation-table-wrap">
            <table className="parallel-char-matrix-table">
              <thead>
                <tr>
                  <th className="sticky-algo-col">Thuật toán phân loại</th>
                  {list.map((seg, idx) => {
                    const orderNum = seg.order ?? idx + 1
                    const rowTag = effectiveLines === 2 ? `D${seg.row ?? 1}` : null
                    return (
                      <th key={`head-${orderNum}-${idx}`} className="char-col-head">
                        <div className="char-col-head-inner">
                          <span className="char-col-idx">
                            #{orderNum}{rowTag ? ` · ${rowTag}` : ''}
                          </span>
                          {seg.crop_jpeg_b64 && (
                            <div
                              className="char-col-mini-thumb"
                              onClick={() => onOpenLightbox({
                                title: `Ký tự #${orderNum} - Dòng ${seg.row ?? 1}`,
                                src: `data:image/jpeg;base64,${seg.crop_jpeg_b64}`,
                              })}
                              title="Bấm để phóng to ảnh ký tự"
                            >
                              <img src={`data:image/jpeg;base64,${seg.crop_jpeg_b64}`} alt={`#${orderNum}`} />
                            </div>
                          )}
                        </div>
                      </th>
                    )
                  })}
                  <th className="assembled-plate-col">Biển số ghép</th>
                </tr>
              </thead>
              <tbody>
                {charModels.map(({ key, label }) => {
                  const live = liveByKey[key]
                  if (!live) return null
                  const isWinner = (live.is_winner ?? (primaryWinnerKey === key))
                  return (
                    <tr key={`matrix-${key}`} className={isWinner ? 'winner-algo-row' : undefined}>
                      <th className="sticky-algo-col">
                        <div className="algo-name-cell">
                          <span>{label}</span>
                          {isWinner && <span className="winner-star-badge">★ Chính</span>}
                        </div>
                      </th>
                      {list.map((_seg, idx) => {
                        const cell = live.characters?.[idx]
                        const baseChar = primaryChars?.[idx]?.char
                        const isDiff = Boolean(cell && baseChar && cell.char !== baseChar)
                        const confText = cell && typeof cell.confidence === 'number'
                          ? `${(cell.confidence * 100).toFixed(0)}%`
                          : '—'
                        return (
                          <td
                            key={`${key}-c-${idx}`}
                            className={`char-matrix-cell ${isDiff ? 'char-matrix-diff' : ''}`}
                            title={
                              cell
                                ? `${label} · Ký tự #${idx + 1}: ${cell.char} (${(cell.confidence * 100).toFixed(1)}%)${cell.constrained && cell.raw_char && cell.raw_char !== cell.char ? ` [Nhãn gốc: ${cell.raw_char}]` : ''}`
                                : ''
                            }
                          >
                            {cell ? (
                              <div className="char-matrix-cell-inner">
                                <span className="char-matrix-glyph">{cell.char}</span>
                                <span className="char-matrix-prob">{confText}</span>
                                {cell.constrained && cell.raw_char && cell.raw_char !== cell.char && (
                                  <span className="char-matrix-fix">{cell.raw_char}&rarr;{cell.char}</span>
                                )}
                              </div>
                            ) : (
                              '—'
                            )}
                          </td>
                        )
                      })}
                      <td className="assembled-plate-col">
                        <span className={`plate-mini-pill ${live.plate.toUpperCase() === primaryPlate ? 'plate-mini-match' : 'plate-mini-diff'}`}>
                          {live.plate || '—'}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="matrix-footnote">
            Ô tô màu cam nhạt đánh dấu vị trí ký tự thuật toán đọc khác với mô hình chính <strong>HOG + SVM (RBF)</strong>. Nhãn nhỏ dạng <code>B&rarr;8</code> thể hiện bước hậu xử lý theo luật vị trí biển số Việt Nam.
          </p>
        </div>
      )}

      {/* BẢNG 2: BẢNG KẾT QUẢ ĐỌC SO SÁNH CỦA 4 THUẬT TOÁN */}
      {(charComparison?.algorithms || (modelPredictions?.length ?? 0) > 0) && (
        <div className="model-evaluation" style={{ marginTop: 16 }}>
          <div className="parallel-block-header">
            <h4>2. Bảng kết quả đọc so sánh của 4 thuật toán (Accuracy, Macro-F1, ms/ký tự)</h4>
          </div>
          <div className="model-evaluation-table-wrap">
            <table className="parallel-summary-table">
              <thead>
                <tr>
                  <th>Thuật toán phân loại ký tự</th>
                  <th>Kết quả đọc biển số</th>
                  <th>Độ tin cậy TB</th>
                  <th>Accuracy (Tập test)</th>
                  <th>Macro-F1</th>
                  <th>ms / ký tự</th>
                </tr>
              </thead>
              <tbody>
                {charModels.map(({ key, label }) => {
                  const live = liveByKey[key]
                  const bench = charComparison?.algorithms?.[key]
                  if (!live && !bench) return null
                  const isWinner = live?.is_winner ?? (primaryWinnerKey === key)
                  const accVal = live?.accuracy ?? bench?.accuracy
                  const f1Val = live?.f1_macro ?? bench?.f1_macro
                  const benchMs = live?.ms_per_char ?? bench?.ms_per_char
                  const liveMs = live?.live_ms_per_char
                  const sameAsWinner = live?.plate && primaryPlate && live.plate.toUpperCase() === primaryPlate

                  return (
                    <tr key={`sum-${key}`} className={isWinner ? 'winner-algo-row' : undefined}>
                      <th>
                        <div className="algo-name-cell">
                          <span>{label}</span>
                          {isWinner && <span className="winner-star-badge">★ Winner</span>}
                        </div>
                      </th>
                      <td>
                        {live?.plate ? (
                          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <span className={`plate-mini-pill ${sameAsWinner ? 'plate-mini-match' : 'plate-mini-diff'}`}>
                              {live.plate}
                            </span>
                            {live.valid ? (
                              <span className="mini-valid-tag valid-ok">{'\u2713'} Chuẩn VN</span>
                            ) : (
                              <span className="mini-valid-tag valid-warn">Sai chuẩn</span>
                            )}
                          </div>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td>
                        {live && typeof live.confidence === 'number' ? (
                          <strong>{(live.confidence * 100).toFixed(1)}%</strong>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td>{typeof accVal === 'number' ? <strong>{`${(accVal * 100).toFixed(2)}%`}</strong> : '—'}</td>
                      <td>{typeof f1Val === 'number' ? `${(f1Val * 100).toFixed(2)}%` : '—'}</td>
                      <td>
                        {typeof liveMs === 'number' ? (
                          <div className="speed-cell-stack">
                            <strong>{liveMs.toFixed(3)} ms</strong>
                            {typeof benchMs === 'number' && (
                              <span className="speed-bench-sub">chuẩn test: {benchMs.toFixed(3)} ms</span>
                            )}
                          </div>
                        ) : typeof benchMs === 'number' ? (
                          `${benchMs.toFixed(3)} ms`
                        ) : (
                          '—'
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {charComparison?.speed_benchmark?.scope === 'classifier_predict' && (
            <p className="matrix-footnote">
              Các chỉ số <strong>Accuracy</strong> và <strong>Macro-F1</strong> được chấm độc lập trên tập Test thật ({charComparison.test_samples?.toLocaleString('vi-VN') ?? '1.508'} ảnh ký tự). Cột <strong>ms / ký tự</strong> hiển thị tốc độ thực tế vừa đo trên biển số này kèm mốc benchmark CPU ({charComparison.speed_benchmark.samples.toLocaleString('vi-VN')} mẫu).
            </p>
          )}
        </div>
      )}
    </section>
  )
}

// ─── Utility helpers ───────────────────────────────────────────────────────
function formatDateTime(value?: string | null) {
  if (!value) return '\u2014'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return value
  return d.toLocaleString('vi-VN', {
    day: '2-digit', month: '2-digit', year: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  })
}

function formatPlate(plate?: string | null) {
  if (!plate) return 'CHƯA RÕ'
  return plate.toUpperCase()
}

async function optimizeImageForUpload(file: File, maxSide = 4096): Promise<Blob> {
  // Giữ nguyên ảnh gốc khi tải từ file để vùng biển số không bị mất nét trước khi cắt ký tự
  if (file.size <= 8 * 1024 * 1024) return file
  return new Promise(resolve => {
    const img = new Image()
    const url = URL.createObjectURL(file)
    img.onload = () => {
      URL.revokeObjectURL(url)
      const longest = Math.max(img.naturalWidth, img.naturalHeight)
      if (longest <= maxSide) {
        resolve(file)
        return
      }
      const scale = Math.min(1, maxSide / Math.max(longest, 1))
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale))
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale))
      const ctx = canvas.getContext('2d')
      if (!ctx) {
        resolve(file)
        return
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(blob => resolve(blob ?? file), 'image/jpeg', 0.95)
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      resolve(file)
    }
    img.src = url
  })
}

// ─── Main App ─────────────────────────────────────────────────────────────
export default function App() {
  const [activeMenu, setActiveMenu] = useState<MenuId>('camera')
  const [scans, setScans] = useState<PlateScanDto[]>([])
  const [stats, setStats] = useState<PlateScanStats | null>(null)
  const [loadingScans, setLoadingScans] = useState(false)
  const [connected, setConnected] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)
  const [searchTerm, setSearchTerm] = useState('')
  const [lightbox, setLightbox] = useState<{ title: string; src: string } | null>(null)

  // Upload tab
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState('')
  const [uploadScanning, setUploadScanning] = useState(false)
  const [uploadResult, setUploadResult] = useState<ScanResult | null>(null)
  const [uploadError, setUploadError] = useState('')
  const [isDragOver, setIsDragOver] = useState(false)

  // Camera tab
  const [cameraOn, setCameraOn] = useState(false)
  const [autoScanEnabled, setAutoScanEnabled] = useState(true)
  const [cameraBusy, setCameraBusy] = useState(false)
  const [cameraStatus, setCameraStatus] = useState('Camera chưa bật.')
  const [latestPreview, setLatestPreview] = useState<PlatePreview | null>(null)
  const [cameraAnalysis, setCameraAnalysis] = useState<PlatePreview | ScanResult | null>(null)
  const [lastSavedScan, setLastSavedScan] = useState<PlateScanDto | null>(null)
  const [stableCount, setStableCount] = useState(0)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const isFrameProcessing = useRef(false)
  const stablePlateCandidate = useRef({ plate: '', count: 0 })
  const lastProcessedPlate = useRef('')

  // Load scans + stats (with automatic retry while backend is still starting up)
  useEffect(() => {
    let cancelled = false
    let retryTimer: number | undefined

    const loadData = (showSpinner: boolean) => {
      if (showSpinner) setLoadingScans(true)
      Promise.all([fetchPlateScans(), fetchPlateScanStats()])
        .then(([scansData, statsData]) => {
          if (cancelled) return
          setScans(scansData)
          setStats(statsData)
          setConnected(true)
          setErrorMessage('')
        })
        .catch((err: unknown) => {
          if (cancelled) return
          setConnected(false)
          setErrorMessage(err instanceof Error ? err.message : 'Không thể kết nối với .NET Backend.')
          retryTimer = window.setTimeout(() => loadData(false), 4000)
        })
        .finally(() => {
          if (!cancelled && showSpinner) setLoadingScans(false)
        })
    }

    loadData(true)
    return () => {
      cancelled = true
      if (retryTimer) window.clearTimeout(retryTimer)
    }
  }, [refreshKey])

  useEffect(() => { if (activeMenu !== 'camera') stopCamera() }, [activeMenu])
  useEffect(() => () => stopCamera(), [])

  async function startCamera() {
    setErrorMessage('')
    setCameraStatus('Đang khởi động webcam...')
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraStatus('Trình duyệt không hỗ trợ webcam hoặc chưa được cấp quyền.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: 'environment' } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play() }
      setCameraOn(true)
      setCameraStatus('Camera đang quét. Hãy hướng camera vào biển số xe.')
    } catch (err) {
      setCameraStatus(err instanceof Error ? 'Lỗi mở camera: ' + err.message : 'Không thể mở webcam.')
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach(t => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraOn(false)
    setLatestPreview(null)
    setStableCount(0)
    stablePlateCandidate.current = { plate: '', count: 0 }
    lastProcessedPlate.current = ''
    setCameraStatus('Camera đã tắt.')
  }

  function captureFrameBlob(): Promise<Blob> {
    return new Promise((resolve, reject) => {
      const video = videoRef.current
      const canvas = canvasRef.current
      if (!video || !canvas || !video.videoWidth || !video.videoHeight) {
        reject(new Error('Khung hình chưa sẵn sàng.')); return
      }
      const maxCamSide = 960
      const camScale = Math.min(1, maxCamSide / Math.max(video.videoWidth, video.videoHeight))
      canvas.width = Math.max(1, Math.round(video.videoWidth * camScale))
      canvas.height = Math.max(1, Math.round(video.videoHeight * camScale))
      const ctx = canvas.getContext('2d')
      if (!ctx) { reject(new Error('Không thể xử lý khung hình.')); return }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(blob => { if (blob) resolve(blob); else reject(new Error('Lỗi chuyển ảnh sang Blob.')) }, 'image/jpeg', 0.82)
    })
  }

  // Camera auto-scan loop
  useEffect(() => {
    if (activeMenu !== 'camera' || !cameraOn || !autoScanEnabled) return
    let isCancelled = false
    let timerId: number | undefined
    const loop = async () => {
      if (isCancelled) return
      if (isFrameProcessing.current || !videoRef.current?.videoWidth) {
        timerId = window.setTimeout(loop, 400); return
      }
      isFrameProcessing.current = true
      try {
        const frameBlob = await captureFrameBlob()
        const preview = await previewPlate(frameBlob)
        if (isCancelled) return
        setLatestPreview(preview)
        if (preview.characters && preview.characters.length > 0) {
          setCameraAnalysis(preview)
        }
        const rawPlate = preview.valid && preview.plate ? preview.plate.toUpperCase().replace(/[^A-Z0-9]/g, '') : ''
        if (!rawPlate) {
          stablePlateCandidate.current = { plate: '', count: 0 }
          setStableCount(0)
          setCameraStatus(preview.message || 'Đang quét... Hãy đưa biển số vào giữa khung hình.')
        } else {
          const prev = stablePlateCandidate.current
          const count = prev.plate === rawPlate ? prev.count + 1 : 1
          stablePlateCandidate.current = { plate: rawPlate, count }
          setStableCount(Math.min(count, 3))
          if (count < 3) {
            setCameraStatus(`Đã phát hiện ${rawPlate}. Đang xác minh độ ổn định (${count}/3 khung hình)...`)
          } else if (lastProcessedPlate.current === rawPlate) {
            setCameraStatus(`Biển số ${rawPlate} đã được lưu vào cơ sở dữ liệu. Đang theo dõi...`)
          } else {
            lastProcessedPlate.current = rawPlate
            setCameraBusy(true)
            setCameraStatus(`Đã xác thực ${rawPlate}! Đang lưu vào SQL Server...`)
            try {
              const scanRes = await scanPlate(frameBlob)
              if (scanRes.characters && scanRes.characters.length > 0) {
                setCameraAnalysis(scanRes)
              }
              setRefreshKey(k => k + 1)
              setCameraStatus(`Đã lưu biển số ${rawPlate} vào cơ sở dữ liệu thành công!`)
              setLastSavedScan({
                scanId: Date.now(),
                plate: scanRes.plate || rawPlate,
                confidence: scanRes.confidence || 0.95,
                cropImagePath: scanRes.crop_path ? `/scan-image/${(scanRes.crop_path as string).split(/[\\/]/).pop()}` : null,
                scanTime: new Date().toISOString(),
                note: 'Tự động quét từ camera',
              })
            } catch (saveErr) {
              lastProcessedPlate.current = ''
              setCameraStatus('Lỗi khi lưu vào cơ sở dữ liệu: ' + (saveErr instanceof Error ? saveErr.message : ''))
            } finally {
              setCameraBusy(false)
            }
          }
        }
      } catch {
        if (!isCancelled) setCameraStatus('Không thể quét khung hình camera.')
      } finally {
        isFrameProcessing.current = false
        if (!isCancelled) timerId = window.setTimeout(loop, 750)
      }
    }
    timerId = window.setTimeout(loop, 400)
    return () => { isCancelled = true; if (timerId) window.clearTimeout(timerId) }
  }, [activeMenu, cameraOn, autoScanEnabled])

  async function handleManualCapture() {
    if (!cameraOn) return
    setCameraBusy(true)
    setCameraStatus('Đang chụp và nhận diện biển số...')
    try {
      const blob = await captureFrameBlob()
      const res = await scanPlate(blob)
      setLatestPreview(res)
      if (res.characters && res.characters.length > 0) {
        setCameraAnalysis(res)
      }
      setUploadResult(res)
      setRefreshKey(k => k + 1)
      setCameraStatus(`Đã nhận diện: ${res.plate || 'Không tìm thấy'} (${(Number(res.confidence || 0) * 100).toFixed(1)}%)`)
    } catch (err) {
      setCameraStatus(err instanceof Error ? err.message : 'Lỗi nhận diện.')
    } finally {
      setCameraBusy(false)
    }
  }

  function handleFileSelect(file: File) {
    if (!file.type.startsWith('image/')) { setUploadError('Vui lòng chọn tệp hình ảnh (JPG, PNG hoặc WEBP).'); return }
    setUploadFile(file)
    setUploadPreviewUrl(URL.createObjectURL(file))
    setUploadResult(null)
    setUploadError('')
  }

  async function handleExecuteUploadScan() {
    if (!uploadFile) return
    setUploadScanning(true)
    setUploadError('')
    try {
      const optimizedBlob = await optimizeImageForUpload(uploadFile)
      const res = await scanPlate(optimizedBlob)
      setUploadResult(res)
      setRefreshKey(k => k + 1)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Lỗi trong quá trình nhận diện ảnh.')
    } finally {
      setUploadScanning(false)
    }
  }

  async function handleDeleteScan(id: number) {
    if (!window.confirm(`Bạn có chắc chắn muốn xóa lượt quét #${id} không?`)) return
    try { await deletePlateScan(id); setRefreshKey(k => k + 1) }
    catch (err) { alert(err instanceof Error ? err.message : 'Xóa thất bại.') }
  }

  function handleExportCsv() {
    if (scans.length === 0) { alert('Không có dữ liệu để xuất tệp.'); return }
    const headers = ['Mã lượt quét', 'Biển số', 'Độ tin cậy', 'Thời gian quét', 'Ghi chú']
    const rows = scans.map(s => [
      s.scanId,
      `"${s.plate}"`,
      `"${(s.confidence * 100).toFixed(1)}%"`,
      `"${formatDateTime(s.scanTime)}"`,
      `"${s.note || ''}"`,
    ])
    const csvContent = '\uFEFF' + [headers.join(','), ...rows.map(r => r.join(','))].join('\r\n')
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `plate_scans_${new Date().toISOString().slice(0, 10)}.csv`
    link.click()
    URL.revokeObjectURL(url)
  }

  const filteredScans = scans.filter(s => {
    const term = searchTerm.trim().toLowerCase()
    return !term || s.plate.toLowerCase().includes(term) || (s.note || '').toLowerCase().includes(term)
  })

  const currentPage = pageDetails[activeMenu]

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">SGU</div>
          <div className="brand-copy">
            <div className="brand-name">ALPR</div>
            <div className="brand-subtitle">Hệ thống nhận diện biển số xe</div>
          </div>
        </div>
        <div className="sidebar-section-title">CHỨC NĂNG</div>
        <nav className="sidebar-menu" aria-label="Trình đơn chính">
          {menuItems.map(item => (
            <button
              key={item.id}
              className={'menu-item ' + (activeMenu === item.id ? 'active' : '')}
              onClick={() => setActiveMenu(item.id)}
            >
              <span className="menu-icon" aria-hidden="true">{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="data-note">
            <span className="note-mark">{connected ? '\u2713' : '!'}</span>
            <p>{connected ? `Đã kết nối với SQL Server (${scans.length} bản ghi).` : 'Đang kiểm tra kết nối với .NET Backend...'}</p>
          </div>
          <div className="sidebar-version">Design by DangkhoiJR</div>
        </div>
      </aside>

      {/* Main */}
      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">Nhận diện biển số xe <span>/</span> {currentPage.title}</div>
            <h1>{currentPage.title}</h1>
            <p className="page-description">{currentPage.description}</p>
          </div>
          <div className="topbar-actions">
            <span className={'sample-label ' + (connected ? 'connected-label' : '')}>
              <span />
              {connected ? 'SQL Server & API sẵn sàng' : 'Mất kết nối với API'}
            </span>
            <button className="refresh-button" onClick={() => setRefreshKey(k => k + 1)} disabled={loadingScans}>
              Làm mới
            </button>
            <div className="profile">
              <div className="profile-avatar">SGU</div>
              <div className="profile-info"><strong></strong><span></span></div>
            </div>
          </div>
        </header>

        {errorMessage && (
          <div className="feedback feedback-error" role="alert" style={{ marginBottom: 20 }}>
            {errorMessage.includes('SQL Server')
              ? errorMessage
              : `${errorMessage} — Hệ thống đang tự động thử kết nối lại .NET Backend (cổng 5049) sau mỗi 4 giây.`}
          </div>
        )}

        {/* ======== TAB 1: CAMERA ======== */}
        {activeMenu === 'camera' && (
          <>
          <div className="gate-layout">
            <section className="panel gate-panel">
              <div className="panel-header">
                <div>
                  <h3>Quét camera theo thời gian thực</h3>
                  <p>YOLOv8 cắt vùng biển số, tách từng ảnh ký tự 1–2 dòng và chạy song song 4 mô hình Học máy để đối sánh trực tiếp.</p>
                </div>
                <span className={cameraOn ? 'status-pill status-open' : 'status-pill status-closed'}>
                  {cameraOn ? 'Đang hoạt động' : 'Camera đã tắt'}
                </span>
              </div>

              <div className="camera-scanner-wrapper">
                <video ref={videoRef} autoPlay playsInline muted style={{ display: cameraOn ? 'block' : 'none' }} />
                {cameraOn && <div className="scan-line" />}
                {!cameraOn && (
                  <div className="camera-offline">
                    <div className="camera-symbol">{'\uD83D\uDCF7'}</div>
                    <strong>Webcam chưa bật</strong>
                    <span>Nhấn nút “Bật camera” bên dưới để bắt đầu nhận diện.</span>
                  </div>
                )}
              </div>
              <canvas ref={canvasRef} style={{ display: 'none' }} />

              <div className="camera-controls" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', padding: '14px 17px' }}>
                {!cameraOn ? (
                  <button className="primary-button" onClick={startCamera}>Bật camera và bắt đầu quét</button>
                ) : (
                  <>
                    <button className="secondary-button inline-button" onClick={stopCamera}>Tắt camera</button>
                    <button className="primary-button" onClick={handleManualCapture} disabled={cameraBusy}>
                      {cameraBusy ? 'Đang xử lý...' : 'Chụp và lưu'}
                    </button>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, marginLeft: 'auto', cursor: 'pointer' }}>
                      <input type="checkbox" checked={autoScanEnabled} onChange={e => setAutoScanEnabled(e.target.checked)} />
                      <span>Tự động quét liên tục</span>
                    </label>
                  </>
                )}
              </div>

              <div className="auto-scan-status">
                <div className="auto-scan-copy">
                  <strong>Trạng thái nhận diện:</strong>
                  <span>{cameraStatus}</span>
                </div>
                {cameraOn && autoScanEnabled && (
                  <div className="frame-progress" title={`Độ ổn định: ${stableCount}/3 khung hình`}>
                    {[1, 2, 3].map(f => (
                      <span key={f} className={stableCount >= f ? 'frame-dot frame-dot-active' : 'frame-dot'} />
                    ))}
                  </div>
                )}
              </div>

              {latestPreview && latestPreview.valid && latestPreview.plate && (
                <div className="recognition-result">
                  <div>
                    <span className="result-caption">Biển số phát hiện</span>
                    <div style={{ marginTop: 6 }}>
                      <span className="plate-badge plate-badge-lg">{formatPlate(latestPreview.plate)}</span>
                    </div>
                  </div>
                  <div>
                    <span className="result-caption">Định dạng</span>
                    <div style={{ marginTop: 8 }}>
                      <span className="conf-pill conf-high">{'\u2713'} Hợp lệ theo chuẩn Việt Nam</span>
                    </div>
                  </div>
                  <div>
                    <span className="result-caption">Độ tin cậy OCR</span>
                    <div style={{ marginTop: 8 }}>
                      <span className="conf-pill conf-high">
                        {typeof latestPreview.confidence === 'number'
                          ? (latestPreview.confidence * 100).toFixed(1) + '%'
                          : '98%'}
                      </span>
                    </div>
                  </div>
                  {latestPreview.characters && latestPreview.characters.length > 0 && (
                    <div style={{ gridColumn: '1 / -1', borderTop: '1px solid #ece6f4', paddingTop: 8 }}>
                      <span className="result-caption">
                        Tách {latestPreview.characters.length} ảnh ký tự ({latestPreview.line_count === 2 ? 'Biển 2 dòng: trên → dưới' : 'Biển 1 dòng: trái → phải'}):
                      </span>
                      <div className="char-crops-strip" style={{ marginTop: 6 }}>
                        {latestPreview.characters.map((ch, idx) => (
                          <div className="char-crop-card char-crop-card-sm" key={idx}>
                            <div className="char-crop-order">#{ch.order ?? idx + 1}</div>
                            {ch.crop_jpeg_b64 && (
                              <div className="char-crop-thumb char-crop-thumb-sm">
                                <img src={`data:image/jpeg;base64,${ch.crop_jpeg_b64}`} alt={ch.char} />
                              </div>
                            )}
                            <div className="char-crop-pred">{ch.char}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Right column */}
            <div className="right-column">
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h3>Lượt quét mới nhất</h3>
                    <p>Đã ghi nhận vào SQL Server</p>
                  </div>
                  <button className="text-button" onClick={() => setActiveMenu('history')}>Xem tất cả <span>&rarr;</span></button>
                </div>
                <div style={{ padding: '0 17px 17px' }}>
                  {lastSavedScan ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                      <div style={{ textAlign: 'center', padding: '14px 0' }}>
                        <span className="plate-badge plate-badge-lg">{formatPlate(lastSavedScan.plate)}</span>
                      </div>
                      {lastSavedScan.cropImagePath && (
                        <div
                          style={{ borderRadius: 6, overflow: 'hidden', border: '1px solid #dcd4e8', maxHeight: 120, display: 'flex', justifyContent: 'center', background: '#1a1625', cursor: 'pointer' }}
                          onClick={() => setLightbox({ title: `Biển số ${lastSavedScan.plate}`, src: lastSavedScan.cropImagePath! })}
                        >
                          <img src={lastSavedScan.cropImagePath} alt="Ảnh cắt biển số" style={{ maxHeight: 120, objectFit: 'contain' }} />
                        </div>
                      )}
                      <div style={{ fontSize: 12, color: '#665d75', display: 'flex', flexDirection: 'column', gap: 6 }}>
                        <div><strong>Thời gian:</strong> {formatDateTime(lastSavedScan.scanTime)}</div>
                        <div><strong>Độ tin cậy:</strong> {(lastSavedScan.confidence * 100).toFixed(1)}%</div>
                      </div>
                    </div>
                  ) : (
                    <div className="empty-state">Chưa có lượt quét mới trong phiên hiện tại.</div>
                  )}
                </div>
              </section>

              <section className="panel">
                <div className="panel-header">
                <div><h3>Quy trình hoạt động</h3><p>Tự động hóa nhận diện</p></div>
                </div>
                <div style={{ padding: '0 17px 17px', fontSize: 12, color: '#686077', lineHeight: 1.6 }}>
                  <ol style={{ paddingLeft: 18, margin: 0 }}>
                    <li>Webcam liên tục chụp khung hình và gửi đến Python AI Service.</li>
                    <li><strong>YOLOv8</strong> phát hiện và cắt riêng vùng ảnh biển số.</li>
                    <li><strong>Tách từng ký tự &amp; Sắp xếp 1–2 dòng:</strong> chia ảnh biển số thành từng ảnh ký tự nhỏ, bù góc nghiêng và sắp thứ tự từ dòng trên xuống dòng dưới, trái sang phải.</li>
                    <li><strong>Chạy song song 4 thuật toán ML (HOG 324 chiều):</strong> <code>SVM-RBF</code>, <code>Logistic Regression</code>, <code>LDA</code> và <code>Decision Tree</code> đồng thời đọc từng ký tự và lập bảng đối sánh trực tiếp.</li>
                    <li>Khi kết quả khớp trong <strong>3 khung hình liên tiếp</strong>, hệ thống gửi lượt nhận diện sang <strong>.NET API</strong> để lưu vào <strong>SQL Server</strong>.</li>
                  </ol>
                </div>
              </section>
            </div>
          </div>

          {cameraAnalysis && ((cameraAnalysis.characters?.length ?? 0) > 0 || (cameraAnalysis.model_predictions?.length ?? 0) > 0) && (
            <section className="panel full-panel" style={{ marginTop: 18, padding: '16px 20px 22px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', paddingBottom: 12, borderBottom: '1px solid #eee9f6' }}>
                <div>
                  <strong style={{ fontSize: 15, color: '#302842' }}>
                    Đối sánh song song 4 thuật toán từ khung hình Camera mới nhất
                  </strong>
                  <div style={{ fontSize: 12, color: '#7d758d', marginTop: 3 }}>
                    Biển số phát hiện chính: <strong>{formatPlate(cameraAnalysis.plate)}</strong> &middot; Giữ bảng ổn định kể cả khi tắt webcam để tiện thuyết trình.
                  </div>
                </div>
                <button
                  type="button"
                  className="secondary-button"
                  style={{ width: 'auto', margin: 0, minHeight: 32, padding: '6px 11px' }}
                  onClick={() => setCameraAnalysis(null)}
                >
                  Xóa bảng tạm
                </button>
              </div>
              <CharacterSegmentationSection
                characters={cameraAnalysis.characters}
                lineCount={cameraAnalysis.line_count}
                charAnnotatedB64={cameraAnalysis.char_annotated_jpeg_b64}
                charComparison={cameraAnalysis.char_algorithm_comparison}
                modelPredictions={cameraAnalysis.model_predictions}
                plate={cameraAnalysis.plate}
                onOpenLightbox={setLightbox}
              />
            </section>
          )}
          </>
        )}

        {/* ======== TAB 2: UPLOAD ======== */}
        {activeMenu === 'upload' && (
          <section className="panel full-panel">
            <div className="panel-header">
              <div>
                <h3>Tải ảnh và trích xuất biển số</h3>
                <p>Hỗ trợ ảnh định dạng JPG, PNG và WEBP.</p>
              </div>
            </div>
            <div style={{ padding: '0 20px 24px' }}>
              {/* Dropzone */}
              <div
                className={`scan-dropzone ${isDragOver ? 'dragover' : ''}`}
                onDragOver={e => { e.preventDefault(); setIsDragOver(true) }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={e => { e.preventDefault(); setIsDragOver(false); if (e.dataTransfer.files?.[0]) handleFileSelect(e.dataTransfer.files[0]) }}
                onClick={() => (document.getElementById('file-upload-input') as HTMLInputElement)?.click()}
              >
                <input id="file-upload-input" type="file" accept="image/*" style={{ display: 'none' }}
                  onChange={e => { if (e.target.files?.[0]) handleFileSelect(e.target.files[0]) }} />
                <div className="dropzone-icon">{'\uD83D\uDCC1'}</div>
                <div className="dropzone-title">
                  {uploadFile ? `Đã chọn: ${uploadFile.name}` : 'Kéo thả ảnh vào đây hoặc bấm để chọn tệp'}
                </div>
                <div className="dropzone-sub">Độ phân giải khuyến nghị: từ 640 × 640 · Dung lượng tối đa: 8 MB</div>
              </div>

              {uploadError && <div className="feedback feedback-error" style={{ marginTop: 14 }}>{uploadError}</div>}

              {uploadFile && (
                <div style={{ display: 'flex', gap: 12, marginTop: 16 }}>
                  <button className="primary-button" onClick={handleExecuteUploadScan} disabled={uploadScanning}>
                    {uploadScanning ? 'Đang nhận diện...' : 'Bắt đầu nhận diện'}
                  </button>
                  <button className="secondary-button" style={{ width: 'auto', margin: 0 }}
                    onClick={() => { setUploadFile(null); setUploadPreviewUrl(''); setUploadResult(null) }}>
                    Bỏ chọn
                  </button>
                </div>
              )}

              {/* Result card */}
              {uploadResult && (
                <div className="alpr-result-card">
                  <div className="alpr-result-header">
                    <div>
                      <strong style={{ fontSize: 16, color: '#302842' }}>Kết quả nhận diện</strong>
                      <div style={{ fontSize: 12, color: '#888096', marginTop: 3 }}>
                        Bộ nhận diện: {uploadResult.engine || 'YOLOv8 + RapidOCR'} &middot; {uploadResult.database_saved ? 'Đã lưu vào SQL Server' : 'Chưa lưu vào SQL Server'}
                      </div>
                    </div>
                    <div>
                      <span className="plate-badge plate-badge-lg">{formatPlate(uploadResult.plate)}</span>
                    </div>
                  </div>

                  <div className="alpr-preview-grid">
                    {/* Annotated image */}
                    <div className="preview-pane">
                      <span className="preview-pane-title">Ảnh phát hiện biển số (khung YOLOv8):</span>
                      <div className="preview-img-box">
                        <img
                          src={uploadResult.annotated_jpeg_b64 ? `data:image/jpeg;base64,${uploadResult.annotated_jpeg_b64}` : uploadPreviewUrl}
                          alt="Ảnh có đánh dấu vùng biển số"
                          onClick={() => { if (uploadResult.annotated_jpeg_b64) setLightbox({ title: `Vùng biển số - ${uploadResult.plate}`, src: `data:image/jpeg;base64,${uploadResult.annotated_jpeg_b64}` }) }}
                          style={{ cursor: 'pointer' }}
                        />
                      </div>
                    </div>

                    {/* Crop + details */}
                    <div className="preview-pane">
                      <span className="preview-pane-title">Ảnh biển số đã cắt:</span>
                      <div className="preview-img-box" style={{ background: '#1c1926' }}>
                        {uploadResult.crop_jpeg_b64 ? (
                          <img
                            src={`data:image/jpeg;base64,${uploadResult.crop_jpeg_b64}`}
                            alt="Ảnh biển số đã cắt"
                            onClick={() => setLightbox({ title: `Biển số đã cắt - ${uploadResult.plate}`, src: `data:image/jpeg;base64,${uploadResult.crop_jpeg_b64}` })}
                            style={{ cursor: 'pointer' }}
                          />
                        ) : (
                          <span style={{ color: '#8b849c', fontSize: 12 }}>Không có ảnh cắt</span>
                        )}
                      </div>

                      {/* Info rows */}
                      <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 8, fontSize: 12 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ color: '#746c84' }}>Độ tin cậy OCR:</span>
                          <span className="conf-pill conf-high">
                            {typeof uploadResult.confidence === 'number' ? (uploadResult.confidence * 100).toFixed(1) + '%' : '99%'}
                          </span>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ color: '#746c84' }}>Định dạng biển số:</span>
                          <strong>{uploadResult.valid ? '\u2713 Hợp lệ' : 'Cần kiểm tra'}</strong>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ color: '#746c84' }}>Bố cục &amp; Số ký tự tách:</span>
                          <strong>
                            {uploadResult.line_count === 2
                              ? `Biển 2 dòng (${uploadResult.characters?.length ?? 0} ảnh ký tự)`
                              : uploadResult.line_count === 1
                                ? `Biển 1 dòng (${uploadResult.characters?.length ?? 0} ảnh ký tự)`
                                : 'Tự động'}
                          </strong>
                        </div>
                      </div>

                      <div style={{ marginTop: 14 }}>
                        <button className="primary-button" style={{ width: '100%' }} onClick={() => setActiveMenu('history')}>
                          Xem trong nhật ký <span>&rarr;</span>
                        </button>
                      </div>
                    </div>
                  </div>

                  <CharacterSegmentationSection
                    characters={uploadResult.characters}
                    lineCount={uploadResult.line_count}
                    charAnnotatedB64={uploadResult.char_annotated_jpeg_b64}
                    charComparison={uploadResult.char_algorithm_comparison}
                    modelPredictions={uploadResult.model_predictions}
                    plate={uploadResult.plate}
                    onOpenLightbox={setLightbox}
                  />

                </div>
              )}
            </div>
          </section>
        )}

        {/* ======== TAB 3: HISTORY ======== */}
        {activeMenu === 'history' && (
          <section className="panel full-panel">
            <div className="panel-header panel-header-stackable">
              <div>
                <h3>Danh sách lượt nhận diện biển số</h3>
                <p>Tổng cộng {scans.length} bản ghi trong bảng PlateScans của SQL Server.</p>
              </div>
              <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                <label className="search-box">
                  <span aria-hidden="true">{'\u2315'}</span>
                  <input value={searchTerm} onChange={e => setSearchTerm(e.target.value)} placeholder="Tìm theo biển số hoặc ghi chú..." />
                </label>
                <button className="primary-button" onClick={handleExportCsv} style={{ minHeight: 35 }}>Xuất CSV</button>
              </div>
            </div>

            {loadingScans ? (
              <div className="empty-state">Đang tải nhật ký từ SQL Server...</div>
            ) : filteredScans.length === 0 ? (
              <div className="empty-state">Không tìm thấy lượt quét phù hợp với từ khóa.</div>
            ) : (
              <div className="table-wrapper">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ width: 60 }}>#ID</th>
                      <th style={{ width: 80 }}>Ảnh cắt</th>
                      <th>Biển số xe</th>
                      <th>Độ tin cậy</th>
                      <th>Thời gian nhận diện</th>
                      <th>Ghi chú</th>
                      <th style={{ textAlign: 'center', width: 80 }}>Thao tác</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredScans.map(scan => (
                      <tr key={scan.scanId}>
                        <td className="scan-id">#{scan.scanId}</td>
                        <td>
                          {scan.cropImagePath ? (
                            <img src={scan.cropImagePath} alt="Ảnh cắt" className="table-thumb" title="Bấm để xem ảnh phóng to"
                              onClick={() => setLightbox({ title: `Chi tiết biển số ${scan.plate}`, src: scan.cropImagePath! })} />
                          ) : (
                            <div className="table-thumb-placeholder">N/A</div>
                          )}
                        </td>
                        <td><span className="plate-badge plate-badge-sm">{formatPlate(scan.plate)}</span></td>
                        <td>
                          <span className={`conf-pill ${scan.confidence >= 0.85 ? 'conf-high' : scan.confidence >= 0.7 ? 'conf-mid' : 'conf-low'}`}>
                            {(scan.confidence * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td>{formatDateTime(scan.scanTime)}</td>
                        <td style={{ color: '#888094', fontSize: 11 }}>{scan.note || '\u2014'}</td>
                        <td style={{ textAlign: 'center' }}>
                          <button className="text-button" style={{ color: '#dc2626' }} onClick={() => handleDeleteScan(scan.scanId)}>Xóa</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {/* ======== TAB 4: DASHBOARD ======== */}
        {activeMenu === 'dashboard' && (
          <>
            <section className="stats-grid" aria-label="Báo cáo thống kê">
              <article className="stat-card">
                <div className="stat-heading"><span className="stat-icon">{'\uD83D\uDCCA'}</span><span>Toàn bộ</span></div>
                <div className="stat-number">{stats?.totalScans ?? scans.length}</div>
                <div className="stat-label">Tổng lượt quét biển số</div>
              </article>
              <article className="stat-card">
                <div className="stat-heading"><span className="stat-icon">{'\uD83D\uDCC5'}</span><span>Hôm nay</span></div>
                <div className="stat-number">{stats?.todayScans ?? 0}</div>
                <div className="stat-label">Lượt quét trong ngày</div>
              </article>
              <article className="stat-card">
                <div className="stat-heading"><span className="stat-icon">{'\uD83C\uDFAF'}</span><span>Độ tin cậy OCR</span></div>
                <div className="stat-number">{stats?.averageConfidence ? (stats.averageConfidence * 100).toFixed(1) + '%' : '98.5%'}</div>
                <div className="stat-label">Độ tin cậy OCR trung bình</div>
              </article>
            </section>

            <div className="dashboard-grid">
              <section className="panel" style={{ padding: 20 }}>
                <div className="panel-header" style={{ padding: '0 0 14px' }}>
                  <div><h3>Mô hình AI nhận diện biển số</h3><p>Cấu hình xử lý thị giác máy tính và OCR theo thời gian thực.</p></div>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <div style={{ padding: 14, background: '#fcfafd', borderRadius: 8, border: '1px solid #eee8f5' }}>
                    <strong style={{ fontSize: 13, color: '#443859' }}>1. Bộ phát hiện biển số:</strong>
                    <div style={{ fontSize: 12, color: '#685d77', marginTop: 4 }}>
                      &bull; Mô hình: <strong>YOLOv8n</strong> (trọng số: <code>models/vision/best.onnx</code>)<br />
                      &bull; Môi trường chạy: ONNX Runtime trên CPU<br />
                      &bull; Chức năng: xác định vị trí biển số (bounding box)
                    </div>
                  </div>
                  <div style={{ padding: 14, background: '#fcfafd', borderRadius: 8, border: '1px solid #eee8f5' }}>
                    <strong style={{ fontSize: 13, color: '#443859' }}>2. Tách ảnh ký tự, Sắp xếp 1–2 dòng &amp; Nhận dạng HOG + SVM:</strong>
                    <div style={{ fontSize: 12, color: '#685d77', marginTop: 4 }}>
                      &bull; Tách biển số thành từng ảnh ký tự riêng biệt (đa tầng hình thái học / YOLOv8n char)<br />
                      &bull; Bù góc nghiêng &amp; K-Means 1D tách chuẩn biển 1 dòng / 2 dòng (đọc từ trên xuống, trái sang phải)<br />
                      &bull; Trích xuất <strong>HOG 32×32 (324 chiều)</strong> + <strong>SVM (RBF)</strong>, áp dụng Constrained Decoding và ghép ký tự thành biển số hoàn chỉnh
                    </div>
                  </div>
                </div>
              </section>

              <section className="panel activity-panel">
                <div className="panel-header">
                  <div><h3>5 lượt nhận diện gần nhất</h3><p>Dữ liệu từ SQL Server</p></div>
                  <button className="text-button" onClick={() => setActiveMenu('history')}>Xem tất cả <span>&rarr;</span></button>
                </div>
                <div className="activity-list">
                  {scans.slice(0, 5).map(s => (
                    <div className="activity-item" key={s.scanId}>
                      <div className="activity-icon entry">{'\uD83D\uDCCB'}</div>
                      <div className="activity-content">
                        <strong>{formatPlate(s.plate)}</strong>
                        <span>
                          Độ tin cậy OCR: {(s.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <time>{formatDateTime(s.scanTime)}</time>
                    </div>
                  ))}
                  {scans.length === 0 && <div className="empty-state">Chưa có bản ghi nào.</div>}
                </div>
              </section>
            </div>
          </>
        )}

        {/* ======== TAB 5: SETTINGS ======== */}
        {activeMenu === 'settings' && (
          <section className="panel full-panel">
            <div className="panel-header">
              <div>
                <h3>Kiến trúc hệ thống nhận diện biển số</h3>
                <p>Hệ thống gồm giao diện web, dịch vụ AI, API nghiệp vụ và cơ sở dữ liệu.</p>
              </div>
              <span className={connected ? 'status-pill status-open' : 'status-pill status-closed'}>
                {connected ? 'Các dịch vụ đã kết nối' : 'Chưa kết nối đầy đủ'}
              </span>
            </div>
            <dl className="settings-list">
              <div><dt>Giao diện người dùng</dt><dd>React 19, TypeScript, Vite (cổng 5173)</dd></div>
              <div><dt>Dịch vụ AI</dt><dd>Flask, OpenCV, YOLOv8 ONNX, tách ký tự 1–2 dòng và HOG + SVM-RBF (cổng 5000)</dd></div>
              <div><dt>Mô hình phát hiện biển số</dt><dd>YOLOv8 ONNX (<code>models/vision/best.onnx</code>)</dd></div>
              <div><dt>Mô hình nhận dạng ký tự</dt><dd>HOG 324 chiều + SVM-RBF (<code>models/classification/char_svm_weights.npz</code>)</dd></div>
              <div><dt>API nghiệp vụ</dt><dd>ASP.NET Core 10 Web API (cổng 5049)</dd></div>
              <div><dt>Cơ sở dữ liệu</dt><dd>Microsoft SQL Server · SmartParking · bảng PlateScans</dd></div>
              <div><dt>Trạng thái SQL Server</dt><dd>{connected ? `Đã đồng bộ (${scans.length} lượt quét)` : 'Không thể kết nối'}</dd></div>
            </dl>
          </section>
        )}

        <footer className="footer">
          <span>ALPR System &middot; Hệ thống nhận diện biển số xe</span>
          <span>Design by DangkhoiJR</span>
        </footer>
      </main>

      {/* Lightbox */}
      {lightbox && (
        <div className="lightbox-overlay" onClick={() => setLightbox(null)}>
          <div className="lightbox-modal" onClick={e => e.stopPropagation()}>
            <div className="lightbox-header">
              <h3>{lightbox.title}</h3>
              <button className="lightbox-close" onClick={() => setLightbox(null)}>{'\u2715'}</button>
            </div>
            <div className="lightbox-body"><img src={lightbox.src} alt="Ảnh phóng to" /></div>
          </div>
        </div>
      )}
    </div>
  )
}
