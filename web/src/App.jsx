import { useCallback, useEffect, useMemo, useState } from 'react'
import nexeraLogo from './assets/logo.png'
import Viewer, { prettyName, xrStore } from './Viewer.jsx'
import SharePanel from './SharePanel.jsx'
import { gltfToVoxel } from './SlicePlanes.jsx'

const MODALITIES = [
  ['FLAIR', 'FLAIR (channel 0)'],
  ['T1w', 'T1w (channel 1)'],
  ['t1gd', 'T1 + contrast / T1gd (channel 2)'],
  ['T2w', 'T2w (channel 3)'],
]

const f1 = (v) => (typeof v === 'number' ? v.toFixed(1) : '-')

function summarize(info) {
  const w = info?.measurements?.whole_tumor
  if (!w) return 'No tumor mask loaded.'
  const lines = [
    `Tumor volume: ${w.volume_cm3.toFixed(2)} cm3`,
    `Extent: ${w.extent_mm.map((v) => v.toFixed(0)).join(' x ')} mm`,
    `Max diameter: ${f1(w.max_diameter_mm)} mm`,
  ]
  for (const [k, m] of Object.entries(info.measurements)) {
    if (k !== 'whole_tumor' && m) lines.push(`${k}: ${m.volume_cm3.toFixed(2)} cm3`)
  }
  return lines.join('\n')
}

// Standardizing layer names
const STD_NAMES = {
  brain: 'Brain',
  tumor_edema: 'Edema',
  tumor_non_enhancing: 'Non-enhancing tumor',
  tumor_enhancing: 'Enhancing tumor'
}
export const getStandardName = (k) => STD_NAMES[k] || prettyName(k)

/**
 * Convert a voxel position to UV coordinates on the 2D slice panel images.
 *
 * The slice images use orientation: mri_sl.T[::-1, :] (transpose then flip rows).
 * For an axial slice (z-fixed): the 2D slice is image[:, :, z],
 *   after .T this becomes (y, x), after [::-1,:] rows are flipped.
 *   So display row = (shape[1]-1) - y, display col = x.
 *   UV: u = x / (shape[0]-1), v = 1 - ((shape[1]-1 - y) / (shape[1]-1)) = y / (shape[1]-1)
 *
 * For a coronal slice (y-fixed): the 2D slice is image[:, y, :],
 *   after .T this becomes (z, x), after [::-1,:] rows are flipped.
 *   So display row = (shape[2]-1) - z, display col = x.
 *   UV: u = x / (shape[0]-1), v = 1 - ((shape[2]-1 - z) / (shape[2]-1)) = z / (shape[2]-1)
 */
function voxelToSliceUV(voxel, shape) {
  const [vi, vj, vk] = voxel
  const xi = Math.max(0, Math.min(shape[0] - 1, vi))
  const yi = Math.max(0, Math.min(shape[1] - 1, vj))
  const zi = Math.max(0, Math.min(shape[2] - 1, vk))

  return {
    axial: [xi / Math.max(shape[0] - 1, 1), yi / Math.max(shape[1] - 1, 1)],
    coronal: [xi / Math.max(shape[0] - 1, 1), zi / Math.max(shape[2] - 1, 1)],
  }
}


export default function App() {
  const [imageFile, setImageFile] = useState(null)
  const [maskFile, setMaskFile] = useState(null)
  const [modality, setModality] = useState('FLAIR')
  const [brainDetail, setBrainDetail] = useState('detailed')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [job, setJob] = useState(null)
  const [layers, setLayers] = useState({})
  const [resetKey, setResetKey] = useState(0)
  const [xr, setXr] = useState({ vr: false, ar: false })
  const [showGrid, setShowGrid] = useState(true)
  const [measuring, setMeasuring] = useState(false)
  const [showSlices, setShowSlices] = useState(true)

  // Interactive slice navigation state
  const [sliceMeta, setSliceMeta] = useState(null)
  const [axialSlice, setAxialSlice] = useState(null)
  const [coronalSlice, setCoronalSlice] = useState(null)
  const [inspecting, setInspecting] = useState(false)
  const [crosshairVoxel, setCrosshairVoxel] = useState(null)
  const [showPlanes, setShowPlanes] = useState(true)

  useEffect(() => {
    const api = navigator.xr
    if (!api) return
    api.isSessionSupported('immersive-vr').then((v) => setXr((s) => ({ ...s, vr: v }))).catch(() => {})
    api.isSessionSupported('immersive-ar').then((v) => setXr((s) => ({ ...s, ar: v }))).catch(() => {})
  }, [])

  useEffect(() => {
    const path = window.location.pathname
    if (path.startsWith('/s/')) {
      const t = path.split('/')[2]
      fetch(`/s/${t}/info.json`)
        .then((r) => { if (!r.ok) throw new Error(); return r.json() })
        .then((data) => {
          const initial = {}
          for (const [name, s] of Object.entries(data.styles)) {
            initial[name] = { visible: true, opacity: name === 'brain' ? Math.max(s.alpha, 0.3) : s.alpha }
          }
          setLayers(initial)
          setJob({ jobId: 'share', sceneUrl: `/s/${t}/model.glb`, info: data, isShare: true })
        })
        .catch(() => setError('This link has expired or was revoked.'))
    }
  }, [])

  // Fetch slice metadata when a job completes (not for shares)
  useEffect(() => {
    if (!job || job.isShare) return

    fetch(`/api/jobs/${job.jobId}/slice_metadata`)
      .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() })
      .then((meta) => {
        setSliceMeta(meta)
        setAxialSlice(meta.initial_slices.axial)
        setCoronalSlice(meta.initial_slices.coronal)
      })
      .catch((err) => console.error('Failed to load slice metadata:', err))
  }, [job])

  // Ensure inspect mode and measure mode are mutually exclusive
  const handleInspectingChange = useCallback((val) => {
    if (val) setMeasuring(false)
    setInspecting(val)
  }, [])

  const handleMeasuringChange = useCallback((val) => {
    if (val) setInspecting(false)
    setMeasuring(val)
  }, [])

  // Handle inspect point: convert glTF coords to voxel, update slices + crosshairs
  const handleInspectPoint = useCallback((gltfPoint) => {
    if (!sliceMeta) return

    const voxel = gltfToVoxel(
      gltfPoint,
      sliceMeta.affine,
      sliceMeta.glb_origin_ras_mm,
      sliceMeta.ras_to_gltf
    )

    // Round to nearest integer voxel
    const vi = Math.round(voxel[0])
    const vj = Math.round(voxel[1])
    const vk = Math.round(voxel[2])

    // Clamp to valid range
    const shape = sliceMeta.shape
    const ci = Math.max(0, Math.min(shape[0] - 1, vi))
    const cj = Math.max(0, Math.min(shape[1] - 1, vj))
    const ck = Math.max(0, Math.min(shape[2] - 1, vk))

    // Update slice positions
    setAxialSlice(ck)     // axial = z-axis
    setCoronalSlice(cj)   // coronal = y-axis

    // Store for crosshair computation
    setCrosshairVoxel([ci, cj, ck])
  }, [sliceMeta])

  // Compute crosshair UVs from the voxel position
  const crosshairUVs = useMemo(() => {
    if (!crosshairVoxel || !sliceMeta) return { axial: null, coronal: null }
    return voxelToSliceUV(crosshairVoxel, sliceMeta.shape)
  }, [crosshairVoxel, sliceMeta])

  async function reconstruct(e) {
    e.preventDefault()
    if (!imageFile) return
    setBusy(true)
    setError('')
    // Reset slice state
    setSliceMeta(null)
    setAxialSlice(null)
    setCoronalSlice(null)
    setCrosshairVoxel(null)
    setInspecting(false)
    try {
      const fd = new FormData()
      fd.append('image', imageFile)
      if (maskFile) fd.append('mask', maskFile)
      fd.append('modality', modality)
      fd.append('brain_detail', brainDetail)
      const res = await fetch('/api/reconstruct', { method: 'POST', body: fd })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`)
      const initial = {}
      for (const [name, s] of Object.entries(data.info.styles)) initial[name] = { visible: true, opacity: s.alpha }
      setLayers(initial)
      setJob({ jobId: data.job_id, sceneUrl: data.scene_url, info: data.info })
      setResetKey((k) => k + 1)
    } catch (err) {
      setError(String(err.message || err))
    } finally {
      setBusy(false)
    }
  }

  const setLayer = (name, patch) => setLayers((prev) => ({ ...prev, [name]: { ...prev[name], ...patch } }))
  const info = job?.info
  const summary = useMemo(() => summarize(info), [info])
  const isShare = job?.isShare

  return (
    <div className="app">
      <aside className="side">
        <header className="brand-header">
          <h1>
            <img src={nexeraLogo} alt="NEXERA logo" className="brand-logo" />
            NEXERA 3D
          </h1>
          <div className="brand-subtitle">3D Neuroimaging Viewer</div>
        </header>

        {!job?.isShare && (
          <section className="panel">
            <h2>Input</h2>
            <form onSubmit={reconstruct} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div className="field-row">
                <span className="field-label">MRI Scan</span>
                <label className="file-upload">
                  <span className={`file-name ${imageFile ? 'selected' : ''}`}>{imageFile ? imageFile.name : 'Choose File'}</span>
                  <input type="file" accept=".nii,.gz" onChange={(e) => setImageFile(e.target.files[0] || null)} />
                </label>
              </div>
              <div className="field-row">
                <span className="field-label">Tumor Mask</span>
                <label className="file-upload">
                  <span className={`file-name ${maskFile ? 'selected' : ''}`}>{maskFile ? maskFile.name : 'Optional'}</span>
                  <input type="file" accept=".nii,.gz" onChange={(e) => setMaskFile(e.target.files[0] || null)} />
                </label>
              </div>
              <div className="field-row">
                <span className="field-label">Display Channel</span>
                <div className="select-wrap">
                  <select value={modality} onChange={(e) => setModality(e.target.value)}>
                    {MODALITIES.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
                  </select>
                </div>
              </div>
              <div className="field-row">
                <span className="field-label">Brain Surface</span>
                <div className="select-wrap">
                  <select value={brainDetail} onChange={(e) => setBrainDetail(e.target.value)}>
                    <option value="detailed">Detailed (~180k triangles)</option>
                    <option value="smooth">Smooth (~80k triangles)</option>
                  </select>
                </div>
              </div>
              <div className="btn-row" style={{ marginTop: '4px' }}>
                <button type="submit" disabled={!imageFile || busy}>
                  {busy ? 'Reconstructing...' : 'Reconstruct'}
                </button>
              </div>
            </form>
          </section>
        )}
        {error && <div className="error">{error}</div>}

        {info && (
          <>
            <section className="panel">
              <h2>View</h2>
              <div className="btn-row">
                <button disabled={!xr.vr} title={xr.vr ? '' : 'No WebXR VR device detected'}
                  onClick={() => xrStore.enterVR()}>Enter VR</button>
              </div>
              <div className="btn-row">
                {xr.ar && <button className="secondary" onClick={() => xrStore.enterAR()}>Enter AR</button>}
                <button className="secondary" onClick={() => setResetKey((k) => k + 1)}>Reset View</button>
              </div>
            </section>

            <section className="panel">
              <h2>Layers</h2>
              <div className="layer-list">
                {Object.entries(layers).map(([name, st]) => (
                  <div className="layer-item" key={name}>
                    <div className="layer-header">
                      <input type="checkbox" checked={st.visible} onChange={(e) => setLayer(name, { visible: e.target.checked })} />
                      <span className="layer-swatch" style={{ background: `rgb(${info.styles[name].rgb.join(',')})` }} />
                      <span className="layer-name">{getStandardName(name)}</span>
                    </div>
                    <input className="layer-slider" type="range" min="0" max="1" step="0.01" value={st.opacity}
                      onChange={(e) => setLayer(name, { opacity: parseFloat(e.target.value) })} />
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <h2>Measurements</h2>
              <Measurements info={info} />
            </section>

            <section className="panel">
              <h2>Tools</h2>
              <div className="layer-list">
                <div className="layer-item">
                  <div className="layer-header">
                    <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
                    <span className="layer-name">Reference Grid</span>
                  </div>
                </div>
                <div className="layer-item">
                  <div className="layer-header">
                    <input type="checkbox" checked={measuring}
                      onChange={(e) => handleMeasuringChange(e.target.checked)} />
                    <span className="layer-name">Measure Distance</span>
                  </div>
                </div>
                <div className="layer-item">
                  <div className="layer-header">
                    <input type="checkbox" checked={inspecting}
                      onChange={(e) => handleInspectingChange(e.target.checked)}
                      disabled={isShare} />
                    <span className="layer-name" style={isShare ? { color: 'var(--text-dim)' } : undefined}>
                      Inspect Location
                    </span>
                  </div>
                </div>
                <div className="layer-item">
                  <div className="layer-header">
                    <input type="checkbox" checked={showSlices} onChange={(e) => setShowSlices(e.target.checked)} />
                    <span className="layer-name">MRI Slice Panels</span>
                  </div>
                </div>
                <div className="layer-item">
                  <div className="layer-header">
                    <input type="checkbox" checked={showPlanes}
                      onChange={(e) => setShowPlanes(e.target.checked)}
                      disabled={isShare} />
                    <span className="layer-name" style={isShare ? { color: 'var(--text-dim)' } : undefined}>
                      Slice Planes (3D)
                    </span>
                  </div>
                </div>
              </div>
            </section>

            {/* MRI Navigation (desktop only, not for shares) */}
            {!isShare && sliceMeta && (
              <section className="panel">
                <h2>MRI Navigation</h2>
                <div className="slice-nav">
                  <div className="slice-nav-row">
                    <span className="slice-nav-label">Axial</span>
                    <input
                      type="range"
                      className="layer-slider"
                      min={sliceMeta.slice_ranges.axial[0]}
                      max={sliceMeta.slice_ranges.axial[1]}
                      value={axialSlice ?? sliceMeta.initial_slices.axial}
                      onChange={(e) => setAxialSlice(parseInt(e.target.value, 10))}
                    />
                    <span className="slice-nav-index">
                      {axialSlice ?? '?'} / {sliceMeta.slice_ranges.axial[1]}
                    </span>
                  </div>
                  <div className="slice-nav-row">
                    <span className="slice-nav-label">Coronal</span>
                    <input
                      type="range"
                      className="layer-slider"
                      min={sliceMeta.slice_ranges.coronal[0]}
                      max={sliceMeta.slice_ranges.coronal[1]}
                      value={coronalSlice ?? sliceMeta.initial_slices.coronal}
                      onChange={(e) => setCoronalSlice(parseInt(e.target.value, 10))}
                    />
                    <span className="slice-nav-index">
                      {coronalSlice ?? '?'} / {sliceMeta.slice_ranges.coronal[1]}
                    </span>
                  </div>
                </div>
              </section>
            )}

            {!job?.isShare && (
              <section className="panel">
                <h2>Share / AR</h2>
                <SharePanel key={job.jobId} jobId={job.jobId} />
              </section>
            )}

            <section className="panel">
              <details className="tech-details">
                <summary>Technical Details</summary>
                <div className="tech-content">
                  {info.case_id && (
                    <>
                      <div>Case ID: {info.case_id}</div>
                      <div>Channel: {info.display_modality}</div>
                      <div>Surface Mode: {info.brain_detail}</div>
                      <div>Triangles: {Object.values(info.triangles).reduce((a, b) => a + b, 0).toLocaleString()}</div>
                    </>
                  )}
                  {sliceMeta && (
                    <>
                      <div>Volume: {sliceMeta.shape.join(' × ')} voxels</div>
                      <div>Spacing: {sliceMeta.spacing.map((s) => s.toFixed(2)).join(' × ')} mm</div>
                      <div>Orientation: {sliceMeta.orientation.join('')}</div>
                    </>
                  )}
                  {info.notes?.map((n) => <div key={n}>{n}</div>)}
                  {job?.isShare && info.expires_at && (
                    <div>Link expires: {new Date(info.expires_at * 1000).toLocaleString()}</div>
                  )}
                </div>
              </details>
            </section>
          </>
        )}
      </aside>

      <main className="stage">
        {job ? (
          <>
            <Viewer
              url={job.sceneUrl} layers={layers} styles={info.styles} onLayerChange={setLayer}
              resetKey={resetKey} summary={summary} showGrid={showGrid} onGridChange={setShowGrid}
              measuring={measuring} onMeasuringChange={handleMeasuringChange}
              showSlices={showSlices} onSlicesChange={setShowSlices} jobId={job.jobId}
              inspecting={inspecting} onInspectingChange={handleInspectingChange}
              onInspectPoint={handleInspectPoint}
              axialSlice={axialSlice} coronalSlice={coronalSlice}
              onAxialSliceChange={setAxialSlice} onCoronalSliceChange={setCoronalSlice}
              sliceMeta={sliceMeta}
              crosshairAxialUV={crosshairUVs.axial}
              crosshairCoronalUV={crosshairUVs.coronal}
              showPlanes={showPlanes} onShowPlanesChange={setShowPlanes}
            />
            <div className="hint">
              Drag: rotate | Wheel: zoom | Right-drag: pan
              {inspecting && ' | Click brain: inspect location'}
            </div>
          </>
        ) : (
          <div className="empty">Select an MRI scan and click Reconstruct.</div>
        )}
      </main>
    </div>
  )
}

function Measurements({ info }) {
  const m = info.measurements
  const w = m.whole_tumor
  if (!w) return <div className="tech-details">No mask provided (or mask empty).</div>
  
  return (
    <div className="meas-grid">
      <div className="meas-item full">
        <span className="meas-label">Tumor Volume</span>
        <span className="meas-val primary">{w.volume_cm3.toFixed(2)} cm³</span>
      </div>
      <div className="meas-item full">
        <span className="meas-label">Extent</span>
        <span className="meas-val">{w.extent_mm.map((v) => v.toFixed(0)).join(' × ')} mm</span>
      </div>
      <div className="meas-item">
        <span className="meas-label">Max Diameter</span>
        <span className="meas-val">{f1(w.max_diameter_mm)} mm</span>
      </div>
      {Object.entries(m).map(([k, v]) => {
        if (k === 'whole_tumor' || !v) return null;
        return (
          <div className="meas-item" key={k}>
            <span className="meas-label">{getStandardName(k)}</span>
            <span className="meas-val">{v.volume_cm3.toFixed(2)} cm³</span>
          </div>
        )
      })}
    </div>
  )
}
