import { useEffect, useState } from 'react'
import QRCode from 'qrcode'

const LS_KEY = 'nexera_public_base'
const TTLS = [[1, '1 hour'], [24, '24 hours'], [72, '3 days'], [168, '7 days']]

export default function SharePanel({ jobId }) {
  const [cfg, setCfg] = useState({ public_url: '', lan_ip: null, port: 8000 })
  const [mode, setMode] = useState('public')            // 'public' (HTTPS tunnel, AR works) | 'lan' (same Wi-Fi, 3D only)
  const [publicBase, setPublicBase] = useState(() => localStorage.getItem(LS_KEY) || '')
  const [ttl, setTtl] = useState(24)
  const [share, setShare] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [qr, setQr] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    fetch('/api/config').then((r) => r.json()).then((c) => {
      setCfg(c)
      if (c.public_url) setPublicBase((cur) => cur || c.public_url)
    }).catch(() => {})
  }, [])

  const clean = (v) => v.trim().replace(/\/+$/, '')
  const base = mode === 'public' ? clean(publicBase) : (cfg.lan_ip ? `http://${cfg.lan_ip}:${cfg.port}` : '')
  const url = share && base ? base + share.path : ''
  const baseProblem =
    !base ? (mode === 'public' ? 'Paste your public HTTPS URL.' : 'No LAN address detected.')
    : mode === 'public' && !/^https:\/\//i.test(base) ? 'Must start with https:// (AR needs a secure connection).'
    : /localhost|127\.0\.0\.1/i.test(base) ? 'A phone cannot open localhost; use a tunnel URL or LAN address.'
    : ''

  useEffect(() => {
    let off = false
    if (!url || baseProblem) { setQr(''); return }
    QRCode.toDataURL(url, { width: 320, margin: 2, errorCorrectionLevel: 'M' })
      .then((d) => { if (!off) setQr(d) }).catch(() => { if (!off) setQr('') })
    return () => { off = true }
  }, [url, baseProblem])

  async function create() {
    setBusy(true); setError(''); setCopied(false)
    try {
      const fd = new FormData()
      fd.append('ttl_hours', String(ttl))
      const res = await fetch(`/api/jobs/${jobId}/share`, { method: 'POST', body: fd })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`)
      setShare(data)
    } catch (e) { setError(String(e.message || e)) } finally { setBusy(false) }
  }

  async function revoke() {
    if (!share) return
    await fetch(`/api/shares/${share.token}`, { method: 'DELETE' }).catch(() => {})
    setShare(null); setQr('')
  }

  async function copy() {
    try { await navigator.clipboard.writeText(url); setCopied(true); setTimeout(() => setCopied(false), 1500) } catch { /* ignore */ }
  }

  const saveBase = (v) => { setPublicBase(v); try { localStorage.setItem(LS_KEY, v) } catch { /* ignore */ } }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="share-desc">
        Create a temporary AR link to view this model on a mobile device. No patient data is published.
      </div>

      <div className="field-row">
        <span className="field-label">Phone Connection</span>
        <div className="select-wrap">
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="public">Public HTTPS link (AR works)</option>
            <option value="lan">Same Wi-Fi only (no AR)</option>
          </select>
        </div>
      </div>

      {mode === 'public' ? (
        <div className="field-row">
          <span className="field-label">Public URL of this server</span>
          <input type="text" placeholder="https://something.trycloudflare.com" value={publicBase}
            onChange={(e) => saveBase(e.target.value)} className="textinput" />
        </div>
      ) : (
        <div className="tech-details" style={{ margin: 0 }}>
          Uses {base || 'n/a'}. Start server with <code>--host 0.0.0.0</code> and allow port {cfg.port}.
        </div>
      )}
      {share && baseProblem && <div className="error">{baseProblem}</div>}

      <div className="field-row">
        <span className="field-label">Link Lifetime</span>
        <div className="select-wrap">
          <select value={ttl} onChange={(e) => setTtl(parseInt(e.target.value, 10))} disabled={!!share}>
            {TTLS.map(([h, l]) => <option key={h} value={h}>{l}</option>)}
          </select>
        </div>
      </div>

      <div className="btn-row">
        <button onClick={create} disabled={busy || !!share}>{busy ? 'Building AR model...' : 'Create AR Link + QR'}</button>
      </div>
      {error && <div className="error">{error}</div>}

      {share && (
        <div className="share-status">
          {qr && !baseProblem ? <img src={qr} alt="QR code" width="180" height="180" /> : null}
          <div className="share-link">{url || share.path}</div>
          <div className="share-meta">
            Expires: {new Date(share.expires_at * 1000).toLocaleString()} • Size: {(share.model_bytes / 1048576).toFixed(1)} MB
          </div>
          <div className="btn-row">
            <button className="secondary" onClick={copy} disabled={!url}>{copied ? 'Copied' : 'Copy Link'}</button>
            {qr && (
              <a href={qr} download="nexera-ar-qr.png" style={{ flex: 1, textDecoration: 'none' }}>
                <button className="secondary" tabIndex="-1">Save QR</button>
              </a>
            )}
            <button className="secondary" onClick={revoke}>Revoke</button>
          </div>
        </div>
      )}

      <details className="tech-details" style={{ marginTop: '8px' }}>
        <summary>How to get a public HTTPS URL</summary>
        <div className="tech-content">
          <div>1. Install Cloudflare Tunnel: <code>winget install Cloudflare.cloudflared</code></div>
          <div>2. Start server, then in a new terminal: <code>cloudflared tunnel --url http://localhost:8000</code></div>
          <div>3. Paste the <code>https://…trycloudflare.com</code> address here.</div>
          <div style={{ marginTop: '4px', fontStyle: 'italic', color: 'var(--text-muted)' }}>
            Only the share page is exposed. Uploads remain private.
          </div>
        </div>
      </details>
    </div>
  )
}
