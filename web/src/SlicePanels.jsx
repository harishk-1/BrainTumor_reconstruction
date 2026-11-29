/**
 * SlicePanels.jsx
 *
 * Interactive MRI slice panels (axial, coronal) with navigation controls,
 * crosshair overlay, and synchronized 3D plane indicators.
 *
 * Replaces the static preview panels. Positions remain identical
 * to the original layout within the PresentationRig.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useXR } from '@react-three/xr'
import { Text } from '@react-three/drei'
import * as THREE from 'three'

// Brain-relative offsets — LOCAL to the PresentationRig group.
const XR_SCALE = 1.8

// Panel dimensions in metres
const PANEL_W = 0.30
const PANEL_H = 0.30

// Dark navy frame + subtle cyan border colours
const FRAME_COLOR  = '#08111c'
const BORDER_COLOR = '#0ea5e9'

// ---------------------------------------------------------------------------
// Desktop layout (brain centred at [0,0,0], scale=1)
// ---------------------------------------------------------------------------
const DESKTOP_PANELS = [
  {
    id: 'axial',
    position:  [0.35, 0.20, -0.05],
    rotation:  [0, -0.2, 0],
  },
  {
    id: 'coronal',
    position:  [0.35, -0.15, -0.05],
    rotation:  [0, -0.2, 0],
  }
]

// ---------------------------------------------------------------------------
// VR layout – positions relative to PresentationRig origin
// ---------------------------------------------------------------------------
const VR_PANELS = [
  {
    id: 'axial',
    position:  [0.65, 0.30, -0.05],
    rotation:  [0, -0.3, 0],
  },
  {
    id: 'coronal',
    position:  [0.65, -0.25, -0.05],
    rotation:  [0, -0.3, 0],
  }
]

// Button dimensions for VR slice navigation
const BTN_W = 0.055
const BTN_H = 0.045

// ---------------------------------------------------------------------------
// Debounced slice loader
// ---------------------------------------------------------------------------
function useSliceLoader(jobId, view, sliceIndex) {
  const [texture, setTexture] = useState(null)
  const [aspect, setAspect] = useState(1)
  const textureRef = useRef(null)
  const pendingRef = useRef(null)
  const timerRef = useRef(null)

  const loadSlice = useCallback((idx) => {
    if (!jobId || jobId === 'share') return

    // Cancel pending request
    if (timerRef.current) clearTimeout(timerRef.current)

    // Debounce: 60ms delay to avoid flooding during rapid slider changes
    timerRef.current = setTimeout(() => {
      const url = `/api/jobs/${jobId}/slice/${view}/${idx}`
      pendingRef.current = url

      const loader = new THREE.TextureLoader()
      loader.load(
        url,
        (tex) => {
          if (pendingRef.current !== url) { tex.dispose(); return }
          tex.colorSpace = THREE.SRGBColorSpace
          tex.minFilter  = THREE.LinearFilter
          tex.magFilter  = THREE.LinearFilter
          tex.needsUpdate = true

          // Dispose previous texture
          if (textureRef.current) textureRef.current.dispose()
          textureRef.current = tex
          setTexture(tex)
          setAspect(tex.image.width / Math.max(tex.image.height, 1))
        },
        undefined,
        (err) => console.error(`Slice load error (${view}/${idx}):`, err)
      )
    }, 60)
  }, [jobId, view])

  useEffect(() => {
    if (sliceIndex !== null && sliceIndex !== undefined) {
      loadSlice(sliceIndex)
    }
  }, [sliceIndex, loadSlice])

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current)
      if (textureRef.current) textureRef.current.dispose()
    }
  }, [])

  return { texture, aspect }
}


// ---------------------------------------------------------------------------
// Navigation button for VR (raycast-friendly 3D box)
// ---------------------------------------------------------------------------
function NavButton({ position, label, onPress, disabled, width = BTN_W, height = BTN_H }) {
  const [hover, setHover] = useState(false)
  return (
    <group position={position}>
      <mesh
        onClick={(e) => { e.stopPropagation(); if (!disabled) onPress() }}
        onPointerOver={() => setHover(true)}
        onPointerOut={() => setHover(false)}
      >
        <boxGeometry args={[width, height, 0.01]} />
        <meshBasicMaterial
          color={disabled ? '#1e293b' : (hover ? '#0284c7' : '#0f172a')}
          transparent opacity={hover ? 0.95 : 0.85}
          side={THREE.DoubleSide}
        />
      </mesh>
      <Text
        position={[0, 0, 0.007]}
        fontSize={height * 0.45}
        color={disabled ? '#475569' : '#ffffff'}
        anchorX="center" anchorY="middle"
      >
        {label}
      </Text>
    </group>
  )
}


// ---------------------------------------------------------------------------
// Crosshair overlay – renders as two thin lines on the panel face
// ---------------------------------------------------------------------------
function Crosshair({ crosshairUV, panelW, panelH }) {
  if (!crosshairUV) return null
  const [u, v] = crosshairUV  // 0..1 normalized
  // Convert UV to local panel coordinates (-panelW/2..panelW/2, -panelH/2..panelH/2)
  const x = (u - 0.5) * panelW
  const y = (v - 0.5) * panelH
  const lineW = 0.001
  const armLen = Math.min(panelW, panelH) * 0.08

  return (
    <group position={[0, 0, 0.002]}>
      {/* Horizontal arm */}
      <mesh position={[x, y, 0]}>
        <planeGeometry args={[armLen * 2, lineW]} />
        <meshBasicMaterial color="#00ff88" transparent opacity={0.9} depthWrite={false} />
      </mesh>
      {/* Vertical arm */}
      <mesh position={[x, y, 0]}>
        <planeGeometry args={[lineW, armLen * 2]} />
        <meshBasicMaterial color="#00ff88" transparent opacity={0.9} depthWrite={false} />
      </mesh>
    </group>
  )
}


// ---------------------------------------------------------------------------
// Single interactive panel
// ---------------------------------------------------------------------------
function InteractivePanel({
  id, position, rotation, texture, panelW, panelH,
  sliceIndex, sliceMin, sliceMax,
  onSliceChange, crosshairUV, inXR
}) {
  const frameW  = panelW + 0.008
  const frameH  = panelH + 0.008
  const borderW = panelW + 0.012
  const borderH = panelH + 0.012

  // Navigation controls spacing
  const ctrlY = -(panelH / 2) - 0.035
  const labelText = `${id.toUpperCase()} ${sliceIndex ?? '?'} / ${sliceMax ?? '?'}`

  return (
    <group position={position} rotation={rotation}>
      {/* Thin cyan border */}
      <mesh position={[0, 0, -0.003]}>
        <planeGeometry args={[borderW, borderH]} />
        <meshBasicMaterial color={BORDER_COLOR} transparent opacity={0.55} depthWrite={false} />
      </mesh>

      {/* Dark navy backing frame */}
      <mesh position={[0, 0, -0.002]}>
        <planeGeometry args={[frameW, frameH]} />
        <meshBasicMaterial color={FRAME_COLOR} />
      </mesh>

      {/* MRI image plane */}
      {texture ? (
        <mesh>
          <planeGeometry args={[panelW, panelH]} />
          <meshBasicMaterial map={texture} toneMapped={false} />
        </mesh>
      ) : (
        <group>
          <mesh>
            <planeGeometry args={[panelW, panelH]} />
            <meshBasicMaterial color="#0d1a2a" />
          </mesh>
          <Text
            position={[0, 0, 0.001]}
            fontSize={panelW * 0.07}
            color="#475569"
            anchorX="center"
            anchorY="middle"
          >
            {id.toUpperCase() + '\nLOADING...'}
          </Text>
        </group>
      )}

      {/* Crosshair overlay */}
      <Crosshair crosshairUV={crosshairUV} panelW={panelW} panelH={panelH} />

      {/* Slice label */}
      <Text
        position={[0, panelH / 2 + 0.016, 0.001]}
        fontSize={0.014}
        color="#0ea5e9"
        anchorX="center"
        anchorY="middle"
        letterSpacing={0.02}
      >
        {labelText}
      </Text>

      {/* Navigation controls */}
      <NavButton
        position={[-(panelW / 2 - BTN_W / 2 + 0.005), ctrlY, 0]}
        label="◀"
        disabled={sliceIndex <= sliceMin}
        onPress={() => onSliceChange(Math.max(sliceMin, (sliceIndex ?? 0) - 1))}
      />
      <NavButton
        position={[(panelW / 2 - BTN_W / 2 + 0.005), ctrlY, 0]}
        label="▶"
        disabled={sliceIndex >= sliceMax}
        onPress={() => onSliceChange(Math.min(sliceMax, (sliceIndex ?? 0) + 1))}
      />
      {/* Jump ±5 buttons for faster navigation */}
      <NavButton
        position={[-(panelW / 2 - BTN_W / 2 + 0.005) - BTN_W - 0.005, ctrlY, 0]}
        label="⏪"
        width={BTN_W * 0.8}
        disabled={sliceIndex <= sliceMin}
        onPress={() => onSliceChange(Math.max(sliceMin, (sliceIndex ?? 0) - 5))}
      />
      <NavButton
        position={[(panelW / 2 - BTN_W / 2 + 0.005) + BTN_W + 0.005, ctrlY, 0]}
        label="⏩"
        width={BTN_W * 0.8}
        disabled={sliceIndex >= sliceMax}
        onPress={() => onSliceChange(Math.min(sliceMax, (sliceIndex ?? 0) + 5))}
      />
    </group>
  )
}


// ---------------------------------------------------------------------------
// Main exported component
// ---------------------------------------------------------------------------
export default function SlicePanels({
  jobId, visible,
  axialSlice, coronalSlice,
  onAxialSliceChange, onCoronalSliceChange,
  sliceMeta,
  crosshairAxialUV, crosshairCoronalUV,
}) {
  const inXR = useXR((s) => !!s.session)

  // Load slice textures
  const { texture: axialTex, aspect: axialAspect } = useSliceLoader(jobId, 'axial', axialSlice)
  const { texture: coronalTex, aspect: coronalAspect } = useSliceLoader(jobId, 'coronal', coronalSlice)

  // Fallback: if jobId is 'share', load static previews as before
  const [shareTex, setShareTex] = useState({})
  const shareTexRef = useRef({})

  useEffect(() => {
    if (jobId !== 'share') return
    let cancelled = false
    const pathParts = window.location.pathname.split('/')
    if (pathParts.length < 3 || pathParts[1] !== 's') return
    const token = pathParts[2]

    const loader = new THREE.TextureLoader()
    const loaded = {}
    Promise.all(
      ['axial', 'coronal'].map((view) =>
        new Promise((resolve) => {
          loader.load(
            `/s/${token}/preview_${view}.png`,
            (tex) => {
              if (cancelled) { tex.dispose(); resolve(); return }
              tex.colorSpace = THREE.SRGBColorSpace
              tex.minFilter  = THREE.LinearFilter
              tex.magFilter  = THREE.LinearFilter
              tex.needsUpdate = true
              tex.userData = { aspect: tex.image.width / Math.max(tex.image.height, 1) }
              loaded[view] = tex
              shareTexRef.current[view] = tex
              resolve()
            },
            undefined,
            () => resolve()
          )
        })
      )
    ).then(() => { if (!cancelled) setShareTex(loaded) })

    return () => {
      cancelled = true
      Object.values(shareTexRef.current).forEach((t) => t.dispose())
      shareTexRef.current = {}
      setShareTex({})
    }
  }, [jobId])

  if (!visible) return null

  const isShare = jobId === 'share'
  const panels = inXR ? VR_PANELS : DESKTOP_PANELS
  const ranges = sliceMeta?.slice_ranges

  return (
    <>
      {panels.map(({ id, position, rotation }) => {
        let panelW = inXR ? PANEL_W * XR_SCALE : PANEL_W
        let panelH = inXR ? PANEL_H * XR_SCALE : PANEL_H

        let tex, aspect
        if (isShare) {
          tex = shareTex[id]
          aspect = tex?.userData?.aspect
        } else {
          tex = id === 'axial' ? axialTex : coronalTex
          aspect = id === 'axial' ? axialAspect : coronalAspect
        }

        if (aspect) {
          if (aspect > 1) panelH = panelW / aspect
          else panelW = panelH * aspect
        }

        const sliceIndex = id === 'axial' ? axialSlice : coronalSlice
        const sliceMin = ranges ? ranges[id][0] : 0
        const sliceMax = ranges ? ranges[id][1] : 0
        const onSliceChange = id === 'axial' ? onAxialSliceChange : onCoronalSliceChange
        const crosshairUV = id === 'axial' ? crosshairAxialUV : crosshairCoronalUV

        if (isShare) {
          // Share mode: static preview only (no navigation)
          return (
            <group key={id} position={position} rotation={rotation}>
              <mesh position={[0, 0, -0.003]}>
                <planeGeometry args={[panelW + 0.012, panelH + 0.012]} />
                <meshBasicMaterial color={BORDER_COLOR} transparent opacity={0.55} depthWrite={false} />
              </mesh>
              <mesh position={[0, 0, -0.002]}>
                <planeGeometry args={[panelW + 0.008, panelH + 0.008]} />
                <meshBasicMaterial color={FRAME_COLOR} />
              </mesh>
              {tex ? (
                <mesh>
                  <planeGeometry args={[panelW, panelH]} />
                  <meshBasicMaterial map={tex} toneMapped={false} />
                </mesh>
              ) : (
                <group>
                  <mesh>
                    <planeGeometry args={[panelW, panelH]} />
                    <meshBasicMaterial color="#0d1a2a" />
                  </mesh>
                  <Text position={[0, 0, 0.001]} fontSize={panelW * 0.08} color="#475569" anchorX="center" anchorY="middle">
                    PREVIEW{'\n'}UNAVAILABLE
                  </Text>
                </group>
              )}
            </group>
          )
        }

        return (
          <InteractivePanel
            key={id}
            id={id}
            position={position}
            rotation={rotation}
            texture={tex}
            panelW={panelW}
            panelH={panelH}
            sliceIndex={sliceIndex}
            sliceMin={sliceMin}
            sliceMax={sliceMax}
            onSliceChange={onSliceChange}
            crosshairUV={crosshairUV}
            inXR={inXR}
          />
        )
      })}
    </>
  )
}
