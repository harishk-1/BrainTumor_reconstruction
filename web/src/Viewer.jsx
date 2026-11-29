import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Text, useGLTF, Line, Billboard, Grid } from '@react-three/drei'
import { XR, createXRStore, useXR } from '@react-three/xr'
import { Handle, HandleTarget } from '@react-three/handle'
import * as THREE from 'three'
import SlicePanels from './SlicePanels.jsx'
import SlicePlanes, { gltfToVoxel } from './SlicePlanes.jsx'
import PresentationRig, { useRigState } from './PresentationRig.jsx'

// One store for the whole app: App.jsx calls xrStore.enterVR() / enterAR().
export const xrStore = createXRStore()

export const prettyName = (k) => k.replace(/^tumor_/, '').replace(/_/g, ' ')
const BRAIN_OPACITY_STEPS = [0.08, 0.22, 0.4, 0.7, 1.0]

// Brain position within the PresentationRig (local coords).
// In XR the rig itself is placed by PresentationRig's "Place in Front" logic,
// so these are rig-local offsets rather than world positions.
const XR_LOCAL_POS = [0, 0, 0]          // brain at rig origin
const XR_SCALE = 1.8                    // brain is ~17 cm real size; 1.8x is comfortable at arm's length

// Applied while the model is grabbed: follow the handle's rotation/scale, with uniform scale limits.
function applyGrab(state, target) {
  target.position.copy(state.current.position)
  target.quaternion.copy(state.current.quaternion)
  target.scale.setScalar(THREE.MathUtils.clamp(state.current.scale.x, 0.6, 6))
}

// glTF frame (see src/export.py): metres, Y-up, +Z = anterior (towards the viewer), -X = patient's right.
function Model({
  url, layers, styles, onLayerChange, summary, showGrid, onGridChange,
  measuring, onMeasuringChange, showSlices, onSlicesChange,
  inspecting, onInspectingChange, onInspectPoint,
  showPlanes, onShowPlanesChange,
  sliceMeta, axialSlice, coronalSlice,
}) {
  const inXR = useXR((s) => !!s.session)
  const { scene } = useGLTF(url)
  const outer = useRef()          // HandleTarget group: rotated / scaled by grabbing it in VR
  const spinGroup = useRef()      // inner group: turntable spin, independent of grabbing
  const [showMeasurements, setShowMeasurements] = useState(false)
  const [pts, setPts] = useState([])
  const [inspectMarker, setInspectMarker] = useState(null)

  // Access rig state to know when layout manipulation is active
  const { locked, moveMode, placeInFront, toggleLock, toggleMoveMode } = useRigState()

  // Disable brain grab interactions when moveMode or inspecting is active
  const brainGrabEnabled = inXR && !measuring && !moveMode && !inspecting

  useEffect(() => { if (!measuring) setPts([]) }, [measuring])
  useEffect(() => { if (!inspecting) setInspectMarker(null) }, [inspecting])

  const keyOf = (mesh) => {
    if (!mesh) return undefined
    const keys = Object.keys(layers)
    let found = keys.find((k) => mesh.name === k || mesh.parent?.name === k)
    if (found) return found
    found = keys.find((k) => mesh.name?.startsWith(k) || mesh.parent?.name?.startsWith(k))
    if (found) return found
    let p = mesh.parent
    while (p && p !== scene) {
      found = keys.find((k) => p.name === k || p.name?.startsWith(k))
      if (found) return found
      p = p.parent
    }
    return undefined
  }

  const handlePointerDown = (e) => {
    if (moveMode) return

    // Find the nearest intersection that belongs to a currently visible anatomical layer
    let validHit = null

    if (e.intersections && e.intersections.length > 0) {
      for (const hit of e.intersections) {
        const obj = hit.object
        if (!obj || !obj.isMesh || !obj.visible) continue
        const key = keyOf(obj)
        if (key && layers[key]?.visible) {
          validHit = hit
          break
        }
      }
    }

    if (!validHit && e.object && e.object.isMesh && e.object.visible) {
      const key = keyOf(e.object)
      if (key && layers[key]?.visible) {
        validHit = e
      }
    }

    // If no visible anatomical surface was hit, do not place a point
    if (!validHit || !validHit.point) return

    if (measuring) {
      e.stopPropagation()
      const pt = scene.worldToLocal(validHit.point.clone())
      setPts(prev => prev.length === 2 ? [pt] : [...prev, pt])
    } else if (inspecting) {
      e.stopPropagation()
      const pt = scene.worldToLocal(validHit.point.clone())
      setInspectMarker(pt)
      if (onInspectPoint) onInspectPoint(pt)
    }
  }

  // Collect meshes once per scene and give them a draw order: smaller (inner) first, brain shell last.
  const meshes = useMemo(() => {
    const list = []
    scene.traverse((o) => {
      if (o.isMesh) {
        list.push(o)
        // Ensure mesh raycasting respects visibility so hidden anatomical layers cannot intercept raycasts
        o.raycast = function (raycaster, intersects) {
          if (!this.visible) return
          THREE.Mesh.prototype.raycast.call(this, raycaster, intersects)
        }
      }
    })
    const size = new THREE.Vector3()
    list.forEach((m) => {
      m.geometry.computeBoundingBox()
      m.geometry.boundingBox.getSize(size)
      m.userData.vol = size.x * size.y * size.z
    })
    list.sort((a, b) => a.userData.vol - b.userData.vol)
    list.forEach((m, i) => { m.renderOrder = i })
    return list
  }, [scene])

  // Invisible grab proxy: a sphere just larger than the brain, so grabbing works anywhere on/near it.
  const grabRadius = useMemo(() => {
    const size = new THREE.Box3().setFromObject(scene).getSize(new THREE.Vector3())
    return Math.max(0.08, Math.max(size.x, size.y, size.z) * 0.55)
  }, [scene])

  // Apply visibility / opacity from React state to the three.js materials and pointer event targets.
  useEffect(() => {
    for (const m of meshes) {
      const key = keyOf(m)
      const st = key && layers[key]
      if (!st) continue
      m.visible = st.visible
      m.pointerEvents = st.visible ? 'auto' : 'none'
      if (m.parent && m.parent !== scene) {
        m.parent.visible = st.visible
        m.parent.pointerEvents = st.visible ? 'auto' : 'none'
      }
      const mat = m.material
      mat.opacity = st.opacity
      mat.transparent = st.opacity < 1
      mat.depthWrite = st.opacity >= 1          // layered transparency is ordered via renderOrder
      mat.side = key === 'brain' ? THREE.FrontSide : THREE.DoubleSide
      mat.metalness = 0
      mat.roughness = key === 'brain' ? 0.85 : 0.5
      mat.flatShading = false
      mat.needsUpdate = true
    }
  }, [meshes, layers])

  const resetModel = useCallback(() => {
    const g = outer.current
    if (!g) return
    g.quaternion.identity()
    if (inXR) { g.position.set(...XR_LOCAL_POS); g.scale.setScalar(XR_SCALE) }
    else { g.position.set(0, 0, 0); g.scale.setScalar(1) }
    spinGroup.current?.rotation.set(0, 0, 0)
  }, [inXR])
  useEffect(() => { resetModel() }, [resetModel, url])      // on session start/end and on a new scan

  const cycleBrain = () => {
    const cur = layers.brain?.opacity ?? 0.22
    const next = BRAIN_OPACITY_STEPS.find((v) => v > cur + 1e-6) ?? BRAIN_OPACITY_STEPS[0]
    onLayerChange('brain', { opacity: next, visible: true })
  }

  const keys = Object.keys(layers)
  const rowY = (i) => -0.2 - i * 0.065

  return (
    <>
      {/* Grid — positioned relative to brain within the rig */}
      {showGrid && (
        <group position={inXR ? [XR_LOCAL_POS[0], XR_LOCAL_POS[1] - 0.2, XR_LOCAL_POS[2]] : [0, -0.2, 0]}>
          <Grid infiniteGrid fadeDistance={4} cellColor="#334" sectionColor="#556" cellThickness={0.8} sectionThickness={1.2} />
        </group>
      )}

      {/* Floating Measurements Panel in XR */}
      {inXR && showMeasurements && (() => {
        // Parse summary lines so we can lay them out individually with tight control
        const lines = (summary || 'No tumor mask loaded.').split('\n')
        const FONT   = 0.016          // body font size (m)
        const LH     = FONT * 1.55    // line pitch
        const PAD_T  = 0.025          // space below title before first line
        const PAD_B  = 0.016          // bottom inner padding
        const PAD_LR = 0.016          // left/right inner padding
        const TITLE_H = 0.030         // title font size
        const TITLE_GAP = 0.008       // gap between title bottom and divider
        const PW     = 0.44           // panel inner width
        const innerH = TITLE_H + TITLE_GAP + PAD_T + lines.length * LH + PAD_B
        const PH     = innerH + 0.016 // total panel height with outer padding
        const topY   = PH / 2         // top of panel in local coords
        const firstLineY = topY - TITLE_H - TITLE_GAP - PAD_T - FONT * 0.5

        // Position relative to rig origin (brain is at rig origin)
        return (
          <group position={[0, -0.25, 0.35]} rotation={[-0.4, 0, 0]}>
            {/* Cyan border */}
            <mesh position={[0, 0, -0.003]}>
              <planeGeometry args={[PW + 0.012, PH + 0.012]} />
              <meshBasicMaterial color="#0ea5e9" transparent opacity={0.5} depthWrite={false} />
            </mesh>
            {/* Dark navy backing */}
            <mesh position={[0, 0, -0.002]}>
              <planeGeometry args={[PW, PH]} />
              <meshBasicMaterial color="#08111c" />
            </mesh>
            {/* Title */}
            <Text
              position={[0, topY - TITLE_H * 0.5 - PAD_LR * 0.5, 0.001]}
              fontSize={TITLE_H}
              color="#0ea5e9"
              anchorX="center"
              anchorY="middle"
              letterSpacing={0.04}
            >
              TUMOR MEASUREMENTS
            </Text>
            {/* Divider line under title */}
            <mesh position={[0, topY - TITLE_H - TITLE_GAP - PAD_LR * 0.5, 0.001]}>
              <planeGeometry args={[PW - 0.024, 0.0015]} />
              <meshBasicMaterial color="#0ea5e9" transparent opacity={0.35} />
            </mesh>
            {/* Body rows — each line independently positioned */}
            {lines.map((line, i) => (
              <Text
                key={i}
                position={[-PW / 2 + PAD_LR, firstLineY - i * LH, 0.001]}
                fontSize={FONT}
                color="#cfd5de"
                anchorX="left"
                anchorY="middle"
                maxWidth={PW - PAD_LR * 2}
              >
                {line}
              </Text>
            ))}
          </group>
        )
      })()}

      {/* Brain HandleTarget — individual brain rotation/scaling lives here */}
      <HandleTarget ref={outer}>
        <group ref={spinGroup}>
          <primitive object={scene} onPointerDown={handlePointerDown} />
          {/* Measurement points */}
          {pts.map((p, i) => (
            <mesh key={i} position={p} raycast={() => null}>
              <sphereGeometry args={[0.002, 16, 16]} />
              <meshBasicMaterial color="#eab308" depthTest={false} transparent opacity={0.8} />
            </mesh>
          ))}
          {pts.length === 2 && (
            <group raycast={() => null}>
              <Line points={[pts[0], pts[1]]} color="#eab308" lineWidth={3} depthTest={false} transparent opacity={0.8} />
              <Billboard position={pts[0].clone().add(pts[1]).multiplyScalar(0.5)}>
                <Text fontSize={0.012} color="#eab308" anchorX="center" anchorY="bottom" depthTest={false}>
                  {(pts[0].distanceTo(pts[1]) * 1000).toFixed(1)} mm
                </Text>
              </Billboard>
            </group>
          )}
          {/* Inspect Location marker */}
          {inspectMarker && (
            <group raycast={() => null}>
              <mesh position={inspectMarker}>
                <sphereGeometry args={[0.0025, 16, 16]} />
                <meshBasicMaterial color="#00ff88" depthTest={false} transparent opacity={0.9} />
              </mesh>
              {/* Small ring around the marker for visibility */}
              <mesh position={inspectMarker} rotation={[Math.PI / 2, 0, 0]}>
                <ringGeometry args={[0.004, 0.005, 24]} />
                <meshBasicMaterial color="#00ff88" depthTest={false} transparent opacity={0.6} side={THREE.DoubleSide} />
              </mesh>
            </group>
          )}
          {/* Slice plane position indicators (model-local coordinates, follows brain rotation & scale) */}
          <SlicePlanes
            sliceMeta={sliceMeta}
            axialSlice={axialSlice}
            coronalSlice={coronalSlice}
            visible={showPlanes}
          />
        </group>
        {brainGrabEnabled && (
          // Point at the brain and hold trigger / pinch, then move: one hand rotates, two hands scale.
          <Handle targetRef="from-context" translate="as-rotate" scale={{ uniform: true }} apply={applyGrab}>
            <mesh visible={!measuring && !inspecting}>
              <sphereGeometry args={[grabRadius, 24, 16]} />
              <meshBasicMaterial transparent opacity={0} depthWrite={false} colorWrite={false} />
            </mesh>
          </Handle>
        )}
      </HandleTarget>

      {/* VR Control Panel — positioned relative to rig origin */}
      {inXR && (
        <group position={[-0.62, 0.20, 0.05]} rotation={[0, 0.5, 0]}>
          <Text position={[0, 0.06, 0]} fontSize={0.035} color="white" anchorX="center">NEXERA 3D</Text>
          <Text position={[-0.18, 0.0, 0]} fontSize={0.014} color="#8fb4d9" anchorX="left" anchorY="top" maxWidth={0.36} lineHeight={1.3}>
            {'Grab: aim at the brain, hold trigger/pinch and move to rotate.\nTwo hands apart/together = scale.'}
          </Text>
          {keys.map((k, i) => (
            <VRButton key={k} position={[0, rowY(i) - 0.04, 0]}
              label={`${layers[k].visible ? 'Hide' : 'Show'} ${prettyName(k)}`}
              active={layers[k].visible}
              color={`rgb(${styles[k]?.rgb?.join(',') ?? '120,120,120'})`}
              onPress={() => onLayerChange(k, { visible: !layers[k].visible })} />
          ))}
          {layers.brain && (
            <VRButton position={[0, rowY(keys.length) - 0.04, 0]}
              label={`Brain opacity ${Math.round(layers.brain.opacity * 100)}%`} active color="#556" onPress={cycleBrain} />
          )}
          <VRButton position={[0, rowY(keys.length + 1) - 0.04, 0]}
            label={showMeasurements ? 'Hide Measurements' : 'Measurements'} active={showMeasurements} color="#0ea5e9" onPress={() => setShowMeasurements((s) => !s)} />
          <VRButton position={[0, rowY(keys.length + 2) - 0.04, 0]}
            label={measuring ? 'Cancel Measure' : 'Measure Distance'} active={measuring} color="#eab308" onPress={() => onMeasuringChange(!measuring)} />
          <VRButton position={[0, rowY(keys.length + 3) - 0.04, 0]}
            label={inspecting ? 'Exit Inspect' : 'Inspect Location'} active={inspecting} color="#00ff88" onPress={() => onInspectingChange(!inspecting)} />
          <VRButton position={[0, rowY(keys.length + 4) - 0.04, 0]}
            label={showGrid ? 'Hide Grid' : 'Show Grid'} active={showGrid} color="#444" onPress={() => onGridChange(!showGrid)} />
          <VRButton position={[0, rowY(keys.length + 5) - 0.04, 0]}
            label={showSlices ? 'Hide MRI Slices' : 'Show MRI Slices'} active={showSlices} color="#0e7490" onPress={() => onSlicesChange(!showSlices)} />
          <VRButton position={[0, rowY(keys.length + 6) - 0.04, 0]}
            label={showPlanes ? 'Hide Slice Planes' : 'Show Slice Planes'} active={showPlanes} color="#0055aa" onPress={() => onShowPlanesChange(!showPlanes)} />
          {/* ─── Layout Control Buttons ─── */}
          <mesh position={[0, rowY(keys.length + 7) - 0.015, 0.001]}>
            <planeGeometry args={[0.36, 0.002]} />
            <meshBasicMaterial color="#0ea5e9" transparent opacity={0.2} />
          </mesh>
          <Text position={[0, rowY(keys.length + 7) - 0.035, 0]} fontSize={0.014} color="#64748b" anchorX="center" anchorY="middle">
            LAYOUT
          </Text>
          <VRButton position={[0, rowY(keys.length + 8) - 0.04, 0]}
            label={locked ? '🔓 Unlock Layout' : '🔒 Lock Layout'} active={!locked} color={locked ? '#16a34a' : '#f59e0b'} onPress={toggleLock} />
          {!locked && (
            <VRButton position={[0, rowY(keys.length + 9) - 0.04, 0]}
              label={moveMode ? '✋ Exit Move Mode' : '✋ Move Layout'} active={moveMode} color="#f59e0b" onPress={toggleMoveMode} />
          )}
        </group>
      )}
    </>
  )
}

// A clickable 3D button; XR controller rays / hands deliver pointer events to meshes.
function VRButton({ position, label, active, color, onPress, width = 0.36 }) {
  const [hover, setHover] = useState(false)
  return (
    <group position={position}>
      <mesh onClick={onPress} onPointerOver={() => setHover(true)} onPointerOut={() => setHover(false)}>
        <boxGeometry args={[width, 0.054, 0.012]} />
        <meshBasicMaterial color={active ? color : '#2b2f36'} transparent opacity={hover ? 1 : 0.85} side={THREE.DoubleSide} />
      </mesh>
      <Text position={[0, 0, 0.008]} fontSize={0.02} color="white" anchorX="center" anchorY="middle">{label}</Text>
    </group>
  )
}

function CameraRig({ resetKey }) {
  const controls = useRef()
  const inXR = useXR((s) => !!s.session)
  useEffect(() => { controls.current?.reset() }, [resetKey])
  return <OrbitControls ref={controls} makeDefault enabled={!inXR} enableDamping target={[0, 0, 0]}
    minDistance={0.15} maxDistance={2} />
}

export default function Viewer({
  url, layers, styles, onLayerChange, resetKey, summary,
  showGrid, onGridChange, measuring, onMeasuringChange,
  showSlices, onSlicesChange, jobId,
  inspecting, onInspectingChange, onInspectPoint,
  axialSlice, coronalSlice, onAxialSliceChange, onCoronalSliceChange,
  sliceMeta, crosshairAxialUV, crosshairCoronalUV,
  showPlanes, onShowPlanesChange,
}) {
  return (
    <Canvas camera={{ position: [0, 0.04, 0.55], fov: 45, near: 0.01, far: 50 }} gl={{ antialias: true }}>
      <XR store={xrStore}>
        <hemisphereLight args={['#ffffff', '#445566', 0.9]} />
        <ambientLight intensity={0.5} />
        <directionalLight position={[0.5, 1, 1]} intensity={1.6} />
        <directionalLight position={[-0.6, -0.3, -0.8]} intensity={0.6} />
        <Suspense fallback={null}>
          <PresentationRig>
            <Model
              url={url} layers={layers} styles={styles} onLayerChange={onLayerChange}
              summary={summary} showGrid={showGrid} onGridChange={onGridChange}
              measuring={measuring} onMeasuringChange={onMeasuringChange}
              showSlices={showSlices} onSlicesChange={onSlicesChange}
              inspecting={inspecting} onInspectingChange={onInspectingChange}
              onInspectPoint={onInspectPoint}
              showPlanes={showPlanes} onShowPlanesChange={onShowPlanesChange}
              sliceMeta={sliceMeta}
              axialSlice={axialSlice}
              coronalSlice={coronalSlice}
            />
            <SlicePanels
              jobId={jobId} visible={showSlices}
              axialSlice={axialSlice} coronalSlice={coronalSlice}
              onAxialSliceChange={onAxialSliceChange}
              onCoronalSliceChange={onCoronalSliceChange}
              sliceMeta={sliceMeta}
              crosshairAxialUV={crosshairAxialUV}
              crosshairCoronalUV={crosshairCoronalUV}
            />
          </PresentationRig>
        </Suspense>
        <CameraRig resetKey={resetKey} />
      </XR>
    </Canvas>
  )
}
