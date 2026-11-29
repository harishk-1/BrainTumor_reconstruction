/**
 * PresentationRig.jsx
 *
 * Master presentation group that enables the entire NEXERA 3D presentation
 * to be repositioned as a single assembly in VR.
 *
 * Features:
 *   - "Place in Front of Me" – snaps the whole rig in front of the current headset wearer
 *   - "Move Layout" mode   – grab a handle to freely reposition the rig
 *   - "Lock Layout"         – locks rig position; individual brain interaction continues
 *   - Recenter HUD button  – always-accessible button near the user's peripheral view
 *
 * Orientation Reference:
 *   All presentation components (brain anterior, control panel, measurements, slice panels)
 *   have their front faces oriented in the rig's local +Z direction.
 *   When the rig is placed in front of the wearer, local +Z must point directly back
 *   towards the wearer's head (direction -fwd).
 *   In Three.js Y-up coordinates, rotating (0,0,1) by yaw around Y yields (sin(yaw), 0, cos(yaw)).
 *   Equating (sin(yaw), 0, cos(yaw)) = (-fwd.x, 0, -fwd.z) gives:
 *     yaw = Math.atan2(-fwd.x, -fwd.z)
 *   This ensures the front of the brain and unmirrored panels always face the user.
 */
import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import { useXR } from '@react-three/xr'
import { Text, Billboard } from '@react-three/drei'
import * as THREE from 'three'

// ── defaults (metres) ──────────────────────────────────────────────
const COMFORTABLE_DISTANCE = 0.75   // distance in front of headset
const VERTICAL_OFFSET      = -0.20  // rig center comfortably below eye level
const HANDLE_COLOR_ACTIVE  = '#f59e0b'

// ── context so children can check layout lock state ────────────────
const RigContext = createContext({
  locked: true,
  moveMode: false,
  placeInFront: () => {},
  toggleLock: () => {},
  toggleMoveMode: () => {}
})
export const useRigState = () => useContext(RigContext)

// ── helper: extract horizontal forward from a quaternion ───────────
function getHorizontalForward(quaternion) {
  // In Three.js, camera's viewing direction is along local -Z
  const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(quaternion)
  fwd.y = 0
  if (fwd.lengthSq() < 1e-6) {
    fwd.set(0, 0, -1)
  } else {
    fwd.normalize()
  }
  return fwd
}

// ── helper: compute rig placement from active XR camera ────────────
export function computePlacement(xrCamera) {
  // Ensure world matrix is fresh
  xrCamera.updateMatrixWorld(true)

  // World position of the headset
  const headPos = new THREE.Vector3()
  xrCamera.getWorldPosition(headPos)

  // World quaternion of the headset
  const headQuat = new THREE.Quaternion()
  xrCamera.getWorldQuaternion(headQuat)

  // Horizontal forward (ignore head pitch/roll)
  const fwd = getHorizontalForward(headQuat)

  // Target position: in front of user along facing direction, comfortably below eye level
  const targetPos = new THREE.Vector3()
    .copy(headPos)
    .addScaledVector(fwd, COMFORTABLE_DISTANCE)
  targetPos.y += VERTICAL_OFFSET

  // Orientation: rig local +Z (front of brain and panels) must point towards user (-fwd)
  // yaw = Math.atan2(-fwd.x, -fwd.z)
  const yaw = Math.atan2(-fwd.x, -fwd.z)

  return { position: targetPos, yaw, headPos, fwd }
}

// ══════════════════════════════════════════════════════════════════════
export default function PresentationRig({ children }) {
  const rigRef = useRef()
  const inXR = useXR((s) => !!s.session)

  // state
  const [locked, setLocked] = useState(true)
  const [moveMode, setMoveMode] = useState(false)

  // Placement triggers handled inside useFrame for frame-accurate WebXR camera pose
  const needsPlacementRef = useRef(false)
  const settledFramesRef = useRef(0)
  const hasPlacedRef = useRef(false)

  // Grab state for Move Layout
  const grabState = useRef({
    active: false,
    startControllerPos: new THREE.Vector3(),
    startRigPos: new THREE.Vector3(),
    startRigYaw: 0,
  })

  // Trigger placement
  const placeInFront = useCallback(() => {
    needsPlacementRef.current = true
  }, [])

  // On entering/exiting XR
  useEffect(() => {
    if (inXR) {
      hasPlacedRef.current = false
      settledFramesRef.current = 0
      needsPlacementRef.current = true
    } else {
      hasPlacedRef.current = false
      needsPlacementRef.current = false
      setLocked(true)
      setMoveMode(false)
      if (rigRef.current) {
        rigRef.current.position.set(0, 0, 0)
        rigRef.current.rotation.set(0, 0, 0)
      }
    }
  }, [inXR])

  // Toggle Lock / Move
  const toggleLock = useCallback(() => {
    setLocked((prev) => {
      if (!prev) {
        setMoveMode(false)
        grabState.current.active = false
      }
      return !prev
    })
  }, [])

  const toggleMoveMode = useCallback(() => {
    if (locked) return
    setMoveMode((prev) => {
      if (prev) grabState.current.active = false
      return !prev
    })
  }, [locked])

  // Handle pointer interactions for Move Layout handle
  const onHandlePointerDown = useCallback((e) => {
    if (!moveMode || locked) return
    e.stopPropagation()
    e.target.setPointerCapture?.(e.pointerId)
    const gs = grabState.current
    gs.active = true
    gs.startControllerPos.copy(e.point)
    if (rigRef.current) {
      gs.startRigPos.copy(rigRef.current.position)
      gs.startRigYaw = rigRef.current.rotation.y
    }
  }, [moveMode, locked])

  const onHandlePointerUp = useCallback((e) => {
    e.target.releasePointerCapture?.(e.pointerId)
    grabState.current.active = false
  }, [])

  const onHandlePointerMove = useCallback((e) => {
    const gs = grabState.current
    if (!gs.active || !rigRef.current) return
    e.stopPropagation()
    const delta = new THREE.Vector3().subVectors(e.point, gs.startControllerPos)
    rigRef.current.position.copy(gs.startRigPos).add(delta)

    // Gentle yaw rotation around Y when moving controller horizontally around the rig
    const prevVec = new THREE.Vector2(gs.startControllerPos.x - gs.startRigPos.x, gs.startControllerPos.z - gs.startRigPos.z)
    const currVec = new THREE.Vector2(e.point.x - rigRef.current.position.x, e.point.z - rigRef.current.position.z)
    if (prevVec.lengthSq() > 0.01 && currVec.lengthSq() > 0.01) {
      const angle = Math.atan2(currVec.y, currVec.x) - Math.atan2(prevVec.y, prevVec.x)
      rigRef.current.rotation.y = gs.startRigYaw - angle
    }
  }, [])

  // useFrame: updates placement during active WebXR animation frames using live XR camera
  useFrame((state) => {
    if (!inXR || !rigRef.current) return

    // Auto-place after WebXR tracking pose settles (~10 frames)
    if (!hasPlacedRef.current) {
      settledFramesRef.current += 1
      if (settledFramesRef.current >= 10) {
        needsPlacementRef.current = true
        hasPlacedRef.current = true
      }
    }

    if (needsPlacementRef.current) {
      const cam = state.gl.xr.isPresenting ? state.gl.xr.getCamera() : state.camera
      const { position, yaw } = computePlacement(cam)
      rigRef.current.position.copy(position)
      rigRef.current.rotation.set(0, yaw, 0)
      rigRef.current.updateMatrixWorld(true)
      needsPlacementRef.current = false
    }
  })

  const ctxValue = { locked, moveMode, placeInFront, toggleLock, toggleMoveMode }

  if (!inXR) {
    // Desktop: rig at origin, no wrapper controls needed, pass-through
    return (
      <RigContext.Provider value={ctxValue}>
        <group ref={rigRef}>
          {children}
        </group>
      </RigContext.Provider>
    )
  }

  return (
    <RigContext.Provider value={ctxValue}>
      <group ref={rigRef}>
        {children}

        {/* ── Move Handle (visible only in Move Mode) ─────────── */}
        {moveMode && (
          <group position={[0, 0.40, 0]}>
            <mesh
              onPointerDown={onHandlePointerDown}
              onPointerUp={onHandlePointerUp}
              onPointerMove={onHandlePointerMove}
            >
              <octahedronGeometry args={[0.06, 2]} />
              <meshBasicMaterial
                color={HANDLE_COLOR_ACTIVE}
                transparent
                opacity={0.85}
                wireframe
              />
            </mesh>
            {/* Invisible larger hit sphere for easy controller targeting */}
            <mesh
              onPointerDown={onHandlePointerDown}
              onPointerUp={onHandlePointerUp}
              onPointerMove={onHandlePointerMove}
              visible={false}
            >
              <sphereGeometry args={[0.12, 16, 16]} />
              <meshBasicMaterial />
            </mesh>
            <Billboard position={[0, 0.10, 0]}>
              <Text
                fontSize={0.024}
                color="#fbbf24"
                anchorX="center"
                anchorY="middle"
              >
                GRAB TO MOVE
              </Text>
            </Billboard>
          </group>
        )}

        {/* ── Layout status indicator ─────────────────────────── */}
        <group position={[0, 0.48, 0]}>
          <Billboard>
            <Text
              fontSize={0.018}
              color={locked ? '#22c55e' : '#f59e0b'}
              anchorX="center"
              anchorY="middle"
            >
              {locked ? '🔒 Layout Locked' : '🔓 Layout Unlocked'}
            </Text>
          </Billboard>
        </group>
      </group>

      {/* ── Recenter HUD – follows head in peripheral view ────── */}
      <RecenterHUD placeInFront={placeInFront} />
    </RigContext.Provider>
  )
}

// ══════════════════════════════════════════════════════════════════════
// RecenterHUD: a small button that stays in the user's peripheral view
// so a new headset wearer can always find and click "Recenter".
// It is NOT inside the rig; it updates position each frame relative
// to the XR camera so it is always accessible.
// ══════════════════════════════════════════════════════════════════════
function RecenterHUD({ placeInFront }) {
  const groupRef = useRef()
  const [hover, setHover] = useState(false)

  useFrame((state) => {
    if (!groupRef.current) return
    const cam = state.gl.xr.isPresenting ? state.gl.xr.getCamera() : state.camera
    cam.updateMatrixWorld(true)

    const headPos = new THREE.Vector3()
    cam.getWorldPosition(headPos)
    const headQuat = new THREE.Quaternion()
    cam.getWorldQuaternion(headQuat)

    const fwd = getHorizontalForward(headQuat)
    // Left vector: up x fwd
    const up = new THREE.Vector3(0, 1, 0)
    const left = new THREE.Vector3().crossVectors(up, fwd).normalize()

    // Position: 0.50m forward, 0.25m to the left, 0.22m below eye level
    const pos = new THREE.Vector3()
      .copy(headPos)
      .addScaledVector(fwd, 0.50)
      .addScaledVector(left, 0.25)
    pos.y -= 0.22

    groupRef.current.position.copy(pos)

    // In Three.js, Object3D.lookAt(target) orients non-camera objects so their local +Z axis
    // points directly at target. Pointing +Z at headPos ensures the button front and Text face
    // the user's viewpoint directly and read normally from left to right (unmirrored).
    groupRef.current.lookAt(headPos)
  })

  return (
    <group ref={groupRef}>
      {/* 3D button box with depth for reliable controller raycasting */}
      <mesh
        onClick={(e) => {
          e.stopPropagation()
          placeInFront()
        }}
        onPointerOver={() => setHover(true)}
        onPointerOut={() => setHover(false)}
      >
        <boxGeometry args={[0.15, 0.05, 0.015]} />
        <meshBasicMaterial
          color={hover ? '#0284c7' : '#0f172a'}
          transparent
          opacity={hover ? 0.95 : 0.85}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      {/* Cyan outline border */}
      <mesh position={[0, 0, -0.001]}>
        <boxGeometry args={[0.155, 0.055, 0.012]} />
        <meshBasicMaterial color="#0ea5e9" transparent opacity={0.6} depthWrite={false} />
      </mesh>
      {/* Centered unmirrored label facing the user (+Z) */}
      <Text
        position={[0, 0, 0.012]}
        fontSize={0.016}
        color="#ffffff"
        anchorX="center"
        anchorY="middle"
        depthTest={false}
        renderOrder={100}
      >
        ⟳ RECENTER
      </Text>
    </group>
  )
}
