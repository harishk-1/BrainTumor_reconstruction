/**
 * SlicePlanes.jsx
 *
 * Two lightweight semi-transparent planes inside the 3D brain that show
 * the physical position of the current axial and coronal MRI slices.
 *
 * Coordinate chain (derived from src/export.py):
 *   voxel → affine → RAS_mm → (- origin) → centred_RAS_mm → (@ RAS_TO_GLTF^T) → gltf_mm → (* 0.001) → gltf_m
 *
 * These planes are children of the brain's HandleTarget group (spinGroup),
 * so they automatically follow rotation, scale and position of the brain.
 */
import { useMemo } from 'react'
import * as THREE from 'three'

// Plane colours – restrained, distinguishable
const AXIAL_COLOR   = '#0ea5e9'   // cyan-blue
const CORONAL_COLOR = '#f97316'   // amber-orange
const PLANE_OPACITY = 0.20

/**
 * Convert a voxel coordinate to glTF model-local position (metres).
 *
 * @param {number[]} voxel - [i, j, k] voxel indices
 * @param {number[][]} affine - 4x4 NIfTI affine (voxel→RAS mm)
 * @param {number[]} origin - glb_origin_ras_mm [R, A, S]
 * @param {number[][]} rasToGltf - 3x3 RAS_TO_GLTF matrix
 * @returns {THREE.Vector3} position in glTF metres
 */
export function voxelToGltf(voxel, affine, origin, rasToGltf) {
  // Step 1: voxel → RAS mm via affine
  const [i, j, k] = voxel
  const ras = [
    affine[0][0] * i + affine[0][1] * j + affine[0][2] * k + affine[0][3],
    affine[1][0] * i + affine[1][1] * j + affine[1][2] * k + affine[1][3],
    affine[2][0] * i + affine[2][1] * j + affine[2][2] * k + affine[2][3],
  ]

  // Step 2: centre on brain origin
  const centred = [
    ras[0] - origin[0],
    ras[1] - origin[1],
    ras[2] - origin[2],
  ]

  // Step 3: rotate to glTF frame (centred @ rasToGltf^T)
  const gltf_mm = [
    centred[0] * rasToGltf[0][0] + centred[1] * rasToGltf[0][1] + centred[2] * rasToGltf[0][2],
    centred[0] * rasToGltf[1][0] + centred[1] * rasToGltf[1][1] + centred[2] * rasToGltf[1][2],
    centred[0] * rasToGltf[2][0] + centred[1] * rasToGltf[2][1] + centred[2] * rasToGltf[2][2],
  ]

  // Step 4: mm → metres
  return new THREE.Vector3(gltf_mm[0] * 0.001, gltf_mm[1] * 0.001, gltf_mm[2] * 0.001)
}

/**
 * Convert a glTF model-local position (metres) back to voxel coordinates.
 * Exact inverse of voxelToGltf.
 *
 * @param {THREE.Vector3} gltfPos - position in glTF model-local metres
 * @param {number[][]} affine - 4x4 NIfTI affine
 * @param {number[]} origin - glb_origin_ras_mm
 * @param {number[][]} rasToGltf - 3x3 RAS_TO_GLTF matrix
 * @returns {number[]} [i, j, k] voxel coordinates (float, caller should round)
 */
export function gltfToVoxel(gltfPos, affine, origin, rasToGltf) {
  // Step 1: metres → mm
  const gltf_mm = [gltfPos.x * 1000, gltfPos.y * 1000, gltfPos.z * 1000]

  // Step 2: inverse of RAS_TO_GLTF rotation
  // Since RAS_TO_GLTF is orthogonal, inverse = transpose
  const centred = [
    gltf_mm[0] * rasToGltf[0][0] + gltf_mm[1] * rasToGltf[1][0] + gltf_mm[2] * rasToGltf[2][0],
    gltf_mm[0] * rasToGltf[0][1] + gltf_mm[1] * rasToGltf[1][1] + gltf_mm[2] * rasToGltf[2][1],
    gltf_mm[0] * rasToGltf[0][2] + gltf_mm[1] * rasToGltf[1][2] + gltf_mm[2] * rasToGltf[2][2],
  ]

  // Step 3: add back origin → RAS mm
  const ras = [
    centred[0] + origin[0],
    centred[1] + origin[1],
    centred[2] + origin[2],
  ]

  // Step 4: inverse affine → voxel
  const A = [
    [affine[0][0], affine[0][1], affine[0][2]],
    [affine[1][0], affine[1][1], affine[1][2]],
    [affine[2][0], affine[2][1], affine[2][2]],
  ]
  const t = [affine[0][3], affine[1][3], affine[2][3]]

  const det =
    A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
    A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
    A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
  if (Math.abs(det) < 1e-12) return [0, 0, 0]

  const invDet = 1.0 / det
  const Ainv = [
    [
      (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * invDet,
      (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * invDet,
      (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * invDet,
    ],
    [
      (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * invDet,
      (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * invDet,
      (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * invDet,
    ],
    [
      (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * invDet,
      (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * invDet,
      (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * invDet,
    ],
  ]

  const diff = [ras[0] - t[0], ras[1] - t[1], ras[2] - t[2]]
  return [
    Ainv[0][0] * diff[0] + Ainv[0][1] * diff[1] + Ainv[0][2] * diff[2],
    Ainv[1][0] * diff[0] + Ainv[1][1] * diff[1] + Ainv[1][2] * diff[2],
    Ainv[2][0] * diff[0] + Ainv[2][1] * diff[1] + Ainv[2][2] * diff[2],
  ]
}

/**
 * Compute plane position, extent and orientation quaternion from slice metadata.
 */
function computePlaneGeom(sliceMeta, view, index) {
  if (!sliceMeta || index === null || index === undefined) return null

  const { affine, shape, origin, rasToGltf } = sliceMeta

  let c00, c10, c01, c11
  if (view === 'axial') {
    // Axial plane: fixed z = index, spans full x and y range
    c00 = voxelToGltf([0, 0, index], affine, origin, rasToGltf)
    c10 = voxelToGltf([shape[0] - 1, 0, index], affine, origin, rasToGltf)
    c01 = voxelToGltf([0, shape[1] - 1, index], affine, origin, rasToGltf)
    c11 = voxelToGltf([shape[0] - 1, shape[1] - 1, index], affine, origin, rasToGltf)
  } else {
    // Coronal plane: fixed y = index, spans full x and z range
    c00 = voxelToGltf([0, index, 0], affine, origin, rasToGltf)
    c10 = voxelToGltf([shape[0] - 1, index, 0], affine, origin, rasToGltf)
    c01 = voxelToGltf([0, index, shape[2] - 1], affine, origin, rasToGltf)
    c11 = voxelToGltf([shape[0] - 1, index, shape[2] - 1], affine, origin, rasToGltf)
  }

  const center = new THREE.Vector3().addVectors(c00, c11).multiplyScalar(0.5)
  const sizeW = c00.distanceTo(c10)
  const sizeH = c00.distanceTo(c01)

  // Construct orthonormal basis
  const edgeX = new THREE.Vector3().subVectors(c10, c00).normalize()
  const edgeY = new THREE.Vector3().subVectors(c01, c00).normalize()
  const normal = new THREE.Vector3().crossVectors(edgeX, edgeY).normalize()
  const orthoY = new THREE.Vector3().crossVectors(normal, edgeX).normalize()

  const rotMat = new THREE.Matrix4().makeBasis(edgeX, orthoY, normal)
  const quat = new THREE.Quaternion().setFromRotationMatrix(rotMat)

  return { center, sizeW, sizeH, quat }
}

/**
 * Single slice plane indicator with semi-transparent fill and crisp border.
 */
function SlicePlane({ geom, color, opacity }) {
  if (!geom) return null
  const { center, sizeW, sizeH, quat } = geom

  return (
    <group position={center} quaternion={quat} raycast={() => null}>
      <mesh raycast={() => null}>
        <planeGeometry args={[sizeW, sizeH]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={opacity}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      {/* Crisp colored border */}
      <lineSegments raycast={() => null}>
        <edgesGeometry args={[new THREE.PlaneGeometry(sizeW, sizeH)]} />
        <lineBasicMaterial color={color} transparent opacity={Math.min(1, opacity * 3.5)} />
      </lineSegments>
    </group>
  )
}

export default function SlicePlanes({
  sliceMeta, axialSlice, coronalSlice, visible
}) {
  const parsed = useMemo(() => {
    if (!sliceMeta) return null
    return {
      affine: sliceMeta.affine,
      shape: sliceMeta.shape,
      origin: sliceMeta.glb_origin_ras_mm,
      rasToGltf: sliceMeta.ras_to_gltf,
    }
  }, [sliceMeta])

  const axialGeom = useMemo(
    () => computePlaneGeom(parsed, 'axial', axialSlice),
    [parsed, axialSlice]
  )
  const coronalGeom = useMemo(
    () => computePlaneGeom(parsed, 'coronal', coronalSlice),
    [parsed, coronalSlice]
  )

  if (!visible || !parsed) return null

  return (
    <group raycast={() => null}>
      <SlicePlane geom={axialGeom} color={AXIAL_COLOR} opacity={PLANE_OPACITY} />
      <SlicePlane geom={coronalGeom} color={CORONAL_COLOR} opacity={PLANE_OPACITY} />
    </group>
  )
}
