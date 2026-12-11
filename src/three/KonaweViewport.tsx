import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  KONAWE_POIS,
  type GeoPoi,
} from '../data/konaweGeoData';
import {
  KONAWE_LANDMARKS,
  landmarkToGeoPoi,
} from '../data/konaweLandmarks';
import { KONAWE_CARTOON_ROADS } from '../data/konaweRoads';
import {
  isPointInKonawe,
  latLonToUtm51S,
  latLonToWorldXZ,
  worldXZToLatLon,
} from '../utils/geoProjection';
import {
  buildCartoonCarFleet,
  compileCartoonRoads,
  getLiveTrunkHalfWidthKm,
  getRoadClassScale,
  minDistSqToCompiledRoads,
  sampleCartoonCarPose,
  type CompiledCartoonRoad,
  type SampledCarPose,
} from '../utils/roadTraffic';
import {
  computePolygonsBbox,
  createLeafletTileAtlasTexture,
  createZoomedClippedTilePatch,
  type DynamicTilePatch,
  kmPerPxToLeafletZoom,
  type LeafletBasemapId,
  type StitchedTileAtlas,
  worldXZToAtlasUV,
} from './leafletTileBridge';
import {
  createCartoonToonGradient,
  createContactShadowTexture,
} from './proceduralTextures';

export interface LayerVisibility {
  pois: boolean;
  landmarks: boolean;
  labels: boolean;
}

export interface HoverTelemetry {
  lat: number;
  lon: number;
  utmE: number;
  utmN: number;
  insideKonawe: boolean;
}

export interface CameraTelemetry {
  headingDeg: number;
  distanceKm: number;
  pitchDeg: number;
  kmPerPx: number;
  scaleRatio: number;
  centerLat: number;
  centerLon: number;
  leafletZoom: number;
}

export interface SharedCameraView {
  lat: number;
  lon: number;
  distanceKm: number;
  headingDeg: number;
  pitchDeg: number;
  fovDeg: number;
}

export interface CameraFlyRequest extends SharedCameraView {
  id: number;
}

export interface MeasurePoint {
  id: string;
  lat: number;
  lon: number;
}

export interface ProjectedLabel {
  key: string;
  text: string;
  kind: GeoPoi['kind'];
  x: number;
  y: number;
  scale: number;
  visible: boolean;
}

interface KonaweViewportProps {
  basemapId: LeafletBasemapId;
  boundaryPolygons: [number, number][][];
  layers: LayerVisibility;
  initialView: SharedCameraView;
  flyRequest: CameraFlyRequest | null;
  measureMode: boolean;
  measurePoints: MeasurePoint[];
  customPolygons: [number, number][][];
  selectedPoi: GeoPoi | null;
  onHoverTelemetry: (data: HoverTelemetry | null) => void;
  onSelectPoi: (poi: GeoPoi | null) => void;
  onAddMeasurePoint: (pt: Omit<MeasurePoint, 'id'>) => void;
  onCameraUpdate?: (telemetry: CameraTelemetry) => void;
}

const _vec3A = new THREE.Vector3();
const _vec3B = new THREE.Vector3();
const _mouse = new THREE.Vector2();
const _carDummy = new THREE.Object3D();
const _colorScratch = new THREE.Color();
const _sampledPose: SampledCarPose = {
  x: 0,
  z: 0,
  tx: 1,
  tz: 0,
  yawRad: 0,
  bearingDeg: 0,
  lat: 0,
  lon: 0,
};

const KEY_LABEL_KINDS = new Set<GeoPoi['kind']>([
  'capital',
  'landmark',
  'coastal',
  'highland',
  'industrial',
]);
const PRIORITY_LABEL_NAMES = new Set([
  'Unaaha (Ibu Kota)',
  'Bendungan Ameroro',
  'Routa',
  'Pantai Toronipa',
  'Morosi',
  'Abuki',
  'Pondidaha',
  'Sampara',
]);

const METERS_PER_CSS_PX = 0.0254 / 96;
const SLAB_DEPTH = 2.4;

/**
 * Builds centerline cartoon road geometries with `aRoadOffset` attributes so road ribbon
 * widths scale smoothly on the GPU to match Leaflet 2D road thicknesses at every zoom level.
 */
function buildCartoonRoadGeometries(roads: CompiledCartoonRoad[]): {
  borderGeo: THREE.BufferGeometry;
  asphaltGeo: THREE.BufferGeometry;
  dashGeo: THREE.BufferGeometry;
} {
  const buildStrip = (
    filterFn: (r: CompiledCartoonRoad) => boolean,
    borderFlag: number,
    yLevel: number
  ) => {
    const positions: number[] = [];
    const offsets: number[] = [];
    const indices: number[] = [];
    let vertOffset = 0;

    for (const road of roads) {
      if (!filterFn(road)) continue;
      const classScale = getRoadClassScale(road.feature.highway);
      const pts = road.points;
      for (let i = 0; i < pts.length - 1; i++) {
        const p0 = pts[i];
        const p1 = pts[i + 1];
        const dx = p1.x - p0.x;
        const dz = p1.z - p0.z;
        const len = Math.hypot(dx, dz);
        if (len < 1e-5) continue;
        const tx = dx / len;
        const tz = dz / len;
        const nx = tz;
        const nz = -tx;

        positions.push(
          p0.x, yLevel, p0.z,
          p0.x, yLevel, p0.z,
          p1.x, yLevel, p1.z,
          p1.x, yLevel, p1.z
        );
        offsets.push(
          nx * classScale, nz * classScale, nx * borderFlag, nz * borderFlag,
          -nx * classScale, -nz * classScale, -nx * borderFlag, -nz * borderFlag,
          nx * classScale, nz * classScale, nx * borderFlag, nz * borderFlag,
          -nx * classScale, -nz * classScale, -nx * borderFlag, -nz * borderFlag
        );
        indices.push(
          vertOffset, vertOffset + 1, vertOffset + 2,
          vertOffset + 1, vertOffset + 3, vertOffset + 2
        );
        vertOffset += 4;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('aRoadOffset', new THREE.Float32BufferAttribute(offsets, 4));
    geo.setIndex(indices);
    geo.computeBoundingSphere();
    return geo;
  };

  // Dashed white/cream cartoon centerline stripes along major orange highways
  const dashPositions: number[] = [];
  const dashOffsets: number[] = [];
  const dashIndices: number[] = [];
  let dashOffset = 0;

  for (const road of roads) {
    if (road.feature.highway !== 'trunk' && road.feature.highway !== 'primary') continue;
    const pts = road.points;
    const dashScale = getRoadClassScale(road.feature.highway) * 0.14;
    const dashLen = 0.22;
    const gapLen = 0.28;
    const cycle = dashLen + gapLen;

    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[i];
      const p1 = pts[i + 1];
      const dx = p1.x - p0.x;
      const dz = p1.z - p0.z;
      const len = Math.hypot(dx, dz);
      if (len < 0.3) continue;
      const tx = dx / len;
      const tz = dz / len;
      const nx = tz;
      const nz = -tx;

      for (let d = 0.06; d + 0.15 < len; d += cycle) {
        const dEnd = Math.min(len - 0.06, d + dashLen);
        const ax = p0.x + tx * d;
        const az = p0.z + tz * d;
        const bx = p0.x + tx * dEnd;
        const bz = p0.z + tz * dEnd;

        dashPositions.push(
          ax, 0.066, az,
          ax, 0.066, az,
          bx, 0.066, bz,
          bx, 0.066, bz
        );
        dashOffsets.push(
          nx * dashScale, nz * dashScale, 0, 0,
          -nx * dashScale, -nz * dashScale, 0, 0,
          nx * dashScale, nz * dashScale, 0, 0,
          -nx * dashScale, -nz * dashScale, 0, 0
        );
        dashIndices.push(
          dashOffset, dashOffset + 1, dashOffset + 2,
          dashOffset + 1, dashOffset + 3, dashOffset + 2
        );
        dashOffset += 4;
      }
    }
  }

  const dashGeo = new THREE.BufferGeometry();
  dashGeo.setAttribute('position', new THREE.Float32BufferAttribute(dashPositions, 3));
  dashGeo.setAttribute('aRoadOffset', new THREE.Float32BufferAttribute(dashOffsets, 4));
  dashGeo.setIndex(dashIndices);
  dashGeo.computeBoundingSphere();

  return {
    borderGeo: buildStrip(() => true, 1.0, 0.044),
    asphaltGeo: buildStrip(() => true, 0.0, 0.058),
    dashGeo,
  };
}

function createCartoonRoadShaderMaterial(
  hexColor: number,
  opacity: number,
  sharedUniforms: {
    uHalfWidthKm: { value: number };
    uBorderKm: { value: number };
  },
  polyOffsetFactor: number
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uHalfWidthKm: sharedUniforms.uHalfWidthKm,
      uBorderKm: sharedUniforms.uBorderKm,
      uColor: { value: new THREE.Color(hexColor) },
      uOpacity: { value: opacity },
    },
    vertexShader: `
      attribute vec4 aRoadOffset;
      uniform float uHalfWidthKm;
      uniform float uBorderKm;
      void main() {
        vec3 pos = position;
        pos.x += aRoadOffset.x * uHalfWidthKm + aRoadOffset.z * uBorderKm;
        pos.z += aRoadOffset.y * uHalfWidthKm + aRoadOffset.w * uBorderKm;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uOpacity;
      void main() {
        gl_FragColor = vec4(uColor, uOpacity);
        #include <colorspace_fragment>
      }
    `,
    side: THREE.DoubleSide,
    transparent: opacity < 1,
    polygonOffset: true,
    polygonOffsetFactor: polyOffsetFactor,
    polygonOffsetUnits: polyOffsetFactor,
  });
}

/**
 * Builds beveled cartoon hatchback/sedan chassis silhouette oriented facing +X.
 */
function createCartoonCarChassisGeometry(): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.22, 0.05);
  shape.lineTo(0.22, 0.05);
  shape.lineTo(0.23, 0.115);
  shape.lineTo(0.115, 0.13);
  shape.lineTo(0.055, 0.215);
  shape.lineTo(-0.115, 0.215);
  shape.lineTo(-0.195, 0.13);
  shape.lineTo(-0.23, 0.115);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.18,
    bevelEnabled: true,
    bevelThickness: 0.018,
    bevelSize: 0.014,
    bevelSegments: 2,
    curveSegments: 1,
  });
  geo.translate(0, 0, -0.09);
  geo.computeVertexNormals();
  return geo;
}

function createMergedCarWheelsGeometry(): THREE.BufferGeometry {
  const wheelOffsets: [number, number, number][] = [
    [0.13, 0.048, 0.098],
    [0.13, 0.048, -0.098],
    [-0.13, 0.048, 0.098],
    [-0.13, 0.048, -0.098],
  ];
  const parts = wheelOffsets.map(([wx, wy, wz]) => {
    const cyl = new THREE.CylinderGeometry(0.05, 0.05, 0.038, 12);
    cyl.rotateX(Math.PI / 2);
    cyl.translate(wx, wy, wz);
    return cyl;
  });
  const merged = mergeGeometries(parts, false);
  parts.forEach((p) => p.dispose());
  return merged;
}

function createMergedCarHeadlightsGeometry(): THREE.BufferGeometry {
  const left = new THREE.BoxGeometry(0.024, 0.032, 0.044);
  left.translate(0.232, 0.088, -0.058);
  const right = new THREE.BoxGeometry(0.024, 0.032, 0.044);
  right.translate(0.232, 0.088, 0.058);
  const merged = mergeGeometries([left, right], false);
  left.dispose();
  right.dispose();
  return merged;
}

export const KonaweViewport: React.FC<KonaweViewportProps> = ({
  basemapId,
  boundaryPolygons,
  layers,
  initialView,
  flyRequest,
  measureMode,
  measurePoints,
  customPolygons,
  selectedPoi,
  onHoverTelemetry,
  onSelectPoi,
  onAddMeasurePoint,
  onCameraUpdate,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);

  const propsRef = useRef({
    basemapId,
    boundaryPolygons,
    layers,
    measureMode,
    selectedPoi,
    onHoverTelemetry,
    onSelectPoi,
    onAddMeasurePoint,
    onCameraUpdate,
  });
  propsRef.current = {
    basemapId,
    boundaryPolygons,
    layers,
    measureMode,
    selectedPoi,
    onHoverTelemetry,
    onSelectPoi,
    onAddMeasurePoint,
    onCameraUpdate,
  };

  const sceneApiRef = useRef<{
    rebuildClippedPolygonMap: (polys: [number, number][][], bmId: LeafletBasemapId) => void;
    updateBasemap: (bmId: LeafletBasemapId, polys: [number, number][][]) => void;
    updateLayerVisibility: (l: LayerVisibility) => void;
    updateMeasureVisuals: (pts: MeasurePoint[]) => void;
    updateCustomPolygons: (polys: [number, number][][]) => void;
    updateSelectedPoi: (poi: GeoPoi | null) => void;
    startFlyTo: (req: CameraFlyRequest) => void;
    requestRender: () => void;
  } | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = (() => {
      const probeCanvas = document.createElement('canvas');
      const gl = probeCanvas.getContext('webgl2');
      if (!gl) return true;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const handleContextRestored = () => {
      setContextLost(false);
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);

    const scene = new THREE.Scene();
    const skyHex = 0xcbeafe;
    scene.background = new THREE.Color(skyHex);
    scene.fog = new THREE.FogExp2(skyHex, 0.00085);

    // Initialize camera from shared view state (100% interactive OrbitControls — NOT a video animation)
    const camera = new THREE.PerspectiveCamera(initialView.fovDeg, width / height, 0.15, 900);
    const initTarget = latLonToWorldXZ(initialView.lat, initialView.lon);
    const initH = THREE.MathUtils.degToRad(initialView.headingDeg);
    const initP = THREE.MathUtils.degToRad(Math.max(12, Math.min(89, 90 - initialView.pitchDeg)));
    const initD = Math.max(1.2, Math.min(220, initialView.distanceKm));

    camera.position.set(
      initTarget.x - Math.sin(initH) * Math.cos(initP) * initD,
      Math.sin(initP) * initD,
      initTarget.z + Math.cos(initH) * Math.cos(initP) * initD
    );

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(initTarget.x, 0, initTarget.z);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = Math.PI * 0.47;
    controls.minDistance = 1.2;
    controls.maxDistance = 260;
    controls.panSpeed = 0.9;
    controls.rotateSpeed = 0.78;
    controls.update();

    // Cheerful cartoon daylight lighting
    const hemiLight = new THREE.HemisphereLight(0xf0f9ff, 0x86efac, 1.38);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.4);
    keyLight.position.set(-70, 110, -55);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.width = 2048;
    keyLight.shadow.mapSize.height = 2048;
    keyLight.shadow.camera.near = 10;
    keyLight.shadow.camera.far = 260;
    keyLight.shadow.camera.left = -105;
    keyLight.shadow.camera.right = 105;
    keyLight.shadow.camera.top = 105;
    keyLight.shadow.camera.bottom = -105;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
    rimLight.position.set(85, 45, 80);
    scene.add(rimLight);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const toonGradient = createCartoonToonGradient();

    const polygonMapGroup = new THREE.Group();
    scene.add(polygonMapGroup);

    const shadowTex = createContactShadowTexture();
    const contactShadowGeo = new THREE.PlaneGeometry(180, 155);
    contactShadowGeo.rotateX(-Math.PI / 2);
    const contactShadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      color: 0x0369a1,
      transparent: true,
      depthWrite: false,
      opacity: 0.34,
    });
    const contactShadow = new THREE.Mesh(contactShadowGeo, contactShadowMat);
    contactShadow.position.set(0, -SLAB_DEPTH - 0.45, 0);
    scene.add(contactShadow);

    // Cel-shaded cartoon island slab materials
    const topCapMat = new THREE.MeshToonMaterial({
      color: 0xffffff,
      gradientMap: toonGradient,
      side: THREE.DoubleSide,
    });
    const sideWallMat = new THREE.MeshToonMaterial({
      color: 0x1e293b,
      gradientMap: toonGradient,
    });

    // High-detail zoomed Leaflet tile overlay mesh (polygon-clipped via Canvas2D ctx.clip())
    const detailPatchGeo = new THREE.BufferGeometry();
    const detailPatchMat = new THREE.MeshBasicMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const detailPatchMesh = new THREE.Mesh(detailPatchGeo, detailPatchMat);
    detailPatchMesh.visible = false;
    detailPatchMesh.renderOrder = 2;
    scene.add(detailPatchMesh);

    let activeAtlas: StitchedTileAtlas | null = null;
    let activeDetailPatch: DynamicTilePatch | null = null;
    let lastDetailKey = '';
    let detailDebounceTimer: number | null = null;
    let polygonMeshes: THREE.Mesh[] = [];

    function updateDetailPatchGeometry(patch: DynamicTilePatch) {
      const segs = 16;
      const vertCount = (segs + 1) * (segs + 1);
      const positions = new Float32Array(vertCount * 3);
      const uvs = new Float32Array(vertCount * 2);
      const indices: number[] = [];

      const pxMin = patch.txMin * 256;
      const pxMax = (patch.txMax + 1) * 256;
      const pyMin = patch.tyMin * 256;
      const pyMax = (patch.tyMax + 1) * 256;

      let ptr = 0;
      let uvPtr = 0;
      for (let r = 0; r <= segs; r++) {
        const ty = r / segs;
        const py = pyMin + ty * (pyMax - pyMin);
        for (let c = 0; c <= segs; c++) {
          const tx = c / segs;
          const px = pxMin + tx * (pxMax - pxMin);
          const latLng = L.CRS.EPSG3857.pointToLatLng(L.point(px, py), patch.zoom);
          const { x, z } = latLonToWorldXZ(latLng.lat, latLng.lng);

          positions[ptr++] = x;
          positions[ptr++] = 0.025;
          positions[ptr++] = z;

          uvs[uvPtr++] = tx;
          uvs[uvPtr++] = 1 - ty;
        }
      }

      for (let r = 0; r < segs; r++) {
        for (let c = 0; c < segs; c++) {
          const i00 = r * (segs + 1) + c;
          const i01 = i00 + 1;
          const i10 = (r + 1) * (segs + 1) + c;
          const i11 = i10 + 1;
          indices.push(i00, i10, i01);
          indices.push(i10, i11, i01);
        }
      }

      detailPatchGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      detailPatchGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      detailPatchGeo.setIndex(indices);
      detailPatchGeo.computeBoundingSphere();
    }

    function refreshDetailTilePatch(force = false) {
      const targetLatLon = worldXZToLatLon(controls.target.x, controls.target.z);
      const dist = camera.position.distanceTo(controls.target);
      const viewportH = renderer.domElement.clientHeight || window.innerHeight;
      const visibleHeightKm = 2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
      const kmPerPx = visibleHeightKm / Math.max(1, viewportH);
      const targetZoom = kmPerPxToLeafletZoom(kmPerPx, targetLatLon.lat);

      const baseZoom = activeAtlas?.zoom ?? 10;
      if (targetZoom <= baseZoom) {
        detailPatchMesh.visible = false;
        lastDetailKey = '';
        return;
      }

      const halfSpanKm = Math.max(2.0, Math.min(55, visibleHeightKm * 1.15));
      const key = `${propsRef.current.basemapId}:${targetZoom}:${targetLatLon.lat.toFixed(2)}:${targetLatLon.lon.toFixed(2)}`;
      if (!force && key === lastDetailKey) return;
      lastDetailKey = key;

      activeDetailPatch?.cancel();
      const prevTex = activeDetailPatch?.texture;

      const patch = createZoomedClippedTilePatch(
        propsRef.current.basemapId,
        propsRef.current.boundaryPolygons,
        targetLatLon.lat,
        targetLatLon.lon,
        targetZoom,
        halfSpanKm,
        maxAniso,
        () => {
          requestRender();
        }
      );
      activeDetailPatch = patch;
      updateDetailPatchGeometry(patch);
      detailPatchMat.map = patch.texture;
      detailPatchMat.needsUpdate = true;
      detailPatchMesh.visible = true;
      prevTex?.dispose();
    }

    function scheduleDetailRefresh(force = false) {
      if (detailDebounceTimer !== null) {
        window.clearTimeout(detailDebounceTimer);
      }
      detailDebounceTimer = window.setTimeout(() => {
        detailDebounceTimer = null;
        refreshDetailTilePatch(force);
      }, force ? 20 : 140);
    }

    function buildClipped3DPolygon(polys: [number, number][][], bmId: LeafletBasemapId) {
      activeAtlas?.cancel();
      activeAtlas?.texture.dispose();
      activeDetailPatch?.cancel();
      activeDetailPatch?.texture.dispose();
      activeDetailPatch = null;
      detailPatchMesh.visible = false;
      lastDetailKey = '';

      while (polygonMapGroup.children.length > 0) {
        const obj = polygonMapGroup.children[0] as THREE.Mesh;
        polygonMapGroup.remove(obj);
        obj.geometry.dispose();
      }
      polygonMeshes = [];

      const atlas = createLeafletTileAtlasTexture(bmId, polys, maxAniso, () => {
        requestRender();
      });
      activeAtlas = atlas;
      topCapMat.map = atlas.texture;
      topCapMat.needsUpdate = true;

      const bbox = computePolygonsBbox(polys);
      const sw = latLonToWorldXZ(bbox.minLat, bbox.minLon);
      const ne = latLonToWorldXZ(bbox.maxLat, bbox.maxLon);
      const cx = (sw.x + ne.x) * 0.5;
      const cz = (sw.z + ne.z) * 0.5;
      const bw = Math.max(40, ne.x - sw.x);
      const bd = Math.max(40, sw.z - ne.z);
      contactShadow.position.set(cx, -SLAB_DEPTH - 0.45, cz);
      contactShadow.scale.set((bw * 1.38) / 180, 1, (bd * 1.38) / 155);

      polys.forEach((ring) => {
        if (ring.length < 3) return;
        const shape = new THREE.Shape();

        ring.forEach(([lon, lat], idx) => {
          const { x, z } = latLonToWorldXZ(lat, lon);
          const sx = x;
          const sy = -z;
          if (idx === 0) shape.moveTo(sx, sy);
          else shape.lineTo(sx, sy);
        });
        shape.closePath();

        const extrudeGeo = new THREE.ExtrudeGeometry(shape, {
          depth: SLAB_DEPTH,
          bevelEnabled: true,
          bevelThickness: 0.25,
          bevelSize: 0.22,
          bevelSegments: 2,
          curveSegments: 1,
        });
        extrudeGeo.rotateX(-Math.PI / 2);
        extrudeGeo.translate(0, -SLAB_DEPTH - 0.25, 0);

        const pos = extrudeGeo.attributes.position as THREE.BufferAttribute;
        const uv = extrudeGeo.attributes.uv as THREE.BufferAttribute;
        for (let i = 0; i < pos.count; i++) {
          const vx = pos.getX(i);
          const vz = pos.getZ(i);
          const { lat, lon } = worldXZToLatLon(vx, vz);
          const { u, v } = worldXZToAtlasUV(vx, vz, lat, lon, atlas);
          uv.setXY(i, u, v);
        }
        uv.needsUpdate = true;
        extrudeGeo.computeBoundingSphere();

        const mesh = new THREE.Mesh(extrudeGeo, [topCapMat, sideWallMat]);
        mesh.receiveShadow = true;
        mesh.castShadow = true;
        polygonMapGroup.add(mesh);
        polygonMeshes.push(mesh);
      });

      scheduleDetailRefresh(true);
    }

    // -------------------------------------------------------------------------
    // Cartoon Road Network + Multi-Part Instanced Cartoon Cars on EVERY Road
    // -------------------------------------------------------------------------
    const compiledRoads = compileCartoonRoads(KONAWE_CARTOON_ROADS);
    const carFleet = buildCartoonCarFleet(compiledRoads);

    const cartoonRoadGroup = new THREE.Group();
    scene.add(cartoonRoadGroup);

    const { borderGeo, asphaltGeo, dashGeo } = buildCartoonRoadGeometries(compiledRoads);

    const roadScaleUniforms = {
      uHalfWidthKm: { value: 0.1 },
      uBorderKm: { value: 0.025 },
    };

    const roadBorderMat = createCartoonRoadShaderMaterial(0x020617, 0.94, roadScaleUniforms, -3);
    const roadAsphaltMat = createCartoonRoadShaderMaterial(0x181c24, 0.96, roadScaleUniforms, -4);
    const roadDashMat = createCartoonRoadShaderMaterial(0xf8fafc, 0.86, roadScaleUniforms, -5);

    const roadBorderMesh = new THREE.Mesh(borderGeo, roadBorderMat);
    roadBorderMesh.renderOrder = 3;
    roadBorderMesh.frustumCulled = false;
    const roadAsphaltMesh = new THREE.Mesh(asphaltGeo, roadAsphaltMat);
    roadAsphaltMesh.renderOrder = 4;
    roadAsphaltMesh.frustumCulled = false;
    const roadDashMesh = new THREE.Mesh(dashGeo, roadDashMat);
    roadDashMesh.renderOrder = 5;
    roadDashMesh.frustumCulled = false;
    cartoonRoadGroup.add(roadBorderMesh, roadAsphaltMesh, roadDashMesh);

    const carCount = carFleet.length;
    const carBodyGeo = createCartoonCarChassisGeometry();
    const carGlassGeo = new THREE.BoxGeometry(0.21, 0.072, 0.165);
    carGlassGeo.translate(-0.015, 0.155, 0);
    const carWheelsGeo = createMergedCarWheelsGeometry();
    const carHeadlightsGeo = createMergedCarHeadlightsGeometry();
    const carShadowGeo = new THREE.CircleGeometry(0.24, 12);
    carShadowGeo.rotateX(-Math.PI / 2);
    carShadowGeo.scale(1.25, 1, 0.72);

    const carBodyMat = new THREE.MeshToonMaterial({
      color: 0xffffff,
      gradientMap: toonGradient,
    });
    const carGlassMat = new THREE.MeshToonMaterial({
      color: 0xbae6fd,
      gradientMap: toonGradient,
    });
    const carWheelMat = new THREE.MeshToonMaterial({
      color: 0x0f172a,
      gradientMap: toonGradient,
    });
    const carHeadlightMat = new THREE.MeshBasicMaterial({ color: 0xfef08a });
    const carShadowMat = new THREE.MeshBasicMaterial({
      color: 0x0f172a,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });

    const carBodyInst = new THREE.InstancedMesh(carBodyGeo, carBodyMat, carCount);
    carBodyInst.castShadow = !isSoftwareGl;
    carBodyInst.frustumCulled = false;

    const carGlassInst = new THREE.InstancedMesh(carGlassGeo, carGlassMat, carCount);
    carGlassInst.frustumCulled = false;

    const carWheelsInst = new THREE.InstancedMesh(carWheelsGeo, carWheelMat, carCount);
    carWheelsInst.frustumCulled = false;

    const carHeadlightsInst = new THREE.InstancedMesh(carHeadlightsGeo, carHeadlightMat, carCount);
    carHeadlightsInst.frustumCulled = false;

    const carShadowInst = new THREE.InstancedMesh(carShadowGeo, carShadowMat, carCount);
    carShadowInst.frustumCulled = false;
    carShadowInst.renderOrder = 5;

    for (let i = 0; i < carCount; i++) {
      _colorScratch.setHex(carFleet[i].colorNum);
      carBodyInst.setColorAt(i, _colorScratch);
    }
    if (carBodyInst.instanceColor) carBodyInst.instanceColor.needsUpdate = true;

    scene.add(carShadowInst, carBodyInst, carGlassInst, carWheelsInst, carHeadlightsInst);

    function updateCartoonCars(dt: number, elapsedSec: number) {
      const camDist = camera.position.distanceTo(controls.target);
      const viewportH = renderer.domElement.clientHeight || window.innerHeight;
      const visibleHeightKm = 2 * camDist * Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
      const kmPerPx = visibleHeightKm / Math.max(1, viewportH);

      // Match road ribbon widths & car sizes to Leaflet 2D proportions at every zoom depth
      const liveTrunkHalfKm = getLiveTrunkHalfWidthKm(kmPerPx);
      roadScaleUniforms.uHalfWidthKm.value = liveTrunkHalfKm;
      roadScaleUniforms.uBorderKm.value = Math.max(0.002, Math.min(0.03, kmPerPx * 0.7));

      for (let i = 0; i < carCount; i++) {
        const car = carFleet[i];
        const road = compiledRoads[car.roadIndex];
        car.progressKm += car.direction * car.speedKmPerSec * dt;
        if (car.progressKm > road.totalKm) car.progressKm -= road.totalKm;
        else if (car.progressKm < 0) car.progressKm += road.totalKm;

        const classScale = getRoadClassScale(road.feature.highway);
        const liveRoadHalfW = liveTrunkHalfKm * classScale;
        const liveLaneOffset = liveRoadHalfW * 0.46;

        sampleCartoonCarPose(road, car.progressKm, car.direction, liveLaneOffset, _sampledPose);

        // Shrink car proportionally with road width so cars ride neatly inside each lane
        const s = Math.max(0.032, liveTrunkHalfKm * (3.1 + classScale * 2.0));
        const bob = Math.abs(Math.sin(elapsedSec * 9.5 + car.bobPhase)) * 0.015 * s;

        _carDummy.position.set(_sampledPose.x, 0.066 + bob, _sampledPose.z);
        _carDummy.rotation.set(0, _sampledPose.yawRad, 0);
        _carDummy.scale.set(s, s, s);
        _carDummy.updateMatrix();

        carBodyInst.setMatrixAt(i, _carDummy.matrix);
        carGlassInst.setMatrixAt(i, _carDummy.matrix);
        carWheelsInst.setMatrixAt(i, _carDummy.matrix);
        carHeadlightsInst.setMatrixAt(i, _carDummy.matrix);

        _carDummy.position.set(_sampledPose.x, 0.064, _sampledPose.z);
        _carDummy.updateMatrix();
        carShadowInst.setMatrixAt(i, _carDummy.matrix);
      }

      carBodyInst.instanceMatrix.needsUpdate = true;
      carGlassInst.instanceMatrix.needsUpdate = true;
      carWheelsInst.instanceMatrix.needsUpdate = true;
      carHeadlightsInst.instanceMatrix.needsUpdate = true;
      carShadowInst.instanceMatrix.needsUpdate = true;
    }

    // -------------------------------------------------------------------------
    // Stylized Cartoon Trees Instanced Across Kabupaten Konawe (avoiding roads)
    // -------------------------------------------------------------------------
    const treePositions: { x: number; z: number; scale: number; color: number }[] = [];
    const konaweBbox = computePolygonsBbox(propsRef.current.boundaryPolygons);
    const treePalette = [0x22c55e, 0x4ade80, 0x16a34a, 0x84cc16];
    let seed = 4219;
    const nextRand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let attempt = 0; attempt < 1600 && treePositions.length < 210; attempt++) {
      const lon = konaweBbox.minLon + nextRand() * (konaweBbox.maxLon - konaweBbox.minLon);
      const lat = konaweBbox.minLat + nextRand() * (konaweBbox.maxLat - konaweBbox.minLat);
      if (!isPointInKonawe(lon, lat)) continue;

      const { x, z } = latLonToWorldXZ(lat, lon);
      if (minDistSqToCompiledRoads(x, z, compiledRoads) < 1.15 * 1.15) continue;

      let nearPoi = false;
      for (const poi of KONAWE_POIS) {
        const p = latLonToWorldXZ(poi.lat, poi.lon);
        if ((x - p.x) * (x - p.x) + (z - p.z) * (z - p.z) < 1.5 * 1.5) {
          nearPoi = true;
          break;
        }
      }
      if (!nearPoi) {
        for (const lm of KONAWE_LANDMARKS) {
          const p = latLonToWorldXZ(lm.lat, lm.lon);
          if ((x - p.x) * (x - p.x) + (z - p.z) * (z - p.z) < 0.5 * 0.5) {
            nearPoi = true;
            break;
          }
        }
      }
      if (nearPoi) continue;

      treePositions.push({
        x,
        z,
        scale: 0.72 + nextRand() * 0.65,
        color: treePalette[treePositions.length % treePalette.length],
      });
    }

    if (treePositions.length > 0) {
      const trunkGeo = new THREE.CylinderGeometry(0.06, 0.09, 0.36, 7);
      trunkGeo.translate(0, 0.18, 0);
      const trunkMat = new THREE.MeshToonMaterial({ color: 0x92400e, gradientMap: toonGradient });

      const lowSphere = new THREE.SphereGeometry(0.28, 10, 8);
      lowSphere.translate(0, 0.5, 0);
      const topSphere = new THREE.SphereGeometry(0.21, 10, 8);
      topSphere.translate(0.04, 0.75, -0.02);
      const canopyGeo = mergeGeometries([lowSphere, topSphere], false);
      lowSphere.dispose();
      topSphere.dispose();

      const canopyMat = new THREE.MeshToonMaterial({ color: 0xffffff, gradientMap: toonGradient });

      const trunkInst = new THREE.InstancedMesh(trunkGeo, trunkMat, treePositions.length);
      const canopyInst = new THREE.InstancedMesh(canopyGeo, canopyMat, treePositions.length);
      canopyInst.castShadow = !isSoftwareGl;

      treePositions.forEach((tp, idx) => {
        _carDummy.position.set(tp.x, 0.02, tp.z);
        _carDummy.rotation.set(0, idx * 0.7, 0);
        _carDummy.scale.set(tp.scale, tp.scale, tp.scale);
        _carDummy.updateMatrix();
        trunkInst.setMatrixAt(idx, _carDummy.matrix);
        canopyInst.setMatrixAt(idx, _carDummy.matrix);
        _colorScratch.setHex(tp.color);
        canopyInst.setColorAt(idx, _colorScratch);
      });
      trunkInst.instanceMatrix.needsUpdate = true;
      canopyInst.instanceMatrix.needsUpdate = true;
      if (canopyInst.instanceColor) canopyInst.instanceColor.needsUpdate = true;
      scene.add(trunkInst, canopyInst);
    }

    // -------------------------------------------------------------------------
    // Stylized Cartoon Landmark Pins (Composite Toon Beacons)
    // -------------------------------------------------------------------------
    const poiGroup = new THREE.Group();
    scene.add(poiGroup);

    const clickableMeshes: THREE.Mesh[] = [];

    interface PoiAnchor {
      poi: GeoPoi;
      x: number;
      z: number;
      baseTopY: number;
      currentScale: number;
      currentLabelScale: number;
      group: THREE.Group;
      spinner?: THREE.Mesh;
    }

    const padMat = new THREE.MeshToonMaterial({ color: 0x0f172a, gradientMap: toonGradient });
    const mastMat = new THREE.MeshToonMaterial({ color: 0xfffdf7, gradientMap: toonGradient });
    const capitalHeadMat = new THREE.MeshToonMaterial({
      color: 0x10b981,
      emissive: 0x047857,
      emissiveIntensity: 0.2,
      gradientMap: toonGradient,
    });
    const townHeadMat = new THREE.MeshToonMaterial({
      color: 0x0ea5e9,
      gradientMap: toonGradient,
    });
    const landmarkHeadMat = new THREE.MeshToonMaterial({
      color: 0xf43f5e,
      gradientMap: toonGradient,
    });
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    const poiAnchors: PoiAnchor[] = KONAWE_POIS.map((poi) => {
      const { x, z } = latLonToWorldXZ(poi.lat, poi.lon);
      const group = new THREE.Group();
      group.position.set(x, 0, z);
      let spinner: THREE.Mesh | undefined;

      const isHero = poi.kind === 'capital' || poi.kind === 'landmark';
      const scale = poi.kind === 'capital' ? 1.05 : isHero ? 0.88 : 0.68;
      const headMat =
        poi.kind === 'capital'
          ? capitalHeadMat
          : poi.kind === 'landmark' || poi.kind === 'coastal'
          ? landmarkHeadMat
          : townHeadMat;

      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.46 * scale, 0.62 * scale, 0.2, 12), padMat);
      base.position.y = 0.1;

      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.08 * scale, 0.11 * scale, 1.45 * scale, 8), mastMat);
      stem.position.y = 0.82 * scale;
      stem.castShadow = true;

      const head = new THREE.Mesh(
        poi.kind === 'capital'
          ? new THREE.OctahedronGeometry(0.46 * scale, 0)
          : new THREE.SphereGeometry(0.36 * scale, 12, 10),
        headMat
      );
      head.position.y = 1.78 * scale;
      head.castShadow = true;
      if (poi.kind === 'capital') spinner = head;

      group.add(base, stem, head);

      const hitMesh = new THREE.Mesh(new THREE.SphereGeometry(1.6, 8, 8), hitMat);
      hitMesh.position.y = 1.6;
      hitMesh.layers.set(1);
      hitMesh.userData.poi = poi;
      group.add(hitMesh);
      clickableMeshes.push(hitMesh);

      poiGroup.add(group);
      return {
        poi,
        x,
        z,
        baseTopY: 2.38 * scale,
        currentScale: 1,
        currentLabelScale: 1,
        group,
        spinner,
      };
    });

    // -------------------------------------------------------------------------
    // 3D Cartoon Building Landmarks from Coordinate Dataset (Mills / Warehouses / Offices)
    // -------------------------------------------------------------------------
    const landmarkGroup = new THREE.Group();
    landmarkGroup.visible = propsRef.current.layers.landmarks;
    scene.add(landmarkGroup);

    const yardPadGeo = new THREE.BoxGeometry(1.12, 0.06, 0.88);
    yardPadGeo.translate(0, 0.03, 0);
    const millBodyGeo = new THREE.BoxGeometry(0.68, 0.42, 0.54);
    millBodyGeo.translate(-0.08, 0.27, 0);
    const millRoofGeo = new THREE.ConeGeometry(0.52, 0.34, 4);
    millRoofGeo.rotateY(Math.PI / 4);
    millRoofGeo.scale(1.12, 1, 0.92);
    millRoofGeo.translate(-0.08, 0.65, 0);
    const siloBodyGeo = new THREE.CylinderGeometry(0.14, 0.14, 0.62, 10);
    siloBodyGeo.translate(0.36, 0.37, -0.06);
    const siloCapGeo = new THREE.ConeGeometry(0.16, 0.14, 10);
    siloCapGeo.translate(0.36, 0.75, -0.06);
    const doorGeo = new THREE.BoxGeometry(0.22, 0.24, 0.04);
    doorGeo.translate(-0.08, 0.18, 0.27);

    const whBodyGeo = new THREE.BoxGeometry(0.94, 0.44, 0.58);
    whBodyGeo.translate(0, 0.28, 0);
    const whRoofGeo = new THREE.ConeGeometry(0.64, 0.28, 4);
    whRoofGeo.rotateY(Math.PI / 4);
    whRoofGeo.scale(1.25, 1, 0.88);
    whRoofGeo.translate(0, 0.64, 0);
    const whBayGeo = new THREE.BoxGeometry(0.36, 0.26, 0.04);
    whBayGeo.translate(0, 0.19, 0.29);
    const whAwningGeo = new THREE.BoxGeometry(0.46, 0.05, 0.14);
    whAwningGeo.translate(0, 0.35, 0.34);

    const offBodyGeo = new THREE.BoxGeometry(0.76, 0.6, 0.54);
    offBodyGeo.translate(0, 0.36, 0);
    const offRoofGeo = new THREE.ConeGeometry(0.58, 0.28, 4);
    offRoofGeo.rotateY(Math.PI / 4);
    offRoofGeo.scale(1.15, 1, 0.88);
    offRoofGeo.translate(0, 0.8, 0);
    const offGlassGeo = new THREE.BoxGeometry(0.58, 0.12, 0.56);
    offGlassGeo.translate(0, 0.45, 0);
    const offTrimGeo = new THREE.BoxGeometry(0.26, 0.08, 0.06);
    offTrimGeo.translate(0, 0.67, 0.26);

    const yardMat = new THREE.MeshToonMaterial({ color: 0x334155, gradientMap: toonGradient });
    const wallCreamMat = new THREE.MeshToonMaterial({ color: 0xfffbeb, gradientMap: toonGradient });
    const millRoofMat = new THREE.MeshToonMaterial({ color: 0xea580c, gradientMap: toonGradient });
    const siloMetalMat = new THREE.MeshToonMaterial({ color: 0xcbd5e1, gradientMap: toonGradient });
    const siloGoldMat = new THREE.MeshToonMaterial({ color: 0xfacc15, gradientMap: toonGradient });
    const timberDoorMat = new THREE.MeshToonMaterial({ color: 0x78350f, gradientMap: toonGradient });
    const whRoofMat = new THREE.MeshToonMaterial({ color: 0x0284c7, gradientMap: toonGradient });
    const whDoorMat = new THREE.MeshToonMaterial({ color: 0xf59e0b, gradientMap: toonGradient });
    const offRoofMat = new THREE.MeshToonMaterial({ color: 0x10b981, gradientMap: toonGradient });
    const offGlassMat = new THREE.MeshToonMaterial({ color: 0x1e293b, gradientMap: toonGradient });
    const landmarkHitGeo = new THREE.SphereGeometry(0.85, 8, 8);

    interface LandmarkAnchor {
      poi: GeoPoi;
      x: number;
      z: number;
      baseTopY: number;
      currentScale: number;
      currentLabelScale: number;
      group: THREE.Group;
    }

    const landmarkAnchors: LandmarkAnchor[] = KONAWE_LANDMARKS.map((lm, idx) => {
      const poi = landmarkToGeoPoi(lm);
      const { x, z } = latLonToWorldXZ(lm.lat, lm.lon);
      const group = new THREE.Group();
      group.position.set(x, 0, z);
      // Slight deterministic variety in building orientation so clusters look natural
      group.rotation.y = ((idx * 37) % 8 - 4) * 0.08;

      const pad = new THREE.Mesh(yardPadGeo, yardMat);
      group.add(pad);

      let baseTopY = 0.95;
      if (lm.buildingType === 'office') {
        const body = new THREE.Mesh(offBodyGeo, wallCreamMat);
        body.castShadow = true;
        const roof = new THREE.Mesh(offRoofGeo, offRoofMat);
        roof.castShadow = true;
        const glass = new THREE.Mesh(offGlassGeo, offGlassMat);
        const trim = new THREE.Mesh(offTrimGeo, siloGoldMat);
        group.add(body, roof, glass, trim);
        baseTopY = 1.06;
      } else if (lm.buildingType === 'warehouse') {
        const body = new THREE.Mesh(whBodyGeo, wallCreamMat);
        body.castShadow = true;
        const roof = new THREE.Mesh(whRoofGeo, whRoofMat);
        roof.castShadow = true;
        const bay = new THREE.Mesh(whBayGeo, whDoorMat);
        const awning = new THREE.Mesh(whAwningGeo, yardMat);
        group.add(body, roof, bay, awning);
        baseTopY = 0.9;
      } else {
        const body = new THREE.Mesh(millBodyGeo, wallCreamMat);
        body.castShadow = true;
        const roof = new THREE.Mesh(millRoofGeo, millRoofMat);
        roof.castShadow = true;
        const silo = new THREE.Mesh(siloBodyGeo, siloMetalMat);
        silo.castShadow = true;
        const cap = new THREE.Mesh(siloCapGeo, siloGoldMat);
        const door = new THREE.Mesh(doorGeo, timberDoorMat);
        group.add(body, roof, silo, cap, door);
        baseTopY = 0.94;
      }

      const hitMesh = new THREE.Mesh(landmarkHitGeo, hitMat);
      hitMesh.position.y = 0.45;
      hitMesh.layers.set(1);
      hitMesh.userData.poi = poi;
      group.add(hitMesh);
      clickableMeshes.push(hitMesh);

      landmarkGroup.add(group);
      return {
        poi,
        x,
        z,
        baseTopY,
        currentScale: 0.54,
        currentLabelScale: 1,
        group,
      };
    });

    function updatePoiZoomScales() {
      const viewportH = renderer.domElement.clientHeight || window.innerHeight;
      const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
      const selectedLabel = propsRef.current.selectedPoi?.label;

      for (const anchor of poiAnchors) {
        _vec3B.set(anchor.x, 0, anchor.z);
        const distToPin = Math.max(0.8, camera.position.distanceTo(_vec3B));
        const pinKmPerPx = (2 * distToPin * tanHalfFov) / Math.max(1, viewportH);
        const pinScale = THREE.MathUtils.clamp(
          Math.pow(pinKmPerPx / 0.048, 0.84) * 0.92,
          0.032,
          1.9
        );
        anchor.currentScale = pinScale;
        anchor.currentLabelScale = THREE.MathUtils.clamp(
          0.86 + Math.pow(0.048 / Math.max(0.004, pinKmPerPx), 0.25) * 0.14,
          0.86,
          1.14
        );
        anchor.group.scale.setScalar(pinScale);

        if (selectionHalo.visible && selectedLabel === anchor.poi.label) {
          selectionHalo.scale.setScalar(pinScale);
          selectionHalo.position.y = Math.max(0.05, 0.14 * pinScale);
        }
      }

      for (const lm of landmarkAnchors) {
        _vec3B.set(lm.x, 0, lm.z);
        const distToBldg = Math.max(0.8, camera.position.distanceTo(_vec3B));
        const bKmPerPx = (2 * distToBldg * tanHalfFov) / Math.max(1, viewportH);
        const bScale = THREE.MathUtils.clamp(
          Math.pow(bKmPerPx / 0.048, 0.88) * 0.54,
          0.028,
          1.15
        );
        lm.currentScale = bScale;
        lm.currentLabelScale = THREE.MathUtils.clamp(
          0.82 + Math.pow(0.048 / Math.max(0.004, bKmPerPx), 0.22) * 0.14,
          0.82,
          1.08
        );
        lm.group.scale.setScalar(bScale);

        if (selectionHalo.visible && selectedLabel === lm.poi.label) {
          selectionHalo.scale.setScalar(bScale * 0.72);
          selectionHalo.position.y = Math.max(0.04, 0.08 * bScale);
        }
      }
    }

    const haloGeo = new THREE.RingGeometry(1.15, 1.65, 32);
    haloGeo.rotateX(-Math.PI / 2);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
    });
    const selectionHalo = new THREE.Mesh(haloGeo, haloMat);
    selectionHalo.visible = false;
    scene.add(selectionHalo);

    const customPolyGroup = new THREE.Group();
    scene.add(customPolyGroup);

    const measureGroup = new THREE.Group();
    scene.add(measureGroup);

    function rebuildCustomPolygons(polys: [number, number][][]) {
      while (customPolyGroup.children.length > 0) {
        const obj = customPolyGroup.children[0] as THREE.Mesh | THREE.Line;
        customPolyGroup.remove(obj);
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }

      polys.forEach((ring) => {
        if (ring.length < 3) return;
        const closed =
          ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1]
            ? ring
            : [...ring, ring[0]];
        const gPts: THREE.Vector3[] = [];
        const cPts: THREE.Vector3[] = [];
        const verts: number[] = [];

        for (const [lon, lat] of closed) {
          const { x, z } = latLonToWorldXZ(lat, lon);
          gPts.push(new THREE.Vector3(x, 0.08, z));
          cPts.push(new THREE.Vector3(x, 1.6, z));
        }

        for (let i = 0; i < gPts.length - 1; i++) {
          const g0 = gPts[i], g1 = gPts[i + 1], c0 = cPts[i], c1 = cPts[i + 1];
          verts.push(g0.x, g0.y, g0.z, g1.x, g1.y, g1.z, c0.x, c0.y, c0.z);
          verts.push(g1.x, g1.y, g1.z, c1.x, c1.y, c1.z, c0.x, c0.y, c0.z);
        }

        const cGeo = new THREE.BufferGeometry();
        cGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
        const cMat = new THREE.MeshBasicMaterial({
          color: 0x0ea5e9,
          transparent: true,
          opacity: 0.28,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        customPolyGroup.add(new THREE.Mesh(cGeo, cMat));

        const lGeo = new THREE.BufferGeometry().setFromPoints(cPts);
        const lMat = new THREE.LineBasicMaterial({ color: 0x0f172a });
        customPolyGroup.add(new THREE.Line(lGeo, lMat));
      });
    }

    function rebuildMeasureVisuals(pts: MeasurePoint[]) {
      while (measureGroup.children.length > 0) {
        const obj = measureGroup.children[0] as THREE.Mesh | THREE.Line;
        measureGroup.remove(obj);
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
      if (pts.length === 0) return;

      const worldPts: THREE.Vector3[] = [];
      pts.forEach((pt) => {
        const { x, z } = latLonToWorldXZ(pt.lat, pt.lon);
        worldPts.push(new THREE.Vector3(x, 0.12, z));

        const disc = new THREE.Mesh(
          new THREE.CylinderGeometry(0.45, 0.58, 0.18, 14),
          new THREE.MeshToonMaterial({ color: 0xf43f5e, gradientMap: toonGradient })
        );
        disc.position.set(x, 0.09, z);
        const rod = new THREE.Mesh(
          new THREE.CylinderGeometry(0.08, 0.08, 1.5, 8),
          new THREE.MeshToonMaterial({ color: 0xfffdf7, gradientMap: toonGradient })
        );
        rod.position.set(x, 0.85, z);
        const orb = new THREE.Mesh(
          new THREE.SphereGeometry(0.32, 12, 12),
          new THREE.MeshToonMaterial({ color: 0xfb7185, gradientMap: toonGradient })
        );
        orb.position.set(x, 1.7, z);
        measureGroup.add(disc, rod, orb);
      });

      if (worldPts.length >= 2) {
        const lineGeo = new THREE.BufferGeometry().setFromPoints(worldPts);
        const lineMat = new THREE.LineBasicMaterial({ color: 0xe11d48 });
        measureGroup.add(new THREE.Line(lineGeo, lineMat));
      }
    }

    buildClipped3DPolygon(propsRef.current.boundaryPolygons, propsRef.current.basemapId);
    updateCartoonCars(0, 0);
    updatePoiZoomScales();

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    let rafId = 0;
    let pollTimerId = 0;
    let disposed = false;
    let renderBusy = false;
    let renderDirty = false;
    let lastTimestamp = performance.now();
    let elapsedSec = 0;
    let lastHudEmitMs = 0;

    const flyState = {
      active: false,
      targetCamPos: new THREE.Vector3(),
      targetLookAt: new THREE.Vector3(),
      targetFov: initialView.fovDeg,
    };

    const projectOverlayLabels = () => {
      const { labels: showLabels, pois: showPois, landmarks: showLandmarks } = propsRef.current.layers;
      if (!showLabels || (!showPois && !showLandmarks)) {
        setLabels([]);
        return;
      }
      const w = renderer.domElement.clientWidth;
      const h = renderer.domElement.clientHeight;
      const selectedLabel = propsRef.current.selectedPoi?.label;
      const nextLabels: ProjectedLabel[] = [];
      const placedBoxes: Array<{ l: number; r: number; t: number; b: number }> = [];

      const tryPlaceLabel = (
        key: string,
        text: string,
        kind: GeoPoi['kind'],
        wx: number,
        wy: number,
        wz: number,
        scale: number,
        forceAlways: boolean
      ) => {
        _vec3A.set(wx, wy, wz);
        _vec3A.project(camera);
        const inFront = _vec3A.z < 1 && _vec3A.z > -1;
        const sx = ((_vec3A.x + 1) * 0.5) * w;
        const sy = ((-_vec3A.y + 1) * 0.5) * h;
        const inBounds = sx > 36 && sx < w - 36 && sy > 44 && sy < h - 84;
        if (!inFront || !inBounds) return;

        const estW = Math.min(200, text.length * 6.5 + 22) * scale;
        const estH = 22 * scale;
        const box = {
          l: sx - estW * 0.5,
          r: sx + estW * 0.5,
          t: sy - estH - 4,
          b: sy + 2,
        };

        if (!forceAlways) {
          for (const p of placedBoxes) {
            if (box.l < p.r && box.r > p.l && box.t < p.b && box.b > p.t) {
              return;
            }
          }
        }
        placedBoxes.push(box);
        nextLabels.push({
          key,
          text,
          kind,
          x: Math.round(sx),
          y: Math.round(sy),
          scale,
          visible: true,
        });
      };

      // 1. Selected POI or landmark always gets top priority
      if (selectedLabel) {
        if (showPois) {
          const selPoi = poiAnchors.find((a) => a.poi.label === selectedLabel);
          if (selPoi) {
            tryPlaceLabel(
              selPoi.poi.label,
              selPoi.poi.label,
              selPoi.poi.kind,
              selPoi.x,
              selPoi.baseTopY * selPoi.currentScale,
              selPoi.z,
              selPoi.currentLabelScale,
              true
            );
          }
        }
        if (showLandmarks) {
          const selLm = landmarkAnchors.find((a) => a.poi.label === selectedLabel);
          if (selLm) {
            tryPlaceLabel(
              selLm.poi.label,
              selLm.poi.label,
              selLm.poi.kind,
              selLm.x,
              selLm.baseTopY * selLm.currentScale,
              selLm.z,
              selLm.currentLabelScale,
              true
            );
          }
        }
      }

      // 2. Priority Kecamatan Pins
      if (showPois) {
        for (const anchor of poiAnchors) {
          const { poi } = anchor;
          if (poi.label === selectedLabel) continue;
          if (!KEY_LABEL_KINDS.has(poi.kind) || !PRIORITY_LABEL_NAMES.has(poi.label)) continue;
          tryPlaceLabel(
            poi.label,
            poi.label,
            poi.kind,
            anchor.x,
            anchor.baseTopY * anchor.currentScale,
            anchor.z,
            anchor.currentLabelScale,
            false
          );
        }
      }

      // 3. Building Landmarks (Offices -> Warehouses -> Rice Mills), collision-filtered by zoom screen distance
      if (showLandmarks) {
        const orderedLandmarks = [...landmarkAnchors].sort((a, b) => {
          const rank = (k: GeoPoi['kind']) =>
            k === 'building-office' ? 0 : k === 'building-warehouse' ? 1 : 2;
          return rank(a.poi.kind) - rank(b.poi.kind);
        });
        for (const lm of orderedLandmarks) {
          if (lm.poi.label === selectedLabel) continue;
          tryPlaceLabel(
            lm.poi.label,
            lm.poi.label,
            lm.poi.kind,
            lm.x,
            lm.baseTopY * lm.currentScale,
            lm.z,
            lm.currentLabelScale,
            false
          );
        }
      }

      setLabels(nextLabels);
    };

    const emitCameraTelemetry = () => {
      if (!propsRef.current.onCameraUpdate) return;
      _vec3B.copy(camera.position).sub(controls.target);
      const dist = _vec3B.length();
      const horiz = Math.hypot(_vec3B.x, _vec3B.z);
      const pitchDeg = Math.round(THREE.MathUtils.radToDeg(Math.atan2(_vec3B.y, horiz)));
      const lookX = -_vec3B.x;
      const lookZ = -_vec3B.z;
      let heading = THREE.MathUtils.radToDeg(Math.atan2(lookX, -lookZ));
      if (heading < 0) heading += 360;

      const viewportH = renderer.domElement.clientHeight || window.innerHeight;
      const visibleHeightKm = 2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
      const kmPerPx = visibleHeightKm / Math.max(1, viewportH);
      const scaleRatio = Math.max(100, Math.round((kmPerPx * 1000) / METERS_PER_CSS_PX));
      const targetLatLon = worldXZToLatLon(controls.target.x, controls.target.z);
      const leafletZoom = kmPerPxToLeafletZoom(kmPerPx, targetLatLon.lat);

      propsRef.current.onCameraUpdate({
        headingDeg: Math.round(heading),
        distanceKm: Number(dist.toFixed(1)),
        pitchDeg,
        kmPerPx,
        scaleRatio,
        centerLat: targetLatLon.lat,
        centerLon: targetLatLon.lon,
        leafletZoom,
      });
    };

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        pollTimerId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          pollTimerId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          pollTimerId = window.setTimeout(cb, 80);
        }
      };
      pollTimerId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      rafId = requestAnimationFrame((now) => {
        if (disposed) return;
        renderDirty = false;
        const dt = Math.min(0.1, Math.max(0.001, (now - lastTimestamp) / 1000));
        lastTimestamp = now;
        elapsedSec += dt;

        if (flyState.active) {
          const lambda = 5.5;
          camera.position.x = THREE.MathUtils.damp(camera.position.x, flyState.targetCamPos.x, lambda, dt);
          camera.position.y = THREE.MathUtils.damp(camera.position.y, flyState.targetCamPos.y, lambda, dt);
          camera.position.z = THREE.MathUtils.damp(camera.position.z, flyState.targetCamPos.z, lambda, dt);

          controls.target.x = THREE.MathUtils.damp(controls.target.x, flyState.targetLookAt.x, lambda, dt);
          controls.target.y = THREE.MathUtils.damp(controls.target.y, flyState.targetLookAt.y, lambda, dt);
          controls.target.z = THREE.MathUtils.damp(controls.target.z, flyState.targetLookAt.z, lambda, dt);

          if (Math.abs(camera.fov - flyState.targetFov) > 0.05) {
            camera.fov = THREE.MathUtils.damp(camera.fov, flyState.targetFov, lambda, dt);
            camera.updateProjectionMatrix();
          }

          const distPos = camera.position.distanceTo(flyState.targetCamPos);
          const distTgt = controls.target.distanceTo(flyState.targetLookAt);
          if (distPos < 0.05 && distTgt < 0.05) {
            flyState.active = false;
            scheduleDetailRefresh(true);
          }
        }

        const camMoved = controls.update();
        updateCartoonCars(dt, elapsedSec);
        updatePoiZoomScales();

        for (const a of poiAnchors) {
          if (a.spinner) a.spinner.rotation.y = elapsedSec * 1.1;
        }

        renderer.render(scene, camera);

        if (camMoved || flyState.active || now - lastHudEmitMs > 120) {
          lastHudEmitMs = now;
          projectOverlayLabels();
          emitCameraTelemetry();
        }

        const done = () => {
          renderBusy = false;
          if (!disposed && (renderDirty || true)) {
            requestRender();
          }
        };

        if (isSoftwareGl) {
          afterDraw(done);
        } else {
          done();
        }
      });
    }

    const onControlsStart = () => {
      flyState.active = false;
    };
    const onControlsChange = () => {
      projectOverlayLabels();
      emitCameraTelemetry();
      scheduleDetailRefresh(false);
      requestRender();
    };
    controls.addEventListener('start', onControlsStart);
    controls.addEventListener('change', onControlsChange);

    const raycaster = new THREE.Raycaster();
    let lastHoverRaycast = 0;
    let pointerDownPos = { x: 0, y: 0 };

    const updateMouseNDC = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect();
      _mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      _mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverRaycast < 45) return;
      lastHoverRaycast = now;

      updateMouseNDC(e.clientX, e.clientY);
      raycaster.layers.set(0);
      raycaster.setFromCamera(_mouse, camera);
      const hits = raycaster.intersectObjects(polygonMeshes, false);
      if (hits.length > 0) {
        const pt = hits[0].point;
        const { lat, lon } = worldXZToLatLon(pt.x, pt.z);
        const utm = latLonToUtm51S(lat, lon);
        const insideKonawe = isPointInKonawe(lon, lat);
        propsRef.current.onHoverTelemetry({
          lat,
          lon,
          utmE: utm.easting,
          utmN: utm.northing,
          insideKonawe,
        });
      } else {
        propsRef.current.onHoverTelemetry(null);
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      const dragDist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dragDist > 5) return;

      updateMouseNDC(e.clientX, e.clientY);

      if (propsRef.current.measureMode) {
        raycaster.layers.set(0);
        raycaster.setFromCamera(_mouse, camera);
        const hits = raycaster.intersectObjects(polygonMeshes, false);
        if (hits.length > 0) {
          const pt = hits[0].point;
          const { lat, lon } = worldXZToLatLon(pt.x, pt.z);
          propsRef.current.onAddMeasurePoint({ lat, lon });
        }
        return;
      }

      if (propsRef.current.layers.pois || propsRef.current.layers.landmarks) {
        raycaster.layers.set(1);
        raycaster.setFromCamera(_mouse, camera);
        const poiHits = raycaster.intersectObjects(clickableMeshes, false);
        for (const hit of poiHits) {
          const poi = hit.object.userData.poi as GeoPoi;
          const isBuilding = poi.kind.startsWith('building-');
          if (isBuilding && !propsRef.current.layers.landmarks) continue;
          if (!isBuilding && !propsRef.current.layers.pois) continue;
          propsRef.current.onSelectPoi(poi);
          return;
        }
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      projectOverlayLabels();
      emitCameraTelemetry();
      requestRender();
    };
    window.addEventListener('resize', handleResize);

    sceneApiRef.current = {
      rebuildClippedPolygonMap: (polys: [number, number][][], bmId: LeafletBasemapId) => {
        buildClipped3DPolygon(polys, bmId);
        requestRender();
      },
      updateBasemap: (bmId: LeafletBasemapId, polys: [number, number][][]) => {
        activeAtlas?.cancel();
        activeAtlas?.texture.dispose();
        const nextAtlas = createLeafletTileAtlasTexture(bmId, polys, maxAniso, () => {
          requestRender();
        });
        activeAtlas = nextAtlas;
        topCapMat.map = nextAtlas.texture;
        topCapMat.needsUpdate = true;
        scheduleDetailRefresh(true);
        requestRender();
      },
      updateLayerVisibility: (l: LayerVisibility) => {
        poiGroup.visible = l.pois;
        landmarkGroup.visible = l.landmarks;
        projectOverlayLabels();
        requestRender();
      },
      updateMeasureVisuals: (pts: MeasurePoint[]) => {
        rebuildMeasureVisuals(pts);
        requestRender();
      },
      updateCustomPolygons: (polys: [number, number][][]) => {
        rebuildCustomPolygons(polys);
        requestRender();
      },
      updateSelectedPoi: (poi: GeoPoi | null) => {
        if (poi) {
          const poiAnchor = poiAnchors.find((a) => a.poi.label === poi.label);
          const lmAnchor = landmarkAnchors.find((a) => a.poi.label === poi.label);
          const { x, z } = latLonToWorldXZ(poi.lat, poi.lon);
          if (lmAnchor) {
            const s = lmAnchor.currentScale * 0.72;
            selectionHalo.position.set(x, Math.max(0.04, 0.08 * lmAnchor.currentScale), z);
            selectionHalo.scale.setScalar(s);
          } else {
            const s = poiAnchor?.currentScale ?? 1;
            selectionHalo.position.set(x, Math.max(0.05, 0.14 * s), z);
            selectionHalo.scale.setScalar(s);
          }
          selectionHalo.visible = true;
        } else {
          selectionHalo.visible = false;
        }
        projectOverlayLabels();
        requestRender();
      },
      startFlyTo: (req: CameraFlyRequest) => {
        const { x, z } = latLonToWorldXZ(req.lat, req.lon);
        flyState.targetLookAt.set(x, 0, z);

        const hRad = THREE.MathUtils.degToRad(req.headingDeg);
        const pRad = THREE.MathUtils.degToRad(Math.max(12, Math.min(89, 90 - req.pitchDeg)));
        const d = Math.max(1.2, Math.min(220, req.distanceKm));

        flyState.targetCamPos.set(
          x - Math.sin(hRad) * Math.cos(pRad) * d,
          Math.sin(pRad) * d,
          z + Math.cos(hRad) * Math.cos(pRad) * d
        );
        flyState.targetFov = Math.max(20, Math.min(65, req.fovDeg));
        flyState.active = true;
        requestRender();
      },
      requestRender,
    };

    projectOverlayLabels();
    emitCameraTelemetry();
    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.clearTimeout(pollTimerId);
      if (detailDebounceTimer !== null) window.clearTimeout(detailDebounceTimer);
      activeAtlas?.cancel();
      activeAtlas?.texture.dispose();
      activeDetailPatch?.cancel();
      activeDetailPatch?.texture.dispose();
      window.removeEventListener('resize', handleResize);
      controls.removeEventListener('start', onControlsStart);
      controls.removeEventListener('change', onControlsChange);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);

      controls.dispose();
      shadowTex.dispose();
      toonGradient.dispose();

      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh || (obj as THREE.Line).isLine) {
          const m = obj as THREE.Mesh;
          m.geometry?.dispose();
          if (Array.isArray(m.material)) m.material.forEach((mat) => mat.dispose());
          else m.material?.dispose();
        }
      });

      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneApiRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const prevBasemapRef = useRef<LeafletBasemapId>(basemapId);
  const prevBoundaryRef = useRef<[number, number][][]>(boundaryPolygons);

  useEffect(() => {
    if (prevBoundaryRef.current !== boundaryPolygons) {
      prevBoundaryRef.current = boundaryPolygons;
      prevBasemapRef.current = basemapId;
      sceneApiRef.current?.rebuildClippedPolygonMap(boundaryPolygons, basemapId);
      return;
    }
    if (prevBasemapRef.current !== basemapId) {
      prevBasemapRef.current = basemapId;
      sceneApiRef.current?.updateBasemap(basemapId, boundaryPolygons);
    }
  }, [basemapId, boundaryPolygons]);

  useEffect(() => {
    sceneApiRef.current?.updateLayerVisibility(layers);
  }, [layers]);

  useEffect(() => {
    sceneApiRef.current?.updateMeasureVisuals(measurePoints);
  }, [measurePoints]);

  useEffect(() => {
    sceneApiRef.current?.updateCustomPolygons(customPolygons);
  }, [customPolygons]);

  useEffect(() => {
    if (flyRequest) {
      sceneApiRef.current?.startFlyTo(flyRequest);
    }
  }, [flyRequest]);

  useEffect(() => {
    sceneApiRef.current?.updateSelectedPoi(selectedPoi);
  }, [selectedPoi]);

  return (
    <div className={`relative w-full h-full ${measureMode ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}>
      <div ref={mountRef} className="w-full h-full" />

      {/* Projected Comic-Ink Landmark & Kecamatan Labels */}
      {layers.labels && (layers.pois || layers.landmarks) && !contextLost && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden z-10">
          {labels.map(
            (lbl) =>
              lbl.visible && (
                <button
                  key={lbl.key}
                  type="button"
                  onClick={() => {
                    const foundPoi = KONAWE_POIS.find((p) => p.label === lbl.key);
                    if (foundPoi) {
                      onSelectPoi(foundPoi);
                      return;
                    }
                    const foundLm = KONAWE_LANDMARKS.find((l) => l.label === lbl.key);
                    if (foundLm) onSelectPoi(landmarkToGeoPoi(foundLm));
                  }}
                  style={{
                    transform: `translate3d(${lbl.x}px, ${lbl.y}px, 0) translate(-50%, -100%) scale(${lbl.scale.toFixed(2)})`,
                  }}
                  className={`pointer-events-auto absolute top-0 left-0 px-2 py-0.5 font-bold tracking-tight whitespace-nowrap rounded-lg border-2 border-slate-900 shadow-[2px_2px_0_#0f172a] transition-colors ${
                    lbl.kind.startsWith('building-') ? 'text-[10px]' : 'text-[11px] px-2.5'
                  } ${
                    selectedPoi?.label === lbl.key
                      ? 'bg-emerald-400 text-slate-950'
                      : lbl.kind === 'capital'
                      ? 'bg-emerald-200 text-slate-950 hover:bg-emerald-100'
                      : lbl.kind === 'building-office'
                      ? 'bg-emerald-100 text-slate-950 hover:bg-emerald-50'
                      : lbl.kind === 'building-warehouse'
                      ? 'bg-sky-100 text-slate-950 hover:bg-sky-50'
                      : lbl.kind === 'building-mill'
                      ? 'bg-amber-100 text-slate-950 hover:bg-amber-50'
                      : 'bg-[#fffdf7] text-slate-900 hover:bg-sky-100'
                  }`}
                >
                  {lbl.text}
                </button>
              )
          )}
        </div>
      )}

      {/* WebGL Context Lost Fallback */}
      {contextLost && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#cbeafe]/95 p-6">
          <div className="max-w-md border-2 border-slate-900 bg-[#fffdf7] p-6 rounded-2xl text-center shadow-[4px_4px_0_#0f172a]">
            <h2 className="text-lg font-bold text-slate-900">Konteks WebGL Terputus</h2>
            <p className="mt-2 text-sm text-slate-700">
              GPU browser mereset konteks grafis 3D. Muat ulang halaman untuk memulihkan tampilan peta kartun Konawe.
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
