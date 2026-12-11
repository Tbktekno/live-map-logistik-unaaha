import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Navigation, X } from 'lucide-react';
import { ControlDock, type AppViewMode } from './components/ControlDock';
import { LeafletMapView } from './components/LeafletMapView';
import {
  GOOGLE_EARTH_SOURCE,
  KONAWE_BOUNDARY_POLYGONS,
  type GeoPoi,
} from './data/konaweGeoData';
import { KONAWE_CARTOON_ROADS } from './data/konaweRoads';
import type { LeafletBasemapId } from './three/leafletTileBridge';
import {
  KonaweViewport,
  type CameraFlyRequest,
  type CameraTelemetry,
  type HoverTelemetry,
  type LayerVisibility,
  type MeasurePoint,
  type SharedCameraView,
} from './three/KonaweViewport';
import { formatDms, latLonToUtm51S } from './utils/geoProjection';
import { buildCartoonCarFleet, compileCartoonRoads } from './utils/roadTraffic';

const NICE_KM_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100];

function computeScaleBar(kmPerPx: number): { widthPx: number; label: string; halfLabel: string } {
  if (!kmPerPx || kmPerPx <= 0) {
    return { widthPx: 110, label: '5 km', halfLabel: '2.5' };
  }
  let chosenKm = 5;
  let bestDiff = Infinity;
  for (const step of NICE_KM_STEPS) {
    const px = step / kmPerPx;
    const diff = Math.abs(px - 115);
    if (px >= 70 && px <= 185 && diff < bestDiff) {
      bestDiff = diff;
      chosenKm = step;
    }
  }
  const widthPx = Math.max(60, Math.min(200, Math.round(chosenKm / kmPerPx)));
  const label = chosenKm < 1 ? `${Math.round(chosenKm * 1000)} m` : `${chosenKm} km`;
  const half = chosenKm / 2;
  const halfLabel = chosenKm < 1 ? `${Math.round(half * 1000)}` : `${half}`;
  return { widthPx, label, halfLabel };
}

export default function App() {
  const [viewMode, setViewMode] = useState<AppViewMode>('3d');
  const [basemapId, setBasemapId] = useState<LeafletBasemapId>('osm');
  const [dockCollapsed, setDockCollapsed] = useState(false);

  const [layers, setLayers] = useState<LayerVisibility>({
    pois: true,
    landmarks: true,
    labels: true,
  });

  const roadTrafficSummary = useMemo(() => {
    const compiled = compileCartoonRoads(KONAWE_CARTOON_ROADS);
    const fleet = buildCartoonCarFleet(compiled);
    return {
      roadCount: compiled.length,
      carCount: fleet.length,
    };
  }, []);

  // Shared camera state persisted seamlessly across 3D <-> 2D mode switches
  const sharedViewRef = useRef<SharedCameraView>({
    lat: GOOGLE_EARTH_SOURCE.centerLat,
    lon: GOOGLE_EARTH_SOURCE.centerLon,
    distanceKm: Number((GOOGLE_EARTH_SOURCE.cameraDistanceM / 1000).toFixed(1)),
    headingDeg: GOOGLE_EARTH_SOURCE.headingDeg,
    pitchDeg: 34,
    fovDeg: GOOGLE_EARTH_SOURCE.fovDeg,
  });

  const [flyRequest, setFlyRequest] = useState<CameraFlyRequest | null>(null);
  const [hoverTelemetry, setHoverTelemetry] = useState<HoverTelemetry | null>(null);
  const [selectedPoi, setSelectedPoi] = useState<GeoPoi | null>(null);
  const [cameraHud, setCameraHud] = useState<CameraTelemetry>({
    headingDeg: Math.round(GOOGLE_EARTH_SOURCE.headingDeg),
    distanceKm: Number((GOOGLE_EARTH_SOURCE.cameraDistanceM / 1000).toFixed(1)),
    pitchDeg: 34,
    kmPerPx: 0.047,
    scaleRatio: 180000,
    centerLat: GOOGLE_EARTH_SOURCE.centerLat,
    centerLon: GOOGLE_EARTH_SOURCE.centerLon,
    leafletZoom: 10,
  });

  const [measureMode, setMeasureMode] = useState(false);
  const [measurePoints, setMeasurePoints] = useState<MeasurePoint[]>([]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleToggleLayer = useCallback((key: keyof LayerVisibility) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleFlyTo = useCallback((req: Omit<CameraFlyRequest, 'id'>) => {
    sharedViewRef.current = { ...req };
    setFlyRequest({ ...req, id: Date.now() + Math.random() });
  }, []);

  const handleAddMeasurePoint = useCallback((pt: Omit<MeasurePoint, 'id'>) => {
    setMeasurePoints((prev) => [...prev, { ...pt, id: `${Date.now()}-${prev.length}` }]);
  }, []);

  const handleCameraUpdate = useCallback((telemetry: CameraTelemetry) => {
    setCameraHud(telemetry);
    sharedViewRef.current = {
      lat: telemetry.centerLat,
      lon: telemetry.centerLon,
      distanceKm: telemetry.distanceKm,
      headingDeg: telemetry.headingDeg || sharedViewRef.current.headingDeg,
      pitchDeg: telemetry.pitchDeg > 2 ? telemetry.pitchDeg : sharedViewRef.current.pitchDeg,
      fovDeg: sharedViewRef.current.fovDeg,
    };
  }, []);

  const handleChangeViewMode = useCallback((nextMode: AppViewMode) => {
    setFlyRequest(null);
    setViewMode(nextMode);
  }, []);

  const activeBoundaryVertexCount = KONAWE_BOUNDARY_POLYGONS.reduce((acc, r) => acc + r.length, 0);
  const selectedUtm = selectedPoi ? latLonToUtm51S(selectedPoi.lat, selectedPoi.lon) : null;
  const scaleBar = computeScaleBar(cameraHud.kmPerPx);

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#cbeafe]">
      {/* Synchronized Interactive Cartoon Map Stage (3D View or Leaflet 2D) */}
      {viewMode === '3d' ? (
        <KonaweViewport
          basemapId={basemapId}
          boundaryPolygons={KONAWE_BOUNDARY_POLYGONS}
          layers={layers}
          initialView={sharedViewRef.current}
          flyRequest={flyRequest}
          measureMode={measureMode}
          measurePoints={measurePoints}
          customPolygons={[]}
          selectedPoi={selectedPoi}
          onHoverTelemetry={setHoverTelemetry}
          onSelectPoi={setSelectedPoi}
          onAddMeasurePoint={handleAddMeasurePoint}
          onCameraUpdate={handleCameraUpdate}
        />
      ) : (
        <LeafletMapView
          basemapId={basemapId}
          boundaryPolygons={KONAWE_BOUNDARY_POLYGONS}
          layers={layers}
          initialView={sharedViewRef.current}
          flyRequest={flyRequest}
          measureMode={measureMode}
          measurePoints={measurePoints}
          customPolygons={[]}
          selectedPoi={selectedPoi}
          onHoverTelemetry={setHoverTelemetry}
          onSelectPoi={setSelectedPoi}
          onAddMeasurePoint={handleAddMeasurePoint}
          onCameraUpdate={handleCameraUpdate}
        />
      )}

      {/* Cartoon Comic-Card Top-Left Title, Coordinate Readout & True Map Scale Bar */}
      <header className="pointer-events-none fixed top-4 left-4 z-[500] max-w-[min(560px,92vw)]">
        <div className="pointer-events-auto rounded-2xl border-2 border-slate-900 bg-[#fffdf7] px-4 py-3 shadow-[4px_4px_0_#0f172a]">
          <div className="flex items-baseline justify-between gap-4">
            <h1 className="text-base font-extrabold tracking-tight text-slate-900 whitespace-nowrap">
              Peta Kartun Konawe · {viewMode === '3d' ? '3D View' : 'Leaflet 2D'}
            </h1>
            <span className="font-mono-tabular text-[11px] font-bold text-sky-700 whitespace-nowrap">
              Zoom Z{cameraHud.leafletZoom} · Arah {cameraHud.headingDeg}° · {cameraHud.distanceKm} km
            </span>
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs font-semibold text-slate-600">
            <span>Leaflet.js EPSG:3857</span>
            <span aria-hidden="true">·</span>
            <span>Skala Asli 1:1</span>
            <span aria-hidden="true">·</span>
            <span>Batasan Poligon ({activeBoundaryVertexCount} simpul)</span>
          </div>

          {/* Live Graphic Scale Bar & Representative Ratio */}
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-4 border-t-2 border-slate-200 pt-2">
            <div className="flex flex-col gap-1">
              <div
                className="flex items-center justify-between font-mono-tabular text-[10px] font-bold text-slate-800"
                style={{ width: `${scaleBar.widthPx}px` }}
              >
                <span>0</span>
                <span>{scaleBar.halfLabel}</span>
                <span>{scaleBar.label}</span>
              </div>
              <div
                className="flex h-2 overflow-hidden rounded-sm border-2 border-slate-900"
                style={{ width: `${scaleBar.widthPx}px` }}
              >
                <div className="h-full w-1/2 bg-amber-300" />
                <div className="h-full w-1/2 bg-slate-900" />
              </div>
            </div>

            <div className="font-mono-tabular text-right text-[11px]">
              <div className="font-bold text-emerald-700">
                Skala 1 : {cameraHud.scaleRatio.toLocaleString('id-ID')}
              </div>
              <div className="text-[10px] font-medium text-slate-600">
                {(cameraHud.kmPerPx * 1000).toFixed(1)} m/piksel · 1 unit = 1 km
              </div>
            </div>
          </div>

          {/* Live Cursor Telemetry Row */}
          <div className="mt-2.5 border-t-2 border-slate-200 pt-2 font-mono-tabular text-[11px] font-semibold text-slate-800">
            {hoverTelemetry ? (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span>
                  {hoverTelemetry.lat.toFixed(5)}°, {hoverTelemetry.lon.toFixed(5)}°
                </span>
                <span className="text-slate-600">
                  UTM 51S {hoverTelemetry.utmE}E {hoverTelemetry.utmN}N
                </span>
                <span className={hoverTelemetry.insideKonawe ? 'text-emerald-700 font-bold' : 'text-slate-500'}>
                  {hoverTelemetry.insideKonawe ? 'Dalam Poligon' : 'Luar Batas'}
                </span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-x-3 text-slate-600">
                <span>
                  Pusat Tampilan: {cameraHud.centerLat.toFixed(5)}°, {cameraHud.centerLon.toFixed(5)}°
                </span>
                <span>Geser atau zoom peta secara interaktif</span>
              </div>
            )}
          </div>

          {/* Selected POI Inspector Row */}
          {selectedPoi && selectedUtm && (
            <div className="mt-2.5 flex items-center justify-between gap-3 border-t-2 border-slate-200 pt-2 text-xs">
              <div className="min-w-0">
                <div className="font-bold text-emerald-700 truncate">{selectedPoi.label}</div>
                <div className="font-mono-tabular text-[11px] text-slate-600">
                  {formatDms(selectedPoi.lat, true)} · {formatDms(selectedPoi.lon, false)} · UTM{' '}
                  {selectedUtm.easting}E {selectedUtm.northing}N
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() =>
                    handleFlyTo({
                      lat: selectedPoi.lat,
                      lon: selectedPoi.lon,
                      distanceKm: 6.5,
                      headingDeg: 335,
                      pitchDeg: 36,
                      fovDeg: 35,
                    })
                  }
                  className="flex items-center gap-1 rounded-xl border-2 border-slate-900 bg-emerald-400 px-2.5 py-1 text-[11px] font-bold text-slate-950 hover:bg-emerald-300 transition-colors whitespace-nowrap"
                >
                  <Navigation className="h-3 w-3" />
                  <span>Zoom Jalan</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedPoi(null)}
                  className="rounded-xl border-2 border-slate-900 bg-slate-100 p-1 text-slate-800 hover:bg-rose-200"
                  aria-label="Tutup pilihan lokasi"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* Unified Collapsible Bottom Control Dock */}
      <ControlDock
        collapsed={dockCollapsed}
        onToggleCollapse={() => setDockCollapsed((prev) => !prev)}
        viewMode={viewMode}
        onChangeViewMode={handleChangeViewMode}
        basemapId={basemapId}
        onChangeBasemap={setBasemapId}
        activeBoundaryVertexCount={activeBoundaryVertexCount}
        activeBoundaryPolyCount={KONAWE_BOUNDARY_POLYGONS.length}
        roadCount={roadTrafficSummary.roadCount}
        carCount={roadTrafficSummary.carCount}
        layers={layers}
        onToggleLayer={handleToggleLayer}
        measureMode={measureMode}
        onToggleMeasureMode={() => setMeasureMode((prev) => !prev)}
        measurePoints={measurePoints}
        onClearMeasure={() => setMeasurePoints([])}
      />
    </main>
  );
}
