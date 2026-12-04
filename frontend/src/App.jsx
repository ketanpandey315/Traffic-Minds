import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, Bell, CarFront, Clock3, Download, FileVideo,
  Gauge, LayoutDashboard, Menu, Settings, ShieldCheck, Upload, Video, X,
  Zap, BusFront, Truck, Bike, FileText, Play, RefreshCw, CheckCircle2, Radio,
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import "./App.css";
import "./App.integration.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Live Monitor", icon: Radio },
  { label: "Video analysis", icon: Video },
  { label: "Risk analytics", icon: Activity },
  { label: "Reports", icon: FileText },
];

const categoryIcons = {
  car: CarFront,
  bus: BusFront,
  truck: Truck,
  motorcycle: Bike,
  bicycle: Bike,
  person: Activity,
};

function formatNumber(value) {
  return Number(value || 0).toLocaleString("en-IN");
}

function makeTrendData(result) {
  const rows = result?.frame_series || [];
  if (!rows.length) return [];
  const maxPoints = 60;
  const step = Math.max(1, Math.ceil(rows.length / maxPoints));
  return rows
    .filter((_, index) => index % step === 0 || index === rows.length - 1)
    .map((row) => ({
      time: `F${row.frame}`,
      interactions: row.close_interactions,
    }));
}

function MetricCard({ icon: Icon, label, value, detail, tone = "blue" }) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${tone}`}><Icon size={18} /></div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-detail">{detail}</div>
    </div>
  );
}

function RiskRow({ level, count, percent, color }) {
  return (
    <div className="risk-row">
      <div className="risk-row-top">
        <span className="risk-name"><i className={`risk-dot ${color}`} />{level}</span>
        <strong>{formatNumber(count)}</strong>
      </div>
      <div className="risk-track"><span className={color} style={{ width: `${percent}%` }} /></div>
    </div>
  );
}

function ProcessingNotice({ isProcessing, error }) {
  if (error) {
    return <div className="integration-error"><AlertTriangle size={17} /><span>{error}</span></div>;
  }
  if (!isProcessing) return null;
  return (
    <div className="processing-banner">
      <span className="processing-spinner" />
      <div>
        <strong>Processing video with YOLO26m + ByteTrack</strong>
        <p>Detection, tracking and risk analysis are running. CPU processing can take several minutes for longer videos. Keep this tab open.</p>
      </div>
    </div>
  );
}

function DownloadActions({ result }) {
  if (!result?.job_id) return null;
  const videoHref = `${API_BASE}${result.video_url}`;
  const logHref = `${API_BASE}${result.log_url}`;
  return (
    <div className="download-actions">
      <a className="button button-primary" href={videoHref} target="_blank" rel="noreferrer">
        <Play size={15} /> Open annotated video
      </a>
      <a className="button button-secondary" href={videoHref} download>
        <Download size={15} /> Download MP4
      </a>
      <a className="button button-secondary" href={logHref} download>
        <FileText size={15} /> Download traffic log
      </a>
    </div>
  );
}

function VideoPanel({
  file, previewUrl, result, onChoose, onClear, onAnalyze, isProcessing, error,
}) {
  const inputRef = useRef(null);
  const annotatedUrl = result?.video_url ? `${API_BASE}${result.video_url}` : "";
  const displayUrl = annotatedUrl || previewUrl;

  return (
    <section className="panel video-panel">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">VIDEO MONITOR</div>
          <h2>{result ? "Annotated traffic footage" : "Traffic footage"}</h2>
        </div>
        <span className="live-badge"><span /> {result ? "ANALYSIS COMPLETE" : file ? "VIDEO SELECTED" : "AWAITING VIDEO"}</span>
      </div>

      {displayUrl ? (
        <div className="video-frame">
          <video key={displayUrl} src={displayUrl} controls playsInline />
          {!isProcessing && (
            <button className="video-clear" onClick={onClear} aria-label="Remove selected video"><X size={16} /></button>
          )}
        </div>
      ) : (
        <button className="video-empty" onClick={() => inputRef.current?.click()}>
          <div className="upload-symbol"><Upload size={25} /></div>
          <strong>Upload a traffic video</strong>
          <span>Select a video from your computer to analyse it.</span>
          <em><FileVideo size={15} /> MP4, MOV, AVI or MKV</em>
        </button>
      )}

      <input
        ref={inputRef}
        className="hidden-input"
        type="file"
        accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,.mkv"
        onChange={onChoose}
      />

      <div className="video-footer">
        <div className="video-file">
          <div className="file-icon"><FileVideo size={17} /></div>
          <div>
            <strong>{file?.name || result?.source_video || "No video selected"}</strong>
            <small>{file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB · ${result ? "Analysed" : "Ready for analysis"}` : "Choose a file to get started"}</small>
          </div>
        </div>
        <div className="video-actions">
          <button className="button button-secondary" onClick={() => inputRef.current?.click()} disabled={isProcessing}>
            <Upload size={15} /> {file ? "Change video" : "Browse files"}
          </button>
          <button className="button button-primary" onClick={onAnalyze} disabled={!file || isProcessing}>
            {isProcessing ? <><span className="button-spinner" /> Processing</> : <><Zap size={15} /> Analyse video</>}
          </button>
        </div>
      </div>
      <ProcessingNotice isProcessing={isProcessing} error={error} />
      {result && <DownloadActions result={result} />}
      <div className="notice"><ShieldCheck size={15} /> {result ? result.risk_note : "Selected video is sent to your local FastAPI server for YOLO26m detection and traffic-risk analysis."}</div>
    </section>
  );
}

function Dashboard({
  file, previewUrl, result, onChoose, onClear, onAnalyze, isProcessing, error, onNavigate,
}) {
  const trendData = useMemo(() => makeTrendData(result), [result]);
  const risks = result?.risk_levels || {};
  const high = risks.HIGH || 0;
  const medium = risks.MEDIUM || 0;
  const low = risks.LOW || 0;
  const riskTotal = high + medium + low;
  const categories = result?.vehicle_categories || {};

  return (
    <>
      <div className="page-intro">
        <div>
          <div className="eyebrow">COMMAND CENTRE</div>
          <h1>Traffic overview</h1>
          <p>Monitor road activity, vehicle movement and proximity-based risk indicators.</p>
        </div>
        <div className="intro-actions">
          <span className="date-chip"><Clock3 size={15} /> {result ? "Latest analysis results" : "Monitoring workspace"}</span>
          <button className="button button-primary" onClick={() => onNavigate("Video analysis")}><Upload size={16} /> Analyse a video</button>
        </div>
      </div>

      <div className="dashboard-grid">
        <div className="main-column">
          <VideoPanel
            file={file} previewUrl={previewUrl} result={result}
            onChoose={onChoose} onClear={onClear} onAnalyze={onAnalyze}
            isProcessing={isProcessing} error={error}
          />
          <section className="panel chart-panel">
            <div className="panel-heading">
              <div><div className="eyebrow">ACTIVITY OVER TIME</div><h2>Interaction history</h2></div>
              <span className="subtle-tag">{result ? "Actual frame data" : "Waiting for analysis"}</span>
            </div>
            {trendData.length ? (
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height={225}>
                  <AreaChart data={trendData} margin={{ top: 10, right: 8, left: -18, bottom: 0 }}>
                    <defs><linearGradient id="interactionFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#35b9db" stopOpacity={0.28} /><stop offset="100%" stopColor="#35b9db" stopOpacity={0} /></linearGradient></defs>
                    <CartesianGrid stroke="#283542" strokeDasharray="3 5" vertical={false} />
                    <XAxis dataKey="time" tick={{ fill: "#82909e", fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "#82909e", fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: "#17222d", border: "1px solid #344454", borderRadius: 10, color: "#edf4f8" }} />
                    <Area type="monotone" dataKey="interactions" name="Close interactions" stroke="#35b9db" strokeWidth={2.5} fill="url(#interactionFill)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="chart-empty"><Activity size={22} /><span>Interaction history will appear here after video analysis.</span></div>
            )}
          </section>
        </div>

        <div className="side-column">
          <section className="panel overview-panel">
            <div className="panel-heading">
              <div><div className="eyebrow">LIVE TRAFFIC OVERVIEW</div><h2>Detection summary</h2></div>
              <span className="status-pill"><span /> {result ? "Analysed" : "Ready"}</span>
            </div>
            <div className="metrics-grid">
              <MetricCard icon={CarFront} label="Vehicles detected" value={result ? formatNumber(result.unique_vehicles) : "—"} detail="Unique tracked IDs" tone="cyan" />
              <MetricCard icon={Activity} label="Close interactions" value={result ? formatNumber(result.close_interaction_events) : "—"} detail="Within proximity zone" tone="violet" />
              <MetricCard icon={Gauge} label="Frames processed" value={result ? formatNumber(result.frames_processed) : "—"} detail="Frames analysed" tone="amber" />
              <MetricCard icon={Zap} label="Average speed" value={result ? `${result.average_approx_speed_kmh} km/h` : "—"} detail="Approximate estimate" tone="green" />
            </div>
            <div className="vehicle-breakdown">
              <div className="mini-heading">VEHICLE CATEGORIES</div>
              {result ? (
                <div className="vehicle-types">
                  {Object.entries(categories).length ? Object.entries(categories).map(([name, count]) => {
                    const Icon = categoryIcons[name] || Activity;
                    return <span key={name}><Icon size={16} /> {name.charAt(0).toUpperCase() + name.slice(1)} <b>{count}</b></span>;
                  }) : <span>No vehicles detected in this video.</span>}
                </div>
              ) : <div className="placeholder-copy">Category counts will populate after analysis.</div>}
            </div>
          </section>

          <section className="panel risk-panel">
            <div className="panel-heading">
              <div><div className="eyebrow">PROXIMITY ASSESSMENT</div><h2>Traffic risk levels</h2></div>
              <AlertTriangle size={19} className="heading-icon" />
            </div>
            <div className="risk-summary">
              <RiskRow level="High risk" count={result ? high : "—"} percent={riskTotal ? high / riskTotal * 100 : 0} color="red" />
              <RiskRow level="Medium risk" count={result ? medium : "—"} percent={riskTotal ? medium / riskTotal * 100 : 0} color="yellow" />
              <RiskRow level="Low risk" count={result ? low : "—"} percent={riskTotal ? low / riskTotal * 100 : 0} color="green" />
            </div>
            <p className="risk-footnote">{result ? result.risk_note : "Actual risk levels will be calculated from the uploaded video. No sample statistics are shown."}</p>
          </section>
        </div>
      </div>
    </>
  );
}


function LiveMonitor({ onNavigate, onLiveComplete, isVisible }) {
  const [liveFile, setLiveFile] = useState(null);
  const [liveJob, setLiveJob] = useState(null);
  const [liveStats, setLiveStats] = useState(null);
  const [liveResult, setLiveResult] = useState(null);
  const [liveStatus, setLiveStatus] = useState("idle");
  const [liveError, setLiveError] = useState("");
  const inputRef = useRef(null);

  const startMonitoring = async (selected) => {
    if (!selected) return;
    setLiveFile(selected);
    setLiveJob(null);
    setLiveResult(null);
    setLiveStats(null);
    setLiveError("");
    setLiveStatus("uploading");
    const formData = new FormData();
    formData.append("file", selected);
    try {
      const response = await fetch(`${API_BASE}/api/live/start`, { method: "POST", body: formData });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `Server returned HTTP ${response.status}`);
      setLiveJob(payload);
      setLiveStatus("processing");
    } catch (err) {
      setLiveStatus("failed");
      setLiveError(`${err.message || "Could not start live processing."} Check that FastAPI is running at ${API_BASE}.`);
    }
  };

  useEffect(() => {
    if (!liveJob?.job_id || liveStatus !== "processing") return undefined;
    let active = true;
    const poll = async () => {
      try {
        const response = await fetch(`${API_BASE}/api/live/${liveJob.job_id}`);
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Could not read processing status.");
        if (!active) return;
        setLiveStats(payload.stats || null);
        if (payload.status === "completed" && payload.result) {
          setLiveResult(payload.result);
          setLiveStatus("completed");
          onLiveComplete?.(payload.result);
        } else if (payload.status === "failed") {
          setLiveStatus("failed");
          setLiveError(payload.error || "Video processing failed.");
        }
      } catch (err) {
        if (active) setLiveError(err.message || "Status update failed.");
      }
    };
    poll();
    const timer = window.setInterval(poll, 900);
    return () => { active = false; window.clearInterval(timer); };
  }, [liveJob, liveStatus, onLiveComplete]);

  const data = liveResult || liveStats || {};
  const risks = data.risk_levels || {};
  const high = Number(risks.HIGH || 0);
  const medium = Number(risks.MEDIUM || 0);
  const low = Number(risks.LOW || 0);
  const riskTotal = high + medium + low;
  const trendData = useMemo(() => makeTrendData(data), [data]);
  const isProcessing = liveStatus === "uploading" || liveStatus === "processing";
  const streamUrl = liveJob?.stream_url ? `${API_BASE}${liveJob.stream_url}` : "";
  const playbackUrl = liveResult && liveJob?.job_id ? `${API_BASE}/api/live/${liveJob.job_id}/playback` : "";

  return (
    <div className="live-monitor-page">
      <div className="page-intro">
        <div>
          <div className="eyebrow">TRAFFIC OPERATIONS CENTRE</div>
          <h1>Live traffic monitor</h1>
          <p>Select a video and monitoring starts automatically. Detection, tracking and risk indicators update as frames are processed.</p>
        </div>
        <div className="intro-actions">
          <span className="date-chip"><Radio size={14} /> {liveStatus === "completed" ? "ANNOTATED PLAYBACK" : isProcessing ? "PROCESSING LIVE" : "READY TO MONITOR"}</span>
          <button className="button button-primary" onClick={() => inputRef.current?.click()} disabled={isProcessing}>
            <Upload size={15} /> {liveFile ? "Select another video" : "Select video"}
          </button>
          <input ref={inputRef} className="hidden-input" type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,.mkv" onChange={(e) => { const f = e.target.files?.[0]; if (f) startMonitoring(f); e.target.value = ""; }} />
        </div>
      </div>

      {liveError && <div className="integration-error"><AlertTriangle size={17} /><span>{liveError}</span></div>}

      <div className="live-monitor-grid">
        <section className="panel live-monitor-video-panel">
          <div className="panel-heading">
            <div><div className="eyebrow">VIDEO MONITOR</div><h2>{liveResult ? "Processed traffic footage" : "Live processing feed"}</h2></div>
            <span className="live-badge"><span /> {liveStatus === "completed" ? "ANALYSIS COMPLETE" : isProcessing ? "DETECTION RUNNING" : liveStatus === "failed" ? "PROCESSING FAILED" : "AWAITING VIDEO"}</span>
          </div>
          {isProcessing && streamUrl && isVisible ? (
            <div className="live-video-frame"><img className="live-stream-image" src={streamUrl} alt="Live annotated traffic processing feed" /><div className="live-video-overlay"><span className="live-overlay-dot" /> LIVE DETECTION FEED</div></div>
          ) : playbackUrl && isVisible ? (
            <div className="live-video-frame"><img className="live-stream-image" src={playbackUrl} alt="Looping annotated traffic playback" /><div className="live-video-overlay"><span className="live-overlay-dot" /> ANNOTATED PLAYBACK · LOOPING</div></div>
          ) : isProcessing && !isVisible ? (
            <div className="live-video-frame live-video-empty"><div className="chart-empty"><Activity size={22} /><span>Monitoring continues in the background. Return to Live Monitor to view the feed.</span></div></div>
          ) : (
            <button className="video-empty live-video-empty" onClick={() => inputRef.current?.click()} disabled={isProcessing}>
              <div className="upload-symbol"><Upload size={25} /></div>
              <strong>{isProcessing ? "Uploading video…" : "Select traffic footage"}</strong>
              <span>{isProcessing ? "Preparing the processing feed." : "Choose a video. Detection will start automatically after upload."}</span>
              <em><FileVideo size={15} /> MP4, MOV, AVI or MKV</em>
            </button>
          )}
          <div className="live-playback-footer">
            <div><strong>{liveFile?.name || "No video selected"}</strong><small>{liveResult ? "Annotated output · completed analysis" : isProcessing ? `Processing frame ${formatNumber(data.frames_processed)} · metrics update automatically` : "Automatic processing starts after video selection"}</small></div>
            <div className="live-time">{formatNumber(data.frames_processed)} <span>frames</span></div>
          </div>
          {isProcessing && <div className="live-progress-track live-indeterminate"><span /></div>}
          {liveResult && <DownloadActions result={liveResult} />}
          <div className="notice"><ShieldCheck size={15} /> {liveResult ? "Processing is complete. The annotated video is now playing in a continuous loop." : "The feed displays annotated frames from the uploaded video while YOLO + ByteTrack processing runs."}</div>
        </section>

        <div className="live-monitor-side">
          <section className="panel overview-panel">
            <div className="panel-heading"><div><div className="eyebrow">LIVE TRAFFIC OVERVIEW</div><h2>Detection summary</h2></div><span className="status-pill"><span /> {liveResult ? "Analysed" : isProcessing ? "Updating" : "Waiting"}</span></div>
            <div className="metrics-grid">
              <MetricCard icon={CarFront} label="Vehicles detected" value={data.frames_processed ? formatNumber(data.unique_vehicles) : "—"} detail="Unique tracked IDs" tone="cyan" />
              <MetricCard icon={Activity} label="Close interactions" value={data.frames_processed ? formatNumber(data.close_interaction_events) : "—"} detail="Within proximity zone" tone="violet" />
              <MetricCard icon={Gauge} label="Frames processed" value={formatNumber(data.frames_processed)} detail="Frames analysed" tone="amber" />
              <MetricCard icon={Zap} label="Average speed" value={data.frames_processed ? `${data.average_approx_speed_kmh || 0} km/h` : "—"} detail="Approximate estimate" tone="green" />
            </div>
            <div className="vehicle-breakdown"><div className="mini-heading">VEHICLE CATEGORIES</div>{Object.keys(data.vehicle_categories || {}).length ? <div className="vehicle-types">{Object.entries(data.vehicle_categories).map(([name, count]) => { const Icon = categoryIcons[name] || Activity; return <span key={name}><Icon size={16} /> {name.charAt(0).toUpperCase() + name.slice(1)} <b>{count}</b></span>; })}</div> : <div className="placeholder-copy">Vehicle categories will appear as frames are processed.</div>}</div>
          </section>
          <section className="panel risk-panel"><div className="panel-heading"><div><div className="eyebrow">PROXIMITY ASSESSMENT</div><h2>Traffic risk levels</h2></div><AlertTriangle size={19} className="heading-icon" /></div><div className="risk-summary"><RiskRow level="High risk" count={data.frames_processed ? high : "—"} percent={riskTotal ? high / riskTotal * 100 : 0} color="red" /><RiskRow level="Medium risk" count={data.frames_processed ? medium : "—"} percent={riskTotal ? medium / riskTotal * 100 : 0} color="yellow" /><RiskRow level="Low risk" count={data.frames_processed ? low : "—"} percent={riskTotal ? low / riskTotal * 100 : 0} color="green" /></div><p className="risk-footnote">{liveResult?.risk_note || "Risk indicators update from detected vehicle proximity in each processed frame."}</p></section>
        </div>
        <section className="panel live-monitor-chart"><div className="panel-heading"><div><div className="eyebrow">ACTIVITY OVER TIME</div><h2>Interaction history</h2></div><span className="subtle-tag">{data.frames_processed ? "Updating from processed frames" : "Waiting for frames"}</span></div>{trendData.length ? <ResponsiveContainer width="100%" height={210}><AreaChart data={trendData} margin={{ top: 8, right: 10, left: -18, bottom: 0 }}><defs><linearGradient id="liveInteractionFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#35b9db" stopOpacity={0.28} /><stop offset="100%" stopColor="#35b9db" stopOpacity={0} /></linearGradient></defs><CartesianGrid stroke="#283542" strokeDasharray="3 5" vertical={false} /><XAxis dataKey="time" tick={{ fill: "#82909e", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#82909e", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#17222d", border: "1px solid #344454", borderRadius: 10, color: "#edf4f8" }} /><Area type="monotone" dataKey="interactions" name="Close interactions" stroke="#35b9db" strokeWidth={2.5} fill="url(#liveInteractionFill)" /></AreaChart></ResponsiveContainer> : <div className="chart-empty"><Activity size={22} /><span>Interaction history will appear as frames are processed.</span></div>}</section>
      </div>
    </div>
  );
}

function VideoAnalysis({
  file, previewUrl, result, onChoose, onClear, onAnalyze, isProcessing, error,
}) {
  const inputRef = useRef(null);
  const displayUrl = result?.video_url ? `${API_BASE}${result.video_url}` : previewUrl;
  return (
    <div className="single-page">
      <div className="page-intro">
        <div><div className="eyebrow">VIDEO WORKSPACE</div><h1>Video analysis</h1><p>Upload a traffic recording and run the YOLO26m + ByteTrack analysis pipeline.</p></div>
      </div>
      <section className="panel analysis-upload">
        <div className="analysis-upload-head">
          <div className="upload-large"><Upload size={24} /></div>
          <div><h2>Upload traffic footage</h2><p>Supported formats: MP4, MOV, AVI and MKV.</p></div>
        </div>
        <input ref={inputRef} className="hidden-input" type="file" accept="video/*,.mkv" onChange={onChoose} />
        <div className="video-actions">
          <button className="button button-secondary" onClick={() => inputRef.current?.click()} disabled={isProcessing}><Upload size={16} /> Choose video</button>
          <button className="button button-primary" onClick={onAnalyze} disabled={!file || isProcessing}>
            {isProcessing ? <><span className="button-spinner" /> Processing video</> : <><Zap size={16} /> Run traffic analysis</>}
          </button>
          {file && <button className="button button-secondary" onClick={onClear} disabled={isProcessing}><X size={15} /> Clear</button>}
        </div>
        {file && <div className="selected-file"><FileVideo size={18} /><span>{file.name} · {(file.size / (1024 * 1024)).toFixed(1)} MB</span></div>}
        <ProcessingNotice isProcessing={isProcessing} error={error} />
        {displayUrl && <video key={displayUrl} className="analysis-video" src={displayUrl} controls playsInline />}
        {result && <DownloadActions result={result} />}
        {!result && !isProcessing && <div className="backend-message"><ShieldCheck size={17} /><span><strong>Backend connected.</strong> Select a video and run analysis. The file will be processed by your local Python API.</span></div>}
      </section>
    </div>
  );
}

function RiskAnalytics({ result }) {
  if (!result) {
    return <SimplePage title="Risk analytics" eyebrow="SAFETY INSIGHTS" description="Risk distribution and vehicle interaction patterns will appear after a video has been analysed." icon={Activity} />;
  }
  const risks = result.risk_levels || {};
  const pairs = result.interacting_pairs || [];
  return (
    <div className="single-page">
      <div className="page-intro"><div><div className="eyebrow">SAFETY INSIGHTS</div><h1>Risk analytics</h1><p>Proximity-based risk summary from the latest processed video.</p></div></div>
      <section className="panel risk-panel">
        <div className="panel-heading"><div><div className="eyebrow">RISK DISTRIBUTION</div><h2>Interacting vehicle pairs</h2></div></div>
        <div className="risk-summary">
          <RiskRow level="High risk" count={risks.HIGH || 0} percent={pairs.length ? (risks.HIGH || 0) / pairs.length * 100 : 0} color="red" />
          <RiskRow level="Medium risk" count={risks.MEDIUM || 0} percent={pairs.length ? (risks.MEDIUM || 0) / pairs.length * 100 : 0} color="yellow" />
          <RiskRow level="Low risk" count={risks.LOW || 0} percent={pairs.length ? (risks.LOW || 0) / pairs.length * 100 : 0} color="green" />
        </div>
        <p className="risk-footnote">{result.risk_note}</p>
      </section>
      <section className="panel simple-panel pair-panel">
        <div className="panel-heading"><div><div className="eyebrow">VEHICLE INTERACTIONS</div><h2>Closest tracked pairs</h2></div><span className="subtle-tag">{pairs.length} pairs</span></div>
        {pairs.length ? (
          <div className="table-wrap"><table className="results-table"><thead><tr><th>Vehicle 1</th><th>Vehicle 2</th><th>Minimum distance</th><th>Risk score</th><th>Risk level</th></tr></thead>
            <tbody>{pairs.map((pair) => <tr key={`${pair.vehicle_1}-${pair.vehicle_2}`}><td>#{pair.vehicle_1}</td><td>#{pair.vehicle_2}</td><td>{pair.minimum_estimated_distance_m} m</td><td>{pair.maximum_proximity_score}</td><td><span className={`risk-label ${pair.risk_level.toLowerCase()}`}>{pair.risk_level}</span></td></tr>)}</tbody>
          </table></div>
        ) : <p className="placeholder-copy">No vehicle pairs entered the configured interaction zone.</p>}
      </section>
    </div>
  );
}

function SimplePage({ title, eyebrow, description, icon: Icon }) {
  return (
    <div className="single-page">
      <div className="page-intro"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div></div>
      <section className="panel simple-panel"><div className="empty-state"><div className="empty-icon"><Icon size={25} /></div><h2>{title} workspace</h2><p>Run a video analysis to populate this section with actual results.</p></div></section>
    </div>
  );
}

function Reports({ result }) {
  return (
    <div className="single-page">
      <div className="page-intro"><div><div className="eyebrow">EXPORT CENTRE</div><h1>Reports</h1><p>Download the annotated video and processing log from your latest analysis.</p></div></div>
      <section className="panel simple-panel">
        {result ? (
          <>
            <div className="report-summary">
              <CheckCircle2 size={25} />
              <div><strong>Analysis report available</strong><span>{result.source_video} · {formatNumber(result.frames_processed)} frames processed</span></div>
            </div>
            <DownloadActions result={result} />
          </>
        ) : (
          <div className="empty-state"><div className="empty-icon"><FileText size={25} /></div><h2>No reports yet</h2><p>Analyse a traffic video to generate downloadable outputs.</p></div>
        )}
      </section>
    </div>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleChoose = (event) => {
    const selected = event.target.files?.[0];
    if (!selected) return;

    const allowed = [".mp4", ".mov", ".avi", ".mkv"];
    const extension = `.${selected.name.split(".").pop().toLowerCase()}`;
    if (!allowed.includes(extension)) {
      setError("Unsupported video format. Please select an MP4, MOV, AVI or MKV file.");
      event.target.value = "";
      return;
    }

    setError("");
    setResult(null);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setActivePage("Video analysis");
    event.target.value = "";
  };

  const clearVideo = () => {
    setFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!file || isProcessing) return;
    setIsProcessing(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || `Server returned HTTP ${response.status}`);
      }
      if (!payload.job_id || !payload.video_url) {
        throw new Error("The API response did not include the expected analysis result.");
      }
      setResult(payload);
      setActivePage("Overview");
    } catch (err) {
      setError(
        `${err.message || "Could not connect to the backend."} Check that FastAPI is running at ${API_BASE}.`
      );
    } finally {
      setIsProcessing(false);
    }
  };

  let pageContent;
  if (activePage === "Live Monitor") {
    pageContent = null;
  } else if (activePage === "Overview") {
    pageContent = (
      <Dashboard
        file={file} previewUrl={previewUrl} result={result}
        onChoose={handleChoose} onClear={clearVideo} onAnalyze={handleAnalyze}
        isProcessing={isProcessing} error={error} onNavigate={setActivePage}
      />
    );
  } else if (activePage === "Video analysis") {
    pageContent = (
      <VideoAnalysis
        file={file} previewUrl={previewUrl} result={result}
        onChoose={handleChoose} onClear={clearVideo} onAnalyze={handleAnalyze}
        isProcessing={isProcessing} error={error}
      />
    );
  } else if (activePage === "Risk analytics") {
    pageContent = <RiskAnalytics result={result} />;
  } else if (activePage === "Reports") {
    pageContent = <Reports result={result} />;
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
        <div className="brand">
          <div className="brand-mark"><Activity size={21} /></div>
          <div className="brand-copy"><strong>TRAFFIC<span>MINDS</span></strong><small>INTELLIGENT ROAD MONITORING</small></div>
          <button className="sidebar-toggle" onClick={() => setSidebarOpen(!sidebarOpen)} aria-label="Toggle sidebar"><Menu size={18} /></button>
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav className="nav-list">
          {navigation.map(({ label, icon: Icon }) => (
            <button key={label} className={`nav-item ${activePage === label ? "active" : ""}`} onClick={() => setActivePage(label)}>
              <Icon size={18} /><span>{label}</span>{activePage === label && <i />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-title"><span className="system-pulse" /> SYSTEM STATUS</div>
            <strong>{isProcessing ? "Analysis running" : "Backend connected"}</strong>
            <small>{isProcessing ? "Processing uploaded video" : "FastAPI · YOLO26m pipeline"}</small>
          </div>
          <button className="nav-item muted-nav"><Settings size={17} /><span>Settings</span></button>
          <div className="sidebar-version">TRAFFIC MINDS <span>v1.0 · PROTOTYPE</span></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>{activePage}</strong></div>
          <div className="topbar-right">
            <div className="backend-status"><span /> {isProcessing ? "ANALYSIS RUNNING" : "API CONNECTED"}</div>
            <button className="icon-button" aria-label="Notifications"><Bell size={18} /></button>
            <div className="avatar">TM</div>
          </div>
        </header>
        <div className="content-area">
          <div style={{ display: activePage === "Live Monitor" ? "block" : "none" }}>
            <LiveMonitor
              onNavigate={setActivePage}
              onLiveComplete={setResult}
              isVisible={activePage === "Live Monitor"}
            />
          </div>
          {pageContent}
        </div>
        <footer className="app-footer"><span>© 2026 Traffic Minds</span><span>AI-based traffic risk detection & analysis</span><span>Local processing prototype</span></footer>
      </main>
    </div>
  );
}
