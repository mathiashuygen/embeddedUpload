'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import io, { Socket } from 'socket.io-client';
import {
  LineChart, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, PieChart, Pie, Cell,
} from 'recharts';

interface DetectionBox {
  label: string;
  x: number;
  y: number;
  width: number;
  height: number;
  value: number;
}

interface Detection {
  id: number;
  timestamp: number;
  probability: number;
  result: string;
  boxes?: DetectionBox[];
  image?: string;
}

interface StatsData {
  stats: {
    total_detections: number;
    not_allowed_count: number;
    avg_probability: number;
    min_probability: number;
    max_probability: number;
  };
  hourly: Array<{ hour: string; count: number; violations: number }>;
}

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8080';
const ESP32_TIMEOUT_MS = 15000;

// The current ESP32 inference frame is 96x96.
// Bounding boxes from the detector are expressed in these source-image pixels.
const CAMERA_WIDTH = 320;
const CAMERA_HEIGHT = 320;

function fmt(ts: number) {
  return new Date(ts).toLocaleTimeString([], {
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

// Returns confidence toward the actual result
function displayConf(probability: number, result: string): string {
  const conf = result === 'NOT_ALLOWED' ? probability : 1 - probability;
  return (conf * 100).toFixed(1) + '%';
}

export default function Home() {
  const [dark, setDark] = useState(true);
  const [latestImage, setLatestImage] = useState<string | null>(null);
  const [latestDetection, setLatestDetection] = useState<Detection | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [stats, setStats] = useState<StatsData | null>(null);
  const [serverConnected, setServerConnected] = useState(false);
  const [esp32Online, setEsp32Online] = useState(false);
  const [sleepMode, setSleepMode] = useState(true);

  const [recording, setRecording] = useState(false);
  const [sendingAudio, setSendingAudio] = useState(false);
  const [audioStatus, setAudioStatus] = useState('');
  const [recordingMs, setRecordingMs] = useState(0);
  const [micLevel, setMicLevel] = useState(0);

  const socketRef = useRef<Socket | null>(null);
  const esp32TimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const latestImageRef = useRef<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioStreamRef = useRef<MediaStream | null>(null);
  const recordTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const recordTickerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const recordStartedAtRef = useRef<number>(0);

  const audioContextRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const audioAnalyserRef = useRef<AnalyserNode | null>(null);
  const audioLevelRafRef = useRef<number | null>(null);
  const smoothedMicLevelRef = useRef(0);

  const resetEsp32Timer = useCallback(() => {
    setEsp32Online(true);
    if (esp32TimerRef.current) clearTimeout(esp32TimerRef.current);
    esp32TimerRef.current = setTimeout(() => setEsp32Online(false), ESP32_TIMEOUT_MS);
  }, []);

  const fetchImage = useCallback(async (id: number) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/image/${id}?t=${Date.now()}`, { cache: 'no-store' });
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      if (latestImageRef.current) URL.revokeObjectURL(latestImageRef.current);
      latestImageRef.current = url;
      setLatestImage(url);
    } catch (e) { console.error('Image fetch error:', e); }
  }, []);

  const fetchDetections = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/detections?limit=20`, { cache: 'no-store' });
      const data: Detection[] = await res.json();
      setDetections(data);
      if (data.length > 0 && !latestImageRef.current) {
        setLatestDetection(data[0]);
        await fetchImage(data[0].id);
      }
    } catch (e) { console.error('Detections fetch error:', e); }
  }, [fetchImage]);

  const fetchStats = useCallback(async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/statistics?hours=24`, { cache: 'no-store' });
      const data: StatsData = await res.json();
      setStats(data);
    } catch (e) { console.error('Stats fetch error:', e); }
  }, []);

  const toggleSleep = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/sleep-mode`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: !sleepMode }),
      });
      const data = await res.json();
      setSleepMode(data.enabled);
    } catch (e) { console.error('Sleep toggle error:', e); }
  };

  const stopLevelMeter = () => {
    if (audioLevelRafRef.current !== null) {
      cancelAnimationFrame(audioLevelRafRef.current);
      audioLevelRafRef.current = null;
    }

    try {
      audioSourceRef.current?.disconnect();
    } catch {}

    try {
      audioAnalyserRef.current?.disconnect();
    } catch {}

    audioSourceRef.current = null;
    audioAnalyserRef.current = null;

    const context = audioContextRef.current;
    audioContextRef.current = null;

    if (context && context.state !== 'closed') {
      void context.close().catch(() => {});
    }

    smoothedMicLevelRef.current = 0;
    setMicLevel(0);
  };

  const startLevelMeter = (stream: MediaStream) => {
    stopLevelMeter();

    const context = new AudioContext();
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();

    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.65;

    source.connect(analyser);

    audioContextRef.current = context;
    audioSourceRef.current = source;
    audioAnalyserRef.current = analyser;

    if (context.state === 'suspended') {
      void context.resume().catch(() => {});
    }

    const samples = new Uint8Array(analyser.fftSize);

    const updateLevel = () => {
      analyser.getByteTimeDomainData(samples);

      let sumSquares = 0;

      for (let i = 0; i < samples.length; i++) {
        const sample = (samples[i] - 128) / 128;
        sumSquares += sample * sample;
      }

      const rms = Math.sqrt(sumSquares / samples.length);

      // Small noise gate, then amplify normal speech into a useful 0..1 range.
      const gated = Math.max(0, rms - 0.012);
      const target = Math.min(1, gated * 9.0);

      // Smooth the visual response so it follows speech without looking jittery.
      const previous = smoothedMicLevelRef.current;
      const smoothed =
        target > previous
          ? previous * 0.55 + target * 0.45
          : previous * 0.82 + target * 0.18;

      smoothedMicLevelRef.current = smoothed;
      setMicLevel(smoothed);

      audioLevelRafRef.current = requestAnimationFrame(updateLevel);
    };

    updateLevel();
  };

  const stopRecorderTimers = () => {
    if (recordTimeoutRef.current) {
      clearTimeout(recordTimeoutRef.current);
      recordTimeoutRef.current = null;
    }

    if (recordTickerRef.current) {
      clearInterval(recordTickerRef.current);
      recordTickerRef.current = null;
    }
  };

  const stopAudioRecording = () => {
    const recorder = mediaRecorderRef.current;

    if (recorder?.state === 'recording') {
      recorder.stop();
    }
  };

  const startAudioRecording = async () => {
    if (recording || sendingAudio) return;

    try {
      setAudioStatus('');

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone access requires a secure HTTPS page');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      audioStreamRef.current = stream;
      audioChunksRef.current = [];
      startLevelMeter(stream);

      const preferredTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/mp4',
      ];

      const mimeType = preferredTypes.find(type =>
        typeof MediaRecorder !== 'undefined' &&
        MediaRecorder.isTypeSupported(type)
      );

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = event => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onerror = event => {
        console.error('MediaRecorder error:', event);
        setAudioStatus('Recording failed');
      };

      recorder.onstop = async () => {
        stopRecorderTimers();
        stopLevelMeter();
        setRecording(false);

        audioStreamRef.current?.getTracks().forEach(track => track.stop());
        audioStreamRef.current = null;

        const blob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || 'application/octet-stream',
        });

        audioChunksRef.current = [];
        mediaRecorderRef.current = null;

        if (blob.size === 0) {
          setAudioStatus('No audio recorded');
          return;
        }

        try {
          setSendingAudio(true);
          setAudioStatus('Sending…');

          const extension = recorder.mimeType.includes('mp4') ? 'm4a' : 'webm';
          const form = new FormData();

          form.append('audio', blob, `dogcam-message.${extension}`);

          const response = await fetch(`${BACKEND_URL}/api/audio-message`, {
            method: 'POST',
            body: form,
          });

          const data = await response.json();

          if (!response.ok) {
            throw new Error(data.error || 'Audio upload failed');
          }

          setAudioStatus('Sent to DogCam');

          window.setTimeout(() => {
            setAudioStatus(current =>
              current === 'Sent to DogCam' ? '' : current
            );
          }, 2500);
        } catch (error) {
          console.error('Audio upload error:', error);
          setAudioStatus('Send failed');
        } finally {
          setSendingAudio(false);
          setRecordingMs(0);
        }
      };

      recordStartedAtRef.current = performance.now();
      setRecordingMs(0);
      setRecording(true);
      setAudioStatus('Recording…');

      recorder.start(100);

      recordTickerRef.current = setInterval(() => {
        setRecordingMs(
          Math.min(3000, performance.now() - recordStartedAtRef.current)
        );
      }, 50);

      recordTimeoutRef.current = setTimeout(() => {
        if (mediaRecorderRef.current?.state === 'recording') {
          mediaRecorderRef.current.stop();
        }
      }, 3000);
    } catch (error) {
      stopLevelMeter();
      audioStreamRef.current?.getTracks().forEach(track => track.stop());
      audioStreamRef.current = null;

      console.error('Microphone error:', error);
      setAudioStatus(
        window.isSecureContext
          ? 'Microphone unavailable'
          : 'Microphone needs HTTPS'
      );
    }
  };

  const toggleAudioRecording = () => {
    if (recording) {
      stopAudioRecording();
    } else {
      void startAudioRecording();
    }
  };


  useEffect(() => {
    fetch(`${BACKEND_URL}/api/sleep-mode`)
      .then(r => r.json()).then(d => setSleepMode(d.enabled)).catch(() => {});
  }, []);

useEffect(() => {
  socketRef.current = io(BACKEND_URL);
  socketRef.current.on('connect', () => setServerConnected(true));
  socketRef.current.on('disconnect', () => setServerConnected(false));

  // Each detection contains the matching captured image on the backend.
  socketRef.current.on('new-detection', (data: Detection) => {
    resetEsp32Timer();

    if (data.image) {
      const src = data.image;
      const nextImage = new Image();

      // Decode the next JPEG before swapping it into the visible feed.
      // This prevents the brief black flash between frames.
      nextImage.src = src;

      void nextImage
        .decode()
        .catch(() => {
          // Some browsers may reject decode() even though the image can
          // still be displayed. In that case, continue with the swap.
        })
        .finally(() => {
          if (
            latestImageRef.current &&
            latestImageRef.current.startsWith('blob:')
          ) {
            URL.revokeObjectURL(latestImageRef.current);
          }

          latestImageRef.current = null;

          // Swap the image and its matching inference metadata together so
          // bounding boxes can never briefly belong to the previous frame.
          setLatestImage(src);
          setLatestDetection(data);
        });
    } else {
      // Compatibility fallback for an older backend.
      setLatestDetection(data);
      void fetchImage(data.id);
    }

    fetchDetections();
    fetchStats();
  });

  fetchDetections();
  fetchStats();

  return () => {
    socketRef.current?.disconnect();
    if (esp32TimerRef.current) clearTimeout(esp32TimerRef.current);
    if (latestImageRef.current) URL.revokeObjectURL(latestImageRef.current);

    stopRecorderTimers();

    if (mediaRecorderRef.current?.state === 'recording') {
      mediaRecorderRef.current.stop();
    }

    audioStreamRef.current?.getTracks().forEach(track => track.stop());
  };
}, [fetchDetections, fetchImage, fetchStats, resetEsp32Timer]);

  useEffect(() => {
    return () => {
      stopRecorderTimers();
      stopLevelMeter();

      audioStreamRef.current?.getTracks().forEach(track => track.stop());
      audioStreamRef.current = null;
    };
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  }, [dark]);

  const total = stats?.stats?.total_detections ?? 0;
  const violations = stats?.stats?.not_allowed_count ?? 0;
  const allowed = total - violations;
  const violationRate = total > 0 ? ((violations / total) * 100).toFixed(1) : '0.0';
  const avgConf = stats?.stats?.avg_probability ? (stats.stats.avg_probability * 100).toFixed(1) : '0.0';
  const isViolation = latestDetection?.result === 'NOT_ALLOWED';
  const isSpeaking = recording && micLevel > 0.045;

  const voiceBarScales = [
    Math.min(1.65, 0.45 + micLevel * 0.85),
    Math.min(1.9, 0.70 + micLevel * 1.15),
    Math.min(2.15, 0.90 + micLevel * 1.35),
    Math.min(1.9, 0.70 + micLevel * 1.15),
    Math.min(1.65, 0.45 + micLevel * 0.85),
  ];

  const pieData = [
    { name: 'Allowed', value: allowed },
    { name: 'Not Allowed', value: violations },
  ];
  const tooltipStyle = {
    backgroundColor: dark ? '#1a1a1a' : '#ffffff',
    border: `1px solid ${dark ? '#2e2e2e' : '#e5e7eb'}`,
    borderRadius: '8px',
    color: dark ? '#e8e8e8' : '#111',
    fontSize: '11px',
    fontFamily: 'DM Mono, monospace',
  };

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&family=DM+Mono:wght@400;500&display=swap');

        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        [data-theme='dark'] {
          --bg:      #0c0c0c;
          --bg2:     #141414;
          --bg3:     #1c1c1c;
          --border:  #202020;
          --border2: #2c2c2c;
          --text:    #f0f0f0;
          --text2:   #888;
          --text3:   #444;
          --accent:  #f59e0b;
          --acc-bg:  rgba(245,158,11,0.08);
          --red:     #ef4444;
          --red-bg:  rgba(239,68,68,0.08);
          --green:   #22c55e;
          --grn-bg:  rgba(34,197,94,0.08);
          --blue:    #60a5fa;
        }

        [data-theme='light'] {
          --bg:      #f5f4f0;
          --bg2:     #ffffff;
          --bg3:     #f0ede6;
          --border:  #e6e2d9;
          --border2: #d5d0c5;
          --text:    #111;
          --text2:   #666;
          --text3:   #aaa;
          --accent:  #d97706;
          --acc-bg:  rgba(217,119,6,0.06);
          --red:     #dc2626;
          --red-bg:  rgba(220,38,38,0.05);
          --green:   #16a34a;
          --grn-bg:  rgba(22,163,74,0.06);
          --blue:    #2563eb;
        }

        html, body {
          font-family: 'DM Sans', sans-serif;
          background: var(--bg);
          color: var(--text);
          min-height: 100vh;
          -webkit-font-smoothing: antialiased;
          overflow-x: hidden;
          width: 100%;
        }

        .shell {
          width: 100%;
          max-width: 1280px;
          margin: 0 auto;
          padding: 0 16px 56px;
        }

        /* ── Header ── */
        .hdr {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 16px 0;
          border-bottom: 1px solid var(--border);
          margin-bottom: 20px;
          gap: 12px;
        }
        .hdr-l { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
        .hdr-icon {
          width: 40px; height: 40px; flex-shrink: 0;
          border-radius: 11px;
          background: var(--acc-bg);
          border: 1px solid var(--border2);
          display: flex; align-items: center; justify-content: center;
          font-size: 20px;
        }
        .hdr-name { font-size: 16px; font-weight: 600; letter-spacing: -.3px; }
        .hdr-sub  { font-size: 11px; color: var(--text2); margin-top: 1px; }
        .hdr-r {
          display: flex; align-items: center;
          gap: 8px; flex-wrap: wrap;
          justify-content: flex-end;
        }

        /* ── Status indicators ── */
        .status-item {
          display: flex; align-items: center; gap: 6px;
          font-size: 12px; font-weight: 500;
          color: var(--text2); white-space: nowrap;
        }
        .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
        .dot-on   { background: var(--green); box-shadow: 0 0 5px var(--green); }
        .dot-off  { background: var(--text3); }
        .dot-warn { background: var(--red);   box-shadow: 0 0 5px var(--red); }

        /* ── Icon button ── */
        .icon-btn {
          width: 40px; height: 40px;
          border-radius: 10px;
          border: 1px solid var(--border2);
          background: var(--bg2);
          color: var(--text2);
          cursor: pointer;
          display: flex; align-items: center; justify-content: center;
          font-size: 18px;
          -webkit-tap-highlight-color: transparent;
          transition: background .15s;
          flex-shrink: 0;
        }
        .icon-btn:active { background: var(--bg3); }

        /* ── Sleep toggle ── */
        .sleep-toggle {
          display: flex; align-items: center; gap: 10px;
          padding: 8px 14px;
          border-radius: 10px;
          border: 1px solid var(--border2);
          background: var(--bg2);
          cursor: pointer;
          -webkit-tap-highlight-color: transparent;
          transition: background .15s;
          flex-shrink: 0;
        }
        .sleep-toggle:active { background: var(--bg3); }
        .sleep-label { font-size: 13px; font-weight: 500; color: var(--text2); white-space: nowrap; }
        .switch { position: relative; width: 42px; height: 24px; flex-shrink: 0; }
        .switch input { opacity: 0; width: 0; height: 0; }
        .slider {
          position: absolute; inset: 0;
          border-radius: 24px; background: var(--border2);
          transition: background .2s; cursor: pointer;
        }
        .slider::before {
          content: '';
          position: absolute;
          width: 18px; height: 18px;
          border-radius: 50%; background: white;
          left: 3px; top: 3px;
          transition: transform .2s;
          box-shadow: 0 1px 3px rgba(0,0,0,.3);
        }
        input:checked + .slider { background: var(--green); }
        input:checked + .slider::before { transform: translateX(18px); }

        /* ── Alert ── */
        .alert {
          display: flex; align-items: flex-start; gap: 12px;
          padding: 14px 16px;
          border-radius: 10px;
          border: 1px solid var(--red);
          background: var(--red-bg);
          margin-bottom: 20px;
          animation: fadein .3s ease;
        }
        @keyframes fadein {
          from { opacity: 0; transform: translateY(-4px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        .alert-title { font-size: 13px; font-weight: 600; color: var(--red); }
        .alert-sub   { font-size: 12px; color: var(--text2); margin-top: 2px; }

        /* ── Card ── */
        .card {
          background: var(--bg2);
          border: 1px solid var(--border);
          border-radius: 12px;
          overflow: hidden;
        }
        .card-hdr {
          padding: 12px 16px;
          border-bottom: 1px solid var(--border);
          background: var(--bg3);
          display: flex; align-items: center; justify-content: space-between;
        }
        .card-title {
          font-size: 11px; font-weight: 600;
          letter-spacing: .07em; text-transform: uppercase;
          color: var(--text2);
        }
        .card-meta { font-family: 'DM Mono', monospace; font-size: 10px; color: var(--text3); }

        /* ── Feed ── */
        .feed {
          aspect-ratio: 1 / 1;
          width: 100%;
          background: #000;
          display: flex;
          align-items: center;
          justify-content: center;
          position: relative;
          overflow: hidden;
        }

        .feed-image-wrap {
          position: relative;
          width: 100%;
          height: 100%;
        }

        .feed-image-wrap img {
          width: 100%;
          height: 100%;
          object-fit: contain;
          display: block;
        }

        .detection-box {
          position: absolute;
          border: 3px solid var(--red);
          box-shadow:
            0 0 0 1px rgba(0,0,0,.65),
            0 0 10px rgba(239,68,68,.45);
          pointer-events: none;
          z-index: 2;
        }

        .detection-label {
          position: absolute;
          left: -2px;
          top: -23px;
          background: var(--red);
          color: white;
          padding: 2px 6px;
          border-radius: 4px;
          font-family: 'DM Mono', monospace;
          font-size: 10px;
          line-height: 1.4;
          white-space: nowrap;
        }
        .feed-empty {
          display: flex; flex-direction: column; align-items: center; gap: 10px;
          color: var(--text3);
        }
        .feed-empty-ico { font-size: 28px; opacity: .3; }
        .feed-empty-txt { font-size: 12px; }
        .feed-overlay {
          position: absolute; bottom: 10px; right: 10px;
          font-family: 'DM Mono', monospace; font-size: 11px;
          background: rgba(0,0,0,.55); color: #eee;
          padding: 3px 8px; border-radius: 5px;
          backdrop-filter: blur(4px);
        }

        /* ── Stats grid — 2 cols on mobile, column on desktop ── */
        .stats-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 10px;
          margin-top: 10px;
        }
        .stat {
          background: var(--bg2);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 14px 16px;
        }
        .stat-lbl {
          font-size: 10px; font-weight: 600;
          text-transform: uppercase; letter-spacing: .07em;
          color: var(--text2); margin-bottom: 6px;
        }
        .stat-val {
          font-family: 'DM Mono', monospace;
          font-size: 26px; font-weight: 500;
          line-height: 1; letter-spacing: -1px;
        }
        .c-text { color: var(--text); }
        .c-red  { color: var(--red); }
        .c-acc  { color: var(--accent); }
        .c-blue { color: var(--blue); }

        /* ── Section spacing ── */
        .section { margin-top: 10px; }

        /* ── Chart ── */
        .chart-wrap { height: 180px; }

        /* ── Pie legend ── */
        .pie-leg { display: flex; justify-content: center; gap: 20px; margin-top: 10px; }
        .pie-leg-item { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text2); }
        .pie-leg-dot { width: 8px; height: 8px; border-radius: 50%; }

        /* ── Table ── */
        .tbl-wrap { overflow-x: hidden; width: 100%; }
        table { width: 100%; border-collapse: collapse; table-layout: fixed; }
        thead th {
          padding: 10px 14px; text-align: left;
          font-size: 10px; font-weight: 600;
          text-transform: uppercase; letter-spacing: .08em;
          color: var(--text3);
          border-bottom: 1px solid var(--border);
          background: var(--bg3);
        }
        tbody tr { border-bottom: 1px solid var(--border); }
        tbody tr:last-child { border-bottom: none; }
        tbody td { padding: 10px 14px; font-size: 12px; color: var(--text2); }
        .mono { font-family: 'DM Mono', monospace; font-size: 11px; }
        .badge {
          display: inline-flex; align-items: center; gap: 5px;
          padding: 3px 8px; border-radius: 20px;
          font-size: 11px; font-weight: 500;
        }
        .badge-red { background: var(--red-bg); color: var(--red); border: 1px solid rgba(239,68,68,.18); }
        .badge-grn { background: var(--grn-bg); color: var(--green); border: 1px solid rgba(34,197,94,.18); }
        .bdot { width: 5px; height: 5px; border-radius: 50%; background: currentColor; }
        .tbl-empty td { text-align: center; padding: 40px; color: var(--text3); font-size: 12px; }

        /* ── Voice recorder ── */
        .desktop-recorder {
          display: none;
        }

        .record-btn {
          border: 1px solid var(--border2);
          background: var(--bg2);
          color: var(--text);
          height: 40px;
          padding: 0 14px;
          border-radius: 10px;
          cursor: pointer;
          font-family: inherit;
          font-size: 12px;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 8px;
          white-space: nowrap;
          transition: transform .12s ease, background .12s ease, border-color .12s ease;
          -webkit-tap-highlight-color: transparent;
        }

        .record-btn:hover {
          background: var(--bg3);
        }

        .record-btn:active {
          transform: scale(.97);
        }

        .record-btn.recording {
          border-color: var(--red);
          color: var(--red);
          background: var(--red-bg);
        }

        .record-btn:disabled {
          cursor: default;
          opacity: .55;
        }

        .record-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: currentColor;
          flex-shrink: 0;
        }

        .record-btn.recording .record-dot {
          animation: record-pulse 1s infinite;
        }

        @keyframes record-pulse {
          0%, 100% { opacity: 1; transform: scale(1); }
          50% { opacity: .35; transform: scale(.75); }
        }

        .record-status {
          min-width: 84px;
          font-family: 'DM Mono', monospace;
          font-size: 10px;
          color: var(--text3);
        }

        .mobile-record-wrap {
          position: fixed;
          right: 20px;
          bottom: calc(max(20px, env(safe-area-inset-bottom)) + 2px);
          z-index: 60;
          display: flex;
          flex-direction: column;
          align-items: flex-end;
          gap: 12px;
        }

        .mobile-record-status {
          max-width: 210px;
          padding: 7px 10px;
          border-radius: 9px;
          border: 1px solid var(--border2);
          background: rgba(20,20,20,.92);
          color: var(--text2);
          box-shadow: 0 10px 30px rgba(0,0,0,.32);
          backdrop-filter: blur(12px);
          -webkit-backdrop-filter: blur(12px);
          font-family: 'DM Mono', monospace;
          font-size: 10px;
        }

        .voice-fab {
          --voice-level: 0;
          position: relative;
          width: 76px;
          height: 76px;
          border: none;
          border-radius: 50%;
          padding: 0;
          background: transparent;
          cursor: pointer;
          isolation: isolate;
          -webkit-tap-highlight-color: transparent;
        }

        .voice-fab:disabled {
          cursor: default;
          opacity: .72;
        }

        .voice-fab-ring {
          position: absolute;
          left: 50%;
          top: 50%;
          border-radius: 50%;
          pointer-events: none;
          transform: translate(-50%, -50%) scale(.86);
          opacity: 0;
          transition:
            transform 90ms linear,
            opacity 120ms ease;
          z-index: 0;
        }

        .voice-fab.recording .voice-fab-ring {
          opacity: .12;
        }

        .voice-ring-1 {
          width: 92px;
          height: 92px;
          background: rgba(99,102,241,.28);
        }

        .voice-ring-2 {
          width: 110px;
          height: 110px;
          background: rgba(139,92,246,.18);
        }

        .voice-ring-3 {
          width: 128px;
          height: 128px;
          background: rgba(56,189,248,.10);
        }

        .voice-fab-core {
          position: absolute;
          inset: 2px;
          z-index: 2;
          border-radius: 50%;
          display: flex;
          align-items: center;
          justify-content: center;
          overflow: hidden;
          color: #e5e7eb;
          background:
            radial-gradient(circle at 30% 23%, rgba(255,255,255,.08), transparent 32%),
            linear-gradient(180deg, #20242d 0%, #11151c 100%);
          border: 1px solid rgba(255,255,255,.09);
          box-shadow:
            0 14px 35px rgba(0,0,0,.45),
            inset 0 1px 0 rgba(255,255,255,.05);
          transition:
            transform 90ms linear,
            background 180ms ease,
            box-shadow 180ms ease,
            border-color 180ms ease;
        }

        .voice-fab:active .voice-fab-core {
          transform: scale(.94);
        }

        .voice-fab.recording .voice-fab-core {
          background:
            radial-gradient(circle at 30% 22%, rgba(255,255,255,.20), transparent 32%),
            linear-gradient(140deg, #4f46e5 0%, #6d5ce7 48%, #3b82f6 100%);
          border-color: rgba(147,197,253,.22);
          box-shadow:
            0 14px 38px rgba(79,70,229,.32),
            0 0 22px rgba(59,130,246,.10),
            inset 0 1px 0 rgba(255,255,255,.14);
        }

        .voice-fab.speaking .voice-fab-core {
          box-shadow:
            0 16px 42px rgba(79,70,229,.38),
            0 0 34px rgba(56,189,248,.20),
            inset 0 1px 0 rgba(255,255,255,.16);
        }

        .voice-mic-icon {
          width: 29px;
          height: 29px;
          color: #d8dee9;
        }

        .voice-bars {
          height: 34px;
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 5px;
        }

        .voice-bar {
          width: 6px;
          height: 16px;
          border-radius: 999px;
          background: rgba(255,255,255,.96);
          transform-origin: center;
          transition: transform 70ms linear;
          box-shadow: 0 0 8px rgba(255,255,255,.12);
        }

        .voice-sending-spinner {
          width: 25px;
          height: 25px;
          border-radius: 50%;
          border: 2px solid rgba(255,255,255,.25);
          border-top-color: rgba(255,255,255,.95);
          animation: voice-spin .8s linear infinite;
        }

        @keyframes voice-spin {
          to { transform: rotate(360deg); }
        }

        /* ── Desktop ── */
        @media (min-width: 768px) {
          .shell { padding: 0 24px 56px; }
          .hdr { padding: 20px 0; margin-bottom: 24px; }
          .desktop-recorder {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-right: 4px;
          }
          .mobile-record-wrap { display: none; }
          .grid-main {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 260px;
            gap: 14px;
            align-items: start;
            margin-bottom: 14px;
          }

          .feed-card {
            width: min(100%, calc(100vh - 190px));
            justify-self: center;
          }
          .stats-grid {
            display: flex; flex-direction: column;
            gap: 10px; margin-top: 0;
          }
          .stat-val { font-size: 28px; }
          .grid-bot {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 14px;
          }
          .section { margin-top: 14px; }
          .chart-wrap { height: 200px; }
        }
      `}</style>

      <div className="shell">
        {/* Header */}
        <header className="hdr">
          <div className="hdr-l">
            <div className="desktop-recorder">
              <button
                className={`record-btn ${recording ? 'recording' : ''}`}
                onClick={toggleAudioRecording}
                disabled={sendingAudio}
                title="Record a voice message for DogCam (maximum 3 seconds)"
              >
                <span className="record-dot" />
                {recording
                  ? `Stop ${(recordingMs / 1000).toFixed(1)}s`
                  : sendingAudio
                    ? 'Sending…'
                    : 'Record message'}
              </button>

              <span className="record-status">
                {audioStatus}
              </span>
            </div>

            <div className="hdr-icon">🐕</div>
            <div>
              <div className="hdr-name">DogCam</div>
              <div className="hdr-sub">Live monitoring</div>
            </div>
          </div>
          <div className="hdr-r">
            <div className="status-item">
              <div className={`dot ${serverConnected ? 'dot-on' : 'dot-off'}`} />
              Server
            </div>
            <div className="status-item">
              <div className={`dot ${esp32Online ? 'dot-on' : 'dot-warn'}`} />
              Camera
            </div>
            <div className="sleep-toggle" onClick={toggleSleep}>
              <span className="sleep-label">Sleep Regime</span>
              <label className="switch" onClick={e => e.stopPropagation()}>
                <input type="checkbox" checked={sleepMode} onChange={toggleSleep} />
                <span className="slider" />
              </label>
            </div>
            <button className="icon-btn" onClick={() => setDark(d => !d)}>
              {dark ? '☀️' : '🌙'}
            </button>
          </div>
        </header>

        {/* Alert */}
        {isViolation && latestDetection && (
          <div className="alert">
            <span style={{ fontSize: 16 }}>⚠️</span>
            <div>
              <div className="alert-title">Intrusion detected</div>
              <div className="alert-sub">
                {displayConf(latestDetection.probability, latestDetection.result)} confidence · {fmt(latestDetection.timestamp)}
              </div>
            </div>
          </div>
        )}

        {/* Main grid */}
        <div className="grid-main">
          {/* Feed */}
          <div className="card feed-card">
            <div className="card-hdr">
              <span className="card-title">Live feed</span>
              {latestDetection && (
                <span className="card-meta">#{latestDetection.id} · {fmt(latestDetection.timestamp)}</span>
              )}
            </div>
            <div className="feed">
              {latestImage ? (
                <>
                  <div className="feed-image-wrap">
                    <img src={latestImage} alt="Latest frame" />

                    {latestDetection?.boxes?.map((box, index) => (
                      <div
                        key={`${latestDetection.id}-${index}`}
                        className="detection-box"
                        style={{
                          left: `${(box.x / CAMERA_WIDTH) * 100}%`,
                          top: `${(box.y / CAMERA_HEIGHT) * 100}%`,
                          width: `${(box.width / CAMERA_WIDTH) * 100}%`,
                          height: `${(box.height / CAMERA_HEIGHT) * 100}%`,
                        }}
                      >
                        <span className="detection-label">
                          {box.label} {(box.value * 100).toFixed(0)}%
                        </span>
                      </div>
                    ))}
                  </div>

                  {latestDetection && (
                    <div className="feed-overlay">
                      {displayConf(latestDetection.probability, latestDetection.result)} · {latestDetection.result === 'NOT_ALLOWED' ? 'Not allowed' : 'Allowed'}
                    </div>
                  )}
                </>
              ) : (
                <div className="feed-empty">
                  <div className="feed-empty-ico">📷</div>
                  <div className="feed-empty-txt">Waiting for camera…</div>
                </div>
              )}
            </div>
          </div>

          {/* Stats */}
          <div className="stats-grid">
            {[
              { label: 'Total detections', value: total,               cls: 'c-text' },
              { label: 'Violations',       value: violations,          cls: 'c-red'  },
              { label: 'Violation rate',   value: violationRate + '%', cls: 'c-acc'  },
              { label: 'Avg confidence',   value: avgConf + '%',       cls: 'c-blue' },
            ].map(s => (
              <div className="stat" key={s.label}>
                <div className="stat-lbl">{s.label}</div>
                <div className={`stat-val ${s.cls}`}>{s.value}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Charts */}
        <div className="grid-bot section">
          <div className="card">
            <div className="card-hdr"><span className="card-title">Hourly activity</span></div>
            <div style={{ padding: '14px 10px 10px' }}>
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={stats?.hourly ?? []} margin={{ top: 4, right: 4, left: -28, bottom: 0 }}>
                    <XAxis dataKey="hour" stroke="var(--text3)" fontSize={9} tickLine={false} axisLine={false} />
                    <YAxis stroke="var(--text3)" fontSize={9} tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ stroke: 'var(--border2)' }} />
                    <Line type="monotone" dataKey="count"      stroke="var(--blue)" strokeWidth={2} dot={false} name="Total" />
                    <Line type="monotone" dataKey="violations" stroke="var(--red)"  strokeWidth={2} dot={false} name="Violations" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="card section">
            <div className="card-hdr"><span className="card-title">Detection split</span></div>
            <div style={{ padding: '14px 10px 10px' }}>
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={pieData} cx="50%" cy="50%" innerRadius={48} outerRadius={72} paddingAngle={3} dataKey="value" strokeWidth={0}>
                      <Cell fill="#22c55e" />
                      <Cell fill="#ef4444" />
                    </Pie>
                    <Tooltip contentStyle={tooltipStyle} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="pie-leg">
                <div className="pie-leg-item">
                  <div className="pie-leg-dot" style={{ background: '#22c55e' }} />
                  Allowed ({allowed})
                </div>
                <div className="pie-leg-item">
                  <div className="pie-leg-dot" style={{ background: '#ef4444' }} />
                  Not allowed ({violations})
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Table */}
        <div className="card section">
          <div className="card-hdr">
            <span className="card-title">Recent detections</span>
            <span className="card-meta">Last {detections.length} events</span>
          </div>
          <div className="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th style={{ width: '35%' }}>Time</th>
                  <th style={{ width: '40%' }}>Result</th>
                  <th style={{ width: '25%' }}>Conf.</th>
                </tr>
              </thead>
              <tbody>
                {detections.length === 0 ? (
                  <tr className="tbl-empty"><td colSpan={3}>No detections yet…</td></tr>
                ) : detections.map(det => (
                  <tr key={det.id}>
                    <td className="mono">{fmt(det.timestamp)}</td>
                    <td>
                      <span className={`badge ${det.result === 'NOT_ALLOWED' ? 'badge-red' : 'badge-grn'}`}>
                        <span className="bdot" />
                        {det.result === 'NOT_ALLOWED' ? 'Not allowed' : 'Allowed'}
                      </span>
                    </td>
                    <td className="mono">{displayConf(det.probability, det.result)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="mobile-record-wrap">
        {(audioStatus || recording) && (
          <div className="mobile-record-status">
            {recording
              ? `Recording ${(recordingMs / 1000).toFixed(1)} / 3.0 s`
              : audioStatus}
          </div>
        )}

        <button
          className={[
            'voice-fab',
            recording ? 'recording' : '',
            isSpeaking ? 'speaking' : '',
          ].join(' ')}
          onClick={toggleAudioRecording}
          disabled={sendingAudio}
          aria-label={recording ? 'Stop recording' : 'Record voice message'}
          title={recording ? 'Stop recording' : 'Record voice message'}
        >
          <span
            className="voice-fab-ring voice-ring-3"
            style={{
              opacity: recording ? 0.05 + micLevel * 0.18 : 0,
              transform: `translate(-50%, -50%) scale(${0.84 + micLevel * 0.30})`,
            }}
          />
          <span
            className="voice-fab-ring voice-ring-2"
            style={{
              opacity: recording ? 0.08 + micLevel * 0.22 : 0,
              transform: `translate(-50%, -50%) scale(${0.86 + micLevel * 0.22})`,
            }}
          />
          <span
            className="voice-fab-ring voice-ring-1"
            style={{
              opacity: recording ? 0.10 + micLevel * 0.28 : 0,
              transform: `translate(-50%, -50%) scale(${0.90 + micLevel * 0.14})`,
            }}
          />

          <span
            className="voice-fab-core"
            style={{
              transform:
                recording && !sendingAudio
                  ? `scale(${1 + micLevel * 0.055})`
                  : undefined,
            }}
          >
            {sendingAudio ? (
              <span className="voice-sending-spinner" />
            ) : recording ? (
              <span className="voice-bars" aria-hidden="true">
                {voiceBarScales.map((scale, index) => (
                  <span
                    key={index}
                    className="voice-bar"
                    style={{ transform: `scaleY(${scale})` }}
                  />
                ))}
              </span>
            ) : (
              <svg
                className="voice-mic-icon"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 15a3 3 0 0 0 3-3V7a3 3 0 1 0-6 0v5a3 3 0 0 0 3 3Z" />
                <path d="M19 11a7 7 0 0 1-14 0" />
                <path d="M12 18v3" />
                <path d="M8 21h8" />
              </svg>
            )}
          </span>
        </button>
      </div>
    </>
  );
}


