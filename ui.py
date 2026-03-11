from __future__ import annotations

import streamlit as st


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
          :root {
            --bg0: #070A12;
            --bg1: rgba(255,255,255,.06);
            --bg2: rgba(255,255,255,.10);
            --stroke: rgba(255,255,255,.14);
            --text: rgba(255,255,255,.92);
            --muted: rgba(255,255,255,.70);
            --brand: #7C5CFF;
            --brand2: #14F1D9;
            --danger: #FF4D6D;
            --shadow: 0 18px 60px rgba(0,0,0,.55);
          }

          .stApp {
            background:
              radial-gradient(1200px 600px at 10% 0%, rgba(124,92,255,.25), transparent 60%),
              radial-gradient(900px 500px at 90% 10%, rgba(20,241,217,.18), transparent 55%),
              radial-gradient(800px 500px at 40% 100%, rgba(255,77,109,.12), transparent 55%),
              linear-gradient(180deg, var(--bg0), #050711 60%, #05050B);
            color: var(--text);
          }

          .block-container { padding-top: 2.1rem; padding-bottom: 3.2rem; }
          h1, h2, h3, h4 { letter-spacing: -0.02em; }
          .muted { color: var(--muted); }
          .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; }

          /* Tabs (bigger + more "product" feel) */
          [data-testid="stTabs"] {
            margin-top: 0.6rem;
          }
          [data-testid="stTabs"] button {
            padding: 0.55rem 1.0rem !important;
            font-size: 1.05rem !important;
            font-weight: 750 !important;
            color: rgba(255,255,255,.70) !important;
            border-radius: 999px !important;
            transition: transform .16s ease, background-color .18s ease, color .18s ease, box-shadow .18s ease;
          }
          [data-testid="stTabs"] button:hover {
            transform: translateY(-1px);
            color: rgba(255,255,255,.88) !important;
          }
          [data-testid="stTabs"] button[aria-selected="true"]{
            background: linear-gradient(90deg, rgba(124,92,255,.35), rgba(20,241,217,.22)) !important;
            color: rgba(255,255,255,.94) !important;
            box-shadow: 0 12px 26px rgba(124,92,255,.12);
          }

          /* Smooth slide-in animation when switching tabs */
          @keyframes nvSlideIn {
            from { opacity: 0; transform: translateX(12px); filter: blur(2px); }
            to   { opacity: 1; transform: translateX(0px);  filter: blur(0px); }
          }
          /* Apply to each tab panel's immediate content wrapper */
          [data-testid="stTabs"] [role="tabpanel"] > div {
            animation: nvSlideIn .28s cubic-bezier(.2,.8,.2,1);
          }

          .glass {
            background: linear-gradient(180deg, var(--bg2), var(--bg1));
            border: 1px solid var(--stroke);
            box-shadow: var(--shadow);
            border-radius: 18px;
            padding: 18px 18px 16px 18px;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            position: relative;
            overflow: hidden;
          }
          .glass::before {
            content: "";
            position: absolute;
            inset: -2px;
            background: radial-gradient(700px 240px at 20% 0%, rgba(124,92,255,.18), transparent 55%),
                        radial-gradient(700px 240px at 80% 0%, rgba(20,241,217,.14), transparent 55%);
            opacity: .85;
            pointer-events: none;
          }
          .glass > * { position: relative; z-index: 2; }

          .stButton button {
            background: linear-gradient(90deg, rgba(124,92,255,.95), rgba(20,241,217,.85));
            border: 0;
            color: #050711;
            font-weight: 700;
            border-radius: 14px;
            padding: 0.7rem 1rem;
            box-shadow: 0 10px 26px rgba(124,92,255,.22);
            transition: transform .12s ease, box-shadow .18s ease;
          }
          .stButton button:hover { transform: translateY(-1px); box-shadow: 0 16px 36px rgba(124,92,255,.26); }
          .stButton button:active { transform: translateY(0px) scale(.99); }

          section[data-testid="stFileUploader"] > div {
            background: rgba(255,255,255,.05);
            border: 1px dashed rgba(255,255,255,.22);
            border-radius: 16px;
            padding: 10px 12px;
          }

          [data-testid="stMetricValue"] { color: var(--text); }
          [data-testid="stMetricDelta"] { color: var(--muted); }
          .plot-container.plotly { border-radius: 16px; overflow: hidden; }

          .footer {
            color: rgba(255,255,255,.55);
            text-align: center;
            margin-top: 18px;
            font-size: 0.9rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_particles_background(enabled: bool) -> None:
    if not enabled:
        return
    st.components.v1.html(
        """
        <div id="nv-bg" style="position:fixed; inset:0; z-index:0; pointer-events:none;">
          <canvas id="nv-canvas" style="width:100%; height:100%;"></canvas>
        </div>
        <script>
          const canvas = document.getElementById("nv-canvas");
          const ctx = canvas.getContext("2d");
          let w, h, dpr;
          function resize(){
            dpr = Math.min(window.devicePixelRatio || 1, 2);
            w = canvas.clientWidth; h = canvas.clientHeight;
            canvas.width = Math.floor(w * dpr);
            canvas.height = Math.floor(h * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          }
          resize();
          window.addEventListener("resize", resize);

          const N = Math.floor((Math.min(window.innerWidth, 1600) * Math.min(window.innerHeight, 900)) / 26000);
          const pts = [];
          for (let i=0;i<N;i++){
            pts.push({
              x: Math.random()*w,
              y: Math.random()*h,
              vx: (Math.random()-.5)*0.25,
              vy: (Math.random()-.5)*0.25,
              r: 1.0 + Math.random()*1.6,
              a: 0.25 + Math.random()*0.35
            });
          }

          function step(){
            ctx.clearRect(0,0,w,h);

            const g1 = ctx.createRadialGradient(w*0.18, h*0.10, 0, w*0.18, h*0.10, Math.max(w,h)*0.6);
            g1.addColorStop(0, "rgba(124,92,255,0.12)");
            g1.addColorStop(1, "rgba(124,92,255,0)");
            ctx.fillStyle = g1; ctx.fillRect(0,0,w,h);

            const g2 = ctx.createRadialGradient(w*0.82, h*0.12, 0, w*0.82, h*0.12, Math.max(w,h)*0.55);
            g2.addColorStop(0, "rgba(20,241,217,0.10)");
            g2.addColorStop(1, "rgba(20,241,217,0)");
            ctx.fillStyle = g2; ctx.fillRect(0,0,w,h);

            for (const p of pts){
              p.x += p.vx; p.y += p.vy;
              if (p.x < -20) p.x = w+20;
              if (p.x > w+20) p.x = -20;
              if (p.y < -20) p.y = h+20;
              if (p.y > h+20) p.y = -20;
              ctx.beginPath();
              ctx.fillStyle = `rgba(255,255,255,${p.a})`;
              ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
              ctx.fill();
            }

            for (let i=0;i<pts.length;i++){
              for (let j=i+1;j<pts.length;j++){
                const a = pts[i], b = pts[j];
                const dx = a.x-b.x, dy=a.y-b.y;
                const dist2 = dx*dx + dy*dy;
                if (dist2 < 140*140){
                  const alpha = 0.12 * (1 - dist2/(140*140));
                  ctx.strokeStyle = `rgba(124,92,255,${alpha})`;
                  ctx.lineWidth = 1;
                  ctx.beginPath();
                  ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y);
                  ctx.stroke();
                }
              }
            }

            requestAnimationFrame(step);
          }
          requestAnimationFrame(step);
        </script>
        """,
        height=0,
    )

