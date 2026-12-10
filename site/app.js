// three.sdr Homepage Controller:
//   - Theme toggle (Obsidian Dark / Editorial Ivory Light)
//   - Live pure-Sidra WasmGC + WebGPU Hero stage (with crisp 2D wireframe fallback)
//   - Code showcase tabs & clipboard copy

// ---------------- Theme Toggle ----------------
const root = document.documentElement;
const themeBtn = document.getElementById("theme-toggle");
const savedTheme = localStorage.getItem("three-sdr-theme");
if (savedTheme === "light" || savedTheme === "dark") {
  root.setAttribute("data-theme", savedTheme);
}
function syncThemeBtn() {
  const cur = root.getAttribute("data-theme") || "dark";
  themeBtn.textContent = cur === "dark" ? "LIGHT" : "DARK";
}
syncThemeBtn();
themeBtn.addEventListener("click", () => {
  const next = (root.getAttribute("data-theme") || "dark") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  localStorage.setItem("three-sdr-theme", next);
  syncThemeBtn();
});

// ---------------- Code Tabs & Copy ----------------
const codeTabs = Array.from(document.querySelectorAll(".code-tab"));
const codePanels = Array.from(document.querySelectorAll(".code-panel"));
codeTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const id = btn.dataset.tab;
    codeTabs.forEach((b) => b.classList.toggle("active", b === btn));
    codePanels.forEach((p) => p.classList.toggle("active", p.id === id));
  });
});

function wireCopy(btnId, getText) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getText());
      const prev = btn.textContent;
      btn.textContent = "COPIED";
      setTimeout(() => { btn.textContent = prev; }, 1200);
    } catch (_) {}
  });
}
wireCopy("copy-code", () => {
  const active = document.querySelector(".code-panel.active");
  return active ? active.textContent.trim() : "";
});
wireCopy("copy-qs", () => {
  return [
    "git clone https://github.com/sidra-lang/three.sdr.git && cd three.sdr",
    "MACOSX_DEPLOYMENT_TARGET=14.0 sidra check",
    "MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify",
    "MACOSX_DEPLOYMENT_TARGET=14.0 sidra test",
    "make serve-site",
  ].join("\n");
});

// ---------------- Hero Live Pure-Sidra WebGPU Stage ----------------
const heroCanvas = document.getElementById("hero-canvas");
const heroDot = document.getElementById("hero-dot");
const heroStatus = document.getElementById("hero-status");
const modeBtns = Array.from(document.querySelectorAll(".stage-btn[data-mode]"));
const waveBtn = document.getElementById("hero-wave");

function startFallback2dWireframe(canvas, reason) {
  heroDot.classList.add("fallback");
  heroStatus.textContent = `2D WIREFRAME FALLBACK (${reason})`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  let yaw = 0.6;
  let pitch = 0.35;
  let waveOn = true;
  let mode = 0;
  let dragging = false;
  let lx = 0, ly = 0;

  modeBtns.forEach((b) => {
    b.onclick = () => {
      mode = Number(b.dataset.mode);
      modeBtns.forEach((x) => x.classList.toggle("active", x === b));
    };
  });
  waveBtn.onclick = () => {
    waveOn = !waveOn;
    waveBtn.classList.toggle("active", waveOn);
    waveBtn.textContent = waveOn ? "COMPUTE: ON" : "COMPUTE: OFF";
  };

  canvas.addEventListener("pointerdown", (e) => { dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.1, Math.min(1.1, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });

  const segU = 72, segV = 12;
  const knotPt = (u, v, tNow) => {
    const tau = Math.PI * 2;
    const a = u * tau, phi = v * tau;
    const r = 0.86 + 0.34 * Math.cos(3 * a);
    const cx = r * Math.cos(2 * a), cy = 0.38 * Math.sin(3 * a), cz = r * Math.sin(2 * a);
    const eps = 0.01;
    const r2 = 0.86 + 0.34 * Math.cos(3 * (a + eps));
    let tx = r2 * Math.cos(2 * (a + eps)) - cx;
    let ty = 0.38 * Math.sin(3 * (a + eps)) - cy;
    let tz = r2 * Math.sin(2 * (a + eps)) - cz;
    const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
    let ux = -cx, uy = 0.35, uz = -cz;
    const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
    let nx = ty * uz - tz * uy, ny = tz * ux - tx * uz, nz = tx * uy - ty * ux;
    const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
    const wave = waveOn ? 0.045 * Math.sin(u * tau * 6 - tNow * 2.2) : 0;
    const rad = 0.24 + wave;
    const tw = phi + 3 * a;
    const c = Math.cos(tw), s = Math.sin(tw);
    return [cx + rad * (c * nx + s * bx), cy + rad * (c * ny + s * by), cz + rad * (c * nz + s * bz)];
  };

  function frame(ms) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const t = ms * 0.001;
    if (!dragging) yaw += 0.0045;

    ctx.fillStyle = "#0e1115";
    ctx.fillRect(0, 0, w, h);

    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(w, h) * 0.56;
    const proj = ([x, y, z]) => {
      const rx = x * cy - z * sy;
      const rz = x * sy + z * cy;
      const ry = y * cp - rz * sp;
      const rz2 = y * sp + rz * cp + 3.4;
      const inv = scale / Math.max(0.4, rz2);
      return [w * 0.5 + rx * inv, h * 0.5 - ry * inv];
    };

    const stroke = mode === 1 ? "#d8d3c8" : mode === 2 ? "#e25b43" : mode === 3 ? "#4ec493" : "#5ec2d6";
    ctx.strokeStyle = stroke;
    ctx.lineWidth = Math.max(1, dpr * 0.85);
    for (let j = 0; j < segV; j++) {
      ctx.beginPath();
      for (let i = 0; i <= segU; i++) {
        const [sx, sy2] = proj(knotPt(i / segU, j / segV, t));
        if (i === 0) ctx.moveTo(sx, sy2); else ctx.lineTo(sx, sy2);
      }
      ctx.stroke();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

async function bootHeroWebGpu() {
  if (!navigator.gpu) {
    startFallback2dWireframe(heroCanvas, "NO WEBGPU");
    return;
  }
  try {
    const { mountThreeWebGpu } = await import("./demos/shader_lab/three.js");
    const wasmModuleUrl = new URL("./demos/shader_lab/shader_lab.mjs", window.location.href).href;
    const app = await mountThreeWebGpu({
      canvas: heroCanvas,
      wasmModuleUrl,
      onUiState: (raw) => {
        try {
          const s = JSON.parse(raw);
          modeBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === s.mode));
          waveBtn.classList.toggle("active", Boolean(s.compute));
          waveBtn.textContent = s.compute ? "COMPUTE: ON" : "COMPUTE: OFF";
        } catch (_) {}
      },
    });
    heroStatus.textContent = "LIVE WEBGPU · 60 FPS";
    modeBtns.forEach((b) => {
      b.onclick = () => app.action(`mode${b.dataset.mode}`);
    });
    waveBtn.onclick = () => app.action("compute");
  } catch (err) {
    console.warn("Hero WebGPU fallback:", err);
    startFallback2dWireframe(heroCanvas, "FALLBACK");
  }
}

bootHeroWebGpu();
