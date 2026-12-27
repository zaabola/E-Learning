// ===== EduCast AI 16-Bit GBA Podcast Studio (`js/podcast_studio.js`) =====
// Vanilla JS/Canvas 2D integration of Ella Hemdana's EduCast AI (origin/podcast):
//   - 240x160 GBA pixel-art broadcast stage at 12 FPS (no smoothing)
//   - Real-time Web Audio API AnalyserNode RMS 3-frame lip-sync (plus Web Speech fallback)
//   - Live 6-stage course podcast generator (EN / FR / AR)
//   - Grounded "Ask the Podcast" RAG sidebar with voice dictation & clickable citations

const PodcastStudio = (() => {
  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtSec(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, '0')}`;
  }

  function open(initialTab = 'player') {
    return new Promise((resolve) => {
      const layer = document.getElementById('menu-layer') || document.body;
      const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : {};
      const courseTitle = st.course_title || 'Adaptive Course';
      const isFrDefault = /[éèêëàâçùûîïôœ]|\b(le|la|les|des|une|cours)\b/i.test(courseTitle);

      const backdrop = document.createElement('div');
      backdrop.className = 'ai-modal-backdrop';

      const card = document.createElement('div');
      card.className = 'ai-modal-card oral-coach-card pc-studio-card';
      card.innerHTML = `
        <div class="oral-top-bar">
          <div style="display:flex;align-items:center;gap:6px">
            <span class="pc-onair-pill" id="pc-onair-pill">ON AIR</span>
            <span style="font-family:var(--px-font);font-size:8.5px;color:#fff4c0">EDUCAST RADIO</span>
            <span class="pc-course-chip" id="pc-course-chip">${escHtml(courseTitle.slice(0, 32))}</span>
          </div>
          <div style="display:flex;align-items:center;gap:5px">
            <span class="pc-backend-badge" id="pc-backend-badge">Connecting...</span>
            <button type="button" class="oral-mini-btn" id="pc-mute-btn">[M] AUDIO ON</button>
            <button type="button" class="oral-mini-btn close" id="pc-close-btn">CLOSE [ESC]</button>
          </div>
        </div>

        <div class="pc-main-grid">
          <!-- Left Column: 240x160 GBA Stage + Transport + 6-Stage Generator -->
          <div class="pc-left-col">
            <div class="pc-gba-bezel">
              <canvas id="pc-gba-canvas" width="240" height="160"></canvas>
            </div>

            <div class="pc-transport-row">
              <button type="button" class="pc-ctrl-btn" id="pc-prev-btn">|&lt;</button>
              <button type="button" class="pc-ctrl-btn play" id="pc-play-btn">PLAY</button>
              <button type="button" class="pc-ctrl-btn" id="pc-next-btn">&gt;|</button>
              <button type="button" class="pc-ctrl-btn" id="pc-speed-btn">1.0x</button>
              <div class="pc-scrub-wrap">
                <input type="range" id="pc-scrub" class="pc-scrub" min="0" max="100" value="0">
              </div>
              <span class="pc-time-txt" id="pc-time-txt">0:00 / 0:00</span>
            </div>

            <div class="pc-chapters-row" id="pc-chapters-row"></div>

            <div class="pc-gen-box">
              <div class="pc-gen-row">
                <span class="pc-lbl">LANG:</span>
                <select id="pc-lang-sel" class="ov-input">
                  <option value="en" ${!isFrDefault ? 'selected' : ''}>EN</option>
                  <option value="fr" ${isFrDefault ? 'selected' : ''}>FR</option>
                  <option value="ar">AR</option>
                </select>
                <span class="pc-lbl">DEPTH:</span>
                <select id="pc-depth-sel" class="ov-input">
                  <option value="quick">Quick (6)</option>
                  <option value="standard" selected>Standard (10)</option>
                  <option value="deep">Deep (14)</option>
                </select>
                <button type="button" class="ai-btn-primary pc-gen-btn" id="pc-gen-btn">GENERATE EPISODE</button>
              </div>
              <div class="pc-prog-row">
                <div class="ov-prog-track"><div class="ov-prog-fill" id="pc-prog-fill" style="width:0%"></div></div>
                <span class="pc-prog-step" id="pc-prog-step">Ready to broadcast!</span>
              </div>
            </div>
          </div>

          <!-- Right Column: Script & Sources | Ask Podcast RAG | Episodes -->
          <div class="pc-right-col">
            <div class="oc-mode-tabs">
              <button type="button" class="oc-mode-tab ${initialTab !== 'ask' ? 'active' : ''}" id="pc-tab-script">SCRIPT &amp; SOURCES</button>
              <button type="button" class="oc-mode-tab ${initialTab === 'ask' ? 'active' : ''}" id="pc-tab-ask">ASK PODCAST</button>
              <button type="button" class="oc-mode-tab" id="pc-tab-eps">EPISODES</button>
            </div>

            <!-- Tab 1: Script & Metrics -->
            <div class="pc-tab-pane" id="pc-pane-script" style="${initialTab === 'ask' ? 'display:none' : ''}">
              <div class="pc-metrics-strip" id="pc-metrics-strip">No episode loaded yet — click GENERATE EPISODE!</div>
              <div class="pc-scroll-list" id="pc-script-list"></div>
            </div>

            <!-- Tab 2: Ask the Podcast (Multimodal RAG) -->
            <div class="pc-tab-pane" id="pc-pane-ask" style="${initialTab === 'ask' ? '' : 'display:none'}">
              <div class="pc-paused-ctx" id="pc-paused-ctx">Ask any question about "${escHtml(courseTitle.slice(0, 34))}" or pause during playback!</div>
              <div class="pc-scroll-list" id="pc-rag-thread">
                <div class="pc-rag-bubble host">
                  <b>HOST ELLA:</b> Ask anything by text or mic! Answers are verified by the Critic against your active course slides &amp; notes.
                </div>
              </div>
              <div class="pc-ask-row">
                <input type="text" id="pc-ask-inp" class="ov-input" style="flex:1" placeholder="Ask about a concept or paused turn...">
                <button type="button" class="pc-mic-btn" id="pc-mic-btn" title="Voice Question">MIC</button>
                <button type="button" class="ai-btn-primary pc-ask-btn" id="pc-ask-btn">ASK</button>
              </div>
            </div>

            <!-- Tab 3: Saved Episodes -->
            <div class="pc-tab-pane" id="pc-pane-eps" style="display:none">
              <div class="pc-scroll-list" id="pc-eps-list"></div>
            </div>
          </div>
        </div>
      `;

      backdrop.appendChild(card);
      layer.appendChild(backdrop);

      const canvas = card.querySelector('#pc-gba-canvas');
      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;

      const onAirPill = card.querySelector('#pc-onair-pill');
      const backendBadge = card.querySelector('#pc-backend-badge');
      const muteBtn = card.querySelector('#pc-mute-btn');
      const closeBtn = card.querySelector('#pc-close-btn');

      const prevBtn = card.querySelector('#pc-prev-btn');
      const playBtn = card.querySelector('#pc-play-btn');
      const nextBtn = card.querySelector('#pc-next-btn');
      const speedBtn = card.querySelector('#pc-speed-btn');
      const scrub = card.querySelector('#pc-scrub');
      const timeTxt = card.querySelector('#pc-time-txt');
      const chaptersRow = card.querySelector('#pc-chapters-row');
      const langSel = card.querySelector('#pc-lang-sel');
      const depthSel = card.querySelector('#pc-depth-sel');
      const genBtn = card.querySelector('#pc-gen-btn');
      const progFill = card.querySelector('#pc-prog-fill');
      const progStep = card.querySelector('#pc-prog-step');

      const tabScript = card.querySelector('#pc-tab-script');
      const tabAsk = card.querySelector('#pc-tab-ask');
      const tabEps = card.querySelector('#pc-tab-eps');
      const paneScript = card.querySelector('#pc-pane-script');
      const paneAsk = card.querySelector('#pc-pane-ask');
      const paneEps = card.querySelector('#pc-pane-eps');

      const metricsStrip = card.querySelector('#pc-metrics-strip');
      const scriptList = card.querySelector('#pc-script-list');
      const pausedCtxEl = card.querySelector('#pc-paused-ctx');
      const ragThread = card.querySelector('#pc-rag-thread');
      const askInp = card.querySelector('#pc-ask-inp');
      const micBtn = card.querySelector('#pc-mic-btn');
      const askBtn = card.querySelector('#pc-ask-btn');
      const epsList = card.querySelector('#pc-eps-list');

      // Playback & audio state
      const audioEl = new Audio();
      const ragAudio = new Audio();
      let audioCtx = null;
      let analyser = null;
      let analyserData = null;
      let gainNode = null;

      let closed = false;
      let muted = false;
      let playSpeed = 1.0;
      let isPlaying = false;
      let generating = false;
      let asking = false;
      let episode = null;
      let savedEpisodes = [];
      let turnIdx = 0;
      let turnStartedMs = 0;
      let fallbackTimer = null;
      let tick = 0;
      let ellaBlinkAt = 38;
      let leoBlinkAt = 62;
      let stageInterval = null;
      let speechRec = null;
      let unsubTouch = null;

      const stats = { turns_played: 0, episodes_generated: 0, questions_asked: 0 };

      function ensureAnalyser() {
        if (audioCtx) return;
        try {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (!AC) return;
          audioCtx = new AC();
          const src = audioCtx.createMediaElementSource(audioEl);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 256;
          analyserData = new Uint8Array(analyser.fftSize);
          gainNode = audioCtx.createGain();
          gainNode.gain.value = muted ? 0 : 1;
          src.connect(analyser);
          analyser.connect(gainNode);
          gainNode.connect(audioCtx.destination);
        } catch (e) {
          audioCtx = null;
          analyser = null;
        }
      }

      function sampleMouthFrame() {
        if (!isPlaying) return 0;
        if (analyser && analyserData && audioEl && !audioEl.paused && !audioEl.ended) {
          try {
            analyser.getByteTimeDomainData(analyserData);
            let sq = 0;
            for (let i = 0; i < analyserData.length; i++) {
              const v = (analyserData[i] - 128) / 128;
              sq += v * v;
            }
            const rms = Math.sqrt(sq / analyserData.length);
            if (rms > 0.11) return 2;
            if (rms > 0.032) return 1;
            return 0;
          } catch (e) { /* fall through */ }
        }
        // Smooth cadence lip-sync for Web Speech fallback / silent mode
        const seq = [0, 1, 2, 1, 2, 0, 1, 2];
        return seq[tick % seq.length];
      }

      function stopAllAudio() {
        if (fallbackTimer) { clearTimeout(fallbackTimer); fallbackTimer = null; }
        try { audioEl.pause(); audioEl.currentTime = 0; } catch (e) { /* ignore */ }
        try { ragAudio.pause(); ragAudio.currentTime = 0; } catch (e) { /* ignore */ }
        if (window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch (e) { /* ignore */ }
        }
      }

      function currentTurn() {
        if (!episode || !Array.isArray(episode.turns) || !episode.turns.length) return null;
        return episode.turns[Math.max(0, Math.min(episode.turns.length - 1, turnIdx))];
      }

      function updatePausedBanner() {
        const tr = currentTurn();
        if (!tr) {
          pausedCtxEl.textContent = `Ask any question about "${courseTitle.slice(0, 34)}"!`;
          return;
        }
        const hostName = tr.speaker === 'student' ? 'LEO' : 'ELLA';
        pausedCtxEl.textContent = `Context: ${hostName} (${tr.chapter}) — "${String(tr.text || '').slice(0, 58)}..."`;
      }

      function updateTransportUI() {
        playBtn.textContent = isPlaying ? 'PAUSE' : 'PLAY';
        onAirPill.classList.toggle('live', isPlaying);
        const tr = currentTurn();
        const tot = episode ? Number(episode.total_duration || 0) : 0;
        const curT = tr ? Number(tr.start_time || 0) : 0;
        timeTxt.textContent = `${fmtSec(curT)} / ${fmtSec(tot)}`;
        scrub.value = (tot > 0 && tr) ? Math.round((curT / tot) * 100) : 0;

        // Highlight active chapter & turn card
        const chBtns = chaptersRow.querySelectorAll('.pc-chap-pill');
        chBtns.forEach((btn) => {
          const sIdx = Number(btn.dataset.startIdx);
          const eIdx = Number(btn.dataset.endIdx);
          btn.classList.toggle('active', turnIdx >= sIdx && turnIdx <= eIdx);
        });
        const turnEls = scriptList.querySelectorAll('.pc-turn-card');
        turnEls.forEach((el, idx) => {
          const active = idx === turnIdx;
          el.classList.toggle('active', active);
          if (active && el.scrollIntoView) {
            try { el.scrollIntoView({ block: 'nearest' }); } catch (e) { /* ignore */ }
          }
        });
        updatePausedBanner();
      }

      function playCurrentTurn() {
        if (closed || !episode || !episode.turns.length) return;
        stopAllAudio();
        const tr = currentTurn();
        if (!tr) { isPlaying = false; updateTransportUI(); return; }
        isPlaying = true;
        turnStartedMs = performance.now();
        stats.turns_played += 1;
        updateTransportUI();

        const advance = () => {
          if (closed || !isPlaying) return;
          if (turnIdx + 1 < episode.turns.length) {
            turnIdx += 1;
            playCurrentTurn();
          } else {
            isPlaying = false;
            updateTransportUI();
          }
        };

        if (tr.audio_url) {
          ensureAnalyser();
          if (audioCtx && audioCtx.state === 'suspended') {
            audioCtx.resume().catch(() => {});
          }
          audioEl.src = tr.audio_url;
          audioEl.playbackRate = playSpeed;
          audioEl.muted = muted;
          audioEl.onended = advance;
          audioEl.onerror = () => {
            fallbackTimer = setTimeout(advance, Math.max(2200, (Number(tr.duration || 3) * 1000) / playSpeed));
          };
          audioEl.play().catch(() => {
            fallbackTimer = setTimeout(advance, Math.max(2200, (Number(tr.duration || 3) * 1000) / playSpeed));
          });
          return;
        }

        // Browser Web Speech fallback when Edge-TTS audio isn't attached
        if (!muted && window.speechSynthesis && typeof SpeechSynthesisUtterance !== 'undefined') {
          try {
            const utt = new SpeechSynthesisUtterance(tr.text);
            const langMap = { en: 'en-US', fr: 'fr-FR', ar: 'ar-SA' };
            utt.lang = langMap[episode.language || 'en'] || 'en-US';
            utt.rate = playSpeed * (tr.speaker === 'student' ? 1.04 : 0.98);
            utt.pitch = tr.speaker === 'student' ? 1.15 : 0.95;
            utt.onend = advance;
            utt.onerror = () => { fallbackTimer = setTimeout(advance, 2600); };
            window.speechSynthesis.speak(utt);
            return;
          } catch (e) { /* fall through to timer */ }
        }
        fallbackTimer = setTimeout(advance, Math.max(2400, (Number(tr.duration || 3.5) * 1000) / playSpeed));
      }

      function pausePlayback() {
        isPlaying = false;
        stopAllAudio();
        updateTransportUI();
      }

      function togglePlayPause() {
        if (!episode || !episode.turns || !episode.turns.length) return;
        Sfx.cursor();
        if (isPlaying) pausePlayback();
        else playCurrentTurn();
      }

      function toggleMute() {
        muted = !muted;
        audioEl.muted = muted;
        ragAudio.muted = muted;
        if (gainNode) gainNode.gain.value = muted ? 0 : 1;
        if (muted && window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch (e) { /* ignore */ }
        }
        muteBtn.textContent = muted ? '[M] MUTED' : '[M] AUDIO ON';
        muteBtn.classList.toggle('off', muted);
        Sfx.cursor();
      }

      function renderEpisodeData(ep) {
        episode = ep;
        turnIdx = 0;
        isPlaying = false;
        stopAllAudio();

        const m = ep.metrics || {};
        const kg = ep.knowledge_graph_summary || {};
        metricsStrip.innerHTML = `
          <span>GROUND: <b style="color:#78f098">${Math.round(Number(m.mean_groundedness_score || 0.85) * 100)}%</b></span>
          <span>UCR: <b style="color:#ffd080">${Math.round(Number(m.unsupported_claim_rate || 0) * 100)}%</b></span>
          <span>DAG VIOL: <b style="color:#78e0ff">${Math.round(Number(m.dag_prerequisite_violation_rate || 0) * 100)}%</b></span>
          <span>CONCEPTS: <b>${kg.concept_count || 5}</b></span>
        `;

        chaptersRow.innerHTML = '';
        (ep.chapters || []).forEach((ch) => {
          const b = document.createElement('button');
          b.type = 'button';
          b.className = 'pc-chap-pill';
          b.dataset.startIdx = String(ch.turn_start_index || 0);
          b.dataset.endIdx = String(ch.turn_end_index || 0);
          b.textContent = ch.title;
          b.onclick = () => {
            turnIdx = Number(ch.turn_start_index || 0);
            playCurrentTurn();
          };
          chaptersRow.appendChild(b);
        });

        scriptList.innerHTML = '';
        (ep.turns || []).forEach((tr, idx) => {
          const isHost = tr.speaker !== 'student';
          const cites = (tr.citations || []).map(c =>
            c.page ? `p.${c.page}` : (c.source_file || 'notes')
          );
          const el = document.createElement('div');
          el.className = `pc-turn-card ${isHost ? 'teacher' : 'student'}`;
          el.innerHTML = `
            <div class="pc-turn-head">
              <span>${isHost ? 'HOST ELLA' : 'LEO'} &bull; ${escHtml(tr.chapter)}</span>
              <span>${Math.round(Number(tr.groundedness_score || 0.85) * 100)}% OK</span>
            </div>
            <div class="pc-turn-body">${escHtml(tr.text)}</div>
            ${cites.length ? `<div class="pc-turn-cites">Sources: ${cites.map(c => `<span class="pc-cite-pill">${escHtml(c)}</span>`).join(' ')}</div>` : ''}
          `;
          el.onclick = () => {
            turnIdx = idx;
            playCurrentTurn();
          };
          scriptList.appendChild(el);
        });

        updateTransportUI();
      }

      function renderEpisodesList() {
        if (!savedEpisodes.length) {
          epsList.innerHTML = '<div style="font-family:var(--dialog-font);font-size:15px;color:#9bb6d8;padding:8px">No saved episodes yet for this course. Click GENERATE EPISODE!</div>';
          return;
        }
        epsList.innerHTML = '';
        savedEpisodes.forEach((ep) => {
          const row = document.createElement('div');
          row.className = 'pc-ep-item';
          row.innerHTML = `
            <div>
              <div class="pc-ep-title">${escHtml(ep.title || ep.episode_id)}</div>
              <div class="pc-ep-sub">${String(ep.language || 'en').toUpperCase()} &bull; ${(ep.turns || []).length} turns &bull; ${fmtSec(ep.total_duration)} &bull; Ground ${Math.round(Number((ep.metrics && ep.metrics.mean_groundedness_score) || 0.85) * 100)}%</div>
            </div>
            <button type="button" class="ov-file-label">LOAD</button>
          `;
          row.querySelector('button').onclick = () => {
            Sfx.select();
            renderEpisodeData(ep);
            switchTab('script');
            playCurrentTurn();
          };
          epsList.appendChild(row);
        });
      }

      function switchTab(which) {
        tabScript.classList.toggle('active', which === 'script');
        tabAsk.classList.toggle('active', which === 'ask');
        tabEps.classList.toggle('active', which === 'eps');
        paneScript.style.display = which === 'script' ? '' : 'none';
        paneAsk.style.display = which === 'ask' ? '' : 'none';
        paneEps.style.display = which === 'eps' ? '' : 'none';
      }

      tabScript.onclick = () => { Sfx.cursor(); switchTab('script'); };
      tabAsk.onclick = () => { Sfx.cursor(); switchTab('ask'); };
      tabEps.onclick = () => { Sfx.cursor(); switchTab('eps'); };

      // ---------------- 240x160 GBA Classroom Broadcast Canvas (12 FPS) ----------------
      function drawGbaHost(x, y, opts) {
        const { role, mouth, blink, bob, emote } = opts;
        const isElla = role === 'teacher';
        const px = x;
        const py = y + bob;

        // Chair back
        ctx.fillStyle = '#384664';
        ctx.fillRect(px - 10, py + 8, 20, 14);
        ctx.fillStyle = '#242e44';
        ctx.fillRect(px - 9, py + 9, 18, 12);

        // Torso / Blazer or Hoodie
        ctx.fillStyle = '#181828';
        ctx.fillRect(px - 9, py + 7, 18, 16);
        ctx.fillStyle = isElla ? '#6a48b8' : '#2882a8';
        ctx.fillRect(px - 8, py + 8, 16, 14);
        ctx.fillStyle = isElla ? '#8a68d8' : '#40a8cf';
        ctx.fillRect(px - 7, py + 9, 5, 11);
        // Collar highlight
        ctx.fillStyle = '#f8f0dc';
        ctx.fillRect(px - 3, py + 8, 6, 4);

        // Head outline + skin
        ctx.fillStyle = '#181828';
        ctx.fillRect(px - 8, py - 9, 16, 17);
        ctx.fillStyle = '#f8d2b0';
        ctx.fillRect(px - 7, py - 6, 14, 13);
        ctx.fillStyle = '#e4b28a';
        ctx.fillRect(px - 7, py + 4, 14, 3);

        // Hair
        ctx.fillStyle = isElla ? '#582838' : '#242c44';
        ctx.fillRect(px - 7, py - 8, 14, 5);
        ctx.fillRect(px - 7, py - 4, 2, 5);
        ctx.fillRect(px + 5, py - 4, 2, 5);
        if (isElla) {
          ctx.fillRect(px - 8, py - 4, 2, 10);
          ctx.fillRect(px + 6, py - 4, 2, 10);
        } else {
          ctx.fillRect(px - 5, py - 10, 3, 2);
          ctx.fillRect(px + 1, py - 10, 4, 2);
        }

        // Broadcast Headphones + Boom Mic
        ctx.fillStyle = '#202430';
        ctx.fillRect(px - 9, py - 8, 2, 7);
        ctx.fillRect(px + 7, py - 8, 2, 7);
        ctx.fillRect(px - 8, py - 10, 16, 2);
        ctx.fillStyle = isElla ? '#f8c840' : '#58e880';
        ctx.fillRect(px - 9, py - 6, 2, 4);
        ctx.fillRect(px + 7, py - 6, 2, 4);
        // Mic boom across cheek
        ctx.fillStyle = '#404a5e';
        ctx.fillRect(isElla ? px + 2 : px - 8, py + 2, 6, 1);

        // Eyes
        if (blink) {
          ctx.fillStyle = '#281818';
          ctx.fillRect(px - 4, py - 1, 3, 1);
          ctx.fillRect(px + 2, py - 1, 3, 1);
        } else {
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(px - 4, py - 2, 3, 3);
          ctx.fillRect(px + 2, py - 2, 3, 3);
          ctx.fillStyle = '#182038';
          ctx.fillRect(px - 3, py - 1, 2, 2);
          ctx.fillRect(px + 3, py - 1, 2, 2);
        }

        // Audio-reactive 3-frame Mouth
        ctx.fillStyle = '#682028';
        if (mouth === 0) {
          ctx.fillRect(px - 2, py + 3, 4, 1);
        } else if (mouth === 1) {
          ctx.fillRect(px - 2, py + 3, 4, 2);
          ctx.fillStyle = '#e87878';
          ctx.fillRect(px - 1, py + 4, 2, 1);
        } else {
          ctx.fillRect(px - 3, py + 2, 6, 3);
          ctx.fillStyle = '#e86870';
          ctx.fillRect(px - 2, py + 3, 4, 2);
        }

        // GBA Emote Bubble (!, ?, bulb, note)
        if (emote) {
          const bx = px - 7;
          const by = py - 27 + (Math.floor(tick / 4) % 2);
          ctx.fillStyle = '#181828';
          ctx.fillRect(bx, by, 14, 12);
          ctx.fillStyle = '#fffcf0';
          ctx.fillRect(bx + 1, by + 1, 12, 10);
          ctx.fillRect(px - 2, by + 11, 3, 3);
          ctx.fillStyle = emote === '!' ? '#d83030' : (emote === '?' ? '#2860c8' : (emote === 'bulb' ? '#e89818' : '#209060'));
          ctx.font = 'bold 8px monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          const sym = emote === 'bulb' ? '*' : (emote === 'note' ? '~' : emote);
          ctx.fillText(sym, px, by + 6);
        }
      }

      function wrapLines(text, maxW) {
        ctx.font = 'bold 7px monospace';
        const words = String(text || '').split(/\s+/);
        const lines = [];
        let cur = '';
        for (const w of words) {
          const test = cur ? `${cur} ${w}` : w;
          if (ctx.measureText(test).width <= maxW) cur = test;
          else { if (cur) lines.push(cur); cur = w; }
        }
        if (cur) lines.push(cur);
        return lines;
      }

      function drawStageFrame() {
        tick += 1;
        const tr = currentTurn();
        const mouth = sampleMouthFrame();
        const trDurMs = Math.max(1500, (Number(tr ? tr.duration : 4) * 1000) / playSpeed);
        const turnProg = tr && isPlaying ? Math.min(1, (performance.now() - turnStartedMs) / trDurMs) : 0;

        // Wall + Wainscoting
        ctx.fillStyle = '#253852';
        ctx.fillRect(0, 0, 240, 88);
        ctx.fillStyle = '#d4c8aa';
        ctx.fillRect(0, 88, 240, 30);
        ctx.fillStyle = '#8a6840';
        ctx.fillRect(0, 86, 240, 3);

        // Chalkboard
        ctx.fillStyle = '#684020';
        ctx.fillRect(36, 12, 168, 56);
        ctx.fillStyle = '#1b4b38';
        ctx.fillRect(40, 16, 160, 48);
        // Chalkboard header & topic
        ctx.fillStyle = '#a8ecc8';
        ctx.font = 'bold 7px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const boardTop = tr ? String(tr.chapter || 'EDUCAST RADIO').toUpperCase().slice(0, 24) : 'EDUCAST RADIO';
        ctx.fillText(boardTop, 120, 21);
        ctx.fillStyle = '#fff0a8';
        ctx.font = '6px monospace';
        ctx.fillText(courseTitle.slice(0, 28), 120, 33);
        // Chalk waveform bar reacting to live mouth RMS
        for (let b = 0; b < 14; b++) {
          const barH = isPlaying ? (2 + ((mouth * 3 + tick + b * 2) % 9)) : 2;
          ctx.fillStyle = (b % 2 === 0) ? '#68e8c0' : '#f8d870';
          ctx.fillRect(62 + b * 8, 56 - barH, 5, barH);
        }

        // Studio "ON AIR" Wall Box
        const lampOn = isPlaying && (Math.floor(tick / 4) % 2 === 0);
        ctx.fillStyle = '#141824';
        ctx.fillRect(184, 3, 50, 12);
        ctx.fillStyle = lampOn ? '#e82838' : '#641822';
        ctx.fillRect(185, 4, 48, 10);
        ctx.fillStyle = '#fff8f0';
        ctx.font = 'bold 7px monospace';
        ctx.textAlign = 'center';
        ctx.fillText('ON AIR', 209, 5);

        // Eye Blinks + 600ms Breathing Bob
        const ellaBob = Math.floor(tick / 7) % 2;
        const leoBob = Math.floor((tick + 3) / 7) % 2;
        const ellaBlink = tick >= ellaBlinkAt && tick <= ellaBlinkAt + 1;
        if (tick > ellaBlinkAt + 1) ellaBlinkAt = tick + 36 + Math.floor(Math.random() * 24);
        const leoBlink = tick >= leoBlinkAt && tick <= leoBlinkAt + 1;
        if (tick > leoBlinkAt + 1) leoBlinkAt = tick + 36 + Math.floor(Math.random() * 24);

        const ellaSpeaking = Boolean(tr && isPlaying && tr.speaker !== 'student');
        const leoSpeaking = Boolean(tr && isPlaying && tr.speaker === 'student');
        const activeEmote = (tr && tr.trigger_emote && turnProg < 0.72) ? tr.trigger_emote : null;

        drawGbaHost(64, 72, {
          role: 'teacher',
          mouth: ellaSpeaking ? mouth : 0,
          blink: ellaBlink,
          bob: ellaBob,
          emote: (tr && tr.speaker === 'student') ? activeEmote : null,
        });
        drawGbaHost(176, 73, {
          role: 'student',
          mouth: leoSpeaking ? mouth : 0,
          blink: leoBlink,
          bob: leoBob,
          emote: (tr && tr.speaker !== 'student') ? activeEmote : null,
        });

        // Studio Wooden Broadcast Desk + Twin Desktop Mics
        ctx.fillStyle = '#502c18';
        ctx.fillRect(24, 92, 192, 24);
        ctx.fillStyle = '#9c5c30';
        ctx.fillRect(26, 94, 188, 6);
        ctx.fillStyle = '#784420';
        ctx.fillRect(26, 100, 188, 14);
        for (const mx of [84, 152]) {
          ctx.fillStyle = '#202838';
          ctx.fillRect(mx, 90, 6, 3);
          ctx.fillRect(mx + 2, 85, 2, 5);
          ctx.fillStyle = '#60d8ff';
          ctx.fillRect(mx + 1, 82, 4, 3);
        }

        // Authentic GBA Dialogue Box (bottom)
        ctx.fillStyle = '#181828';
        ctx.fillRect(4, 114, 232, 42);
        ctx.fillStyle = '#3860a0';
        ctx.fillRect(6, 116, 228, 38);
        ctx.fillStyle = '#f8f8f8';
        ctx.fillRect(8, 118, 224, 34);

        if (tr) {
          const spLabel = tr.speaker === 'student' ? 'LEO' : 'ELLA';
          ctx.fillStyle = tr.speaker === 'student' ? '#1f7090' : '#5838a0';
          ctx.fillRect(12, 120, 32, 10);
          ctx.fillStyle = '#ffffff';
          ctx.font = 'bold 6.5px monospace';
          ctx.textAlign = 'center';
          ctx.fillText(spLabel, 28, 122);

          ctx.fillStyle = '#1c2434';
          ctx.textAlign = 'left';
          const lines = wrapLines(tr.text, 212);
          // Paginate gracefully over turn progress if > 2 lines
          let offset = 0;
          if (lines.length > 2 && turnProg > 0.45) {
            offset = Math.min(lines.length - 2, Math.floor(turnProg * (lines.length - 1)));
          }
          for (let li = 0; li < 2; li++) {
            const lineTxt = lines[offset + li];
            if (lineTxt) ctx.fillText(lineTxt, 14, 132 + li * 10);
          }
        } else {
          ctx.fillStyle = '#24344c';
          ctx.textAlign = 'center';
          ctx.font = 'bold 7px monospace';
          ctx.fillText('Click GENERATE EPISODE to go ON AIR!', 120, 132);
        }
      }

      stageInterval = setInterval(drawStageFrame, 83); // 12 FPS crisp GBA tick

      // ---------------- Actions & Listeners ----------------
      prevBtn.onclick = () => {
        if (!episode || !episode.turns.length) return;
        turnIdx = Math.max(0, turnIdx - 1);
        Sfx.cursor();
        if (isPlaying) playCurrentTurn();
        else updateTransportUI();
      };
      nextBtn.onclick = () => {
        if (!episode || !episode.turns.length) return;
        turnIdx = Math.min(episode.turns.length - 1, turnIdx + 1);
        Sfx.cursor();
        if (isPlaying) playCurrentTurn();
        else updateTransportUI();
      };
      playBtn.onclick = togglePlayPause;
      speedBtn.onclick = () => {
        const speeds = [1.0, 1.25, 1.5];
        playSpeed = speeds[(speeds.indexOf(playSpeed) + 1) % speeds.length];
        speedBtn.textContent = `${playSpeed.toFixed(playSpeed === 1 ? 1 : 2).replace(/\.?0+$/, '')}x`;
        if (speedBtn.textContent === '1x') speedBtn.textContent = '1.0x';
        audioEl.playbackRate = playSpeed;
        Sfx.cursor();
      };
      scrub.onchange = () => {
        if (!episode || !episode.turns.length) return;
        const pct = Number(scrub.value || 0) / 100;
        const targetTime = pct * Number(episode.total_duration || 0);
        let found = 0;
        for (let i = 0; i < episode.turns.length; i++) {
          if (Number(episode.turns[i].start_time || 0) <= targetTime) found = i;
        }
        turnIdx = found;
        if (isPlaying) playCurrentTurn();
        else updateTransportUI();
      };
      muteBtn.onclick = toggleMute;

      genBtn.onclick = async () => {
        if (generating) return;
        generating = true;
        genBtn.disabled = true;
        pausePlayback();
        progFill.style.width = '8%';
        progStep.textContent = 'Starting 6-stage EduCast AI pipeline...';
        Sfx.select();

        const ep = await AITutor.podcastGenerate(
          { language: langSel.value || 'en', depth: depthSel.value || 'standard' },
          (pct, stepTxt) => {
            progFill.style.width = `${Math.max(8, Math.min(100, Number(pct) || 10))}%`;
            progStep.textContent = stepTxt || 'Working...';
          }
        );

        generating = false;
        genBtn.disabled = false;
        if (ep && Array.isArray(ep.turns) && ep.turns.length) {
          stats.episodes_generated += 1;
          progFill.style.width = '100%';
          progStep.textContent = `Ready! ${(ep.turns || []).length} turns (${ep.tts_mode === 'edge_tts' ? 'Studio Voices' : 'Browser Voice'})`;
          savedEpisodes = [ep, ...savedEpisodes.filter(x => x.episode_id !== ep.episode_id)];
          renderEpisodeData(ep);
          renderEpisodesList();
          switchTab('script');
          Sfx.heal();
          playCurrentTurn();
        } else {
          progFill.style.width = '0%';
          progStep.textContent = 'Generation failed — please retry.';
          Sfx.statDown();
        }
      };

      async function handleAskSubmit() {
        const q = askInp.value.trim();
        if (!q || asking) return;
        asking = true;
        askBtn.disabled = true;
        if (isPlaying) pausePlayback();
        askInp.value = '';

        const uDiv = document.createElement('div');
        uDiv.className = 'pc-rag-bubble user';
        uDiv.innerHTML = `<b>YOU:</b> ${escHtml(q)}`;
        ragThread.appendChild(uDiv);
        ragThread.scrollTop = ragThread.scrollHeight;

        const tr = currentTurn();
        const res = await AITutor.podcastAsk({
          question: q,
          episode_id: episode ? episode.episode_id : null,
          active_turn_id: tr ? tr.turn_id : null,
          language: (episode && episode.language) || langSel.value || 'en',
          speak_answer: !muted,
        });

        asking = false;
        askBtn.disabled = false;
        stats.questions_asked += 1;

        const cites = (res && Array.isArray(res.citations)) ? res.citations : [];
        const citeHtml = cites.length
          ? `<div class="pc-turn-cites">${cites.map(c => `<span class="pc-cite-pill">${escHtml(c.page ? `p.${c.page}` : (c.source_file || 'notes'))}</span>`).join(' ')}</div>`
          : '';
        const hDiv = document.createElement('div');
        hDiv.className = 'pc-rag-bubble host';
        hDiv.innerHTML = `
          <div><b>ELLA:</b> ${escHtml((res && res.answer) || 'No answer available.')}</div>
          <div style="font-family:var(--px-font);font-size:6px;color:#78e8a0;margin-top:2px">Groundedness: ${Math.round(Number((res && res.groundedness_score) || 0.8) * 100)}% ${res && res.critic_verified ? '(Critic OK)' : ''}</div>
          ${citeHtml}
        `;
        ragThread.appendChild(hDiv);
        ragThread.scrollTop = ragThread.scrollHeight;
        Sfx.select();

        if (!muted && res && res.answer_audio_url) {
          try {
            ragAudio.src = res.answer_audio_url;
            ragAudio.muted = muted;
            ragAudio.play().catch(() => {});
          } catch (e) { /* ignore */ }
        } else if (!muted && res && res.answer && window.speechSynthesis && typeof SpeechSynthesisUtterance !== 'undefined') {
          try {
            const utt = new SpeechSynthesisUtterance(res.answer);
            const langMap = { en: 'en-US', fr: 'fr-FR', ar: 'ar-SA' };
            utt.lang = langMap[(res && res.language) || langSel.value || 'en'] || 'en-US';
            window.speechSynthesis.speak(utt);
          } catch (e) { /* ignore */ }
        }
      }

      askBtn.onclick = handleAskSubmit;
      askInp.onkeydown = (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          handleAskSubmit();
        }
      };

      micBtn.onclick = () => {
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) {
          pausedCtxEl.textContent = 'Browser mic dictation unavailable — type your question below!';
          Sfx.statDown();
          return;
        }
        if (speechRec) {
          try { speechRec.stop(); } catch (e) { /* ignore */ }
          speechRec = null;
          micBtn.classList.remove('recording');
          return;
        }
        try {
          speechRec = new SR();
          const lCode = langSel.value || 'en';
          speechRec.lang = lCode === 'fr' ? 'fr-FR' : (lCode === 'ar' ? 'ar-SA' : 'en-US');
          speechRec.interimResults = false;
          micBtn.classList.add('recording');
          Sfx.select();
          speechRec.onresult = (ev) => {
            const txt = ev.results && ev.results[0] && ev.results[0][0] ? ev.results[0][0].transcript : '';
            if (txt) {
              askInp.value = txt;
              handleAskSubmit();
            }
          };
          speechRec.onend = () => {
            micBtn.classList.remove('recording');
            speechRec = null;
          };
          speechRec.onerror = () => {
            micBtn.classList.remove('recording');
            speechRec = null;
          };
          speechRec.start();
        } catch (e) {
          speechRec = null;
          micBtn.classList.remove('recording');
        }
      };

      function closeStudio() {
        if (closed) return;
        closed = true;
        if (stageInterval) { clearInterval(stageInterval); stageInterval = null; }
        stopAllAudio();
        if (speechRec) { try { speechRec.stop(); } catch (e) { /* ignore */ } speechRec = null; }
        if (audioCtx) { try { audioCtx.close(); } catch (e) { /* ignore */ } audioCtx = null; }
        if (unsubTouch) { unsubTouch(); unsubTouch = null; }
        window.removeEventListener('keydown', onKey, true);
        backdrop.remove();
        Input.clearPressed();
        resolve({ ...stats });
      }

      function onKey(e) {
        const tag = e.target && e.target.tagName;
        const inInput = (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT');
        if (e.key === 'Escape' || (!inInput && (e.key === 'q' || e.key === 'Q'))) {
          e.preventDefault();
          e.stopPropagation();
          Sfx.cancel();
          closeStudio();
          return;
        }
        if (inInput) {
          e.stopPropagation();
          return;
        }
        if (e.key === ' ') {
          e.preventDefault();
          e.stopPropagation();
          togglePlayPause();
          return;
        }
        if (e.key === 'm' || e.key === 'M') {
          e.preventDefault();
          e.stopPropagation();
          toggleMute();
          return;
        }
        e.stopPropagation();
      }

      closeBtn.onclick = () => { Sfx.cancel(); closeStudio(); };
      window.addEventListener('keydown', onKey, true);
      unsubTouch = Input.listen(['b', 'start'], () => { Sfx.cancel(); closeStudio(); });

      (async () => {
        const ps = await AITutor.podcastStatus();
        if (closed) return;
        backendBadge.textContent = ps.mode_label || 'Studio Ready';
        savedEpisodes = Array.isArray(ps.episodes) ? ps.episodes : [];
        renderEpisodesList();
        if (savedEpisodes.length > 0) {
          renderEpisodeData(savedEpisodes[0]);
          progStep.textContent = `Loaded latest episode (${savedEpisodes.length} saved)`;
        }
      })();
    });
  }

  return { open };
})();
